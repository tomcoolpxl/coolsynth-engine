#include "Voice.h"

#include <algorithm>
#include <cmath>

#include "DspMath.h"

namespace coolsynth::synth::v3
{
    namespace
    {
        constexpr float kSilentLevel = 1.0e-4f;              // a voice this quiet is restarted without a fade
        // A released voice whose recordings have ended stops once its own output has stayed under -100 dB (above the
        // ladder's -110 dB noise floor) for 100 ms, rather than ringing out a release of up to 20 s (TODO 10).
        constexpr float kEndedLevel = 1.0e-5f;
        constexpr float kEndedAfterSeconds = 0.1f;
        constexpr float kDriftSmoothingSeconds = 0.25f;      // each of two cascaded one-poles
        constexpr float kDriftMinHoldSeconds = 0.3f;
        constexpr float kDriftHoldRangeSeconds = 0.5f;

        enum class ListChange { atOnce, crossfade, fadeOut };

        /** How a list or a mode inside a slot changes under a sounding note (the click fixes' "Lists and modes", each
            measured on an open sound): those that stepped crossfade the slot's old settings into the new through the
            type crossfade; fadeOut fades the old one out, the new sounding from the next strike (the Kick's model had it,
            until the Kick left, D590). */
        ListChange listChange(bool generator, int type, int parameter) noexcept
        {
            if (generator)
            {
                switch (type)
                {
                    case generatorType::va: return parameter == VaGenerator::unison ? ListChange::crossfade : ListChange::atOnce;
                    case generatorType::wavetable: return parameter == WavetableGenerator::unison ? ListChange::crossfade : ListChange::atOnce;
                    case generatorType::fm4:
                        return parameter >= Fm4Generator::wave1 && parameter <= Fm4Generator::wave4 ? ListChange::crossfade : ListChange::atOnce;
                    default: return ListChange::atOnce;
                }
            }
            switch (type)
            {
                case processorType::ladder: return parameter == LadderProcessor::mode ? ListChange::crossfade : ListChange::atOnce;
                case processorType::svf:
                    return parameter == SvfProcessor::mode || parameter == SvfProcessor::character ? ListChange::crossfade : ListChange::atOnce;
                // The comb's polarity glides in the comb itself: a crossfade into a comb whose loop flipped still steps.
                case processorType::drive: return parameter == DriveProcessor::curve ? ListChange::crossfade : ListChange::atOnce;
                default: return ListChange::atOnce;
            }
        }

        bool combineFades(Combine mode) noexcept { return mode == Combine::ring || mode == Combine::am || mode == Combine::fm; }
    }

    void Voice::prepare(double newSampleRate, std::uint32_t seed, int liveDivisor)
    {
        sampleRate = static_cast<float>(std::max(1000.0, newSampleRate));
        if (liveBuffer == nullptr)
            liveBuffer = std::make_unique<LiveBuffer>();
        liveBuffer->prepare(newSampleRate, liveDivisor);
        // Each slot its own random seed from the voice's (D162 rule 3: no global count).
        std::uint32_t slotSeed = seed * 0x9E3779B1u + 0x7F4A7C15u;
        for (auto& g : generators)
        {
            slotSeed = slotSeed * 1664525u + 1013904223u;
            g.slot.prepare(newSampleRate, maxSubBlock, slotSeed);
            g.base.prepare(newSampleRate, maxSubBlock);
        }
        for (auto& p : processors)
        {
            slotSeed = slotSeed * 1664525u + 1013904223u;
            p.slot.prepare(newSampleRate, maxSubBlock, slotSeed);
            p.base.prepare(newSampleRate, maxSubBlock);
        }
        for (auto& e : envelopes)
            e.setSampleRate(newSampleRate);
        envelopes[0].setSmoothReattack(true); // the amplifier's: a sounding note struck again climbs back without a tick
        envelopes[1].setFloorReattack(true);  // the filter envelope's and the third's the same, never in under 2 ms (D432)
        envelopes[2].setFloorReattack(true);
        for (std::size_t i = 0; i < lfos.size(); ++i)
            lfos[i].prepare(newSampleRate, seed * 31u + static_cast<std::uint32_t>(i) + 1u);
        for (auto& applied : appliedEnvelopes)
            applied.attack = -1.0f; // forces the first apply

        stealTotal = std::max(1, static_cast<int>(std::lround(stealFadeSeconds * newSampleRate)));
        rng = seed * 2654435761u + 0x9E3779B9u;
        if (rng == 0)
            rng = 1;
        rngStart = rng;
        driftStage = driftValue = driftTarget = 0.0f;
        driftSamplesToNext = 0;
        prepared = true;
        reset();
    }

    void Voice::reseed() noexcept
    {
        rng = rngStart;
        driftStage = driftValue = driftTarget = 0.0f;
        driftSamplesToNext = 0;
        for (auto& l : lfos)
            l.reseed();
        for (auto& g : generators)
            g.slot.reseed();
        for (auto& p : processors)
            p.slot.reseed();
    }

    void Voice::reset() noexcept
    {
        restartModules();
        for (auto& l : lfos)
            l.reset();
        lfoRestartPending = false;
        pending = false;
        queuedStrikeCount = 0;
        pendingReleased = false;
        released = false;
        releaseWaiting = false;
        stealRemaining = 0;
        fadingOut = false;
        envelopeHold = 0;
        polyPressure = 0.0f;
        pressurePrimed = false;
        env2WeightsPrimed = false;
        silentSamples = 0;
        cellDone = 0;
        hostOffsets.reset();
        note.hostNote = pendingNote.hostNote = 0;
    }

    void Voice::followHost(std::uint32_t handle, int samples, bool snap) noexcept
    {
        const HostOffsets* own = hostTable != nullptr ? hostTable->note(handle, hostLayer) : nullptr;
        if (own != nullptr && own->empty())
            own = nullptr;
        if (own == nullptr && hostOffsets.idle())
            return; // no host modulation: nothing read, nothing added, the sound bit for bit
        hostOffsets.follow(own, samples, sampleRate, snap);
    }

    bool Voice::isActive() const noexcept
    {
        return prepared && (pending || stealRemaining > 0 || envelopes[0].isActive());
    }

    void Voice::restartModules() noexcept
    {
        for (auto& g : generators)
        {
            g.slot.reset();
            g.mixedLevel = 0.0f;
        }
        for (auto& p : processors)
            p.slot.reset();
        for (auto& e : envelopes)
            e.reset();
    }

    void Voice::start(const NoteStart& start) noexcept
    {
        if (! prepared)
            return;

        // The note always waits for the next render, which reads the patch before it starts the
        // note: starting here would run the envelopes with the previous patch's times. A sounding
        // voice first fades its old note out; a start during that fade replaces the waiting note.
        const bool sounding = stealRemaining > 0 || (envelopes[0].isActive() && envelopes[0].getValue() > kSilentLevel);
        if (sounding && stealRemaining == 0)
        {
            stealRemaining = stealTotal;
            cellDone = 0; // the fade's cells start here
        }
        pendingNote = start;
        pending = true;
        queuedStrikeCount = 0;
        pendingReleased = false;
        fadingOut = false;
    }

    void Voice::startPendingNote(const VoiceGlobals& globals) noexcept
    {
        restartModules();
        pending = false;
        envelopeHold = generatorLatencySamples;
        polyPressure = 0.0f;     // a fresh note: no pressure of its own yet,
        pressurePrimed = false;  // and the keyboard's pressure and the pedal as they are now
        env2WeightsPrimed = false; // and EG int's target as it is now (D582)
        if (liveBuffer != nullptr)
            liveBuffer->clear(); // a live grain cloud starts from this note, not the last one's tail
        // The host's offsets (0.30.0): a fresh note starts at its note's and its layer's values, as the host set them
        hostTable = globals.host;
        hostLayer = globals.layer;
        followHost(pendingNote.hostNote, 0, true);
        ModSources base = globals.sources;
        if (globals.frames != nullptr && globals.frameCount > 0)
            for (std::size_t k = 0; k < trackedGlobalSources.size(); ++k)
                base.set(trackedGlobalSources[k], globals.frames[0].values[k]);
        beginNote(pendingNote, base);
        snapToSettings();
        // The kit's strikes that came while the note waited (D252): every instrument they name is struck with it.
        for (int k = 0; k < queuedStrikeCount; ++k)
            for (auto& g : generators)
            {
                g.slot.noteChanged(queuedStrikes[static_cast<std::size_t>(k)].note);
                g.slot.strike(queuedStrikes[static_cast<std::size_t>(k)].velocity);
            }
        queuedStrikeCount = 0;
        if (pendingReleased)
        {
            pendingReleased = false;
            release(releaseVelocity);
        }
    }

    void Voice::retrigger(const NoteStart& start) noexcept
    {
        if (! isActive() || pending || stealRemaining > 0)
        {
            Voice::start(start);
            return;
        }
        const bool otherHostNote = start.hostNote != note.hostNote;
        note = start;
        if (otherHostNote)
            followHost(note.hostNote, 0, true); // another host note: its offsets, not the last one's (0.30.0)
        released = false;
        releaseWaiting = false;
        lfoRestartPending = true;
        lfoRestartOverSound = true; // a delay or fade-in starting again glides there (D433)
        polyPressure = 0.0f; // a key struck again starts without pressure of its own; the smoothed value follows
        for (auto& g : generators)
        {
            g.slot.noteChanged(start.note); // a slice picks this key's piece (D207)
            g.slot.strike(start.velocity);  // a string is plucked again, a kick struck; oscillators run on
        }
        retarget(start.note, start.detuneCents, start.glideFrom >= 0);
        startEnvelopes(noteStartOffsets(sources, start, noteRandom), true); // this voice's sources are current
    }

    void Voice::strikeKit(const NoteStart& start) noexcept
    {
        if (! isActive())
        {
            Voice::start(start);
            return;
        }
        if (pending || stealRemaining > 0)
        {
            // The voice starts its note at the next render: this strike waits with it, so two hits in one block both
            // sound (the start resets the modules, which would forget a strike given now).
            if (queuedStrikeCount < maxQueuedStrikes)
                queuedStrikes[static_cast<std::size_t>(queuedStrikeCount++)] = start;
            return;
        }
        retrigger(start);
    }

    NoteStartOffsets Voice::noteStartOffsets(const ModSources& base, const NoteStart& start, float random) const noexcept
    {
        NoteStartOffsets result;
        auto& factors = result.timeFactors;
        if (noteSlotCount == 0 && hostOffsets.idle())
            return result;

        ModSources s = base;
        s.set(ModSource::velocity, start.velocity);
        s.set(ModSource::releaseVelocity, 0.0f);
        s.set(ModSource::key, std::clamp((static_cast<float>(start.note) - 60.0f) / 64.0f, -1.0f, 1.0f));
        s.set(ModSource::noteRandom, random);

        std::array<float, envelopeCount> octaves {};
        for (int i = 0; i < noteSlotCount; ++i)
        {
            const auto& slot = noteSlots[static_cast<std::size_t>(i)];
            float value = applyCurve(slot.curve, s.get(slot.source)) * slot.amount;
            if (slot.via != ModSource::none)
                value *= s.get(slot.via);
            if (slot.destination == modDestination::accent)
                result.accent += slot.curve == ModCurve::quantized ? quantizeContribution(slot.destination, value)
                                                                    : value; // the Accent amount Env 2 starts with (0.23.0)
            else
                octaves[static_cast<std::size_t>(slot.destination - modDestination::envelopeTimeBase)] += value * matrixRateOctaves;
        }
        // the host's offsets on the envelopes' times and the Accent amount, as a row's (0.30.0)
        if (! hostOffsets.idle())
        {
            for (int e = 0; e < std::min(envelopeCount, modDestination::envelopeTimes); ++e)
                octaves[static_cast<std::size_t>(e)] += hostOffsets.at(modDestination::envelopeTimeBase + e) * matrixRateOctaves;
            result.accent += hostOffsets.at(modDestination::accent);
        }
        for (std::size_t i = 0; i < factors.size(); ++i)
            factors[i] = std::exp2(std::clamp(octaves[i], -8.0f, 8.0f));
        return result;
    }

    void Voice::startEnvelopes(const NoteStartOffsets& offsets, bool overSound) noexcept
    {
        const float keyOctaves = (static_cast<float>(note.note) - 60.0f) / 12.0f;
        // The Accent amount at the note's start, with the Matrix's Accent rows (0.23.0)
        const float accentAtStart = offsets.accent == 0.0f ? accentAmount : std::clamp(accentAmount + offsets.accent, 0.0f, 1.0f);
        for (std::size_t i = 0; i < envelopes.size(); ++i)
        {
            float factor = offsets.timeFactors[i];
            // An accent (D588): Env 2's times towards accentDecaySeconds for its decay, by the amount; never longer.
            if (i == 1 && note.accent && accentAtStart > 0.0f)
                factor *= 1.0f + accentAtStart * (std::min(1.0f, accentDecaySeconds / std::max(1.0e-4f, env2DecaySeconds)) - 1.0f);
            envelopes[i].noteOn(note.velocity, keyOctaves, factor, overSound);
        }
    }

    void Voice::legato(const NoteStart& start) noexcept
    {
        if (! isActive())
        {
            Voice::start(start);
            return;
        }
        if (pending)
        {
            pendingNote.note = start.note;
            pendingNote.detuneCents = start.detuneCents;
            pendingNote.accent = start.accent;
            pendingNote.accentBuild = start.accentBuild;
            pendingNote.slideSeconds = start.slideSeconds;
            pendingNote.slideModulated = start.slideModulated;
            pendingNote.hostNote = start.hostNote;
            return;
        }
        // Another key under the same voice (0.30.0): the host's offsets of its note from here on, gliding there
        note.hostNote = start.hostNote;
        note.note = start.note;
        note.detuneCents = start.detuneCents;
        // A slid-into note brings its own accent (D588): its level glides there, its dose rides the envelope as it is.
        note.accent = start.accent;
        note.accentBuild = start.accentBuild;
        note.slideSeconds = start.slideSeconds;
        note.slideModulated = start.slideModulated;
        polyPressure = 0.0f; // another key now: its own pressure starts at 0
        retarget(start.note, start.detuneCents, start.glideFrom >= 0);
        for (auto& g : generators)
            g.slot.legato(start.note, start.velocity); // a type that slides hears the key and its velocity
    }

    void Voice::fadeOut() noexcept
    {
        if (! isActive() || pending || stealRemaining > 0)
            return;
        stealRemaining = stealTotal;
        fadingOut = true;
        cellDone = 0; // the fade's cells start here
    }

    void Voice::release(float velocity) noexcept
    {
        if (pending)
        {
            pendingReleased = true;
            releaseVelocity = velocity;
            return;
        }
        if (! isActive() || released)
            return;
        released = true;
        releaseVelocity = velocity;
        // A slice plays to its end even after the key is let go (D207): the envelopes release once it has.
        for (const auto& g : generators)
            if (g.slot.holdsRelease())
            {
                releaseWaiting = true;
                return;
            }
        releaseNow();
    }

    void Voice::releaseNow() noexcept
    {
        releaseWaiting = false;
        for (auto& e : envelopes)
            e.noteOff();
        for (auto& g : generators)
            g.slot.noteOff(); // a string's damper comes down
    }

    void Voice::beginNote(const NoteStart& start, const ModSources& base) noexcept
    {
        note = start;
        silentSamples = 0;
        released = false;
        releaseWaiting = false;
        releaseVelocity = 0.0f;
        targetPitch = static_cast<float>(start.note) + start.detuneCents * 0.01f;
        currentPitch = start.glideFrom >= 0 ? static_cast<float>(start.glideFrom) + start.detuneCents * 0.01f : targetPitch;
        glideSpan = std::abs(targetPitch - currentPitch);
        cellDone = 0; // the note's cells start here
        pitchSliding = false; // a note from silence starts at its pitch
        noteRandom = nextRandom();
        lfoRestartPending = true;
        lfoRestartOverSound = false;
        lfoRateScale = { 1.0f, 1.0f };
        vcaSnap = true;
        accentLevelPrimed = false; // D588

        NoteContext context;
        context.noteNumber = start.note;
        context.velocity = start.velocity;
        context.glideFromNote = start.glideFrom;
        context.unisonIndex = start.unisonIndex;
        context.unisonCount = start.unisonCount;
        context.fromArp = start.fromArp;
        for (auto& g : generators)
            g.slot.noteOn(context);
        for (auto& p : processors)
            p.slot.noteOn(context);

        startEnvelopes(noteStartOffsets(base, start, noteRandom));
    }

    void Voice::retarget(int noteNumber, float detuneCents, bool glide) noexcept
    {
        targetPitch = static_cast<float>(noteNumber) + detuneCents * 0.01f;
        // With no glide the sounding voice still slides, over 2 ms in short steps: in one sub-block its waves would
        // keep their phase and turn a corner (audit M3; CoolSynth's D432, D433).
        pitchSliding = ! glide && targetPitch != currentPitch;
        glideSpan = std::abs(targetPitch - currentPitch);
        cellDone = 0; // the glide's cells start here
    }

    void Voice::applySettings(const VoiceSettings& settings) noexcept
    {
        for (std::size_t i = 0; i < generators.size(); ++i)
        {
            auto& g = generators[i];
            const auto& s = settings.generators[i];
            const int type = std::clamp(s.type, 0, GeneratorSlot::typeCount - 1);
            // Switched off, the slot plays the Off type: its type crossfade takes it out and back without a click (D415).
            const int played = s.on ? type : generatorType::off;
            const bool typeChanging = played != g.slot.typeIndex();
            if (typeChanging)
                g.slot.requestType(played);
            const auto& d = GeneratorSlot::typeTable().descriptor(type);
            ListChange list = ListChange::atOnce;
            for (int k = 0; k < maxSlotParameters; ++k)
            {
                const float target = std::clamp(s.p[static_cast<std::size_t>(k)], 0.0f, 1.0f);
                if (! typeChanging && played == type && target != g.base.target(k) && list == ListChange::atOnce)
                    list = listChange(true, type, k);
                g.base.setTarget(k, target);
                // A choice jumps, never slides through the options in between (D151); at a type change every value
                // does, so the incoming type starts at its own values, not gliding from the old type's (audit C2).
                if (typeChanging || d.params[static_cast<std::size_t>(k)].unit == Unit::choice)
                    g.base.snap(k);
            }
            if (list != ListChange::atOnce)
                g.slot.requestRestart(list == ListChange::crossfade);
            g.base.setLevelTarget(s.level);
            g.base.setPanTarget(s.pan);
            g.base.setPitchTarget(s.pitchSemitones);
            g.base.setAmountTarget(s.combineAmount);
            g.combineWanted = i == 0 ? Combine::off : s.combine;
        }

        for (std::size_t i = 0; i < processors.size(); ++i)
        {
            auto& p = processors[i];
            const auto& s = settings.processors[i];
            const int type = std::clamp(s.type, 0, ProcessorSlot::typeCount - 1);
            const int played = s.on ? type : processorType::off; // passed by, through the type crossfade (D415)
            const bool typeChanging = played != p.slot.typeIndex();
            if (typeChanging)
                p.slot.requestType(played);
            const auto& d = ProcessorSlot::typeTable().descriptor(type);
            ListChange list = ListChange::atOnce;
            for (int k = 0; k < maxSlotParameters; ++k)
            {
                const float target = std::clamp(s.p[static_cast<std::size_t>(k)], 0.0f, 1.0f);
                if (! typeChanging && played == type && target != p.base.target(k) && list == ListChange::atOnce)
                    list = listChange(false, type, k);
                p.base.setTarget(k, target);
                if (typeChanging || d.params[static_cast<std::size_t>(k)].unit == Unit::choice)
                    p.base.snap(k); // a choice jumps (D151); every value at a type change (audit C2)
            }
            if (list != ListChange::atOnce)
                p.slot.requestRestart(list == ListChange::crossfade);
        }

        noteSlotCount = 0;
        for (int i = 0; i < settings.matrix.count; ++i)
            if (const int d = settings.matrix.slots[static_cast<std::size_t>(i)].destination;
                modDestination::isEnvelopeTime(d) || d == modDestination::accent)
                noteSlots[static_cast<std::size_t>(noteSlotCount++)] = settings.matrix.slots[static_cast<std::size_t>(i)];

        accentAmount = std::clamp(settings.accentAmount, 0.0f, 1.0f); // D588
        env2DecaySeconds = settings.envelopes[1].decay * settings.envelopes[1].times;
        for (std::size_t i = 0; i < envelopes.size(); ++i)
        {
            auto parameters = settings.envelopes[i];
            if (i == 0)
            {
                // The amplifier never switches on or off in less than a click-free time.
                parameters.attack = std::max(parameters.attack, minAmpAttackSeconds);
                parameters.release = std::max(parameters.release, minAmpReleaseSeconds);
            }
            if (! (parameters == appliedEnvelopes[i]))
            {
                envelopes[i].setParameters(parameters);
                appliedEnvelopes[i] = parameters;
            }
        }
    }

    void Voice::snapToSettings() noexcept
    {
        for (auto& g : generators)
        {
            g.slot.switchTypeNow();
            g.base.snapToTargets();
            g.mixedLevel = g.base.levelValue();
            g.combinePlayed = g.combineWanted; // a fresh note starts in its mode, all in
            g.combineWet = 1.0f;
        }
        for (auto& p : processors)
        {
            p.slot.switchTypeNow();
            p.base.snapToTargets();
        }
    }

    void Voice::render(float* left, float* right, int numSamples, const VoiceSettings& settings, const VoiceGlobals& globals) noexcept
    {
        if (! isActive())
            return;

        applySettings(settings);
        if (pending && stealRemaining == 0)
            startPendingNote(globals);

        int done = 0;
        while (done < numSamples && isActive())
        {
            // A cell starts where the last one ended, at the note, a glide or a steal; never at the host's block. Short
            // ones while the pitch slides or glides, so it moves glideStepSemitones at most at a time (TODO 48).
            if (cellDone == 0 || cellDone >= cellLength)
            {
                int length = maxSubBlock;
                if (stealRemaining > 0)
                    length = std::min(length, stealRemaining);
                if (pitchSliding || currentPitch != targetPitch)
                    length = std::min(length, pitchSliding ? pitchSlideSubBlock : glideSubBlock(settings));
                cellLength = length;
                cellDone = 0;
                beginCell(done, length, settings, globals);
            }
            const int n = std::min(cellLength - cellDone, numSamples - done);

            renderPiece(left + done, right + done, done, n, settings, globals);
            cellDone += n;
            done += n;

            if (releaseWaiting && std::none_of(generators.begin(), generators.end(), [](const auto& g) { return g.slot.holdsRelease(); }))
                releaseNow(); // the slice has played to its end (D207)

            if (stealRemaining > 0)
            {
                stealRemaining -= n;
                if (stealRemaining == 0 && fadingOut)
                {
                    fadingOut = false; // faded out to make time (D222): the voice is free
                    for (auto& e : envelopes)
                        e.reset();
                    break;
                }
                if (stealRemaining == 0)
                    startPendingNote(globals); // the old note is silent now: start the waiting one from a clean slate
            }
            else
            {
                // A released note whose recordings have ended: once it has been silent long enough, the voice is
                // free, not held through the rest of a long release (TODO 10).
                silentSamples = lastSubBlockPeak < kEndedLevel ? silentSamples + n : 0;
                if (released && ! releaseWaiting && ! pending && silentSamples >= static_cast<int>(kEndedAfterSeconds * sampleRate)
                    && canEndEarly(settings))
                {
                    for (auto& e : envelopes)
                        e.reset();
                    break;
                }
            }
        }
    }

    bool Voice::canEndEarly(const VoiceSettings& settings) const noexcept
    {
        // Every generator silent until a new note: a one-shot recording that has ended, or an empty slot.
        for (const auto& g : generators)
            if (! g.slot.silentUntilNextNote())
                return false;
        // Nothing that could sound again by itself: a ladder sings from its noise floor once its resonance reaches
        // the oscillation point, so a ladder at or past it, or with its resonance on the matrix, keeps the voice.
        // The other processors only ring down (the SVF's Q stops at 40, the comb's feedback at 0.98).
        for (std::size_t j = 0; j < processors.size(); ++j)
        {
            const auto& p = processors[j];
            if (! p.slot.typeSettled())
                return false;
            if (p.slot.typeIndex() != processorType::ladder && settings.processors[j].type != processorType::ladder)
                continue;
            if (settings.processors[j].p[LadderProcessor::resonance] >= LadderProcessor::oscillationResonance)
                return false;
            const int resonance = modDestination::processorParameter(static_cast<int>(j), LadderProcessor::resonance);
            for (int i = 0; i < settings.matrix.count; ++i)
                if (settings.matrix.slots[static_cast<std::size_t>(i)].destination == resonance)
                    return false;
            if (hostOffsets.at(resonance) > 0.0f) // the host raising it (0.30.0) as a row would
                return false;
        }
        return true;
    }

    void Voice::beginCell(int offset, int length, const VoiceSettings& settings, const VoiceGlobals& globals) noexcept
    {
        if (lfoRestartPending)
        {
            for (std::size_t i = 0; i < lfos.size(); ++i)
                lfos[i].restart(settings.lfos[i], lfoRestartOverSound);
            lfoRestartPending = false;
        }

        advancePitch(length, settings);
        advanceDrift(length);

        // The envelopes and the LFOs as one sub-block of the cell's length reads them, from copies: the voice's own move
        // sample by sample with the pieces (renderPiece), so a key let go inside a cell releases at its own sample.
        const int held = std::min(envelopeHold, length);
        Envelope ampAhead = envelopes[0], env2Ahead = envelopes[1], env3Ahead = envelopes[2];
        const float ampAtEnd = held < length ? ampAhead.advance(length - held) : 0.0f;
        const float env2 = env2Ahead.advance(length - held);
        const float env3 = env3Ahead.advance(length - held);

        // Sources: the part's, its per-sub-block frame, then this voice's own.
        sources = globals.sources;
        float brightness = settings.brightness;
        if (globals.frames != nullptr && globals.frameCount > 0)
        {
            const auto& frame = globals.frames[std::min((globals.frameCarried + offset) / maxSubBlock, globals.frameCount - 1)];
            for (std::size_t k = 0; k < trackedGlobalSources.size(); ++k)
                sources.set(trackedGlobalSources[k], frame.values[k]);
            brightness = frame.brightness; // smoothed by the part, so a jump of the knob cannot click (D261)
        }

        // Key pressure (the larger of the whole keyboard's and this key's own), the expression pedal and the mod wheel,
        // smoothed over about 10 ms: they arrive in 128 steps at uneven times, and a step on the loudness would click
        // (the wheel since the click fixes, audit L10).
        const float pressureTarget = std::max(std::clamp(globals.channelPressure, 0.0f, 1.0f), polyPressure);
        const float expressionTarget = std::clamp(globals.expression, 0.0f, 1.0f);
        const float wheelTarget = std::clamp(globals.sources.get(ModSource::wheel), 0.0f, 1.0f);
        if (! pressurePrimed)
        {
            pressureValue = pressureTarget;
            expressionValue = expressionTarget;
            wheelValue = wheelTarget;
            pressurePrimed = true;
        }
        else
        {
            const float follow = 1.0f - std::exp(-static_cast<float>(length) / (pressureSmoothingSeconds * sampleRate));
            pressureValue += (pressureTarget - pressureValue) * follow;
            expressionValue += (expressionTarget - expressionValue) * follow;
            wheelValue += (wheelTarget - wheelValue) * follow;
        }
        sources.set(ModSource::wheel, wheelValue);

        LfoClock clock = globals.clock;
        clock.ppq += static_cast<double>(offset) * globals.ppqPerSample;
        const float wheelAmount = std::clamp(settings.wheelToLfo1, 0.0f, 1.0f);
        const float lfo1Depth = 1.0f - wheelAmount + wheelAmount * wheelValue;
        cellLfoRateScale = lfoRateScale;
        Lfo lfo1Ahead = lfos[0], lfo2Ahead = lfos[1];
        sources.set(ModSource::lfo1, lfo1Depth * lfo1Ahead.advance(length, settings.lfos[0], clock, lfoRateScale[0]));
        sources.set(ModSource::lfo2, lfo2Ahead.advance(length, settings.lfos[1], clock, lfoRateScale[1]));

        sources.set(ModSource::velocity, note.velocity);
        sources.set(ModSource::releaseVelocity, releaseVelocity);
        sources.set(ModSource::key, std::clamp((static_cast<float>(note.note) - 60.0f) / 64.0f, -1.0f, 1.0f));
        sources.set(ModSource::noteRandom, noteRandom);
        sources.set(ModSource::drift, driftValue);

        sources.set(ModSource::aftertouch, pressureValue);
        sources.set(ModSource::expression, expressionValue);
        sources.set(ModSource::env1, ampAtEnd);
        sources.set(ModSource::env2, env2);
        sources.set(ModSource::env3, env3);

        evaluateMatrix(settings.matrix, sources, matrixOffsets);
        // The host's modulation (0.30.0): its layer's and its note's offsets, summed as one more row; none, none read
        hostTable = globals.host;
        hostLayer = globals.layer;
        followHost(note.hostNote, length, false);
        if (! hostOffsets.idle())
            hostOffsets.addTo(matrixOffsets);

        // The Accent amount with the Matrix's Accent rows (0.23.0); with none, the layer's own, bit for bit.
        accentNow = matrixOffsets.accent == 0.0f ? accentAmount : std::clamp(accentAmount + matrixOffsets.accent, 0.0f, 1.0f);

        // An accented note (D588) sends more of Env 2: EG int times 1 + accentEnvelopeGain x amount x its build-up.
        // Towards pitch EG int goes through its square law first (0.23.0, egIntPitchCurve), the cutoff in a line.
        float egInt = settings.env2ToP1;
        float egPitch = egIntPitchCurve(settings.env2ToP1);
        if (note.accent && accentNow > 0.0f)
        {
            const float accentGain = 1.0f + accentEnvelopeGain * accentNow * note.accentBuild;
            egInt *= accentGain;
            egPitch *= accentGain;
        }

        // EG int's Target (CoolSynth's D582, the Korg minilogue xd's EG): Env 2 times env2ToP1 on the cutoff of every
        // filter slot with one (below; 0.31.0, before only P1's first parameter whatever its type), or on the pitch as a
        // matrix row of that amount would put it: every generator's own pitch, so a source that does not follow the keys
        // moves too, or both together.
        float cutoffWeight = 1.0f;
        {
            const int target = std::clamp(settings.env2Target, 0, env2Target::count - 1);
            if (! env2WeightsPrimed)
            {
                env2Weights = {};
                env2Weights[static_cast<std::size_t>(target)] = 1.0f;
                env2WeightsPrimed = true;
            }
            else
            {
                const float step = static_cast<float>(length) / (env2TargetGlideSeconds * static_cast<float>(sampleRate));
                for (int k = 0; k < env2Target::count; ++k)
                {
                    auto& w = env2Weights[static_cast<std::size_t>(k)];
                    w = k == target ? std::min(1.0f, w + step) : std::max(0.0f, w - step);
                }
            }
            const float semitones = egPitch * env2 * matrixPitchSemitones;
            const float both = env2Weights[env2Target::cutoffPitch];
            if (const float all = env2Weights[env2Target::pitch] + both; all > 0.0f)
                for (auto& g : matrixOffsets.generators)
                    g.pitchSemitones += all * semitones;
            cutoffWeight = both > 0.0f ? env2Weights[env2Target::cutoff] + both : env2Weights[env2Target::cutoff];
        }

        for (std::size_t i = 0; i < lfoRateScale.size(); ++i)
            lfoRateScale[i] = std::exp2(std::clamp(matrixOffsets.lfoRateOctaves[i], -8.0f, 8.0f));

        const float pitch = currentPitch + globals.bendSemitones + driftValue * settings.driftCents * 0.01f
                            + std::clamp(matrixOffsets.pitchSemitones, -SlotBase::pitchSpanSemitones, SlotBase::pitchSpanSemitones);
        const float noteHz = dsp::pitchToHz(pitch);

        // The VCA ramps across the cell from the previous cell's gain, so a gating LFO does not click.
        float vcaTarget = std::clamp(1.0f + matrixOffsets.vca, 0.0f, 1.0f);
        // An accent (D588) raises the level; a slid-into note's change glides over accentLevelSeconds.
        {
            const float wanted = accentLevelTarget();
            if (! accentLevelPrimed)
            {
                accentLevel = wanted;
                accentLevelPrimed = true;
            }
            else if (accentLevel != wanted)
            {
                const float most = static_cast<float>(length) / (accentLevelSeconds * sampleRate);
                accentLevel += std::clamp(wanted - accentLevel, -most, most);
            }
            if (accentLevel != 1.0f)
                vcaTarget *= accentLevel;
        }
        cellVcaFrom = vcaSnap ? vcaTarget : vcaGain;
        vcaSnap = false;
        vcaGain = vcaTarget;
        cellVcaStep = (vcaTarget - cellVcaFrom) / static_cast<float>(length);

        // The first Grain slot set to Live gets the voice's recording of the generator before it.
        cellLiveSlot = generators.size();
        for (std::size_t i = 1; i < generators.size() && cellLiveSlot == generators.size(); ++i)
            if (settings.generators[i].type == generatorType::grain && settings.generators[i].combine == Combine::live)
                cellLiveSlot = i;

        for (std::size_t i = 0; i < generators.size(); ++i)
        {
            auto& g = generators[i];
            const auto& gs = settings.generators[i];

            g.base.step(length);
            g.slot.beginSubBlock(); // a type coming in is given its own values from its first sub-block (audit C2)
            SlotOffsets offsets = matrixOffsets.generators[i];
            offsets.pan += note.pan + matrixOffsets.pan;
            SlotParams params = buildSlotParams(g.slot.descriptor(), g.base, offsets);
            if (globals.live)
            {
                keepLiveSlot(liveSlots[i], gs.on ? params
                                                 : buildSlotParams(GeneratorSlot::descriptorFor(std::clamp(gs.type, 0, GeneratorSlot::typeCount - 1)),
                                                                   g.base, offsets)); // switched off: its own type's values
                // Its own pan in use, for its knob (WP10): without the voice's place and the layer's pan route.
                liveSlots[i].pan = std::clamp(g.base.panValue() + matrixOffsets.generators[i].pan, -1.0f, 1.0f);
            }
            params.frequencyHz = dsp::pitchToHz((gs.keyTrack ? pitch : 60.0f) + params.pitchSemitones);
            // A combine mode switched under the note (audit L3): ring, AM and FM go out and come in through their
            // amount over combineFadeSeconds each, ramped per sample by the generator; sync and live switch at once.
            if (g.combineWanted != g.combinePlayed)
            {
                if (combineFades(g.combinePlayed) && g.combineWet > 0.0f)
                    g.combineWet = std::max(0.0f, g.combineWet - static_cast<float>(length) / (combineFadeSeconds * sampleRate));
                else
                {
                    g.combinePlayed = g.combineWanted;
                    g.combineWet = combineFades(g.combinePlayed) ? 0.0f : 1.0f;
                }
            }
            else if (g.combineWet < 1.0f)
                g.combineWet = std::min(1.0f, g.combineWet + static_cast<float>(length) / (combineFadeSeconds * sampleRate));
            params.combine = g.combinePlayed;
            if (g.combineWet < 1.0f)
                params.combineAmount *= g.combineWet;
            params.userSound = gs.userSound;
            params.userRootNote = gs.userSound >= 0 ? gs.userRootNote : -1.0f; // Tune Auto
            params.filesMode = gs.filesMode;                                     // a folder's Files
            params.end = std::clamp(gs.end + offsets.end, 0.0f, 1.0f);           // a Sample's End (0.28.0)
            if (gs.userSound >= 0 && gs.userGainDb != 0.0f) // a user's file at its levelling gain (WP10 chunk 11)
                params.level *= std::pow(10.0f, std::clamp(gs.userGainDb, -48.0f, 48.0f) / 20.0f);
            params.cellSamples = length;
            cellGenerators[i] = params;
            cellLevelFrom[i] = g.mixedLevel;
            g.mixedLevel = params.level;
        }

        for (std::size_t j = 0; j < processors.size(); ++j)
        {
            auto& p = processors[j];
            p.base.step(length);
            p.slot.beginSubBlock();
            SlotOffsets offsets = matrixOffsets.processors[j];
            // Env Amount towards the cutoff (0.31.0) and Velocity to Cutoff (CoolSynth 0.34.0, D664) move the cutoff of
            // every filter of the layer with one (Ladder, SVF, Diode) in any slot; a slot without a cutoff is not moved
            // (Velocity moved slot 1's first parameter whatever its type before). Every slot adds the two in the order
            // slot 1 always did, so a sound with a filter in slot 1 plays bit for bit.
            const int type = settings.processors[j].type;
            const bool hasCutoff = type == processorType::ladder || type == processorType::svf || type == processorType::diode;
            const float egCutoff = hasCutoff ? egInt * env2 * cutoffWeight : 0.0f;
            if (hasCutoff)
                offsets.p[0] += egCutoff + settings.velocityToP1 * note.velocity;
            // Brightness opens or closes every filter of the sound together (D176); a filter's cutoff is its first
            // parameter, ramped per sample.
            if (hasCutoff)
                offsets.p[0] += brightness;
            const auto& ps = settings.processors[j];
            SlotParams params = buildSlotParams(p.slot.descriptor(), p.base, offsets);
            if (globals.live)
                keepLiveSlot(liveSlots[generators.size() + j],
                             ps.on ? params
                                   : buildSlotParams(ProcessorSlot::descriptorFor(std::clamp(ps.type, 0, ProcessorSlot::typeCount - 1)), p.base,
                                                     offsets)); // switched off: its own type's values
            params.frequencyHz = noteHz;
            params.cellSamples = length;
            cellProcessors[j] = params;
        }
    }

    void Voice::renderPiece(float* left, float* right, int offset, int n, const VoiceSettings& settings, const VoiceGlobals& globals) noexcept
    {
        const int at = cellDone; // where in the cell this piece starts

        // The voice's envelopes and LFOs move with the samples played; beginCell read their cell's values from copies.
        // At a fresh note the envelopes wait while the generators' first samples are still on their way.
        const int held = std::min(envelopeHold, n);
        envelopeHold -= held;
        float* amp = ampBuffer.data();
        for (int s = 0; s < n; ++s)
            amp[s] = s < held ? 0.0f : envelopes[0].getNextSample();
        envelopes[1].advance(n - held);
        envelopes[2].advance(n - held);
        {
            LfoClock clock = globals.clock;
            clock.ppq += static_cast<double>(offset) * globals.ppqPerSample;
            lfos[0].advance(n, settings.lfos[0], clock, cellLfoRateScale[0]);
            lfos[1].advance(n, settings.lfos[1], clock, cellLfoRateScale[1]);
        }

        float* mixL = mixLeft.data();
        float* mixR = mixRight.data();
        std::fill_n(mixL, n, 0.0f);
        std::fill_n(mixR, n, 0.0f);

        const float fadeScale = 1.0f / static_cast<float>(stealTotal);
        const auto gainAt = [&](int s)
        {
            float gain = amp[s] * note.gain * (cellVcaFrom + cellVcaStep * static_cast<float>(at + s + 1));
            if (stealRemaining > 0)
                gain *= static_cast<float>(stealRemaining - 1 - s) * fadeScale;
            return gain;
        };

        // The glass's traces (WP10): each slot's output as heard, at the voice's gain, the two sides' mean; only the voice
        // samples that fall on a host sample, as the buses are at the host's rate.
        float* const* traces = globals.traces;
        const int traceStride = std::max(1, globals.traceStride);
        const int traceFirst = (traceStride - offset % traceStride) % traceStride;
        const int traceAt = (offset + traceFirst) / traceStride; // the host sample of the first
        std::array<float, maxSubBlock> traceGains;
        float* const traceGain = traceGains.data(); // indexed per sample: a plain pointer (D423)
        // The meters and the scope (WP32), read beside the sound only: null unless live.
        float* const stagePeaks = globals.stagePeaks;
        float* const scope = globals.scope != nullptr ? globals.scope + traceAt : nullptr;
        if (traces != nullptr || scope != nullptr)
            for (int s = traceFirst; s < n; s += traceStride)
                traceGain[s] = 0.5f * gainAt(s);

        GeneratorLink previous {};
        for (std::size_t i = 0; i < generators.size(); ++i)
        {
            auto& g = generators[i];
            const auto& gs = settings.generators[i];

            SlotParams params = cellGenerators[i];
            params.cellDone = at;
            params.live = i == cellLiveSlot ? liveBuffer.get() : nullptr;
            params.takeTurn = globals.takeTurn;
            params.folderTurn = globals.folderTurns != nullptr ? globals.folderTurns + i : nullptr;

            g.slot.setLink(params.combine != Combine::off ? previous : GeneratorLink {});
            g.slot.process(g.left.data(), g.right.data(), n, params);
            previous = g.slot.link();

            // The level ramps across the whole cell, from the last cell's.
            const float from = cellLevelFrom[i];
            const float to = params.level;
            if (from <= 0.0f && to <= 0.0f)
                continue;

            const float step = (to - from) / static_cast<float>(cellLength);
            const float start = from + step * static_cast<float>(at);
            float level = start;
            const float* gl = g.left.data();
            const float* gr = g.right.data();
            for (int s = 0; s < n; ++s)
            {
                level += step;
                mixL[s] += gl[s] * level;
                mixR[s] += gr[s] * level;
            }
            if (traces != nullptr && gs.type != generatorType::off)
            {
                float* trace = traces[i] + traceAt;
                for (int s = traceFirst; s < n; s += traceStride)
                    *trace++ += (gl[s] + gr[s]) * (start + step * static_cast<float>(s + 1)) * traceGain[s];
            }
            if (stagePeaks != nullptr && gs.type != generatorType::off)
            {
                // what the sum above added: the generator's peak at the larger end of its level ramp, exact while the
                // level holds (a vector search, WP32's cost)
                const float levelMost = std::max(std::abs(start + step), std::abs(start + step * static_cast<float>(n)));
                stagePeaks[i] = std::max(stagePeaks[i], livePeakOf(gl, gr, n) * levelMost);
            }
            if (scope != nullptr && globals.scopeStage == static_cast<int>(i) && gs.type != generatorType::off)
            {
                float* out = scope;
                for (int s = traceFirst; s < n; s += traceStride)
                    *out++ += (gl[s] + gr[s]) * (start + step * static_cast<float>(s + 1)) * traceGain[s];
            }
        }

        for (std::size_t j = 0; j < processors.size(); ++j)
        {
            auto& p = processors[j];
            const auto& ps = settings.processors[j];
            SlotParams params = cellProcessors[j];
            params.cellDone = at;
            params.modulator = generators.back().slot.link().signal; // generator 3, for a filter that it shakes
            p.slot.process(mixL, mixR, n, params);
            if (traces != nullptr && ps.type != processorType::off)
            {
                float* trace = traces[generators.size() + j] + traceAt;
                for (int s = traceFirst; s < n; s += traceStride)
                    *trace++ += (mixL[s] + mixR[s]) * traceGain[s];
            }
            const auto stage = generators.size() + j;
            if (stagePeaks != nullptr && ps.type != processorType::off)
                stagePeaks[stage] = std::max(stagePeaks[stage], livePeakOf(mixL, mixR, n));
            if (scope != nullptr && globals.scopeStage == static_cast<int>(stage) && ps.type != processorType::off)
            {
                float* out = scope;
                for (int s = traceFirst; s < n; s += traceStride)
                    *out++ += (mixL[s] + mixR[s]) * traceGain[s];
            }
        }
        // The scope on the voice after its Amp: its output as it goes into the part's bus.
        if (scope != nullptr && globals.scopeStage == liveTraceAmp)
        {
            float* out = scope;
            for (int s = traceFirst; s < n; s += traceStride)
                *out++ += (mixL[s] + mixR[s]) * traceGain[s];
        }

        float peak = 0.0f; // this voice's own output, for ending a released one early (TODO 10)
        for (int s = 0; s < n; ++s)
        {
            const float gain = gainAt(s);
            const float outLeft = mixL[s] * gain, outRight = mixR[s] * gain;
            left[s] += outLeft;
            right[s] += outRight;
            peak = std::max(peak, std::max(std::abs(outLeft), std::abs(outRight)));
        }
        lastSubBlockPeak = peak;
    }

    float Voice::scopeHz(int stage, const VoiceSettings& settings) const noexcept
    {
        const auto pitched = [](int type)
        {
            return type != generatorType::off && type != generatorType::noise && type < generatorType::kick; // 11 on: retired, silent
        };
        const float centre = std::pow(2.0f, -note.detuneCents / 1200.0f);
        if (stage >= 0 && stage < static_cast<int>(generators.size()))
        {
            const auto& gs = settings.generators[static_cast<std::size_t>(stage)];
            return pitched(gs.type) ? cellGenerators[static_cast<std::size_t>(stage)].frequencyHz * centre : 0.0f;
        }
        float lowest = 0.0f;
        for (std::size_t i = 0; i < generators.size(); ++i)
        {
            const auto& gs = settings.generators[i];
            const float hz = cellGenerators[i].frequencyHz;
            if (gs.on && gs.keyTrack && pitched(gs.type) && cellGenerators[i].level > 0.0f && hz > 0.0f && (lowest == 0.0f || hz < lowest))
                lowest = hz;
        }
        return lowest * centre;
    }

    void Voice::fillLive(LiveLayer& into) const noexcept
    {
        // Every source but the follower (0.27.0, the last), whose value the record carries in LiveFrame::followers, so the
        // record's older fields keep their places.
        static_assert(std::tuple_size_v<decltype(LiveLayer::sources)> + 1 == static_cast<std::size_t>(ModSources::count)
                      && static_cast<int>(ModSource::follower) == ModSources::count - 1);
        std::copy_n(sources.values.begin(), into.sources.size(), into.sources.begin());
        into.slots = liveSlots;
        into.pitchSemitones = matrixOffsets.pitchSemitones;
        into.loudness = matrixOffsets.vca;
        into.pan = matrixOffsets.pan;
        into.lfoRateOctaves = matrixOffsets.lfoRateOctaves;
        into.envelopeTimeOctaves = matrixOffsets.envelopeTimeOctaves;
        for (std::size_t k = 0; k < envelopes.size(); ++k)
        {
            into.envelopeLevel[k] = envelopes[k].getValue();
            into.envelopeStage[k] = static_cast<std::int32_t>(envelopes[k].getStage());
            into.envelopeProgress[k] = envelopes[k].progress();
            into.envelopePeak[k] = envelopes[k].getPeak();
        }
        for (std::size_t k = 0; k < lfos.size(); ++k)
            into.lfoPhase[k] = static_cast<float>(lfos[k].phaseForTesting());
    }

    void Voice::advancePitch(int n, const VoiceSettings& settings) noexcept
    {
        if (currentPitch == targetPitch)
        {
            pitchSliding = false;
            return;
        }
        if (pitchSliding && glideSpan > 0.0f)
        {
            // the whole jump in pitchSlideSeconds, a straight line in semitones
            const float remaining = targetPitch - currentPitch;
            const float step = glideSpan * static_cast<float>(n) / (pitchSlideSeconds * sampleRate);
            currentPitch = std::abs(remaining) <= step ? targetPitch : currentPitch + std::copysign(step, remaining);
            pitchSliding = currentPitch != targetPitch;
            return;
        }
        const GlideNow glide = glideNow(settings);
        if (glide.seconds <= 0.0f || glideSpan <= 0.0f)
        {
            currentPitch = targetPitch;
            return;
        }
        const float remaining = targetPitch - currentPitch;
        // By rate, the pitch covers an octave in the glide time (an analogue slew: a wider interval takes longer);
        // by time, the whole interval. A downward glide may be slower, as on a Minimoog.
        const float seconds = glide.seconds * (remaining < 0.0f ? std::clamp(glide.downFactor, 0.25f, 4.0f) : 1.0f);
        const float step = (glide.byRate ? 12.0f : glideSpan) * static_cast<float>(n) / (seconds * sampleRate);
        currentPitch = std::abs(remaining) <= step ? targetPitch : currentPitch + std::copysign(step, remaining);
    }

    int Voice::glideSubBlock(const VoiceSettings& settings) const noexcept
    {
        const GlideNow glide = glideNow(settings);
        if (glide.seconds <= 0.0f || glideSpan <= 0.0f)
            return maxSubBlock;
        // The step advancePitch takes, per voice sample.
        const float remaining = targetPitch - currentPitch;
        const float seconds = glide.seconds * (remaining < 0.0f ? std::clamp(glide.downFactor, 0.25f, 4.0f) : 1.0f);
        const float perSample = (glide.byRate ? 12.0f : glideSpan) / (seconds * sampleRate);
        if (perSample <= 0.0f)
            return maxSubBlock;
        // A power of two, so the cells divide the 32-sample grid: a host block of 16 samples or any power of two above
        // (32 voice samples and up) then never cuts a cell that began on that grid, and such hosts play a glide alike.
        const int most = std::clamp(static_cast<int>(glideStepSemitones / perSample), pitchSlideSubBlock, maxSubBlock);
        int cell = pitchSlideSubBlock;
        while (cell * 2 <= most)
            cell *= 2;
        return cell;
    }

    Voice::GlideNow Voice::glideNow(const VoiceSettings& settings) const noexcept
    {
        // A slide (D588): the note's own fixed time, a straight line whatever the interval, the same up and down. With
        // the Matrix's Slide rows (0.23.0) the time is the Slide knob's position (0..1, squared over slideMostSeconds)
        // with the rows' offset, from the last cell; a slide that comes to 0 is Glide's.
        if (note.slideModulated)
        {
            const float position = std::sqrt(std::max(0.0f, note.slideSeconds) / slideMostSeconds) + matrixOffsets.slide;
            const float clamped = std::clamp(position, 0.0f, 1.0f);
            if (const float seconds = slideMostSeconds * clamped * clamped; seconds > 0.0f)
                return { seconds, false, 1.0f };
        }
        else if (note.slideSeconds > 0.0f)
            return { note.slideSeconds, false, 1.0f };
        return { settings.glideSeconds, settings.glideByRate, settings.glideDownFactor };
    }

    void Voice::advanceDrift(int n) noexcept
    {
        driftSamplesToNext -= n;
        if (driftSamplesToNext <= 0)
        {
            driftTarget = nextRandom();
            const float holdSeconds = kDriftMinHoldSeconds + kDriftHoldRangeSeconds * 0.5f * (1.0f + nextRandom());
            driftSamplesToNext = static_cast<int>(holdSeconds * sampleRate);
        }
        const float c = 1.0f - std::exp(-static_cast<float>(n) / (kDriftSmoothingSeconds * sampleRate));
        driftStage += (driftTarget - driftStage) * c;
        driftValue += (driftStage - driftValue) * c;
    }

    float Voice::nextRandom() noexcept
    {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        return static_cast<float>(rng >> 8) * (2.0f / 16777216.0f) - 1.0f;
    }
}
