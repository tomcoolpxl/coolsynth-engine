#include "Part.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace coolsynth::synth::v3
{
    void Part::prepare(double hostSampleRate, int maxBlockSize, std::uint32_t seed, bool oversample, bool high)
    {
        hostRate = std::max(1000.0, hostSampleRate);
        maxBlock = std::max(1, maxBlockSize);
        WavetableBank::instance(); // built here, off the audio thread, before any slot can switch to it
        ChipWaveBank::instance();  // likewise the Chip generator's shapes
        SampleBank::instance();    // likewise the factory samples
        SampleLibrary::instance(); // and the sampled instruments' library (it reads its folder and starts its loader)

        oversampleFactor = oversample ? oversampleFor(hostRate, high) : 1;
        const double voiceRate = hostRate * oversampleFactor;
        // A live grain cloud's recording keeps Standard's rate at High too (half Standard's voice rate), so High does not
        // double its memory: from 4x it is taken down by 4.
        const int standardFactor = oversample ? oversampleFor(hostRate) : 1;
        const int liveDivisor = 2 * oversampleFactor / standardFactor;
        for (std::size_t i = 0; i < voices.size(); ++i)
            voices[i].prepare(voiceRate, seed + static_cast<std::uint32_t>(i) * 7919u, liveDivisor);

        busLeft.assign(static_cast<std::size_t>(maxBlock * oversampleFactor), 0.0f);
        busRight.assign(static_cast<std::size_t>(maxBlock * oversampleFactor), 0.0f);
        traceBus.assign(static_cast<std::size_t>(voiceTraceBuses * maxBlock), 0.0f); // at the host's rate
        for (auto& ring : traceRings)
            ring.prepare(hostRate);
        tracesRunning = false;
        traceSpanSamples = TraceRing::spanFor(48, hostRate); // until a note sounds: two cycles of C3
        frames.assign(static_cast<std::size_t>((maxBlock * oversampleFactor) / Voice::maxSubBlock + 2), {});
        for (std::size_t i = 0; i < globalLfos.size(); ++i)
            globalLfos[i].prepare(voiceRate, seed ^ (0x51ED2700u + static_cast<std::uint32_t>(i)));
        globalEnvelope.setSampleRate(voiceRate);
        appliedGlobalEnvelope.attack = -1.0f; // forces the first apply
        stepModulator.prepare(voiceRate);
        chaos.prepare(voiceRate, seed ^ 0xC4A05000u);
        arpeggiator.prepare(hostRate, seed ^ 0xA4B00000u);
        chordMemory.prepare(hostRate);
        const auto chordCapacity = static_cast<std::size_t>(ChordMemory::maxEventsPerInput * coolsynth::synth::maxEngineEventsPerBlock
                                                            + ChordMemory::maxPending);
        chordEvents.assign(chordCapacity, {});
        chordInputsBefore.assign(chordCapacity, 0);

        // The delay a host hears, to its nearest sample (CoolSynth's D423): the generators' delay at the voice rate,
        // then the decimator's group delay at low frequencies, which is the centre of its impulse response (its first
        // moment over its sum), counted to its output's instant, the later sample of each pair. The impulse
        // response's peak, used before, came 0.8 of a host sample after the sound: 3 reported for 2.2 played.
        double voiceDelay = VaGenerator::latencySamples;
        if (oversampleFactor == 2)
        {
            double moment = 0.0, sum = 0.0;
            for (int phase = 0; phase < 2; ++phase)
            {
                HalfBandDecimator2x probe;
                for (int k = 0; k < 1024; ++k)
                {
                    const double h = probe.process(k == 0 && phase == 0 ? 1.0f : 0.0f, k == 0 && phase == 1 ? 1.0f : 0.0f);
                    moment += static_cast<double>(2 * k + 1 - phase) * h; // the voice samples from the impulse to this output
                    sum += h;
                }
            }
            voiceDelay += moment / sum - 1.0;
        }
        else if (oversampleFactor == 4)
        {
            // High quality (0.27.0): the same measure through both stages; an impulse at each of the four voice samples
            // of an output's group, counted to that output's host sample (4 k voice samples after the group's start).
            double moment = 0.0, sum = 0.0;
            for (int phase = 0; phase < 4; ++phase)
            {
                HalfBandDecimator4x probe;
                for (int k = 0; k < 1024; ++k)
                {
                    float four[4] {};
                    if (k == 0)
                        four[phase] = 1.0f;
                    const double h = probe.process(four);
                    moment += static_cast<double>(4 * k + 3 - phase) * h;
                    sum += h;
                }
            }
            voiceDelay += moment / sum - 3.0;
        }
        latency = juce::roundToInt(voiceDelay / oversampleFactor);

        prepared = true;
        reset();
        // Each reset draws the LFOs' first random values anew: the state now, as a fresh part plays, is the one a
        // reseed returns to (D222).
        for (auto& v : voices)
            v.keepAsStart();
        for (auto& l : globalLfos)
            l.keepAsStart();
    }

    void Part::reset() noexcept
    {
        accentCharge = 0.0f; // D588
        for (auto& v : voices)
            v.kill();
        state.fill({});
        heldCount = 0;
        chordMemory.reset();
        arpeggiator.panic();
        arpKeys.reset();
        arpLineStarts = false;
        arpShapeKnown = false;
        chordLearnBefore = false;
        decimatorLeft.reset();
        decimatorRight.reset();
        decimator4Left.reset();
        decimator4Right.reset();
        std::fill(busLeft.begin(), busLeft.end(), 0.0f);
        std::fill(busRight.begin(), busRight.end(), 0.0f);
        bendNormalised = 0.0f;
        wheel = 0.0f;
        channelPressure = 0.0f;
        expressionPedal = 0.0f;
        sustainDown = false;
        previousArpEnabled = false;
        lastNote = -1;
        monoNote = -1;
        monoVoiceCount = 0;
        globals = {};
        globals.host = hostModulation; // the host's table stays (0.30.0); the keys' notes go
        globals.layer = hostLayer;
        keyHostNote.fill(0);
        for (auto& l : globalLfos)
            l.reset();
        globalEnvelope.reset();
        stepModulator.reset();
        chaos.reset();
        macrosPrimed = false;
        frameDone = Voice::maxSubBlock; // the next span begins a frame
        keyIsDown.fill(false);
        keysDown = 0;
        keyPresses.fill(0);
        pressedKeys = 0;
        firstKeyPending = false;
        effectSourceValues = {}; // the effect routes' starting point, as a fresh part's (D222)
    }

    void Part::reseed() noexcept
    {
        accentCharge = 0.0f; // D588: a defined start
        for (auto& v : voices)
            v.reseed();
        for (auto& l : globalLfos)
            l.reseed();
        chaos.reseed();
        arpeggiator.reseed();
        counter = 0;
        takeTurn = 0; // a sampled instrument's takes come round from the first again (D436: Mallet Clocks)
        folderTurns.fill(FolderTurn {}); // a folder's Round Robin and Random from their start again (D224)
    }

    int Part::quietestReleased(float& level) const noexcept
    {
        int best = -1;
        level = std::numeric_limits<float>::max();
        for (std::size_t i = 0; i < voices.size(); ++i)
        {
            const auto& v = voices[i];
            if (! v.isActive() || v.isFadingOut() || state[i].keyDown || state[i].sustained)
                continue;
            const float l = v.ampLevel();
            if (l < level)
            {
                level = l;
                best = static_cast<int>(i);
            }
        }
        return best;
    }

    void Part::fadeOutVoice(int index) noexcept
    {
        if (index < 0 || index >= static_cast<int>(voices.size()))
            return;
        voices[static_cast<std::size_t>(index)].fadeOut();
    }

    bool Part::anyVoiceActive() const noexcept
    {
        for (const auto& v : voices)
            if (v.isActive())
                return true;
        return false;
    }

    void Part::trackKeys(const EngineMidiEvent& event, const PartSettings& settings) noexcept
    {
        const auto note = static_cast<std::size_t>(std::clamp(static_cast<int>(event.noteNumber), 0, 127));
        switch (event.type)
        {
            case EngineMidiEventType::noteOn:
            {
                const bool firstOfPhrase = keysDown == 0;
                if (! keyIsDown[note])
                {
                    keyIsDown[note] = true;
                    ++keysDown;
                }
                if (firstOfPhrase || settings.globalEnvelopeTrigger == GenvTrigger::everyNote)
                    globalEnvelope.noteOn(1.0f, 0.0f);
                break;
            }
            case EngineMidiEventType::noteOff:
                if (keyIsDown[note])
                {
                    keyIsDown[note] = false;
                    --keysDown;
                }
                closeGlobalEnvelopeIfUnheld(settings);
                break;
            case EngineMidiEventType::allNotesOff:
            case EngineMidiEventType::resetControllers:
                keyIsDown.fill(false);
                keysDown = 0;
                globalEnvelope.noteOff();
                break;
            case EngineMidiEventType::allSoundOff:
                keyIsDown.fill(false);
                keysDown = 0;
                globalEnvelope.reset();
                break;
            default:
                break;
        }
    }

    void Part::followPhrase(std::span<const EngineMidiEvent> together, const PartSettings& settings) noexcept
    {
        const bool noneDown = pressedKeys == 0;
        bool pressed = false;
        for (const auto& event : together)
        {
            auto& presses = keyPresses[static_cast<std::size_t>(std::clamp(static_cast<int>(event.noteNumber), 0, 127))];
            switch (event.type)
            {
                case EngineMidiEventType::noteOn:
                    pressed = true;
                    if (presses++ == 0)
                        ++pressedKeys;
                    break;
                case EngineMidiEventType::noteOff:
                    if (presses > 0 && --presses == 0)
                        --pressedKeys;
                    break;
                case EngineMidiEventType::allNotesOff:
                case EngineMidiEventType::resetControllers:
                case EngineMidiEventType::allSoundOff:
                    keyPresses.fill(0);
                    pressedKeys = 0;
                    break;
                default:
                    break;
            }
        }
        // counted only among events on one sample: a held key struck again needs one release, as any key
        for (const auto& event : together)
            if (event.type == EngineMidiEventType::noteOn)
            {
                auto& presses = keyPresses[static_cast<std::size_t>(std::clamp(static_cast<int>(event.noteNumber), 0, 127))];
                presses = std::min(presses, 1);
            }
        // A latched arp's line goes on with every key up: a key given to it starts no phrase for the modulators.
        if (noneDown && pressed && ! (settings.arp.enabled && settings.arp.latch))
            firstKeyPending = true;
    }

    void Part::closeGlobalEnvelopeIfUnheld(const PartSettings& settings) noexcept
    {
        const bool arpHolds = settings.arp.enabled && arpeggiator.getLatchedNoteCountForTesting() > 0;
        if (keysDown == 0 && ! sustainDown && ! arpHolds)
            globalEnvelope.noteOff();
    }

    void Part::fillLive(LiveLayer& into, const PartSettings& settings) const noexcept
    {
        // The newest sounding voice: the active one that last started a note.
        int newest = -1;
        int sounding = 0;
        for (std::size_t i = 0; i < voices.size(); ++i)
        {
            if (! voices[i].isActive())
                continue;
            ++sounding;
            if (newest < 0 || state[i].order > state[static_cast<std::size_t>(newest)].order)
                newest = static_cast<int>(i);
        }
        if (newest >= 0)
            voices[static_cast<std::size_t>(newest)].fillLive(into);
        else
        {
            // None sounds: the layer-wide sources, and what each slot would be given with no modulation.
            std::copy_n(effectSourceValues.values.begin(), into.sources.size(), into.sources.begin()); // the follower's apart (0.27.0)
            const auto baseOf = [](const ModuleDescriptor& d, const SlotBase& base)
            {
                LiveSlot slot;
                keepLiveSlot(slot, buildSlotParams(d, base, SlotOffsets {}));
                return slot;
            };
            for (std::size_t i = 0; i < settings.voice.generators.size(); ++i)
            {
                const auto& s = settings.voice.generators[i];
                SlotBase base;
                for (int k = 0; k < maxSlotParameters; ++k)
                    base.setTarget(k, s.p[static_cast<std::size_t>(k)]);
                base.setLevelTarget(s.level);
                base.setPanTarget(s.pan);
                base.setPitchTarget(s.pitchSemitones);
                base.setAmountTarget(s.combineAmount);
                base.snapToTargets();
                into.slots[i] = baseOf(GeneratorSlot::typeTable().descriptor(std::clamp(s.type, 0, GeneratorSlot::typeCount - 1)), base);
            }
            for (std::size_t j = 0; j < settings.voice.processors.size(); ++j)
            {
                const auto& s = settings.voice.processors[j];
                SlotBase base;
                for (int k = 0; k < maxSlotParameters; ++k)
                    base.setTarget(k, s.p[static_cast<std::size_t>(k)]);
                base.snapToTargets();
                into.slots[settings.voice.generators.size() + j]
                    = baseOf(ProcessorSlot::typeTable().descriptor(std::clamp(s.type, 0, ProcessorSlot::typeCount - 1)), base);
            }
        }
        for (std::size_t k = 0; k < globalLfos.size(); ++k)
            into.globalLfoPhase[k] = static_cast<float>(globalLfos[k].phaseForTesting());
        into.globalEnvelope = globalEnvelope.getValue();
        into.globalEnvelopeStage = static_cast<std::int32_t>(globalEnvelope.getStage());
        into.globalEnvelopeProgress = globalEnvelope.progress();
        into.globalEnvelopePeak = globalEnvelope.getPeak();
        const int length = std::clamp(settings.step.length, 1, stepCount);
        into.stepPosition = static_cast<std::int32_t>(static_cast<long long>(std::floor(stepModulator.positionForTesting())) % length);
        into.voices = sounding;
    }

    void Part::snapshotTraces(std::array<LiveTrace, liveLayerTraces>& into, const PartSettings& settings) const noexcept
    {
        // A filled slot's and the Amp's; an empty slot's, and all while the part has not rendered, are zero.
        for (int k = 0; k <= voiceTraceBuses; ++k)
        {
            auto& trace = into[static_cast<std::size_t>(k)];
            const bool filled = k == liveTraceAmp
                                || (k < generatorSlotCount ? settings.voice.generators[static_cast<std::size_t>(k)].type
                                                           : settings.voice.processors[static_cast<std::size_t>(k - generatorSlotCount)].type) != 0;
            if (tracesRunning && filled)
                traceRings[static_cast<std::size_t>(k)].snapshot(traceSpanSamples, trace);
            else
                trace = {};
        }
    }

    int Part::activeVoiceCountForTesting() const noexcept
    {
        int count = 0;
        for (const auto& v : voices)
            count += v.isActive() ? 1 : 0;
        return count;
    }

    void Part::render(float* left,
                      float* right,
                      int numSamples,
                      std::span<const EngineMidiEvent> events,
                      const PartSettings& settings,
                      const EngineTransportInfo& transport,
                      bool live) noexcept
    {
        globals.live = live; // the live tap (LiveTap.h): the voices keep what each slot is given
        if (live)
            scopeRestartAt = -1;
        // The traces (WP10) start again after a block that kept none, so a ring never joins old sound to new.
        if (live && ! tracesRunning)
            for (auto& ring : traceRings)
                ring.restart();
        tracesRunning = live;

        if (! prepared)
        {
            std::fill_n(left, numSamples, 0.0f);
            std::fill_n(right, numSamples, 0.0f);
            return;
        }

        // A sampled instrument is asked for as soon as the patch names it, not at its first note:
        // reading it into memory takes a moment, and the asking is all it takes to start that.
        for (const auto& generator : settings.voice.generators)
        {
            if (generator.type != generatorType::sample)
                continue;
            const auto& d = SampleGenerator::descriptor();
            const int which = static_cast<int>(std::lround(descriptorToUnits(d.params[SampleGenerator::sample], generator.p[SampleGenerator::sample])));
            if (which >= SampleGenerator::firstInstrument)
            {
                const int style = static_cast<int>(std::lround(descriptorToUnits(d.params[SampleGenerator::style], generator.p[SampleGenerator::style])));
                (void) SampleLibrary::instance().request(which - SampleGenerator::firstInstrument, style);
            }
        }

        if (settings.playMode != currentMode)
        {
            // A different play mode owns the voices differently: let everything ring out and start clean.
            releaseAll();
            currentMode = settings.playMode;
        }

        std::size_t first = 0;
        for (int chunkStart = 0; chunkStart < numSamples; chunkStart += maxBlock)
        {
            const int n = std::min(maxBlock, numSamples - chunkStart);
            std::size_t last = first;
            while (last < events.size() && events[last].sampleOffset < chunkStart + n)
                ++last;
            renderChunk(left + chunkStart, right + chunkStart, n, events.subspan(first, last - first), chunkStart, settings, transport);
            first = last;
        }
    }

    void Part::renderChunk(float* left, float* right, int n, std::span<const EngineMidiEvent> events, int offsetBase,
                           const PartSettings& settings, const EngineTransportInfo& transport) noexcept
    {
        const int voiceSamples = n * oversampleFactor;
        std::fill_n(busLeft.data(), voiceSamples, 0.0f);
        std::fill_n(busRight.data(), voiceSamples, 0.0f);
        const auto traceBusOf = [this](int slot) { return traceBus.data() + static_cast<std::size_t>(slot * maxBlock); };
        if (globals.live)
        {
            for (int k = 0; k < voiceTraceBuses; ++k)
                std::fill_n(traceBusOf(k), n, 0.0f);
            chunkBase = offsetBase;
        }
        updateGlobals(settings);

        const bool hostTempo = transport.hostHasTempo && transport.hostBpm > 0.0;
        chunkClock.bpm = hostTempo ? transport.hostBpm : std::clamp(static_cast<double>(settings.arp.internalTempoBpm), 20.0, 400.0);
        chunkClock.playing = hostTempo && transport.hostHasPpq && transport.hostIsPlaying;
        ppqPerHostSample = chunkClock.bpm / 60.0 / hostRate;
        chunkClock.ppq = transport.hostPpqAtBlockStart + static_cast<double>(offsetBase) * ppqPerHostSample;

        // The global envelope reads this block's settings before any of its events can start it.
        auto genvParameters = settings.globalEnvelope;
        genvParameters.velocitySensitivity = 0.0f;
        genvParameters.keyTimeTracking = 0.0f;
        if (settings.globalEnvelopeSync)
        {
            const float scale = static_cast<float>(120.0 / std::max(1.0, chunkClock.bpm));
            genvParameters.delay *= scale;
            genvParameters.attack *= scale;
            genvParameters.hold *= scale;
            genvParameters.decay *= scale;
            genvParameters.release *= scale;
        }
        if (! (genvParameters == appliedGlobalEnvelope))
        {
            globalEnvelope.setParameters(genvParameters);
            appliedGlobalEnvelope = genvParameters;
        }

        const bool arpEnabled = settings.arp.enabled;
        arpeggiator.setParameters(settings.arp);
        arpeggiator.setTransportInfo(transport);
        arpKeys.followLatch(settings.arp.latch);

        if (arpEnabled != previousArpEnabled)
            arpKeys.arpSwitched(arpEnabled);
        if (arpEnabled && ! previousArpEnabled)
        {
            // Keys already down when the arp switches on now belong to it; the voices they started let go.
            for (int i = 0; i < heldCount; ++i)
            {
                const auto& h = held[static_cast<std::size_t>(i)];
                arpeggiator.onNoteOn(h.note, h.velocity, 0, h.audition);
                (h.audition && settings.arp.latch ? arpPhraseGain : arpGain) = h.gain;
            }
            heldCount = 0;
            for (std::size_t i = 0; i < voices.size(); ++i)
                if (state[i].keyDown)
                    releaseVoice(static_cast<int>(i), 0.0f);
            monoVoiceCount = 0;
        }
        previousArpEnabled = arpEnabled;

        // The arp follows a changed chord at once (0.43.0): when the chord's notes change (its type, on or off, a custom
        // chord's notes) the keys down play the new chord and the arp's line is built again from the keys it was given,
        // the walk going on from its place; a step sounding ends by its gate. Not while a chord is being learned, nor
        // without the arp (held chords keep their notes then). With the chord unchanged nothing happens here.
        {
            const ChordShape shape = chordShape(settings.chord);
            const bool changed = arpShapeKnown && (shape.count != arpShape.count || shape.semitones != arpShape.semitones);
            if (changed && arpEnabled && ! settings.chord.learn && ! chordLearnBefore && arpKeys.anything())
            {
                const bool downwards = settings.chord.strumMs < 0.0f;
                std::array<std::uint8_t, maxChordNotes> notes {};
                for (int k = 0; k < 128; ++k) // the keys' host notes leave their old notes for the new
                    if (arpKeys.arpHolds(k))
                        for (int i = 0, count = ChordMemory::notesOf(k, arpShape, downwards, notes); i < count; ++i)
                            keyHostNote[notes[static_cast<std::size_t>(i)]] = 0;
                chordMemory.revoice(settings.chord);
                arpKeys.rebuild(arpeggiator, shape, downwards, settings.arp.latch);
                for (int k = 0; k < 128; ++k)
                    if (arpKeys.arpHolds(k))
                        for (int i = 0, count = ChordMemory::notesOf(k, shape, downwards, notes); i < count; ++i)
                            keyHostNote[notes[static_cast<std::size_t>(i)]] = arpKeys.arpHostNote(k);
            }
            arpShape = shape;
            arpShapeKnown = true;
            chordLearnBefore = settings.chord.learn;
        }

        // The line of the sound before (startArpLine), after Hold and the switch above, which empty a line, and before
        // this block's keys, which start a new one.
        if (std::exchange(arpLineStarts, false) && arpEnabled && settings.arp.latch && ! arpKeys.anything())
        {
            arpKeys.takeLine(arpLineToStart);
            arpKeys.rebuild(arpeggiator, arpShape, settings.chord.strumMs < 0.0f, true);
            arpeggiator.startLine();
            arpGain = arpLineGain;
            globalEnvelope.noteOn(1.0f, 0.0f); // open while the arp holds the line, as its keys left it
        }

        // Chord memory first: from here on the notes are what the keys play, offsets relative to the chunk.
        const int chordCount = chordMemory.process(events, offsetBase, n, settings.chord, chordEvents, chordInputsBefore);
        const std::span<const EngineMidiEvent> played(chordEvents.data(), static_cast<std::size_t>(chordCount));
        arpKeys.follow(events, arpEnabled);

        // Note-ons reach the arp before it generates this block's steps, note-offs after. Each brings its own sample: a
        // step never plays a key before it went down, and the first key on the arp's own clock starts the clock there
        // (CoolSynth's D416).
        if (arpEnabled)
            for (const auto& event : played)
                if (event.type == EngineMidiEventType::noteOn)
                {
                    keyHostNote[event.noteNumber & 127u] = event.hostNote; // its steps belong to it (0.30.0)
                    arpeggiator.onNoteOn(static_cast<int>(event.noteNumber), std::clamp(event.value, 0.0f, 1.0f),
                                         std::clamp(event.sampleOffset, 0, n - 1), event.audition);
                    (event.audition && settings.arp.latch ? arpPhraseGain : arpGain) = event.gain; // the line keeps its own (D719)
                }

        std::array<EngineMidiEvent, coolsynth::synth::maxArpEventsPerBlock> arpEvents {};
        const int arpCount = arpeggiator.generateEventsForBlock(n, hostRate, arpEvents.data(), static_cast<int>(arpEvents.size()));
        // The arp's steps play at the share of the last key it was given in a velocity split (D190); 1 otherwise.
        for (int i = 0; i < arpCount; ++i)
            arpEvents[static_cast<std::size_t>(i)].gain = arpeggiator.playsPhrase() ? arpPhraseGain : arpGain;

        if (arpEnabled)
        {
            // A key ended and struck again in the same block (a DAW clip repeating a chord: the old note's end and the
            // new press on one sample) stays held: its end is skipped when the same key goes down again at or after it,
            // since the press already reached the arp above. The key's host note is then the new press's (0.31.0).
            const auto pressedAgainAfter = [&played](std::size_t at, unsigned noteNumber) noexcept
            {
                for (std::size_t k = at + 1; k < played.size(); ++k)
                    if (played[k].type == EngineMidiEventType::noteOn && played[k].noteNumber == noteNumber)
                        return true;
                return false;
            };
            for (std::size_t at = 0; at < played.size(); ++at)
            {
                const auto& event = played[at];
                switch (event.type)
                {
                    case EngineMidiEventType::noteOff:
                        if (pressedAgainAfter(at, event.noteNumber))
                            break;
                        arpeggiator.onNoteOff(static_cast<int>(event.noteNumber));
                        keyHostNote[event.noteNumber & 127u] = 0;
                        break;
                    case EngineMidiEventType::allNotesOff:
                    case EngineMidiEventType::allSoundOff:
                    case EngineMidiEventType::resetControllers:
                        arpeggiator.onAllNotesOff();
                        if (event.type != EngineMidiEventType::resetControllers)
                            keyHostNote.fill(0);
                        break;
                    default:
                        break;
                }
            }
        }

        // Three streams in time order: the arp's steps, what chord memory plays, and the keys as
        // played, which only the global envelope follows. A key is tracked just before the first
        // event it caused, or at its own offset if it caused none.
        int rendered = 0;
        std::size_t keyIndex = 0;
        std::size_t phraseIndex = 0; // the same keys again, a sample's at once (followPhrase)
        int chordIndex = 0;
        int arpIndex = 0;
        while (keyIndex < events.size() || chordIndex < chordCount || arpIndex < arpCount)
        {
            const int keyOffset = keyIndex < events.size()
                ? std::clamp(events[keyIndex].sampleOffset - offsetBase, 0, n - 1)
                : std::numeric_limits<int>::max();
            const int chordOffset = chordIndex < chordCount
                ? std::clamp(chordEvents[static_cast<std::size_t>(chordIndex)].sampleOffset, 0, n - 1)
                : std::numeric_limits<int>::max();
            const int arpOffset = arpIndex < arpCount
                ? std::clamp(arpEvents[static_cast<std::size_t>(arpIndex)].sampleOffset, 0, n)
                : std::numeric_limits<int>::max();
            const int next = std::min({ keyOffset, chordOffset, arpOffset });
            if (next >= n)
                break;

            if (next > rendered)
            {
                renderSpan(rendered, next - rendered, settings);
                rendered = next;
            }

            // Whether a phrase starts here, from all this sample's keys, before the first note they cause.
            const auto offsetOf = [&](std::size_t i) { return std::clamp(events[i].sampleOffset - offsetBase, 0, n - 1); };
            while (phraseIndex < events.size() && offsetOf(phraseIndex) <= next)
            {
                const auto from = phraseIndex;
                while (phraseIndex < events.size() && offsetOf(phraseIndex) == offsetOf(from))
                    ++phraseIndex;
                followPhrase(events.subspan(from, phraseIndex - from), settings);
            }

            // An arp step's note-off at this offset goes before a coincident note-on.
            if (arpOffset == next)
            {
                handleEvent(arpEvents[static_cast<std::size_t>(arpIndex)], settings);
                ++arpIndex;
            }

            if (chordOffset == next)
            {
                const auto readBefore = static_cast<std::size_t>(chordInputsBefore[static_cast<std::size_t>(chordIndex)]);
                while (keyIndex < std::min(readBefore, events.size()))
                    trackKeys(events[keyIndex++], settings);
                const auto& event = chordEvents[static_cast<std::size_t>(chordIndex++)];
                const bool isNote = event.type == EngineMidiEventType::noteOn || event.type == EngineMidiEventType::noteOff;
                if (! (arpEnabled && isNote)) // the arp already has it
                    handleEvent(event, settings);
            }
            else if (keyOffset == next)
            {
                trackKeys(events[keyIndex++], settings);
            }
        }

        if (rendered < n)
            renderSpan(rendered, n - rendered, settings);

        float* bl = busLeft.data();
        float* br = busRight.data();
        for (int i = 0; i < voiceSamples; ++i)
        {
            bl[i] *= voiceHeadroom;
            br[i] *= voiceHeadroom;
        }
        if (oversampleFactor == 2)
        {
            decimatorLeft.processBlock(bl, left, n);
            decimatorRight.processBlock(br, right, n);
        }
        else if (oversampleFactor == 4)
        {
            decimator4Left.processBlock(bl, left, n);
            decimator4Right.processBlock(br, right, n);
        }
        else
        {
            std::copy(bl, bl + n, left);
            std::copy(br, br + n, right);
        }

        // The traces (WP10): each slot's bus at the host's rate (every voice sample that falls on one; a picture needs no
        // filter), at the headroom the mix has; the Amp is the layer's output itself. Empty slots keep nothing.
        if (globals.live)
        {
            for (int k = 0; k < voiceTraceBuses; ++k)
            {
                auto& ring = traceRings[static_cast<std::size_t>(k)];
                const int type = k < generatorSlotCount ? settings.voice.generators[static_cast<std::size_t>(k)].type
                                                        : settings.voice.processors[static_cast<std::size_t>(k - generatorSlotCount)].type;
                if (type == 0)
                {
                    ring.restart();
                    continue;
                }
                ring.push(traceBusOf(k), n, voiceHeadroom);
            }
            traceRings[static_cast<std::size_t>(liveTraceAmp)].pushMean(left, right, n);
            int lowest = 128;
            for (const auto& v : voices)
                if (v.isActive())
                    lowest = std::min(lowest, v.currentNote());
            if (lowest < 128)
                traceSpanSamples = TraceRing::spanFor(lowest, hostRate);
        }
    }

    void Part::renderSpan(int start, int count, const PartSettings& settings) noexcept
    {
        const int offset = start * oversampleFactor;
        const int length = count * oversampleFactor;
        if (accentCharge > 0.0f) // the accents' charge runs down with the time played (D588)
        {
            accentCharge *= std::exp(-static_cast<float>(count) / (accentChargeSeconds * static_cast<float>(hostRate)));
            if (accentCharge < 1.0e-4f)
                accentCharge = 0.0f;
        }

        // The global sources for this span, one frame per voice sub-block.
        if (! macrosPrimed)
        {
            macroValues = settings.macros;
            brightnessValue = settings.voice.brightness;
            playedValues = { wheel, channelPressure, expressionPedal };
            macrosPrimed = true;
        }
        const float smoothingSamples = 0.01f * static_cast<float>(hostRate * oversampleFactor); // 10 ms at the voices' rate

        LfoClock clock = chunkClock;
        clock.ppq += static_cast<double>(start) * ppqPerHostSample;
        const double ppqPerVoiceSample = ppqPerHostSample / oversampleFactor;
        // The part's frames lie on one grid of maxSubBlock voice samples that carries on across host blocks and events,
        // as the voices' cells do (TODO 50): each frame's sources are worked out once, at its start, for its whole length,
        // so a host block cut through it changes nothing (the chaos source's steps and its two smoothing stages, which do
        // not add up when split, sounded 60 dB apart between blocks of 17 and 256 in Pressure Reese). frames[0] is the
        // frame this span starts in, perhaps begun in an earlier one; a voice finds its frame by globals.frameCarried.
        const auto beginFrame = [&](int at)
        {
            constexpr int samples = Voice::maxSubBlock;
            LfoClock frameClock = clock;
            frameClock.ppq += static_cast<double>(at) * ppqPerVoiceSample;
            auto& frame = currentFrame;
            const float macroCoefficient = 1.0f - std::exp(-static_cast<float>(samples) / smoothingSamples);
            // Order as in trackedGlobalSources: GLFO1, GLFO2, GENV, STEP, CHAOS, MACRO1..8, FOLLOWER (0.27.0, as the unit
            // set it before this render).
            frame.values[13] = followerNow;
            frame.values[0] = globalLfos[0].advance(samples, settings.globalLfos[0], frameClock);
            frame.values[1] = globalLfos[1].advance(samples, settings.globalLfos[1], frameClock);
            frame.values[2] = globalEnvelope.getValue();
            globalEnvelope.advance(samples);
            frame.values[3] = stepModulator.advance(samples, settings.step, frameClock);
            frame.values[4] = chaos.advance(samples, settings.chaosRateHz);
            for (int k = 0; k < macroCount; ++k)
            {
                auto& value = macroValues[static_cast<std::size_t>(k)];
                value += (std::clamp(settings.macros[static_cast<std::size_t>(k)], 0.0f, 1.0f) - value) * macroCoefficient;
                frame.values[static_cast<std::size_t>(5 + k)] = value;
            }
            // Brightness (knob 7) as the macros: a jump end to end moves every cutoff three octaves, which unsmoothed
            // clicked behind a driven filter (Neuro Growl, D261). At the middle it stays exactly 0.
            brightnessValue += (settings.voice.brightness - brightnessValue) * macroCoefficient;
            frame.brightness = brightnessValue;
            // The wheel, pressure and the pedal as the effects follow them, smoothed alike (audit L10; each voice
            // smooths its own).
            const std::array<float, 3> played { wheel, channelPressure, expressionPedal };
            for (std::size_t k = 0; k < played.size(); ++k)
                playedValues[k] += (played[k] - playedValues[k]) * macroCoefficient;
            // Wheel on GLFO1 (CoolSynth's D582, the panel's Layer LFO 1), the law of the voice's wheelToLfo1: at 0 the LFO
            // as set, at 1 the wheel alone opens it; by the smoothed wheel, for every voice and the effect routes alike.
            // At 0 nothing is multiplied, so a sound without it is the same bit for bit.
            if (const float amount = std::clamp(settings.voice.wheelToGlfo1, 0.0f, 1.0f); amount > 0.0f)
                frame.values[0] *= 1.0f - amount + amount * playedValues[0];
        };
        if (frameDone >= Voice::maxSubBlock)
        {
            beginFrame(0);
            frameDone = 0;
        }
        const int carried = frameDone;
        int frameCount = 0;
        for (int at = 0; at < length && frameCount < static_cast<int>(frames.size());)
        {
            if (frameDone >= Voice::maxSubBlock)
            {
                beginFrame(at);
                frameDone = 0;
            }
            frames[static_cast<std::size_t>(frameCount++)] = currentFrame;
            const int n = std::min(Voice::maxSubBlock - frameDone, length - at);
            frameDone += n;
            at += n;
        }
        // Where the part-wide sources stand at the end of this chunk: the effect routes read them (D179).
        if (frameCount > 0)
        {
            const auto& last = frames[static_cast<std::size_t>(frameCount - 1)];
            for (std::size_t k = 0; k < trackedGlobalSources.size(); ++k)
                effectSourceValues.set(trackedGlobalSources[k], last.values[k]);
        }
        effectSourceValues.set(ModSource::wheel, playedValues[0]);
        effectSourceValues.set(ModSource::bend, bendNormalised);
        effectSourceValues.set(ModSource::aftertouch, playedValues[1]);
        effectSourceValues.set(ModSource::expression, playedValues[2]);

        globals.clock = clock;
        globals.ppqPerSample = ppqPerVoiceSample;
        globals.frames = frames.data();
        globals.frameCount = frameCount;
        globals.frameCarried = carried;
        globals.takeTurn = &takeTurn;
        globals.folderTurns = folderTurns.data();
        // The traces' buses (WP10) from this span on, while live.
        std::array<float*, voiceTraceBuses> spanTraces;
        if (globals.live)
            for (int k = 0; k < voiceTraceBuses; ++k)
                spanTraces[static_cast<std::size_t>(k)] = traceBus.data() + static_cast<std::size_t>(k * maxBlock + start);
        globals.traces = globals.live ? spanTraces.data() : nullptr;
        globals.traceStride = oversampleFactor;
        // The meters and the scope (WP32), while live: every voice keeps its stages' peaks; the newest voice (a unison
        // stack, one order) adds the scope's stage, not while it fades out a stolen note.
        std::uint64_t newestOrder = 0;
        if (globals.live)
        {
            globals.stagePeaks = stagePeaks.data();
            for (std::size_t i = 0; i < voices.size(); ++i)
                if (voices[i].isActive())
                    newestOrder = std::max(newestOrder, state[i].order);
            if (scopeBus != nullptr && newestOrder != scopeOrder)
            {
                scopeRestartAt = chunkBase + start;
                scopeOrder = newestOrder;
            }
        }

        for (std::size_t i = 0; i < voices.size(); ++i)
        {
            auto& v = voices[i];
            if (! v.isActive())
                continue;
            if (globals.live)
            {
                const bool newest = scopeBus != nullptr && scopeStage >= 0 && state[i].order == newestOrder && ! v.isStealing();
                globals.scope = newest ? scopeBus + chunkBase + start : nullptr;
                globals.scopeStage = scopeStage;
            }
            v.render(busLeft.data() + offset, busRight.data() + offset, length, settings.voice, globals);
            if (! v.isActive())
            {
                state[i].keyDown = false;
                state[i].sustained = false;
            }
        }
        globals.traces = nullptr; // the array is this span's
        globals.stagePeaks = nullptr;
        globals.scope = nullptr;
    }

    int Part::newestNote() const noexcept
    {
        int newest = -1;
        for (std::size_t i = 0; i < voices.size(); ++i)
            if (voices[i].isActive() && (newest < 0 || state[i].order > state[static_cast<std::size_t>(newest)].order))
                newest = static_cast<int>(i);
        return newest >= 0 ? voices[static_cast<std::size_t>(newest)].currentNote() : -1;
    }

    float Part::newestHz(int stage, const PartSettings& settings) const noexcept
    {
        int newest = -1;
        for (std::size_t i = 0; i < voices.size(); ++i)
            if (voices[i].isActive() && ! voices[i].isStealing()
                && (newest < 0 || state[i].order > state[static_cast<std::size_t>(newest)].order))
                newest = static_cast<int>(i);
        return newest >= 0 ? voices[static_cast<std::size_t>(newest)].scopeHz(stage, settings.voice) : 0.0f;
    }

    void Part::fillLiveArp(LiveArp& into, LiveArpLoops& loops, int n, const PartSettings& settings) const noexcept
    {
        into = {};
        into.on = settings.arp.enabled ? 1 : 0;
        if (! settings.arp.enabled)
        {
            fillLiveArpLoops(loops, -1);
            return;
        }
        const auto view = arpeggiator.liveView(n, hostRate);
        fillLiveArpLoops(loops, view.noteSlot);
        into.steps = view.steps;
        into.length = view.cycle;
        into.euclidStep = view.euclidSlot;
        into.noteCount = std::min(view.noteCount, liveArpNotes);
        for (int i = 0; i < into.noteCount; ++i)
            into.notes[static_cast<std::size_t>(i)] = static_cast<std::int8_t>(std::clamp(view.notes[static_cast<std::size_t>(i)], 0, 127));
    }

    void Part::fillLiveArpSteps(LiveArpSteps& into, const PartSettings& settings) const noexcept
    {
        into.slot = -1;
        into.notes.fill(-1);
        if (! settings.arp.enabled)
            return;
        const auto view = arpeggiator.liveView(0, hostRate);
        into.slot = view.stepSlot;
        for (std::size_t i = 0; i < into.notes.size(); ++i)
            into.notes[i] = static_cast<std::int8_t>(std::clamp(view.stepNotes[i], -1, 127));
    }

    void Part::fillLiveArpLoops(LiveArpLoops& into, int noteSlot) const noexcept
    {
        into = {};
        const auto loops = arpeggiator.loops();
        const auto bits = [](const std::array<bool, 16>& hits, int length)
        {
            std::uint32_t out = 0;
            for (int i = 0; i < length; ++i)
                if (hits[static_cast<std::size_t>(i)])
                    out |= 1u << i;
            return out;
        };
        into.on = loops.on ? 1 : 0;
        into.triggerLength = loops.triggerLength;
        into.noteLength = loops.noteLength;
        into.triggerHits = bits(loops.trigger, loops.triggerLength);
        into.noteHits = bits(loops.note, loops.noteLength);
        into.noteStep = loops.on ? noteSlot : -1;
    }

    void Part::fillLiveSamplePlaces(std::array<float, 3>& into) const noexcept
    {
        into.fill(-1.0f);
        int newest = -1;
        for (std::size_t i = 0; i < voices.size(); ++i)
            if (voices[i].isActive() && (newest < 0 || state[i].order > state[static_cast<std::size_t>(newest)].order))
                newest = static_cast<int>(i);
        if (newest < 0)
            return;
        for (int s = 0; s < static_cast<int>(into.size()) && s < generatorSlotCount; ++s)
            into[static_cast<std::size_t>(s)] = voices[static_cast<std::size_t>(newest)].samplePlace(s);
    }

    void Part::updateGlobals(const PartSettings& settings) noexcept
    {
        globals.bendSemitones = bendNormalised * std::clamp(settings.bendRangeSemitones, 0.0f, 48.0f) + settings.tuneSemitones;
        globals.sources.set(ModSource::bend, bendNormalised);
        globals.sources.set(ModSource::wheel, wheel);
        // Each voice smooths these two (Voice::pressureSmoothingSeconds); a note starting reads them as they are.
        globals.channelPressure = channelPressure;
        globals.expression = expressionPedal;
        globals.sources.set(ModSource::aftertouch, channelPressure);
        globals.sources.set(ModSource::expression, expressionPedal);
    }

    void Part::handleEvent(const EngineMidiEvent& event, const PartSettings& settings) noexcept
    {
        const int note = static_cast<int>(event.noteNumber);
        // A key's host note (0.30.0), kept while the key is down: the voices it starts, now or when it comes back, hold it
        if (! event.fromArp && note >= 0 && note < 128)
        {
            if (event.type == EngineMidiEventType::noteOn)
                keyHostNote[static_cast<std::size_t>(note)] = event.hostNote;
            else if (event.type == EngineMidiEventType::noteOff)
                keyHostNote[static_cast<std::size_t>(note)] = 0;
        }
        if (event.type == EngineMidiEventType::allNotesOff || event.type == EngineMidiEventType::allSoundOff)
            keyHostNote.fill(0);
        switch (event.type)
        {
            case EngineMidiEventType::noteOn:
            {
                const bool firstKey = std::exchange(firstKeyPending, false);
                if (! anyVoiceActive())
                {
                    // The first note after silence restarts the global LFOs and the step modulator.
                    for (std::size_t k = 0; k < globalLfos.size(); ++k)
                        globalLfos[k].restart(settings.globalLfos[k]);
                    if (settings.step.retrigger)
                        stepModulator.restart();
                    phraseStartPending = true;
                }
                else if (firstKey)
                {
                    // So does the first note of the first key after every key was up, over a release or a pedal that
                    // still rings, for those with Retrigger on (or One Shot, which implies it, as Lfo::restart has it):
                    // keys count, not voices. The LFOs glide there.
                    for (std::size_t k = 0; k < globalLfos.size(); ++k)
                        if (settings.globalLfos[k].retrigger || settings.globalLfos[k].oneShot)
                            globalLfos[k].restartRinging(settings.globalLfos[k]);
                    if (settings.step.retrigger)
                        stepModulator.restart();
                }
                startGain = event.gain; // its share in a velocity split (D190); 1 otherwise
                startAudition = event.audition;
                if (settings.playMode == PlayMode::poly)
                    polyNoteOn(note, std::clamp(event.value, 0.0f, 1.0f), event.fromArp, settings);
                else if (settings.playMode == PlayMode::kit)
                    kitNoteOn(note, std::clamp(event.value, 0.0f, 1.0f), event.fromArp, settings);
                else
                    monoNoteOn(note, std::clamp(event.value, 0.0f, 1.0f), event.fromArp, settings);
                startGain = 1.0f; // a note the part starts on its own (a held key coming back) plays whole
                break;
            }

            case EngineMidiEventType::noteOff:
                if (settings.playMode == PlayMode::poly)
                    polyNoteOff(note, std::clamp(event.value, 0.0f, 1.0f));
                else if (settings.playMode == PlayMode::kit)
                    break; // a drum rings its own length: the key's end means nothing to it
                else
                    monoNoteOff(note, std::clamp(event.value, 0.0f, 1.0f), settings);
                break;

            case EngineMidiEventType::pitchBend:
                bendNormalised = std::clamp(event.value, -1.0f, 1.0f);
                updateGlobals(settings);
                break;

            case EngineMidiEventType::modWheel:
                wheel = std::clamp(event.value, 0.0f, 1.0f);
                updateGlobals(settings);
                break;

            case EngineMidiEventType::channelPressure:
                channelPressure = std::clamp(event.value, 0.0f, 1.0f);
                updateGlobals(settings);
                break;

            case EngineMidiEventType::expression:
                expressionPedal = std::clamp(event.value, 0.0f, 1.0f);
                updateGlobals(settings);
                break;

            case EngineMidiEventType::polyPressure:
                // Every voice on that note: a key held and its release tail, or the stack of a unison note.
                for (auto& v : voices)
                    if (v.isActive() && v.currentNote() == note)
                        v.setPolyPressure(event.value);
                break;

            case EngineMidiEventType::sustainPedal:
            {
                const bool down = event.value >= 0.5f;
                if (down != sustainDown)
                {
                    sustainDown = down;
                    if (! down)
                    {
                        releaseSustained();
                        closeGlobalEnvelopeIfUnheld(settings);
                    }
                }
                break;
            }

            case EngineMidiEventType::allNotesOff:
                releaseAll();
                sustainDown = false;
                break;

            case EngineMidiEventType::allSoundOff:
                // Silence now: voices, the decimators' memory and (through the engine) effect tails.
                for (auto& v : voices)
                    v.kill();
                state.fill({});
                heldCount = 0;
                monoVoiceCount = 0;
                sustainDown = false;
                decimatorLeft.reset();
                decimatorRight.reset();
                decimator4Left.reset();
                decimator4Right.reset();
                soundOffPending = true;
                break;

            case EngineMidiEventType::resetControllers:
                bendNormalised = 0.0f;
                wheel = 0.0f;
                channelPressure = 0.0f;
                expressionPedal = 0.0f;
                for (auto& v : voices)
                    v.setPolyPressure(0.0f);
                updateGlobals(settings);
                if (sustainDown)
                {
                    sustainDown = false;
                    releaseSustained();
                }
                break;
        }
    }

    int Part::glideSource(const PartSettings& settings, bool overlapping) const noexcept
    {
        const bool glide = settings.voice.glideSeconds > 0.0f && lastNote >= 0 && (! settings.glideLegatoOnly || overlapping);
        return glide ? lastNote : -1;
    }

    void Part::markAccent(NoteStart& start, const PartSettings& settings) noexcept
    {
        // Accent on when the layer's amount is up or a Matrix row moves it (0.23.0); a note is accented by its velocity
        // or by the step sequencer's step it falls in having its accent on (0.23.0)
        const float amount = settings.voice.accentAmount;
        if (amount <= 0.0f && ! matrixRoutes(settings.voice.matrix, modDestination::accent))
            return;
        if (start.velocity < settings.voice.accentThreshold - 1.0e-6f && ! stepModulator.accentAt(frameDone, settings.step))
            return;
        start.accent = true;
        start.accentBuild = 1.0f + accentBuildPerCharge * std::min(accentCharge, accentChargeMost);
        accentCharge += 1.0f;
    }

    void Part::polyNoteOn(int note, float velocity, bool fromArp, const PartSettings& settings) noexcept
    {
        const bool overlapping = heldCount > 0;
        addHeld(note, velocity);

        NoteStart start;
        start.note = note;
        start.velocity = velocity;
        start.gain = startGain;
        start.glideFrom = glideSource(settings, overlapping);
        // Slide (D588): a note over a held one glides from it in the slide's fixed time, whatever Glide is.
        // A Matrix row on Slide (0.23.0) makes every overlapping note a slide whose time the row moves.
        const bool slideRouted = matrixRoutes(settings.voice.matrix, modDestination::slide);
        if ((settings.voice.slideSeconds > 0.0f || slideRouted) && overlapping && lastNote >= 0)
        {
            start.glideFrom = lastNote;
            start.slideSeconds = settings.voice.slideSeconds;
            start.slideModulated = slideRouted;
        }
        start.fromArp = fromArp;
        start.hostNote = hostNoteFor(note, fromArp); // 0.30.0
        markAccent(start, settings);
        const auto order = ++counter;

        // A key that is still sounding takes its own voice again, so repeated notes never stack.
        for (std::size_t i = 0; i < voices.size(); ++i)
        {
            if (voices[i].isActive() && state[i].note == note)
            {
                start.pan = settings.voiceSpread * voicePlace(static_cast<int>(i));
                voices[i].retrigger(start);
                state[i] = { note, true, false, order };
                lastNote = note;
                return;
            }
        }

        const int index = pickVoice(std::clamp(settings.polyphony, 1, maxVoices));
        start.pan = settings.voiceSpread * voicePlace(index);
        voices[static_cast<std::size_t>(index)].start(start);
        state[static_cast<std::size_t>(index)] = { note, true, false, order };
        lastNote = note;
    }

    void Part::polyNoteOff(int note, float releaseVelocity) noexcept
    {
        removeHeld(note);
        for (std::size_t i = 0; i < voices.size(); ++i)
        {
            if (! state[i].keyDown || state[i].note != note)
                continue;
            state[i].keyDown = false;
            if (sustainDown)
                state[i].sustained = true;
            else
                voices[i].release(releaseVelocity);
        }
    }

    int Part::pickVoice(int limit) const noexcept
    {
        int best = -1;

        // 1. The silent voice used least recently, so every voice gets its turn.
        std::uint64_t oldest = std::numeric_limits<std::uint64_t>::max();
        for (int i = 0; i < limit; ++i)
        {
            const auto index = static_cast<std::size_t>(i);
            if (! voices[index].isActive() && state[index].order < oldest)
            {
                oldest = state[index].order;
                best = i;
            }
        }
        if (best >= 0)
            return best;

        // 2. The quietest released voice, then 3. the quietest one only the pedal holds.
        for (const bool pedal : { false, true })
        {
            float quietest = std::numeric_limits<float>::max();
            for (int i = 0; i < limit; ++i)
            {
                const auto index = static_cast<std::size_t>(i);
                if (state[index].keyDown || state[index].sustained != pedal)
                    continue;
                const float level = voices[index].ampLevel();
                if (level < quietest)
                {
                    quietest = level;
                    best = i;
                }
            }
            if (best >= 0)
                return best;
        }

        // 4. The oldest held note.
        oldest = std::numeric_limits<std::uint64_t>::max();
        for (int i = 0; i < limit; ++i)
        {
            const auto index = static_cast<std::size_t>(i);
            if (state[index].order < oldest)
            {
                oldest = state[index].order;
                best = i;
            }
        }
        return std::max(0, best);
    }

    void Part::monoNoteOn(int note, float velocity, bool fromArp, const PartSettings& settings) noexcept
    {
        const bool overlapping = heldCount > 0;
        addHeld(note, velocity);
        const int target = priorityNote(settings.keyPriority);
        if (overlapping && target == monoNote)
            return; // a key of lower priority: the sounding note stays
        playMono(target, heldVelocity(target), heldGain(target), overlapping, fromArp, settings);
    }

    void Part::monoNoteOff(int note, float releaseVelocity, const PartSettings& settings) noexcept
    {
        removeHeld(note);
        if (note != monoNote)
            return;

        if (heldCount > 0)
        {
            // Back to the key that now has priority.
            const int target = priorityNote(settings.keyPriority);
            playMono(target, heldVelocity(target), heldGain(target), true, false, settings);
            return;
        }

        for (int i = 0; i < monoVoiceCount; ++i)
        {
            const auto index = static_cast<std::size_t>(i);
            if (! state[index].keyDown)
                continue;
            state[index].keyDown = false;
            if (sustainDown)
                state[index].sustained = true;
            else
                voices[index].release(releaseVelocity);
        }
    }

    void Part::playMono(int note, float velocity, float gain, bool overlapping, bool fromArp, const PartSettings& settings) noexcept
    {
        const int count = settings.playMode == PlayMode::unison ? std::clamp(settings.unisonVoices, 2, maxUnisonVoices) : 1;
        for (int i = count; i < monoVoiceCount; ++i)
            releaseVoice(i, 0.0f);
        monoVoiceCount = count;

        const bool glide = settings.voice.glideSeconds > 0.0f && monoNote >= 0 && (! settings.glideLegatoOnly || overlapping);
        const bool slideRouted = matrixRoutes(settings.voice.matrix, modDestination::slide); // 0.23.0
        const bool slide = (settings.voice.slideSeconds > 0.0f || slideRouted) && monoNote >= 0 && overlapping; // D588: Slide rules here
        NoteStart accent;
        accent.velocity = velocity;
        markAccent(accent, settings); // once for the key, whatever the unison
        const auto order = ++counter;
        for (int i = 0; i < count; ++i)
        {
            const float u = count > 1 ? -1.0f + 2.0f * static_cast<float>(i) / static_cast<float>(count - 1) : 0.0f;
            NoteStart start;
            start.note = note;
            start.velocity = velocity;
            start.gain = gain; // the key's own share: a key coming back plays as it was struck
            start.glideFrom = glide || slide ? monoNote : -1;
            start.slideSeconds = slide ? settings.voice.slideSeconds : 0.0f;
            start.slideModulated = slide && slideRouted;
            start.accent = accent.accent;
            start.accentBuild = accent.accentBuild;
            start.detuneCents = settings.unisonDetuneCents * u * (count > 1 ? 1.0f : 0.0f);
            start.pan = std::clamp(settings.unisonSpread * u, -1.0f, 1.0f);
            start.unisonIndex = i;
            start.unisonCount = count;
            start.fromArp = fromArp;
            start.hostNote = hostNoteFor(note, fromArp); // 0.30.0

            auto& v = voices[static_cast<std::size_t>(i)];
            if (! v.isActive())
                v.start(start);
            else if (settings.playMode == PlayMode::legato && overlapping)
                v.legato(start);
            else
                v.retrigger(start);
            state[static_cast<std::size_t>(i)] = { note, true, false, order };
        }
        monoNote = note;
        lastNote = note;
    }

    void Part::kitNoteOn(int note, float velocity, bool fromArp, const PartSettings& settings) noexcept
    {
        // One voice plays every note: the note strikes it again, and the voice is let go at once, to end when it has
        // rung out (a type that holds the release, D207's slices, holds it while it rings).
        NoteStart start;
        start.note = note;
        start.velocity = velocity;
        start.gain = startGain;
        start.fromArp = fromArp;
        start.hostNote = hostNoteFor(note, fromArp); // 0.30.0
        markAccent(start, settings);
        auto& v = voices[0];
        v.strikeKit(start);
        v.release(0.0f);
        state[0] = { note, false, false, ++counter };
        lastNote = note;
    }

    std::uint32_t Part::hostNoteFor(int note, bool fromArp) const noexcept
    {
        const auto at = [this](int n) { return n >= 0 && n < 128 ? keyHostNote[static_cast<std::size_t>(n)] : 0u; };
        if (! fromArp)
            return at(note);
        for (int n = note; n >= 0 && n >= note - 48; n -= 12)
            if (const auto handle = at(n); handle != 0)
                return handle;
        return 0;
    }

    bool layerEmpty(const PartSettings& settings) noexcept
    {
        for (const auto& g : settings.voice.generators)
            if (g.type != generatorType::off)
                return false;
        for (const auto& p : settings.voice.processors)
            if (p.type != processorType::off)
                return false;
        return true;
    }

    void Part::addHeld(int note, float velocity) noexcept
    {
        for (int i = 0; i < heldCount; ++i)
        {
            auto& h = held[static_cast<std::size_t>(i)];
            if (h.note == note)
            {
                h.velocity = velocity;
                h.order = ++counter;
                h.gain = startGain;
                h.audition = startAudition;
                return;
            }
        }
        if (heldCount < maxHeldNotes)
            held[static_cast<std::size_t>(heldCount++)] = { note, velocity, ++counter, startGain, startAudition };
    }

    void Part::removeHeld(int note) noexcept
    {
        for (int i = 0; i < heldCount; ++i)
        {
            if (held[static_cast<std::size_t>(i)].note != note)
                continue;
            for (int j = i + 1; j < heldCount; ++j)
                held[static_cast<std::size_t>(j - 1)] = held[static_cast<std::size_t>(j)];
            --heldCount;
            return;
        }
    }

    int Part::priorityNote(KeyPriority priority) const noexcept
    {
        int chosen = -1;
        std::uint64_t latest = 0;
        for (int i = 0; i < heldCount; ++i)
        {
            const auto& h = held[static_cast<std::size_t>(i)];
            switch (priority)
            {
                case KeyPriority::last:
                    if (chosen < 0 || h.order > latest)
                    {
                        chosen = h.note;
                        latest = h.order;
                    }
                    break;
                case KeyPriority::low:
                    if (chosen < 0 || h.note < chosen)
                        chosen = h.note;
                    break;
                case KeyPriority::high:
                    if (chosen < 0 || h.note > chosen)
                        chosen = h.note;
                    break;
            }
        }
        return chosen;
    }

    float Part::heldVelocity(int note) const noexcept
    {
        for (int i = 0; i < heldCount; ++i)
            if (held[static_cast<std::size_t>(i)].note == note)
                return held[static_cast<std::size_t>(i)].velocity;
        return 1.0f;
    }

    float Part::heldGain(int note) const noexcept
    {
        for (int i = 0; i < heldCount; ++i)
            if (held[static_cast<std::size_t>(i)].note == note)
                return held[static_cast<std::size_t>(i)].gain;
        return 1.0f;
    }

    void Part::releaseVoice(int index, float releaseVelocity) noexcept
    {
        auto& s = state[static_cast<std::size_t>(index)];
        s.keyDown = false;
        s.sustained = false;
        voices[static_cast<std::size_t>(index)].release(releaseVelocity);
    }

    void Part::releaseAll() noexcept
    {
        for (int i = 0; i < maxVoices; ++i)
            releaseVoice(i, 0.0f);
        heldCount = 0;
        monoVoiceCount = 0;
    }

    void Part::releaseSustained() noexcept
    {
        for (int i = 0; i < maxVoices; ++i)
            if (state[static_cast<std::size_t>(i)].sustained)
                releaseVoice(i, 0.0f);
    }
}
