#include "EngineV3.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "SampleGenerator.h"
#include "SampleLibrary.h"
#include "UserLibrary.h"
#include "AudioWorkers.h"

namespace coolsynth::synth::v3
{
    bool EngineV3::sampledInstrumentPending(const EngineSettings& settings) noexcept
    {
        const auto& d = SampleGenerator::descriptor();
        const std::array<bool, partCount> playing { ! layerEmpty(settings.parts[0]), ! layerEmpty(settings.parts[1]) };
        for (int p = 0; p < partCount; ++p)
        {
            if (! playing[static_cast<std::size_t>(p)])
                continue;
            for (const auto& generator : settings.parts[static_cast<std::size_t>(p)].voice.generators)
            {
                if (generator.type != generatorType::sample)
                    continue;
                const int which = static_cast<int>(std::lround(descriptorToUnits(d.params[SampleGenerator::sample], generator.p[SampleGenerator::sample])));
                if (which < SampleGenerator::firstInstrument)
                    continue;
                const int instrument = which - SampleGenerator::firstInstrument;
                const int style = static_cast<int>(std::lround(descriptorToUnits(d.params[SampleGenerator::style], generator.p[SampleGenerator::style])));
                auto& library = SampleLibrary::instance();
                if (library.request(instrument, style) == nullptr && ! library.missing(instrument, style))
                    return true;
            }
        }
        return false;
    }

    bool EngineV3::waitForSounds(const EngineSettings& settings, int timeoutMilliseconds)
    {
        const auto& d = SampleGenerator::descriptor();
        auto& library = SampleLibrary::instance();
        bool allThere = true;
        for (const auto& part : settings.parts)
        {
            if (layerEmpty(part))
                continue;
            for (const auto& generator : part.voice.generators)
            {
                if (generator.userSound >= 0)
                    allThere = UserLibrary::instance().waitUntilLoaded(generator.userSound, timeoutMilliseconds) && allThere;
                if (generator.type != generatorType::sample)
                    continue;
                const int which = static_cast<int>(std::lround(descriptorToUnits(d.params[SampleGenerator::sample], generator.p[SampleGenerator::sample])));
                if (which < SampleGenerator::firstInstrument)
                    continue;
                const int instrument = which - SampleGenerator::firstInstrument;
                const int style = static_cast<int>(std::lround(descriptorToUnits(d.params[SampleGenerator::style], generator.p[SampleGenerator::style])));
                if (! library.missing(instrument, style))
                    allThere = library.loadNow(instrument, style, timeoutMilliseconds) != nullptr && allThere;
            }
        }
        return allThere;
    }

    EngineV3::EngineV3(EngineShape shape)
        : engineShape(shape), unitsHeld(shape.earlierSounds ? unitCount : 1)
    {
        for (int u = 0; u < unitsHeld; ++u)
            units[static_cast<std::size_t>(u)] = std::make_unique<SoundUnit>(shape);
        keyOwner.fill(-1);
    }

    void EngineV3::prepare(double sampleRate, int maxBlockSize, int)
    {
        const int block = std::max(1, maxBlockSize);
        hostRate = std::max(1000.0, sampleRate);
        outputDc.prepare(hostRate);
        // Every unit the seeds unit 0 always had (0x5EED and 0xB5EED), so rendered presets stay as they were: a sound's
        // random numbers are the sound's, whichever unit plays it (D222), as each unit reseeds when it takes a new one.
        for (int u = 0; u < unitsHeld; ++u)
            units[static_cast<std::size_t>(u)]->prepare(sampleRate, block, 0x5EEDu, oversampling);
        for (auto& events : unitEvents)
            events.assign(static_cast<std::size_t>(2 * coolsynth::synth::maxEngineEventsPerBlock + 16), {});
        pieceEvents.assign(static_cast<std::size_t>(coolsynth::synth::maxEngineEventsPerBlock), {});
        waitingEvents.assign(static_cast<std::size_t>(2 * coolsynth::synth::maxEngineEventsPerBlock + 16), {});
        killGains.assign(static_cast<std::size_t>(block), 1.0f);
        killTotal = std::max(1, static_cast<int>(std::lround(killFadeSeconds * hostRate)));
        killKind = Kill::none;
        soundOffWaiting = false;
        switchWaiting = false;
        waitingCount = 0;
        sum.setSize(2, block, false, true, true);
        for (int u = 0; u < unitsHeld; ++u)
            unitOut[static_cast<std::size_t>(u)].setSize(2, block, false, true, true);
        AudioWorkers::instance().prepare(); // the helpers exist before the first block (D164)
        // Every unit idle; none is reset, as each was just prepared (a reset would draw new random phases).
        for (auto& s : state)
        {
            s.phase = Phase::idle;
            s.keysHeld = 0;
            s.pedalDown = false;
            s.releasedSeconds = 0.0;
            s.quietSeconds = 0.0;
            s.fade = 1.0f;
        }
        current = 0;
        state[0].phase = Phase::playing;
        keyOwner.fill(-1);
        controllers = {};
        generationPrimed = false;
        prepared = true;
    }

    void EngineV3::panic() noexcept
    {
        for (int u = 0; u < unitsHeld; ++u)
            endUnit(u);
        state[static_cast<std::size_t>(current)].phase = Phase::playing;
        keyOwner.fill(-1);
        controllers = {};
        sum.clear();
        outputDc.reset(); // the output's DC blocker from rest, as every sound is (D426)
        killKind = Kill::none;
        soundOffWaiting = false;
        switchWaiting = false;
        waitingCount = 0;
    }

    void EngineV3::stopWithFade() noexcept
    {
        if (killKind == Kill::none)
        {
            killDone = 0;
            killStart = 0;
        }
        else
            killStart = 0; // All Sound Off's fade, running already: it goes on, and ends as a Stop
        killKind = Kill::panic;
    }

    void EngineV3::takeCutUnit() noexcept
    {
        // The unit cut for the new sound has faded out: the new sound takes it, with the events that came meanwhile
        // (at most killFadeSeconds late) and the pedal, bend and wheels as they are. Its keys are the ones counted
        // since; the cut sound's own were let go when the cut began.
        auto& s = state[static_cast<std::size_t>(current)];
        units[static_cast<std::size_t>(current)]->panic();
        units[static_cast<std::size_t>(current)]->reseed(); // the new sound from its seeds (D222)
        s.phase = Phase::playing;
        s.cut = false;
        s.pedalDown = false;
        s.releasedSeconds = 0.0;
        s.quietSeconds = 0.0;
        s.fade = 1.0f;
        s.generation = generation;
        switchWaiting = false;
        controllersToCurrent = true;
    }

    void EngineV3::restart() noexcept
    {
        // As prepare leaves it (D222): every sound ended, the first one current, every random number from its seed.
        panic();
        state[static_cast<std::size_t>(current)].phase = Phase::idle;
        current = 0;
        state[0].phase = Phase::playing;
        reseed();
        generationPrimed = false;
    }

    void EngineV3::reseed() noexcept
    {
        for (int u = 0; u < unitsHeld; ++u)
            units[static_cast<std::size_t>(u)]->reseed();
    }

    void EngineV3::endUnit(int u) noexcept
    {
        units[static_cast<std::size_t>(u)]->panic();
        auto& s = state[static_cast<std::size_t>(u)];
        s.phase = Phase::idle;
        s.keysHeld = 0;
        s.pedalDown = false;
        s.releasedSeconds = 0.0;
        s.quietSeconds = 0.0;
        s.fade = 1.0f;
        s.cut = false;
        for (auto& owner : keyOwner)
            if (owner == u)
                owner = -1;
    }

    void EngineV3::startFading(int u) noexcept
    {
        if (u >= 0 && state[static_cast<std::size_t>(u)].phase == Phase::ringing)
            state[static_cast<std::size_t>(u)].phase = Phase::fading;
    }

    int EngineV3::oldestRinging() const noexcept
    {
        int oldest = -1;
        for (int u = 0; u < unitCount; ++u)
            if (state[static_cast<std::size_t>(u)].phase == Phase::ringing
                && (oldest < 0 || state[static_cast<std::size_t>(u)].order < state[static_cast<std::size_t>(oldest)].order))
                oldest = u;
        return oldest;
    }

    int EngineV3::earlierSoundsRinging() const noexcept
    {
        int count = 0;
        for (const auto& s : state)
            count += s.phase == Phase::ringing || s.phase == Phase::fading ? 1 : 0;
        return count;
    }

    void EngineV3::followSoundChange(const EngineSettings& settings) noexcept
    {
        const auto incoming = settings.parts[0].soundGeneration;
        if (! generationPrimed)
        {
            generation = incoming;
            state[static_cast<std::size_t>(current)].generation = incoming;
            generationPrimed = true;
            return;
        }
        if (incoming == generation)
            return;
        generation = incoming;
        // A sound already waiting for its unit: the newest takes the unit when it comes free, with the settings then.
        if (switchWaiting)
            return;

        // The same settings loaded again change nothing: a host restoring the state, a preset chosen twice.
        *compareScratch = settings;
        for (auto& part : compareScratch->parts)
            part.soundGeneration = lastSettings->parts[0].soundGeneration;
        auto& playing = state[static_cast<std::size_t>(current)];
        if (! engineShape.earlierSounds
            || std::memcmp(compareScratch.get(), lastSettings.get(), sizeof(EngineSettings)) == 0
            || (! units[static_cast<std::size_t>(current)]->isSounding() && playing.keysHeld == 0))
        {
            // Nothing rings, or nothing changed, or the shape keeps no earlier sounds (D270): the same unit plays on. A
            // new sound in silence starts from its seeds, as it would in another unit (D222); a sound that rings is
            // never disturbed.
            if (! units[static_cast<std::size_t>(current)]->isSounding() && playing.keysHeld == 0)
                units[static_cast<std::size_t>(current)]->reseed();
            playing.generation = incoming;
            return;
        }

        // The sound being played becomes an earlier sound, with the settings it had (D158).
        playing.phase = Phase::ringing;
        playing.order = ++changes;
        *playing.settings = *lastSettings;
        playing.releasedSeconds = 0.0;
        playing.quietSeconds = 0.0;
        playing.fade = 1.0f;

        int ringing = 0;
        for (const auto& s : state)
            ringing += s.phase == Phase::ringing ? 1 : 0;
        while (ringing > earlierSoundsKept)
        {
            startFading(oldestRinging());
            --ringing;
        }

        // A unit for the new sound: an idle one, else the fading one furthest down is cut.
        int next = -1;
        for (int u = 0; u < unitCount && next < 0; ++u)
            if (state[static_cast<std::size_t>(u)].phase == Phase::idle)
                next = u;
        if (next < 0)
        {
            for (int u = 0; u < unitCount; ++u)
                if (state[static_cast<std::size_t>(u)].phase == Phase::fading
                    && (next < 0 || state[static_cast<std::size_t>(u)].fade < state[static_cast<std::size_t>(next)].fade))
                    next = u;
            if (next < 0)
                next = oldestRinging();
            // Cut over killFadeSeconds through its unit fade, not at once (C20: up to its level times its fade, in one
            // sample); the new sound takes the unit when it has faded out, its events kept meanwhile.
            auto& cut = state[static_cast<std::size_t>(next)];
            cut.phase = Phase::fading;
            cut.cut = true;
            cut.cutLevel = cut.fade; // a raised cosine down from where its own fade had come (the unit fade is linear:
            cut.fade = 1.0f;         // over 10 ms its corners were -82 dBFS above 3 kHz on a 0.3 sine)
            cut.keysHeld = 0;
            for (auto& owner : keyOwner)
                if (owner == next)
                    owner = -1;
            current = next;
            switchWaiting = true;
            waitingCount = 0;
            return;
        }
        current = next;
        units[static_cast<std::size_t>(current)]->reseed(); // the new sound from its seeds (D222)
        state[static_cast<std::size_t>(current)].phase = Phase::playing;
        state[static_cast<std::size_t>(current)].generation = incoming;
        controllersToCurrent = true; // it starts with the pedal, the bend and the wheels where they are
    }

    void EngineV3::renderUnitTask(void* engine, int index) noexcept
    {
        auto& e = *static_cast<EngineV3*>(engine);
        auto& task = e.tasks[static_cast<std::size_t>(index)];
        auto& out = e.unitOut[static_cast<std::size_t>(task.unit)];
        float* l = out.getWritePointer(0);
        float* r = out.getWritePointer(1);
        std::fill_n(l, e.taskBlock, 0.0f);
        std::fill_n(r, e.taskBlock, 0.0f);
        task.timing = {};
        const auto u = static_cast<std::size_t>(task.unit);
        e.units[u]->render(l, r, e.taskBlock,
                           std::span<const EngineMidiEvent>(e.unitEvents[u].data(), static_cast<std::size_t>(e.unitEventCount[u])),
                           *task.settings, *e.taskTransport, task.fadeFrom, task.fadeTo, task.timing, task.taps);
    }

    std::uint32_t EngineV3::oldestSoundingGeneration() const noexcept
    {
        std::uint32_t oldest = generation;
        for (const auto& s : state)
            if (s.phase != Phase::idle && static_cast<std::int32_t>(s.generation - oldest) < 0)
                oldest = s.generation;
        return oldest;
    }

    void EngineV3::pushEvent(int u, const EngineMidiEvent& event) noexcept
    {
        if (switchWaiting && u == current)
        {
            // For the new sound, which has no unit yet: at the start of its first block.
            if (waitingCount < static_cast<int>(waitingEvents.size()))
            {
                auto kept = event;
                kept.sampleOffset = 0;
                waitingEvents[static_cast<std::size_t>(waitingCount++)] = kept;
            }
            return;
        }
        auto& events = unitEvents[static_cast<std::size_t>(u)];
        auto& count = unitEventCount[static_cast<std::size_t>(u)];
        if (count < static_cast<int>(events.size()))
            events[static_cast<std::size_t>(count++)] = event;
    }

    void EngineV3::routeEvents(std::span<const EngineMidiEvent> events) noexcept
    {
        unitEventCount.fill(0);
        if (controllersToCurrent)
        {
            for (const auto& held : controllers)
                if (held.seen)
                    pushEvent(current, held.event);
            state[static_cast<std::size_t>(current)].pedalDown = controllers[controllerSustain].seen && controllers[controllerSustain].event.value >= 0.5f;
            controllersToCurrent = false;
        }
        if (! switchWaiting && waitingCount > 0)
        {
            // What came while the new sound waited for its unit, first.
            for (int i = 0; i < waitingCount; ++i)
                pushEvent(current, waitingEvents[static_cast<std::size_t>(i)]);
            waitingCount = 0;
        }
        if (soundOffWaiting)
        {
            // All Sound Off's fade has ended: the sound being played hears it now (the others ended with the fade).
            EngineMidiEvent soundOff;
            soundOff.type = EngineMidiEventType::allSoundOff;
            pushEvent(current, soundOff);
            soundOffWaiting = false;
        }

        auto toEverySound = [&](const EngineMidiEvent& event)
        {
            for (int u = 0; u < unitCount; ++u)
                if (state[static_cast<std::size_t>(u)].phase != Phase::idle)
                    pushEvent(u, event);
        };
        auto remember = [&](int which, const EngineMidiEvent& event)
        {
            auto held = event;
            held.sampleOffset = 0;
            controllers[static_cast<std::size_t>(which)] = { held, true };
        };

        for (const auto& event : events)
        {
            const auto key = static_cast<std::size_t>(std::min(127, static_cast<int>(event.noteNumber)));
            switch (event.type)
            {
                case EngineMidiEventType::noteOn:
                {
                    const int owner = keyOwner[key];
                    if (owner >= 0 && owner != current)
                    {
                        // The key again before its release reached the sound it started: that note lets go now.
                        auto release = event;
                        release.type = EngineMidiEventType::noteOff;
                        release.value = 0.0f;
                        pushEvent(owner, release);
                        auto& held = state[static_cast<std::size_t>(owner)].keysHeld;
                        held = std::max(0, held - 1);
                    }
                    pushEvent(current, event);
                    if (owner != current)
                        ++state[static_cast<std::size_t>(current)].keysHeld;
                    keyOwner[key] = static_cast<std::int8_t>(current);
                    break;
                }
                case EngineMidiEventType::noteOff:
                {
                    const int owner = keyOwner[key];
                    pushEvent(owner >= 0 ? owner : current, event);
                    if (owner >= 0)
                    {
                        auto& held = state[static_cast<std::size_t>(owner)].keysHeld;
                        held = std::max(0, held - 1);
                        keyOwner[key] = -1;
                    }
                    break;
                }
                case EngineMidiEventType::polyPressure:
                    pushEvent(keyOwner[key] >= 0 ? keyOwner[key] : current, event);
                    break;
                case EngineMidiEventType::sustainPedal:
                    toEverySound(event);
                    for (auto& s : state)
                        if (s.phase != Phase::idle)
                            s.pedalDown = event.value >= 0.5f;
                    remember(controllerSustain, event);
                    break;
                case EngineMidiEventType::pitchBend:
                    toEverySound(event);
                    remember(controllerBend, event);
                    break;
                case EngineMidiEventType::allNotesOff:
                case EngineMidiEventType::resetControllers:
                    toEverySound(event);
                    keyOwner.fill(-1);
                    for (auto& s : state)
                        s.keysHeld = 0;
                    if (event.type == EngineMidiEventType::resetControllers)
                        controllers = {};
                    break;
                case EngineMidiEventType::allSoundOff:
                    // Silence: the whole output, every earlier sound and the effects with it, fades over killFadeSeconds
                    // from this sample; then every earlier sound ends and the one played hears it (C7: all at once
                    // before, in one sample). The keys are let go now.
                    keyOwner.fill(-1);
                    for (auto& s : state)
                        s.keysHeld = 0;
                    if (killKind == Kill::none)
                    {
                        killKind = Kill::soundOff;
                        killStart = std::max(0, event.sampleOffset);
                        killDone = 0;
                    }
                    break;
                case EngineMidiEventType::modWheel:
                    pushEvent(current, event);
                    remember(controllerWheel, event);
                    break;
                case EngineMidiEventType::channelPressure:
                    pushEvent(current, event);
                    remember(controllerPressure, event);
                    break;
                case EngineMidiEventType::expression:
                    pushEvent(current, event);
                    remember(controllerExpression, event);
                    break;
                default:
                    pushEvent(current, event);
                    break;
            }
        }
    }

    void EngineV3::render(juce::AudioBuffer<float>& buffer,
                          std::span<const EngineMidiEvent> events,
                          const EngineSettings& settings,
                          const EngineTransportInfo& transport,
                          float* const* tapOut) noexcept
    {
        const int n = buffer.getNumSamples();
        // The drums on their own outputs (CoolSynth's D343): the lights the watch separates and a buffer is given for,
        // silent until the sound being played writes them. With none, no taps go further.
        constexpr int lightCount = CircuitWatch::lightCount;
        std::uint32_t separate = 0;
        if (tapOut != nullptr && watch != nullptr)
            separate = watch->separateMask() & ((1u << lightCount) - 1u);
        std::array<float*, lightCount> taps;
        if (separate != 0u)
            for (int l = 0; l < lightCount; ++l)
            {
                const auto i = static_cast<std::size_t>(l);
                taps[i] = ((separate >> l) & 1u) != 0u ? tapOut[l] : nullptr;
                if (taps[i] == nullptr)
                    separate &= ~(1u << l);
                else if (n > 0)
                    std::fill_n(taps[i], n, 0.0f);
            }
        float* const* blockTaps = separate != 0u ? taps.data() : nullptr;

        if (! prepared || n <= 0)
        {
            buffer.clear();
            return;
        }
        // Memory of an instrument this block may pick up is reused only after the block (D155).
        const SampleLibrary::ReadScope readingSamples;
        const int maxBlock = sum.getNumSamples();
        if (n <= maxBlock)
        {
            renderBlock(buffer, events, settings, transport, blockTaps);
            return;
        }

        // Rare: a host block longer than prepared. Rendered in prepared-size pieces, so nothing grows on the audio
        // thread (D159); each piece gets its own events, offsets from its start, and the beat it starts on.
        std::size_t first = 0;
        for (int start = 0; start < n; start += maxBlock)
        {
            const int length = std::min(maxBlock, n - start);
            std::size_t count = 0;
            while (first < events.size() && events[first].sampleOffset < start + length && count < pieceEvents.size())
            {
                auto event = events[first++];
                event.sampleOffset = std::max(0, event.sampleOffset - start);
                pieceEvents[count++] = event;
            }
            juce::AudioBuffer<float> piece(buffer.getArrayOfWritePointers(), buffer.getNumChannels(), start, length);
            auto pieceTransport = transport;
            if (pieceTransport.hostHasTempo && pieceTransport.hostBpm > 0.0)
                pieceTransport.hostPpqAtBlockStart += pieceTransport.hostBpm / 60.0 / hostRate * static_cast<double>(start);
            std::array<float*, lightCount> pieceTaps;
            if (separate != 0u)
                for (std::size_t l = 0; l < pieceTaps.size(); ++l)
                    pieceTaps[l] = taps[l] != nullptr ? taps[l] + start : nullptr;
            renderBlock(piece, std::span<const EngineMidiEvent>(pieceEvents.data(), count), settings, pieceTransport,
                        separate != 0u ? pieceTaps.data() : nullptr);
        }
    }

    void EngineV3::renderBlock(juce::AudioBuffer<float>& buffer,
                               std::span<const EngineMidiEvent> events,
                               const EngineSettings& settings,
                               const EngineTransportInfo& transport,
                               float* const* taps) noexcept
    {
        const int n = buffer.getNumSamples();
        slowest = {};
        followSoundChange(settings);
        // The live tap goes with the sound being played (LiveTap.h): only that unit publishes.
        if (liveTap != nullptr && liveHolder != current && ! switchWaiting)
        {
            units[static_cast<std::size_t>(liveHolder)]->setLiveTap(nullptr);
            units[static_cast<std::size_t>(current)]->setLiveTap(liveTap);
            liveHolder = current;
        }
        routeEvents(events);

        // Short of time: the oldest earlier sound gives way, as on the Kronos. With none left and a dropout near, the
        // playing sound's quietest released voice fades out, one a block, as Kontakt's overload protection kills
        // voices (D222). The voice cap keeps this rare; a bounce reads no load, so it never happens there.
        if (load > overloadShare)
        {
            if (const int oldest = oldestRinging(); oldest >= 0)
                startFading(oldest);
            else if (load > emergencyShare)
                (void) units[static_cast<std::size_t>(current)]->shedQuietestReleased();
        }
        load = 0.0f;

        // First the bookkeeping, here: holds, fades and what each sounding unit is to render.
        const double seconds = static_cast<double>(n) / hostRate;
        taskTotal = 0;
        for (int u = 0; u < unitCount; ++u)
        {
            auto& s = state[static_cast<std::size_t>(u)];
            if (s.phase == Phase::idle)
                continue;
            if (s.phase == Phase::ringing)
            {
                // Its keys and the pedal up: five seconds more, then it fades.
                if (s.keysHeld == 0 && ! s.pedalDown)
                {
                    s.releasedSeconds += seconds;
                    if (s.releasedSeconds >= holdSeconds)
                        startFading(u);
                }
                else
                    s.releasedSeconds = 0.0;
            }
            const float fadeFrom = s.fade;
            if (s.phase == Phase::fading)
                s.fade = std::max(0.0f, s.fade - static_cast<float>(seconds / (s.cut ? killFadeSeconds : fadeSeconds)));
            // A unit being cut for the new sound plays its own sound to the end of its fade.
            const bool playsTheSound = u == current && ! switchWaiting;
            // A unit being cut renders at the level it was cut at; its cut's shape is laid on as the units are added up.
            const bool cutting = s.cut && s.phase == Phase::fading;
            tasks[static_cast<std::size_t>(taskTotal++)] = { u, playsTheSound ? &settings : s.settings.get(),
                                                             cutting ? s.cutLevel : fadeFrom, cutting ? s.cutLevel : s.fade, {},
                                                             playsTheSound ? taps : nullptr, cutting ? fadeFrom : -1.0f, s.fade };
        }

        // Then the units: on several cores when more than one sounds (D164), each into its own buffer.
        taskBlock = n;
        taskTransport = &transport;
        if (multiCore && taskTotal > 1)
            AudioWorkers::instance().run(&EngineV3::renderUnitTask, this, taskTotal);
        else
            for (int i = 0; i < taskTotal; ++i)
                renderUnitTask(this, i);

        // Added up in unit order, so the sum is the same whichever core rendered what.
        float* sl = sum.getWritePointer(0);
        float* sr = sum.getWritePointer(1);
        std::fill_n(sl, n, 0.0f);
        std::fill_n(sr, n, 0.0f);
        for (int i = 0; i < taskTotal; ++i)
        {
            const auto& task = tasks[static_cast<std::size_t>(i)];
            const float* ul = unitOut[static_cast<std::size_t>(task.unit)].getReadPointer(0);
            const float* ur = unitOut[static_cast<std::size_t>(task.unit)].getReadPointer(1);
            if (task.cutFrom >= 0.0f)
            {
                const float step = (task.cutTo - task.cutFrom) / static_cast<float>(n);
                for (int k = 0; k < n; ++k)
                {
                    const float left = std::max(0.0f, task.cutFrom + step * static_cast<float>(k + 1));
                    const float g = 0.5f - 0.5f * std::cos(juce::MathConstants<float>::pi * left);
                    sl[k] += ul[k] * g;
                    sr[k] += ur[k] * g;
                }
            }
            else
                for (int k = 0; k < n; ++k)
                {
                    sl[k] += ul[k];
                    sr[k] += ur[k];
                }
            if (task.timing.milliseconds > slowest.milliseconds)
                slowest = task.timing;
            const int u = task.unit;
            if (u == current)
                continue;
            // An earlier sound ends once faded out, or silent a quarter of a second (its tails gone).
            auto& s = state[static_cast<std::size_t>(u)];
            const bool silent = ! units[static_cast<std::size_t>(u)]->isSounding() && units[static_cast<std::size_t>(u)]->lastPeak() < quietLevel;
            s.quietSeconds = silent ? s.quietSeconds + seconds : 0.0;
            if (s.fade <= 0.0f || s.quietSeconds >= quietSeconds)
                endUnit(u);
        }
        if (switchWaiting && state[static_cast<std::size_t>(current)].fade <= 0.0f)
            takeCutUnit();

        // The kill fade, on the whole output after the DC blocker (below); on every silent sample from its end the blocker
        // forgets, so neither its memory nor the sounds still running until the fade's work is done ring on into the
        // silence. Before the blocker, the blocker's own low tail went on past the fade and its reset there was a step
        // (-81 dBFS above 3 kHz on a -18 dBFS sine). The drums on their own outputs (D343) fade with it.
        const bool killing = killKind != Kill::none;
        if (killing)
        {
            for (int i = 0; i < n; ++i)
            {
                float g = 1.0f;
                if (i >= killStart)
                {
                    if (killDone < killTotal)
                    {
                        ++killDone;
                        g = killDone >= killTotal ? 0.0f
                                                  : 0.5f + 0.5f * std::cos(juce::MathConstants<float>::pi * static_cast<float>(killDone) / static_cast<float>(killTotal));
                    }
                    else
                        g = 0.0f;
                }
                killGains[static_cast<std::size_t>(i)] = g;
            }
            if (taps != nullptr)
                for (int l = 0; l < CircuitWatch::lightCount; ++l)
                    if (taps[l] != nullptr)
                        for (int i = 0; i < n; ++i)
                            taps[l][i] *= killGains[static_cast<std::size_t>(i)];
        }

        // The soft clip is the main's alone: a drum on its own output (D343) leaves as the unit wrote it. Before it the
        // output's DC blocker (OutputDcBlocker, D426).
        const int clippedBefore = clippedSamples;
        for (int i = 0; i < n; ++i)
        {
            sl[i] = outputDc.process(0, sl[i]);
            sr[i] = outputDc.process(1, sr[i]);
            if (killing)
            {
                sl[i] *= killGains[static_cast<std::size_t>(i)];
                sr[i] *= killGains[static_cast<std::size_t>(i)];
                if (killGains[static_cast<std::size_t>(i)] == 0.0f)
                    outputDc.reset(); // silent: what it held would ring on into the silence
            }
            clippedSamples += (std::abs(sl[i]) > 0.8f ? 1 : 0) + (std::abs(sr[i]) > 0.8f ? 1 : 0);
            sl[i] = softClip(sl[i]);
            sr[i] = softClip(sr[i]);
        }

        // The live record, filled by the sound being played, finished here with what really leaves: the sum of every
        // sounding unit after the clip (CoolSynth's D382). Published from this thread alone, once a block.
        if (liveTap != nullptr)
            if (auto* live = units[static_cast<std::size_t>(current)]->filledLiveFrame(); live != nullptr)
            {
                float peakLeft = 0.0f, peakRight = 0.0f;
                for (int i = 0; i < n; ++i)
                {
                    peakLeft = std::max(peakLeft, std::abs(sl[i]));
                    peakRight = std::max(peakRight, std::abs(sr[i]));
                }
                live->outputPeakLeft = peakLeft;
                live->outputPeakRight = peakRight;
                live->outputClipped = clippedSamples != clippedBefore ? 1 : 0;
                units[static_cast<std::size_t>(current)]->finishLive(sl, sr, n); // the scope (WP32)
                liveTap->publish(*live, units[static_cast<std::size_t>(current)]->filledLiveTraces());
            }

        const int channels = buffer.getNumChannels();
        if (channels == 1)
        {
            float* out = buffer.getWritePointer(0);
            for (int i = 0; i < n; ++i)
                out[i] = 0.5f * (sl[i] + sr[i]);
        }
        else
            for (int ch = 0; ch < channels; ++ch)
                buffer.copyFrom(ch, 0, sum, std::min(ch, 1), 0, n);

        *lastSettings = settings;

        // A kill fade that has reached silence does its work: Stop ends every sound; All Sound Off every earlier one,
        // and the one played hears it at the next block's start.
        if (killKind != Kill::none && killDone >= killTotal)
        {
            if (killKind == Kill::panic)
                panic();
            else
            {
                for (int u = 0; u < unitCount; ++u)
                    if (u != current && state[static_cast<std::size_t>(u)].phase != Phase::idle)
                        endUnit(u);
                if (switchWaiting)
                    takeCutUnit(); // the unit being cut was ended with the rest
                soundOffWaiting = true;
                killKind = Kill::none;
            }
        }
        killStart = 0; // a fade still running goes on from the next block's first sample
    }
}
