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
        outputLimiter.prepare(hostRate);
        // Every unit the seeds unit 0 always had (0x5EED and 0xB5EED), so rendered presets stay as they were: a sound's
        // random numbers are the sound's, whichever unit plays it (D222), as each unit reseeds when it takes a new one.
        for (int u = 0; u < unitsHeld; ++u)
            units[static_cast<std::size_t>(u)]->prepare(sampleRate, block, 0x5EEDu, oversampling, highQuality);
        highPrepared = highQuality; // Quality (0.27.0) as prepared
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
        waitingMissed = {};
        layerSwap = -1;
        dropArpLine();
        transportPlayed = false;
        sum.setSize(2, block, false, true, true);
        for (int u = 0; u < unitsHeld; ++u)
            unitOut[static_cast<std::size_t>(u)].setSize(2, block, false, true, true);
        AudioWorkers::instance().prepare(); // the helpers exist before the first block (D164)
        // Every unit idle; none is reset, as each was just prepared (a reset would draw new random phases).
        for (auto& s : state)
        {
            s.phase = Phase::idle;
            s.keysHeld = 0;
            s.fade = 1.0f;
            s.layerFading = -1;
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
        outputLimiter.reset();
        killKind = Kill::none;
        soundOffWaiting = false;
        switchWaiting = false;
        waitingCount = 0;
        waitingMissed = {};
        layerSwap = -1; // the unit's panic ended its layer's fade
        dropArpLine();
    }

    int EngineV3::onlyLayerChanged(const EngineSettings& a, const EngineSettings& b) noexcept
    {
        // Value by value, never byte by byte (0.26.0, D623): the padding between the values can differ from block to block
        // (it did in a Release build), and a layer that had not changed counted as changed, so its notes ended too.
        if (a.partMode != b.partMode || a.velocitySplit != b.velocitySplit || a.velocityFade != b.velocityFade
            || a.master != b.master || a.masterGainLinear != b.masterGainLinear || a.space != b.space)
            return -1;
        int changed = -1;
        for (int p = 0; p < partCount; ++p)
        {
            const auto i = static_cast<std::size_t>(p);
            if (a.parts[i] == b.parts[i] && a.mix[i] == b.mix[i] && a.inserts[i] == b.inserts[i])
                continue;
            if (changed >= 0)
                return -1;
            changed = p;
        }
        return changed;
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
        dropArpLine();
    }

    void EngineV3::takeArpLine(int layer, const EngineSettings& next) noexcept
    {
        if (arpLineWaits && static_cast<std::int32_t>(arpLineFrom - arpCarrySince) < 0)
            dropArpLine(); // a load since was no pick
        if (arpLineWaits && layerSwap < 0 && units[static_cast<std::size_t>(current)]->hasArpLine(arpLineLayer))
            dropArpLine(); // keys latched since in the sound it waited for: they are its line now
        if (arpLineWaits)
        {
            // Still waiting from the change before (its instrument not read in yet, or its layer still fades): the newest
            // sound gets it.
            if (layer < 0)
                arpLineLayer = -1;
            arpLineWaited = 0.0;
        }
        if (layer >= 0 && layer == layerSwap)
            return; // loaded again while it fades: what it played was taken or left when the fade began
        const auto& playing = state[static_cast<std::size_t>(current)];
        const auto& pedal = controllers[controllerSustain];
        if (! arpCarryOn || static_cast<std::int32_t>(playing.generation - arpCarrySince) < 0 || transportStops
            || killKind != Kill::none || soundOffWaiting || (pedal.seen && pedal.event.value >= 0.5f))
            return;
        bool taken = false;
        for (int p = 0; p < partCount; ++p)
            taken = taken || ((layer < 0 || p == layer) && SoundUnit::takesArpLine(next.parts[static_cast<std::size_t>(p)]));
        if (! taken)
            return;
        const auto line = units[static_cast<std::size_t>(current)]->arpLine(layerSwap >= 0 ? 1 - layerSwap : layer);
        if (line.count == 0)
            return;
        if (arpLineWaits)
        {
            arpLine.addMissing(line); // the other layer's own keys go with them; the older count stays the mark
            if (arpLineLayer != layer)
                arpLineLayer = -1;
            return;
        }
        arpLine = line;
        arpLineWaits = true;
        arpLineLayer = layer;
        arpLineFrom = playing.generation;
        arpLineWaited = 0.0;
    }

    void EngineV3::passArpLine(std::span<const EngineMidiEvent> events, const EngineSettings& settings, int numSamples) noexcept
    {
        if (! arpLineWaits)
            return;
        // What ends a line before its notes start: the same as would have kept it from crossing.
        bool ends = transportStops || killKind != Kill::none || soundOffWaiting || ! arpCarryOn
                    || static_cast<std::int32_t>(arpLineFrom - arpCarrySince) < 0 || arpLineWaited > arpLineWaitSeconds;
        for (const auto& event : events)
            ends = ends || event.type == EngineMidiEventType::allNotesOff || event.type == EngineMidiEventType::allSoundOff
                   || event.type == EngineMidiEventType::resetControllers
                   || (event.type == EngineMidiEventType::sustainPedal && event.value >= 0.5f);
        bool taken = false;
        for (int p = 0; p < partCount; ++p)
            taken = taken || ((arpLineLayer < 0 || p == arpLineLayer) && SoundUnit::takesArpLine(settings.parts[static_cast<std::size_t>(p)]));
        if (ends || ! taken)
        {
            dropArpLine();
            return;
        }
        arpLineWaited += static_cast<double>(numSamples) / hostRate;
        if (switchWaiting || layerSwap >= 0 || arpLineHeldForTesting || sampledInstrumentPending(settings))
            return;
        units[static_cast<std::size_t>(current)]->startArpLine(arpLine, arpLineLayer);
        arpLineWaits = false;
    }

    void EngineV3::takeCutUnit() noexcept
    {
        // The fading unit the new sound waited for has faded out: the new sound takes it, with the events that came
        // meanwhile (at most killFadeSeconds late) and the pedal, bend and wheels as they are. Its keys are the ones
        // counted since; the faded sound's own were let go when its fade began.
        auto& s = state[static_cast<std::size_t>(current)];
        units[static_cast<std::size_t>(current)]->panic();
        units[static_cast<std::size_t>(current)]->reseed(); // the new sound from its seeds (D222)
        s.phase = Phase::playing;
        s.fade = 1.0f;
        s.layerFading = -1;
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
        s.fade = 1.0f;
        s.layerFading = -1;
        for (auto& owner : keyOwner)
            if (owner == u)
                owner = -1;
    }

    int EngineV3::earlierSoundsRinging() const noexcept
    {
        int count = 0;
        for (const auto& s : state)
            count += s.phase == Phase::fading ? 1 : 0;
        return count;
    }

    void EngineV3::followSoundChange(const EngineSettings& settings) noexcept
    {
        const auto incoming = newestCount(settings);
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
        auto& playing = state[static_cast<std::size_t>(current)];
        const auto letKeysGo = [&]
        {
            playing.keysHeld = 0;
            for (auto& owner : keyOwner)
                if (owner == current)
                    owner = -1;
            waitingCount = 0;
            waitingMissed = {};
        };
        // A sound already waiting for its unit: the newest takes the unit when it comes free, with the settings then. The
        // keys pressed for the one before are not its own.
        if (switchWaiting)
        {
            letKeysGo();
            return;
        }

        // A load is a sound change whatever it changed: the same sound loaded again, by a host restoring its state or by
        // Revert, ends what plays as another sound does. (Until CoolSynth's D714 one that changed no setting played on.)
        if (! engineShape.earlierSounds)
        {
            // The shape keeps one unit only (D270): it plays on. A sound in silence starts from its seeds, as it would in
            // another unit (D222).
            if (! units[static_cast<std::size_t>(current)]->isSounding() && playing.keysHeld == 0)
                units[static_cast<std::size_t>(current)]->reseed();
            playing.generation = incoming;
            return;
        }

        // 0.23.0: one layer's sound alone changed (a sound loaded into a layer: its count alone is new) while the other
        // layer sounds: in this unit, that layer fades out with the settings it had and ends; the other's held notes, arp
        // and tails play on (before, the whole unit faded and they were cut).
        const int layer = onlyLayerChanged(settings, *lastSettings);
        if (layer >= 0 && layer == layerSwap)
        {
            // Loaded again while it fades: the fade goes on and ends in the newest sound, which hears no key from before.
            takeArpLine(layer, settings);
            waitingMissed[static_cast<std::size_t>(layer)] = waitingCount;
            playing.generation = incoming;
            return;
        }
        if (layer >= 0 && layerSwap < 0 && units[static_cast<std::size_t>(current)]->layerSounding(1 - layer))
        {
            *layerSwapSettings = *lastSettings;
            takeArpLine(layer, settings);
            layerSwap = layer;
            layerSwapFade = 1.0f;
            waitingMissed[static_cast<std::size_t>(layer)] = waitingCount;
            playing.generation = incoming;
            return;
        }

        // The sound being played fades out over killFadeSeconds, a raised cosine, with the settings it had, and ends: its
        // notes held, released or on the pedal, its arp and its effects' tails, so nothing of it needs Stop (CoolSynth
        // 0.10.4; before, D158 let it ring on while its keys or the pedal were down and five seconds after). Its keys are
        // let go here: their releases, when they come, reach the new sound, which has no note of theirs.
        // A layer that was fading for a sound of its own goes on fading inside it, and that sound never starts.
        takeArpLine(-1, settings);
        *playing.settings = layerSwap >= 0 ? *layerSwapSettings : *lastSettings;
        playing.layerFading = std::exchange(layerSwap, -1);
        playing.layerFade = layerSwapFade;
        playing.phase = Phase::fading;
        playing.fade = 1.0f;
        letKeysGo();

        // A unit for the new sound: an idle one, else, after quick changes, the fading one furthest down when it has
        // faded out, its events kept meanwhile (C20: never cut at once).
        int next = -1;
        for (int u = 0; u < unitCount && next < 0; ++u)
            if (state[static_cast<std::size_t>(u)].phase == Phase::idle)
                next = u;
        if (next < 0)
        {
            next = current;
            for (int u = 0; u < unitCount; ++u)
                if (state[static_cast<std::size_t>(u)].phase == Phase::fading && state[static_cast<std::size_t>(u)].fade < state[static_cast<std::size_t>(next)].fade)
                    next = u;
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
                           *task.settings, *e.taskTransport, task.fadeFrom, task.fadeTo, task.timing);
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
        if ((switchWaiting || layerSwap >= 0) && u == current)
        {
            // For the new sound, which has no unit yet (or whose layer still fades out): at the start of its first block.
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
            controllersToCurrent = false;
        }
        if (! switchWaiting && layerSwap < 0 && waitingCount > 0)
        {
            // What came while the new sound waited for its unit, first.
            for (auto& missed : waitingMissed)
                missed += missed > 0 ? unitEventCount[static_cast<std::size_t>(current)] : 0;
            units[static_cast<std::size_t>(current)]->missNotes(std::exchange(waitingMissed, {}));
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
                          const EngineTransportInfo& transport) noexcept
    {
        const int n = buffer.getNumSamples();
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
            renderBlock(buffer, events, settings, transport);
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
            renderBlock(piece, std::span<const EngineMidiEvent>(pieceEvents.data(), count), settings, pieceTransport);
        }
    }

    void EngineV3::renderBlock(juce::AudioBuffer<float>& buffer,
                               std::span<const EngineMidiEvent> events,
                               const EngineSettings& settings,
                               const EngineTransportInfo& transport) noexcept
    {
        const int n = buffer.getNumSamples();
        slowest = {};
        transportStops = std::exchange(transportPlayed, transport.hostIsPlaying) && ! transport.hostIsPlaying;
        followSoundChange(settings);
        passArpLine(events, settings, n);
        // The live tap goes with the sound being played (LiveTap.h): only that unit publishes.
        if (liveTap != nullptr && liveHolder != current && ! switchWaiting)
        {
            units[static_cast<std::size_t>(liveHolder)]->setLiveTap(nullptr);
            units[static_cast<std::size_t>(current)]->setLiveTap(liveTap);
            liveHolder = current;
        }
        routeEvents(events);

        // Close to a dropout: the playing sound's quietest released voice fades out, one a block, as Kontakt's overload
        // protection kills voices (D222). The voice cap keeps this rare; a bounce reads no load, so it never happens there.
        if (load > emergencyShare)
            (void) units[static_cast<std::size_t>(current)]->shedQuietestReleased();
        load = 0.0f;

        // First the bookkeeping, here: the fades and what each sounding unit is to render.
        const double seconds = static_cast<double>(n) / hostRate;
        taskTotal = 0;
        for (int u = 0; u < unitCount; ++u)
        {
            auto& s = state[static_cast<std::size_t>(u)];
            if (s.phase == Phase::idle)
                continue;
            const float fadeFrom = s.fade;
            const bool fading = s.phase == Phase::fading;
            if (fading)
                s.fade = std::max(0.0f, s.fade - static_cast<float>(seconds / killFadeSeconds));
            if (fading && s.layerFading >= 0)
            {
                const float from = s.layerFade;
                s.layerFade = std::max(0.0f, from - static_cast<float>(seconds / killFadeSeconds));
                units[static_cast<std::size_t>(u)]->fadeLayer(s.layerFading, from, s.layerFade); // silent once it is down
            }
            // A fading unit the new sound waits for plays its own sound to the end of its fade.
            const bool playsTheSound = u == current && ! switchWaiting;
            // A fading unit renders at full level; its fade's shape is laid on as the units are added up.
            const EngineSettings* played = playsTheSound ? (layerSwap >= 0 ? layerSwapSettings.get() : &settings) : s.settings.get();
            tasks[static_cast<std::size_t>(taskTotal++)] = { u, played, 1.0f, 1.0f, {}, fading ? fadeFrom : -1.0f, s.fade };
        }
        // 0.23.0: a layer fading for its own new sound, in the unit that plays the sound
        if (layerSwap >= 0)
        {
            const float from = layerSwapFade;
            layerSwapFade = std::max(0.0f, layerSwapFade - static_cast<float>(seconds / killFadeSeconds));
            units[static_cast<std::size_t>(current)]->fadeLayer(layerSwap, from, layerSwapFade);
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
            // A sound before a change ends once faded out.
            if (state[static_cast<std::size_t>(u)].fade <= 0.0f)
                endUnit(u);
        }
        if (switchWaiting && state[static_cast<std::size_t>(current)].fade <= 0.0f)
            takeCutUnit();
        // The layer faded out: it ends, and from the next block plays its new sound, with the events kept meanwhile and
        // the pedal, bend and wheels as they are.
        if (layerSwap >= 0 && layerSwapFade <= 0.0f)
        {
            units[static_cast<std::size_t>(current)]->endLayer(layerSwap);
            layerSwap = -1;
            controllersToCurrent = true; // the new layer hears them; the other layer hears the values it has
        }

        // The kill fade, on the whole output after the DC blocker (below); on every silent sample from its end the blocker
        // forgets, so neither its memory nor the sounds still running until the fade's work is done ring on into the
        // silence. Before the blocker, the blocker's own low tail went on past the fade and its reset there was a step
        // (-81 dBFS above 3 kHz on a -18 dBFS sine).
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
        }

        // The output's DC blocker (OutputDcBlocker, D426), the safety limiter (OutputLimiter, D696) and the soft clip.
        // A sample past the knee still counts as clipped for the flight recorder: the player has turned the sound past its
        // room, whichever of the two holds it. The live record tells them apart: the limiter's deepest reduction, and
        // whether the clip itself took more than 0.1 dB off a sample (the screen's "Limit" and "Clip", 0.43.0).
        const int clippedBefore = clippedSamples;
        float leastGain = 1.0f; // the limiter's deepest in the block, for the live record (D696)
        bool clipWorked = false; // the soft clip took more than 0.1 dB off a sample: what the limiter let through
        for (int i = 0; i < n; ++i)
        {
            sl[i] = outputDc.process(0, sl[i]);
            sr[i] = outputDc.process(1, sr[i]);
            if (killing)
            {
                sl[i] *= killGains[static_cast<std::size_t>(i)];
                sr[i] *= killGains[static_cast<std::size_t>(i)];
                if (killGains[static_cast<std::size_t>(i)] == 0.0f)
                {
                    outputDc.reset(); // silent: what it held would ring on into the silence
                    outputLimiter.reset(); // and the next sound starts at its own level
                }
            }
            const float left = std::abs(sl[i]), right = std::abs(sr[i]);
            clippedSamples += (left > 0.8f ? 1 : 0) + (right > 0.8f ? 1 : 0);
            if (const float g = outputLimiter.next(std::max(left, right)); g != 1.0f)
            {
                sl[i] *= g;
                sr[i] *= g;
                leastGain = std::min(leastGain, g);
            }
            const float inLeft = sl[i], inRight = sr[i];
            sl[i] = softClip(sl[i]);
            sr[i] = softClip(sr[i]);
            constexpr float tenthOfADb = 0.98855309f; // 10^(-0.1 / 20)
            clipWorked = clipWorked || std::abs(sl[i]) < tenthOfADb * std::abs(inLeft) || std::abs(sr[i]) < tenthOfADb * std::abs(inRight);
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
                live->outputClipped = clipWorked ? 1 : 0;
                live->outputLimitDb = leastGain < 1.0f ? -20.0f * std::log10(leastGain) : 0.0f;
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
