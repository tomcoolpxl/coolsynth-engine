#include "SoundUnit.h"
#include "VoiceCost.h"

#include "diagnostics/FlightRecorder.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace coolsynth::synth::v3
{
    namespace
    {
        /** The sources a fraction t of the way from the block's start to its end (D179). */
        ModSources between(const ModSources& before, const ModSources& after, float t) noexcept
        {
            ModSources mixed;
            for (std::size_t i = 0; i < mixed.values.size(); ++i)
                mixed.values[i] = before.values[i] + (after.values[i] - before.values[i]) * t;
            return mixed;
        }

        /** Runs `step(piece, t, beat, end)` over the block in pieces of effectRouteStep samples, t the fraction of the
            block done at each piece's end and `end` that sample, so a slot's settings move with the routes and its own
            glide as the block goes (D179). */
        template <typename Step>
        void runInSteps(juce::AudioBuffer<float>& audio, int n, const InsertContext& beat, Step&& step) noexcept
        {
            for (int offset = 0; offset < n; offset += effectRouteStep)
            {
                const int length = std::min(effectRouteStep, n - offset);
                float* channels[2] = { audio.getWritePointer(0) + offset, audio.getWritePointer(1) + offset };
                juce::AudioBuffer<float> piece(channels, 2, length);
                InsertContext at = beat;
                at.beatsAtStart += beat.beatsPerSample * offset;
                step(piece, static_cast<float>(offset + length) / static_cast<float>(n), at, offset + length);
            }
        }

        /** An effect's first twelve values, as the live record keeps them (0.35.0: the EQ's band types and Output, P13 to
            P17, are not in it). */
        std::array<float, maxSlotParameters> liveValues(const std::array<float, maxEffectParameters>& p) noexcept
        {
            std::array<float, maxSlotParameters> out {};
            std::copy_n(p.begin(), maxSlotParameters, out.begin());
            return out;
        }

        /** Knob 8, Space (D176): a reverb's, delay's or room's wet share times 2^space, so twice at the top and half
            at the bottom; other effects as they are. The effects smooth their mix themselves. */
        InsertSettings withSpace(const InsertSettings& settings, float space) noexcept
        {
            if (space == 0.0f)
                return settings;
            std::size_t mix = 0;
            if (settings.type == insertType::delay || settings.type == insertType::reverb)
                mix = 2;
            else if (settings.type == insertType::room)
                mix = 3;
            else
                return settings;
            auto spaced = settings;
            spaced.p[mix] = std::clamp(settings.p[mix] * std::exp2(std::clamp(space, -1.0f, 1.0f)), 0.0f, 1.0f);
            return spaced;
        }

        /** Silences NaN and infinity in a stage's output; how many there were. A broken value in a filter's or a
            reverb's state stays there and would silence the sound until a panic: the stage is reset instead (D170). */
        int scrubBroken(float* left, float* right, int n) noexcept
        {
            int broken = 0;
            for (int i = 0; i < n; ++i)
            {
                if (! std::isfinite(left[i]))
                {
                    left[i] = 0.0f;
                    ++broken;
                }
                if (! std::isfinite(right[i]))
                {
                    right[i] = 0.0f;
                    ++broken;
                }
            }
            return broken;
        }

        /** A slot's output into its trace (WP10), the two sides' mean; an empty slot's ring keeps nothing. */
        void pushTrace(TraceRing& ring, bool filled, const juce::AudioBuffer<float>& audio, int n) noexcept
        {
            if (! filled)
            {
                ring.restart();
                return;
            }
            ring.pushMean(audio.getReadPointer(0), audio.getReadPointer(1), n);
        }

        void reportBroken(int stage, int samples) noexcept
        {
            diag::record(diag::Event::stageBroken, stage, samples);
        }

        // The flight recorder's stage timing: two clock reads per stage, kept for the block's slowest one.
        struct StageClock
        {
            StageTiming& slowest;
            int code;
            double start = juce::Time::getMillisecondCounterHiRes();
            ~StageClock()
            {
                const float took = static_cast<float>(juce::Time::getMillisecondCounterHiRes() - start);
                if (took > slowest.milliseconds)
                    slowest = { code, took };
            }
        };
    }

    SoundUnit::SoundUnit(EngineShape shape)
        : unitShape(shape), partsHeld(shape.layerB ? partCount : 1)
    {
        for (int p = 0; p < partsHeld; ++p)
            parts[static_cast<std::size_t>(p)] = std::make_unique<Part>();
        for (auto& sent : sentNote)
            sent.fill(-1);
    }

    void SoundUnit::prepare(double sampleRate, int maxBlockSize, std::uint32_t seed, bool oversample, bool high)
    {
        const int block = std::max(1, maxBlockSize);
        hostRate = std::max(1000.0, sampleRate);
        parts[0]->prepare(sampleRate, block, seed, oversample, high);
        if (parts[1] != nullptr)
            parts[1]->prepare(sampleRate, block, seed ^ 0xB0000u, oversample, high);
        // A key struck again under a new transpose is a note-off and a note-on; a mode change adds one event.
        for (auto& events : partEvents)
            events.assign(static_cast<std::size_t>(2 * coolsynth::synth::maxEngineEventsPerBlock + 2), {});
        for (auto& events : pieceEvents)
            events.assign(static_cast<std::size_t>(2 * coolsynth::synth::maxEngineEventsPerBlock + 2), {});
        for (auto& line : playedLines)
            line.events.assign(static_cast<std::size_t>(2 * coolsynth::synth::maxEngineEventsPerBlock + 2), {});
        clearArpLines();
        // The followers' cell: one frame in host samples at this quality (16 at Standard under 70 kHz, 8 at High).
        followerCell = std::max(1, Voice::maxSubBlock / parts[0]->oversampling());
        for (auto& f : followers)
            f.prepare(hostRate, followerCell);
        followerValues = {};
        cellPeaks = {};
        followerPhase = 0;
        // Each effect slot its own random numbers (D221), from the sound's seed and the slot's place (D162).
        std::uint32_t place = 0;
        if (unitShape.effects)
        {
            for (auto& slots : inserts)
                for (auto& slot : slots)
                    slot.prepare(sampleRate, block, seed * 0x9E3779B1u + 0x51A70000u + ++place, high);
            for (auto& slot : *masterSlots)
                slot.prepare(sampleRate, block, seed * 0x9E3779B1u + 0x4A570000u + ++place, high);
            for (int p = 0; p < partsHeld; ++p)
                for (auto& ring : insertTraces[static_cast<std::size_t>(p)])
                    ring.prepare(hostRate);
            for (auto& ring : masterTraces)
                ring.prepare(hostRate);
            scopeRing.prepare(hostRate);
        }
        tracesRunning = false;
        work.setSize(2, block, false, true, true);
        for (auto& buffer : partBuffers)
            buffer.setSize(2, block, false, true, true);
        dryBus.setSize(2, block, false, true, true);
        scopeBus.assign(static_cast<std::size_t>(block), 0.0f);
        masterGain.reset(sampleRate, masterGainRampSeconds);
        glideSamples = static_cast<int>(std::lround(effectValueGlideSeconds * hostRate));
        for (auto& ramps : mixRamps)
            for (auto* ramp : { &ramps.wetLeft, &ramps.wetRight, &ramps.dryLeft, &ramps.dryRight })
                ramp->reset(sampleRate, layerMixRampSeconds);
        // Freshly prepared voices are left as they are: a reset would draw their random phases and drifts again, and
        // every preset would start from other random values than it was levelled and auditioned with.
        for (auto& sent : sentNote)
            sent.fill(-1);
        partEventCount.fill(0);
        wasActive = { true, false };
        mixPrimed = false;
        tailing = {};
        tailQuiet = {};
        masterGain.setCurrentAndTargetValue(1.0f);
        masterPrimed = false;
        peak = 0.0f;
        freeBeats = 0.0;
        mixSnap = {};
        fadingLayer = -1;
    }

    void SoundUnit::clearEffects() noexcept
    {
        if (! unitShape.effects)
            return;
        for (auto& slots : inserts)
            for (auto& slot : slots)
                slot.clear();
        for (auto& slot : *masterSlots)
            slot.clear();
    }

    void SoundUnit::SlotGlide::follow(const InsertSettings& s, int length, bool snapAll) noexcept
    {
        const bool fresh = snapAll || s.type != type;
        type = s.type;
        const auto& d = insertDescriptor(s.type);
        for (std::size_t i = 0; i < values.size(); ++i)
        {
            const bool glides = static_cast<int>(i) < d.usedParams && d.params[i].unit != Unit::choice;
            if (fresh || ! glides)
                values[i].snap(s.p[i]);
            else
                values[i].follow(s.p[i], length);
        }
    }

    bool SoundUnit::SlotGlide::moving() const noexcept
    {
        return std::any_of(values.begin(), values.end(), [](const ValueGlide& v) { return v.left > 0; });
    }

    InsertSettings SoundUnit::SlotGlide::at(const InsertSettings& s, int offset) const noexcept
    {
        auto moved = s;
        for (std::size_t i = 0; i < values.size(); ++i)
            moved.p[i] = values[i].at(offset);
        return moved;
    }

    void SoundUnit::SlotGlide::skip(int n) noexcept
    {
        for (auto& v : values)
            v.skip(n);
    }

    void SoundUnit::panic() noexcept
    {
        for (int p = 0; p < partsHeld; ++p)
            parts[static_cast<std::size_t>(p)]->reset();
        for (auto& sent : sentNote)
            sent.fill(-1);
        clearEffects();
        partEventCount.fill(0);
        missedEvents = {};
        clearArpLines();
        wasActive = { true, false };
        mixPrimed = false;
        tailing = {};
        tailQuiet = {};
        masterGain.setCurrentAndTargetValue(1.0f);
        masterPrimed = false;
        peak = 0.0f;
        freeBeats = 0.0;
        mixSnap = {};
        fadingLayer = -1;
        for (auto& f : followers)
            f.reset();
        followerValues = {};
        cellPeaks = {};
        followerPhase = 0;
    }

    void SoundUnit::endLayer(int layer) noexcept
    {
        if (layer < 0 || layer >= partsHeld)
            return;
        const auto p = static_cast<std::size_t>(layer);
        parts[p]->reset();
        parts[p]->reseed();
        sentNote[p].fill(-1);
        partEventCount[p] = 0;
        playedLines[p].reset();
        if (unitShape.effects)
            for (auto& slot : inserts[p])
            {
                slot.clear();
                slot.reseed();
            }
        for (auto& glide : insertGlides[p])
            glide.type = -1; // the new sound's values at once
        for (auto& ring : insertTraces[p])
            ring.restart();
        tailing[p] = false;
        tailQuiet[p] = 0;
        mixSnap[p] = true;
        followers[p].reset(); // the new sound's follower starts from silence (0.27.0)
        followerValues[p] = 0.0f;
        if (fadingLayer == layer)
            fadingLayer = -1;
    }

    void SoundUnit::reseed() noexcept
    {
        for (int p = 0; p < partsHeld; ++p)
            parts[static_cast<std::size_t>(p)]->reseed();
        if (unitShape.effects)
        {
            for (auto& slots : inserts)
                for (auto& slot : slots)
                    slot.reseed();
            for (auto& slot : *masterSlots)
                slot.reseed();
        }
        freeBeats = 0.0;
    }

    bool SoundUnit::shedQuietestReleased() noexcept
    {
        int bestPart = -1, bestVoice = -1;
        float quietest = std::numeric_limits<float>::max();
        for (int p = 0; p < partsHeld; ++p)
        {
            float level = 0.0f;
            if (const int v = parts[static_cast<std::size_t>(p)]->quietestReleased(level); v >= 0 && level < quietest)
            {
                quietest = level;
                bestPart = p;
                bestVoice = v;
            }
        }
        if (bestPart < 0)
            return false;
        parts[static_cast<std::size_t>(bestPart)]->fadeOutVoice(bestVoice);
        return true;
    }

    bool SoundUnit::readsFollower(const PartSettings& settings) noexcept
    {
        const auto& matrix = settings.voice.matrix;
        for (int i = 0; i < std::min(matrix.count, static_cast<int>(matrix.slots.size())); ++i)
        {
            const auto& row = matrix.slots[static_cast<std::size_t>(i)];
            if (row.source == ModSource::follower || row.via == ModSource::follower)
                return true;
        }
        for (const auto& route : settings.effectRoutes)
            if (route.source == ModSource::follower || route.via == ModSource::follower)
                return true;
        return false;
    }

    void SoundUnit::followAlong(int start, int length, const std::array<bool, partCount>& rendered, const EngineSettings& settings) noexcept
    {
        // The cells this stretch crosses: each layer's peak over the part of a cell in it, and at a cell's end both
        // detectors move on from their input's peak (0.27.0). A layer that did not render is silence.
        for (int at = start; at < start + length;)
        {
            const int span = std::min(start + length - at, followerCell - followerPhase);
            for (std::size_t p = 0; p < partCount; ++p)
                if (rendered[p])
                    cellPeaks[p] = std::max(cellPeaks[p], livePeakOf(partBuffers[p].getReadPointer(0) + at, partBuffers[p].getReadPointer(1) + at, span));
            at += span;
            followerPhase += span;
            if (followerPhase < followerCell)
                continue;
            followerPhase = 0;
            for (std::size_t f = 0; f < partCount; ++f)
            {
                const auto& s = settings.parts[f].follower;
                const std::size_t from = s.input == FollowerSettings::otherLayer ? 1 - f : f;
                followers[f].endCell(cellPeaks[from], s);
                followerValues[f] = followers[f].value(s);
            }
            cellPeaks = {};
        }
    }

    SoundUnit::MixGains SoundUnit::gainsFor(const PartMix& mix) noexcept
    {
        const float level = mix.levelDb <= silentLevelDb ? 0.0f : juce::Decibels::decibelsToGain(std::min(mix.levelDb, 12.0f));
        const float pan = std::clamp(mix.pan, -1.0f, 1.0f);
        const float left = level * (pan > 0.0f ? 1.0f - pan : 1.0f);
        const float right = level * (pan < 0.0f ? 1.0f + pan : 1.0f);
        const float fx = std::clamp(mix.fx, 0.0f, 1.0f);
        return { left * fx, right * fx, left * (1.0f - fx), right * (1.0f - fx) };
    }

    void SoundUnit::pushEvent(int partIndex, const EngineMidiEvent& event) noexcept
    {
        auto& events = partEvents[static_cast<std::size_t>(partIndex)];
        auto& count = partEventCount[static_cast<std::size_t>(partIndex)];
        if (count < static_cast<int>(events.size()))
            events[static_cast<std::size_t>(count++)] = event;
    }

    void SoundUnit::pushNote(int partIndex, EngineMidiEventType type, int note, float value, int offset, float gain,
                             std::uint32_t hostNote, bool audition) noexcept
    {
        EngineMidiEvent event;
        event.type = type;
        event.sampleOffset = offset;
        event.noteNumber = static_cast<std::uint8_t>(note);
        event.value = value;
        event.gain = gain;
        event.hostNote = hostNote;
        event.audition = audition;
        pushEvent(partIndex, event);
    }

    float SoundUnit::velocityShare(int layer, int velocity, int split, int fade) noexcept
    {
        // Soft keys to layer A, hard keys to layer B (D190). Inside the fade the two cross at equal power, so the
        // pair is as loud as either alone.
        if (fade <= 0)
            return (layer == 0) == (velocity < split) ? 1.0f : 0.0f;
        const float x = std::clamp((static_cast<float>(velocity) - (static_cast<float>(split) - 0.5f * static_cast<float>(fade)))
                                       / static_cast<float>(fade), 0.0f, 1.0f);
        const float quarter = 0.5f * juce::MathConstants<float>::pi * x;
        return layer == 0 ? std::cos(quarter) : std::sin(quarter);
    }

    float SoundUnit::keyShare(int layer, int key, float value, bool both, const EngineSettings& settings) noexcept
    {
        if (! both)
            return 1.0f;
        const auto& mix = settings.mix[static_cast<std::size_t>(layer)];
        const int velocity = std::clamp(static_cast<int>(std::lround(value * 127.0f)), 1, 127);
        if (velocity < mix.velocityLow || velocity > mix.velocityHigh
            || (settings.partMode == PartMode::split && (key < mix.keyLow || key > mix.keyHigh)))
            return 0.0f;
        if (settings.partMode != PartMode::velocity)
            return 1.0f;
        const float gain = velocityShare(layer, velocity, settings.velocitySplit, settings.velocityFade);
        return gain > 1.0e-4f ? gain : 0.0f;
    }

    ArpKeys::Line SoundUnit::arpLine(int layer) const noexcept
    {
        ArpKeys::Line line;
        // Stacked, both layers were given the same keys: layer B adds those layer A did not get (a split's other hand)
        for (int p = 0; p < partsHeld; ++p)
            if ((layer < 0 || p == layer) && lineGoesOn(p))
                line.addMissing(playedLines[static_cast<std::size_t>(p)].keys.line());
        return line;
    }

    void SoundUnit::followArpLines(const EngineSettings& settings, const std::array<bool, partCount>& active,
                                   const EngineTransportInfo& transport) noexcept
    {
        const bool stops = transportPlayed && ! transport.hostIsPlaying;
        transportPlayed = transport.hostIsPlaying;
        const bool starts = std::exchange(lineStarts, false);
        for (int p = 0; p < partsHeld; ++p)
        {
            const auto index = static_cast<std::size_t>(p);
            const auto& arp = settings.parts[index].arp;
            auto& played = playedLines[index];
            // as Part::renderChunk has its own: Hold, the switch, a line to start, then the block's keys
            played.keys.followLatch(arp.latch);
            if (std::exchange(played.arpOn, arp.enabled) != arp.enabled)
                played.keys.arpSwitched(arp.enabled);
            if (starts && (lineLayer < 0 || lineLayer == p) && active[index] && takesArpLine(settings.parts[index]) && ! played.keys.anything())
            {
                const int transpose = settings.mix[index].transpose;
                ArpKeys::Line asPlayed, asSent;
                ArpKeys::Mask taken {};
                float gain = 1.0f;
                for (int i = 0; i < lineToStart.count; ++i)
                {
                    const auto& press = lineToStart.presses[static_cast<std::size_t>(i)];
                    const int note = press.key + transpose;
                    const float share = keyShare(p, press.key, press.velocity, active[0] && active[1], settings);
                    if (share <= 0.0f || note < 0 || note > 127)
                        continue;
                    gain = share;
                    ArpKeys::set(taken, press.key);
                    auto sent = press;
                    sent.key = static_cast<std::uint8_t>(note);
                    sent.with = {};
                    for (int k = 0; k < 128; ++k)
                        if (ArpKeys::has(press.with, k) && ArpKeys::has(taken, k))
                            ArpKeys::set(sent.with, k + transpose);
                    asPlayed.add(press);
                    asSent.add(sent);
                }
                if (asSent.count > 0)
                {
                    parts[index]->startArpLine(asSent, gain);
                    played.keys.takeLine(asPlayed);
                }
            }
            played.keys.follow(std::span<const EngineMidiEvent>(played.events.data(), static_cast<std::size_t>(played.eventCount)), arp.enabled);
            played.eventCount = 0;
            // after the keys: a key in the block of the transport's stop does not start the arp again there either
            played.stopped = stops || (played.stopped && ! transport.hostIsPlaying);
        }
    }

    void SoundUnit::routeEvents(std::span<const EngineMidiEvent> events, const EngineSettings& settings,
                                const std::array<bool, partCount>& active) noexcept
    {
        for (int p = 0; p < partCount; ++p)
        {
            const auto index = static_cast<std::size_t>(p);
            partEventCount[index] = 0;
            if (wasActive[index] && ! active[index])
            {
                // The mode took this part off the keys: it lets go of what it holds and rings out.
                EngineMidiEvent release;
                release.type = EngineMidiEventType::allNotesOff;
                pushEvent(p, release);
                sentNote[index].fill(-1);
            }
            wasActive[index] = active[index];
        }

        const bool both = active[0] && active[1];
        const auto missed = std::exchange(missedEvents, {});
        int at = -1;
        for (const auto& event : events)
        {
            ++at;
            const int key = std::min(127, static_cast<int>(event.noteNumber));
            switch (event.type)
            {
                case EngineMidiEventType::noteOn:
                    for (int p = 0; p < partCount; ++p)
                    {
                        const auto index = static_cast<std::size_t>(p);
                        if (at < missed[index])
                            continue; // pressed before this layer's sound was loaded
                        const auto& mix = settings.mix[index];
                        auto& sent = sentNote[index][static_cast<std::size_t>(key)];
                        auto& played = playedLines[index];

                        const float gain = active[index] ? keyShare(p, key, event.value, both, settings) : 0.0f;
                        const int note = key + mix.transpose;
                        const bool plays = gain > 0.0f && note >= 0 && note <= 127;

                        if (sent >= 0 && (! plays || sent != note))
                        {
                            pushNote(p, EngineMidiEventType::noteOff, sent, 0.0f, event.sampleOffset);
                            sent = -1;
                            if (! plays)
                            {
                                auto up = event;
                                up.type = EngineMidiEventType::noteOff;
                                played.push(up);
                            }
                        }
                        if (plays)
                        {
                            played.push(event);
                            if (settings.parts[index].arp.enabled && ! event.audition)
                                played.cut = played.stopped = false; // the arp's own again
                            pushNote(p, EngineMidiEventType::noteOn, note, event.value, event.sampleOffset, gain, event.hostNote, event.audition);
                            sent = static_cast<std::int8_t>(note);
                        }
                    }
                    break;

                case EngineMidiEventType::noteOff:
                    for (int p = 0; p < partCount; ++p)
                    {
                        auto& sent = sentNote[static_cast<std::size_t>(p)][static_cast<std::size_t>(key)];
                        if (sent >= 0)
                        {
                            pushNote(p, EngineMidiEventType::noteOff, sent, event.value, event.sampleOffset);
                            sent = -1;
                            playedLines[static_cast<std::size_t>(p)].push(event);
                        }
                    }
                    break;

                case EngineMidiEventType::polyPressure:
                    // A key's pressure goes to the note that key sent each part (its transpose applied).
                    for (int p = 0; p < partCount; ++p)
                        if (const int sent = sentNote[static_cast<std::size_t>(p)][static_cast<std::size_t>(key)]; sent >= 0)
                            pushNote(p, EngineMidiEventType::polyPressure, sent, event.value, event.sampleOffset);
                    break;

                case EngineMidiEventType::allNotesOff:
                case EngineMidiEventType::allSoundOff:
                    for (auto& sent : sentNote)
                        sent.fill(-1);
                    [[fallthrough]];
                default:
                    for (int p = 0; p < partCount; ++p)
                        pushEvent(p, event);
                    if (event.type == EngineMidiEventType::allNotesOff || event.type == EngineMidiEventType::allSoundOff
                        || event.type == EngineMidiEventType::resetControllers)
                        for (auto& played : playedLines)
                        {
                            played.push(event);
                            played.cut = true;
                        }
                    break;
            }
        }
    }

    void SoundUnit::render(float* sumLeft, float* sumRight, int n, std::span<const EngineMidiEvent> events,
                           const EngineSettings& settings, const EngineTransportInfo& transport,
                           float fadeFrom, float fadeTo, StageTiming& slowest) noexcept
    {
        // The live tap (LiveTap.h): filled over this block, only while a window wants it; the engine publishes it.
        LiveFrame* const live = liveTap != nullptr && liveTap->wanted() ? &liveFrame : nullptr;
        liveFilled = live != nullptr;
        if (live != nullptr)
            liveFrame = {};
        // The meters and the scope (WP32): the held meters start again once the panel took the last record, and when live
        // turns on; the compressors keep their input while live; the scope's stage is read once a block.
        int scopeCode = -1;
        if (live != nullptr)
        {
            if (! tracesRunning || liveTap->taken())
                heldMeters = {};
            if (! tracesRunning)
                setMetering(true);
            scopeCode = liveTap->scopeAsked();
            scopeLayerShown = liveTap->scopeLayer();
            scopeDefault = liveTap->scopeIsDefault();
            if (scopeCode != scopeShown || ! tracesRunning)
            {
                scopeRing.restart();
                scopeShown = scopeCode;
                scopeTail = false;
            }
        }
        else if (tracesRunning)
            setMetering(false);
        // A voice stage (a layer's G1 .. P3 or its Amp) is fed by that layer's newest voice; the others by the buses.
        const int scopeVoiceLayer = scopeCode >= 0 && scopeCode < liveScopeMaster && scopeCode % 16 <= liveTraceAmp ? scopeCode / 16 : -1;

        // The effects' traces (WP10) start again after a block that kept none.
        if (live != nullptr && ! tracesRunning)
        {
            for (auto& rings : insertTraces)
                for (auto& ring : rings)
                    ring.restart();
            for (auto& ring : masterTraces)
                ring.restart();
            untilSnapshot = 0.0;
        }
        tracesRunning = live != nullptr;

        // A layer with every slot Off is left out (D190): it costs nothing, and the other has every key.
        // A shape without layer B never plays it (D270).
        const std::array<bool, partCount> active { ! layerEmpty(settings.parts[0]),
                                                   parts[1] != nullptr && ! layerEmpty(settings.parts[1]) };
        routeEvents(events, settings, active);
        followArpLines(settings, active, transport);

        std::array<int, partCount> voices { voicesWanted(settings.parts[0]), voicesWanted(settings.parts[1]) };
        if (active[0] && active[1])
            voices = voiceLimits(voices);
        // The voice cap (D222): as many as the patch's worst case lets fit its share of a block, the same live and
        // bounced, on every computer.
        voices = voiceCost::cap(settings, active, voices, hostRate);
        for (std::size_t p = 0; p < parts.size(); ++p)
            limitsNow[p] = active[p] ? voices[p] : 0;

        // Where each part's part-wide sources stood before this block: the effect routes ramp from there (D179).
        const auto held = static_cast<std::size_t>(partsHeld);
        std::array<ModSources, partCount> sourcesBefore {};
        for (std::size_t p = 0; p < held; ++p)
            sourcesBefore[p] = parts[p]->effectSources();

        // The voices first: both parts, each into its own buffer.
        std::array<bool, partCount> rendered {};
        bool soundOff = false;
        bool phraseStart = false;
        std::array<bool, partCount> renders {};
        for (std::size_t p = 0; p < held; ++p)
        {
            auto& part = *parts[p];
            // A part the mode leaves out costs nothing once it has rung out.
            if (! active[p] && partEventCount[p] == 0 && ! part.isSounding())
            {
                part.traceGap(); // its traces start again when it plays again (WP10)
                continue;
            }
            renders[p] = true;

            auto& patch = resolved[p];
            patch = settings.parts[p];
            if (patch.playMode == PlayMode::poly)
                patch.polyphony = voices[p];
            else if (patch.playMode == PlayMode::unison)
                patch.unisonVoices = std::max(2, voices[p]); // unison needs two; the cap's one would be mono
            patch.tuneSemitones = settings.mix[p].fineCents * 0.01f;
            if (live != nullptr && static_cast<int>(p) == scopeVoiceLayer)
                std::fill_n(scopeBus.data(), n, 0.0f);
        }
        // Where in this block each layer's newest voice last changed (the scope starts again there), or -1.
        std::array<int, partCount> scopeFrom { -1, -1 };
        const auto renderLayer = [&](std::size_t p, int start, int length, std::span<const EngineMidiEvent> partSpan,
                                     const EngineTransportInfo& at)
        {
            auto& part = *parts[p];
            part.setFollower(followerValues[p]);
            if (live != nullptr)
            {
                const bool scoped = static_cast<int>(p) == scopeVoiceLayer;
                part.setScope(scoped ? scopeBus.data() + start : nullptr, scoped ? scopeCode % 16 : -1);
            }
            part.render(partBuffers[p].getWritePointer(0) + start, partBuffers[p].getWritePointer(1) + start, length, partSpan,
                        resolved[p], at, live != nullptr);
            if (live != nullptr && part.scopeRestart() >= 0)
                scopeFrom[p] = start + part.scopeRestart();
        };
        // CoolSynth 0.27.0: while a routing reads an envelope follower, the layers render interleaved in pieces that end
        // at each of the followers' cells, so every frame reads the follower as it stood at its cell's start, whatever the
        // host's block. With none read (every sound before 0.27.0), each layer renders its whole block, as before.
        const bool pieces = (renders[0] && readsFollower(resolved[0])) || (renders[1] && readsFollower(resolved[1]));
        if (! pieces)
        {
            for (std::size_t p = 0; p < held; ++p)
                if (renders[p])
                {
                    const StageClock stageClock { slowest, p == 0 ? 1 : 2 };
                    renderLayer(p, 0, n, std::span<const EngineMidiEvent>(partEvents[p].data(), static_cast<std::size_t>(partEventCount[p])), transport);
                }
            followAlong(0, n, renders, settings); // the followers' values for the panel, and for a routing that comes
        }
        else
        {
            const StageClock stageClock { slowest, 1 };
            std::array<int, partCount> nextEvent {};
            for (int start = 0; start < n;)
            {
                const int length = std::min(n - start, followerCell - followerPhase);
                auto at = transport;
                if (at.hostHasTempo && at.hostBpm > 0.0)
                    at.hostPpqAtBlockStart += at.hostBpm / 60.0 / hostRate * static_cast<double>(start);
                for (std::size_t p = 0; p < held; ++p)
                {
                    if (! renders[p])
                        continue;
                    // this piece's events, offsets from its start, as the engine cuts a long host block (EngineV3::render)
                    std::size_t count = 0;
                    auto& next = nextEvent[p];
                    while (next < partEventCount[p] && partEvents[p][static_cast<std::size_t>(next)].sampleOffset < start + length
                           && count < pieceEvents[p].size())
                    {
                        auto event = partEvents[p][static_cast<std::size_t>(next++)];
                        event.sampleOffset = std::max(0, event.sampleOffset - start);
                        pieceEvents[p][count++] = event;
                    }
                    renderLayer(p, start, length, std::span<const EngineMidiEvent>(pieceEvents[p].data(), count), at);
                }
                followAlong(start, length, renders, settings);
                start += length;
            }
        }
        for (std::size_t p = 0; p < held; ++p)
        {
            if (! renders[p])
                continue;
            auto& part = *parts[p];
            const int broken = scrubBroken(partBuffers[p].getWritePointer(0), partBuffers[p].getWritePointer(1), n);
            if (broken > 0)
            {
                part.reset();
                playedLines[p].reset();
                reportBroken(p == 0 ? 1 : 2, broken);
            }
            soundOff = part.consumeSoundOff() || soundOff;
            phraseStart = part.consumePhraseStart() || phraseStart;
            rendered[p] = true;
            if (live != nullptr)
            {
                // The voice stages (any one voice, before its Amp) and the Amp: the layer's bus after the headroom.
                auto& stages = heldMeters.layerStage[p];
                part.takeStagePeaks(stages.data());
                auto& amp = stages[static_cast<std::size_t>(liveTraceAmp)];
                amp = std::max({ amp, livePeakOf(partBuffers[p].getReadPointer(0), partBuffers[p].getReadPointer(1), n) });
                if (static_cast<int>(p) == scopeVoiceLayer)
                {
                    const int from = scopeFrom[p]; // a newer voice: the scope starts again from its first sample
                    if (from >= 0)
                        scopeRing.restart();
                    const int at = std::clamp(from, 0, n);
                    scopeRing.push(scopeBus.data() + at, n - at, Part::voiceHeadroom);
                }
            }
        }
        if (live != nullptr)
            for (std::size_t p = 0; p < held; ++p)
            {
                auto& layer = live->layers[p];
                parts[p]->fillLive(layer, rendered[p] ? resolved[p] : settings.parts[p]);
                live->followers[p] = followerValues[p]; // 0.27.0
                // The Amp's level and pan in use (WP10): the layer's mix as played, with the newest voice's routes to its
                // level (a gain, 0 to 1) and pan (0 with no voice sounding).
                const auto& mix = settings.mix[p];
                const float routed = std::clamp(1.0f + layer.loudness, 0.0f, 1.0f);
                layer.ampLevelDb = std::clamp(mix.levelDb + juce::Decibels::gainToDecibels(routed, -100.0f), silentLevelDb, 6.0f);
                layer.ampPan = std::clamp(mix.pan + layer.pan, -1.0f, 1.0f);
            }

        if (soundOff)
            clearEffects();

        // Tempo and beat: the host's while it plays, otherwise the arp's tempo and a count that
        // starts again with the first note after silence. Synced delays and pumps follow them.
        const bool hostTempo = transport.hostHasTempo && transport.hostBpm > 0.0;
        const double bpm = hostTempo ? transport.hostBpm : std::clamp(static_cast<double>(settings.parts[0].arp.internalTempoBpm), 20.0, 400.0);
        InsertContext beat;
        beat.bpm = bpm;
        beat.beatsPerSample = bpm / 60.0 / hostRate;
        if (hostTempo && transport.hostHasPpq && transport.hostIsPlaying)
        {
            beat.beatsAtStart = transport.hostPpqAtBlockStart;
            freeBeats = transport.hostPpqAtBlockStart + beat.beatsPerSample * n;
        }
        else
        {
            if (phraseStart)
                freeBeats = 0.0;
            beat.beatsAtStart = freeBeats;
            freeBeats += beat.beatsPerSample * n;
        }

        // Then each part through its inserts and into the mix.
        juce::AudioBuffer<float> stereo(work.getArrayOfWritePointers(), 2, n);
        stereo.clear();
        float* l = stereo.getWritePointer(0);
        float* r = stereo.getWritePointer(1);
        float* dryLeft = dryBus.getWritePointer(0);
        float* dryRight = dryBus.getWritePointer(1);
        bool dryUsed = false;
        if (mixPrimed)
            spaceGlide.follow(settings.space, glideSamples);
        else
            spaceGlide.snap(settings.space);
        for (std::size_t p = 0; p < held; ++p)
        {
            // A layer left with every slot Off has no voices to render, but its inserts ring on, on silence, until their
            // output has stayed under tailQuietLevel for tailQuietSeconds; then they are cleared, so no frozen line comes
            // back when the layer plays again (the click fixes' "Layer tails", C8: they stopped at once, and went on from
            // where they stopped).
            const bool tail = ! rendered[p] && tailing[p] && unitShape.effects;

            // The gains move toward the mix over layerMixRampSeconds; the first block after a prepare or a panic, and a
            // layer that did not play, take it at once.
            const auto target = gainsFor(settings.mix[p]);
            auto& ramps = mixRamps[p];
            const std::array<std::pair<GainRamp*, float>, 4> each { { { &ramps.wetLeft, target.wetLeft }, { &ramps.wetRight, target.wetRight },
                                                                      { &ramps.dryLeft, target.dryLeft }, { &ramps.dryRight, target.dryRight } } };
            for (const auto& [ramp, value] : each)
            {
                if (mixPrimed && (rendered[p] || tail) && ! mixSnap[p])
                    ramp->setTargetValue(value);
                else
                    ramp->setCurrentAndTargetValue(value);
            }
            mixSnap[p] = false;
            if (! rendered[p] && ! tail)
            {
                for (auto& ring : insertTraces[p])
                    ring.restart();
                for (auto& glide : insertGlides[p])
                    glide.type = -1; // played again, it takes its values at once
                continue;
            }

            juce::AudioBuffer<float> partAudio(partBuffers[p].getArrayOfWritePointers(), 2, n);
            if (tail)
                partAudio.clear();
            const StageClock insertsClock { slowest, p == 0 ? 3 : 4 };
            const auto& routes = settings.parts[p].effectRoutes;
            const auto& after = parts[p]->effectSources();
            const bool routesMove = effectRoutesMove(routes, sourcesBefore[p], after);
            for (std::size_t slot = 0; unitShape.effects && slot < inserts[p].size(); ++slot)
            {
                // The record keeps the values the effect is processed with: after the glide, the routes and Space
                // (D382). A slot switched off is played as Off, its settings kept (WP10, D415).
                const auto& set = settings.inserts[p][slot];
                auto& glide = insertGlides[p][slot];
                glide.follow(set, glideSamples, ! mixPrimed);
                if (! routesMove && ! glide.moving() && ! spaceGlide.moving())
                {
                    const auto spaced = withSpace(set, settings.space);
                    inserts[p][slot].process(partAudio, spaced.played(), beat);
                    if (live != nullptr)
                        live->layers[p].inserts[slot] = liveValues(spaced.p);
                }
                else
                    runInSteps(partAudio, n, beat, [&](juce::AudioBuffer<float>& piece, float t, const InsertContext& at, int end)
                    {
                        auto moved = glide.at(set, end);
                        if (routesMove)
                            applyEffectRoutes(moved, false, static_cast<int>(slot), routes, between(sourcesBefore[p], after, t));
                        const auto spaced = withSpace(moved, spaceGlide.at(end));
                        if (live != nullptr)
                            live->layers[p].inserts[slot] = liveValues(spaced.p); // the block's last step is the one kept
                        inserts[p][slot].process(piece, spaced.played(), at);
                    });
                glide.skip(n);
                if (const int broken = scrubBroken(partAudio.getWritePointer(0), partAudio.getWritePointer(1), n); broken > 0)
                {
                    inserts[p][slot].clear();
                    reportBroken(p == 0 ? 3 : 4, broken);
                }
                if (live != nullptr)
                    pushTrace(insertTraces[p][slot], settings.inserts[p][slot].type != insertType::off, partAudio, n);
                if (live != nullptr)
                {
                    // The insert's output and its compressor's input (WP32); a slot switched off reads 0.
                    const float compressed = inserts[p][slot].takeCompressorPeak();
                    if (settings.inserts[p][slot].type != insertType::off)
                    {
                        const float* il = partAudio.getReadPointer(0);
                        const float* ir = partAudio.getReadPointer(1);
                        auto& stage = heldMeters.layerStage[p][static_cast<std::size_t>(liveTraceInsert(static_cast<int>(slot)))];
                        stage = std::max({ stage, livePeakOf(il, ir, n) });
                        auto& in = heldMeters.compressorIn[p][slot];
                        in = std::max(in, compressed);
                        if (scopeCode == static_cast<int>(p) * 16 + liveTraceInsert(static_cast<int>(slot)))
                            scopeRing.pushMean(il, ir, n);
                    }
                }
            }

            // 0.23.0: a layer taking a new sound of its own fades out here, after its inserts, as a whole unit does
            if (static_cast<int>(p) == fadingLayer)
            {
                float* fl = partAudio.getWritePointer(0);
                float* fr = partAudio.getWritePointer(1);
                const float step = (layerFadeTo - layerFadeFrom) / static_cast<float>(n);
                for (int i = 0; i < n; ++i)
                {
                    const float left = std::max(0.0f, layerFadeFrom + step * static_cast<float>(i + 1));
                    const float g = 0.5f - 0.5f * std::cos(juce::MathConstants<float>::pi * left);
                    fl[i] *= g;
                    fr[i] *= g;
                }
            }
            const float* pl = partAudio.getReadPointer(0);
            const float* pr = partAudio.getReadPointer(1);
            if (rendered[p])
            {
                tailing[p] = true;
                tailQuiet[p] = 0;
            }
            else
            {
                float tailPeak = 0.0f;
                for (int i = 0; i < n; ++i)
                    tailPeak = std::max(tailPeak, std::max(std::abs(pl[i]), std::abs(pr[i])));
                tailQuiet[p] = tailPeak < tailQuietLevel ? tailQuiet[p] + n : 0;
                if (static_cast<double>(tailQuiet[p]) >= tailQuietSeconds * hostRate)
                {
                    tailing[p] = false; // rung out: from here it rests, its lines empty
                    for (auto& slot : inserts[p])
                        slot.clear();
                }
            }
            if (live != nullptr)
            {
                // The layer's peak as it leaves its inserts, before its level and pan.
                float peakLeft = 0.0f, peakRight = 0.0f;
                for (int i = 0; i < n; ++i)
                {
                    peakLeft = std::max(peakLeft, std::abs(pl[i]));
                    peakRight = std::max(peakRight, std::abs(pr[i]));
                }
                live->layers[p].peakLeft = peakLeft;
                live->layers[p].peakRight = peakRight;
            }
            const auto sounds = [](const GainRamp& ramp) { return ramp.getCurrentValue() != 0.0f || ramp.getTargetValue() != 0.0f; };
            const bool dry = sounds(ramps.dryLeft) || sounds(ramps.dryRight);
            if (dry && ! dryUsed)
            {
                std::fill_n(dryLeft, n, 0.0f);
                std::fill_n(dryRight, n, 0.0f);
                dryUsed = true;
            }

            // The layer's fader meter (WP32): after its level, pan and effects share, wet and dry together, from a copy of
            // the ramps as they stand, before the mix moves them on.
            if (live != nullptr)
            {
                auto& fader = heldMeters.layerFader[p];
                const bool moving = ramps.wetLeft.isSmoothing() || ramps.wetRight.isSmoothing() || ramps.dryLeft.isSmoothing()
                                    || ramps.dryRight.isSmoothing();
                if (! moving)
                {
                    // gains that hold: the peak times them (a vector search, WP32's cost)
                    fader[0] = std::max(fader[0], livePeakOf(pl, pl, n) * std::abs(ramps.wetLeft.getCurrentValue() + ramps.dryLeft.getCurrentValue()));
                    fader[1] = std::max(fader[1], livePeakOf(pr, pr, n) * std::abs(ramps.wetRight.getCurrentValue() + ramps.dryRight.getCurrentValue()));
                }
                else
                {
                    auto copy = ramps;
                    for (int i = 0; i < n; ++i)
                    {
                        const float gl = copy.wetLeft.getNextValue() + copy.dryLeft.getNextValue();
                        const float gr = copy.wetRight.getNextValue() + copy.dryRight.getNextValue();
                        fader[0] = std::max(fader[0], std::abs(pl[i] * gl));
                        fader[1] = std::max(fader[1], std::abs(pr[i] * gr));
                    }
                }
            }

            // The part's gains move sample by sample, so a level, pan or effects share change never steps.
            for (int i = 0; i < n; ++i)
            {
                l[i] += pl[i] * ramps.wetLeft.getNextValue();
                r[i] += pr[i] * ramps.wetRight.getNextValue();
            }
            if (dry)
                for (int i = 0; i < n; ++i)
                {
                    dryLeft[i] += pl[i] * ramps.dryLeft.getNextValue();
                    dryRight[i] += pr[i] * ramps.dryRight.getNextValue();
                }
            else
            {
                ramps.dryLeft.skip(n); // at 0 and staying there
                ramps.dryRight.skip(n);
            }
        }
        const bool firstBlock = ! mixPrimed;
        mixPrimed = true;

        // The master slots, F1 to F6 in turn; both parts' routes may move them.
        bool masterRoutesMove = false;
        for (std::size_t p = 0; p < held; ++p)
            masterRoutesMove = masterRoutesMove || effectRoutesMove(settings.parts[p].effectRoutes, sourcesBefore[p], parts[p]->effectSources());
        for (std::size_t slot = 0; unitShape.effects && slot < masterSlots->size(); ++slot)
        {
            const StageClock masterClock { slowest, 10 + static_cast<int>(slot) };
            const auto& set = settings.master[slot];
            auto& glide = masterGlides[slot];
            glide.follow(set, glideSamples, firstBlock);
            if (! masterRoutesMove && ! glide.moving() && ! spaceGlide.moving())
            {
                const auto spaced = withSpace(set, settings.space);
                (*masterSlots)[slot].process(stereo, spaced.played(), beat);
                if (live != nullptr)
                    live->master[slot] = liveValues(spaced.p);
            }
            else
                runInSteps(stereo, n, beat, [&](juce::AudioBuffer<float>& piece, float t, const InsertContext& at, int end)
                {
                    auto moved = glide.at(set, end);
                    for (std::size_t p = 0; masterRoutesMove && p < held; ++p)
                        applyEffectRoutes(moved, true, static_cast<int>(slot), settings.parts[p].effectRoutes,
                                          between(sourcesBefore[p], parts[p]->effectSources(), t));
                    const auto spaced = withSpace(moved, spaceGlide.at(end));
                    if (live != nullptr)
                        live->master[slot] = liveValues(spaced.p); // the block's last step is the one kept
                    (*masterSlots)[slot].process(piece, spaced.played(), at);
                });
            glide.skip(n);
            if (const int broken = scrubBroken(l, r, n); broken > 0)
            {
                (*masterSlots)[slot].clear();
                reportBroken(10 + static_cast<int>(slot), broken);
            }
            if (live != nullptr)
                pushTrace(masterTraces[slot], settings.master[slot].type != insertType::off, stereo, n);
            if (live != nullptr)
            {
                // The master bus after the slot, and its compressor's input (WP32); a slot switched off reads 0.
                const float compressed = (*masterSlots)[slot].takeCompressorPeak();
                if (settings.master[slot].type != insertType::off)
                {
                    auto& stage = heldMeters.masterStage[slot];
                    stage = std::max({ stage, livePeakOf(l, r, n) });
                    heldMeters.masterCompressorIn[slot] = std::max(heldMeters.masterCompressorIn[slot], compressed);
                    if (scopeCode == liveScopeMaster + static_cast<int>(slot))
                        scopeRing.pushMean(l, r, n);
                }
            }
        }
        spaceGlide.skip(n);
        // The Effects fader's meter (WP32): the master effects' bus after F6, before the dry part joins.
        if (live != nullptr)
        {
            heldMeters.effects[0] = std::max(heldMeters.effects[0], livePeakOf(l, l, n));
            heldMeters.effects[1] = std::max(heldMeters.effects[1], livePeakOf(r, r, n));
        }

        // The traces (WP10), 60 times a second: a layer's own over its lowest note, the master's over both layers'; an
        // empty slot's, and a layer's that did not play, zero. They go into the record only then; the tap keeps the
        // latest for the records between (CoolSynth's D423).
        liveTracesNew = false;
        if (live != nullptr)
        {
            untilSnapshot -= n;
            if (untilSnapshot <= 0.0)
            {
                liveTracesNew = true;
                untilSnapshot += hostRate / traceSnapshotsPerSecond;
                untilSnapshot = std::max(untilSnapshot, 0.0);
                double masterSpan = 0.0;
                for (std::size_t p = 0; p < held; ++p)
                {
                    auto& traces = live->layers[p].traces;
                    parts[p]->snapshotTraces(traces, rendered[p] ? resolved[p] : settings.parts[p]);
                    for (int slot = 0; slot < insertSlotCount; ++slot)
                    {
                        auto& trace = traces[static_cast<std::size_t>(liveTraceInsert(slot))];
                        trace = {};
                        if (rendered[p] && unitShape.effects && settings.inserts[p][static_cast<std::size_t>(slot)].type != insertType::off)
                            insertTraces[p][static_cast<std::size_t>(slot)].snapshot(parts[p]->traceSpan(), trace);
                    }
                    if (rendered[p])
                        masterSpan = std::max(masterSpan, parts[p]->traceSpan());
                }
                for (std::size_t slot = 0; slot < masterTraces.size(); ++slot)
                {
                    live->masterTraces[slot] = {};
                    if (masterSpan > 0.0 && unitShape.effects && settings.master[slot].type != insertType::off)
                        masterTraces[slot].snapshot(masterSpan, live->masterTraces[slot]);
                }
            }
        }

        // What the parts kept out of the effects joins here.
        if (dryUsed)
        {
            for (int i = 0; i < n; ++i)
            {
                l[i] += dryLeft[i];
                r[i] += dryRight[i];
            }
        }

        // The sound's own master gain (the first block after prepare starts at the setting: ramping from unity would
        // make the first notes after loading louder than the patch), then the fade, into the engine's sum.
        if (! masterPrimed)
        {
            masterGain.setCurrentAndTargetValue(std::max(0.0f, settings.masterGainLinear));
            masterPrimed = true;
        }
        masterGain.setTargetValue(std::max(0.0f, settings.masterGainLinear));
        const float fadeStep = (fadeTo - fadeFrom) / static_cast<float>(n);
        if (live != nullptr)
        {
            // The sound's peak as it goes into the engine's sum, left and right: from a copy of the gain's ramp, so the
            // mix below moves it on as ever.
            auto gain = masterGain;
            float liveFade = fadeFrom, peakLeft = 0.0f, peakRight = 0.0f;
            for (int i = 0; i < n; ++i)
            {
                const float g = gain.getNextValue();
                liveFade += fadeStep;
                peakLeft = std::max(peakLeft, std::abs(l[i] * g * liveFade));
                peakRight = std::max(peakRight, std::abs(r[i] * g * liveFade));
            }
            live->peakLeft = peakLeft;
            live->peakRight = peakRight;
        }
        float fade = fadeFrom;
        float blockPeak = 0.0f;
        for (int i = 0; i < n; ++i)
        {
            const float g = masterGain.getNextValue();
            const float a = l[i] * g, b = r[i] * g;
            blockPeak = std::max(blockPeak, std::max(std::abs(a), std::abs(b)));
            fade += fadeStep;
            sumLeft[i] += a * fade;
            sumRight[i] += b * fade;
        }
        peak = blockPeak;

        if (live != nullptr)
        {
            // The meters as held (WP32) and the arps as they play (D504).
            live->meters = heldMeters;
            for (auto& places : live->samplePlaces)
                places.fill(-1.0f);
            for (std::size_t p = 0; p < held; ++p)
            {
                parts[p]->fillLiveArp(live->arps[p], live->arpLoops[p], n, rendered[p] ? resolved[p] : settings.parts[p]);
                parts[p]->fillLiveArpSteps(live->arpSteps[p], rendered[p] ? resolved[p] : settings.parts[p]);
                parts[p]->fillLiveSamplePlaces(live->samplePlaces[p]); // 0.35.0: the sample's play line
            }
            // What the scope syncs to and shows: a voice stage its layer's newest voice; a bus the newest voice's Amp
            // pitch in the layer in view (an insert's own layer), else the other's.
            const auto newestIn = [&](int layer, int stage, int& note) -> float
            {
                note = -1;
                if (layer < 0 || layer >= partsHeld)
                    return 0.0f;
                const auto p = static_cast<std::size_t>(layer);
                note = parts[p]->newestNote();
                return note >= 0 ? parts[p]->newestHz(stage, rendered[p] ? resolved[p] : settings.parts[p]) : 0.0f;
            };
            if (scopeVoiceLayer >= 0)
            {
                scopeHzNow = newestIn(scopeVoiceLayer, scopeCode % 16, scopeNoteNow);
                scopeWhoNow = scopeNoteNow >= 0 ? 1 : 0;
                // D563: the default, its voice ended: the main output, free-running, while the tail (a delay's, a
                // reverb's, a layer's or the master's) is heard; a new voice takes it back
                const bool tail = scopeDefault && scopeNoteNow < 0;
                if (tail != scopeTail)
                {
                    scopeRing.restart();
                    scopeTail = tail;
                }
                if (tail)
                {
                    scopeHzNow = 0.0f;
                    scopeWhoNow = 2;
                }
            }
            else
            {
                const int first = scopeCode >= 0 && scopeCode < liveScopeMaster ? scopeCode / 16 : scopeLayerShown;
                scopeHzNow = newestIn(first, liveTraceAmp, scopeNoteNow);
                if (scopeNoteNow < 0)
                    scopeHzNow = newestIn(1 - first, liveTraceAmp, scopeNoteNow);
                scopeWhoNow = 2;
            }
        }
    }

    void SoundUnit::setMetering(bool on) noexcept
    {
        for (auto& slots : inserts)
            for (auto& slot : slots)
                slot.setMetering(on);
        for (auto& slot : *masterSlots)
            slot.setMetering(on);
    }

    void SoundUnit::finishLive(const float* outLeft, const float* outRight, int n) noexcept
    {
        if (! liveFilled)
            return;
        if (scopeShown == liveScopeOutput || scopeTail)
            scopeRing.pushMean(outLeft, outRight, n);
        if (! liveTracesNew)
            return;
        // A voice stage with no voice: nothing playing. Otherwise the newest window once two cycles are written since
        // the voice or the stage changed; until then the picture before.
        if (scopeWhoNow == 1 || scopeWhoNow == 2 || scopeShown < 0)
        {
            if (scopeRing.ready(scopeHzNow))
            {
                scopeRing.snapshot(scopeHzNow, scopeHeld);
                scopeHeld.stage = scopeTail ? liveScopeOutput : scopeShown;
                scopeHeld.note = scopeNoteNow;
                // the tail ends where it is no longer heard: below -80 dB, left and right averaged (D563; -60 dB cut a reverb's last second)
                const float silentBelow = scopeTail ? 0.0001f : 0.0f;
                scopeHeld.who = scopeWhoNow == 2 && scopeNoteNow < 0 && scopeHeld.peak <= silentBelow ? 0 : scopeWhoNow;
            }
        }
        else
        {
            scopeHeld = {};
            scopeHeld.stage = scopeShown;
        }
        liveFrame.scope = scopeHeld;
    }
}
