#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include <juce_audio_basics/juce_audio_basics.h>

#include "synth/GlobalFxRack.h"
#include "Inserts.h"
#include "Part.h"

/*
    One whole sound (decision D158): the two parts with their voices, their six insert slots each,
    the six master effect slots F1..F6, the mix and the master gain, everything a preset sets. The
    engine (EngineV3.h) keeps four: the sound being played and, after a preset change, up to two
    earlier ones that ring on with everything they had, and one fading out. Each renders on its own
    and is added into the engine's sum before the soft clipper.

    Parts. A part is what the player calls a layer: a whole patch with its own note layer,
    arpeggiator and voices (D194). The part mode says which of them the keys reach (D190): Stack
    (both on every key), Split (each inside its key range) or Velocity (soft keys to A, hard keys
    to B, crossing at equal power over the fade); with both playing, each also has a velocity
    range. A part with every slot Off is empty and left out, and the other has every key. A
    part's Transpose moves the keys it is sent, and the unit remembers what it sent for every key,
    so a release always ends the note that key started, whatever changed meanwhile. A part that
    becomes empty lets go of its notes and rings out. Everything that is not a note reaches both
    parts.

    Voices. With both parts playing they share sixteen voices: each may use what its patch asks
    for (its polyphony, one voice for mono and legato, its unison count), is sure of eight, and
    gets more when the other asks for fewer.

    Inserts. Each part runs through six insert slots of its own, I1..I6, before the mix
    (Inserts.h; three before D194): any of the thirteen effects, one per slot, so two parts can be
    treated differently.

    Mix. Each part has a level, a balance and an effects share: that share of the part passes
    through the master slots, the rest joins after them, before the master gain.

    Tempo. Synced delays and pumps, in the master slots and in the inserts, follow the host's tempo and
    song position while it plays; otherwise the arp's tempo and a beat count that starts again
    with the first note after silence.
*/
namespace coolsynth::synth::v3
{
    inline constexpr int partCount = 2;

    struct EngineSettings
    {
        std::array<PartSettings, partCount> parts {};
        std::array<PartMix, partCount> mix {};
        std::array<std::array<InsertSettings, insertSlotCount>, partCount> inserts {};
        PartMode partMode = PartMode::stack;
        int velocitySplit = 64; // Velocity mode: from this velocity up, layer B (D190)
        int velocityFade = 16;  // the velocities over which A gives way to B
        std::array<InsertSettings, masterSlotCount> master {}; // F1..F6, in chain order
        float masterGainLinear = 1.0f;
        float space = 0.0f; // -1..1, knob 8 (D176): every reverb, delay and room, wetter (to twice) or drier (to half)

        // Compared value by value (CoolSynth 0.26.0, D623): the bytes between the values are not set by every copy, and
        // a comparison of the bytes found a layer A that had not changed "changed" in a Release build, so a load into
        // layer B ended layer A's notes there.
        bool operator==(const EngineSettings&) const = default;
    };

    /** For the flight recorder's tripwires: the slowest stage of a block. */
    struct StageTiming
    {
        int code = 0;              // diag::Stage: part A/B voices, inserts, master F1..F6
        float milliseconds = 0.0f;
    };

    /**
        What an engine holds (D270). CoolSynth needs all of it; a test that plays one layer with no effects and never
        changes its sound can leave the rest out and take a tenth of the memory (about 60 MB at 48 kHz instead of 640).
        What is left out is never played: its settings are ignored.
    */
    struct EngineShape
    {
        bool earlierSounds = true; // units for the sounds fading out after a sound change (0.10.4); without, the one unit plays on
        bool layerB = true;        // the second part
        bool effects = true;       // each part's insert slots and the master slots F1..F6
    };

    class SoundUnit final
    {
    public:
        static constexpr double masterGainRampSeconds = 0.02;
        static constexpr double layerMixRampSeconds = 0.02; // a layer's level, pan and effects share move over this
        static constexpr double effectValueGlideSeconds = 0.02; // an effect slot's value and Space move over this (measured: TODO 49)
        static constexpr int sharedVoices = Part::maxVoices;
        static constexpr int guaranteedVoices = sharedVoices / partCount;
        static constexpr float silentLevelDb = -60.0f; // a part level at or below this is off

        explicit SoundUnit(EngineShape shape = {});

        /** Message thread. Every buffer for blocks up to maxBlockSize; `seed` sets the voices' randomness apart. `high`:
            Quality High (CoolSynth 0.27.0), the voices at twice Standard's rate and the Drive effect at 4x. */
        void prepare(double sampleRate, int maxBlockSize, std::uint32_t seed, bool oversample = true, bool high = false);
        /** The live tap (LiveTap.h): the engine gives it to the unit playing the sound being played, and null to the
            others. A unit that has it and finds it wanted fills its record over the block; the engine adds the main
            output's peak and publishes it (CoolSynth's D382). */
        void setLiveTap(LiveTap* t) noexcept { liveTap = t; }
        /** CoolSynth 0.30.0: the host's modulation (HostModulation.h) every voice of both layers adds; null for none. */
        void setHostModulation(const HostModulation* table) noexcept
        {
            for (std::size_t p = 0; p < parts.size(); ++p)
                if (parts[p] != nullptr)
                    parts[p]->setHostModulation(table, static_cast<int>(p));
        }
        /** The host notes the voices of both layers hold, each through `mark` (Part::markHostNotes). */
        template <typename Mark>
        void markHostNotes(Mark&& mark) const
        {
            for (const auto& p : parts)
                if (p != nullptr)
                    p->markHostNotes(mark);
        }
        /** The record the last block filled, for the engine to finish and publish; null when the tap was not wanted. */
        [[nodiscard]] LiveFrame* filledLiveFrame() noexcept { return liveFilled ? &liveFrame : nullptr; }
        /** That record took the traces anew; between, the tap keeps the last ones (D423). */
        [[nodiscard]] bool filledLiveTraces() const noexcept { return liveTracesNew; }
        /** The engine, after its sum and soft clip and before it publishes a record this unit filled: the main output
            for the scope when it is asked for (WP32, code 48), and the scope's picture in the blocks that take the
            traces. */
        void finishLive(const float* outLeft, const float* outRight, int n) noexcept;
        /** Silent and idle at once: voices, held keys, effect tails, the mix's and the master gain's ramps. */
        void panic() noexcept;
        /** Every random number of the sound back to where prepare left it, the beat count at 0: a defined start (D222). */
        void reseed() noexcept;
        /** The live emergency (D222): the quietest released voice of either layer fades out. False if none. */
        bool shedQuietestReleased() noexcept;

        /** 0.23.0, a layer's own sound change: layer `layer`'s output after its inserts, into the mix and the master
            effects, times a raised cosine from `from` to `to` across the next block (1 to 0 over the engine's
            killFadeSeconds); -1 for none. */
        void fadeLayer(int layer, float from, float to) noexcept
        {
            fadingLayer = layer;
            layerFadeFrom = from;
            layerFadeTo = to;
        }
        /** The layer faded out: its voices, held keys, arp, modulators and insert tails end, its random numbers from
            their seeds, its mix taken at once when it plays again (the new sound). The other layer goes on. */
        void endLayer(int layer) noexcept;
        /** That many of the next render's first events came before each layer's sound was loaded: a key among them does
            not play that layer. */
        void missNotes(const std::array<int, partCount>& counts) noexcept { missedEvents = counts; }
        /** The latched line its arp plays, as the keys the player pressed (before transpose, split and chord), of layer
            `layer`, or with -1 of both layers, layer A's first; empty when it may not go on in another sound: the arp or
            Hold off, no line, the transport stopped or All Notes Off, All Sound Off or Reset Controllers came since the
            line's last key. */
        [[nodiscard]] ArpKeys::Line arpLine(int layer) const noexcept;
        [[nodiscard]] bool hasArpLine(int layer) const noexcept
        {
            for (int p = 0; p < partsHeld; ++p)
                if ((layer < 0 || p == layer) && lineGoesOn(p))
                    return true;
            return false;
        }
        /** The line of the sound before, for the layers (`layer`, or -1 for both) whose arp and Hold are on in the next
            render's settings: each plays the presses its keys, velocities and transpose let through. */
        void startArpLine(const ArpKeys::Line& line, int layer) noexcept
        {
            lineToStart = line;
            lineLayer = layer;
            lineStarts = true;
        }
        /** Whether layer `layer`'s arp takes a line in these settings: the layer plays, with the arp and Hold on. */
        [[nodiscard]] static bool takesArpLine(const PartSettings& settings) noexcept
        {
            return ! layerEmpty(settings) && settings.arp.enabled && settings.arp.latch;
        }

        /** A voice of the layer plays, or its inserts still ring (tailQuietSeconds after its last voice). */
        [[nodiscard]] bool layerSounding(int layer) const noexcept
        {
            const auto p = static_cast<std::size_t>(std::clamp(layer, 0, partCount - 1));
            return parts[p] != nullptr && (parts[p]->isSounding() || tailing[p]);
        }

        /**
            One block of at most the prepared size, with its events, played with `settings`, added into the sum: after
            the unit's own master gain, times a fade that moves from `fadeFrom` to `fadeTo` across the block. The
            stage times go into `slowest`.
        */
        void render(float* sumLeft, float* sumRight, int numSamples, std::span<const EngineMidiEvent> events,
                    const EngineSettings& settings, const EngineTransportInfo& transport,
                    float fadeFrom, float fadeTo, StageTiming& slowest) noexcept;

        /** A voice is still playing. */
        [[nodiscard]] bool isSounding() const noexcept { return parts[0]->isSounding() || (parts[1] != nullptr && parts[1]->isSounding()); }
        /** The largest sample of the last block, after the master gain and before the fade. */
        [[nodiscard]] float lastPeak() const noexcept { return peak; }
        [[nodiscard]] int latencySamples() const noexcept { return parts[0]->latencySamples(); }
        [[nodiscard]] int activeVoiceCount() const noexcept
        {
            return parts[0]->activeVoiceCountForTesting() + (parts[1] != nullptr ? parts[1]->activeVoiceCountForTesting() : 0);
        }
        /** The voices the playing layers may use, after the cap (D222), as of the last block. */
        [[nodiscard]] int voiceLimit() const noexcept { return limitsNow[0] + limitsNow[1]; }
        [[nodiscard]] int voiceLimitForTesting(int part) const noexcept { return limitsNow[static_cast<std::size_t>(std::clamp(part, 0, partCount - 1))]; }
        [[nodiscard]] std::uint32_t consumeLearnedChord(int partIndex) noexcept
        {
            auto& part = parts[static_cast<std::size_t>(std::clamp(partIndex, 0, partCount - 1))];
            return part != nullptr ? part->consumeLearnedChord() : 0u;
        }
        /** Layer B exists only in a shape that has it. */
        [[nodiscard]] Part& part(int index) noexcept { return *parts[static_cast<std::size_t>(index)]; }
        [[nodiscard]] const EngineShape& shape() const noexcept { return unitShape; }
        [[nodiscard]] const InsertSlot& insert(int partIndex, int slot) const noexcept
        {
            return inserts[static_cast<std::size_t>(partIndex)][static_cast<std::size_t>(slot)];
        }
        [[nodiscard]] const InsertSlot& masterSlot(int slot) const noexcept { return (*masterSlots)[static_cast<std::size_t>(slot)]; }
        /** For a test that measures other lengths of the effect values' glide; prepare sets effectValueGlideSeconds. */
        void setEffectValueGlideForTesting(double seconds) noexcept { glideSamples = std::max(0, static_cast<int>(std::lround(seconds * hostRate))); }

        /** The voices a part's patch asks for: its polyphony, one for mono, legato and kit, its unison count. */
        [[nodiscard]] static int voicesWanted(const PartSettings& settings) noexcept
        {
            switch (settings.playMode)
            {
                case PlayMode::mono:
                case PlayMode::legato:
                case PlayMode::kit:    return 1; // the kit's one voice holds every instrument (D252)
                case PlayMode::unison: return std::clamp(settings.unisonVoices, 2, Part::maxUnisonVoices);
                case PlayMode::poly:
                default:               return std::clamp(settings.polyphony, 1, Part::maxVoices);
            }
        }

        /** With both parts playing: what each may use of the sixteen. Each is sure of eight. */
        [[nodiscard]] static std::array<int, partCount> voiceLimits(const std::array<int, partCount>& wanted) noexcept
        {
            return { std::min(wanted[0], std::max(guaranteedVoices, sharedVoices - wanted[1])),
                     std::min(wanted[1], std::max(guaranteedVoices, sharedVoices - wanted[0])) };
        }

    private:
        /** One part's gains for a block: into the effects and past them, left and right. */
        struct MixGains
        {
            float wetLeft = 0.0f, wetRight = 0.0f, dryLeft = 0.0f, dryRight = 0.0f;
            [[nodiscard]] bool anyDry() const noexcept { return dryLeft != 0.0f || dryRight != 0.0f; }
        };

        [[nodiscard]] static MixGains gainsFor(const PartMix& mix) noexcept;
        void clearEffects() noexcept; // every insert and master slot silent, in a shape that has them
        void routeEvents(std::span<const EngineMidiEvent> events, const EngineSettings& settings,
                         const std::array<bool, partCount>& active) noexcept;
        void pushEvent(int partIndex, const EngineMidiEvent& event) noexcept;
        void pushNote(int partIndex, EngineMidiEventType type, int note, float value, int offset, float gain = 1.0f,
                      std::uint32_t hostNote = 0, bool audition = false) noexcept; // hostNote: the host's note it belongs to (0.30.0)
    public:
        /** A note-on's share for a layer (0 A, 1 B) in Velocity mode (D190): soft A, hard B, an equal-power crossfade. */
        [[nodiscard]] static float velocityShare(int layer, int velocity, int split, int fade) noexcept;
    private:

        EngineShape unitShape;
        int partsHeld = partCount; // 1 without layer B: parts[1] is then null
        std::array<std::unique_ptr<Part>, partCount> parts; // large: each a pool of voices with their slot arenas
        std::array<PartSettings, partCount> resolved {};   // the patch as this block plays it: voices, arp, tuning
        [[nodiscard]] bool lineGoesOn(int layer) const noexcept
        {
            const auto p = static_cast<std::size_t>(layer);
            const auto& played = playedLines[p];
            return wasActive[p] && ! played.cut && ! played.stopped && played.keys.hasLine() && parts[p]->arpHoldsLine();
        }
        /** A key's velocity and place against a layer's: its share, 0 when the layer does not play it. */
        [[nodiscard]] static float keyShare(int layer, int key, float value, bool both, const EngineSettings& settings) noexcept;

        std::array<std::array<std::int8_t, 128>, partCount> sentNote {}; // per played key: the note the part was sent, or -1
        // Each layer's keys as its arp was given them, but as the player pressed them (before the transpose): the line
        // that may go on in the next sound (arpLine). It dies with the unit.
        struct PlayedLine
        {
            ArpKeys keys;
            bool arpOn = false;
            bool cut = false;     // All Notes Off, All Sound Off or Reset Controllers since the arp's last key
            bool stopped = false; // the transport stopped since the arp's last key
            std::vector<EngineMidiEvent> events; // this block's keys that reached the layer
            int eventCount = 0;
            void reset() noexcept
            {
                keys.reset();
                arpOn = cut = stopped = false;
                eventCount = 0;
            }
            void push(const EngineMidiEvent& event) noexcept
            {
                if (eventCount < static_cast<int>(events.size()))
                    events[static_cast<std::size_t>(eventCount++)] = event;
            }
        };
        std::array<PlayedLine, partCount> playedLines;
        ArpKeys::Line lineToStart; // startArpLine's, for the next render
        int lineLayer = -1;
        bool lineStarts = false;
        bool transportPlayed = false; // in the last render
        /** After routeEvents: the played lines follow this block's settings and keys, and a line to start goes to its layers. */
        void followArpLines(const EngineSettings& settings, const std::array<bool, partCount>& active, const EngineTransportInfo& transport) noexcept;
        void clearArpLines() noexcept
        {
            for (auto& line : playedLines)
                line.reset();
            lineStarts = false;
            transportPlayed = false;
        }
        std::array<bool, partCount> wasActive { true, false };
        std::array<std::vector<EngineMidiEvent>, partCount> partEvents;
        std::array<int, partCount> partEventCount {};
        // CoolSynth 0.27.0: each layer's envelope follower. Its detector runs on the unit's own grid of followerCell host
        // samples (a frame, Voice::maxSubBlock voice samples), followerPhase into the cell now; cellPeaks: each layer's
        // peak in it so far. While a routing reads a follower the layers render interleaved in pieces that never cross a
        // cell's end, so what a frame reads never depends on where a host block was cut.
        std::array<EnvelopeFollower, partCount> followers {};
        std::array<float, partCount> followerValues {}; // each follower's value since its last cell ended
        std::array<float, partCount> cellPeaks {};
        int followerCell = 16, followerPhase = 0;
        std::array<std::vector<EngineMidiEvent>, partCount> pieceEvents; // a piece's events, offsets from its start
        /** The followers' detectors over `length` host samples from `start` of this block's layer buffers. */
        void followAlong(int start, int length, const std::array<bool, partCount>& rendered, const EngineSettings& settings) noexcept;
    public:
        /** True when a routing of this layer reads its envelope follower (a Matrix row's Source or Via, an effect route's). */
        [[nodiscard]] static bool readsFollower(const PartSettings& settings) noexcept;
        [[nodiscard]] float followerValueForTesting(int layer) const noexcept { return followerValues[static_cast<std::size_t>(layer)]; }
    private:
        // Each part's gains, each moving over layerMixRampSeconds as the master gain does (the click fixes' "Layer
        // mix", C5): over one host block they took 1.3 ms at 64 samples and one sample at a block of 1.
        using GainRamp = juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear>;
        struct MixRamps
        {
            GainRamp wetLeft, wetRight, dryLeft, dryRight;
        };
        std::array<MixRamps, partCount> mixRamps;
        bool mixPrimed = false;
        std::array<bool, partCount> mixSnap {}; // 0.23.0: a layer that took a new sound takes its mix at once
        int fadingLayer = -1;                   // 0.23.0: fadeLayer's
        float layerFadeFrom = 1.0f, layerFadeTo = 1.0f;
        std::array<int, partCount> missedEvents {}; // missNotes'

        // The effect slots' values as played (TODO 49, "Effect values bound to the host's block"): each moves to a new
        // value in a straight line over effectValueGlideSeconds of the host's samples, carried from block to block, as
        // JUCE's SmoothedValue does. Before, an effect ramped a new value across the call it came in (BlockRamp), one
        // sample long at a block of 1. A choice snaps; a new type, the first block after a prepare or a panic, and a
        // layer that did not play take every value at once. The routes come after it, so a fast route keeps its depth.
        struct ValueGlide
        {
            float now = 0.0f, target = 0.0f, step = 0.0f;
            int left = 0;
            void snap(float v) noexcept { now = target = v; step = 0.0f; left = 0; }
            [[nodiscard]] bool moving() const noexcept { return left > 0; }
            void follow(float v, int length) noexcept
            {
                if (v == target)
                    return;
                if (length <= 0)
                {
                    snap(v);
                    return;
                }
                target = v;
                step = (target - now) / static_cast<float>(length);
                left = length;
            }
            /** Its value `offset` samples into the block. */
            [[nodiscard]] float at(int offset) const noexcept { return offset >= left ? target : now + step * static_cast<float>(offset); }
            void skip(int n) noexcept
            {
                if (n >= left)
                    snap(target);
                else
                {
                    now += step * static_cast<float>(n);
                    left -= n;
                }
            }
        };
        struct SlotGlide
        {
            std::array<ValueGlide, maxEffectParameters> values;
            int type = -1;
            void follow(const InsertSettings& s, int length, bool snapAll) noexcept;
            [[nodiscard]] bool moving() const noexcept;
            /** `s` with its values as they stand `offset` samples into the block. */
            [[nodiscard]] InsertSettings at(const InsertSettings& s, int offset) const noexcept;
            void skip(int n) noexcept;
        };
        std::array<std::array<SlotGlide, insertSlotCount>, partCount> insertGlides;
        std::array<SlotGlide, masterSlotCount> masterGlides;
        ValueGlide spaceGlide;
        int glideSamples = 480;
        // A layer whose slots were all switched Off: its inserts ring on until quiet (the click fixes' "Layer tails",
        // C8), as a voice ends early (Voice.cpp).
        static constexpr float tailQuietLevel = 1.0e-5f; // -100 dB
        static constexpr double tailQuietSeconds = 0.1;
        std::array<bool, partCount> tailing {};
        std::array<int, partCount> tailQuiet {};

        // F1..F6, on the heap: each slot carries a rack, a grain buffer and a room, too much for a processor kept on a stack
        std::unique_ptr<std::array<InsertSlot, masterSlotCount>> masterSlots = std::make_unique<std::array<InsertSlot, masterSlotCount>>();
        juce::AudioBuffer<float> work;       // the stereo bus the master slots run on
        std::array<juce::AudioBuffer<float>, partCount> partBuffers; // each part's voices, then through its inserts
        std::array<std::array<InsertSlot, insertSlotCount>, partCount> inserts;
        juce::AudioBuffer<float> dryBus;     // what goes past the master slots
        juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear> masterGain;
        bool masterPrimed = false;
        float peak = 0.0f;
        double hostRate = 48000.0;
        double freeBeats = 0.0; // the beat count while no host position drives it
        std::array<int, partCount> limitsNow {}; // each layer's voices after the cap, 0 when not playing

        LiveTap* liveTap = nullptr; // the app's, while this unit plays the sound being played (LiveTap.h)
        LiveFrame liveFrame {};     // filled over a block while the tap is wanted, then published by the engine
        bool liveFilled = false;    // the last block filled it
        // The glass's traces of the inserts and the master slots (WP10), while live; they start again after a gap.
        std::array<std::array<TraceRing, insertSlotCount>, partCount> insertTraces;
        std::array<TraceRing, masterSlotCount> masterTraces;
        bool tracesRunning = false;
        // The snapshots are taken 60 times a second, not every block (a window reads at 30), and each block's record
        // carries the latest: cheaper by the blocks between, at 128 samples seven.
        static constexpr double traceSnapshotsPerSecond = 60.0;
        double untilSnapshot = 0.0; // samples
        bool liveTracesNew = false; // the last block took the traces (60 a second): the record carries them
        // The meters and the scope (WP32), while live. The meters are held from block to block until the panel takes a
        // record (LiveTap::taken), as the record itself is cleared each block.
        void setMetering(bool on) noexcept; // every insert's and master slot's compressor input, while live
        LiveMeters heldMeters {};
        ScopeRing scopeRing;
        std::vector<float> scopeBus;  // the newest voice's stage at the host's rate, for one render call
        LiveScope scopeHeld {};       // the picture shown until a new one is ready
        int scopeShown = -1;          // the code being fed, -1 before the first live block
        int scopeLayerShown = 0;
        float scopeHzNow = 0.0f;      // what the window syncs to, the newest voice's key and who, from this block
        int scopeNoteNow = -1;
        int scopeWhoNow = 0;
        bool scopeDefault = false;    // the panel chose nothing: the newest voice, then the tail (CoolSynth's D563)
        bool scopeTail = false;       // the default's voice has ended: the main output fed until silent
        static_assert(std::tuple_size_v<decltype(LiveFrame::layers)> == partCount
                      && std::tuple_size_v<decltype(LiveLayer::slots)> == generatorSlotCount + processorSlotCount
                      && std::tuple_size_v<decltype(LiveLayer::inserts)> == insertSlotCount
                      && std::tuple_size_v<decltype(LiveFrame::master)> == masterSlotCount
                      && std::tuple_size_v<decltype(LiveLayer::envelopeLevel)> == envelopeCount
                      && std::tuple_size_v<decltype(LiveLayer::lfoPhase)> == localLfoCount
                      && std::tuple_size_v<decltype(LiveLayer::globalLfoPhase)> == globalLfoCount
                      && std::tuple_size_v<decltype(LiveFrame::master)::value_type> == maxSlotParameters,
                      "the live record has the engine's shape");
    };
}
