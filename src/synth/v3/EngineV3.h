#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include <juce_audio_basics/juce_audio_basics.h>

#include "SoundUnit.h"

/*
    V3 engine (docs/design/DESIGN_V3.md sections 2, 7 and 8; decision D158): sound units, summed, then a soft
    clipper. A sound unit (SoundUnit.h) is a whole sound: two parts, their insert slots, the master
    effect slots F1..F6, the mix and the master gain.

    A preset change while notes still sound works as on a Korg Kronos or a Yamaha Montage: the notes
    held, on the keys or the pedal, go on with the sound they started with, its effects, modulators
    and mix included, and only new notes take the new preset. The engine keeps four units: the one
    being played, up to two earlier sounds still ringing, and one fading out. An earlier sound
    hears only what ends or bends its notes: the release of a key it took, the sustain pedal, the
    pitch bend, All Notes Off; the mod wheel, pressure and expression reach only the sound being
    played. Five seconds after its last key and the pedal are up, an earlier sound fades out over
    half a second; so does the oldest when a third earlier sound would ring, or when the processor
    is short of time. A sound silent for a quarter of a second ends at once. All Sound Off ends
    every earlier sound.
*/
namespace coolsynth::synth::v3
{
    /** The main output's DC blocker, before the soft clip (CoolSynth's D426): a 5 Hz one-pole high-pass per side, the
        form FM4's and the folder's have, y = x - x1 + R y1 (Julius O. Smith, "DC Blocker Software Implementations"). An
        offset or a step under a note, from any source, leaves as a hardware synth's output capacitor lets it. */
    struct OutputDcBlocker
    {
        static constexpr double cornerHz = 5.0;
        void prepare(double rate) noexcept
        {
            pole = 1.0 - 2.0 * juce::MathConstants<double>::pi * cornerHz / rate;
            reset();
        }
        void reset() noexcept
        {
            in = {};
            out = {};
        }
        float process(int side, float x) noexcept
        {
            const auto s = static_cast<std::size_t>(side);
            out[s] = static_cast<double>(x) - in[s] + pole * out[s];
            in[s] = x;
            return static_cast<float>(out[s]);
        }
        double pole = 1.0;
        std::array<double, 2> in {}, out {};
    };

    class EngineV3 final
    {
    public:
        static constexpr double masterGainRampSeconds = SoundUnit::masterGainRampSeconds;
        static constexpr int sharedVoices = SoundUnit::sharedVoices;
        static constexpr int guaranteedVoices = SoundUnit::guaranteedVoices;
        static constexpr float silentLevelDb = SoundUnit::silentLevelDb;

        static constexpr int unitCount = 4;            // the sound played, two earlier ones, one fading out
        static constexpr int earlierSoundsKept = 2;    // like the Montage (the user's choice, D158)
        static constexpr double holdSeconds = 5.0;     // after an earlier sound's keys and pedal are up (the Kronos default)
        static constexpr double fadeSeconds = 0.5;     // its fade, and the oldest's when room or time runs out
        static constexpr double quietSeconds = 0.25;   // silent this long: it ends at once
        static constexpr float quietLevel = 1.0e-5f;   // -100 dB
        static constexpr float overloadShare = 0.75f;  // of the block's time: the oldest earlier sound gives way
        static constexpr float emergencyShare = 0.9f;  // with none left: a released voice of the sound itself (D222)
        // Stop, All Sound Off, a host's bypass and an earlier sound cut to make room: over this to silence, a raised
        // cosine (the click fixes' "Kill fades", C6, C7, C20; a cut mid-wave clicks).
        static constexpr double killFadeSeconds = 0.01;

        using StageTiming = v3::StageTiming;

        /** The whole engine by default; a smaller shape leaves out what a program never plays (D270). */
        explicit EngineV3(EngineShape shape = {});

        [[nodiscard]] const EngineShape& shape() const noexcept { return engineShape; }

        void prepare(double sampleRate, int maxBlockSize, int outputChannels);
        /** False: the voices at the host's own rate, not near 96 kHz (Part::oversampleFor); from the next prepare. The
            808's Lightest accuracy (CoolSynth's D339). True by default. Message thread. */
        void setOversampling(bool on) noexcept { oversampling = on; }
        /** Where the 808's generators report their instruments' levels as they play, for a panel to show (CoolSynth's
            D313, CircuitWatch.h); null, the default, for none. Set it before playing; the watch outlives the engine's
            use of it. */
        void setCircuitWatch(CircuitWatch* w) noexcept
        {
            watch = w;
            for (auto& u : units)
                if (u != nullptr)
                    u->setCircuitWatch(w);
        }
        /** Where the engine publishes its live record once per block while a window wants it (LiveTap.h); null, the
            default, for none. Only the unit playing the sound being played has it; when that unit changes, the tap goes
            with it at the block's start. Set it before playing; the tap outlives the engine's use of it. */
        void setLiveTap(LiveTap* t) noexcept
        {
            for (auto& u : units)
                if (u != nullptr)
                    u->setLiveTap(nullptr);
            liveTap = t;
            liveHolder = current;
            units[static_cast<std::size_t>(current)]->setLiveTap(t);
        }
        void releaseResources() noexcept {}
        /**
            `tapOut`: the 808's drums on their own outputs (CoolSynth's D343), CircuitWatch::lightCount mono buffers
            of at least the block's length at the host's rate, or null for none. A light in the watch's separate mask
            with a buffer given leaves the main mix and is written there, as it would have sounded in the mix (only the
            soft clip is the main's alone); the others' buffers are left as they are. Only the sound being played, its
            layer A, gives taps: an earlier sound ringing on plays its drums in the main.
        */
        void render(juce::AudioBuffer<float>& buffer,
                    std::span<const EngineMidiEvent> events,
                    const EngineSettings& settings,
                    const EngineTransportInfo& transport = {},
                    float* const* tapOut = nullptr) noexcept;
        void panic() noexcept;
        /** Stop (and a host's bypass): from the next block's start the whole output fades to silence over
            killFadeSeconds, then every sound ends, as panic() (C6, C20). Audio thread. */
        void stopWithFade() noexcept;
        /** True while that fade, or All Sound Off's, runs. */
        [[nodiscard]] bool killFading() const noexcept { return killKind != Kill::none; }
        /** As prepare leaves it: every sound ended, the first current, every random number from its seed (D222). */
        void restart() noexcept;
        /** Every random number from its seed, the sound as it is: the transport starting (D222). */
        void reseed() noexcept;

        /** The share of its time the last block took, 0 to 1 or more: an earlier sound gives way when it is high. */
        void setLoad(float shareOfBlockTime) noexcept { load = shareOfBlockTime; }
        /** Several sounding units render on several cores (D164: Auto, the default); false: all on the audio thread.
            The output is the same either way, bit for bit. */
        void setMultiCore(bool on) noexcept { multiCore = on; }

        [[nodiscard]] int getLatencySamples() const noexcept { return units[0]->latencySamples(); }

        // ---- For the flight recorder's tripwires (diagnostics/FlightRecorder.h), audio thread ----------------
        /** The slowest stage of the last block. */
        [[nodiscard]] const StageTiming& slowestStage() const noexcept { return slowest; }
        /** The playing sound's voices after the cap (D222). */
        [[nodiscard]] int voiceLimit() const noexcept { return units[static_cast<std::size_t>(current)]->voiceLimit(); }
        [[nodiscard]] int activeVoiceCount() const noexcept
        {
            int voices = 0;
            for (int u = 0; u < unitsHeld; ++u)
                voices += units[static_cast<std::size_t>(u)]->activeVoiceCount();
            return voices;
        }
        /** Samples since the last call that went into the output's soft clipper (above its knee), then zero. */
        [[nodiscard]] int consumeClippedSamples() noexcept { return std::exchange(clippedSamples, 0); }
        /** The chord a part of the sound being played just learned, packed (see packLearnedChord), or 0. Reading clears it. */
        [[nodiscard]] std::uint32_t consumeLearnedChord(int partIndex) noexcept { return units[static_cast<std::size_t>(current)]->consumeLearnedChord(partIndex); }

        /** Earlier sounds ringing now (0 to earlierSoundsKept, plus one fading). */
        [[nodiscard]] int earlierSoundsRinging() const noexcept;
        /** The sound count (PartSettings::soundGeneration) of the oldest sound still sounding: what an older sound
            used, such as the user's files, may be let go. */
        [[nodiscard]] std::uint32_t oldestSoundingGeneration() const noexcept;

        // The sound being played.
        [[nodiscard]] Part& partForTesting(int index = 0) noexcept { return units[static_cast<std::size_t>(current)]->part(index); }
        [[nodiscard]] const InsertSlot& insertForTesting(int part, int slot) const noexcept { return units[static_cast<std::size_t>(current)]->insert(part, slot); }
        [[nodiscard]] const InsertSlot& masterSlotForTesting(int slot) const noexcept { return units[static_cast<std::size_t>(current)]->masterSlot(slot); }
        /** Any unit the shape holds: 0 to unitCount - 1, or only 0 without earlier sounds. */
        [[nodiscard]] SoundUnit& unitForTesting(int index) noexcept { return *units[static_cast<std::size_t>(index)]; }
        [[nodiscard]] int currentUnitForTesting() const noexcept { return current; }

        /** True while a sampled instrument that a playing part names is still being read into memory (one that is
            not installed does not count). Asking is what starts the read. Audio thread, never waits. */
        [[nodiscard]] static bool sampledInstrumentPending(const EngineSettings& settings) noexcept;
        /** Bouncing only (D222), as it waits: up to the time given for each sampled instrument and user's sound a
            playing part names, so an offline render plays every key from the first block. False if one did not come. */
        static bool waitForSounds(const EngineSettings& settings, int timeoutMilliseconds);

        [[nodiscard]] static int voicesWanted(const PartSettings& settings) noexcept { return SoundUnit::voicesWanted(settings); }
        [[nodiscard]] static std::array<int, partCount> voiceLimits(const std::array<int, partCount>& wanted) noexcept
        {
            return SoundUnit::voiceLimits(wanted);
        }

        /** Above 0.8 the output bends into a tanh knee and never passes 1. */
        static float softClip(float x) noexcept
        {
            constexpr float threshold = 0.8f;
            const float magnitude = std::abs(x);
            if (magnitude <= threshold)
                return x;
            return std::copysign(threshold + (1.0f - threshold) * std::tanh((magnitude - threshold) / (1.0f - threshold)), x);
        }

    private:
        enum class Phase : std::uint8_t { idle, playing, ringing, fading };

        struct UnitState
        {
            Phase phase = Phase::idle;
            std::uint32_t generation = 0; // the sound count it plays
            std::uint64_t order = 0;      // when it became an earlier sound: the oldest gives way first
            int keysHeld = 0;             // keys it took that are still down
            bool pedalDown = false;
            double releasedSeconds = 0.0; // since its keys and pedal came up
            double quietSeconds = 0.0;    // since it last made a sound
            float fade = 1.0f;
            bool cut = false; // fading over killFadeSeconds to make room for a new sound, which then takes the unit
            float cutLevel = 0.0f; // its fade when cut: the cut runs a raised cosine down from it, `fade` the part left (1 to 0)
            // an earlier sound's settings, as they were when the preset changed (on the heap: tests keep engines on the stack)
            std::unique_ptr<EngineSettings> settings = std::make_unique<EngineSettings>();
        };

        /** One block no longer than the prepared size. */
        void renderBlock(juce::AudioBuffer<float>& buffer, std::span<const EngineMidiEvent> events,
                         const EngineSettings& settings, const EngineTransportInfo& transport, float* const* taps) noexcept;
        void followSoundChange(const EngineSettings& settings) noexcept;
        void routeEvents(std::span<const EngineMidiEvent> events) noexcept;
        void pushEvent(int unit, const EngineMidiEvent& event) noexcept;
        void startFading(int unit) noexcept;
        void endUnit(int unit) noexcept;
        void takeCutUnit() noexcept;
        [[nodiscard]] int oldestRinging() const noexcept;

        EngineShape engineShape;
        CircuitWatch* watch = nullptr; // the app's, for the drums it separates (D343)
        LiveTap* liveTap = nullptr;    // the app's live tap (LiveTap.h), or none
        int liveHolder = 0;            // the unit that has it
        bool oversampling = true;
        int unitsHeld = unitCount; // 1 without earlier sounds: the other units are then null and stay idle
        std::array<std::unique_ptr<SoundUnit>, unitCount> units;
        std::array<UnitState, unitCount> state {};
        std::array<std::vector<EngineMidiEvent>, unitCount> unitEvents;
        std::array<int, unitCount> unitEventCount {};
        std::array<std::int8_t, 128> keyOwner {}; // per key: the unit that took its note-on, or -1
        int current = 0;
        std::uint64_t changes = 0;
        std::uint32_t generation = 0;
        bool generationPrimed = false;
        std::unique_ptr<EngineSettings> lastSettings = std::make_unique<EngineSettings>();   // the last block's
        std::unique_ptr<EngineSettings> compareScratch = std::make_unique<EngineSettings>(); // a change compared with it

        // Where the pedal, the bend and the wheels are: a unit that starts playing a new sound is told.
        struct HeldController
        {
            EngineMidiEvent event {};
            bool seen = false;
        };
        static constexpr std::size_t controllerSustain = 0, controllerBend = 1, controllerWheel = 2,
                                     controllerPressure = 3, controllerExpression = 4;
        std::array<HeldController, 5> controllers {};
        bool controllersToCurrent = false;

        // The kill fade (killFadeSeconds): Stop's ends in a panic, All Sound Off's in the sound being played hearing it
        // at the next block's start, every earlier sound ended.
        enum class Kill : std::uint8_t { none, panic, soundOff };
        Kill killKind = Kill::none;
        int killStart = 0;              // in this block: the sample the fade starts at
        int killDone = 0, killTotal = 480;
        bool soundOffWaiting = false;   // All Sound Off for the sound being played, at the next block's start
        std::vector<float> killGains;   // a block's gains while the fade runs
        // A new sound waiting for the unit being cut for it (UnitState::cut): its events, kept for its first block.
        bool switchWaiting = false;
        std::vector<EngineMidiEvent> waitingEvents;
        int waitingCount = 0;

        std::vector<EngineMidiEvent> pieceEvents; // a longer host block's events, one piece at a time
        juce::AudioBuffer<float> sum;             // every unit added, before the soft clipper

        // One block's units, rendered as tasks (D164): each into its own buffer, then added up in unit order.
        struct UnitTask
        {
            int unit = 0;
            const EngineSettings* settings = nullptr;
            float fadeFrom = 1.0f, fadeTo = 1.0f;
            StageTiming timing {};
            float* const* taps = nullptr; // the sound being played: the drums on their own outputs (D343)
            float cutFrom = -1.0f, cutTo = 0.0f; // a unit being cut: the part of its cut left across the block, else -1
        };
        static void renderUnitTask(void* engine, int index) noexcept;
        std::array<juce::AudioBuffer<float>, unitCount> unitOut;
        std::array<UnitTask, unitCount> tasks {};
        int taskTotal = 0, taskBlock = 0;
        const EngineTransportInfo* taskTransport = nullptr;
        bool multiCore = true;
        bool prepared = false;
        float load = 0.0f;
        StageTiming slowest;      // flight recorder: the last block's slowest stage
        int clippedSamples = 0;   // flight recorder: samples into the soft clipper's knee since last asked
        double hostRate = 48000.0;
        OutputDcBlocker outputDc; // forgets where the kill fade reaches silence
    };
}
