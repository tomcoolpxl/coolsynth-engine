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

    A sound change (CoolSynth 0.10.4, in place of D158's earlier sounds ringing on): the sound before fades out over
    killFadeSeconds, a raised cosine, and ends, whatever it was doing: its held and released notes, the notes the
    pedal holds, its arp (latched or not) and its effects' tails. The new sound starts in another unit from rest, told
    where the pedal, the bend and the wheels are; a key still down from before plays it when pressed again. Nothing of
    the sound before ever needs Stop. The engine keeps four units, so quick changes each fade on their own: the one
    being played and up to three fading out.

    The program says what was loaded by the layers' counts (PartSettings::soundGeneration): both new for a whole sound,
    one for a sound loaded into that layer, which ends alone while the other layer plays on. The counts decide, not the
    settings: the same sound loaded again ends what plays too, and so does a load while a layer still fades.

    One thing may cross, and only on the program's word (carryArpLineSince): the key presses of a latched arp's line,
    at most 64, when the player picks another sound whose arp and Hold are on too. The new sound's arp plays them from
    its first step, every note its own with its own gate's end; no voice, gate or unit of the sound before crosses. The
    presses live in the unit that plays them and die with it; the one copy here lives between the change and the new
    sound's first block, or until its sampled instrument is read in, and Stop, All Notes Off, All Sound Off, Reset
    Controllers, the pedal, the transport's stop and any other load empty it.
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

    /** The main output's safety limiter (CoolSynth's D696), after the DC blocker and before the soft clip. Under the
        soft clip's knee it does nothing at all (its gain is exactly 1), so a sound that stays under it is unchanged to
        the bit. Over it, the gain of both sides together falls towards what holds the peak at the knee (a one-pole of
        attackSeconds), stays there for holdSeconds and comes back over releaseSeconds: a sound turned up past the room
        its preset leaves (the Boost, the layer's volume) gets quieter peaks instead of a waveshaper on every one of
        them, which on a chord of bells crackled (intermodulation of their inharmonic partials). No look-ahead, so no
        latency: what passes the knee during the attack meets the soft clip after it, the last guard, once per new and
        higher peak. A safety valve, as Pianoteq's limiter is (D153): the levelled sounds never reach it at a normal
        touch. The times are the ones that measured cleanest on the bells turned up 12 and 21 dB (D696): an instant
        attack flattens the rise of each strike (a hard clip of a few samples), a slower one leaves more to the clip. */
    struct OutputLimiter
    {
        static constexpr float threshold = 0.8f;       // the soft clip's knee
        static constexpr double attackSeconds = 0.0003;
        static constexpr double holdSeconds = 0.1;     // longer than a cycle of the lowest note: no ripple within a wave
        static constexpr double releaseSeconds = 1.0;  // the time constant of the way back
        void prepare(double rate) noexcept
        {
            attackStep = 1.0 - std::exp(-1.0 / (attackSeconds * rate));
            holdSamples = std::max(1, static_cast<int>(std::lround(holdSeconds * rate)));
            releaseStep = 1.0 - std::exp(-1.0 / (releaseSeconds * rate));
            reset();
        }
        void reset() noexcept
        {
            gain = 1.0;
            held = 0;
        }
        /** The gain for this sample, from the louder side's magnitude before the gain. */
        float next(float magnitude) noexcept
        {
            const double wanted = magnitude > threshold ? static_cast<double>(threshold) / static_cast<double>(magnitude) : 1.0;
            if (wanted < gain)
            {
                gain += (wanted - gain) * attackStep;
                held = holdSamples;
            }
            else if (held > 0)
                --held;
            else if (gain < 1.0)
            {
                gain += (1.0 - gain) * releaseStep;
                if (gain > 0.999999)
                    gain = 1.0;
            }
            return static_cast<float>(gain);
        }
        [[nodiscard]] bool limiting() const noexcept { return gain < 1.0; }
        double gain = 1.0;
        int held = 0;
        int holdSamples = 1;
        double attackStep = 1.0;
        double releaseStep = 1.0;
    };

    class EngineV3 final
    {
    public:
        static constexpr double masterGainRampSeconds = SoundUnit::masterGainRampSeconds;
        static constexpr int sharedVoices = SoundUnit::sharedVoices;
        static constexpr int guaranteedVoices = SoundUnit::guaranteedVoices;
        static constexpr float silentLevelDb = SoundUnit::silentLevelDb;

        static constexpr int unitCount = 4;            // the sound played and up to three fading out after quick changes
        static constexpr float emergencyShare = 0.9f;  // of the block's time: a released voice of the sound itself goes (D222)
        // Stop, All Sound Off, a host's bypass and the sound before a sound change: over this to silence, a raised
        // cosine (the click fixes' "Kill fades", C6, C7, C20; a cut mid-wave clicks).
        static constexpr double killFadeSeconds = 0.01;

        using StageTiming = v3::StageTiming;

        /** The whole engine by default; a smaller shape leaves out what a program never plays (D270). */
        explicit EngineV3(EngineShape shape = {});

        [[nodiscard]] const EngineShape& shape() const noexcept { return engineShape; }

        void prepare(double sampleRate, int maxBlockSize, int outputChannels);
        /** False: the voices at the host's own rate, not near 96 kHz (Part::oversampleFor); from the next prepare
            (CoolSynth's D339). True by default. Message thread. */
        void setOversampling(bool on) noexcept { oversampling = on; }
        /** CoolSynth 0.27.0's Quality: false Standard (the default, the voices near 96 kHz, the Drive effect at 2x), true
            High (the voices near 192 kHz, Part::oversampleFor's second form; the Drive effect at 4x). From the next
            prepare, which reports the step's own latency. Message thread. */
        void setHighQuality(bool on) noexcept { highQuality = on; }
        [[nodiscard]] bool highQualityPrepared() const noexcept { return highPrepared; }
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
        /** CoolSynth 0.30.0: the host's modulation (HostModulation.h) the voices of every unit add, null (the default) for
            none. Set it before playing; the table outlives the engine's use of it, and is written only between renders. */
        void setHostModulation(const HostModulation* table) noexcept
        {
            for (auto& u : units)
                if (u != nullptr)
                    u->setHostModulation(table);
        }
        /** The host notes any voice holds, sounding or waiting to start, each through `mark`: after a render, so a host
            note none holds and whose key is up has ended. Audio thread. */
        template <typename Mark>
        void markHostNotes(Mark&& mark) const
        {
            for (int u = 0; u < unitsHeld; ++u)
                units[static_cast<std::size_t>(u)]->markHostNotes(mark);
        }
        void releaseResources() noexcept {}
        void render(juce::AudioBuffer<float>& buffer,
                    std::span<const EngineMidiEvent> events,
                    const EngineSettings& settings,
                    const EngineTransportInfo& transport = {}) noexcept;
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

        /** The arp's latched line may cross a sound change (above) from a sound of this count (PartSettings::
            soundGeneration) or a later one: every sound loaded since was picked by the player. Without it, the default,
            no line crosses. Audio thread, before a render, with that render's settings. */
        void carryArpLineSince(std::uint32_t oldestCount) noexcept
        {
            arpCarryOn = true;
            arpCarrySince = oldestCount;
        }
        /** The count of the sound the engine has taken up, and whether a latched arp line plays in it now or waits for it:
            right after a sound change, one that came from the sound before. Audio thread, after a render. */
        [[nodiscard]] std::uint32_t soundCount() const noexcept { return generation; }
        [[nodiscard]] bool arpLineGoesOn() const noexcept
        {
            return arpLineWaits || (! switchWaiting && units[static_cast<std::size_t>(current)]->hasArpLine(layerSwap >= 0 ? 1 - layerSwap : -1));
        }
        [[nodiscard]] bool arpLineWaitingForTesting() const noexcept { return arpLineWaits; }
        /** For tests: a line waits as if the sound's sampled instrument were still being read. */
        void holdArpLineForTesting(bool hold) noexcept { arpLineHeldForTesting = hold; }
        /** A line waits this long for a sampled instrument, then it is dropped: one that finds no room in the sample
            memory is asked for again and again, and a line starting much later would come out of nowhere. */
        static constexpr double arpLineWaitSeconds = 20.0;

        /** The share of its time the last block took, 0 to 1 or more: a released voice gives way when it is high. */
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

        /** Sounds before a sound change still fading out (0 to unitCount - 1, each for killFadeSeconds). */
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
        // fading: the sound before a sound change, over killFadeSeconds; then it ends, or the newest sound takes the unit
        enum class Phase : std::uint8_t { idle, playing, fading };

        struct UnitState
        {
            Phase phase = Phase::idle;
            std::uint32_t generation = 0; // the sound count it plays
            int keysHeld = 0;             // keys it took that are still down
            float fade = 1.0f;            // a fading unit's raised cosine, the part left (1 to 0)
            int layerFading = -1;         // a fading unit's layer that was fading for a sound of its own already, or -1
            float layerFade = 1.0f;       // and the part left of that fade
            // a fading sound's settings, as they were when the sound changed (on the heap: tests keep engines on the stack)
            std::unique_ptr<EngineSettings> settings = std::make_unique<EngineSettings>();
        };

        /** One block no longer than the prepared size. */
        void renderBlock(juce::AudioBuffer<float>& buffer, std::span<const EngineMidiEvent> events,
                         const EngineSettings& settings, const EngineTransportInfo& transport) noexcept;
        void followSoundChange(const EngineSettings& settings) noexcept;
        /** The count of the sound loaded last, the newer of the two layers' (PartSettings::soundGeneration). */
        [[nodiscard]] static std::uint32_t newestCount(const EngineSettings& settings) noexcept
        {
            const auto a = settings.parts[0].soundGeneration, b = settings.parts[1].soundGeneration;
            return static_cast<std::int32_t>(b - a) > 0 ? b : a;
        }
        /** At a sound change, before the unit fades: the line of layer `layer` (-1: both) kept for the new sound, unless
            something above ended it. A line that waits still goes with it, a newer one of its own layer in its place. */
        void takeArpLine(int layer, const EngineSettings& next) noexcept;
        /** Each block, after the change: a waiting line dropped if it may no longer cross, or given to the unit. */
        void passArpLine(std::span<const EngineMidiEvent> events, const EngineSettings& settings, int numSamples) noexcept;
        void dropArpLine() noexcept { arpLineWaits = false; }
        void routeEvents(std::span<const EngineMidiEvent> events) noexcept;
        void pushEvent(int unit, const EngineMidiEvent& event) noexcept;
        void endUnit(int unit) noexcept;
        void takeCutUnit() noexcept;

        EngineShape engineShape;
        LiveTap* liveTap = nullptr;    // the app's live tap (LiveTap.h), or none
        int liveHolder = 0;            // the unit that has it
        bool oversampling = true;
        bool highQuality = false, highPrepared = false;
        int unitsHeld = unitCount; // 1 without earlier sounds: the other units are then null and stay idle
        std::array<std::unique_ptr<SoundUnit>, unitCount> units;
        std::array<UnitState, unitCount> state {};
        std::array<std::vector<EngineMidiEvent>, unitCount> unitEvents;
        std::array<int, unitCount> unitEventCount {};
        std::array<std::int8_t, 128> keyOwner {}; // per key: the unit that took its note-on, or -1
        int current = 0;
        std::uint32_t generation = 0;
        bool generationPrimed = false;
        std::unique_ptr<EngineSettings> lastSettings = std::make_unique<EngineSettings>();   // the last block's
        // 0.23.0: a sound change of one layer alone while the other layer sounds: in the same unit, that layer fades out
        // over killFadeSeconds with its old settings (layerSwapSettings) and ends; the other plays on, its held notes
        // with it; the events meanwhile wait, as for a unit (waitingEvents), and the new sound starts with them. Another
        // load meanwhile into the same layer is that layer's newest sound; any other ends the whole unit.
        int layerSwap = -1;
        float layerSwapFade = 1.0f;
        std::array<int, partCount> waitingMissed {}; // per layer, the waiting events from before its newest load
        std::unique_ptr<EngineSettings> layerSwapSettings = std::make_unique<EngineSettings>();
    public:
        /** 0.23.0: the layer (0 A, 1 B) whose settings, or the count of its sound, alone differ between `a` and `b`, the
            other layer's, its mix and inserts and every setting of the sound the same; -1 when none or both differ. */
        [[nodiscard]] static int onlyLayerChanged(const EngineSettings& a, const EngineSettings& b) noexcept;
        /** A layer fading out for a sound of its own (0 or 1), or -1. */
        [[nodiscard]] int layerChangingForTesting() const noexcept { return layerSwap; }
    private:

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

        // The arp's line between two sounds (carryArpLineSince).
        bool arpCarryOn = false;
        std::uint32_t arpCarrySince = 0;
        ArpKeys::Line arpLine;
        bool arpLineWaits = false;       // arpLine is kept for the new sound
        int arpLineLayer = -1;           // the layer it is for, -1 for both
        std::uint32_t arpLineFrom = 0;   // the count of the sound that played it
        double arpLineWaited = 0.0;      // seconds
        bool arpLineHeldForTesting = false;
        bool transportPlayed = false, transportStops = false; // in the last block; since it, in this one

        // The kill fade (killFadeSeconds): Stop's ends in a panic, All Sound Off's in the sound being played hearing it
        // at the next block's start, every earlier sound ended.
        enum class Kill : std::uint8_t { none, panic, soundOff };
        Kill killKind = Kill::none;
        int killStart = 0;              // in this block: the sample the fade starts at
        int killDone = 0, killTotal = 480;
        bool soundOffWaiting = false;   // All Sound Off for the sound being played, at the next block's start
        std::vector<float> killGains;   // a block's gains while the fade runs
        // A new sound waiting for a unit still fading (every unit busy after quick changes): its events, kept for its first block.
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
            float cutFrom = -1.0f, cutTo = 0.0f; // a fading unit: the part of its fade left across the block, else -1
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
        int clippedSamples = 0;   // flight recorder: samples past the knee coming into the limiter since last asked
        double hostRate = 48000.0;
        OutputDcBlocker outputDc; // forgets where the kill fade reaches silence
        OutputLimiter outputLimiter; // D696
    };
}
