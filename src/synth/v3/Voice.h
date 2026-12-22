#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <type_traits>
#include <variant>
#include <vector>

#include <cmath>
#include <memory>
#if defined(_M_X64) || defined(__x86_64__) || defined(__SSE2__)
    #include <emmintrin.h>
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
    #include <arm_neon.h>
#endif

#include "ChipGenerator.h"
#include "DiodeProcessor.h"
#include "Envelope.h"
#include "LiveBuffer.h"
#include "LiveTap.h"
#include "Fm4Generator.h"
#include "FmGenerator.h"
#include "GrainGenerator.h"
#include "LadderProcessor.h"
#include "Lfo.h"
#include "HostModulation.h"
#include "ModMatrix.h"
#include "ModalGenerator.h"
#include "Modulation.h"
#include "Module.h"
#include "NoiseGenerator.h"
#include "OffModules.h"
#include "ResonatorProcessors.h"
#include "SampleGenerator.h"
#include "ShaperProcessors.h"
#include "StringGenerator.h"
#include "SvfProcessor.h"
#include "VaGenerator.h"
#include "WavetableGenerator.h"

/*
    V3 voice (docs/design/DESIGN_V3.md section 4).

    Three generator slots render at unit level, each into its own buffer; a generator with a
    combine mode receives the previous generator's link (its mono signal and wrap track), so a
    modulator can be silent in the mix and still drive the next slot. The mixer applies each
    slot's level with a per-sample ramp. Three processor slots run in series on the stereo mix,
    then the amplifier envelope (per sample) and, while a stolen voice hands over, a short fade.

    LFO1 and LFO2 restart at every note the voice starts or retriggers (legato keeps them
    running) and only advance while the voice sounds, so with retrigger off a voice picks up its
    LFO where its previous note left it. Global sources that move inside a block arrive as one
    frame per sub-block.

    Once per sub-block, after every source has its value, the matrix adds its offsets: into each
    slot's parameters, the voice pitch and pan, the LFO rates (used from the next sub-block) and
    the VCA, whose gain ramps across the sub-block.

    Pitch lives in semitones throughout: note, constant-time glide, bend, a slow per-voice drift,
    and per-slot offsets meet in one place and become a frequency per generator. Generators with
    key tracking off sit at C4 plus their own offset.

    The voice owns its own handover: a start on a sounding voice fades the old note out over
    1.5 ms and then starts the new one from silence with every module reset, so the allocator
    never has to know about clicks. Every note begins inside render(), after the block's patch
    has been read: smoothed values snap to it, a waiting type change applies at once, and the
    envelopes start with the patch's own times, so a note never carries the previous preset.
*/
namespace coolsynth::synth::v3
{
    // A type's number is its place here, saved in every patch and project: fixed for good. New types come only at the
    // end; a type that leaves keeps its place as a RetiredGenerator, and its number is never given to another type.
    // 11 to 15 are the machine sources that left in CoolSynth 0.21.0 (CoolSynth's D590, D593): the Kick, the TB-303 and
    // the 808 kit's three; their code is at the engine's tag machines-last.
    using GeneratorTypes = std::variant<OffGenerator, VaGenerator, NoiseGenerator, FmGenerator, Fm4Generator, WavetableGenerator,
                                        StringGenerator, ModalGenerator, SampleGenerator, GrainGenerator, ChipGenerator,
                                        RetiredGenerator<11>, RetiredGenerator<12>, RetiredGenerator<13>, RetiredGenerator<14>,
                                        RetiredGenerator<15>>; // new types only at the end
    using ProcessorTypes = std::variant<OffProcessor, LadderProcessor, SvfProcessor, CrusherProcessor, FolderProcessor, DriveProcessor,
                                        FormantProcessor, CombProcessor, DiodeProcessor>; // new types only at the end
    using GeneratorSlot = Slot<GeneratorTypes>;
    using ProcessorSlot = Slot<ProcessorTypes>;

    namespace generatorType
    {
        inline constexpr int off = 0;
        inline constexpr int va = 1;
        inline constexpr int noise = 2;
        inline constexpr int fm2 = 3;
        inline constexpr int fm4 = 4;
        inline constexpr int wavetable = 5;
        inline constexpr int string = 6;
        inline constexpr int modal = 7;
        inline constexpr int sample = 8;
        inline constexpr int grain = 9;
        inline constexpr int chip = 10; // D230
        inline constexpr int kick = 11; // D232; retired (D590): plays as Off, the number never reused
        inline constexpr int tb303 = 12; // D242; retired (D590): plays as Off, the number never reused
        inline constexpr int drums808 = 13; // D252; retired (D593), as the Kick
        inline constexpr int metal808 = 14; // D254; retired (D593)
        inline constexpr int snareClap808 = 15; // D256; retired (D593)
    }
    namespace processorType
    {
        inline constexpr int off = 0;
        inline constexpr int ladder = 1;
        inline constexpr int svf = 2;
        inline constexpr int crusher = 3;
        inline constexpr int folder = 4;
        inline constexpr int drive = 5;
        inline constexpr int formant = 6;
        inline constexpr int comb = 7;
        inline constexpr int diode = 8; // CoolSynth's D588
    }
    static_assert(std::is_same_v<std::variant_alternative_t<generatorType::va, GeneratorTypes>, VaGenerator>);
    static_assert(std::is_same_v<std::variant_alternative_t<generatorType::noise, GeneratorTypes>, NoiseGenerator>);
    static_assert(std::is_same_v<std::variant_alternative_t<generatorType::fm2, GeneratorTypes>, FmGenerator>);
    static_assert(std::is_same_v<std::variant_alternative_t<generatorType::fm4, GeneratorTypes>, Fm4Generator>);
    static_assert(std::is_same_v<std::variant_alternative_t<generatorType::wavetable, GeneratorTypes>, WavetableGenerator>);
    static_assert(std::is_same_v<std::variant_alternative_t<generatorType::string, GeneratorTypes>, StringGenerator>);
    static_assert(std::is_same_v<std::variant_alternative_t<generatorType::modal, GeneratorTypes>, ModalGenerator>);
    static_assert(std::is_same_v<std::variant_alternative_t<generatorType::sample, GeneratorTypes>, SampleGenerator>);
    static_assert(std::is_same_v<std::variant_alternative_t<generatorType::grain, GeneratorTypes>, GrainGenerator>);
    static_assert(std::is_same_v<std::variant_alternative_t<generatorType::chip, GeneratorTypes>, ChipGenerator>);
    static_assert(std::is_same_v<std::variant_alternative_t<generatorType::kick, GeneratorTypes>, RetiredGenerator<generatorType::kick>>);
    static_assert(std::is_same_v<std::variant_alternative_t<generatorType::tb303, GeneratorTypes>, RetiredGenerator<generatorType::tb303>>);
    static_assert(std::is_same_v<std::variant_alternative_t<generatorType::drums808, GeneratorTypes>, RetiredGenerator<generatorType::drums808>>);
    static_assert(std::is_same_v<std::variant_alternative_t<generatorType::metal808, GeneratorTypes>, RetiredGenerator<generatorType::metal808>>);
    static_assert(std::is_same_v<std::variant_alternative_t<generatorType::snareClap808, GeneratorTypes>, RetiredGenerator<generatorType::snareClap808>>);
    static_assert(std::variant_size_v<GeneratorTypes> == 16); // the host's Type list: its length is fixed for good
    static_assert(std::is_same_v<std::variant_alternative_t<processorType::ladder, ProcessorTypes>, LadderProcessor>);
    static_assert(std::is_same_v<std::variant_alternative_t<processorType::svf, ProcessorTypes>, SvfProcessor>);
    static_assert(std::is_same_v<std::variant_alternative_t<processorType::folder, ProcessorTypes>, FolderProcessor>);
    static_assert(std::is_same_v<std::variant_alternative_t<processorType::drive, ProcessorTypes>, DriveProcessor>);
    static_assert(std::is_same_v<std::variant_alternative_t<processorType::comb, ProcessorTypes>, CombProcessor>);
    static_assert(std::is_same_v<std::variant_alternative_t<processorType::diode, ProcessorTypes>, DiodeProcessor>);

    inline constexpr int generatorSlotCount = 3;
    inline constexpr int processorSlotCount = 3;
    inline constexpr int envelopeCount = 3;
    inline constexpr int localLfoCount = 2;
    inline constexpr int globalLfoCount = 2;

    /**
        Global sources that move inside a block. The part computes one frame of them for every
        voice sub-block of a render call, so a global LFO is as smooth as a local one.
    */
    inline constexpr std::array<ModSource, 14> trackedGlobalSources { ModSource::glfo1, ModSource::glfo2, ModSource::genv,
                                                                      ModSource::step, ModSource::chaos, ModSource::macro1,
                                                                      ModSource::macro2, ModSource::macro3, ModSource::macro4,
                                                                      ModSource::macro5, ModSource::macro6, ModSource::macro7,
                                                                      ModSource::macro8, ModSource::follower };

    struct GlobalFrame
    {
        std::array<float, trackedGlobalSources.size()> values {};
        float brightness = 0.0f; // knob 7, smoothed by the part as the macros are (D176, D261)
    };

    /** One generator slot as the patch sets it. Generic values are normalised 0..1. */
    struct GeneratorSettings
    {
        int type = generatorType::off;
        std::array<float, maxSlotParameters> p {};
        float level = 0.8f;
        float pan = 0.0f;
        float pitchSemitones = 0.0f; // octave, semitone and fine together
        bool keyTrack = true;
        Combine combine = Combine::off;
        float combineAmount = 0.5f;
        int userSound = -1; // the user's own sound this slot plays (a UserLibrary handle), or -1 for the slot's own choice
        // The levelling gain of that file (CoolSynth's D235, D425, WP10 chunk 11), in dB on the slot's level: measured on
        // the form the slot plays when the slot takes the file; the file itself is never changed. 0 with no file.
        float userGainDb = 0.0f;
        // Tune Auto (CoolSynth's D615, D616): the note the slot's file was found to sound, as a fractional MIDI note,
        // played as its root; below 0, the file's own root (Tune Off, nothing found, a folder). Measured when the slot
        // took the file.
        float userRootNote = -1.0f;
        // How a folder of the player's files plays (FolderPlay.h): Kit, Keymap, Round Robin or Random. Kit, 0, as before.
        int filesMode = 0;
        // A Sample slot's End (CoolSynth 0.28.0), 0..1 of the sample in the direction it plays; 1, the default, as before.
        float end = 1.0f;
        // Switched off (CoolSynth's WP10, D390, D415): silent, its settings kept; it plays as the Off type, through the
        // slot's type crossfade, so off and on never click. Its link to the next slot goes with it.
        bool on = true;

        bool operator==(const GeneratorSettings&) const = default;
    };

    /** One processor slot as the patch sets it. Generic values are normalised 0..1. */
    struct ProcessorSettings
    {
        int type = processorType::off;
        std::array<float, maxSlotParameters> p {};
        bool on = true; // switched off it is passed by (the Off type, through the type crossfade), its settings kept (D415)

        bool operator==(const ProcessorSettings&) const = default;
    };

    /** What env2ToP1 (the panel's EG int) moves (CoolSynth's D582, the Korg minilogue xd's EG Target): the cutoff of
        every filter slot that has one (Ladder, SVF, Diode; a slot of another type is not moved), every generator's
        pitch, or both with the one amount (CoolSynth 0.31.0; Pitch 2 and Cutoff + Pitch 2 went then, a sound saved
        with them is converted on load by the plugin). On pitch the amount goes through egIntPitchCurve; 1 is
        matrixPitchSemitones (48) at full. */
    namespace env2Target
    {
        inline constexpr int cutoff = 0;
        inline constexpr int pitch = 1;
        inline constexpr int cutoffPitch = 2;
        inline constexpr int count = 3;
    }

    /** EG int towards pitch (CoolSynth 0.23.0): a square law, the sign kept, so small settings stay fine and large ones
        reach far: 10 % is 0.48 semitones, 25 % 3, 50 % 12, 75 % 27, 100 % 48. The Korg minilogue xd's EG INT is
        the same square law (its MIDI implementation, note P10: the percentage grows as the square of the knob's
        distance from the centre). The cutoff keeps the straight line. A sound saved before 0.23.0 has its amount
        converted on load so that egIntPitchCurve(new) is exactly the old straight value. */
    [[nodiscard]] inline float egIntPitchCurve(float amount) noexcept { return amount * std::abs(amount); }

    /** Everything a voice reads from the patch, once per block. */
    struct VoiceSettings
    {
        std::array<GeneratorSettings, generatorSlotCount> generators {};
        std::array<ProcessorSettings, processorSlotCount> processors {};
        std::array<Envelope::Parameters, envelopeCount> envelopes {}; // 1 drives the amplifier
        float env2ToP1 = 0.0f;     // -1..1, normalised offset on the first parameter of P1 (a filter's cutoff), or on pitch (env2Target)
        int env2Target = env2Target::cutoff; // what env2ToP1 moves; a switch under a note glides over env2TargetGlideSeconds
        float velocityToP1 = 0.0f; // -1..1, times the note velocity, on the cutoff of every Ladder, SVF and Diode (CoolSynth 0.34.0)
        float brightness = 0.0f;   // normalised offset on every Ladder and SVF cutoff: knob 7, Brightness (D176)
        float glideSeconds = 0.0f; // constant time, whatever the interval (or the time for an octave: glideByRate)
        bool glideByRate = false;      // the glide runs at a constant rate: an octave takes glideSeconds, a fifth 7/12 of it
        float glideDownFactor = 1.0f;  // a downward glide takes this many times as long as an upward one
        float driftCents = 0.0f;   // depth of the slow per-voice pitch drift
        std::array<LfoSettings, localLfoCount> lfos {};
        float wheelToLfo1 = 0.0f;  // 0..1: how much LFO1's depth follows the mod wheel
        // 0..1: how much the part's GLFO1 depth follows the mod wheel, the same law (CoolSynth's D582); the part reads
        // it, for every voice and the effect routes alike
        float wheelToGlfo1 = 0.0f;
        // Accent (CoolSynth's D588, the TB-303's accent as a voice setting): 0..1, 0 off. A note struck at or above
        // accentThreshold (a velocity, 0..1) is louder, sends more of Env 2 where EG int's Target points, with Env 2's
        // decay shortened, and accents close together build up (the part keeps the charge). See Voice.cpp's accent laws.
        float accentAmount = 0.0f;
        float accentThreshold = 100.0f / 127.0f;
        // Slide (D588, the TB-303's slide): seconds, 0 off. A note that overlaps the one before glides from it in this
        // fixed time whatever the interval, instead of by Glide's time and mode; Glide rules the other notes.
        float slideSeconds = 0.0f;
        MatrixSettings matrix {};

        bool operator==(const VoiceSettings&) const = default;
    };

    /** Part-wide state the voice reads each block. */
    struct VoiceGlobals
    {
        float bendSemitones = 0.0f;
        float channelPressure = 0.0f; // 0..1: the whole keyboard's pressure; a voice smooths it with its key's own
        float expression = 0.0f;      // 0..1: the expression pedal; each voice smooths it
        ModSources sources {}; // global sources; the voice adds its local ones on top
        LfoClock clock {};     // tempo, and song position at the start of the render call
        double ppqPerSample = 0.0;           // song position per voice sample
        const GlobalFrame* frames = nullptr; // the part's frames over the render call, on its grid (frames[0] the one it starts in), or none
        int frameCount = 0;
        int frameCarried = 0; // voice samples of frames[0] played before the render call: a sample at offset o is in frame (frameCarried + o) / maxSubBlock
        std::uint32_t* takeTurn = nullptr;   // the part's count of takes played: each part its own, no global (D162)
        FolderTurn* folderTurns = nullptr;   // the part's place in each generator slot's folder (FolderPlay.h), one per slot
        bool live = false;                   // a window wants this block's live record: keep what each slot is given (LiveTap.h)
        // While live (WP10): one bus per generator and processor slot, at the host's rate from the render call's start,
        // that each voice adds its slot outputs into, as heard (after the slot's level and the voice's amplifier), every
        // traceStride-th voice sample (the oversampling); null for none.
        float* const* traces = nullptr;
        int traceStride = 1;
        // While live (CoolSynth's WP32), null otherwise: each voice keeps here its largest sample after each generator
        // (at its level) and each processor, either side, before its Amp, in the voice's units: G1 G2 G3 P1 P2 P3.
        float* stagePeaks = nullptr;
        // Only for the newest voice, while the scope wants one of its stages: the scope's bus at the host's rate from the
        // render call's start, as the traces (as heard, the two sides' mean), and the stage, 0 .. 5 a slot, 6 the Amp.
        float* scope = nullptr;
        int scopeStage = -1;
        // CoolSynth 0.30.0: the host's modulation (HostModulation.h), null for none, and this part's layer in it
        const HostModulation* host = nullptr;
        int layer = 0;
    };
    inline constexpr int voiceTraceBuses = 6; // G1 G2 G3 P1 P2 P3

    /** The largest magnitude of `n` samples of two channels (the meters, WP32): one inline pass, four at a time on x64
        and Arm, as the meters run on every voice's every stage. */
    [[nodiscard]] inline float livePeakOf(const float* a, const float* b, int n) noexcept
    {
        int i = 0;
        float most = 0.0f;
#if defined(_M_X64) || defined(__x86_64__) || defined(__SSE2__)
        const __m128 magnitude = _mm_castsi128_ps(_mm_set1_epi32(0x7fffffff));
        __m128 m = _mm_setzero_ps();
        for (; i + 4 <= n; i += 4)
        {
            m = _mm_max_ps(m, _mm_and_ps(_mm_loadu_ps(a + i), magnitude));
            m = _mm_max_ps(m, _mm_and_ps(_mm_loadu_ps(b + i), magnitude));
        }
        alignas(16) float lanes[4];
        _mm_store_ps(lanes, m);
        most = std::max(std::max(lanes[0], lanes[1]), std::max(lanes[2], lanes[3]));
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
        float32x4_t m = vdupq_n_f32(0.0f);
        for (; i + 4 <= n; i += 4)
        {
            m = vmaxq_f32(m, vabsq_f32(vld1q_f32(a + i)));
            m = vmaxq_f32(m, vabsq_f32(vld1q_f32(b + i)));
        }
        most = vmaxvq_f32(m);
#endif
        for (; i < n; ++i)
            most = std::max(most, std::max(std::abs(a[i]), std::abs(b[i])));
        return most;
    }

    /** The live tap's copy of what a module is given. */
    inline void keepLiveSlot(LiveSlot& into, const SlotParams& params) noexcept
    {
        static_assert(std::tuple_size_v<decltype(LiveSlot::value)> == maxSlotParameters);
        into.value = params.p;
        into.level = params.level;
        into.pan = params.pan;
        into.pitch = params.pitchSemitones;
        into.amount = params.combineAmount;
    }

    struct NoteStart
    {
        int note = 60;
        float velocity = 1.0f;
        int glideFrom = -1;        // a note to glide from, or -1
        float pan = 0.0f;          // voice pan, added to every generator's pan
        float detuneCents = 0.0f;  // whole-voice detune, for unison stacks
        int unisonIndex = 0;
        int unisonCount = 1;
        bool fromArp = false;
        float gain = 1.0f;         // the note's share in a velocity split between the layers (D190)
        bool accent = false;       // struck at or above the layer's accent threshold (D588); the part decides
        float accentBuild = 1.0f;  // the accents before it, still charged: 1 alone, up to accentBuildMost (D588)
        float slideSeconds = 0.0f; // > 0: a slide into this note, in this fixed time, in place of Glide's (D588)
        // A Matrix row moves the layer's Slide (0.23.0): the slide's time is slideSeconds with the row's offset, read
        // each cell; a slide that comes to 0 is Glide's.
        bool slideModulated = false;
        // CoolSynth 0.30.0: the host note that started it (HostModulation.h), whose per-note offsets the voice adds; 0 none
        std::uint32_t hostNote = 0;
    };

    /** What the matrix's note-start rows give a note: each envelope's time factor and the Accent amount's offset. */
    struct NoteStartOffsets
    {
        std::array<float, envelopeCount> timeFactors { 1.0f, 1.0f, 1.0f };
        float accent = 0.0f;
    };

    class Voice final
    {
    public:
        static constexpr int maxSubBlock = 32;
        static constexpr double stealFadeSeconds = 0.005; // the 2-5 ms floor for a fast kill without a click (D170)
        static constexpr float minAmpAttackSeconds = 0.0005f;
        static constexpr float minAmpReleaseSeconds = 0.002f;
        // A pitch jump on a sounding voice with no glide slides over this, in steps of pitchSlideSubBlock voice samples
        // (CoolSynth's D432, D433: legato and mono restarts alike).
        static constexpr float pitchSlideSeconds = 0.002f;
        static constexpr int pitchSlideSubBlock = 4;
        // A glide set in the sound cuts the sub-block so the pitch moves at most this far in one (TODO 48): read once a
        // 32-sample sub-block, a 2 ms glide over two octaves stepped 2 semitones at a time.
        static constexpr float glideStepSemitones = 0.02f;
        // A combine mode switched under a note: the old mode's amount out and the new one's in over this each (audit L3).
        static constexpr float combineFadeSeconds = 0.005f;
        // EG int's Target switched under a note (CoolSynth's D582): the old target's share out and the new one's in, in a
        // straight line over this, so the cutoff and the pitch never jump.
        static constexpr float env2TargetGlideSeconds = 0.01f;
        // Accent's laws (CoolSynth's D588), each times the layer's Accent amount a: the level times 1 + a (+6 dB at
        // full, the 303's accent adding its envelope to the VCA's current); Env 2's dose times 1 + accentEnvelopeGain
        // a build (EG int tripled at full, the 303's accent sweep beside its Env Mod); Env 2's times towards
        // accentDecaySeconds at most (the 303's decay pot shorted out on an accent). The level glides over
        // accentLevelSeconds when a slid-into note changes it.
        static constexpr float accentEnvelopeGain = 2.0f;
        static constexpr float accentDecaySeconds = 0.2f;
        static constexpr float accentLevelSeconds = 0.003f;
        // The Slide knob's longest time (its host range, 0 to 500 ms, squared): a Matrix row on Slide moves its position.
        static constexpr float slideMostSeconds = 0.5f;

        /** Message thread. sampleRate is the voice rate (twice the host rate in the engine). liveDivisor: how far a live
            grain cloud's recording is taken down from it, 2 or (High quality, 0.27.0) 4. */
        void prepare(double sampleRate, std::uint32_t seed, int liveDivisor = 2);
        /** Its random numbers, its drift and its slots' back to where prepare left them: a defined start (D222). */
        void reseed() noexcept;
        /** Its LFOs' random state as it is now is the start a reseed returns to: once the part's preparation is done. */
        void keepAsStart() noexcept
        {
            for (auto& l : lfos)
                l.keepAsStart();
        }

        /** Silent and idle at once. */
        void reset() noexcept;

        /** A fresh note: from silence, every module restarted; a sounding voice fades out first. */
        void start(const NoteStart& note) noexcept;
        /**
            The same voice again: envelopes restart from their current level and oscillators run on.
            With glideFrom >= 0 the pitch glides from where it is; otherwise it jumps.
        */
        void retrigger(const NoteStart& note) noexcept;
        /** Pitch only, envelopes carry on; glides like retrigger(). */
        void legato(const NoteStart& note) noexcept;
        /**
            The kit play mode (D252): another instrument struck in the voice that holds the kit. A silent voice starts,
            a sounding one is retriggered; a strike while a note waits to start (two hits in one block) waits with it.
        */
        void strikeKit(const NoteStart& note) noexcept;
        void release(float releaseVelocity = 0.5f) noexcept;
        /** Out over the steal fade and then free, the live emergency's way (D222): a note that is sounding and
            not already fading. */
        void fadeOut() noexcept;
        [[nodiscard]] bool isFadingOut() const noexcept { return fadingOut; }
        void kill() noexcept { reset(); }
        /** Let go and waiting for a slice to end before releasing (D207). */
        [[nodiscard]] bool isReleaseWaiting() const noexcept { return releaseWaiting; }
        /** The pressure on this voice's own key (polyphonic aftertouch), 0..1. A new key starts at 0. */
        void setPolyPressure(float value) noexcept { polyPressure = std::clamp(value, 0.0f, 1.0f); }

        /** Key pressure and the expression pedal reach the matrix smoothed over about this long. */
        static constexpr float pressureSmoothingSeconds = 0.01f;

        /** Adds the voice into left and right. */
        void render(float* left, float* right, int numSamples, const VoiceSettings& settings, const VoiceGlobals& globals) noexcept;

        [[nodiscard]] bool isActive() const noexcept;
        [[nodiscard]] bool isReleased() const noexcept { return released; }
        [[nodiscard]] bool isStealing() const noexcept { return stealRemaining > 0; }
        [[nodiscard]] int currentNote() const noexcept { return pending ? pendingNote.note : note.note; }
        /** CoolSynth 0.30.0: the host notes this voice holds, 0 for none: the note sounding (also while a steal fades it)
            and the one waiting to start. An idle voice holds none. */
        void hostNotes(std::uint32_t& sounding, std::uint32_t& waiting) const noexcept
        {
            sounding = waiting = 0;
            if (! isActive())
                return;
            if (! pending)
                sounding = note.hostNote;
            else
            {
                waiting = pendingNote.hostNote;
                if (stealRemaining > 0)
                    sounding = note.hostNote;
            }
        }
        /** What the scope syncs to on this voice (CoolSynth's WP32), from its last cell: a generator stage (0 .. 2) its
            own frequency, a processor or the Amp (3 .. 6) the lowest of its generators that are on, heard, key-tracked
            and pitched; a unison voice's own detune taken off, so a stack syncs to its centre. 0: run free. */
        [[nodiscard]] float scopeHz(int stage, const VoiceSettings& settings) const noexcept;
        [[nodiscard]] float ampLevel() const noexcept { return envelopes[0].getValue(); }
        /** The live tap (LiveTap.h): this voice's sources, its slots as given in its last sub-block (kept while
            VoiceGlobals::live is on), its own offsets, its envelopes and its LFOs. */
        void fillLive(LiveLayer& into) const noexcept;
        /** CoolSynth 0.35.0: where generator slot `slot`'s sample plays now, 0 to 1 of its recording; -1 none. */
        [[nodiscard]] float samplePlace(int slot) const noexcept { return generators[static_cast<std::size_t>(slot)].slot.playedPlace(); }

        [[nodiscard]] const ModSources& sourcesForTesting() const noexcept { return sources; }
        [[nodiscard]] float pitchForTesting() const noexcept { return currentPitch; }
        [[nodiscard]] float driftForTesting() const noexcept { return driftValue; }
        [[nodiscard]] const MatrixOffsets& matrixOffsetsForTesting() const noexcept { return matrixOffsets; }
        [[nodiscard]] const Lfo& lfoForTesting(int index) const noexcept { return lfos[static_cast<std::size_t>(index)]; }
        [[nodiscard]] int generatorTypeForTesting(int slot) const noexcept
        {
            return generators[static_cast<std::size_t>(slot)].slot.typeIndex();
        }

    private:
        struct GeneratorState
        {
            GeneratorSlot slot;
            SlotBase base;
            float mixedLevel = 0.0f;
            std::array<float, maxSubBlock> left {}, right {};
            // The combine mode the patch asks for, the one playing, and how much of it is in (audit L3): a change of
            // mode takes the old one's amount out over combineFadeSeconds, then brings the new one's in.
            Combine combineWanted = Combine::off;
            Combine combinePlayed = Combine::off;
            float combineWet = 1.0f;
        };

        struct ProcessorState
        {
            ProcessorSlot slot;
            SlotBase base;
        };

        void applySettings(const VoiceSettings& settings) noexcept;
        void snapToSettings() noexcept;
        void restartModules() noexcept;
        void releaseNow() noexcept;
        void beginNote(const NoteStart& start, const ModSources& base) noexcept;
        void startPendingNote(const VoiceGlobals& globals) noexcept;
        /** Each envelope's time factor for a note, from the matrix's envelope-time slots. */
        [[nodiscard]] NoteStartOffsets noteStartOffsets(const ModSources& base, const NoteStart& start, float random) const noexcept;
        void startEnvelopes(const NoteStartOffsets& offsets, bool overSound = false) noexcept; // overSound: a sounding voice restarted
        void retarget(int noteNumber, float detuneCents, bool glide) noexcept;
        /** A cell's start (TODO 50): the modulation, the pitch and every slot's values for its `length` voice samples,
            read once, as one sub-block of that length would read them, whatever host blocks it is played in. */
        void beginCell(int offset, int length, const VoiceSettings& settings, const VoiceGlobals& globals) noexcept;
        /** `n` samples of the cell from `cellDone` on, with the values beginCell read. */
        void renderPiece(float* left, float* right, int offset, int n, const VoiceSettings& settings, const VoiceGlobals& globals) noexcept;
        void advancePitch(int n, const VoiceSettings& settings) noexcept;
        /** While a glide set in the sound moves the pitch: the sub-block that moves it glideStepSemitones at most. */
        [[nodiscard]] int glideSubBlock(const VoiceSettings& settings) const noexcept;
        void advanceDrift(int n) noexcept;
        float nextRandom() noexcept; // -1..1

        std::array<GeneratorState, generatorSlotCount> generators;
        std::array<ProcessorState, processorSlotCount> processors;
        std::array<Envelope, envelopeCount> envelopes;
        std::array<Lfo, localLfoCount> lfos;
        bool lfoRestartPending = false;
        bool lfoRestartOverSound = false; // the restart is a key struck again on this sounding voice
        MatrixOffsets matrixOffsets {};
        std::array<MatrixSlot, matrixSlotCount> noteSlots {}; // the matrix slots read at note start
        int noteSlotCount = 0;
        std::array<float, localLfoCount> lfoRateScale { 1.0f, 1.0f }; // from the previous sub-block's matrix
        float vcaGain = 1.0f;
        bool vcaSnap = true;
        std::array<Envelope::Parameters, envelopeCount> appliedEnvelopes {};
        std::array<float, maxSubBlock> ampBuffer {}, mixLeft {}, mixRight {};
        ModSources sources;
        std::array<LiveSlot, generatorSlotCount + processorSlotCount> liveSlots {}; // what each slot was given, while live

        NoteStart note, pendingNote;
        // CoolSynth 0.30.0: the host's offsets this voice adds (HostModulation.h), from the table its last render named
        HostVoiceOffsets hostOffsets;
        const HostModulation* hostTable = nullptr;
        int hostLayer = 0;
        /** Moves hostOffsets toward the host's values for the note `handle` over `samples` (snap: at once). */
        void followHost(std::uint32_t handle, int samples, bool snap) noexcept;
        /** The kit's strikes that came while a note waited to start, played right after it starts (D252). */
        static constexpr int maxQueuedStrikes = 8;
        std::array<NoteStart, maxQueuedStrikes> queuedStrikes {};
        int queuedStrikeCount = 0;
        bool pending = false;
        bool pendingReleased = false;
        bool released = false;
        bool releaseWaiting = false; // let go, but a slice still plays to its end first (D207)
        bool prepared = false;
        int stealRemaining = 0;
        bool fadingOut = false; // the steal fade ends the voice instead of starting a waiting note
        int envelopeHold = 0; // samples the envelopes wait at a fresh note, matching the generators' latency
        int stealTotal = 1;
        // A released voice whose recordings have ended ends once it has been this quiet this long (TODO 10).
        int silentSamples = 0;
        float lastSubBlockPeak = 0.0f;
        [[nodiscard]] bool canEndEarly(const VoiceSettings& settings) const noexcept;

        float currentPitch = 60.0f;
        float targetPitch = 60.0f;
        float glideSpan = 0.0f;
        bool pitchSliding = false; // a sounding voice's jump with no glide, sliding over pitchSlideSeconds
        // The cells (TODO 49, 50): the voice reads its modulation, pitch and slot values once a cell of up to
        // maxSubBlock voice samples (shorter while the pitch glides or slides). A cell carries on across the host's
        // blocks, so a block that cuts one in two plays both pieces with the same values: the grid starts at the note,
        // a glide or a steal, never at a host block, and a sound is the same at any block the host sends.
        int cellLength = 0;        // the cell's length in voice samples
        int cellDone = 0;          // of it already played; 0: the next sample starts a cell
        std::array<SlotParams, generatorSlotCount> cellGenerators {};
        std::array<SlotParams, processorSlotCount> cellProcessors {};
        std::array<float, generatorSlotCount> cellLevelFrom {};
        float cellVcaFrom = 1.0f, cellVcaStep = 0.0f;
        std::array<float, localLfoCount> cellLfoRateScale { 1.0f, 1.0f };
        std::size_t cellLiveSlot = generatorSlotCount;
        float releaseVelocity = 0.0f;
        float noteRandom = 0.0f;
        float polyPressure = 0.0f;     // the key's own pressure, as last sent
        float pressureValue = 0.0f;    // the aftertouch source: the larger of the two pressures, smoothed
        float expressionValue = 0.0f;  // the expression source, smoothed
        float wheelValue = 0.0f;       // the mod wheel, smoothed the same way (audit L10)
        bool pressurePrimed = false;   // a fresh note takes both values as they are, without a ramp
        // How much of env2ToP1 goes to each target (cutoff, pitch, both; CoolSynth's D582): one at a time, a switch under
        // a note moving it across in a straight line over env2TargetGlideSeconds; a fresh note takes the target as it is.
        std::array<float, env2Target::count> env2Weights { 1.0f, 0.0f, 0.0f };
        bool env2WeightsPrimed = false;
        // Accent (D588): the layer's amount and Env 2's decay as last applied, read when a note starts its envelopes;
        // the accent's level as it glides, primed at a fresh note. accentNow: the amount with the Matrix's Accent rows
        // (0.23.0), each cell.
        float accentAmount = 0.0f;
        float accentNow = 0.0f;
        float env2DecaySeconds = 0.2f;
        float accentLevel = 1.0f;
        bool accentLevelPrimed = false;
        [[nodiscard]] float accentLevelTarget() const noexcept { return note.accent ? 1.0f + accentNow : 1.0f; }
        /** The glide in force: a slide's fixed time, or Glide's time, mode and down factor. */
        struct GlideNow
        {
            float seconds = 0.0f;
            bool byRate = false;
            float downFactor = 1.0f;
        };
        [[nodiscard]] GlideNow glideNow(const VoiceSettings& settings) const noexcept;
        float driftStage = 0.0f;
        float driftValue = 0.0f;
        float driftTarget = 0.0f;
        int driftSamplesToNext = 0;
        std::uint32_t rng = 1;
        std::uint32_t rngStart = 1; // what prepare seeded rng with (D222)
        float sampleRate = 96000.0f;
        // The last second of the generator before a Grain slot set to Live (decision D139); on the heap, a voice is
        // kept in an array. Only the first such slot gets it.
        std::unique_ptr<LiveBuffer> liveBuffer;
    };
}
