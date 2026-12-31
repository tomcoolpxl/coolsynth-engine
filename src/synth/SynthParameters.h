#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <utility>

#include "synth/ArpChoices.h"

/*
    Engine-facing types shared by the processor, the arpeggiator and the effect rack: the MIDI
    event model, the arpeggiator and effect settings, and the raw value pointers of the
    parameters outside a V3 part. The part's own settings live in synth/v3. Binding the pointers
    to CoolSynth's parameter IDs is parameters/GlobalParameterBindings.h's (D265).
*/
namespace coolsynth::synth
{
    inline constexpr int maxEngineEventsPerBlock = 1024;

    /** The arp's step lanes (CoolSynth 0.33.0): up to 16 steps, each on or off, with a velocity and a length. */
    inline constexpr int maxArpSteps = 16;
    template <typename T>
    [[nodiscard]] inline constexpr std::array<T, maxArpSteps> arpStepsAll(T value) noexcept
    {
        std::array<T, maxArpSteps> a {};
        for (auto& x : a)
            x = value;
        return a;
    }

    struct ArpParametersV2
    {
        bool enabled = false;
        float internalTempoBpm = 120.0f;
        coolsynth::parameters::ArpRateChoice rate =
            coolsynth::parameters::ArpRateChoice::sixteenth;
        coolsynth::parameters::ArpPatternChoice pattern =
            coolsynth::parameters::ArpPatternChoice::up;
        int octaveRange = 1;
        float gateLength = 0.5f;
        float swingAmount = 0.0f;
        float chance = 1.0f;
        // Euclid (CoolSynth 0.29.0, the designer's two loops on one clock): the trigger loop's pulses start a note, the
        // note loop's pulses move the walk on; Offset shifts both by whole steps, positive later. Off: a plain arp.
        coolsynth::parameters::ArpRhythmChoice rhythm =
            coolsynth::parameters::ArpRhythmChoice::straight;
        int euclideanPulses = 4; // the trigger loop's Triggers
        int euclideanSteps = 8;  // the trigger loop's Length
        int notePulses = 4;      // the note loop's Triggers
        int noteSteps = 8;       // the note loop's Length
        int offset = 0;          // -8 to +8 steps
        bool latch = false;      // Hold
        // The step lanes (CoolSynth 0.33.0, Bitwig's Arpeggiator's kind): the clock's step k is the lanes' step k mod
        // Steps. An off step is a rest (the walk still moves on, as when Chance drops a step); with Euclid on a step
        // sounds only where the trigger loop and its mark both allow it. A step's velocity scales the key's; its length
        // scales the gate (Gate 100 % plays the lengths as drawn). All on at full velocity and length: as before.
        int steps = maxArpSteps;
        std::array<bool, maxArpSteps> stepOn = arpStepsAll(true);
        std::array<float, maxArpSteps> stepVelocity = arpStepsAll(1.0f);
        std::array<float, maxArpSteps> stepLength = arpStepsAll(1.0f);
        // A step's own note (CoolSynth 0.35.0, D672): -1 follows the order; else the held note it plays, 0 the lowest
        // (past the notes held it counts round them again, in the same octave), with its octave shift (-2 to +2). The
        // order walks on underneath. None set: as before.
        std::array<std::int8_t, maxArpSteps> stepNote = arpStepsAll<std::int8_t>(-1);
        std::array<std::int8_t, maxArpSteps> stepOctave = arpStepsAll<std::int8_t>(0);

        bool operator==(const ArpParametersV2&) const = default;
    };

    struct DriveParametersV2
    {
        bool enabled = false;
        float amount = 0.0f;
        float mix = 1.0f;
    };

    struct ChorusParametersV2
    {
        bool enabled = false;
        float rateHz = 0.6f;
        float depth = 0.4f;
        float mix = 0.3f;
    };

    /** Note values a synced delay can take, in quarter notes. */
    struct DelayDivision
    {
        const char* name;
        double beats;
    };

    inline constexpr std::array<DelayDivision, 14> delayDivisions { {
        { "1/32", 0.125 }, { "1/16T", 1.0 / 6.0 }, { "1/16", 0.25 }, { "1/16.", 0.375 }, { "1/8T", 1.0 / 3.0 },
        { "1/8", 0.5 },    { "1/8.", 0.75 },       { "1/4T", 2.0 / 3.0 }, { "1/4", 1.0 }, { "1/4.", 1.5 },
        { "1/2T", 4.0 / 3.0 }, { "1/2", 2.0 },     { "1/2.", 3.0 },  { "1 Bar", 4.0 },
    } };
    inline constexpr int delayDefaultDivision = 5; // 1/8

    /** The length of a delay division at a tempo, in milliseconds. */
    [[nodiscard]] inline float delayDivisionMs(int division, double bpm) noexcept
    {
        const auto index = static_cast<std::size_t>(division < 0 ? 0 : (division >= static_cast<int>(delayDivisions.size())
                                                                             ? static_cast<int>(delayDivisions.size()) - 1 : division));
        return static_cast<float>(delayDivisions[index].beats * 60000.0 / (bpm > 1.0 ? bpm : 1.0));
    }

    struct DelayParametersV2
    {
        bool enabled = false;
        float timeMs = 250.0f; // what the delay plays; the engine sets it from the division when synced
        float feedback = 0.25f;
        float mix = 0.0f;
        bool sync = false;
        int division = delayDefaultDivision;
        bool pingPong = false; // off: tape (both channels echo in place, darkening)
    };

    struct ReverbParametersV2
    {
        bool enabled = false;
        float size = 0.4f;
        float damping = 0.5f;
        float mix = 0.2f;
        float preDelayMs = 0.0f;
        float lowCutHz = 20.0f;
        float modulation = 0.5f;
        float shimmer = 0.0f;
    };

    struct PhaserParametersV2
    {
        bool enabled = false;
        float rateHz = 0.5f;
        float depth = 0.6f;
    };

    struct CompressorParametersV2
    {
        bool enabled = false;
        float amount = 0.3f;
        float mix = 1.0f;
    };

    enum class EngineMidiEventType : uint8_t
    {
        noteOn,
        noteOff,
        pitchBend,
        modWheel,
        sustainPedal,
        allNotesOff,
        allSoundOff,
        resetControllers,
        channelPressure, // the whole keyboard's pressure (channel aftertouch), value 0..1
        polyPressure,    // one key's pressure (polyphonic aftertouch), noteNumber and value 0..1
        expression,      // the expression pedal (CC 11), value 0..1
    };

    struct EngineMidiEvent
    {
        EngineMidiEventType type = EngineMidiEventType::noteOn;
        int sampleOffset = 0;
        uint8_t noteNumber = 0;
        float value = 0.0f;
        bool fromArp = false;
        float gain = 1.0f; // a note-on's share in a velocity split between the layers (D190)
        std::uint32_t hostNote = 0; // a note-on's host note (CoolSynth 0.30.0, v3/HostModulation.h), 0 none
        bool audition = false; // a note-on of a phrase the program plays to let a sound be heard, no key of the player's:
                               // the arp plays it while EngineTransportInfo::auditionPlays and never latches it (D719)
    };

    /** A fader's position (0 bottom, 1 top) as a gain (D184): the cube, an audio taper: the top as designed (0 dB),
        half way about -18 dB, a quarter about -36 dB, the bottom off. */
    [[nodiscard]] inline float faderGain(float position) noexcept
    {
        const float x = position < 0.0f ? 0.0f : (position > 1.0f ? 1.0f : position);
        return x * x * x;
    }

    /** The sound's arpeggiator (CoolSynth 0.29.0: one for the sound, a switch per layer for whether it plays it). */
    struct ArpParameterPointers
    {
        std::atomic<float>* enabled = nullptr;
        std::atomic<float>* rateDivision = nullptr;
        std::atomic<float>* pattern = nullptr;
        std::atomic<float>* octaveRange = nullptr;
        std::atomic<float>* gate = nullptr;
        std::atomic<float>* swing = nullptr;
        std::atomic<float>* chance = nullptr;
        std::atomic<float>* offset = nullptr;
        std::atomic<float>* rhythm = nullptr;
        std::atomic<float>* euclideanPulses = nullptr;
        std::atomic<float>* euclideanSteps = nullptr;
        std::atomic<float>* notePulses = nullptr;
        std::atomic<float>* noteSteps = nullptr;
        std::atomic<float>* latch = nullptr;
        // the step lanes (CoolSynth 0.33.0)
        std::atomic<float>* steps = nullptr;
        std::array<std::atomic<float>*, maxArpSteps> stepOn {}, stepVelocity {}, stepLength {};
    };

    /** Raw values of the parameters outside a part, resolved by ID once. */
    struct GlobalParameterPointers
    {
        std::atomic<float>* arpInternalTempoBpm = nullptr;
        std::atomic<float>* masterGainDb = nullptr;
        std::atomic<float>* brightness = nullptr;
        std::atomic<float>* space = nullptr;
        std::atomic<float>* volumeFx = nullptr;
        std::atomic<float>* volumeMaster = nullptr;
        std::atomic<float>* masterBoost = nullptr; // dB, D225
    };
}
