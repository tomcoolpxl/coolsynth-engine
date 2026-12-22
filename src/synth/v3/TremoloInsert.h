#pragma once

#include <algorithm>
#include <cmath>

#include <juce_audio_basics/juce_audio_basics.h>

#include "synth/BlockRamp.h"

/*
    V3 Tremolo (CoolSynth 0.33.0): the level swung up and down by a wave of its own, on a layer's effects or the master's.

    One wave sets the gain of both sides; the right side reads it Stereo Phase later (0 to 180 degrees), so at 180 the
    level moves from side to side, an auto-pan. Shape turns the wave from a sine (0) to a square (1): the sine crossfaded
    with a tanh of itself driven ever harder, tanh(k sin) / tanh(k) with k from 1 to 25, so even the full square keeps
    a rounded edge of under a millisecond at 10 Hz. Depth 1 takes the level down to silence at the wave's foot, 0
    leaves it alone; the gain is 1 - Depth (1 - w) / 2 for the wave w from -1 to 1, so the top of the wave is the dry
    level and nothing gets louder. Mix sets how much of the effect is heard, as on the other effects: 0 dry, 1 all of it.

    Rate runs free (0.05 to 20 Hz), or with Sync on follows the tempo at a Division (1/32 to 1 Bar). Synced, the wave
    sits on the host's beat when the host plays (its top on each division's start), else on a beat count of its own at
    the tempo. A jump of the host's beat (a loop, a relocation) moves the wave at once; the gain then glides there over
    about half a millisecond, as it does at a square's edge, so no jump clicks.

    Depth, Shape and Mix move across each block from the last block's values (BlockRamp, as the other effects, audit
    C15); Rate moves the wave's speed, never its phase. Nothing is allocated while it plays. Same input, same output:
    the wave starts at its top after prepare or clear.
*/
namespace coolsynth::synth::v3
{
    class TremoloInsert final
    {
    public:
        struct Settings
        {
            float rateHz = 4.0f;        // 0.05 .. 20, free
            float depth = 0.5f;         // 0 .. 1
            float shape = 0.0f;         // 0 sine .. 1 square
            float phaseDegrees = 0.0f;  // 0 .. 180: the right side's wave this much later
            float mix = 1.0f;           // 0 dry .. 1 all of it
            bool sync = false;
            double divisionBeats = 0.5; // with sync, one wave this many beats long
            double bpm = 120.0;         // the tempo a synced wave counts its own beats at when the host does not play
        };

        static constexpr float minRateHz = 0.05f, maxRateHz = 20.0f;
        /** The gain's glide, in ms: a square's edge and a jump of the synced wave are this smooth at least. */
        static constexpr double glideMs = 0.5;

        /** The wave at a phase (0..1, 0 the top) and a Shape: -1 .. 1. */
        [[nodiscard]] static float wave(double phase, float shape) noexcept
        {
            const float sine = static_cast<float>(std::cos(juce::MathConstants<double>::twoPi * phase));
            const float s = std::clamp(shape, 0.0f, 1.0f);
            if (s <= 0.0f)
                return sine;
            const float k = 1.0f + 24.0f * s;
            const float square = std::tanh(k * sine) / std::tanh(k);
            return sine + s * (square - sine);
        }

        /** The gain at a point of the wave (-1..1) with a Depth and a Mix. */
        [[nodiscard]] static float gainAt(float w, float depth, float mix) noexcept
        {
            return 1.0f - std::clamp(mix, 0.0f, 1.0f) * std::clamp(depth, 0.0f, 1.0f) * 0.5f * (1.0f - std::clamp(w, -1.0f, 1.0f));
        }

        void prepare(double newSampleRate)
        {
            sampleRate = std::max(8000.0, newSampleRate);
            glide = static_cast<float>(1.0 - std::exp(-1.0 / (glideMs * 0.001 * sampleRate)));
            clear();
        }

        /** The wave back at its top, the gains unset (the first sample takes its gain at once). */
        void clear() noexcept
        {
            phase = 0.0;
            ownBeats = 0.0;
            gains[0] = gains[1] = 1.0f;
            primed = false;
            depthRamp.reset();
            shapeRamp.reset();
            mixRamp.reset();
        }

        /** beatsAtStart and beatsPerSample: the host's beat at the block's first sample and its step; a step of 0 when
            the host does not play. */
        void process(juce::AudioBuffer<float>& stereo, const Settings& s, double beatsAtStart, double beatsPerSample) noexcept
        {
            const int numSamples = stereo.getNumSamples();
            if (stereo.getNumChannels() < 2 || numSamples <= 0)
                return;
            depthRamp.begin(std::clamp(s.depth, 0.0f, 1.0f), numSamples);
            shapeRamp.begin(std::clamp(s.shape, 0.0f, 1.0f), numSamples);
            mixRamp.begin(std::clamp(s.mix, 0.0f, 1.0f), numSamples);
            const double offset = static_cast<double>(std::clamp(s.phaseDegrees, 0.0f, 180.0f)) / 360.0;
            const double freeStep = static_cast<double>(std::clamp(s.rateHz, minRateHz, maxRateHz)) / sampleRate;
            const double division = std::max(1.0e-3, s.divisionBeats);
            const bool hostPlays = beatsPerSample > 0.0;
            const double beatStep = hostPlays ? beatsPerSample : std::max(1.0, s.bpm) / (60.0 * sampleRate);
            if (s.sync && hostPlays)
                ownBeats = beatsAtStart;
            auto* left = stereo.getWritePointer(0);
            auto* right = stereo.getWritePointer(1);
            for (int i = 0; i < numSamples; ++i)
            {
                if (s.sync)
                {
                    const double turns = ownBeats / division;
                    phase = turns - std::floor(turns);
                    ownBeats += beatStep;
                }
                const float depth = depthRamp.at(i), shape = shapeRamp.at(i), mix = mixRamp.at(i);
                const float targetLeft = gainAt(wave(phase, shape), depth, mix);
                const double later = phase - offset;
                const float targetRight = gainAt(wave(later - std::floor(later), shape), depth, mix);
                if (! primed)
                {
                    gains[0] = targetLeft;
                    gains[1] = targetRight;
                    primed = true;
                }
                gains[0] += glide * (targetLeft - gains[0]);
                gains[1] += glide * (targetRight - gains[1]);
                left[i] *= gains[0];
                right[i] *= gains[1];
                if (! s.sync)
                {
                    phase += freeStep;
                    if (phase >= 1.0)
                        phase -= 1.0;
                }
            }
            if (! s.sync)
                ownBeats += beatStep * numSamples; // a switch to Sync without the host starts on the tempo's count
        }

    private:
        double sampleRate = 48000.0;
        float glide = 1.0f;
        double phase = 0.0, ownBeats = 0.0;
        float gains[2] { 1.0f, 1.0f };
        bool primed = false;
        coolsynth::synth::BlockRamp depthRamp, shapeRamp, mixRamp;
    };
}
