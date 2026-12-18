#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>

#include <juce_core/juce_core.h>

#include "DspMath.h"
#include "Module.h"

/*
    V3 diode ladder processor (CoolSynth's D588): the low-pass of the diode ladder, written from the published
    mathematics, as a filter type every sound can use.

    The ladder: four capacitors joined by diodes that do not buffer one stage from the next, so each stage is loaded
    by the one after it. As linear state equations at the cutoff w (Zavalishin, "The Art of VA Filter Design",
    the diode ladder in chapter 5; equal capacitors):

        y1' = w (u - 2 y1 + y2),  y2' = w (y1 - 2 y2 + y3),  y3' = w (y2 - 2 y3 + y4),  y4' = w (y3 - y4)

    whose transfer function is 1 / (s^4 + 7 s^3 + 15 s^2 + 10 s + 1), the equal-capacitor core in Tim Stinchcombe's
    analysis of the diode ladder ("Analysis of the Moog transistor ladder and derivative filters", the diode pages):
    four poles, spread apart, so the slope is gentle near the cutoff (about 18 dB an octave over its first octave)
    and 24 dB an octave far above it. The feedback u = in - k y4 puts the peak where the core's phase is -180
    degrees, at w sqrt(10 / 7), whatever k; the knob's frequency is that peak. The loop would sing at k = 18.39
    (the core's gain there is 1 / 18.39); resonance stops at 0.9 of it, so this filter, like the TB-303's, never
    oscillates on its own.

    Resonance takes the body away: the pass band falls by 1 / (1 + k) while the peak rises, so the sound thins
    as resonance rises, the diode ladder's own character. The output is raised by sqrt(1 + k), half of that loss in
    decibels, so a sound keeps about its loudness while its low end still thins (at full resonance and a 1 kHz
    cutoff: 50 Hz from -0.8 to -5.8 dB, 200 Hz from -7 to -11.5 dB, the peak +4.4 dB). A one-pole high-pass in the feedback
    path (the coupling capacitors around the loop in Stinchcombe's ten-pole analysis, set where it is heard) lets
    the lowest notes keep their fundamental and weakens the peak as the cutoff comes down towards it.

    The input pair is a tanh: u = tanh(drive x - k fb), solved without a unit delay by linearising the tanh around
    the last answer (tanh(v) ~ v tanh(v0) / v0) and solving the linear loop exactly, twice per sample, as the Ladder
    does. The tanh only ever lowers the loop's gain, so the filter is stable at every setting. Drive raises the
    input into the tanh; the output is divided by tanh(drive), so a full-scale signal peaks near 1 at any drive.
    The voice runs at about 96 kHz (twice the host's rate), as for the Ladder. Cutoff and resonance ramp per sample.
*/
namespace coolsynth::synth::v3
{
    class DiodeProcessor final
    {
    public:
        enum Param : int { cutoff = 0, resonance, drive, keyTrack, paramCount };

        static constexpr float keyReferenceHz = 261.6256f; // C4: key tracking is neutral here
        static constexpr float peakRatio = 1.19522860f;     // sqrt(10 / 7): the peak's frequency over the core's w
        static constexpr float oscillationFeedback = 18.3878f; // 1 / |H(j sqrt(10/7))| of the core
        static constexpr float maxFeedback = 0.9f * oscillationFeedback;
        static constexpr float feedbackHighpassHz = 100.0f; // the loop's coupling, set by measurement (D588)

        /** Resonance to loop feedback, in a straight line up to 0.9 of the point where the loop would sing. */
        static float feedbackFor(float resonanceNormalised) noexcept
        {
            return maxFeedback * juce::jlimit(0.0f, 1.0f, resonanceNormalised);
        }

        static const ModuleDescriptor& descriptor()
        {
            static const ModuleDescriptor d {
                "Diode", 3,
                {{ { "cutoff", "Cutoff",    20.0f, 20000.0f, 3200.0f, Skew::logarithmic, Unit::hertz,    true },
                   { "res",    "Resonance", 0.0f,  1.0f,     0.25f,   Skew::linear,      Unit::percent,  true },
                   { "drive",  "Drive",     0.0f,  24.0f,    0.0f,    Skew::linear,      Unit::decibels, true },
                   { "key",    "Key Track", 0.0f,  1.0f,     0.5f,    Skew::linear,      Unit::percent,  false } }},
                paramCount };
            return d;
        }

        static std::size_t memoryFloats(double, int) { return 0; }

        void prepare(double newSampleRate, int, SlotMemory&) noexcept
        {
            sampleRate = static_cast<float>(std::max(1000.0, newSampleRate));
            maxCutoffHz = std::min(24000.0f, 0.45f * sampleRate);
            const float gh = std::tan(juce::MathConstants<float>::pi * std::min(feedbackHighpassHz, 0.4f * sampleRate) / sampleRate);
            highpassGh = gh;
            highpassA = 1.0f / (1.0f + gh);
            reset();
        }

        void reseed() noexcept {}

        void reset() noexcept
        {
            left = {};
            right = {};
            primed = false;
        }

        void noteOn(const NoteContext&) noexcept {}

        /** The core's coefficient for a peak at hz: the bilinear transform prewarped at the core's own w. */
        float coefficientFor(float hz) const noexcept
        {
            return std::tan(juce::MathConstants<float>::pi * (hz / peakRatio) / sampleRate);
        }

        void process(float* leftSamples, float* rightSamples, int numSamples, const SlotParams& params) noexcept
        {
            const float key = juce::jlimit(0.0f, 1.0f, params.p[keyTrack]);
            const float kTarget = feedbackFor(params.p[resonance]);
            float hz = params.p[cutoff] * std::pow(std::max(1.0f, params.frequencyHz) / keyReferenceHz, key);
            hz = juce::jlimit(10.0f, maxCutoffHz, hz);
            const float gTarget = coefficientFor(hz);
            const float driveGain = kDriveHeadroom * std::pow(10.0f, juce::jlimit(0.0f, 24.0f, params.p[drive]) * 0.05f);
            const float outGain = 1.0f / std::tanh(driveGain);

            if (! primed)
            {
                g = gTarget;
                k = kTarget;
                primed = true;
            }
            const float inverse = 1.0f / static_cast<float>(std::max(1, rampLength(params, numSamples)));
            const float gStep = (gTarget - g) * inverse;
            const float kStep = (kTarget - k) * inverse;

            for (int i = 0; i < numSamples; ++i)
            {
                g += gStep;
                k += kStep;
                const Coefficients c = coefficients(g);
                const float gain = outGain * std::sqrt(1.0f + k);
                leftSamples[i] = gain * tick(left, driveGain * leftSamples[i], c);
                rightSamples[i] = gain * tick(right, driveGain * rightSamples[i], c);
            }

            if (numSamples >= rampLength(params, numSamples))
            {
                g = gTarget;
                k = kTarget;
            }
        }

        /** The linear response at a frequency (Hz) for a resonance and cutoff, as the solver's linear part has it with
            the tanh at its small-signal slope: for tests and the panel's picture. */
        static float linearMagnitude(float hz, float cutoffHz, float resonanceNormalised, float sampleRateHz = 96000.0f) noexcept
        {
            const double kk = feedbackFor(resonanceNormalised);
            // the bilinear transform: s at hz, scaled by the core's prewarped w
            const double pi = juce::MathConstants<double>::pi;
            const double w = std::tan(pi * (cutoffHz / peakRatio) / sampleRateHz);
            const double wh = std::tan(pi * feedbackHighpassHz / sampleRateHz);
            const double t = std::tan(pi * hz / sampleRateHz);
            using C = std::complex<double>;
            const C s(0.0, t / w), sh(0.0, t / wh);
            const C core = 1.0 / (s * s * s * s + 7.0 * s * s * s + 15.0 * s * s + 10.0 * s + 1.0);
            const C hp = sh / (sh + 1.0);
            return static_cast<float>(std::sqrt(1.0 + kk) * std::abs(core / (1.0 + kk * hp * core)));
        }

    private:
        static constexpr float kDriveHeadroom = 0.25f; // drive 0 dB: a full-scale input bends by under 2 %

        struct Channel
        {
            std::array<float, 4> s {}; // trapezoidal integrator states
            float sh = 0.0f;           // the feedback high-pass's state
            float fb = 0.0f;           // the last feedback, the first pass's operating point
        };

        struct Coefficients
        {
            float a1, a2, a3, a4, d1, d2, d3, d4, A;
        };

        /** The tridiagonal loop solved from the last stage back: y4 = a4 y3 + b4, y3 = a3 y2 + b3, ... */
        static Coefficients coefficients(float gg) noexcept
        {
            Coefficients c {};
            c.d4 = 1.0f / (1.0f + gg);
            c.a4 = gg * c.d4;
            c.d3 = 1.0f / (1.0f + 2.0f * gg - gg * c.a4);
            c.a3 = gg * c.d3;
            c.d2 = 1.0f / (1.0f + 2.0f * gg - gg * c.a3);
            c.a2 = gg * c.d2;
            c.d1 = 1.0f / (1.0f + 2.0f * gg - gg * c.a2);
            c.a1 = gg * c.d1;
            c.A = c.a1 * c.a2 * c.a3 * c.a4;
            return c;
        }

        float tick(Channel& ch, float x, const Coefficients& c) const noexcept
        {
            const float b4 = ch.s[3] * c.d4;
            const float b3 = (ch.s[2] + g * b4) * c.d3;
            const float b2 = (ch.s[1] + g * b3) * c.d2;
            const float b1 = (ch.s[0] + g * b2) * c.d1;
            const float B = c.a4 * (c.a3 * (c.a2 * b1 + b2) + b3) + b4;

            // fb = hp(y4) = highpassA (y4 - sh), y4 = A u + B: the loop in u, with the tanh's slope t
            const float kh = k * highpassA;
            const float open = x - kh * (B - ch.sh);
            // the tanh's input e = open - kh A u with u = t e: e = open / (1 + t kh A)
            const auto inputFor = [&](float t) { return open / (1.0f + t * kh * c.A); };
            const float e1 = inputFor(dsp::tanhOverX(x - k * ch.fb)); // first pass: the slope at the last sample's point
            const float t2 = dsp::tanhOverX(e1);                     // second pass: the slope at the first's answer
            const float u = t2 * inputFor(t2);

            const float y1 = c.a1 * u + b1;
            const float y2 = c.a2 * y1 + b2;
            const float y3 = c.a3 * y2 + b3;
            const float y4 = c.a4 * y3 + b4;
            ch.fb = highpassA * (y4 - ch.sh);
            const float lp = (highpassGh * y4 + ch.sh) * highpassA;
            ch.sh = 2.0f * lp - ch.sh;
            ch.s[0] = 2.0f * y1 - ch.s[0];
            ch.s[1] = 2.0f * y2 - ch.s[1];
            ch.s[2] = 2.0f * y3 - ch.s[2];
            ch.s[3] = 2.0f * y4 - ch.s[3];
            return y4;
        }

        float sampleRate = 48000.0f;
        float maxCutoffHz = 21600.0f;
        float highpassGh = 0.0f, highpassA = 1.0f;
        float g = 0.1f;
        float k = 0.0f;
        bool primed = false;
        Channel left, right;
    };

    static_assert(Module<DiodeProcessor>);
}
