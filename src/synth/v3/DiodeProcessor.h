#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>

#include <juce_core/juce_core.h>

#include "DspMath.h"
#include "Module.h"

/*
    V3 diode ladder processor (CoolSynth's D588): the diode ladder, written from the published mathematics, as a filter
    type every sound can use; low-pass, and since 0.23.0 band-pass and high-pass from the same core (Mode, below).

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

    Mode (CoolSynth 0.23.0): LP, BP and HP from the one core, as mixtures of its input u and its four stage outputs.
    The stages are coupled, so the buffered ladder's binomial mixes (the Oberheim Xpander's) do not apply; the core's own
    stage responses do. From the state equations, with D(s) the denominator above:

        y4 = u / D,  y3 = (s + 1) u / D,  y2 = (s^2 + 3 s + 1) u / D,  y1 = (s^3 + 5 s^2 + 6 s + 1) u / D

    and u = D / (D + k H) x around the loop (H the feedback's high-pass), so any mix c0 u + c1 y1 + ... + c4 y4 is
    N(s) / (D + k H) x: the loop's poles and resonance stay, the mix chooses the zeros N, any polynomial up to s^4 (the
    five numerators are of degree 4 down to 0). The trapezoidal integrators keep these relations exactly, with s the
    bilinear transform's, so the mixes hold sample for sample and need no state of their own; the tanh sits before u.

    D's roots are -4 sin^2((2m - 1) pi / 18), m = 1..4 (the tridiagonal ladder's own modes): 0.121, 1, 2.347 and 3.532
    times w, spread wide, which is why the low-pass is gentle near the cutoff.
      BP: N = s^2, rising 12 dB an octave below and falling 12 above: y2 - 3 y3 + 2 y4.
      HP: N = s^2 (s + 2.347)(s + 3.532): the zero pair at s = 0 for 12 dB an octave below, and the two fast modes
          cancelled (with no resonance the response is s^2 over the two slow modes), so above the peak it is flat.
          The plain s^4, the 24 dB mix, sits a factor of 3.5 above the knob with no resonance and shows a peak only
          past 90 % resonance in this ladder (its passband is unity while |D| at the peak is 18.4 times the peak's
          w^4); the 12 dB form keeps the knob at the corner and the peak at the knob.
    Levels: band- and high-pass lose no pass band to the feedback, so their peaks would outgrow the low-pass's; each is
    scaled by a / (1 + b k), fitted so its peak follows the low-pass's peak (with its sqrt(1 + k)) across the travel:
    BP 12.79 / (1 + 0.24 k) (0 dB at its peak with no resonance), HP 1 / (1 + 0.15 k) (0 dB pass band with none).

    A change of Mode crossfades the outputs over 5 ms (a raised cosine) while the core runs on: the state is shared, so
    nothing restarts; a change during a fade starts a new fade from where the blend is. LP, settled, is the 0.20.0 code
    path, sample for sample.
*/
namespace coolsynth::synth::v3
{
    class DiodeProcessor final
    {
    public:
        enum Param : int { cutoff = 0, resonance, drive, keyTrack, mode, paramCount }; // new settings only at the end
        enum class Mode : int { lowpass = 0, bandpass, highpass };
        static constexpr int modeCount = 3;

        static constexpr float keyReferenceHz = 261.6256f; // C4: key tracking is neutral here
        static constexpr float peakRatio = 1.19522860f;     // sqrt(10 / 7): the peak's frequency over the core's w
        static constexpr float oscillationFeedback = 18.3878f; // 1 / |H(j sqrt(10/7))| of the core
        static constexpr float maxFeedback = 0.9f * oscillationFeedback;
        static constexpr float feedbackHighpassHz = 100.0f; // the loop's coupling, set by measurement (D588)
        static constexpr double modeFadeSeconds = 0.005;    // a Mode change's crossfade, as a slot's type change

        // HP's zeros: s^2 (s^2 + hpQ1 s + hpQ0), the fast modes' pair (s + 4 sin^2(5 pi / 18)) (s + 4 sin^2(7 pi / 18))
        static constexpr float hpQ1 = 5.87938524f; // 2.34729636 + 3.53208889
        static constexpr float hpQ0 = 8.29085937f; // 2.34729636 x 3.53208889
        // The mix c0 u + c1 y1 + c2 y2 + c3 y3 + c4 y4 for that N, solved from the stage numerators (highest power first)
        static constexpr float hpC1 = hpQ1 - 7.0f;
        static constexpr float hpC2 = hpQ0 - 15.0f - 5.0f * hpC1;
        static constexpr float hpC3 = -10.0f - 6.0f * hpC1 - 3.0f * hpC2;
        static constexpr float hpC4 = -1.0f - hpC1 - hpC2 - hpC3; // the five sum to 0: nothing at DC

        /** The band- and high-pass levels for a feedback k: their peaks follow the low-pass's across the travel. */
        static float bandpassLevel(float kk) noexcept { return 12.7918f / (1.0f + 0.2398f * kk); }
        static float highpassLevel(float kk) noexcept { return 1.0f / (1.0f + 0.1502f * kk); }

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
                   { "key",    "Key Track", 0.0f,  1.0f,     0.5f,    Skew::linear,      Unit::percent,  false },
                   { "mode",   "Mode",      0.0f,  2.0f,     0.0f,    Skew::linear,      Unit::choice,   false, "LP|BP|HP" } }}, // 0.23.0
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
            fadeSamples = std::max(1, static_cast<int>(std::lround(modeFadeSeconds * sampleRate)));
            reset();
        }

        void reseed() noexcept {}

        void reset() noexcept
        {
            left = {};
            right = {};
            primed = false;
            fadeLeft = 0;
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

            const Mode wanted = modeOf(params);

            if (! primed)
            {
                g = gTarget;
                k = kTarget;
                primed = true;
                // from rest: the mode as set, no fade
                tapMode = wanted;
                weights = oneHot(wanted);
                fadeLeft = 0;
            }
            else if (wanted != tapMode)
            {
                // a new fade from where the blend stands, the core running on
                fadeFrom = weights;
                tapMode = wanted;
                fadeLeft = fadeSamples;
            }
            const float inverse = 1.0f / static_cast<float>(std::max(1, rampLength(params, numSamples)));
            const float gStep = (gTarget - g) * inverse;
            const float kStep = (kTarget - k) * inverse;

            if (fadeLeft == 0 && tapMode == Mode::lowpass)
            {
                // LP, settled: the 0.20.0 loop, operation for operation
                for (int i = 0; i < numSamples; ++i)
                {
                    g += gStep;
                    k += kStep;
                    const Coefficients c = coefficients(g);
                    const float gain = outGain * std::sqrt(1.0f + k);
                    leftSamples[i] = gain * tick(left, driveGain * leftSamples[i], c);
                    rightSamples[i] = gain * tick(right, driveGain * rightSamples[i], c);
                }
            }
            else
            {
                const auto target = oneHot(tapMode);
                const float fadeScale = 1.0f / static_cast<float>(fadeSamples);
                for (int i = 0; i < numSamples; ++i)
                {
                    g += gStep;
                    k += kStep;
                    if (fadeLeft > 0)
                    {
                        --fadeLeft;
                        // a raised cosine, flat where it starts and ends
                        const float done = 1.0f - static_cast<float>(fadeLeft) * fadeScale;
                        const float in = 0.5f - 0.5f * std::cos(juce::MathConstants<float>::pi * done);
                        for (std::size_t m = 0; m < weights.size(); ++m)
                            weights[m] = fadeFrom[m] * (1.0f - in) + target[m] * in;
                        if (fadeLeft == 0)
                            weights = target;
                    }
                    const Coefficients c = coefficients(g);
                    const Levels levels { outGain * std::sqrt(1.0f + k) * weights[0], outGain * bandpassLevel(k) * weights[1],
                                          outGain * highpassLevel(k) * weights[2] };
                    leftSamples[i] = mixed(left, tick(left, driveGain * leftSamples[i], c), levels);
                    rightSamples[i] = mixed(right, tick(right, driveGain * rightSamples[i], c), levels);
                }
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

        /** The same for any Mode, with its level: N(s) / (D(s) + k H(s)) as the mixes give it (LP's is linearMagnitude). */
        static float modeMagnitude(Mode tap, float hz, float cutoffHz, float resonanceNormalised, float sampleRateHz = 96000.0f) noexcept
        {
            if (tap == Mode::lowpass)
                return linearMagnitude(hz, cutoffHz, resonanceNormalised, sampleRateHz);
            const double kk = feedbackFor(resonanceNormalised);
            const double pi = juce::MathConstants<double>::pi;
            const double w = std::tan(pi * (cutoffHz / peakRatio) / sampleRateHz);
            const double wh = std::tan(pi * feedbackHighpassHz / sampleRateHz);
            const double t = std::tan(pi * hz / sampleRateHz);
            using C = std::complex<double>;
            const C s(0.0, t / w), sh(0.0, t / wh);
            const C d = s * s * s * s + 7.0 * s * s * s + 15.0 * s * s + 10.0 * s + 1.0;
            const C hp = sh / (sh + 1.0);
            const auto kf = static_cast<float>(kk);
            const C numerator = tap == Mode::bandpass ? s * s : s * s * (s * s + static_cast<double>(hpQ1) * s + static_cast<double>(hpQ0));
            const double level = tap == Mode::bandpass ? bandpassLevel(kf) : highpassLevel(kf);
            return static_cast<float>(level * std::abs(numerator / (d + kk * hp)));
        }

        /** The Mode a block's values ask for. */
        static Mode modeOf(const SlotParams& params) noexcept
        {
            return static_cast<Mode>(juce::jlimit(0, modeCount - 1, static_cast<int>(std::lround(params.p[mode]))));
        }

    private:
        static constexpr float kDriveHeadroom = 0.25f; // drive 0 dB: a full-scale input bends by under 2 %

        struct Channel
        {
            std::array<float, 4> s {}; // trapezoidal integrator states
            float sh = 0.0f;           // the feedback high-pass's state
            float fb = 0.0f;           // the last feedback, the first pass's operating point
            float u = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f; // the last sample's core input and first three stages, for the mixes
        };

        /** Each mode's output gain this sample, its crossfade weight included. */
        struct Levels
        {
            float lowpass, bandpass, highpass;
        };

        static std::array<float, modeCount> oneHot(Mode m) noexcept
        {
            std::array<float, modeCount> w {};
            w[static_cast<std::size_t>(m)] = 1.0f;
            return w;
        }

        /** The modes' mix of the sample tick() has just solved, its y4 given. */
        static float mixed(const Channel& ch, float y4, const Levels& levels) noexcept
        {
            const float bp = ch.y2 - 3.0f * ch.y3 + 2.0f * y4;
            const float hp = ch.u + hpC1 * ch.y1 + hpC2 * ch.y2 + hpC3 * ch.y3 + hpC4 * y4;
            return levels.lowpass * y4 + levels.bandpass * bp + levels.highpass * hp;
        }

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
            ch.u = u;
            ch.y1 = y1;
            ch.y2 = y2;
            ch.y3 = y3;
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
        Mode tapMode = Mode::lowpass;                        // the mode the output is at or fading to
        std::array<float, modeCount> weights { 1.0f, 0.0f, 0.0f }; // each mode's share of the output now
        std::array<float, modeCount> fadeFrom { 1.0f, 0.0f, 0.0f }; // the shares when the running fade began
        int fadeSamples = 240;
        int fadeLeft = 0;
    };

    static_assert(Module<DiodeProcessor>);
}
