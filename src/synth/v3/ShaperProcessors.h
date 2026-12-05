#pragma once

#include <algorithm>
#include <array>
#include <cmath>

#include <juce_core/juce_core.h>

#include "Module.h"

/*
    V3 crusher and wavefolder processors (docs/design/DESIGN_V3.md section 3.2; docs/design/REQUIREMENTS_V3.md: crusher
    with bit depth 1 to 16 continuous, sample-rate reduction to 1 kHz, dry/wet; wavefolder with
    symmetry and pre-gain).

    Crusher: Rate holds the signal for 1 / Rate seconds (at the top of the knob it does nothing),
    then Bits rounds it to 2^bits levels, the bit count continuous so a sweep moves smoothly
    through the steps. The aliasing and the steps are the sound; Mix blends it with the clean
    signal.

    Folder: Drive (0 to 30 dB) and Symmetry (an offset) push the signal into a sine folder,
    sin(pi/2 u), which folds back every time the signal passes full scale, so harmonics grow
    with the drive. The fold runs with first-order antiderivative anti-aliasing (Parker,
    Zavalishin and Le Bivic, DAFx 2016): the output is the mean of the folder over the segment
    between two samples, which takes most of the folded-back aliasing away for half a sample of
    delay. A DC blocker removes the offset Symmetry leaves. Mix blends with the clean signal.
*/
namespace coolsynth::synth::v3
{
    /**
        The corner of a curve's DC blocker over a fresh note (audit C4, M11, the click fixes' chunk "Note-start DC").
        A curve with an even part (the Tube; a Folder with Symmetry has its own start, a running mean, TODO 49) puts DC
        into the note from its first sample, and
        a 10 Hz blocker takes 16 ms to take it out: a low thump. So at a fresh note the blocker's corner starts at
        100 Hz, holds for 10 ms and glides down to 10 Hz over 40 ms (a glide, not a switch, as Knowles' AN19 warns a
        switch can glitch). While it is above 10 Hz the fast corner follows only the curve's even part (estimate()):
        the even part of a wave that is the same upside down half a cycle on (a sine, a square, a triangle) has no
        fundamental, so the fast blocker does not take the note's own first half-cycle for DC, nor cut a low note's
        fundamental. 100 Hz is the lowest corner of 50, 80 and 100 that passes the test.
    */
    struct NoteStartSettle
    {
        void prepare(double rate) noexcept
        {
            sampleRate = rate;
            ratio = std::pow(endHz / startHz, 1.0 / (glideSeconds * rate));
            endCoefficient = static_cast<float>(1.0 - 2.0 * juce::MathConstants<double>::pi * endHz / rate);
        }
        void start() noexcept
        {
            hz = startHz;
            holdLeft = static_cast<int>(holdSeconds * sampleRate);
        }
        void stop() noexcept { hz = endHz; holdLeft = 0; }
        bool settling() const noexcept { return hz > endHz; }
        /** This sample's blocker coefficient; steps the schedule. */
        float next() noexcept
        {
            if (hz <= endHz)
                return endCoefficient;
            const auto c = static_cast<float>(1.0 - 2.0 * juce::MathConstants<double>::pi * hz / sampleRate);
            if (holdLeft > 0)
                --holdLeft;
            else
                hz = std::max(endHz, hz * ratio);
            return c;
        }

        /** The blocker's DC estimate for one sample while settling, out = x - estimate. The plain blocker's estimate
            is s(n) = c s(n-1) + (1 - c) x(n-1), with s(n-1) = dcIn - dcOut. Here it is split: the even part's share
            follows e at this sample's corner, the odd part's share (x - e, its DC nonzero only for a wave that is not
            the same upside down, a pulse or a saw) at 10 Hz as before, so neither share is taken for the other's.
            Their sum carries on as the plain blocker's estimate when the glide ends at 10 Hz. */
        float estimate(float dcIn, float dcOut, float evenPrevious, float& oddEstimate, float c) const noexcept
        {
            const float evenEstimate = c * (dcIn - dcOut - oddEstimate) + (1.0f - c) * evenPrevious;
            oddEstimate = endCoefficient * oddEstimate + (1.0f - endCoefficient) * (dcIn - evenPrevious);
            return evenEstimate + oddEstimate;
        }

        static constexpr double startHz = 100.0, holdSeconds = 0.01, glideSeconds = 0.04, endHz = 10.0;
        double sampleRate = 96000.0, hz = endHz, ratio = 1.0;
        float endCoefficient = 0.9993f;
        int holdLeft = 0;
    };

    class CrusherProcessor final
    {
    public:
        enum Param : int { bits = 0, rate, mix, paramCount };

        static const ModuleDescriptor& descriptor()
        {
            static const ModuleDescriptor d {
                "Crusher", 1,
                {{ { "bits", "Bits", 1.0f,    16.0f,    8.0f,     Skew::linear,      Unit::generic, true },
                   { "rate", "Rate", 1000.0f, 48000.0f, 48000.0f, Skew::logarithmic, Unit::hertz,   true },
                   { "mix",  "Mix",  0.0f,    1.0f,     1.0f,     Skew::linear,      Unit::percent, true } }},
                paramCount };
            return d;
        }

        static std::size_t memoryFloats(double, int) { return 0; }

        void prepare(double newSampleRate, int, SlotMemory&) noexcept
        {
            sampleRate = std::max(1000.0, newSampleRate);
            reset();
        }

        void reset() noexcept
        {
            holdPhase = 1.0;
            heldLeft = heldRight = 0.0f;
        }

        void noteOn(const NoteContext&) noexcept {}

        void process(float* left, float* right, int numSamples, const SlotParams& params) noexcept
        {
            const float levels = std::exp2(juce::jlimit(1.0f, 16.0f, params.p[bits]));
            float step = 2.0f / levels;
            float inverseStep = 1.0f / step;
            const double holdStep = juce::jlimit(1000.0, sampleRate, static_cast<double>(params.p[rate])) / sampleRate;
            const bool holding = params.p[rate] < 47900.0f; // the top of the knob is no reduction
            // Bits and Mix move across the sub-block from the last one's (M1): held, a route stepped them at 3 kHz.
            const SubBlockRamp bitsRamp = valueRamp(params, bits, numSamples), mixRamp = valueRamp(params, mix, numSamples);
            const bool bitsMoving = bitsRamp.step != 0.0f;

            for (int i = 0; i < numSamples; ++i)
            {
                const float wet = juce::jlimit(0.0f, 1.0f, mixRamp.at(i));
                if (bitsMoving)
                {
                    step = 2.0f / std::exp2(juce::jlimit(1.0f, 16.0f, bitsRamp.at(i)));
                    inverseStep = 1.0f / step;
                }
                if (holding)
                {
                    holdPhase += holdStep;
                    if (holdPhase >= 1.0)
                    {
                        holdPhase -= std::floor(holdPhase);
                        heldLeft = left[i];
                        heldRight = right[i];
                    }
                }
                else
                {
                    heldLeft = left[i];
                    heldRight = right[i];
                }
                const float crushedLeft = std::round(heldLeft * inverseStep) * step;
                const float crushedRight = std::round(heldRight * inverseStep) * step;
                left[i] = wet >= 1.0f ? crushedLeft : left[i] + (crushedLeft - left[i]) * wet;
                right[i] = wet >= 1.0f ? crushedRight : right[i] + (crushedRight - right[i]) * wet;
            }
        }

    private:
        double sampleRate = 96000.0;
        double holdPhase = 1.0;
        float heldLeft = 0.0f, heldRight = 0.0f;
    };

    class FolderProcessor final
    {
    public:
        enum Param : int { drive = 0, symmetry, mix, paramCount };

        static const ModuleDescriptor& descriptor()
        {
            static const ModuleDescriptor d {
                "Folder", 1,
                {{ { "drive", "Drive",    0.0f,  30.0f, 6.0f, Skew::linear, Unit::decibels, true },
                   { "sym",   "Symmetry", -1.0f, 1.0f,  0.0f, Skew::linear, Unit::generic,  true },
                   { "mix",   "Mix",      0.0f,  1.0f,  1.0f, Skew::linear, Unit::percent,  true } }},
                paramCount };
            return d;
        }

        static std::size_t memoryFloats(double, int) { return 0; }

        void prepare(double newSampleRate, int, SlotMemory&) noexcept
        {
            sampleRate = std::max(1000.0, newSampleRate);
            settle.prepare(sampleRate); // the blocker: 10 Hz, 15.9 ms; a running mean at a fresh note with Symmetry
            reset();
        }

        void reset() noexcept
        {
            left = {};
            right = {};
            primed = false;
            settle.stop();
        }

        void noteOn(const NoteContext&) noexcept {}

        void process(float* leftSamples, float* rightSamples, int numSamples, const SlotParams& params) noexcept
        {
            const float targetGain = std::pow(10.0f, juce::jlimit(0.0f, 30.0f, params.p[drive]) * 0.05f);
            const float targetBias = juce::jlimit(-1.0f, 1.0f, params.p[symmetry]);
            const SubBlockRamp mixRamp = valueRamp(params, mix, numSamples); // Mix across the sub-block (M1)
            if (! primed)
            {
                gain = targetGain;
                bias = targetBias;
                // With Symmetry the folded wave carries DC from its first sample, and how much depends on the drive and
                // the wave: the bias's own fold at a low drive, near none at a high one. So over a fresh note's first
                // startMeanSeconds the blocker takes out a running mean of the fold's even part, each sample weighted by
                // the cube of its age so the start counts least, then carries on from it as the plain 10 Hz blocker
                // (TODO 49: primed on the bias's fold, a hard-driven Folder began with a pulse up to 14 times a
                // perfect start's). At Symmetry 0 the fold is odd and leaves no DC: the plain blocker, as before.
                for (auto* c : { &left, &right })
                {
                    c->previousU = bias;
                    c->dcIn = 0.0f;
                    c->dcOut = 0.0f;
                    c->oddEstimate = 0.0f;
                    c->evenSum = 0.0;
                    c->weightSum = 0.0;
                }
                meanAge = 0;
                meanLength = bias != 0.0f ? static_cast<int>(startMeanSeconds * sampleRate) : 0;
                primed = true;
            }
            const float inverse = 1.0f / static_cast<float>(std::max(1, rampLength(params, numSamples)));
            const float gainStep = (targetGain - gain) * inverse;
            const float biasStep = (targetBias - bias) * inverse;

            for (int i = 0; i < numSamples; ++i)
            {
                gain += gainStep;
                bias += biasStep;
                const float wet = juce::jlimit(0.0f, 1.0f, mixRamp.at(i));
                const double weight = meanAge < meanLength ? cube(static_cast<double>(meanAge + 1)) : 0.0;
                leftSamples[i] = foldChannel(left, leftSamples[i], wet, weight);
                rightSamples[i] = foldChannel(right, rightSamples[i], wet, weight);
                if (meanAge < meanLength)
                    ++meanAge;
            }
        }

        /** The folding curve, and its antiderivative. */
        static double fold(double u) noexcept { return std::sin(kHalfPi * u); }
        static double foldIntegral(double u) noexcept { return -std::cos(kHalfPi * u) / kHalfPi; }

    private:
        static constexpr double kHalfPi = 1.57079632679489661923;

        static constexpr double startMeanSeconds = 0.02; // the running mean's length at a fresh note (TODO 49)
        static constexpr double cube(double v) noexcept { return v * v * v; }

        struct Channel
        {
            double previousU = 0.0;
            float previousDry = 0.0f;
            float dcIn = 0.0f, dcOut = 0.0f, oddEstimate = 0.0f;
            double evenSum = 0.0, weightSum = 0.0; // the running mean of the even part at a fresh note
        };

        /** `weight` above 0: this sample is in the fresh note's running mean, with that weight. */
        float foldChannel(Channel& c, float x, float wet, double weight) noexcept
        {
            const double u = static_cast<double>(gain) * x + bias;
            const double du = u - c.previousU;
            const double middle = 0.5 * (u + c.previousU);
            const double y = std::abs(du) > 1.0e-5 ? (foldIntegral(u) - foldIntegral(c.previousU)) / du : fold(middle);
            c.previousU = u;

            // The averaged fold sits half a sample late; so does the dry signal it is mixed with.
            const float dry = 0.5f * (x + c.previousDry);
            c.previousDry = x;

            const float folded = static_cast<float>(y);
            const float blocker = settle.endCoefficient;
            float blocked;
            if (weight > 0.0)
            {
                // The input mirrored is 2 bias - u: the even part of the fold, about the input's zero. Its DC is the
                // weighted mean; the odd part's (a pulse's or a saw's) follows at 10 Hz as the plain blocker would.
                const double even = 0.5 * (fold(middle) + fold(2.0 * bias - middle));
                c.evenSum += weight * even;
                c.weightSum += weight;
                c.oddEstimate = blocker * c.oddEstimate + (1.0f - blocker) * static_cast<float>(y - even);
                blocked = folded - (static_cast<float>(c.evenSum / c.weightSum) + c.oddEstimate);
            }
            else
                blocked = folded - c.dcIn + blocker * c.dcOut;
            c.dcIn = folded;
            c.dcOut = blocked;
            return dry + (blocked - dry) * wet;
        }

        NoteStartSettle settle; // only its 10 Hz coefficient: the Folder's start is the running mean

        double sampleRate = 96000.0;
        float gain = 1.0f, bias = 0.0f;
        bool primed = false;
        int meanAge = 0, meanLength = 0; // samples into the fresh note's running mean, and its length
        Channel left, right;
    };

    /**
        Per-voice drive: Drive (0 to 36 dB) into one of three curves, each with first-order
        antiderivative anti-aliasing: Soft (tanh, odd harmonics), Hard (a clipper, buzzier) and
        Tube (tanh with a bias, so it adds even harmonics, its offset removed). As on the ladder's
        drive, 0 dB is nearly clean and the curve is peak-normalised: a full-scale input leaves at
        full scale, so turning Drive up thickens the sound more than it raises it. Tone is a one-pole low-pass
        after the curve, from fully open down to 1 kHz. Mix blends with the half-sample-delayed
        clean signal. Per voice, so chords do not intermodulate the way a drive on the mix does.
    */
    class DriveProcessor final
    {
    public:
        enum Param : int { drive = 0, curve, tone, mix, paramCount };
        enum class Curve : int { soft = 0, hard, tube };
        static constexpr double tubeBias = 0.35;
        static constexpr double kHeadroom = 0.25;

        static const ModuleDescriptor& descriptor()
        {
            static const ModuleDescriptor d {
                "Drive", 1,
                {{ { "drive", "Drive", 0.0f, 36.0f, 12.0f, Skew::linear, Unit::decibels, true },
                   { "curve", "Curve", 0.0f, 2.0f,  0.0f,  Skew::linear, Unit::choice,   false, "Soft|Hard|Tube" },
                   { "tone",  "Tone",  0.0f, 1.0f,  1.0f,  Skew::linear, Unit::percent,  true },
                   { "mix",   "Mix",   0.0f, 1.0f,  1.0f,  Skew::linear, Unit::percent,  true } }},
                paramCount };
            return d;
        }

        static std::size_t memoryFloats(double, int) { return 0; }

        void prepare(double newSampleRate, int, SlotMemory&) noexcept
        {
            sampleRate = std::max(1000.0, newSampleRate);
            settle.prepare(sampleRate); // the Tube's blocker: 10 Hz, 15.9 ms, faster at a fresh note
            toneFadeStep = static_cast<float>(1.0 / (0.002 * sampleRate));
            reset();
        }

        void reset() noexcept
        {
            left = {};
            right = {};
            primed = false;
            settle.start(); // a fresh note: the Tube's blocker settles fast, then leaves the low end alone
        }

        void noteOn(const NoteContext&) noexcept {}

        /** The curve and its antiderivative, at a pre-gained input. */
        static double shape(Curve c, double u) noexcept
        {
            switch (c)
            {
                case Curve::soft: return std::tanh(u);
                case Curve::hard: return juce::jlimit(-1.0, 1.0, u);
                case Curve::tube: return std::tanh(u + tubeBias) - std::tanh(tubeBias);
            }
            return u;
        }

        static double shapeIntegral(Curve c, double u) noexcept
        {
            switch (c)
            {
                case Curve::soft: return logCosh(u);
                case Curve::hard: return std::abs(u) <= 1.0 ? 0.5 * u * u : std::abs(u) - 0.5;
                case Curve::tube: return logCosh(u + tubeBias) - u * std::tanh(tubeBias);
            }
            return 0.5 * u * u;
        }

        void process(float* leftSamples, float* rightSamples, int numSamples, const SlotParams& params) noexcept
        {
            const auto c = static_cast<Curve>(juce::jlimit(0, 2, static_cast<int>(std::lround(params.p[curve]))));
            // As on the ladder: at 0 dB a full-scale input bends by a few percent at most.
            const double targetGain = kHeadroom * std::pow(10.0, juce::jlimit(0.0, 36.0, static_cast<double>(params.p[drive])) / 20.0);
            const float toneAmount = juce::jlimit(0.0f, 1.0f, params.p[tone]);
            const bool toneOn = toneAmount < 0.999f;
            const auto coefficientOf = [this](float amount)
            {
                const double hz = std::min(0.45 * sampleRate, 1000.0 * std::pow(20.0, static_cast<double>(amount)));
                const float g = static_cast<float>(std::tan(juce::MathConstants<double>::pi * hz / sampleRate));
                return g / (1.0f + g);
            };
            const float toneCoefficient = coefficientOf(toneAmount);
            // Tone and Mix move across the sub-block from the last one's (M1): held, a route stepped them at 3 kHz.
            const SubBlockRamp toneRamp = valueRamp(params, tone, numSamples), mixRamp = valueRamp(params, mix, numSamples);
            const bool toneMoving = toneRamp.step != 0.0f;

            if (! primed)
            {
                gain = targetGain;
                toneShare = toneOn ? 1.0f : 0.0f;
                primed = true;
            }
            const double gainStep = (targetGain - gain) / static_cast<double>(std::max(1, rampLength(params, numSamples)));
            const float toneTarget = toneOn ? 1.0f : 0.0f;

            // The larger of the two peaks: the tube's bias saturates its negative side harder. It changes only while
            // the gain moves, so a steady gain works it out once (the same value, decision D138).
            auto normaliseFor = [c](double at) { return 1.0 / std::max(1.0e-6, std::max(std::abs(shape(c, at)), std::abs(shape(c, -at)))); };
            const double steadyNormalise = gainStep == 0.0 ? normaliseFor(gain) : 0.0;
            for (int i = 0; i < numSamples; ++i)
            {
                gain += gainStep;
                const double normalise = gainStep == 0.0 ? steadyNormalise : normaliseFor(gain);
                // The Tube's DC follows its level, so no start value can settle its blocker: at a fresh note it
                // settles fast on the curve's even part (NoteStartSettle).
                const bool settling = settle.settling();
                const float blocker = settle.next();
                // Tone passes the signal by at its top: the low-pass fades out and in over 2 ms there (audit L5).
                if (toneShare != toneTarget)
                    toneShare = toneTarget > toneShare ? std::min(toneTarget, toneShare + toneFadeStep) : std::max(toneTarget, toneShare - toneFadeStep);
                const float wet = juce::jlimit(0.0f, 1.0f, mixRamp.at(i));
                const float coefficient = toneMoving ? coefficientOf(juce::jlimit(0.0f, 1.0f, toneRamp.at(i))) : toneCoefficient;
                leftSamples[i] = driveChannel(left, leftSamples[i], c, normalise, wet, toneShare, coefficient, blocker, settling);
                rightSamples[i] = driveChannel(right, rightSamples[i], c, normalise, wet, toneShare, coefficient, blocker, settling);
            }
        }

    private:
        struct Channel
        {
            double previousU = 0.0;
            double previousIntegral = 0.0; // the curve's antiderivative at previousU, kept from the last sample
            int integralCurve = -1;        // the curve it was taken on; -1: none yet
            float previousDry = 0.0f;
            float dcIn = 0.0f, dcOut = 0.0f, tone = 0.0f, evenPrevious = 0.0f, oddEstimate = 0.0f;
        };

        static double logCosh(double u) noexcept
        {
            const double a = std::abs(u);
            return a + std::log1p(std::exp(-2.0 * a)) - 0.69314718055994530942;
        }

        float driveChannel(Channel& ch, float x, Curve c, double normalise, float wet, float share, float toneCoefficient, float blocker, bool settling) noexcept
        {
            const double u = gain * static_cast<double>(x);
            const double middle = 0.5 * (u + ch.previousU);
            const double du = u - ch.previousU;
            double y;
            if (std::abs(du) > 1.0e-5)
            {
                // The antiderivative at the previous input was taken one sample ago: kept, not worked out again.
                const double integral = shapeIntegral(c, u);
                const double previous = ch.integralCurve == static_cast<int>(c) ? ch.previousIntegral : shapeIntegral(c, ch.previousU);
                y = (integral - previous) / du;
                ch.previousIntegral = integral;
                ch.integralCurve = static_cast<int>(c);
            }
            else
            {
                y = shape(c, middle);
                ch.integralCurve = -1; // the antiderivative at u was not taken
            }
            ch.previousU = u;
            const float dry = 0.5f * (x + ch.previousDry);
            ch.previousDry = x;

            float out = static_cast<float>(y * normalise);
            if (c == Curve::tube)
            {
                float blocked;
                if (settling)
                {
                    blocked = out - settle.estimate(ch.dcIn, ch.dcOut, ch.evenPrevious, ch.oddEstimate, blocker);
                    ch.evenPrevious = static_cast<float>(0.5 * (shape(c, middle) + shape(c, -middle)) * normalise);
                }
                else
                    blocked = out - ch.dcIn + blocker * ch.dcOut;
                ch.dcIn = out;
                ch.dcOut = blocked;
                out = blocked;
            }
            if (share > 0.0f)
            {
                const float v = (out - ch.tone) * toneCoefficient;
                const float low = v + ch.tone;
                ch.tone = low + v;
                out = share >= 1.0f ? low : out + (low - out) * share;
            }
            else
                ch.tone = out; // passed by, the low-pass follows as a settled one would, to come back without a step
            return dry + (out - dry) * wet;
        }

        double sampleRate = 96000.0;
        NoteStartSettle settle;
        float toneShare = 1.0f, toneFadeStep = 0.005f; // how much of Tone's low-pass is heard; it fades at the top
        double gain = 1.0;
        bool primed = false;
        Channel left, right;
    };

    static_assert(Module<CrusherProcessor>);
    static_assert(Module<FolderProcessor>);
    static_assert(Module<DriveProcessor>);
}
