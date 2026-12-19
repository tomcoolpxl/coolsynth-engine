#pragma once

#include <vector>

#include <juce_dsp/juce_dsp.h>

namespace coolsynth::synth
{
    /**
     * Polyphase IIR half-band filters for 2x oversampling, one channel each.
     *
     * Two parallel chains of first-order all-pass sections, fed with the even
     * and odd samples, sum to an elliptic half-band low-pass. The all-pass
     * coefficients come from an elliptic design (Valenzuela/Constantinides),
     * computed once at first use; JUCE's FilterDesign is used only for that
     * arithmetic. Group delay is a few samples at the lower rate and the phase
     * is not linear, neither of which is audible on a synth voice.
     */
    namespace halfband2x
    {
        /** Stop band about -96 dB with a transition band of 6 % of the lower rate. */
        inline constexpr float kTransitionWidth = 0.06f;
        inline constexpr float kStopbandDb = -96.0f;

        struct Design
        {
            std::vector<float> directPath;   // the D(z^2) chain
            std::vector<float> delayedPath;  // the E(z^2) chain that sits behind the unit delay
        };

        /** The outer stage of 4x (CoolSynth 0.27.0's High quality): between 4x and 2x the band to keep ends where the
            inner stage's stop band begins, so the transition can be wide and the filter short. With 0.2 it passes to
            0.15 of the higher rate (28.8 kHz at 192) and stops from 0.35 (67.2 kHz), whose fold lands at 28.8 kHz, inside
            the inner stage's stop band. JUCE's own Oversampling also widens its outer stages (juce_Oversampling.cpp). */
        inline constexpr float kWideTransitionWidth = 0.2f;

        inline Design makeDesign(float transitionWidth, float stopbandDb)
        {
            const auto structure = juce::dsp::FilterDesign<float>::designIIRLowpassHalfBandPolyphaseAllpassMethod(
                transitionWidth, stopbandDb);

            Design d;
            for (int i = 0; i < structure.directPath.size(); ++i)
                d.directPath.push_back(structure.directPath.getObjectPointer(i)->coefficients[0]);

            // Entry 0 of the delayed path is the unit delay itself, realised here by the
            // sample pairing in the decimator and the output ordering in the upsampler.
            for (int i = 1; i < structure.delayedPath.size(); ++i)
                d.delayedPath.push_back(structure.delayedPath.getObjectPointer(i)->coefficients[0]);
            return d;
        }

        inline const Design& design()
        {
            static const Design cached = makeDesign(kTransitionWidth, kStopbandDb);
            return cached;
        }

        /** The outer stage's design, the same stop band (kWideTransitionWidth). */
        inline const Design& wideDesign()
        {
            static const Design cached = makeDesign(kWideTransitionWidth, kStopbandDb);
            return cached;
        }

        /** Chain of first-order all-pass sections: y = a * x + v; v = x - a * y. */
        class Branch
        {
        public:
            explicit Branch(const std::vector<float>& coefficients) : alphas(coefficients), states(coefficients.size(), 0.0f) {}

            float process(float input) noexcept
            {
                float x = input;
                for (size_t i = 0; i < alphas.size(); ++i)
                {
                    const float output = alphas[i] * x + states[i];
                    states[i] = x - alphas[i] * output;
                    x = output;
                }
                return x;
            }

            void reset() noexcept
            {
                for (auto& s : states)
                    s = 0.0f;
            }

        private:
            std::vector<float> alphas;
            std::vector<float> states;
        };
    }

    /** Takes pairs of samples at 2x and returns one sample at 1x. */
    class HalfBandDecimator2x final
    {
    public:
        HalfBandDecimator2x() : HalfBandDecimator2x(halfband2x::design()) {}
        explicit HalfBandDecimator2x(const halfband2x::Design& d)
            : directBranch(d.directPath),
              delayedBranch(d.delayedPath)
        {
        }

        void reset() noexcept
        {
            directBranch.reset();
            delayedBranch.reset();
        }

        /**
         * `first` is the earlier of the two input samples, `second` the later one.
         * The half-band is H(z) = D(z^2) + z^-1 E(z^2): at the output instant the direct
         * path D sees the later sample and the delayed path E the one before it.
         */
        float process(float first, float second) noexcept
        {
            return 0.5f * (directBranch.process(second) + delayedBranch.process(first));
        }

        /** Decimates `numOutputSamples * 2` input samples into `numOutputSamples` outputs. In place is allowed. */
        void processBlock(const float* input, float* output, int numOutputSamples) noexcept
        {
            for (int i = 0; i < numOutputSamples; ++i)
                output[i] = process(input[2 * i], input[2 * i + 1]);
        }

    private:
        halfband2x::Branch directBranch;
        halfband2x::Branch delayedBranch;
    };

    /** Takes one sample at 1x and returns two samples at 2x. */
    class HalfBandUpsampler2x final
    {
    public:
        HalfBandUpsampler2x() : HalfBandUpsampler2x(halfband2x::design()) {}
        explicit HalfBandUpsampler2x(const halfband2x::Design& d)
            : directBranch(d.directPath),
              delayedBranch(d.delayedPath)
        {
        }

        void reset() noexcept
        {
            directBranch.reset();
            delayedBranch.reset();
        }

        void process(float input, float& first, float& second) noexcept
        {
            first = directBranch.process(input);
            second = delayedBranch.process(input);
        }

    private:
        halfband2x::Branch directBranch;
        halfband2x::Branch delayedBranch;
    };

    /** 4x to 1x (CoolSynth 0.27.0, High quality): the wide stage from 4x to 2x, then the 2x stage above. */
    class HalfBandDecimator4x final
    {
    public:
        HalfBandDecimator4x() : outer(halfband2x::wideDesign()) {}

        void reset() noexcept
        {
            outer.reset();
            inner.reset();
        }

        /** Four input samples at 4x, the earliest first; one output at 1x. */
        float process(const float* four) noexcept
        {
            const float first = outer.process(four[0], four[1]);
            const float second = outer.process(four[2], four[3]);
            return inner.process(first, second);
        }

        /** Decimates `numOutputSamples * 4` input samples into `numOutputSamples` outputs. In place is allowed. */
        void processBlock(const float* input, float* output, int numOutputSamples) noexcept
        {
            for (int i = 0; i < numOutputSamples; ++i)
                output[i] = process(input + 4 * i);
        }

    private:
        HalfBandDecimator2x outer, inner;
    };

    /** 1x to 4x: the 2x stage, then the wide stage. */
    class HalfBandUpsampler4x final
    {
    public:
        HalfBandUpsampler4x() : outer(halfband2x::wideDesign()) {}

        void reset() noexcept
        {
            inner.reset();
            outer.reset();
        }

        void process(float input, float* four) noexcept
        {
            float first = 0.0f, second = 0.0f;
            inner.process(input, first, second);
            outer.process(first, four[0], four[1]);
            outer.process(second, four[2], four[3]);
        }

    private:
        HalfBandUpsampler2x inner, outer;
    };
}
