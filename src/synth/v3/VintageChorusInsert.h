#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>
#include <vector>

#include <juce_audio_basics/juce_audio_basics.h>

#include "synth/BlockRamp.h"

/*
    V3 Vintage Chorus, a chorus of the Juno's kind (decisions D609, D610, D612): an approximation in general terms, not a model of the
    bucket-brigade chips. Today's Chorus (StereoChorus.h) stays as it is; this is a type of its own.

    Each side's sound goes into a delay line of its own. One slow triangle wave moves the two delay times in opposite
    directions around 3.5 ms, so while one side's copy is pitched up the other's is pitched down, and each copy is
    mixed with the dry sound of its side: the moving comb of each side is the swirl, the two sides moving apart are
    the width. The classic Juno settings are about 0.5 Hz with a swing of +-0.5 ms (its mode I) and about 0.86 Hz
    with +-1.1 ms (mode II); here Depth 1 swings +-2.5 ms, so mode I sits at Depth 0.2 and mode II near 0.44.

    The bass is left alone: what the chorus adds or takes away, the delayed sound minus the dry one, passes a
    4th-order Butterworth high-pass at Low Cut (two TPT state-variable stages) before it is added to the dry sound.
    Below Low Cut the dry sound comes out as it went in at any Mix, so nothing there is notched (D608: the old
    Chorus's fixed 5 ms comb cancelled the Hoover's sub); an octave under Low Cut the chorus's part is 24 dB down.

    Mix: 0 dry, 0.5 equal parts of dry and delayed (the Juno's balance and the deepest swirl), 1 the delayed copies
    alone above Low Cut. Width: 0 both sides carry the middle of the two copies (mono), 1 each side its own copy,
    the Juno's full spread.

    The reads are 4-point Hermite ones; Depth, Mix, Width and Low Cut move across each block from the last block's
    values (BlockRamp, as the other effects, audit C15), Low Cut in octaves, its filter recomputed every 16 samples
    while it moves; Rate moves the wave's speed, never its phase, so neither steps. The lines are allocated in
    prepare, sized for the longest delay at that rate; nothing is allocated while it plays. Same input, same output:
    the wave starts at the centre after prepare or clear.
*/
namespace coolsynth::synth::v3
{
    class VintageChorusInsert final
    {
    public:
        struct Settings
        {
            float rateHz = 0.5f;      // 0.1 .. 10
            float depth = 0.5f;       // 0..1: the swing, up to +-maxSwingMs around centreMs
            float mix = 0.5f;         // 0 dry, 0.5 equal parts, 1 the delayed copies alone (above Low Cut)
            float width = 1.0f;       // 0 mono .. 1 each side its own copy
            float lowCutHz = 200.0f;  // 20 .. 1000: below it the sound passes dry
        };

        static constexpr double centreMs = 3.5;
        static constexpr double maxSwingMs = 2.5;
        static constexpr double shortestMs = centreMs - maxSwingMs; // 1.0
        static constexpr double longestMs = centreMs + maxSwingMs;  // 6.0
        static constexpr float minRateHz = 0.1f, maxRateHz = 10.0f;
        static constexpr float minLowCutHz = 20.0f, maxLowCutHz = 1000.0f;
        /** While Low Cut moves its filter is recomputed this often, in samples. */
        static constexpr int lowCutInterval = 16;

        /** The delay of the first line, in ms, at a Depth and a point of the wave (-1..1); the second's is the mirror. */
        [[nodiscard]] static double delayMs(float depth, double wave) noexcept
        {
            return centreMs + maxSwingMs * static_cast<double>(std::clamp(depth, 0.0f, 1.0f)) * std::clamp(wave, -1.0, 1.0);
        }

        void prepare(double newSampleRate)
        {
            sampleRate = std::max(8000.0, newSampleRate);
            length = static_cast<int>(std::ceil(longestMs * 0.001 * sampleRate)) + 8;
            for (auto& line : lines)
                line.assign(static_cast<std::size_t>(length), 0.0f);
            appliedLowCut = -1.0f; // the filter is set again at the first block
            clear();
        }

        /** Silence: the lines and filters empty, the wave back at its start. */
        void clear() noexcept
        {
            for (auto& line : lines)
                std::fill(line.begin(), line.end(), 0.0f);
            write = 0;
            phase = startPhase;
            for (auto& channel : highPass)
                for (auto& stage : channel)
                    stage = {};
            depthRamp.reset();
            mixRamp.reset();
            widthRamp.reset();
            lowCutRamp.reset();
            forgetDelayRange();
        }

        void process(juce::AudioBuffer<float>& stereo, const Settings& settings) noexcept
        {
            const int numSamples = stereo.getNumSamples();
            if (lines[0].empty() || stereo.getNumChannels() < 2 || numSamples <= 0)
                return;

            const double step = static_cast<double>(std::clamp(settings.rateHz, minRateHz, maxRateHz)) / sampleRate;
            depthRamp.begin(std::clamp(settings.depth, 0.0f, 1.0f), numSamples);
            mixRamp.begin(std::clamp(settings.mix, 0.0f, 1.0f), numSamples);
            widthRamp.begin(std::clamp(settings.width, 0.0f, 1.0f), numSamples);
            lowCutRamp.begin(std::log2(std::clamp(settings.lowCutHz, minLowCutHz, maxLowCutHz)), numSamples);

            const double samplesPerMs = 0.001 * sampleRate;
            const double centre = centreMs * samplesPerMs;
            const double fullSwing = maxSwingMs * samplesPerMs;
            auto* left = stereo.getWritePointer(0);
            auto* right = stereo.getWritePointer(1);
            auto& lineA = lines[0];
            auto& lineB = lines[1];

            for (int i = 0; i < numSamples; ++i)
            {
                if (i % lowCutInterval == 0)
                {
                    const float octaves = lowCutRamp.at(i);
                    if (octaves != appliedLowCut)
                        setLowCut(octaves);
                }

                const float dryLeft = left[i], dryRight = right[i];
                lineA[static_cast<std::size_t>(write)] = dryLeft;
                lineB[static_cast<std::size_t>(write)] = dryRight;

                phase += step;
                if (phase >= 1.0)
                    phase -= 1.0;
                const double wave = phase < 0.5 ? 4.0 * phase - 1.0 : 3.0 - 4.0 * phase; // triangle, -1..1
                const double swing = fullSwing * static_cast<double>(depthRamp.at(i)) * wave;
                const double delayA = centre + swing, delayB = centre - swing;
                shortestUsed = std::min(shortestUsed, std::min(delayA, delayB));
                longestUsed = std::max(longestUsed, std::max(delayA, delayB));
                const float a = read(lineA, delayA);
                const float b = read(lineB, delayB);
                write = write + 1 < length ? write + 1 : 0;

                const float mid = 0.5f * (a + b), side = 0.5f * (a - b) * widthRamp.at(i);
                const float mix = mixRamp.at(i);
                left[i] = dryLeft + mix * filter(0, mid + side - dryLeft);
                right[i] = dryRight + mix * filter(1, mid - side - dryRight);
            }
        }

        /** The shortest and longest delay either line used since the last clear (or the last forget), in ms. */
        [[nodiscard]] std::pair<double, double> delayRangeMs() const noexcept
        {
            const double samplesPerMs = 0.001 * sampleRate;
            return { shortestUsed / samplesPerMs, longestUsed / samplesPerMs };
        }
        void forgetDelayRange() noexcept
        {
            shortestUsed = 1.0e30;
            longestUsed = -1.0e30;
        }

    private:
        static constexpr double startPhase = 0.25; // the triangle's zero crossing: both lines start at the centre
        // A 4th-order Butterworth high-pass as two 2-pole stages: 1 / Q of each.
        static constexpr std::array<double, 2> stageDamping { 1.0 / 0.54119610014619698, 1.0 / 1.3065629648763766 };

        /** One TPT state-variable stage (Zavalishin, "The Art of VA Filter Design", 2012), its high-pass output. */
        struct Stage
        {
            double ic1 = 0.0, ic2 = 0.0;
        };
        struct Coefficients
        {
            double k = 1.0, a1 = 1.0, a2 = 0.0, a3 = 0.0;
        };

        void setLowCut(float octaves) noexcept
        {
            appliedLowCut = octaves;
            const double hz = std::min(std::exp2(static_cast<double>(octaves)), 0.45 * sampleRate);
            const double g = std::tan(juce::MathConstants<double>::pi * hz / sampleRate);
            for (std::size_t s = 0; s < coefficients.size(); ++s)
            {
                auto& c = coefficients[s];
                c.k = stageDamping[s];
                c.a1 = 1.0 / (1.0 + g * (g + c.k));
                c.a2 = g * c.a1;
                c.a3 = g * c.a2;
            }
        }

        float filter(int channel, float in) noexcept
        {
            double x = static_cast<double>(in);
            auto& stages = highPass[static_cast<std::size_t>(channel)];
            for (std::size_t s = 0; s < stages.size(); ++s)
            {
                const auto& c = coefficients[s];
                auto& st = stages[s];
                const double v3 = x - st.ic2;
                const double v1 = c.a1 * st.ic1 + c.a2 * v3;
                const double v2 = st.ic2 + c.a2 * st.ic1 + c.a3 * v3;
                st.ic1 = 2.0 * v1 - st.ic1;
                st.ic2 = 2.0 * v2 - st.ic2;
                if (std::abs(st.ic1) < 1.0e-20)
                    st.ic1 = 0.0;
                if (std::abs(st.ic2) < 1.0e-20)
                    st.ic2 = 0.0;
                x = x - c.k * v1 - v2;
            }
            return static_cast<float>(x);
        }

        /** The line's content `delaySamples` before the newest sample (written this sample), 4-point Hermite. */
        [[nodiscard]] float read(const std::vector<float>& line, double delaySamples) const noexcept
        {
            const double position = static_cast<double>(write) - std::clamp(delaySamples, 2.0, static_cast<double>(length - 4));
            const double whole = std::floor(position);
            const float t = static_cast<float>(position - whole);
            const int base = static_cast<int>(whole);
            auto at = [&](int index)
            {
                index %= length;
                if (index < 0)
                    index += length;
                return line[static_cast<std::size_t>(index)];
            };
            const float xm1 = at(base - 1), x0 = at(base), x1 = at(base + 1), x2 = at(base + 2);
            const float c1 = 0.5f * (x1 - xm1);
            const float c2 = xm1 - 2.5f * x0 + 2.0f * x1 - 0.5f * x2;
            const float c3 = 0.5f * (x2 - xm1) + 1.5f * (x0 - x1);
            return ((c3 * t + c2) * t + c1) * t + x0;
        }

        double sampleRate = 48000.0;
        int length = 0;
        int write = 0;
        double phase = startPhase;
        std::array<std::vector<float>, 2> lines;
        std::array<std::array<Stage, 2>, 2> highPass {};   // by channel, by stage
        std::array<Coefficients, 2> coefficients {};       // by stage, shared by both channels
        float appliedLowCut = -1.0f;                       // log2 of the Low Cut the coefficients were made for
        coolsynth::synth::BlockRamp depthRamp, mixRamp, widthRamp, lowCutRamp;
        double shortestUsed = 1.0e30, longestUsed = -1.0e30; // in samples
    };
}
