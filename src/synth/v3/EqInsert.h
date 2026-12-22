#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>

#include <juce_audio_basics/juce_audio_basics.h>

#include "synth/BlockRamp.h"

/*
    CoolSynth 0.35.0: the EQ effect, four bands in a row, each a type (Low cut, Low shelf, Bell, Notch, High shelf, High
    cut), a frequency, a gain and a width (Q), then Output. RBJ's Audio EQ Cookbook biquads in transposed direct form II,
    worked out in double and kept in float, as the three-gain EQ before it (ModernFx.h's MasterEq): a shelf at Q 1/sqrt(2)
    is that EQ's slope-1 shelf, so an older sound's Low, Tilt and High become bands 1 to 4 and play as before
    (oldEqAsBands below; the Tilt was a low and a high shelf at 1 kHz, half the tilt each way).

    Smoothing, so moving a band never clicks: a frequency, gain or width moves across the block from the last block's
    (BlockRamp, the frequency and width on their logarithms), the band worked out again each sample while it moves; a
    band at 0 dB that does not move (a shelf or a bell) is a plain wire. A band's type changed crossfades the old filter
    into the new over 10 ms. Output moves across the block in dB.
*/
namespace coolsynth::synth::v3
{
    class EqInsert final
    {
    public:
        static constexpr int bandCount = 4;
        enum BandType : int { lowCut = 0, lowShelf, bell, notch, highShelf, highCut };
        static constexpr int typeCount = 6;
        static constexpr const char* typeNames = "Low cut|Low shelf|Bell|Notch|High shelf|High cut";
        static constexpr float minHz = 20.0f, maxHz = 20000.0f, mostGainDb = 18.0f, minQ = 0.1f, maxQ = 18.0f;
        static constexpr float shelfQ = 0.70710678f; // RBJ's shelf slope 1
        static constexpr double typeFadeSeconds = 0.01;

        struct Band
        {
            int type = bell;
            float hz = 1000.0f;
            float gainDb = 0.0f;
            float q = shelfQ;
            bool operator==(const Band&) const = default;
        };

        struct Settings
        {
            std::array<Band, bandCount> bands {};
            float outputDb = 0.0f;
            bool operator==(const Settings&) const = default;
        };

        struct Coefficients
        {
            float b0 = 1.0f, b1 = 0.0f, b2 = 0.0f, a1 = 0.0f, a2 = 0.0f;
            bool operator==(const Coefficients&) const = default;
        };

        /** Whether a type has a gain (the cuts and the notch do not). */
        [[nodiscard]] static constexpr bool hasGain(int type) noexcept { return type == lowShelf || type == bell || type == highShelf; }

        /** One band's biquad (RBJ's cookbook). `moving`: a gain near 0 dB keeps its filter instead of a wire (as the old
            EQ's shelves did while moving, so the stage never jumps for one sample). */
        [[nodiscard]] static Coefficients design(int type, double hz, double gainDb, double q, double sampleRate, bool moving = false) noexcept
        {
            Coefficients c;
            if (hasGain(type) && ! moving && std::abs(gainDb) < 1.0e-3)
                return c;
            const double a = std::pow(10.0, gainDb / 40.0);
            const double w0 = 2.0 * juce::MathConstants<double>::pi * std::clamp(hz, 10.0, 0.45 * sampleRate) / sampleRate;
            const double cw = std::cos(w0), sw = std::sin(w0);
            const double alpha = sw / (2.0 * std::clamp(q, 0.05, 40.0));
            double b0 = 1, b1 = 0, b2 = 0, a0 = 1, a1 = 0, a2 = 0;
            switch (type)
            {
                case lowCut:
                    b0 = (1 + cw) / 2; b1 = -(1 + cw); b2 = (1 + cw) / 2;
                    a0 = 1 + alpha; a1 = -2 * cw; a2 = 1 - alpha;
                    break;
                case highCut:
                    b0 = (1 - cw) / 2; b1 = 1 - cw; b2 = (1 - cw) / 2;
                    a0 = 1 + alpha; a1 = -2 * cw; a2 = 1 - alpha;
                    break;
                case notch:
                    b0 = 1; b1 = -2 * cw; b2 = 1;
                    a0 = 1 + alpha; a1 = -2 * cw; a2 = 1 - alpha;
                    break;
                case lowShelf:
                {
                    const double sq = 2.0 * std::sqrt(a) * alpha;
                    b0 = a * ((a + 1) - (a - 1) * cw + sq);
                    b1 = 2 * a * ((a - 1) - (a + 1) * cw);
                    b2 = a * ((a + 1) - (a - 1) * cw - sq);
                    a0 = (a + 1) + (a - 1) * cw + sq;
                    a1 = -2 * ((a - 1) + (a + 1) * cw);
                    a2 = (a + 1) + (a - 1) * cw - sq;
                    break;
                }
                case highShelf:
                {
                    const double sq = 2.0 * std::sqrt(a) * alpha;
                    b0 = a * ((a + 1) + (a - 1) * cw + sq);
                    b1 = -2 * a * ((a - 1) + (a + 1) * cw);
                    b2 = a * ((a + 1) + (a - 1) * cw - sq);
                    a0 = (a + 1) - (a - 1) * cw + sq;
                    a1 = 2 * ((a - 1) - (a + 1) * cw);
                    a2 = (a + 1) - (a - 1) * cw - sq;
                    break;
                }
                default: // bell
                    b0 = 1 + alpha * a; b1 = -2 * cw; b2 = 1 - alpha * a;
                    a0 = 1 + alpha / a; a1 = -2 * cw; a2 = 1 - alpha / a;
                    break;
            }
            c.b0 = static_cast<float>(b0 / a0);
            c.b1 = static_cast<float>(b1 / a0);
            c.b2 = static_cast<float>(b2 / a0);
            c.a1 = static_cast<float>(a1 / a0);
            c.a2 = static_cast<float>(a2 / a0);
            return c;
        }

        /** A biquad's level in dB at a frequency. */
        [[nodiscard]] static double responseDb(const Coefficients& c, double hz, double sampleRate) noexcept
        {
            const double w = 2.0 * juce::MathConstants<double>::pi * hz / sampleRate;
            const std::complex<double> z1 = std::polar(1.0, -w), z2 = z1 * z1;
            const auto h = (static_cast<double>(c.b0) + static_cast<double>(c.b1) * z1 + static_cast<double>(c.b2) * z2)
                           / (1.0 + static_cast<double>(c.a1) * z1 + static_cast<double>(c.a2) * z2);
            return 20.0 * std::log10(std::max(1.0e-12, std::abs(h)));
        }

        /** A band's own level in dB at a frequency (as designed at `sampleRate`), for its picture. */
        [[nodiscard]] static double bandDb(const Band& b, double hz, double sampleRate = 48000.0) noexcept
        {
            return responseDb(design(b.type, b.hz, b.gainDb, b.q, sampleRate, true), hz, sampleRate);
        }

        /** The whole EQ's level in dB at a frequency, Output included. */
        [[nodiscard]] static double totalDb(const Settings& s, double hz, double sampleRate = 48000.0) noexcept
        {
            double db = s.outputDb;
            for (const auto& b : s.bands)
                db += bandDb(b, hz, sampleRate);
            return db;
        }

        /** An older sound's three-gain EQ (Low at 150 Hz, Tilt about 1 kHz, High at 6 kHz) as the four bands that play it
            the same: a low shelf at 150 Hz, a low and a high shelf at 1 kHz with half the tilt each way, a high shelf at 6
            kHz, every one at slope 1. */
        [[nodiscard]] static Settings oldEqAsBands(float lowDb, float tiltDb, float highDb) noexcept
        {
            Settings s;
            const float tilt = std::clamp(tiltDb, -6.0f, 6.0f);
            s.bands[0] = { lowShelf, 150.0f, std::clamp(lowDb, -12.0f, 12.0f), shelfQ };
            s.bands[1] = { lowShelf, 1000.0f, -0.5f * tilt, shelfQ };
            s.bands[2] = { highShelf, 1000.0f, 0.5f * tilt, shelfQ };
            s.bands[3] = { highShelf, 6000.0f, std::clamp(highDb, -12.0f, 12.0f), shelfQ };
            return s;
        }

        void prepare(double newSampleRate) noexcept
        {
            sampleRate = std::max(1000.0, newSampleRate);
            fadeSamples = std::max(1, static_cast<int>(std::lround(typeFadeSeconds * sampleRate)));
            clear();
        }

        /** Silence: every band's memory empty, the ramps fresh. */
        void clear() noexcept
        {
            for (auto& b : bands)
                b = {};
            output.reset();
        }

        void process(juce::AudioBuffer<float>& buffer, const Settings& s) noexcept
        {
            const int channels = std::min(2, buffer.getNumChannels());
            const int n = buffer.getNumSamples();
            if (n <= 0)
                return;
            bool anyMoving = false;
            for (int k = 0; k < bandCount; ++k)
            {
                auto& b = bands[static_cast<std::size_t>(k)];
                const auto& want = s.bands[static_cast<std::size_t>(k)];
                const int type = std::clamp(want.type, 0, typeCount - 1);
                const float hz = std::clamp(want.hz, minHz, maxHz), gain = std::clamp(want.gainDb, -mostGainDb, mostGainDb), q = std::clamp(want.q, minQ, maxQ);
                if (type != b.type)
                {
                    if (b.type >= 0)
                    {
                        // the old filter goes out over 10 ms, the new one comes in from its memory
                        b.old = b.c;
                        b.oldMemory = b.memory;
                        b.fadeDone = 0;
                        b.fading = true;
                    }
                    b.type = type;
                    b.applied = {};
                    b.appliedValid = false;
                }
                b.logHz.begin(std::log2(hz), n);
                b.gain.begin(gain, n);
                b.logQ.begin(std::log2(q), n);
                b.moving = b.logHz.moving() || b.gain.moving() || b.logQ.moving();
                if (b.moving)
                {
                    anyMoving = true;
                    b.appliedValid = false; // worked out again at the next still block
                }
                else if (! b.appliedValid || b.applied.hz != hz || b.applied.gainDb != gain || b.applied.q != q)
                {
                    b.c = design(type, hz, gain, q, sampleRate);
                    b.applied = { type, hz, gain, q };
                    b.appliedValid = true;
                }
                b.wire = ! b.moving && ! b.fading && b.c == Coefficients {};
                anyMoving = anyMoving || b.fading;
            }
            output.begin(std::clamp(s.outputDb, -mostGainDb, mostGainDb), n);
            const bool outputMoving = output.moving();
            const float outputGain = juce::Decibels::decibelsToGain(output.at(0));

            for (int i = 0; i < n; ++i)
            {
                if (anyMoving)
                    for (auto& b : bands)
                        if (b.moving)
                            b.c = design(b.type, std::exp2(static_cast<double>(b.logHz.at(i))), b.gain.at(i), std::exp2(static_cast<double>(b.logQ.at(i))), sampleRate, true);
                float fadeIn[bandCount] {};
                for (int k = 0; k < bandCount; ++k)
                {
                    auto& b = bands[static_cast<std::size_t>(k)];
                    if (b.fading)
                    {
                        // a raised cosine, flat at both ends
                        const float t = static_cast<float>(std::min(b.fadeDone + 1, fadeSamples)) / static_cast<float>(fadeSamples);
                        fadeIn[k] = 0.5f - 0.5f * std::cos(juce::MathConstants<float>::pi * t);
                    }
                }
                const float gainNow = outputMoving ? juce::Decibels::decibelsToGain(output.at(i)) : outputGain;
                for (int ch = 0; ch < channels; ++ch)
                {
                    float* x = buffer.getWritePointer(ch);
                    float v = x[i];
                    for (int k = 0; k < bandCount; ++k)
                    {
                        auto& b = bands[static_cast<std::size_t>(k)];
                        if (b.wire)
                            continue;
                        const float now = run(b.c, b.memory[static_cast<std::size_t>(ch)], v);
                        if (b.fading)
                        {
                            const float was = run(b.old, b.oldMemory[static_cast<std::size_t>(ch)], v);
                            v = was + (now - was) * fadeIn[k];
                        }
                        else
                            v = now;
                    }
                    x[i] = v * gainNow;
                }
                for (auto& b : bands)
                    if (b.fading && ++b.fadeDone >= fadeSamples)
                    {
                        b.fading = false;
                        b.oldMemory = {};
                    }
            }
        }

    private:
        struct Memory
        {
            float z1 = 0.0f, z2 = 0.0f;
        };

        static float run(const Coefficients& c, Memory& z, float v) noexcept
        {
            const float y = c.b0 * v + z.z1;
            z.z1 = c.b1 * v - c.a1 * y + z.z2;
            z.z2 = c.b2 * v - c.a2 * y;
            return y;
        }

        struct BandState
        {
            int type = -1;
            Coefficients c {}, old {};
            std::array<Memory, 2> memory {}, oldMemory {};
            Band applied {};
            bool appliedValid = false, moving = false, fading = false, wire = true;
            int fadeDone = 0;
            coolsynth::synth::BlockRamp logHz, gain, logQ;
        };

        double sampleRate = 48000.0;
        int fadeSamples = 480;
        std::array<BandState, bandCount> bands {};
        coolsynth::synth::BlockRamp output;
    };
}
