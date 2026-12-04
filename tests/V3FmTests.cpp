#include <juce_core/juce_core.h>
#include <juce_dsp/juce_dsp.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

#include "synth/HalfBand2x.h"
#include "synth/v3/Fm4Generator.h"
#include "synth/v3/FmGenerator.h"

namespace
{
    using namespace coolsynth::synth::v3;

    constexpr int kSubBlock = 32;
    constexpr double kVoiceRate = 96000.0;
    constexpr int kFftOrder = 15;
    constexpr int kFftSize = 1 << kFftOrder;

    struct Fm
    {
        SlotMemory memory;
        FmGenerator generator;
    };

    std::unique_ptr<Fm> makeFm()
    {
        auto f = std::make_unique<Fm>();
        f->memory.allocate(FmGenerator::memoryFloats(kVoiceRate, kSubBlock));
        f->generator.prepare(kVoiceRate, kSubBlock, f->memory);
        f->generator.noteOn(NoteContext {});
        return f;
    }

    SlotParams fmParams(float hz, float ratio, float index, float feedback = 0.0f)
    {
        SlotParams p;
        p.p[FmGenerator::ratio] = ratio;
        p.p[FmGenerator::fine] = 0.0f;
        p.p[FmGenerator::index] = index;
        p.p[FmGenerator::feedback] = feedback;
        p.p[FmGenerator::carrier] = 1.0f;
        p.p[FmGenerator::mix] = 0.0f;
        p.frequencyHz = hz;
        return p;
    }

    struct Rendered
    {
        std::vector<float> left, mono, wraps;
    };

    Rendered render(FmGenerator& g, const SlotParams& p, int samples, const std::vector<float>* modulator = nullptr)
    {
        Rendered out { std::vector<float>(static_cast<std::size_t>(samples)), std::vector<float>(static_cast<std::size_t>(samples)),
                       std::vector<float>(static_cast<std::size_t>(samples)) };
        std::array<float, kSubBlock> l {}, r {};
        for (int s = 0; s < samples; s += kSubBlock)
        {
            const int n = std::min(kSubBlock, samples - s);
            GeneratorLink link;
            if (modulator != nullptr)
                link.signal = modulator->data() + s;
            g.setLink(link);
            g.process(l.data(), r.data(), n, p);
            for (int i = 0; i < n; ++i)
            {
                out.left[static_cast<std::size_t>(s + i)] = l[static_cast<std::size_t>(i)];
                out.mono[static_cast<std::size_t>(s + i)] = g.link().signal[i];
                out.wraps[static_cast<std::size_t>(s + i)] = g.link().wraps[i];
            }
        }
        return out;
    }

    /** Magnitude spectrum of one Blackman-Harris window starting at `from`. */
    std::vector<double> spectrum(const std::vector<float>& x, std::size_t from)
    {
        juce::dsp::FFT fft(kFftOrder);
        std::vector<float> frame(2 * kFftSize, 0.0f);
        for (int i = 0; i < kFftSize; ++i)
        {
            const double t = 2.0 * juce::MathConstants<double>::pi * i / kFftSize;
            const double w = 0.35875 - 0.48829 * std::cos(t) + 0.14128 * std::cos(2 * t) - 0.01168 * std::cos(3 * t);
            frame[static_cast<std::size_t>(i)] = static_cast<float>(x[from + static_cast<std::size_t>(i)] * w);
        }
        fft.performFrequencyOnlyForwardTransform(frame.data());
        return { frame.begin(), frame.begin() + kFftSize / 2 };
    }

    /** As spectrum(), for a signal at another sample rate. */
    std::vector<double> spectrumAt(const std::vector<float>& x, std::size_t from, double)
    {
        return spectrum(x, from);
    }

    double peakNear(const std::vector<double>& m, double hz)
    {
        const double bin = hz * kFftSize / kVoiceRate;
        double best = 0.0;
        for (int b = static_cast<int>(bin) - 3; b <= static_cast<int>(bin) + 3; ++b)
            if (b > 0 && b < static_cast<int>(m.size()))
                best = std::max(best, m[static_cast<std::size_t>(b)]);
        return best;
    }

    double powerAbove(const std::vector<double>& m, double hz)
    {
        double above = 0.0, total = 0.0;
        for (std::size_t b = 1; b < m.size(); ++b)
        {
            const double p = m[b] * m[b];
            total += p;
            if (static_cast<double>(b) * kVoiceRate / kFftSize > hz)
                above += p;
        }
        return 10.0 * std::log10(std::max(1.0e-30, above) / std::max(1.0e-30, total));
    }
}

class V3FmTests final : public juce::UnitTest
{
public:
    V3FmTests() : juce::UnitTest("V3 FM2 generator", "V3") {}

    void runTest() override
    {
        beginTest("index_zero_is_a_pure_sine_at_the_carrier");
        {
            auto fm = makeFm();
            const auto out = render(fm->generator, fmParams(440.0f, 3.0f, 0.0f), kFftSize + 4096);
            const auto m = spectrum(out.mono, 4096);
            const double fundamental = peakNear(m, 440.0);
            double others = 0.0;
            for (int k = 2; k <= 10; ++k)
                others = std::max(others, peakNear(m, 440.0 * k));
            expectLessThan(20.0 * std::log10(others / fundamental), -90.0, "no harmonics without modulation");
        }

        beginTest("sidebands_follow_the_bessel_functions");
        {
            // Ratio 3.5 at index 1: the carrier at J0(1) and the first sidebands at 2.5 f and 4.5 f at
            // J1(1). The note sits on an FFT bin so that every component does (no scalloping loss).
            auto fm = makeFm();
            const double f = 136.0 * kVoiceRate / kFftSize;
            const auto out = render(fm->generator, fmParams(static_cast<float>(f), 3.5f, 1.0f), kFftSize + 4096);
            const auto m = spectrum(out.mono, 4096);
            const double carrier = peakNear(m, f);
            const double upper = peakNear(m, 4.5 * f);
            const double lower = peakNear(m, 2.5 * f);
            const double expected = 20.0 * std::log10(0.44005 / 0.76520);
            expectWithinAbsoluteError(20.0 * std::log10(upper / carrier), expected, 0.3);
            expectWithinAbsoluteError(20.0 * std::log10(lower / carrier), expected, 0.3);
        }

        beginTest("the_ratio_and_fine_set_the_modulator_pitch");
        {
            auto fm = makeFm();
            auto p = fmParams(220.0f, 2.0f, 0.0f);
            p.p[FmGenerator::mix] = 1.0f; // the modulator alone
            p.p[FmGenerator::fine] = 50.0f;
            const auto m = spectrum(render(fm->generator, p, kFftSize + 4096).mono, 4096);
            const double expected = 440.0 * std::exp2(50.0 / 1200.0);
            std::size_t best = 1;
            for (std::size_t b = 1; b < m.size(); ++b)
                if (m[b] > m[best])
                    best = b;
            expectWithinAbsoluteError(static_cast<double>(best) * kVoiceRate / kFftSize, expected, kVoiceRate / kFftSize);
        }

        beginTest("a_high_index_leaves_no_aliases_in_the_audible_band");
        {
            expectEquals(FmGenerator::indexLimit(220.0, 220.0, kVoiceRate), 10.0, "low notes are never limited");
            // Carrier 2 kHz, modulator at the inharmonic ratio 4.37, index 10: capped, and after the
            // voice's decimation every peak below 20 kHz must be a true sideband, 2000 + 8740 n Hz.
            auto fm = makeFm();
            const auto p = fmParams(2000.0f, 4.37f, 10.0f);
            const auto out = render(fm->generator, p, 2 * kFftSize + 8192);
            const double modulatorHz = 2000.0 * 4.37;
            expectWithinAbsoluteError(fm->generator.effectiveIndexForTesting(), FmGenerator::indexLimit(2000.0, modulatorHz, kVoiceRate), 1.0e-6);
            expectLessThan(fm->generator.effectiveIndexForTesting(), 10.0, "the limit applies here");

            coolsynth::synth::HalfBandDecimator2x decimator;
            std::vector<float> host(out.mono.size() / 2);
            decimator.processBlock(out.mono.data(), host.data(), static_cast<int>(host.size()));
            const auto m = spectrumAt(host, 2048, kVoiceRate / 2.0);
            const double binHz = (kVoiceRate / 2.0) / kFftSize;
            std::vector<double> legit;
            for (int n = -12; n <= 12; ++n)
                legit.push_back(std::abs(2000.0 + modulatorHz * n));
            double strongest = 0.0, worstAlias = 0.0;
            for (std::size_t b = static_cast<std::size_t>(50.0 / binHz); b < static_cast<std::size_t>(20000.0 / binHz); ++b)
            {
                const double hz = static_cast<double>(b) * binHz;
                const bool nearSideband = std::any_of(legit.begin(), legit.end(), [&](double f) { return std::abs(f - hz) < 8.0 * binHz; });
                if (nearSideband)
                    strongest = std::max(strongest, m[b]);
                else
                    worstAlias = std::max(worstAlias, m[b]);
            }
            const double db = 20.0 * std::log10(std::max(1.0e-12, worstAlias) / strongest);
            logMessage("index limited to " + juce::String(fm->generator.effectiveIndexForTesting(), 2) + "; largest alias below 20 kHz: "
                       + juce::String(db, 1) + " dB against the strongest sideband");
            expectLessThan(db, -70.0);
        }

        beginTest("full_feedback_stays_bounded_and_clean_at_the_top");
        {
            auto fm = makeFm();
            auto p = fmParams(220.0f, 1.0f, 0.0f, 1.0f);
            p.p[FmGenerator::mix] = 1.0f;
            const auto out = render(fm->generator, p, kFftSize + 4096);
            float largest = 0.0f;
            for (float v : out.mono)
                largest = std::max(largest, std::abs(v));
            expectLessOrEqual(largest, 1.0f + 1.0e-6f);
            const double top = powerAbove(spectrum(out.mono, 4096), 40000.0);
            logMessage("full feedback: power above 40 kHz " + juce::String(top, 1) + " dB");
            expectLessThan(top, -40.0, "no buzz near half the sample rate");
        }

        beginTest("the_wrap_track_marks_each_carrier_cycle");
        {
            auto fm = makeFm();
            const auto out = render(fm->generator, fmParams(300.0f, 2.0f, 2.0f), 96000);
            int wraps = 0;
            for (float w : out.wraps)
                wraps += w > 0.0f ? 1 : 0;
            expect(std::abs(wraps - 300) <= 1, "wraps in one second: " + juce::String(wraps));
        }

        beginTest("an_index_ramp_does_not_step");
        {
            auto fm = makeFm();
            auto p = fmParams(110.0f, 1.0f, 0.0f);
            std::array<float, kSubBlock> l {}, r {};
            float largest = 0.0f, previous = 0.0f;
            for (int block = 0; block < 300; ++block)
            {
                p.p[FmGenerator::index] = block % 2 == 0 ? 0.0f : 3.0f; // a jump every sub-block
                fm->generator.process(l.data(), r.data(), kSubBlock, p);
                for (float v : l)
                {
                    largest = std::max(largest, std::abs(v - previous));
                    previous = v;
                }
            }
            // A 110 Hz sine changes by at most 0.005 per sample; index jumps spread over a sub-block
            // add a few hundredths, an unramped jump would add up to 1.
            expectLessThan(largest, 0.2f);
        }

        beginTest("combine_fm_moves_the_carrier");
        {
            auto plain = makeFm();
            auto driven = makeFm();
            std::vector<float> modulator(9600);
            for (std::size_t i = 0; i < modulator.size(); ++i)
                modulator[i] = static_cast<float>(std::sin(2.0 * juce::MathConstants<double>::pi * 660.0 * i / kVoiceRate));
            auto p = fmParams(220.0f, 1.0f, 0.0f);
            const auto a = render(plain->generator, p, 9600, &modulator);
            p.combine = Combine::fm;
            p.combineAmount = 0.5f;
            const auto b = render(driven->generator, p, 9600, &modulator);
            double difference = 0.0;
            for (std::size_t i = 0; i < a.mono.size(); ++i)
                difference = std::max(difference, static_cast<double>(std::abs(a.mono[i] - b.mono[i])));
            expectGreaterThan(difference, 0.5);
        }
    }
};

static V3FmTests v3FmTests;

namespace
{
    struct Fm4
    {
        SlotMemory memory;
        Fm4Generator generator;
    };

    std::unique_ptr<Fm4> makeFm4()
    {
        auto f = std::make_unique<Fm4>();
        f->memory.allocate(Fm4Generator::memoryFloats(kVoiceRate, kSubBlock));
        f->generator.prepare(kVoiceRate, kSubBlock, f->memory);
        f->generator.noteOn(NoteContext {});
        return f;
    }

    SlotParams fm4Params(int algorithm, float hz)
    {
        SlotParams p;
        p.p[Fm4Generator::algorithm] = static_cast<float>(algorithm);
        p.p[Fm4Generator::ratio2] = 1.0f;
        p.p[Fm4Generator::ratio3] = 1.0f;
        p.p[Fm4Generator::ratio4] = 1.0f;
        p.p[Fm4Generator::level2] = 0.0f;
        p.p[Fm4Generator::level3] = 0.0f;
        p.p[Fm4Generator::level4] = 0.0f;
        p.p[Fm4Generator::feedback] = 0.0f;
        p.frequencyHz = hz;
        return p;
    }

    std::vector<float> renderFm4(Fm4Generator& g, const SlotParams& p, int samples)
    {
        std::vector<float> out(static_cast<std::size_t>(samples));
        std::array<float, kSubBlock> l {}, r {};
        for (int s = 0; s < samples; s += kSubBlock)
        {
            const int n = std::min(kSubBlock, samples - s);
            g.setLink({});
            g.process(l.data(), r.data(), n, p);
            for (int i = 0; i < n; ++i)
                out[static_cast<std::size_t>(s + i)] = g.link().signal[i];
        }
        return out;
    }
}

class V3Fm4Tests final : public juce::UnitTest
{
public:
    V3Fm4Tests() : juce::UnitTest("V3 FM4 generator", "V3") {}

    void runTest() override
    {
        beginTest("algorithms_route_as_documented");
        {
            const auto pairs = Fm4Generator::routing(3);
            expect(pairs.carrier[0] && pairs.carrier[2] && ! pairs.carrier[1] && ! pairs.carrier[3]);
            expect(pairs.modulatedBy[0][1] && pairs.modulatedBy[2][3] && ! pairs.modulatedBy[0][3]);
            const auto stack = Fm4Generator::routing(0);
            expect(stack.modulatedBy[2][3] && stack.modulatedBy[1][2] && stack.modulatedBy[0][1]);
            const auto organ = Fm4Generator::routing(5);
            for (bool c : organ.carrier)
                expect(c);
        }

        beginTest("two_pairs_with_one_pair_silent_equals_the_two_operator_generator");
        {
            auto four = makeFm4();
            auto p4 = fm4Params(3, 330.0f);
            p4.p[Fm4Generator::ratio2] = 2.0f;
            p4.p[Fm4Generator::level2] = 0.25f; // index 2
            const auto a = renderFm4(four->generator, p4, 9600);
            auto two = makeFm();
            const auto b = render(two->generator, fmParams(330.0f, 2.0f, 2.0f), 9600).mono;
            // FM4's carriers pass its 5 Hz high-pass, sines too (CoolSynth's D426): the two-operator one through the same
            const double pole = 1.0 - 2.0 * juce::MathConstants<double>::pi * Fm4Generator::dcBlockHz / kVoiceRate;
            double in = 0.0, out = 0.0;
            float worst = 0.0f;
            for (std::size_t i = 0; i < a.size(); ++i)
            {
                out = static_cast<double>(b[i]) - in + pole * out;
                in = b[i];
                worst = std::max(worst, std::abs(a[i] - static_cast<float>(out)));
            }
            expectLessThan(worst, 1.0e-5f);
        }

        beginTest("the_organ_sums_four_equal_partials");
        {
            auto fm = makeFm4();
            const double f = 64.0 * kVoiceRate / kFftSize; // every partial on a bin
            auto p = fm4Params(5, static_cast<float>(f));
            p.p[Fm4Generator::ratio2] = 2.0f;
            p.p[Fm4Generator::ratio3] = 3.0f;
            p.p[Fm4Generator::ratio4] = 4.0f;
            p.p[Fm4Generator::level2] = p.p[Fm4Generator::level3] = p.p[Fm4Generator::level4] = 1.0f;
            const auto m = spectrum(renderFm4(fm->generator, p, kFftSize + 4096), 4096);
            const double first = peakNear(m, f);
            for (int k = 2; k <= 4; ++k)
                expectWithinAbsoluteError(20.0 * std::log10(peakNear(m, f * k) / first), 0.0, 0.1, "partial " + juce::String(k));
        }

        beginTest("modulation_is_limited_for_the_operator_it_drives_and_output_stays_bounded");
        {
            auto fm = makeFm4();
            auto p = fm4Params(0, 3000.0f);
            p.p[Fm4Generator::ratio2] = 5.0f;
            p.p[Fm4Generator::level2] = 1.0f;
            renderFm4(fm->generator, p, 2048);
            expectWithinAbsoluteError(fm->generator.indexForTesting(2), FmGenerator::indexLimit(3000.0, 15000.0, kVoiceRate), 1.0e-6);

            for (int algorithm = 0; algorithm < Fm4Generator::algorithmCount; ++algorithm)
            {
                auto g = makeFm4();
                auto q = fm4Params(algorithm, 220.0f);
                q.p[Fm4Generator::ratio2] = 3.0f;
                q.p[Fm4Generator::ratio3] = 7.0f;
                q.p[Fm4Generator::ratio4] = 0.5f;
                q.p[Fm4Generator::level2] = q.p[Fm4Generator::level3] = q.p[Fm4Generator::level4] = 1.0f;
                q.p[Fm4Generator::feedback] = 1.0f;
                float largest = 0.0f;
                bool finite = true;
                for (float v : renderFm4(g->generator, q, 48000))
                {
                    finite = finite && std::isfinite(v);
                    largest = std::max(largest, std::abs(v));
                }
                expect(finite);
                // the 5 Hz high-pass every carrier passes (D426) lets a mix whose mean wanders overshoot by a few percent
                expectLessOrEqual(largest, 1.05f, "algorithm " + juce::String(algorithm + 1));
            }
        }

        beginTest("the_eight_operator_waves_have_their_shapes");
        {
            const double turn = 2.0 * juce::MathConstants<double>::pi;
            auto at = [turn](int wave, double turns) { return Fm4Generator::operatorWave(wave, turns * turn); };
            expectWithinAbsoluteError(at(0, 0.25), 1.0, 1.0e-12);     // W1: the sine
            expectWithinAbsoluteError(at(0, 0.75), -1.0, 1.0e-12);
            expectWithinAbsoluteError(at(1, 1.0 / 12.0), 0.25, 1.0e-12); // W2: the sine squared, with its sign
            expectWithinAbsoluteError(at(1, 0.75), -1.0, 1.0e-12);
            expectWithinAbsoluteError(at(2, 0.25), 1.0, 1.0e-12);     // W3: half a sine
            expectWithinAbsoluteError(at(2, 0.75), 0.0, 1.0e-12);
            expectWithinAbsoluteError(at(3, 1.0 / 12.0), 0.25, 1.0e-12); // W4: half of W2
            expectWithinAbsoluteError(at(3, 0.75), 0.0, 1.0e-12);
            expectWithinAbsoluteError(at(4, 0.125), 1.0, 1.0e-12);    // W5: a whole sine in the first half
            expectWithinAbsoluteError(at(4, 0.375), -1.0, 1.0e-12);
            expectWithinAbsoluteError(at(4, 0.625), 0.0, 1.0e-12);
            expectWithinAbsoluteError(at(5, 0.375), -1.0, 1.0e-12);   // W6: a whole W2 in the first half
            expectWithinAbsoluteError(at(5, 1.0 / 24.0), 0.25, 1.0e-12);
            expectWithinAbsoluteError(at(5, 0.875), 0.0, 1.0e-12);
            expectWithinAbsoluteError(at(6, 0.375), 1.0, 1.0e-12);    // W7: two humps
            expectWithinAbsoluteError(at(6, 0.625), 0.0, 1.0e-12);
            expectWithinAbsoluteError(at(7, 0.375), 1.0, 1.0e-12);    // W8: two squared humps
            expectWithinAbsoluteError(at(7, 1.0 / 24.0), 0.25, 1.0e-12);
            expectWithinAbsoluteError(at(7, 0.875), 0.0, 1.0e-12);
            for (int wave = 0; wave < Fm4Generator::waveCount; ++wave)
                expectWithinAbsoluteError(at(wave, 3.25), at(wave, 0.25), 1.0e-9, "a wave repeats, also at a modulated phase");
            expectWithinAbsoluteError(at(4, -0.875), at(4, 0.125), 1.0e-9, "and below zero");
        }

        beginTest("a_wave_brings_its_own_harmonics_and_sines_are_untouched");
        {
            // W5 is a sine at twice the pitch for half the time: half its level sits at the octave,
            // 4 / (3 pi) at the note, 4 / (5 pi) at the twelfth.
            auto fm = makeFm4();
            const double f = 64.0 * kVoiceRate / kFftSize;
            auto p = fm4Params(5, static_cast<float>(f));
            p.p[Fm4Generator::wave1] = 4.0f;
            const auto m = spectrum(renderFm4(fm->generator, p, kFftSize + 4096), 4096);
            const double note = peakNear(m, f);
            expectWithinAbsoluteError(20.0 * std::log10(peakNear(m, 2.0 * f) / note), 20.0 * std::log10(0.5 / (4.0 / (3.0 * juce::MathConstants<double>::pi))), 0.1);
            expectWithinAbsoluteError(20.0 * std::log10(peakNear(m, 3.0 * f) / note), 20.0 * std::log10(3.0 / 5.0), 0.1);

            // As a modulator it gives the carrier sidebands a sine modulator cannot: at the note plus twice the modulator.
            auto sine = makeFm4();
            auto shaped = makeFm4();
            auto q = fm4Params(0, static_cast<float>(f));
            q.p[Fm4Generator::ratio2] = 3.0f;
            q.p[Fm4Generator::level2] = 0.01f; // 0.08 radians: only first-order sidebands
            const auto plain = spectrum(renderFm4(sine->generator, q, kFftSize + 4096), 4096);
            q.p[Fm4Generator::wave2] = 4.0f;
            const auto rich = spectrum(renderFm4(shaped->generator, q, kFftSize + 4096), 4096);
            expectLessThan(peakNear(plain, 7.0 * f) / peakNear(plain, f), 1.0e-3);
            expectGreaterThan(peakNear(rich, 7.0 * f) / peakNear(rich, f), 0.015);
        }

        beginTest("two_sine_pairs_near_one_to_one_leave_no_offset");
        {
            // DX7 E.PIANO 1's body (CoolSynth's D426): operator 4 at 1.000867 drives operator 3 at 0.999134, a sideband
            // at their difference, under half a hertz at C4. 23 % of the sound's energy sat under 10 Hz; the 5 Hz
            // high-pass now runs for sine carriers too. The part under 10 Hz: a tenth of a second's running mean.
            auto fm = makeFm4();
            auto p = fm4Params(3, 261.63f);
            p.p[Fm4Generator::ratio3] = 0.999134f;
            p.p[Fm4Generator::ratio4] = 1.000867f;
            p.p[Fm4Generator::level3] = 1.0f;
            p.p[Fm4Generator::level4] = 0.7f;
            p.p[Fm4Generator::feedback] = 0.6f;
            const auto out = renderFm4(fm->generator, p, static_cast<int>(4.0 * kVoiceRate));
            const auto window = static_cast<std::size_t>(kVoiceRate / 10.0);
            const std::size_t from = static_cast<std::size_t>(kVoiceRate); // past the high-pass's own start
            double running = 0.0, low = 0.0, all = 0.0;
            for (std::size_t i = from - window; i < out.size(); ++i)
            {
                running += out[i] - (i >= from ? out[i - window] : 0.0f);
                if (i < from)
                    continue;
                const double mean = running / static_cast<double>(window);
                low += mean * mean;
                all += static_cast<double>(out[i]) * out[i];
            }
            logMessage("energy under 10 Hz: " + juce::String(100.0 * low / all, 3) + " %");
            expectLessThan(low / all, 0.005, "no offset left under the note");
        }

        beginTest("a_carrier_on_a_half_wave_adds_no_step_under_the_note");
        {
            for (int wave : { 2, 3, 6, 7 })
            {
                auto fm = makeFm4();
                const double f = 64.0 * kVoiceRate / kFftSize;
                auto p = fm4Params(5, static_cast<float>(f));
                p.p[Fm4Generator::wave1] = static_cast<float>(wave);
                const auto out = renderFm4(fm->generator, p, kFftSize + 4096);
                const int period = static_cast<int>(std::lround(kVoiceRate / f));
                double first = 0.0, late = 0.0;
                for (int i = 0; i < 8 * period; ++i)
                {
                    first += out[static_cast<std::size_t>(4 + i)];
                    late += out[out.size() - 1 - static_cast<std::size_t>(i)];
                }
                expectLessThan(std::abs(first / (8.0 * period)), 0.01, "wave " + juce::String(wave + 1) + ", the first cycles");
                expectLessThan(std::abs(late / (8.0 * period)), 0.002, "wave " + juce::String(wave + 1) + ", later");
            }
        }
    }
};

static V3Fm4Tests v3Fm4Tests;
