// CoolSynth 0.23.0: the Diode's Mode, LP, BP and HP as mixes of the one diode ladder core (the mathematics in
// DiodeProcessor.h's comment). LP is 0.20.0's filter bit for bit; BP and HP against their derived responses with sine
// sweeps, their peaks at the knob and their slopes; every mode stable at every setting and rate; a Mode change under a
// sounding note without a step. One UnitTest class, the processors on the heap (MSVC Debug frames). Every measured
// number goes to logMessage for the builder's report.

#include <juce_core/juce_core.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include "synth/v3/DiodeProcessor.h"

namespace
{
    using namespace coolsynth::synth::v3;
    using DiodeMode = DiodeProcessor::Mode;

    constexpr double kVoiceRate = 96000.0; // the voice runs at about twice the host's rate

    SlotParams diodeSettings(float cutoffHz, float resonance, DiodeMode m, float driveDb = 0.0f)
    {
        SlotParams p;
        p.p[DiodeProcessor::cutoff] = cutoffHz;
        p.p[DiodeProcessor::resonance] = resonance;
        p.p[DiodeProcessor::drive] = driveDb;
        p.p[DiodeProcessor::keyTrack] = 0.0f;
        p.p[DiodeProcessor::mode] = static_cast<float>(static_cast<int>(m));
        p.frequencyHz = DiodeProcessor::keyReferenceHz;
        return p;
    }

    std::unique_ptr<DiodeProcessor> makeDiode(double rate)
    {
        auto d = std::make_unique<DiodeProcessor>();
        SlotMemory memory;
        memory.allocate(0);
        d->prepare(rate, 64, memory);
        return d;
    }

    const char* modeName(DiodeMode m)
    {
        return m == DiodeMode::lowpass ? "LP" : (m == DiodeMode::bandpass ? "BP" : "HP");
    }

    float dbOf(double gain) { return static_cast<float>(20.0 * std::log10(std::max(1.0e-12, gain))); }

    /**
        0.20.0's diode ladder, copied operation for operation from its DiodeProcessor.h (engine commit fa2147e): the
        reference Mode LP must equal to the last bit.
    */
    class Diode020 final
    {
    public:
        void prepare(double newSampleRate) noexcept
        {
            sampleRate = static_cast<float>(std::max(1000.0, newSampleRate));
            maxCutoffHz = std::min(24000.0f, 0.45f * sampleRate);
            const float gh = std::tan(juce::MathConstants<float>::pi * std::min(DiodeProcessor::feedbackHighpassHz, 0.4f * sampleRate) / sampleRate);
            highpassGh = gh;
            highpassA = 1.0f / (1.0f + gh);
            left = {};
            right = {};
            primed = false;
        }

        void process(float* leftSamples, float* rightSamples, int numSamples, const SlotParams& params) noexcept
        {
            const float key = juce::jlimit(0.0f, 1.0f, params.p[DiodeProcessor::keyTrack]);
            const float kTarget = DiodeProcessor::feedbackFor(params.p[DiodeProcessor::resonance]);
            float hz = params.p[DiodeProcessor::cutoff] * std::pow(std::max(1.0f, params.frequencyHz) / DiodeProcessor::keyReferenceHz, key);
            hz = juce::jlimit(10.0f, maxCutoffHz, hz);
            const float gTarget = std::tan(juce::MathConstants<float>::pi * (hz / DiodeProcessor::peakRatio) / sampleRate);
            const float driveGain = 0.25f * std::pow(10.0f, juce::jlimit(0.0f, 24.0f, params.p[DiodeProcessor::drive]) * 0.05f);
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

    private:
        struct Channel
        {
            std::array<float, 4> s {};
            float sh = 0.0f;
            float fb = 0.0f;
        };

        struct Coefficients
        {
            float a1, a2, a3, a4, d1, d2, d3, d4, A;
        };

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

            const float kh = k * highpassA;
            const float open = x - kh * (B - ch.sh);
            const auto inputFor = [&](float t) { return open / (1.0f + t * kh * c.A); };
            const float e1 = inputFor(coolsynth::synth::v3::dsp::tanhOverX(x - k * ch.fb));
            const float t2 = coolsynth::synth::v3::dsp::tanhOverX(e1);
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

    /** The gain of a small sine at hz through the filter in a mode, once settled, over whole periods. */
    double sineGain(DiodeMode m, double hz, float cutoffHz, float resonance, double rate)
    {
        auto d = makeDiode(rate);
        const SlotParams p = diodeSettings(cutoffHz, resonance, m);
        constexpr float amplitude = 0.01f;
        const int settle = static_cast<int>(0.2 * rate);
        const int periods = std::max(2, static_cast<int>(std::ceil(0.05 * hz)));
        const int measure = std::max(1, static_cast<int>(std::lround(periods * rate / hz)));
        const int total = settle + measure;
        std::array<float, 64> l {}, r {};
        const double step = 2.0 * juce::MathConstants<double>::pi * hz / rate;
        double sum = 0.0;
        for (int done = 0; done < total;)
        {
            const int n = std::min(64, total - done);
            for (int s = 0; s < n; ++s)
            {
                const auto v = static_cast<float>(amplitude * std::sin(step * static_cast<double>(done + s)));
                l[static_cast<std::size_t>(s)] = v;
                r[static_cast<std::size_t>(s)] = v;
            }
            d->process(l.data(), r.data(), n, p);
            for (int s = 0; s < n; ++s)
                if (done + s >= settle)
                    sum += static_cast<double>(l[static_cast<std::size_t>(s)]) * l[static_cast<std::size_t>(s)];
            done += n;
        }
        if (! std::isfinite(sum))
            return 1.0e30;
        return std::sqrt(sum / measure) / (amplitude / std::sqrt(2.0));
    }

    /** A sounding test signal: a low and a high partial and a little noise, so every mode has something to pass. */
    struct Signal
    {
        double phaseLow = 0.0, phaseHigh = 0.0;
        std::uint32_t noise = 12345u;

        float next(double rate) noexcept
        {
            phaseLow += 110.0 / rate;
            phaseLow -= std::floor(phaseLow);
            phaseHigh += 1320.0 / rate;
            phaseHigh -= std::floor(phaseHigh);
            noise = noise * 1664525u + 1013904223u;
            const float n = static_cast<float>(noise >> 8) * (2.0f / 16777216.0f) - 1.0f;
            return 0.4f * static_cast<float>(std::sin(2.0 * juce::MathConstants<double>::pi * phaseLow))
                   + 0.2f * static_cast<float>(std::sin(2.0 * juce::MathConstants<double>::pi * phaseHigh)) + 0.02f * n;
        }
    };

    class DiodeModeTests final : public juce::UnitTest
    {
    public:
        DiodeModeTests() : juce::UnitTest("V3 diode ladder modes", "V3") {}

        void runTest() override
        {
            descriptorTest();
            lowpassUnchangedTest();
            sweepTest();
            nullAndSilenceTest();
            stabilityTest();
            switchTest();
        }

    private:
        void descriptorTest()
        {
            beginTest("Mode is the Diode's fifth setting, LP|BP|HP, LP by default; the first four as they were");
            const auto& d = DiodeProcessor::descriptor();
            expect(d.usedParams == 5, "five settings: " + juce::String(d.usedParams));
            expect(static_cast<int>(DiodeProcessor::mode) == 4, "Mode at index 4, after Key Track");
            const auto& m = d.params[static_cast<std::size_t>(DiodeProcessor::mode)];
            expect(juce::String(m.id) == "mode" && juce::String(m.name) == "Mode", juce::String(m.id) + " / " + juce::String(m.name));
            expect(m.options != nullptr && juce::String(m.options) == "LP|BP|HP", m.options != nullptr ? juce::String(m.options) : juce::String("no options"));
            expect(m.unit == Unit::choice && m.min == 0.0f && m.max == 2.0f && m.def == 0.0f && ! m.modulatable, "a choice of three, LP first and default");
            const char* ids[] { "cutoff", "res", "drive", "key" };
            for (int i = 0; i < 4; ++i)
                expect(juce::String(d.params[static_cast<std::size_t>(i)].id) == ids[i], "setting " + juce::String(i) + " kept its place");
            expect(static_cast<int>(DiodeMode::lowpass) == 0 && static_cast<int>(DiodeMode::bandpass) == 1 && static_cast<int>(DiodeMode::highpass) == 2,
                   "the options' order");
        }

        void lowpassUnchangedTest()
        {
            beginTest("Mode LP is 0.20.0's diode ladder bit for bit, and the same as Mode left unset");
            for (const double rate : { 48000.0, 96000.0, 192000.0 })
            {
                auto now = makeDiode(rate);
                auto unset = makeDiode(rate);
                auto was = std::make_unique<Diode020>();
                was->prepare(rate);
                std::array<float, 64> l1 {}, r1 {}, l2 {}, r2 {}, l3 {}, r3 {};
                std::uint32_t noise = 99u;
                bool same = true, sameUnset = true;
                int firstDifference = -1;
                for (int b = 0; b < 3000; ++b)
                {
                    for (std::size_t s = 0; s < 64; ++s)
                    {
                        noise = noise * 1664525u + 1013904223u;
                        const float v = 1.5f * (static_cast<float>(noise >> 8) * (2.0f / 16777216.0f) - 1.0f);
                        l1[s] = l2[s] = l3[s] = v;
                        r1[s] = r2[s] = r3[s] = -0.5f * v;
                    }
                    const float cutoff = 40.0f * std::exp2(9.0f * static_cast<float>(b % 1000) / 1000.0f);
                    const float res = static_cast<float>((b / 250) % 5) * 0.25f;
                    const float drive = static_cast<float>((b / 700) % 4) * 8.0f;
                    SlotParams p = diodeSettings(cutoff, res, DiodeMode::lowpass, drive);
                    now->process(l1.data(), r1.data(), 64, p);
                    was->process(l2.data(), r2.data(), 64, p);
                    SlotParams q = p;
                    q.p[DiodeProcessor::mode] = DiodeProcessor::descriptor().params[static_cast<std::size_t>(DiodeProcessor::mode)].def;
                    unset->process(l3.data(), r3.data(), 64, q);
                    const bool blockSame = std::memcmp(l1.data(), l2.data(), sizeof(l1)) == 0 && std::memcmp(r1.data(), r2.data(), sizeof(r1)) == 0;
                    if (! blockSame && firstDifference < 0)
                        firstDifference = b;
                    same = same && blockSame;
                    sameUnset = sameUnset && std::memcmp(l1.data(), l3.data(), sizeof(l1)) == 0 && std::memcmp(r1.data(), r3.data(), sizeof(r1)) == 0;
                }
                expect(same, "at " + juce::String(rate) + " Hz: LP differs from 0.20.0's from block " + juce::String(firstDifference));
                expect(sameUnset, "at " + juce::String(rate) + " Hz: LP is the default's output");
            }
        }

        void sweepTest()
        {
            beginTest("BP and HP: sine sweeps against the derived response; the peak at the knob; the slopes");
            struct Case
            {
                double rate;
                float cutoff;
            };
            const Case cases[] { { kVoiceRate, 200.0f }, { kVoiceRate, 1000.0f }, { kVoiceRate, 5000.0f }, { 192000.0, 1000.0f } };
            for (const DiodeMode m : { DiodeMode::bandpass, DiodeMode::highpass })
                for (const auto& cs : cases)
                    for (const float res : { 0.0f, 0.5f, 1.0f })
                    {
                        // a 1/12-octave grid from three octaves under the knob to three over, under 0.45 of the rate
                        std::vector<double> hz;
                        std::vector<float> measured;
                        float worst = 0.0f;
                        double worstAt = 0.0;
                        bool finite = true;
                        for (int i = -36; i <= 36; ++i)
                        {
                            const double f = cs.cutoff * std::exp2(i / 12.0);
                            if (f > 0.45 * cs.rate)
                                break;
                            const double gain = sineGain(m, f, cs.cutoff, res, cs.rate);
                            finite = finite && std::isfinite(gain) && gain < 100.0;
                            const float level = dbOf(gain);
                            // the model and the drive's small-signal gain at 0 dB: 0.25 in, 1 / tanh(0.25) out (kDriveHeadroom)
                            const float model = dbOf(DiodeProcessor::modeMagnitude(m, static_cast<float>(f), cs.cutoff, res, static_cast<float>(cs.rate))
                                                     * (0.25 / std::tanh(0.25)));
                            if (std::abs(level - model) > worst)
                            {
                                worst = std::abs(level - model);
                                worstAt = f;
                            }
                            hz.push_back(f);
                            measured.push_back(level);
                        }
                        const auto at = [&](int i) { return measured[static_cast<std::size_t>(i + 36)]; }; // grid index from the knob
                        const int last = static_cast<int>(measured.size()) - 1 - 36;

                        // the peak, refined by a parabola through its neighbours on the octave scale
                        const auto top = std::max_element(measured.begin(), measured.end());
                        const int p = static_cast<int>(top - measured.begin());
                        double peakSteps = p - 36;
                        if (p > 0 && p + 1 < static_cast<int>(measured.size()))
                        {
                            const double a = measured[static_cast<std::size_t>(p - 1)], b = measured[static_cast<std::size_t>(p)], c = measured[static_cast<std::size_t>(p + 1)];
                            const double curve = a - 2.0 * b + c;
                            if (curve < 0.0)
                                peakSteps += 0.5 * (a - c) / curve;
                        }
                        const double peakRatio = std::exp2(peakSteps / 12.0);
                        const bool interior = p > 0 && p + 1 < static_cast<int>(measured.size());
                        const float above = at(24) - at(12); // 2c to 4c
                        const float below = at(-24) - at(-36); // c/8 to c/4
                        const float farAbove = last >= 36 ? at(36) - at(24) : 0.0f; // 4c to 8c
                        const float topLevel = measured.back();
                        double corner = 0.0;
                        for (std::size_t i = 0; i < measured.size(); ++i)
                            if (measured[i] >= topLevel - 3.0f)
                            {
                                corner = hz[i] / cs.cutoff;
                                break;
                            }

                        const juce::String where = juce::String(modeName(m)) + " at " + juce::String(cs.cutoff, 0) + " Hz, resonance "
                                                   + juce::String(juce::roundToInt(res * 100.0f)) + " %, " + juce::String(cs.rate / 1000.0, 0) + " kHz";
                        logMessage(where + ": peak " + juce::String(*top, 2) + " dB at " + juce::String(peakRatio, 3) + " x the knob"
                                   + (interior ? "" : " (the grid's edge)") + "; slope " + juce::String(above, 1) + " dB/oct 2c-4c, "
                                   + juce::String(farAbove, 1) + " 4c-8c, " + juce::String(below, 1) + " c/8-c/4; -3 dB under the top at "
                                   + juce::String(corner, 3) + " x; worst against the model " + juce::String(worst, 2) + " dB at "
                                   + juce::String(worstAt, 0) + " Hz");

                        expect(finite, where + ": finite and bounded");
                        expect(worst < 0.5f, where + ": within 0.5 dB of N(s) / (D(s) + k H(s)), worst " + juce::String(worst, 2) + " dB at " + juce::String(worstAt, 0) + " Hz");
                        // the peak at the knob: within 20 % at full resonance, 30 % at half (as the LP's, D588); BP's
                        // own hump with none sits a little above the knob
                        if (res > 0.75f)
                            expect(interior && peakRatio > 0.85 && peakRatio < 1.2, where + ": the peak at the knob, " + juce::String(peakRatio, 3));
                        else if (res > 0.25f)
                            expect(interior && peakRatio > 0.7 && peakRatio < 1.2, where + ": the peak near the knob, " + juce::String(peakRatio, 3));
                        else if (m == DiodeMode::bandpass)
                            expect(interior && peakRatio > 0.95 && peakRatio < 1.3, where + ": the band's middle near the knob, " + juce::String(peakRatio, 3));
                        else
                            expect(corner > 0.7 && corner < 1.1, where + ": with no resonance the knob is the corner, " + juce::String(corner, 3));

                        if (m == DiodeMode::bandpass)
                        {
                            expect(above < -5.0f && above > -11.0f, where + ": falling above, " + juce::String(above, 1));
                            if (cs.cutoff <= 1000.0f && last >= 36)
                                expect(farAbove < -8.0f && farAbove > -13.0f, where + ": towards 12 dB an octave far above, " + juce::String(farAbove, 1));
                            expect(std::abs(*top) < 12.0f, where + ": the peak's level near the low-pass's, " + juce::String(*top, 2));
                        }
                        else
                        {
                            expect(std::abs(above) < 1.5f, where + ": flat above, " + juce::String(above, 1));
                            expect(*top < 12.0f && topLevel > -12.0f, where + ": the peak and the pass band in range, " + juce::String(*top, 2) + ", "
                                                                         + juce::String(topLevel, 2));
                        }
                        expect(below > 5.0f && below < 14.0f, where + ": rising below, " + juce::String(below, 1));
                    }
        }

        void nullAndSilenceTest()
        {
            beginTest("BP and HP pass nothing at DC; silence in, silence out");
            for (const DiodeMode m : { DiodeMode::bandpass, DiodeMode::highpass })
                for (const float res : { 0.0f, 1.0f })
                {
                    auto d = makeDiode(kVoiceRate);
                    std::array<float, 64> l {}, r {};
                    float last = 0.0f;
                    for (int b = 0; b < 1500; ++b) // a second
                    {
                        l.fill(0.5f);
                        r.fill(0.5f);
                        d->process(l.data(), r.data(), 64, diodeSettings(1000.0f, res, m));
                        last = l[63];
                    }
                    logMessage(juce::String(modeName(m)) + " at resonance " + juce::String(res) + ": a 0.5 DC input leaves " + juce::String(last, 8));
                    expect(std::abs(last) < 1.0e-4f, juce::String(modeName(m)) + ": nothing at DC, " + juce::String(last, 8));

                    auto e = makeDiode(kVoiceRate);
                    bool silent = true;
                    for (int b = 0; b < 200; ++b)
                    {
                        l.fill(0.0f);
                        r.fill(0.0f);
                        e->process(l.data(), r.data(), 64, diodeSettings(2000.0f, res, m, 12.0f));
                        for (const float v : l)
                            silent = silent && v == 0.0f;
                    }
                    expect(silent, juce::String(modeName(m)) + ": silence");
                }
        }

        void stabilityTest()
        {
            beginTest("BP and HP stable at every cutoff, resonance, drive and sample rate; neither sings on its own");
            for (const DiodeMode m : { DiodeMode::bandpass, DiodeMode::highpass })
                for (const double rate : { 44100.0, 48000.0, 96000.0, 192000.0 })
                    for (const float res : { 0.0f, 0.5f, 1.0f })
                        for (const float drive : { 0.0f, 24.0f })
                        {
                            auto d = makeDiode(rate);
                            std::array<float, 64> l {}, r {};
                            double phase = 0.0;
                            float most = 0.0f;
                            bool finite = true;
                            const int blocks = static_cast<int>(rate / 64.0);
                            for (int b = 0; b < blocks; ++b)
                            {
                                const float cutoff = 20.0f * std::pow(1000.0f, static_cast<float>(b % 400) / 399.0f); // 20 Hz to 20 kHz
                                for (std::size_t s = 0; s < 64; ++s)
                                {
                                    phase += 55.0 / rate;
                                    phase -= std::floor(phase);
                                    l[s] = r[s] = 4.0f * static_cast<float>(2.0 * phase - 1.0);
                                }
                                d->process(l.data(), r.data(), 64, diodeSettings(cutoff, res, m, drive));
                                for (const float v : l)
                                {
                                    finite = finite && std::isfinite(v);
                                    most = std::max(most, std::abs(v));
                                }
                            }
                            const juce::String where = juce::String(modeName(m)) + " at " + juce::String(rate) + " Hz, resonance " + juce::String(res)
                                                       + ", drive " + juce::String(drive);
                            expect(finite && most < 30.0f, where + ": largest " + juce::String(most));

                            // an impulse at full resonance rings and dies
                            l.fill(0.0f);
                            r.fill(0.0f);
                            l[0] = r[0] = 1.0f;
                            float tail = 0.0f;
                            for (int b = 0; b < blocks; ++b)
                            {
                                d->process(l.data(), r.data(), 64, diodeSettings(800.0f, 1.0f, m, drive));
                                if (b > blocks / 2)
                                    for (const float v : l)
                                        tail = std::max(tail, std::abs(v));
                                l.fill(0.0f);
                                r.fill(0.0f);
                            }
                            if (res == 1.0f)
                                logMessage(where + ": the loudest sample of a saw sweep " + juce::String(most, 2) + ", an impulse's tail after half a second "
                                           + juce::String(tail, 8));
                            expect(tail < 1.0e-4f, where + ": no self-oscillation, " + juce::String(tail));
                        }
        }

        void switchTest()
        {
            beginTest("Mode changed under a sounding note: a 5 ms crossfade on the running core, no step");
            constexpr int blocks = 900; // 0.6 s at 96 kHz
            // the mode of each block: LP, BP, HP, LP, then HP turned to BP 128 samples into its fade, then LP
            const auto modeAt = [](int b)
            {
                if (b < 150) return DiodeMode::lowpass;
                if (b < 300) return DiodeMode::bandpass;
                if (b < 450) return DiodeMode::highpass;
                if (b < 600) return DiodeMode::lowpass;
                if (b < 602) return DiodeMode::highpass;
                if (b < 750) return DiodeMode::bandpass;
                return DiodeMode::lowpass;
            };
            const auto run = [&](bool switching, DiodeMode fixed)
            {
                auto d = makeDiode(kVoiceRate);
                Signal signal;
                std::vector<float> out;
                out.reserve(static_cast<std::size_t>(blocks * 64));
                std::array<float, 64> l {}, r {};
                for (int b = 0; b < blocks; ++b)
                {
                    for (std::size_t s = 0; s < 64; ++s)
                        l[s] = r[s] = signal.next(kVoiceRate);
                    d->process(l.data(), r.data(), 64, diodeSettings(1000.0f, 0.7f, switching ? modeAt(b) : fixed, 6.0f));
                    out.insert(out.end(), l.begin(), l.end());
                }
                return out;
            };
            const std::array<std::vector<float>, 3> fixed { run(false, DiodeMode::lowpass), run(false, DiodeMode::bandpass), run(false, DiodeMode::highpass) };
            const auto switched = run(true, DiodeMode::lowpass);

            const std::size_t from = static_cast<std::size_t>(0.05 * kVoiceRate);
            float steady = 0.0f, spread = 0.0f, step = 0.0f;
            for (std::size_t i = from; i < switched.size(); ++i)
            {
                for (const auto& f : fixed)
                    steady = std::max(steady, std::abs(f[i] - f[i - 1]));
                for (std::size_t a = 0; a < 3; ++a)
                    for (std::size_t b = a + 1; b < 3; ++b)
                        spread = std::max(spread, std::abs(fixed[a][i] - fixed[b][i]));
                step = std::max(step, std::abs(switched[i] - switched[i - 1]));
            }
            // a raised cosine over 480 samples moves a weight by at most pi / 960 a sample, two weights at once when a
            // fade starts from a blend: the switch adds at most 0.007 of the modes' difference to a sample's step
            const float bound = steady + 0.007f * spread + 1.0e-5f;
            const auto hardStep = [&](int block, DiodeMode was, DiodeMode now)
            {
                const auto i = static_cast<std::size_t>(block * 64);
                return std::abs(fixed[static_cast<std::size_t>(now)][i] - fixed[static_cast<std::size_t>(was)][i - 1]);
            };
            logMessage("Mode switch: the largest step " + juce::String(step, 5) + " against " + juce::String(steady, 5)
                       + " in the modes held, bound " + juce::String(bound, 5) + "; a hard switch would step by "
                       + juce::String(hardStep(150, DiodeMode::lowpass, DiodeMode::bandpass), 4) + " (LP to BP), "
                       + juce::String(hardStep(300, DiodeMode::bandpass, DiodeMode::highpass), 4) + " (BP to HP), "
                       + juce::String(hardStep(450, DiodeMode::highpass, DiodeMode::lowpass), 4) + " (HP to LP); the modes differ by up to "
                       + juce::String(spread, 4));
            expect(step <= bound, "no step past the held modes' own and the fade's: " + juce::String(step, 5) + " against " + juce::String(bound, 5));

            // the core runs on through every change: once a fade is over, the output is the held mode's to the last bit
            const auto sameAs = [&](DiodeMode m, int firstBlock, int endBlock)
            {
                const auto a = static_cast<std::size_t>(firstBlock * 64), b = static_cast<std::size_t>(endBlock * 64);
                return std::memcmp(switched.data() + a, fixed[static_cast<std::size_t>(m)].data() + a, (b - a) * sizeof(float)) == 0;
            };
            expect(sameAs(DiodeMode::lowpass, 0, 150), "LP before the first change");
            expect(sameAs(DiodeMode::bandpass, 160, 300), "BP after its fade");
            expect(sameAs(DiodeMode::highpass, 310, 450), "HP after its fade");
            expect(sameAs(DiodeMode::lowpass, 460, 600), "LP after its fade, 0.20.0's path again");
            expect(sameAs(DiodeMode::bandpass, 612, 750), "BP after a fade begun inside another");
            expect(sameAs(DiodeMode::lowpass, 760, blocks), "LP at the end");
        }
    };

    static DiodeModeTests diodeModeTests;
}
