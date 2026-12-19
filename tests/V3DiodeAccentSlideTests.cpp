// CoolSynth's D588: the diode ladder filter type, Accent and Slide as voice settings. The filter against its published
// shape (the diode ladder's linear core, Zavalishin and Stinchcombe), stable everywhere, silent in silence, the same
// every time; Accent and Slide off as before sample for sample, and their laws. One UnitTest class each, the modules
// on the heap (MSVC Debug frames).

#include <juce_core/juce_core.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <span>
#include <vector>

#include "synth/v3/DiodeProcessor.h"
#include "synth/v3/EngineV3.h"

namespace
{
    using namespace coolsynth::synth::v3;
    using Type = coolsynth::synth::EngineMidiEventType;

    constexpr double kRate = 48000.0;

    float diodeNorm(int param, float units)
    {
        return unitsToNormalised(DiodeProcessor::descriptor().params[static_cast<std::size_t>(param)], units);
    }

    SlotParams diodeParams(float cutoffHz, float resonance, float driveDb = 0.0f)
    {
        SlotParams p;
        p.p[DiodeProcessor::cutoff] = cutoffHz;
        p.p[DiodeProcessor::resonance] = resonance;
        p.p[DiodeProcessor::drive] = driveDb;
        p.p[DiodeProcessor::keyTrack] = 0.0f;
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

    /** The gain of a small sine at hz through the filter, once settled. */
    float sineGain(float hz, const SlotParams& p, double rate = 96000.0)
    {
        auto d = makeDiode(rate);
        const int n = static_cast<int>(rate); // a second: the first half settles
        std::vector<float> l(64), r(64);
        double phase = 0.0, sumIn = 0.0, sumOut = 0.0;
        for (int start = 0; start < n; start += 64)
        {
            std::vector<float> in(64);
            for (int s = 0; s < 64; ++s)
            {
                in[static_cast<std::size_t>(s)] = 0.01f * static_cast<float>(std::sin(phase));
                phase += 2.0 * juce::MathConstants<double>::pi * hz / rate;
            }
            l = in;
            r = in;
            d->process(l.data(), r.data(), 64, p);
            if (start >= n / 2)
                for (int s = 0; s < 64; ++s)
                {
                    sumIn += static_cast<double>(in[static_cast<std::size_t>(s)]) * in[static_cast<std::size_t>(s)];
                    sumOut += static_cast<double>(l[static_cast<std::size_t>(s)]) * l[static_cast<std::size_t>(s)];
                }
        }
        return static_cast<float>(std::sqrt(sumOut / sumIn));
    }

    float db(float gain) { return 20.0f * std::log10(std::max(1.0e-9f, gain)); }

    class DiodeFilterTests final : public juce::UnitTest
    {
    public:
        DiodeFilterTests() : juce::UnitTest("V3 diode ladder", "V3") {}

        void runTest() override
        {
            beginTest("the Diode is processor type 8, four settings");
            {
                expect(juce::String(DiodeProcessor::descriptor().name) == "Diode");
                expect(DiodeProcessor::descriptor().usedParams == static_cast<int>(DiodeProcessor::paramCount));
                expect(ProcessorSlot::typeCount == 9, "new types only at the end");
                expect(juce::String(ProcessorSlot::typeTable().descriptor(processorType::diode).name) == "Diode");
                expect(juce::String(ProcessorSlot::typeTable().descriptor(processorType::comb).name) == "Comb", "the Comb kept its place");
            }

            beginTest("its response is the diode ladder's: the core 1 / (s^4 + 7s^3 + 15s^2 + 10s + 1) in its loop");
            {
                for (const float res : { 0.0f, 0.5f, 1.0f })
                    for (const float hz : { 100.0f, 400.0f, 1000.0f, 2500.0f, 6000.0f })
                    {
                        const float measured = db(sineGain(hz, diodeParams(1000.0f, res)));
                        const float model = db(DiodeProcessor::linearMagnitude(hz, 1000.0f, res));
                        expect(std::abs(measured - model) < 0.5f, "at " + juce::String(hz) + " Hz, resonance " + juce::String(res) + ": "
                                                                       + juce::String(measured, 2) + " dB against " + juce::String(model, 2));
                    }
                // the published shape itself: unity at DC, the peak at the knob, 18 dB the first octave and 24 far above
                const float dc = db(DiodeProcessor::linearMagnitude(5.0f, 1000.0f, 0.0f));
                expect(std::abs(dc) < 1.0f, "unity far below the cutoff: " + juce::String(dc, 2));
                const float knob = db(DiodeProcessor::linearMagnitude(1000.0f, 1000.0f, 0.0f));
                expect(std::abs(knob - db(1.0f / DiodeProcessor::oscillationFeedback)) < 1.0f,
                       "with no resonance the knob's frequency is the core's -180 degrees, 1 / 18.39: " + juce::String(knob, 2));
                const float firstOctave = db(DiodeProcessor::linearMagnitude(4000.0f, 1000.0f, 0.0f)) - db(DiodeProcessor::linearMagnitude(2000.0f, 1000.0f, 0.0f));
                const float farOctave = db(DiodeProcessor::linearMagnitude(16000.0f, 1000.0f, 0.0f, 384000.0f))
                                        - db(DiodeProcessor::linearMagnitude(8000.0f, 1000.0f, 0.0f, 384000.0f));
                logMessage("Diode slope: " + juce::String(firstOctave, 1) + " dB an octave above, " + juce::String(farOctave, 1) + " far above");
                expect(firstOctave < -16.0f && firstOctave > -21.0f, "about 18 dB an octave near the cutoff: " + juce::String(firstOctave, 1));
                expect(farOctave < -22.0f && farOctave > -25.0f, "24 dB an octave far above: " + juce::String(farOctave, 1));
                // the peak sits at the knob, and grows with resonance
                const float peak = db(sineGain(1000.0f, diodeParams(1000.0f, 1.0f)));
                expect(peak > db(sineGain(700.0f, diodeParams(1000.0f, 1.0f))) && peak > db(sineGain(1400.0f, diodeParams(1000.0f, 1.0f))),
                       "the peak at the knob's frequency");
                // the low end thins as resonance rises
                expect(db(sineGain(200.0f, diodeParams(1000.0f, 1.0f))) < db(sineGain(200.0f, diodeParams(1000.0f, 0.0f))) - 3.0f,
                       "the body falls with resonance");
                // and the peak thins as the cutoff comes down
                const auto peakOverBody = [&](float c)
                {
                    return db(sineGain(c, diodeParams(c, 1.0f))) - db(sineGain(c * 0.25f, diodeParams(c, 1.0f)));
                };
                const float high = peakOverBody(2000.0f), low = peakOverBody(300.0f);
                logMessage("Diode peak over the body two octaves under it: " + juce::String(high, 1) + " dB at 2 kHz, " + juce::String(low, 1) + " at 300 Hz");
                expect(low < high - 6.0f, "the resonance thins at a low cutoff");
            }

            beginTest("stable at every cutoff, resonance, drive and sample rate; it never sings on its own");
            {
                for (const double rate : { 44100.0, 48000.0, 96000.0, 192000.0 })
                    for (const float res : { 0.0f, 0.5f, 1.0f })
                        for (const float drive : { 0.0f, 24.0f })
                        {
                            auto d = makeDiode(rate);
                            std::vector<float> l(64), r(64);
                            double phase = 0.0;
                            float most = 0.0f;
                            bool finite = true;
                            const int blocks = static_cast<int>(rate / 64.0);
                            for (int b = 0; b < blocks; ++b)
                            {
                                const float cutoff = 20.0f * std::pow(1000.0f, static_cast<float>(b % 400) / 399.0f); // 20 Hz to 20 kHz
                                for (int s = 0; s < 64; ++s)
                                {
                                    phase += 55.0 / rate;
                                    phase -= std::floor(phase);
                                    l[static_cast<std::size_t>(s)] = r[static_cast<std::size_t>(s)] = 4.0f * static_cast<float>(2.0 * phase - 1.0);
                                }
                                d->process(l.data(), r.data(), 64, diodeParams(cutoff, res, drive));
                                for (const float v : l)
                                {
                                    finite = finite && std::isfinite(v);
                                    most = std::max(most, std::abs(v));
                                }
                            }
                            expect(finite && most < 20.0f, "at " + juce::String(rate) + " Hz, resonance " + juce::String(res) + ", drive "
                                                                + juce::String(drive) + ": largest " + juce::String(most));
                            // an impulse at full resonance rings and dies
                            std::fill(l.begin(), l.end(), 0.0f);
                            std::fill(r.begin(), r.end(), 0.0f);
                            l[0] = r[0] = 1.0f;
                            float tail = 0.0f;
                            for (int b = 0; b < blocks; ++b)
                            {
                                d->process(l.data(), r.data(), 64, diodeParams(800.0f, 1.0f, drive));
                                if (b > blocks / 2)
                                    for (const float v : l)
                                        tail = std::max(tail, std::abs(v));
                                std::fill(l.begin(), l.end(), 0.0f);
                                std::fill(r.begin(), r.end(), 0.0f);
                            }
                            expect(tail < 1.0e-4f, "no self-oscillation: " + juce::String(tail));
                        }
            }

            beginTest("silence in gives silence out, and the same input gives the same bits");
            {
                auto d = makeDiode(96000.0);
                std::vector<float> l(64, 0.0f), r(64, 0.0f);
                bool silent = true;
                for (int b = 0; b < 200; ++b)
                {
                    d->process(l.data(), r.data(), 64, diodeParams(2000.0f, 1.0f, 12.0f));
                    for (const float v : l)
                        silent = silent && v == 0.0f;
                }
                expect(silent);

                std::uint64_t hashes[2] {};
                for (auto& hash : hashes)
                {
                    auto e = makeDiode(96000.0);
                    hash = 1469598103934665603ull;
                    std::uint32_t noise = 99u;
                    for (int b = 0; b < 3000; ++b)
                    {
                        for (int s = 0; s < 64; ++s)
                        {
                            noise = noise * 1664525u + 1013904223u;
                            l[static_cast<std::size_t>(s)] = static_cast<float>(noise >> 8) * (2.0f / 16777216.0f) - 1.0f;
                            r[static_cast<std::size_t>(s)] = -l[static_cast<std::size_t>(s)];
                        }
                        e->process(l.data(), r.data(), 64, diodeParams(40.0f * std::exp2(9.0f * static_cast<float>(b % 1000) / 1000.0f), 0.8f, 6.0f));
                        for (const float v : l)
                        {
                            std::uint32_t bits;
                            std::memcpy(&bits, &v, sizeof(bits));
                            hash = (hash ^ bits) * 1099511628211ull;
                        }
                    }
                }
                expect(hashes[0] == hashes[1], "determinism");
            }
        }
    };

    // ---- Accent and Slide, through a layer

    EngineMidiEvent event(Type type, int note, float value, int offset)
    {
        EngineMidiEvent e;
        e.type = type;
        e.sampleOffset = offset;
        e.noteNumber = static_cast<uint8_t>(note);
        e.value = value;
        return e;
    }

    struct Hit
    {
        double seconds;
        bool on;
        int note;
        float velocity;
    };

    PartSettings sineLayer()
    {
        PartSettings s;
        auto& g = s.voice.generators[0];
        g.type = generatorType::va;
        g.p[VaGenerator::shape] = unitsToNormalised(VaGenerator::descriptor().params[VaGenerator::shape], static_cast<float>(VaGenerator::Wave::sine));
        g.p[VaGenerator::pulseWidth] = 0.5f;
        g.p[VaGenerator::unison] = 0.0f;
        g.p[VaGenerator::mix] = unitsToNormalised(VaGenerator::descriptor().params[VaGenerator::mix], 0.67f);
        g.level = 1.0f;
        Envelope::Parameters held;
        held.attack = 0.002f;
        held.decay = 0.1f;
        held.sustain = 1.0f;
        held.release = 0.01f;
        s.voice.envelopes = { held, held, held };
        return s;
    }

    /** The layer's output, and the first voice's pitch at every 16 host samples. */
    struct Played
    {
        std::vector<float> left;
        std::vector<float> pitch;
    };

    Played play(const PartSettings& settings, double seconds, const std::vector<Hit>& hits)
    {
        auto part = std::make_unique<Part>();
        part->prepare(kRate, 512, 1);
        constexpr int block = 16;
        const int total = static_cast<int>(seconds * kRate);
        Played out { std::vector<float>(static_cast<std::size_t>(total)), {} };
        std::vector<float> right(block);
        for (int start = 0; start < total; start += block)
        {
            std::vector<EngineMidiEvent> events;
            for (const auto& h : hits)
                if (const int at = static_cast<int>(h.seconds * kRate); at >= start && at < start + block)
                    events.push_back(event(h.on ? Type::noteOn : Type::noteOff, h.note, h.velocity, at - start));
            const int n = std::min(block, total - start);
            part->render(out.left.data() + start, right.data(), n, std::span<const EngineMidiEvent>(events), settings, {});
            out.pitch.push_back(part->voiceForTesting(0).pitchForTesting());
        }
        return out;
    }

    double rms(const std::vector<float>& x, double from, double to)
    {
        double sum = 0.0;
        const auto a = static_cast<std::size_t>(from * kRate), b = static_cast<std::size_t>(to * kRate);
        for (auto i = a; i < b; ++i)
            sum += static_cast<double>(x[i]) * x[i];
        return std::sqrt(sum / static_cast<double>(b - a));
    }

    double frequency(const std::vector<float>& x, double from, double to)
    {
        std::vector<double> crossings;
        for (auto i = static_cast<std::size_t>(from * kRate) + 1; i < static_cast<std::size_t>(to * kRate); ++i)
            if (x[i - 1] < 0.0f && x[i] >= 0.0f)
                crossings.push_back(static_cast<double>(i - 1) - static_cast<double>(x[i - 1]) / static_cast<double>(x[i] - x[i - 1]));
        if (crossings.size() < 2)
            return 0.0;
        return kRate * static_cast<double>(crossings.size() - 1) / (crossings.back() - crossings.front());
    }

    double semitonesOver(double hz, int note) { return 12.0 * std::log2(hz / (440.0 * std::exp2((note - 69) / 12.0))); }

    bool same(const Played& a, const Played& b)
    {
        return a.left.size() == b.left.size() && std::memcmp(a.left.data(), b.left.data(), a.left.size() * sizeof(float)) == 0;
    }

    class AccentSlideTests final : public juce::UnitTest
    {
    public:
        AccentSlideTests() : juce::UnitTest("V3 accent and slide", "V3") {}

        void runTest() override
        {
            const std::vector<Hit> line { { 0.0, true, 48, 1.0f }, { 0.1, true, 55, 0.5f }, { 0.15, false, 48, 0.0f },
                                          { 0.3, false, 55, 0.0f }, { 0.4, true, 60, 0.9f }, { 0.5, false, 60, 0.0f },
                                          { 0.55, true, 43, 1.0f }, { 0.6, true, 67, 1.0f }, { 0.7, false, 43, 0.0f }, { 0.8, false, 67, 0.0f } };

            beginTest("Accent and Slide off play as before, sample for sample");
            {
                for (const auto mode : { PlayMode::poly, PlayMode::mono, PlayMode::legato })
                {
                    auto before = sineLayer();
                    before.playMode = mode;
                    before.voice.glideSeconds = 0.08f;
                    before.glideLegatoOnly = true;
                    before.voice.env2ToP1 = 0.1f;
                    before.voice.env2Target = env2Target::pitch;
                    auto now = before;
                    now.voice.accentThreshold = 0.3f; // a threshold alone changes nothing while Accent is 0
                    expect(same(play(before, 1.0, line), play(now, 1.0, line)), "Accent 0");
                    now.voice.accentAmount = 0.0f;
                    now.voice.slideSeconds = 0.0f;
                    expect(same(play(before, 1.0, line), play(now, 1.0, line)), "Slide 0");
                }
            }

            beginTest("an accent is louder by 1 + Accent, from its threshold");
            {
                auto s = sineLayer();
                s.voice.accentAmount = 1.0f;
                s.voice.accentThreshold = 100.0f / 127.0f;
                const auto loud = play(s, 0.4, { { 0.0, true, 60, 100.0f / 127.0f } });
                const auto plain = play(s, 0.4, { { 0.0, true, 60, 99.0f / 127.0f } });
                const double ratio = rms(loud.left, 0.1, 0.3) / rms(plain.left, 0.1, 0.3);
                expectWithinAbsoluteError(ratio, 2.0, 0.02, "+6 dB at full Accent, at the threshold");
                s.voice.accentAmount = 0.5f;
                const double half = rms(play(s, 0.4, { { 0.0, true, 60, 1.0f } }).left, 0.1, 0.3) / rms(plain.left, 0.1, 0.3);
                expectWithinAbsoluteError(half, 1.5, 0.02, "by the amount");
            }

            beginTest("an accent sends more of Env 2 where its Target points, with a shorter decay");
            {
                auto s = sineLayer();
                s.voice.accentAmount = 1.0f;
                s.voice.env2ToP1 = 0.4f; // 0.16 x 48 = 7.68 semitones through the pitch curve (0.23.0)
                s.voice.env2Target = env2Target::pitch;
                const auto plain = play(s, 0.3, { { 0.0, true, 48, 0.5f } });
                const auto loud = play(s, 0.3, { { 0.0, true, 48, 1.0f } });
                const double plainSemis = semitonesOver(frequency(plain.left, 0.1, 0.25), 48);
                const double loudSemis = semitonesOver(frequency(loud.left, 0.1, 0.25), 48);
                expectWithinAbsoluteError(plainSemis, 7.68, 0.1, "EG int as before");
                expectWithinAbsoluteError(loudSemis, 7.68 * 3.0, 0.3, "tripled at full Accent");

                auto d = s;
                d.voice.envelopes[1].decay = 1.0f;
                d.voice.envelopes[1].sustain = 0.0f;
                const double plainLate = semitonesOver(frequency(play(d, 0.7, { { 0.0, true, 48, 0.5f } }).left, 0.45, 0.6), 48);
                const double loudLate = semitonesOver(frequency(play(d, 0.7, { { 0.0, true, 48, 1.0f } }).left, 0.45, 0.6), 48);
                logMessage("Accent's decay: half a second in, " + juce::String(plainLate, 2) + " semitones on a plain note, "
                           + juce::String(loudLate, 2) + " on an accent with three times the dose");
                expect(loudLate < plainLate, "the accent's envelope has fallen further");
            }

            beginTest("close accents build up, and fall back when they stop");
            {
                auto s = sineLayer();
                s.voice.accentAmount = 1.0f;
                s.voice.env2ToP1 = 0.2f; // 0.04 through the pitch curve (0.23.0): 1.92 semitones
                s.voice.env2Target = env2Target::pitch;
                std::vector<Hit> hits;
                for (int k = 0; k < 4; ++k)
                {
                    hits.push_back({ 0.15 * k, true, 48, 1.0f });
                    hits.push_back({ 0.15 * k + 0.12, false, 48, 0.0f });
                }
                hits.push_back({ 2.5, true, 48, 1.0f });
                hits.push_back({ 2.62, false, 48, 0.0f });
                const auto played = play(s, 2.7, hits);
                std::vector<double> semis;
                for (const double at : { 0.0, 0.15, 0.3, 0.45, 2.5 })
                    semis.push_back(semitonesOver(frequency(played.left, at + 0.04, at + 0.11), 48));
                logMessage("Accent build-up, semitones: " + juce::String(semis[0], 2) + ", " + juce::String(semis[1], 2) + ", "
                           + juce::String(semis[2], 2) + ", " + juce::String(semis[3], 2) + "; after two seconds " + juce::String(semis[4], 2));
                expect(semis[1] > semis[0] + 0.1 && semis[2] > semis[1] + 0.05 && semis[3] > semis[2], "each opens a little further");
                expect(semis[3] < semis[0] * 1.5 * 1.02, "never past half again");
                expectWithinAbsoluteError(semis[4], semis[0], 0.05, "back where it started");
            }

            beginTest("a slid-into note brings its accent");
            {
                auto s = sineLayer();
                s.playMode = PlayMode::legato;
                s.voice.accentAmount = 1.0f;
                const auto played = play(s, 0.6, { { 0.0, true, 48, 0.5f }, { 0.3, true, 50, 1.0f } });
                expectWithinAbsoluteError(rms(played.left, 0.35, 0.55) / rms(played.left, 0.1, 0.28), 2.0, 0.05, "louder after the slide");
            }

            beginTest("Slide: a fixed time for a semitone and an octave, only into an overlapping note, Glide for the rest");
            {
                const auto timeToArrive = [](const Played& p, double from, float target)
                {
                    const auto first = static_cast<std::size_t>(from * kRate / 16.0);
                    for (auto i = first; i < p.pitch.size(); ++i)
                        if (std::abs(p.pitch[i] - target) < 1.0e-4f)
                            return static_cast<double>(i + 1 - first) * 16.0 / kRate;
                    return 99.0;
                };
                for (const auto mode : { PlayMode::legato, PlayMode::mono })
                {
                    auto s = sineLayer();
                    s.playMode = mode;
                    s.voice.slideSeconds = 0.06f;
                    s.voice.glideSeconds = 0.5f; // Glide's own, by rate, slower down
                    s.voice.glideByRate = true;
                    s.voice.glideDownFactor = 2.0f;
                    const double semitone = timeToArrive(play(s, 0.5, { { 0.0, true, 48, 0.8f }, { 0.2, true, 49, 0.8f } }), 0.2, 49.0f);
                    const double octave = timeToArrive(play(s, 0.5, { { 0.0, true, 60, 0.8f }, { 0.2, true, 48, 0.8f } }), 0.2, 48.0f);
                    logMessage("Slide of 60 ms: a semitone in " + juce::String(semitone * 1000.0, 2) + " ms, an octave down in " + juce::String(octave * 1000.0, 2));
                    expectWithinAbsoluteError(semitone, 0.06, 0.0015, "a semitone in the slide's time");
                    expectWithinAbsoluteError(octave, 0.06, 0.0015, "an octave down in the same time");
                    // a note after the last was let go: Glide's, not the slide's (an octave by rate in 0.5 s)
                    const double apart = timeToArrive(play(s, 1.0, { { 0.0, true, 48, 0.8f }, { 0.1, false, 48, 0.0f }, { 0.12, true, 60, 0.8f } }), 0.12, 60.0f);
                    expectWithinAbsoluteError(apart, 0.5, 0.01, "Glide rules a note that does not overlap");
                    s.voice.glideSeconds = 0.0f;
                    const double jump = timeToArrive(play(s, 1.0, { { 0.0, true, 48, 0.8f }, { 0.1, false, 48, 0.0f }, { 0.12, true, 60, 0.8f } }), 0.12, 60.0f);
                    expect(jump < 0.004, "no glide at all: no slide into a note that does not overlap");
                }
            }

            beginTest("a Matrix row moves the Accent amount");
            {
                // CoolSynth 0.23.0: Accent at 0, a row from velocity to Accent at 100 %: a note at full velocity plays
                // as Accent 100 % would, one below the threshold plays plain
                auto routed = sineLayer();
                routed.voice.matrix.add({ ModSource::velocity, modDestination::accent, 1.0f, ModSource::none, ModCurve::linear });
                auto knob = sineLayer();
                knob.voice.accentAmount = 1.0f;
                const auto byRow = play(routed, 0.4, { { 0.0, true, 60, 1.0f } });
                const auto byKnob = play(knob, 0.4, { { 0.0, true, 60, 1.0f } });
                const auto plain = play(routed, 0.4, { { 0.0, true, 60, 0.5f } });
                const double ratio = rms(byRow.left, 0.1, 0.3) / rms(plain.left, 0.1, 0.3);
                logMessage("Accent by a Matrix row: " + juce::String(20.0 * std::log10(ratio), 2) + " dB over a plain note");
                expectWithinAbsoluteError(ratio, 2.0, 0.02, "as Accent 100 %");
                expectWithinAbsoluteError(rms(byRow.left, 0.1, 0.3), rms(byKnob.left, 0.1, 0.3), 1.0e-3, "the same as the knob");
                expectWithinAbsoluteError(rms(plain.left, 0.1, 0.3), rms(play(sineLayer(), 0.4, { { 0.0, true, 60, 0.5f } }).left, 0.1, 0.3), 1.0e-6,
                                          "below the threshold: plain");
            }

            beginTest("a Matrix row moves the Slide time");
            {
                const auto timeToArrive = [](const Played& p, double from, float target)
                {
                    const auto first = static_cast<std::size_t>(from * kRate / 16.0);
                    for (auto i = first; i < p.pitch.size(); ++i)
                        if (std::abs(p.pitch[i] - target) < 1.0e-4f)
                            return static_cast<double>(i + 1 - first) * 16.0 / kRate;
                    return 99.0;
                };
                // Slide at 0, a row from velocity: at velocity 1 the knob's position sqrt(0.06 / 0.5), so 60 ms
                auto s = sineLayer();
                s.playMode = PlayMode::legato;
                s.voice.matrix.add({ ModSource::velocity, modDestination::slide, std::sqrt(0.06f / 0.5f), ModSource::none, ModCurve::linear });
                const double slid = timeToArrive(play(s, 0.5, { { 0.0, true, 48, 1.0f }, { 0.2, true, 60, 1.0f } }), 0.2, 60.0f);
                logMessage("Slide by a Matrix row: an octave in " + juce::String(slid * 1000.0, 2) + " ms");
                expectWithinAbsoluteError(slid, 0.06, 0.002, "the row's time");
                auto knob = sineLayer();
                knob.playMode = PlayMode::legato;
                knob.voice.slideSeconds = 0.2f;
                knob.voice.matrix.add({ ModSource::velocity, modDestination::slide, -1.0f, ModSource::none, ModCurve::linear });
                const double none = timeToArrive(play(knob, 0.5, { { 0.0, true, 48, 1.0f }, { 0.2, true, 60, 1.0f } }), 0.2, 60.0f);
                expect(none < 0.004, "a row that takes the slide to 0: no slide, Glide's (none here): " + juce::String(none * 1000.0, 2) + " ms");
            }

            beginTest("a step with its accent on plays the note in it accented");
            {
                // CoolSynth 0.23.0: the step sequencer's first step accented; at 120 BPM in sixteenths a step is 125 ms
                auto s = sineLayer();
                s.voice.accentAmount = 1.0f;
                s.step.accents[0] = true;
                s.step.retrigger = false; // runs on from the start, so the second note after silence is in step 2
                s.arp.internalTempoBpm = 120.0f;
                const auto played = play(s, 0.6, { { 0.0, true, 60, 0.5f }, { 0.1, false, 60, 0.0f }, { 0.15, true, 60, 0.5f },
                                                   { 0.25, false, 60, 0.0f } });
                const double ratio = rms(played.left, 0.03, 0.09) / rms(played.left, 0.18, 0.24);
                logMessage("a note in an accented step against one in the next: " + juce::String(20.0 * std::log10(ratio), 2) + " dB");
                expectWithinAbsoluteError(ratio, 2.0, 0.03, "the first step's note accented, the second's plain");
                auto off = s;
                off.step.accents[0] = false;
                const auto plainToo = play(off, 0.6, { { 0.0, true, 60, 0.5f }, { 0.1, false, 60, 0.0f } });
                expectWithinAbsoluteError(rms(plainToo.left, 0.03, 0.09), rms(played.left, 0.18, 0.24), 1.0e-3, "no accent: plain");
            }
        }
    };

    static DiodeFilterTests diodeFilterTests;
    static AccentSlideTests accentSlideTests;
}
