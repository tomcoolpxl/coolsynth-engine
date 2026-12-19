#include <juce_core/juce_core.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "synth/HalfBand2x.h"
#include "synth/v3/EngineV3.h"
#include "synth/v3/VoiceCost.h"

/*
    CoolSynth 0.27.0: the Quality setting's High step (the voices at twice Standard's rate, the Drive effect at 4x) and
    each layer's envelope follower, a layer-wide source that listens to this layer or the other one.
*/
namespace
{
    using namespace coolsynth::synth::v3;
    using Wave = VaGenerator::Wave;
    using Type = coolsynth::synth::EngineMidiEventType;

    constexpr double kRate = 48000.0;
    constexpr double kPi = 3.14159265358979323846;

    float vaNorm(int param, float units) { return unitsToNormalised(VaGenerator::descriptor().params[static_cast<std::size_t>(param)], units); }

    PartSettings layer(Wave wave, float attack, float release)
    {
        PartSettings s;
        auto& g = s.voice.generators[0];
        g.type = generatorType::va;
        g.p[VaGenerator::shape] = vaNorm(VaGenerator::shape, static_cast<float>(wave));
        g.p[VaGenerator::pulseWidth] = vaNorm(VaGenerator::pulseWidth, 0.5f);
        g.p[VaGenerator::unison] = 0.0f;
        g.p[VaGenerator::mix] = vaNorm(VaGenerator::mix, 0.67f);
        g.level = 1.0f;
        Envelope::Parameters e;
        e.attack = attack;
        e.decay = 0.1f;
        e.sustain = 1.0f;
        e.release = release;
        s.voice.envelopes = { e, e, e };
        return s;
    }

    EngineMidiEvent note(Type type, int number, int offset)
    {
        EngineMidiEvent e;
        e.type = type;
        e.sampleOffset = offset;
        e.noteNumber = static_cast<std::uint8_t>(number);
        e.value = type == Type::noteOn ? 0.9f : 0.0f;
        return e;
    }

    /** Events at absolute samples, handed out block by block with offsets from each block's start. */
    using Timed = std::vector<std::pair<int, EngineMidiEvent>>;

    std::vector<float> renderEngine(EngineV3& engine, const EngineSettings& settings, const Timed& timed, int samples, int block)
    {
        std::vector<float> out(static_cast<std::size_t>(2 * samples));
        juce::AudioBuffer<float> buffer(2, block);
        std::vector<EngineMidiEvent> events;
        for (int start = 0; start < samples; start += block)
        {
            const int n = std::min(block, samples - start);
            events.clear();
            for (const auto& [at, e] : timed)
                if (at >= start && at < start + n)
                {
                    auto moved = e;
                    moved.sampleOffset = at - start;
                    events.push_back(moved);
                }
            juce::AudioBuffer<float> view(buffer.getArrayOfWritePointers(), 2, n);
            view.clear();
            engine.render(view, events, settings);
            for (int i = 0; i < n; ++i)
            {
                out[static_cast<std::size_t>(2 * (start + i))] = view.getSample(0, i);
                out[static_cast<std::size_t>(2 * (start + i) + 1)] = view.getSample(1, i);
            }
        }
        return out;
    }

    std::unique_ptr<EngineV3> makeEngine(bool high, int block, bool multiCore = false)
    {
        auto engine = std::make_unique<EngineV3>();
        engine->setHighQuality(high);
        engine->setMultiCore(multiCore);
        engine->prepare(kRate, block, 2);
        return engine;
    }

    /** Layer A a short saw; layer B a held sine whose VCA its follower, listening to A, pulls down; A's own follower opens
        its cutoff. Layer A at -50 dB in the output, so the output is B's. */
    EngineSettings duckingSound()
    {
        EngineSettings s;
        s.parts[0] = layer(Wave::saw, 0.002f, 0.02f);
        auto& ladder = s.parts[0].voice.processors[0];
        ladder.type = processorType::ladder;
        ladder.p[LadderProcessor::cutoff] = 0.4f;
        s.parts[0].voice.matrix.add({ ModSource::follower, modDestination::processorParameter(0, LadderProcessor::cutoff), 0.4f });
        s.parts[0].follower = { FollowerSettings::thisLayer, 0.005f, 0.1f, 6.0f };
        s.parts[1] = layer(Wave::sine, 0.002f, 2.0f);
        s.parts[1].voice.matrix.add({ ModSource::follower, modDestination::vca, -1.0f });
        s.parts[1].follower = { FollowerSettings::otherLayer, 0.002f, 0.05f, 12.0f };
        s.mix[0].levelDb = -50.0f; // above silentLevelDb, where a layer stops playing
        return s;
    }

    double rmsDb(const std::vector<float>& x, int from, int to)
    {
        double sum = 0.0;
        for (int i = from; i < to; ++i)
            sum += static_cast<double>(x[static_cast<std::size_t>(2 * i)]) * x[static_cast<std::size_t>(2 * i)];
        return 10.0 * std::log10(sum / std::max(1, to - from) + 1.0e-20);
    }

    /** The share of a stretch's energy (dB) away from the harmonics of f0, 50 Hz to 20 kHz in 5 Hz steps, Hann window:
        what folded down. */
    double foldedDb(const std::vector<float>& stereo, int from, int length, double f0)
    {
        double folded = 0.0, total = 0.0;
        for (double hz = 50.0; hz < 20000.0; hz += 5.0)
        {
            double re = 0.0, im = 0.0;
            for (int i = 0; i < length; ++i)
            {
                const double w = 0.5 - 0.5 * std::cos(2.0 * kPi * i / (length - 1));
                const double x = w * stereo[static_cast<std::size_t>(2 * (from + i))];
                re += x * std::cos(2.0 * kPi * hz * i / kRate);
                im -= x * std::sin(2.0 * kPi * hz * i / kRate);
            }
            const double e = re * re + im * im;
            total += e;
            const double k = std::round(hz / f0);
            if (std::abs(hz - k * f0) > 40.0)
                folded += e;
        }
        return 10.0 * std::log10(folded / std::max(total, 1.0e-30));
    }
}

class V3QualityFollowerTests final : public juce::UnitTest
{
public:
    V3QualityFollowerTests() : juce::UnitTest("V3 quality and follower", "V3") {}

    void runTest() override
    {
        beginTest("high_quality_runs_the_voices_at_twice_standards_rate");
        {
            expectEquals(Part::oversampleFor(44100.0, false), 2);
            expectEquals(Part::oversampleFor(48000.0, false), 2);
            expectEquals(Part::oversampleFor(96000.0, false), 1);
            expectEquals(Part::oversampleFor(48000.0, true), 4);
            expectEquals(Part::oversampleFor(96000.0, true), 2);
            expectEquals(Part::oversampleFor(192000.0, true), 1);
            auto standard = makeEngine(false, 256);
            auto high = makeEngine(true, 256);
            expectEquals(standard->partForTesting().oversampling(), 2);
            expectEquals(high->partForTesting().oversampling(), 4);
            expect(high->highQualityPrepared() && ! standard->highQualityPrepared());
            logMessage("latency at 48 kHz: Standard " + juce::String(standard->getLatencySamples()) + ", High "
                       + juce::String(high->getLatencySamples()) + " samples");
            expect(std::abs(high->getLatencySamples() - standard->getLatencySamples()) <= 2, "within two samples of Standard's");
        }

        beginTest("the_4x_decimator_passes_the_band_and_stops_what_would_fold");
        {
            const auto levelOf = [](double hz)
            {
                coolsynth::synth::HalfBandDecimator4x d;
                double in = 0.0, out = 0.0;
                constexpr double rate4 = 4.0 * kRate;
                for (int k = 0; k < 24000; ++k)
                {
                    float four[4];
                    for (int j = 0; j < 4; ++j)
                    {
                        four[j] = static_cast<float>(std::sin(2.0 * kPi * hz * (4 * k + j) / rate4));
                        if (k >= 4000)
                            in += static_cast<double>(four[j]) * four[j] / 4.0;
                    }
                    const float y = d.process(four);
                    if (k >= 4000)
                        out += static_cast<double>(y) * y;
                }
                return 10.0 * std::log10(out / in);
            };
            const double pass = levelOf(10000.0), edge = levelOf(19000.0);
            logMessage("4x down: 10 kHz " + juce::String(pass, 3) + " dB, 19 kHz " + juce::String(edge, 3) + " dB, 30 kHz "
                       + juce::String(levelOf(30000.0), 1) + " dB, 60 kHz " + juce::String(levelOf(60000.0), 1) + " dB, 80 kHz "
                       + juce::String(levelOf(80000.0), 1) + " dB");
            expectWithinAbsoluteError(pass, 0.0, 0.05);
            expectWithinAbsoluteError(edge, 0.0, 0.1);
            for (const double hz : { 30000.0, 50000.0, 70000.0, 80000.0, 90000.0 })
                expectLessThan(levelOf(hz), -90.0, juce::String(hz / 1000.0, 0) + " kHz, which would fold, stopped");
        }

        beginTest("high_plays_a_driven_saw_as_loud_with_less_folded_down");
        {
            EngineSettings s;
            s.parts[0] = layer(Wave::saw, 0.002f, 0.05f);
            auto& drive = s.parts[0].voice.processors[0];
            drive.type = processorType::drive;
            drive.p[DriveProcessor::drive] = 0.9f;
            drive.p[DriveProcessor::mix] = 1.0f;
            drive.p[DriveProcessor::tone] = 1.0f;
            const Timed timed { { 0, note(Type::noteOn, 93, 0) } }; // A6, 1760 Hz
            const int samples = 36000;
            auto standard = makeEngine(false, 256);
            auto high = makeEngine(true, 256);
            const auto a = renderEngine(*standard, s, timed, samples, 256);
            const auto b = renderEngine(*high, s, timed, samples, 256);
            const double levelA = rmsDb(a, 12000, samples), levelB = rmsDb(b, 12000, samples);
            const double foldedA = foldedDb(a, 12000, 8192, 1760.0), foldedB = foldedDb(b, 12000, 8192, 1760.0);
            logMessage("driven saw at A6: Standard " + juce::String(levelA, 2) + " dB, folded " + juce::String(foldedA, 1) + " dB; High "
                       + juce::String(levelB, 2) + " dB, folded " + juce::String(foldedB, 1) + " dB");
            expectWithinAbsoluteError(levelB, levelA, 0.5);
            expectLessThan(foldedB, foldedA, "less folded down at High");
        }

        beginTest("the_follower_rises_and_falls_at_its_attack_and_release");
        {
            EnvelopeFollower f;
            constexpr int cell = 16;
            f.prepare(kRate, cell);
            FollowerSettings s { FollowerSettings::thisLayer, 0.01f, 0.1f, 0.0f };
            const int cellsPerMs = static_cast<int>(kRate / 1000.0) / cell; // 3
            for (int c = 0; c < 10 * cellsPerMs; ++c)
                f.endCell(0.5f, s);
            expectWithinAbsoluteError(f.levelForTesting(), 0.5f * (1.0f - std::exp(-1.0f)), 0.01f); // one attack time in
            for (int c = 0; c < 290 * cellsPerMs; ++c)
                f.endCell(0.5f, s);
            const float top = f.levelForTesting();
            expectWithinAbsoluteError(top, 0.5f, 0.001f);
            for (int c = 0; c < 100 * cellsPerMs; ++c)
                f.endCell(0.0f, s);
            expectWithinAbsoluteError(f.levelForTesting(), top * std::exp(-1.0f), 0.01f); // one release time out
            s.gainDb = 6.0f;
            expectWithinAbsoluteError(f.value(s), f.levelForTesting() * 1.9953f, 0.001f);
            s.gainDb = 24.0f;
            f.endCell(1.0f, s);
            expectEquals(f.value(s), 1.0f, "held to 1");
            f.endCell(std::numeric_limits<float>::quiet_NaN(), s);
            expect(std::isfinite(f.levelForTesting()), "a broken sample never sticks");
        }

        beginTest("layer_b_ducks_under_layer_a");
        {
            auto engine = makeEngine(false, 256);
            const auto s = duckingSound();
            expect(SoundUnit::readsFollower(s.parts[0]) && SoundUnit::readsFollower(s.parts[1]));
            expect(! SoundUnit::readsFollower(layer(Wave::saw, 0.01f, 0.1f)), "a layer without it");
            const Timed timed { { 0, note(Type::noteOn, 60, 0) }, { 14400, note(Type::noteOff, 60, 0) } };
            const auto out = renderEngine(*engine, s, timed, 48000, 256);
            const double ducked = rmsDb(out, 4800, 12000), open = rmsDb(out, 24000, 30000);
            logMessage("layer B while A plays " + juce::String(ducked, 1) + " dB, after A ends " + juce::String(open, 1) + " dB");
            expectLessThan(ducked, open - 6.0, "B at least 6 dB under while A plays");
        }

        beginTest("the_hosts_block_size_never_changes_a_sound_with_a_follower");
        {
            // Notes at odd places, both qualities, Multicore on and off: blocks of 17 and of 256. The follower itself moves
            // on its own grid, so a follower on a layer's level is bit for bit at any block. A filter's cutoff ramps across
            // a voice cell and, when the host's block cuts that cell, starts its step again from where it stopped (Module.h,
            // rampLength; twelve modules, since TODO 50): the last bits then differ with any source that moves it, a layer
            // LFO just as the follower. Changing that would change the last bits of every saved sound, so it stays (D626);
            // here those cases are held to rounding, under -120 dB (measured: a layer LFO 6e-8, the follower on a cutoff
            // 6e-8, both followers, one reading its own layer's filter so the rounding comes round, 2.7e-7).
            const Timed timed { { 5, note(Type::noteOn, 60, 0) }, { 3001, note(Type::noteOn, 67, 0) }, { 9000, note(Type::noteOff, 60, 0) },
                                { 12345, note(Type::noteOff, 67, 0) }, { 15000, note(Type::noteOn, 64, 0) }, { 20000, note(Type::noteOff, 64, 0) } };
            const auto compare = [&](const EngineSettings& s, bool high, bool multi, const juce::String& what, bool exact) -> float
            {
                auto big = makeEngine(high, 256, multi);
                auto small = makeEngine(high, 256, multi);
                const auto a = renderEngine(*big, s, timed, 30000, 256);
                const auto b = renderEngine(*small, s, timed, 30000, 17);
                int differ = 0, first = -1;
                float most = 0.0f;
                for (std::size_t i = 0; i < a.size(); ++i)
                    if (a[i] != b[i])
                    {
                        if (first < 0)
                            first = static_cast<int>(i / 2);
                        ++differ;
                        most = std::max(most, std::abs(a[i] - b[i]));
                    }
                const auto label = what + (high ? ", High" : ", Standard") + (multi ? ", Multicore on" : ", Multicore off");
                logMessage(label + ": " + juce::String(differ) + " samples differ, the first at " + juce::String(first) + ", at most "
                           + juce::String(most, 8));
                if (exact)
                    expectEquals(differ, 0, label);
                else
                    expect(most < 1.0e-6f, label + ": rounding only, under -120 dB");
                expect(rmsDb(a, 1000, 9000) > -60.0, "it plays");
                return most;
            };
            for (const bool high : { false, true })
            {
                auto unrouted = duckingSound(); // the control: the same sound without the followers read
                unrouted.parts[0].voice.matrix = {};
                unrouted.parts[1].voice.matrix = {};
                compare(unrouted, high, false, "no follower read", true);
                auto lfo = duckingSound(); // the same routings from a layer LFO
                for (auto& part : lfo.parts)
                    for (int i = 0; i < part.voice.matrix.count; ++i)
                        part.voice.matrix.slots[static_cast<std::size_t>(i)].source = ModSource::glfo1;
                (void) compare(lfo, high, false, "a layer LFO in their place", false);
                auto followVca = duckingSound();
                followVca.parts[0].voice.matrix = {};
                for (const bool multi : { false, true })
                    (void) compare(followVca, high, multi, "the follower to B's level", true);
                auto followCutoff = duckingSound();
                followCutoff.parts[1].voice.matrix = {};
                (void) compare(followCutoff, high, false, "the follower to A's cutoff", false);
                for (const bool multi : { false, true })
                    (void) compare(duckingSound(), high, multi, "both followers read", false);
            }
        }

        beginTest("a_layer_without_a_follower_renders_as_before");
        {
            // Unrouted, the follower moves (the panel's tile) and nothing hears it: the same with its settings changed.
            EngineSettings plain;
            plain.parts[0] = layer(Wave::saw, 0.002f, 0.05f);
            auto other = plain;
            other.parts[0].follower = { FollowerSettings::otherLayer, 0.5f, 3.0f, 20.0f };
            const Timed timed { { 0, note(Type::noteOn, 57, 0) } };
            auto e1 = makeEngine(false, 256);
            auto e2 = makeEngine(false, 256);
            const auto a = renderEngine(*e1, plain, timed, 9600, 256);
            const auto b = renderEngine(*e2, other, timed, 9600, 256);
            expect(a == b, "bit for bit");
            expectGreaterThan(e1->unitForTesting(0).followerValueForTesting(0), 0.0f, "its follower moves");
        }

        beginTest("the_voice_cap_charges_the_pieces_and_stays_at_standards_price");
        {
            auto s = duckingSound();
            const std::array<bool, partCount> active { true, true };
            const std::array<int, partCount> wanted { 16, 16 };
            voiceCost::Costs costs = voiceCost::measured;
            costs.followerPieces = 5.0f;
            const auto with = voiceCost::cap(s, active, wanted, kRate, costs);
            s.parts[0].voice.matrix = {};
            s.parts[1].voice.matrix = {};
            const auto without = voiceCost::cap(s, active, wanted, kRate, costs);
            expect(with[0] + with[1] < without[0] + without[1], "fewer voices while the pieces cost more");
        }
    }
};

static V3QualityFollowerTests v3QualityFollowerTests;
