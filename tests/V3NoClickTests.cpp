#include <juce_audio_formats/juce_audio_formats.h>
#include <juce_core/juce_core.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "synth/v3/EngineV3.h"
#include "TestSampleLibrary.h"

/*
    The engine never clicks on its own (CoolSynth's D430, docs/design/interface-packages/ENGINE-CLICK-FIXES.md): every
    way a value that reaches the output can jump, where it is the engine's and not a sound's own extreme setting. Built
    up chunk by chunk with the click fixes.
*/
namespace
{
    using namespace coolsynth::synth::v3;
    using Wave = VaGenerator::Wave;
    using Type = coolsynth::synth::EngineMidiEventType;

    constexpr double kRate = 48000.0;

    EngineMidiEvent event(Type type, int note = 0, float value = 1.0f)
    {
        EngineMidiEvent e;
        e.type = type;
        e.noteNumber = static_cast<std::uint8_t>(note);
        e.value = value;
        return e;
    }

    EngineMidiEvent on(int note, float velocity = 0.8f) { return event(Type::noteOn, note, velocity); }
    EngineMidiEvent off(int note) { return event(Type::noteOff, note, 0.0f); }
    EngineMidiEvent pedal(bool down) { return event(Type::sustainPedal, 0, down ? 1.0f : 0.0f); }

    std::unique_ptr<Part> makePart()
    {
        auto part = std::make_unique<Part>();
        part->prepare(kRate, 512, 1);
        return part;
    }

    /** One step of a played line: `samples` rendered in host blocks of `block`, `events` at its first sample. */
    struct Step
    {
        int samples;
        std::vector<EngineMidiEvent> events;
    };

    std::vector<float> play(Part& part, const PartSettings& settings, const std::vector<Step>& steps, int block)
    {
        std::vector<float> out;
        std::vector<float> left(static_cast<std::size_t>(block)), right(static_cast<std::size_t>(block));
        for (const auto& step : steps)
            for (int done = 0; done < step.samples; done += block)
            {
                const int n = std::min(block, step.samples - done);
                std::fill(left.begin(), left.end(), 0.0f);
                std::fill(right.begin(), right.end(), 0.0f);
                const auto events = done == 0 ? std::span<const EngineMidiEvent>(step.events) : std::span<const EngineMidiEvent>();
                part.render(left.data(), right.data(), n, events, settings, {});
                out.insert(out.end(), left.begin(), left.begin() + n);
            }
        return out;
    }

    /** The band above 3 kHz: a fourth-order Butterworth high-pass (two RBJ biquads). */
    std::vector<double> highBand(const std::vector<float>& x)
    {
        struct Biquad
        {
            double b0, b1, b2, a1, a2, x1 = 0, x2 = 0, y1 = 0, y2 = 0;
            double run(double v)
            {
                const double y = b0 * v + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
                x2 = x1; x1 = v; y2 = y1; y1 = y;
                return y;
            }
        };
        const auto highPass = [](double q)
        {
            const double w = 2.0 * juce::MathConstants<double>::pi * 3000.0 / kRate, alpha = std::sin(w) / (2.0 * q), a0 = 1.0 + alpha;
            return Biquad { (1.0 + std::cos(w)) / 2.0 / a0, -(1.0 + std::cos(w)) / a0, (1.0 + std::cos(w)) / 2.0 / a0,
                            -2.0 * std::cos(w) / a0, (1.0 - alpha) / a0 };
        };
        Biquad one = highPass(0.5412), two = highPass(1.3066);
        std::vector<double> band(x.size());
        for (std::size_t i = 0; i < x.size(); ++i)
            band[i] = two.run(one.run(x[i]));
        return band;
    }

    /** The loudest millisecond of a band in [from, to), dBFS. */
    double loudestMs(const std::vector<double>& band, std::size_t from, std::size_t to)
    {
        constexpr std::size_t ms = 48;
        double loudest = 1.0e-30;
        for (std::size_t s = from; s + ms <= std::min(to, band.size()); s += ms / 4)
        {
            double sum = 0.0;
            for (std::size_t i = s; i < s + ms; ++i)
                sum += band[i] * band[i];
            loudest = std::max(loudest, sum / static_cast<double>(ms));
        }
        return 10.0 * std::log10(loudest);
    }

    int at(double seconds) { return static_cast<int>(std::lround(seconds * kRate)); }
    std::size_t ix(double seconds) { return static_cast<std::size_t>(std::lround(seconds * kRate)); }

    // ---- Envelope restarts -----------------------------------------------------------------------------------------

    enum class Route { env2OnCutoff, env3OnLevel };

    /** A 55 Hz saw through a 600 Hz ladder; env2 (on the cutoff) or env3 (on the level) at attack 0, falling over
        150 ms; the amplifier 2 ms up, 300 ms down. */
    PartSettings restartSound(Route route, PlayMode mode)
    {
        PartSettings s;
        s.playMode = mode;
        auto& g = s.voice.generators[0];
        g.type = generatorType::va;
        const auto& va = VaGenerator::descriptor();
        for (int i = 0; i < va.usedParams; ++i)
            g.p[static_cast<std::size_t>(i)] = unitsToNormalised(va.params[static_cast<std::size_t>(i)], va.params[static_cast<std::size_t>(i)].def);
        g.p[VaGenerator::shape] = unitsToNormalised(va.params[VaGenerator::shape], static_cast<float>(Wave::saw));
        g.p[VaGenerator::unison] = 0.0f;
        g.level = route == Route::env3OnLevel ? 0.0f : 0.8f;
        auto& p1 = s.voice.processors[0];
        p1.type = processorType::ladder;
        const auto& ladder = LadderProcessor::descriptor();
        for (int i = 0; i < ladder.usedParams; ++i)
            p1.p[static_cast<std::size_t>(i)] = unitsToNormalised(ladder.params[static_cast<std::size_t>(i)], ladder.params[static_cast<std::size_t>(i)].def);
        p1.p[LadderProcessor::cutoff] = unitsToNormalised(ladder.params[LadderProcessor::cutoff], 600.0f);
        p1.p[LadderProcessor::resonance] = 0.0f;

        Envelope::Parameters amp;
        amp.attack = 0.002f;
        amp.decay = 0.1f;
        amp.sustain = 1.0f;
        amp.release = 0.3f;
        Envelope::Parameters snap;
        snap.attack = 0.0f;
        snap.decay = 0.15f;
        snap.sustain = route == Route::env3OnLevel ? 0.3f : 0.0f;
        snap.release = 0.05f;
        s.voice.envelopes = { amp, snap, snap };
        if (route == Route::env2OnCutoff)
            s.voice.env2ToP1 = 0.4f;
        else
        {
            MatrixSlot level;
            level.source = ModSource::env3;
            level.destination = modDestination::generator(0, modDestination::generatorField::level);
            level.amount = 0.8f;
            s.voice.matrix.add(level);
        }
        return s;
    }

    /** The same saw in the Kit mode, every note on its one voice (the 808 kit sources that it was made for left the
        synth's engine, D593; a sound saved in Kit still plays so). */
    PartSettings kitSound(Route route)
    {
        return restartSound(route, PlayMode::kit);
    }

    // ---- Pitch moves -----------------------------------------------------------------------------------------------

    /** One generator at its defaults and nothing after it, the amplifier 2 ms up and open; no glide. */
    PartSettings plainSound(int type, PlayMode mode)
    {
        PartSettings s;
        s.playMode = mode;
        auto& g = s.voice.generators[0];
        g.type = type;
        const auto& d = GeneratorSlot::typeTable().descriptor(type);
        for (int i = 0; i < d.usedParams; ++i)
            g.p[static_cast<std::size_t>(i)] = unitsToNormalised(d.params[static_cast<std::size_t>(i)], d.params[static_cast<std::size_t>(i)].def);
        g.level = 0.5f;
        Envelope::Parameters amp;
        amp.attack = 0.002f;
        amp.decay = 0.1f;
        amp.sustain = 1.0f;
        amp.release = 0.3f;
        s.voice.envelopes[0] = amp;
        return s;
    }

    PartSettings sineSound(PlayMode mode)
    {
        auto s = plainSound(generatorType::va, mode);
        const auto& va = VaGenerator::descriptor();
        auto& g = s.voice.generators[0];
        g.p[VaGenerator::shape] = unitsToNormalised(va.params[VaGenerator::shape], static_cast<float>(Wave::sine));
        g.p[VaGenerator::unison] = 0.0f;
        return s;
    }

    /** The largest step from one sample to the next in [from, to). */
    double largestStep(const std::vector<float>& x, std::size_t from, std::size_t to)
    {
        double largest = 0.0;
        for (std::size_t i = std::max<std::size_t>(from, 1); i < std::min(to, x.size()); ++i)
            largest = std::max(largest, std::abs(static_cast<double>(x[i]) - x[i - 1]));
        return largest;
    }

    /** The largest second difference in [from, to): how sharply the wave turns. */
    double sharpestTurn(const std::vector<float>& x, std::size_t from, std::size_t to)
    {
        double sharpest = 0.0;
        for (std::size_t i = std::max<std::size_t>(from, 2); i < std::min(to, x.size()); ++i)
            sharpest = std::max(sharpest, std::abs(static_cast<double>(x[i]) - 2.0 * x[i - 1] + x[i - 2]));
        return sharpest;
    }

    // ---- LFO restarts ----------------------------------------------------------------------------------------------

    /** The sine sound with LFO 1, a sine, on the VCA at `amount` (none at 0). */
    PartSettings vcaLfoSound(PlayMode mode, float amount)
    {
        auto s = sineSound(mode);
        s.voice.lfos[0].shape = LfoShape::sine;
        if (amount != 0.0f)
        {
            MatrixSlot vca;
            vca.source = ModSource::lfo1;
            vca.destination = modDestination::vca;
            vca.amount = amount;
            s.voice.matrix.add(vca);
        }
        return s;
    }

    /** The VCA's gain per host sample: a render with the route over the same without it, where the sine is above a
        quarter of its peak. The largest change per sample in [from, to) (across a skipped stretch, its change over
        that many samples), and the gain at the last sample before `before`. */
    std::pair<double, double> vcaGainSteps(const std::vector<float>& with, const std::vector<float>& without, std::size_t from, std::size_t to,
                                           std::size_t before)
    {
        double peak = 0.0;
        for (std::size_t i = from; i < std::min(to, without.size()); ++i)
            peak = std::max(peak, std::abs(static_cast<double>(without[i])));
        double largest = 0.0, gainBefore = -1.0, previous = 0.0;
        std::size_t previousAt = 0;
        bool have = false;
        for (std::size_t i = from; i < std::min(to, without.size()); ++i)
        {
            if (std::abs(static_cast<double>(without[i])) < 0.25 * peak)
                continue;
            const double gain = static_cast<double>(with[i]) / without[i];
            if (have)
                largest = std::max(largest, std::abs(gain - previous) / static_cast<double>(i - previousAt));
            if (i < before)
                gainBefore = gain;
            previous = gain;
            previousAt = i;
            have = true;
        }
        return { largest, gainBefore };
    }

    /** A part rendered with the host's transport playing at 120 bpm, its song position at each block's start from
        `ppqAt` (seconds to quarter notes). */
    std::vector<float> playWithSong(Part& part, const PartSettings& settings, double seconds, int block, std::vector<EngineMidiEvent> first,
                                    const std::function<double(double)>& ppqAt)
    {
        std::vector<float> out;
        std::vector<float> left(static_cast<std::size_t>(block)), right(static_cast<std::size_t>(block));
        const int total = at(seconds);
        for (int done = 0; done < total; done += block)
        {
            const int n = std::min(block, total - done);
            EngineTransportInfo transport;
            transport.hostHasTempo = true;
            transport.hostHasPpq = true;
            transport.hostIsPlaying = true;
            transport.hostBpm = 120.0;
            transport.hostPpqAtBlockStart = ppqAt(static_cast<double>(done) / kRate);
            const auto events = done == 0 ? std::span<const EngineMidiEvent>(first) : std::span<const EngineMidiEvent>();
            part.render(left.data(), right.data(), n, events, settings, transport);
            out.insert(out.end(), left.begin(), left.begin() + n);
        }
        return out;
    }

    // ---- Controller smoothing --------------------------------------------------------------------------------------

    EngineMidiEvent controller(Type type, float value, int note = 0) { return event(type, note, value); }

    /** The sine sound with one route from `source` to `destination` at `amount`. */
    PartSettings routedSine(ModSource source, int destination, float amount)
    {
        auto s = sineSound(PlayMode::poly);
        MatrixSlot slot;
        slot.source = source;
        slot.destination = destination;
        slot.amount = amount;
        s.voice.matrix.add(slot);
        return s;
    }

    /** A whole engine, mono out, rendered as `play` renders a part. */
    std::vector<float> playEngine(EngineV3& engine, const EngineSettings& settings, const std::vector<Step>& steps, int block)
    {
        std::vector<float> out;
        juce::AudioBuffer<float> buffer(1, block);
        for (const auto& step : steps)
            for (int done = 0; done < step.samples; done += block)
            {
                const int n = std::min(block, step.samples - done);
                juce::AudioBuffer<float> piece(buffer.getArrayOfWritePointers(), 1, n);
                piece.clear();
                engine.render(piece, done == 0 ? std::span<const EngineMidiEvent>(step.events) : std::span<const EngineMidiEvent>(), settings);
                out.insert(out.end(), piece.getReadPointer(0), piece.getReadPointer(0) + n);
            }
        return out;
    }

    /** The time a rise or fall takes from 10 to 90 % of its travel, in samples, in [from, to). */
    double travelTime(const std::vector<double>& v, std::size_t from, std::size_t to)
    {
        const double start = v[from], end = v[std::min(to, v.size()) - 1];
        std::size_t at10 = from, at90 = from;
        bool seen10 = false;
        for (std::size_t i = from; i < std::min(to, v.size()); ++i)
        {
            const double done = (v[i] - start) / (end - start);
            if (! seen10 && done >= 0.1)
            {
                at10 = i;
                seen10 = true;
            }
            if (done < 0.9)
                at90 = i + 1;
        }
        return static_cast<double>(at90) - static_cast<double>(at10);
    }
}

class V3NoClickTests final : public juce::UnitTest
{
public:
    V3NoClickTests() : juce::UnitTest("V3 never clicks on its own", "V3") {}

    void runTest() override
    {
        envelopeRestarts();
        sustainMovedDuringTheDecay();
        softerKeyStruckAgain();
        restartAtTheEndOfARelease();
        pitchJumpsOnASoundingVoice();
        stringPickTap();
        lfoRestartOnASoundingVoice();
        songLockedLfoJumps();
        globalLfoRestartUnderEchoes();
        controllersOnAVoice();
        controllersOnAnEffect();
        macroSmoothingAtAnyBlock();
        bendSteps();
        noteStartDc();
        bypassPoints();
        sampleRestrikeVelocity();
        finishedOneShotStruckAgain();
        recordedLoopKeepsItsLevel();
        filesArrivingAndLeaving();
        modalRelevel();
    }

private:
    /** Every way a key restarts a sounding voice, env2 on a cutoff and env3 on a level at attack 0: the band above 3 kHz
        at the restart no more than 6 dB over a fresh note's start from silence (audit C1, the env2 and env3 half). */
    void envelopeRestarts()
    {
        beginTest("env2 and env3 at attack 0 climb back to a restarted note with no tick");
        for (const Route route : { Route::env2OnCutoff, Route::env3OnLevel })
        {
            const juce::String routeName = route == Route::env2OnCutoff ? "env2 on the cutoff" : "env3 on the level";
            for (const int block : { 1, 32, 512 })
            {
                // A fresh note from silence: its start's own band.
                double fresh = 0.0;
                {
                    auto part = makePart();
                    const auto x = play(*part, restartSound(route, PlayMode::poly), { { at(0.1), {} }, { at(0.5), { on(33) } } }, block);
                    fresh = loudestMs(highBand(x), ix(0.098), ix(0.112));
                }
                struct Case { const char* name; PlayMode mode; int key; bool pedal; };
                for (const Case c : { Case { "mono, a new key in the release", PlayMode::mono, 36, false },
                                      Case { "poly, the same key under the pedal", PlayMode::poly, 33, true } })
                {
                    auto part = makePart();
                    const auto settings = restartSound(route, c.mode);
                    std::vector<EngineMidiEvent> first { on(33) };
                    if (c.pedal)
                        first.insert(first.begin(), pedal(true));
                    // held 0.5 s, let go; the key 0.15 s later, the amplifier still sounding
                    const auto x = play(*part, settings, { { at(0.1), {} }, { at(0.5), first }, { at(0.15), { off(33) } }, { at(0.3), { on(c.key) } } }, block);
                    const double restart = loudestMs(highBand(x), ix(0.748), ix(0.762));
                    logMessage(routeName + ", " + c.name + ", block " + juce::String(block) + ": above 3 kHz the restart's loudest ms "
                               + juce::String(restart, 1) + " dBFS, a fresh note's start " + juce::String(fresh, 1));
                    expectLessThan(restart - fresh, 6.0, routeName + ", " + c.name + ", block " + juce::String(block));
                }
                if (block != 32)
                    continue;
                // A mono arp at 1/32: each hit after the first restarts the ringing voice. Struck
                // with the amplifier open, the saw's own edges ring through the opened filter, so the measure is the same
                // arp with the envelope's own attack at 2 ms, the straight ramp the rule allows.
                {
                    const auto arp = [&](float attack)
                    {
                        auto part = makePart();
                        auto settings = restartSound(route, PlayMode::mono);
                        settings.arp.enabled = true;
                        settings.arp.rate = coolsynth::parameters::ArpRateChoice::thirtySecond;
                        settings.voice.envelopes[1].attack = attack;
                        settings.voice.envelopes[2].attack = attack;
                        return loudestMs(highBand(play(*part, settings, { { at(0.1), {} }, { at(1.0), { on(33) } } }, block)), ix(0.15), ix(1.1));
                    };
                    const double ratchets = arp(0.0f), ownRamp = arp(0.002f);
                    logMessage(routeName + ", mono arp at 1/32: the loudest ms " + juce::String(ratchets, 1) + " dBFS, with a 2 ms attack of its own "
                               + juce::String(ownRamp, 1));
                    expectLessThan(ratchets - ownRamp, 1.0, routeName + ", arp at 1/32");
                }
                // A Kit strike on the voice still ringing, against the same strike from silence.
                {
                    auto part = makePart();
                    const auto settings = kitSound(route);
                    const auto x = play(*part, settings, { { at(0.1), {} }, { at(0.15), { on(48) } }, { at(0.3), { on(48) } } }, block);
                    auto freshKit = makePart();
                    const auto y = play(*freshKit, settings, { { at(0.25), {} }, { at(0.3), { on(48) } } }, block);
                    const double struck = loudestMs(highBand(x), ix(0.248), ix(0.262));
                    const double fromSilence = loudestMs(highBand(y), ix(0.248), ix(0.262));
                    logMessage(routeName + ", a Kit strike on a ringing drum: " + juce::String(struck, 1) + " dBFS, from silence " + juce::String(fromSilence, 1));
                    expectLessThan(struck - fromSilence, 6.0, routeName + ", Kit strike");
                }
            }
        }
    }

    /** Audit C16: the sustain moved while the decay runs. The envelope's largest step per sample stays within its own
        (the same envelope's with the sustain left alone, its attack's steepest). */
    void sustainMovedDuringTheDecay()
    {
        beginTest("a sustain moved during the decay moves the envelope without a step");
        const auto run = [](bool move)
        {
            Envelope e;
            e.setSampleRate(kRate);
            Envelope::Parameters p;
            p.attack = 0.005f;
            p.decay = 1.0f;
            p.sustain = 0.2f;
            p.release = 0.3f;
            e.setParameters(p);
            e.noteOn(1.0f);
            float previous = 0.0f, largest = 0.0f;
            for (std::size_t i = 0; i < ix(2.0); ++i)
            {
                if (move && i == ix(0.3))
                {
                    p.sustain = 0.8f;
                    e.setParameters(p);
                }
                const float v = e.getNextSample();
                largest = std::max(largest, std::abs(v - previous));
                previous = v;
            }
            return std::make_pair(largest, previous);
        };
        const auto still = run(false), moved = run(true);
        logMessage("sustain 0.2 to 0.8 at 0.3 s into a 1 s decay: largest step " + juce::String(moved.first, 5) + ", the envelope's own "
                   + juce::String(still.first, 5) + "; it settles at " + juce::String(moved.second, 3));
        expectLessThan(moved.first, still.first * 1.001f, "no step larger than the envelope's own");
        expectWithinAbsoluteError(moved.second, 0.8f, 0.001f, "and it reaches the new sustain");
    }

    /** Found at engine 05465dc: a key struck again more softly, on an envelope already above its new peak, goes to the
        decay, which at 0 drops in one sample. Its largest step stays within the attack's own steepest (2 ms). */
    void softerKeyStruckAgain()
    {
        beginTest("a softer key struck again comes down without a step");
        const auto run = [](float second, std::vector<float>* trace)
        {
            Envelope e;
            e.setSampleRate(2.0 * kRate); // a voice's rate
            e.setSmoothReattack(true);    // as env1
            Envelope::Parameters p;
            p.attack = 0.002f;
            p.decay = 0.0f;
            p.sustain = 1.0f;
            p.release = 0.3f;
            p.velocitySensitivity = 1.0f;
            e.setParameters(p);
            e.noteOn(1.0f);
            float previous = 0.0f, largest = 0.0f, attackLargest = 0.0f;
            for (std::size_t i = 0; i < 2 * ix(0.2); ++i)
            {
                if (i == 2 * ix(0.1))
                {
                    attackLargest = largest;
                    largest = 0.0f;
                    e.noteOn(second);
                }
                const float v = e.getNextSample();
                largest = std::max(largest, std::abs(v - previous));
                previous = v;
                if (trace != nullptr)
                    trace->push_back(v);
            }
            return std::make_tuple(largest, attackLargest, previous);
        };
        const auto [drop, attack, settled] = run(40.0f / 127.0f, nullptr);
        logMessage("127 then 40 at decay 0: largest step " + juce::String(drop, 5) + ", the attack's own " + juce::String(attack, 5)
                   + "; it settles at " + juce::String(settled, 3));
        expectLessThan(drop, attack, "no step larger than the attack's own");
        expectWithinAbsoluteError(settled, 40.0f / 127.0f, 0.001f, "and it reaches the softer key's level");
    }

    /** Audit M7: a voice whose amplifier is under 1e-4 is restarted with no steal fade, though the processors can make
        its output louder than its amplifier. A ladder singing at full resonance and drive 24, a new note on its voice at
        the very end of its release: the output's step at the restart under -80 dBFS. */
    void restartAtTheEndOfARelease()
    {
        beginTest("a voice restarted at the end of its release, its ladder still singing, starts without a step");
        auto settings = restartSound(Route::env2OnCutoff, PlayMode::poly);
        settings.polyphony = 1;
        settings.voice.env2ToP1 = 0.0f;
        auto& p1 = settings.voice.processors[0];
        const auto& ladder = LadderProcessor::descriptor();
        p1.p[LadderProcessor::resonance] = 1.0f;
        p1.p[LadderProcessor::drive] = unitsToNormalised(ladder.params[LadderProcessor::drive], 24.0f);
        auto& amp = settings.voice.envelopes[0];
        amp.release = 0.3f;
        amp.releaseCurve = 0.0f; // a straight line down, 3.5e-5 a voice sample
        auto part = makePart();
        // Held 0.3 s, then released, sample by sample until the amplifier is just under 1e-4.
        auto x = play(*part, settings, { { at(0.1), {} }, { at(0.3), { on(45) } } }, 32);
        for (int i = 0; i < at(0.5); ++i)
        {
            const auto b = play(*part, settings, { { 1, i == 0 ? std::vector<EngineMidiEvent> { off(45) } : std::vector<EngineMidiEvent> {} } }, 1);
            x.push_back(b[0]);
            if (part->voiceForTesting(0).ampLevel() < 1.0e-4f)
                break;
        }
        const float ampThen = part->voiceForTesting(0).ampLevel();
        const auto restart = x.size();
        const auto c = play(*part, settings, { { at(0.02), { on(57) } } }, 1);
        // Restarted without a fade, the old note is cut from its last sample to nothing: that sample is the step.
        const float last = std::abs(x[restart - 1]);
        logMessage("restarted at an amplifier of " + juce::String(ampThen, 6) + ", the voice's last sample "
                   + juce::String(juce::Decibels::gainToDecibels(last, -200.0f), 1) + " dBFS; the new note's first ms peaks at "
                   + juce::String(juce::Decibels::gainToDecibels(juce::FloatVectorOperations::findMaximum(c.data(), at(0.001)), -200.0f), 1) + " dBFS");
        expect(ampThen > 0.0f, "the key comes while the release still runs");
        expectLessThan(last, 1.0e-4f, "what is cut is under -80 dBFS");
    }

    /** Audit M3: a pitch jump without glide on a sounding voice, legato over a held key and a mono key in the release,
        two octaves up on a 110 Hz sine. The band above 3 kHz at the jump within 3 dB of the same move made by a glide
        of 2 ms set in the sound (the held note's own band, near -130 dBFS, no move can keep). */
    void pitchJumpsOnASoundingVoice()
    {
        beginTest("a pitch jump on a sounding voice without glide slides, with no tick");
        for (const int block : { 1, 32, 512 })
        {
            struct Case { const char* name; PlayMode mode; bool overlap; };
            for (const Case c : { Case { "legato over a held key", PlayMode::legato, true }, Case { "mono, a key in the release", PlayMode::mono, false } })
            {
                const double jumpAt = c.overlap ? 0.5 : 0.55;
                const auto jumpBand = [&](float glide, double* held)
                {
                    auto part = makePart();
                    auto settings = sineSound(c.mode);
                    settings.voice.glideSeconds = glide;
                    const std::vector<Step> steps = c.overlap
                        ? std::vector<Step> { { at(0.1), {} }, { at(0.4), { on(45) } }, { at(0.3), { on(69) } } }
                        : std::vector<Step> { { at(0.1), {} }, { at(0.4), { on(45) } }, { at(0.05), { off(45) } }, { at(0.3), { on(69) } } };
                    const auto band = highBand(play(*part, settings, steps, block));
                    if (held != nullptr)
                        *held = loudestMs(band, ix(jumpAt - 0.3), ix(jumpAt - 0.06));
                    return loudestMs(band, ix(jumpAt - 0.002), ix(jumpAt + 0.012));
                };
                double held = 0.0;
                const double jump = jumpBand(0.0f, &held), glided = jumpBand(0.002f, nullptr);
                logMessage(juce::String(c.name) + ", block " + juce::String(block) + ": above 3 kHz the jump's loudest ms " + juce::String(jump, 1)
                           + " dBFS, with a 2 ms glide of its own " + juce::String(glided, 1) + ", the held note's own " + juce::String(held, 1));
                expectLessThan(jump - glided, 3.0, juce::String(c.name) + ", block " + juce::String(block));
            }
        }
    }

    /** Audit C11: String's pick tap was moved once a sub-block while the delay beside it moved every sample. A legato
        octave without glide, and Pick Position swept by a 20 Hz LFO: no step and no turn over the wave's own (the
        notes' on either side of the move; the same note held still). */
    void stringPickTap()
    {
        beginTest("String's pick tap follows the pitch and Pick Position without a step");
        // legato an octave up, against the same move made by a 2 ms glide of its own in blocks of one sample (where the
        // tap moved every sample before the fix too)
        {
            const auto legato = [](float glide, int block)
            {
                auto part = makePart();
                auto settings = plainSound(generatorType::string, PlayMode::legato);
                settings.voice.glideSeconds = glide;
                const auto x = play(*part, settings, { { at(0.1), {} }, { at(0.4), { on(57) } }, { at(0.4), { on(69) } } }, block);
                return std::make_pair(largestStep(x, ix(0.5), ix(0.51)), sharpestTurn(x, ix(0.5), ix(0.51)));
            };
            const auto slid = legato(0.0f, 32), glided = legato(0.002f, 1);
            logMessage("String legato an octave: at the move the largest step " + juce::String(slid.first, 6) + " and turn " + juce::String(slid.second, 6)
                       + ", with a 2 ms glide of its own " + juce::String(glided.first, 6) + " and " + juce::String(glided.second, 6));
            expectLessThan(slid.first, glided.first * 1.05, "String legato, step");
            expectLessThan(slid.second, glided.second * 1.5, "String legato, turn");
        }
        // Pick Position swept
        {
            const auto render = [](float depth)
            {
                auto part = makePart();
                auto settings = plainSound(generatorType::string, PlayMode::poly);
                auto& g = settings.voice.generators[0];
                g.p[StringGenerator::decay] = unitsToNormalised(StringGenerator::descriptor().params[StringGenerator::decay], 10.0f);
                settings.voice.lfos[0].rateHz = 20.0f;
                MatrixSlot sweep;
                sweep.source = ModSource::lfo1;
                sweep.destination = modDestination::generatorParameter(0, StringGenerator::position);
                sweep.amount = depth;
                settings.voice.matrix.add(sweep);
                const auto x = play(*part, settings, { { at(0.1), {} }, { at(0.8), { on(57) } } }, 32);
                return std::make_pair(largestStep(x, ix(0.3), ix(0.8)), sharpestTurn(x, ix(0.3), ix(0.8)));
            };
            const auto swept = render(0.5f), still = render(0.0f);
            logMessage("String, Pick Position swept at 20 Hz: the largest step " + juce::String(swept.first, 6) + " and turn " + juce::String(swept.second, 6)
                       + ", held still " + juce::String(still.first, 6) + " and " + juce::String(still.second, 6));
            expectLessThan(swept.second, still.second * 1.5, "String Pick Position swept, turn");
        }
    }
    /** Audit C17: an LFO's delay and fade-in start again whenever a sounding voice restarts. Mono, LFO 1 a sine on the
        VCA at 0.5 with a delay of 0.3 s and a fade of 0.2 s, retrigger off and on, a key struck again in the release
        where the LFO is near its trough: the VCA's gain moves less than 1/96 a sample (a full travel in 1 ms). */
    void lfoRestartOnASoundingVoice()
    {
        beginTest("an LFO's delay and fade-in starting again on a sounding voice bring no step");
        for (const bool retrigger : { false, true })
            for (const int block : { 1, 32, 512 })
            {
                const auto render = [&](float amount)
                {
                    auto part = makePart();
                    auto settings = vcaLfoSound(PlayMode::mono, amount);
                    auto& lfo = settings.voice.lfos[0];
                    lfo.retrigger = retrigger;
                    lfo.delaySeconds = 0.3f;
                    lfo.fadeSeconds = 0.2f;
                    // At 0.75 s, the restart, the LFO stands at three quarters of a cycle: retriggered it has run 0.35 s
                    // since its delay, free 0.65 s since the note.
                    lfo.rateHz = retrigger ? 1.75f / 0.35f : 3.75f / 0.65f;
                    return play(*part, settings, { { at(0.1), {} }, { at(0.6), { on(57) } }, { at(0.05), { off(57) } }, { at(0.2), { on(57) } } }, block);
                };
                const auto with = render(0.5f), without = render(0.0f);
                const auto [step, before] = vcaGainSteps(with, without, ix(0.7), ix(0.8), ix(0.75));
                const juce::String label = juce::String("retrigger ") + (retrigger ? "on" : "off") + ", block " + juce::String(block);
                logMessage(label + ": the VCA at " + juce::String(before, 3) + " before the restart, its largest step " + juce::String(step, 5)
                           + " a sample (the limit " + juce::String(1.0 / 96.0, 5) + ")");
                expectLessThan(before, 0.75, label + ": the LFO is down when the key comes");
                expectLessThan(step, 1.0 / 96.0, label);
            }
    }

    /** Audit C18: a synced LFO with retrigger off follows the song position, so a loop or a locate jumped it. A held
        note, LFO 1 a dotted-quarter sine on the VCA at 0.5; the host loops one bar (2 2/3 cycles: a third of a cycle
        back at each pass) and later locates two beats on: the VCA's gain moves less than 1/96 a sample. (The paper's
        loop of 15 beats is 10 whole cycles, which would not jump.) */
    void songLockedLfoJumps()
    {
        beginTest("a song-locked LFO across a host loop and a locate brings no step");
        for (const int block : { 1, 32, 512 })
        {
            // a bar looped at 2 s (beat 4 back to 0: the LFO from 0.567 to 1), then at 3 s a locate from beat 2 to beat 4
            // (from 1 to 0.567)
            const auto ppqAt = [](double t) { return t < 3.0 ? std::fmod(2.0 * t, 4.0) : 2.0 * t - 2.0; };
            const auto render = [&](float amount)
            {
                auto part = makePart();
                auto settings = vcaLfoSound(PlayMode::poly, amount);
                auto& lfo = settings.voice.lfos[0];
                lfo.sync = true;
                lfo.division = 6; // 1/4.
                lfo.retrigger = false;
                return playWithSong(*part, settings, 3.5, block, { on(57) }, ppqAt);
            };
            const auto with = render(0.5f), without = render(0.0f);
            const auto loop = vcaGainSteps(with, without, ix(1.9), ix(2.1), ix(2.0));
            const auto locate = vcaGainSteps(with, without, ix(2.9), ix(3.1), ix(3.0));
            const auto own = vcaGainSteps(with, without, ix(0.5), ix(1.9), ix(0.5));
            logMessage("block " + juce::String(block) + ": the VCA's largest step a sample at the loop " + juce::String(loop.first, 5) + " (from "
                       + juce::String(loop.second, 3) + "), at the locate " + juce::String(locate.first, 5) + " (from " + juce::String(locate.second, 3)
                       + "), the LFO's own " + juce::String(own.first, 5));
            expectLessThan(loop.second, 0.75, "the loop comes where the LFO is down");
            expectLessThan(loop.first, 1.0 / 96.0, "the loop, block " + juce::String(block));
            expectLessThan(locate.first, 1.0 / 96.0, "the locate, block " + juce::String(block));
        }
    }

    /** L9: the first note after silence restarts the global LFOs while the last phrase's echoes still sound, and the
        effect routes follow them. A global LFO square at 1 Hz on a flanger's depth after a delay, a phrase, its
        echoes, the next phrase where the free square is low and the restart sends it high: above 3 kHz the next
        phrase's start no louder than the square's own edges in the echoes (+3 dB). */
    void globalLfoRestartUnderEchoes()
    {
        beginTest("a global LFO restarting under the last phrase's echoes brings no tick");
        for (const int block : { 32, 512 })
        {
            auto engine = std::make_unique<EngineV3>();
            engine->prepare(kRate, block, 1);
            EngineSettings s;
            auto& part = s.parts[0];
            part = sineSound(PlayMode::poly);
            part.voice.envelopes[0].attack = 0.02f;
            part.voice.envelopes[0].release = 0.05f;
            auto& glfo = part.globalLfos[0];
            glfo.shape = LfoShape::square;
            glfo.rateHz = 1.0f;
            glfo.retrigger = true;
            s.inserts[0][0] = InsertSettings::of(insertType::delay, { { 0, 300.0f }, { 1, 0.6f }, { 2, 0.5f } });
            s.inserts[0][1] = InsertSettings::of(insertType::flanger, { { 1, 0.5f }, { 2, 0.5f }, { 3, 0.5f } });
            part.effectRoutes[0].source = ModSource::glfo1;
            part.effectRoutes[0].destination = effectDestination::insert(1, 1);
            part.effectRoutes[0].amount = 0.5f;
            std::vector<float> x;
            juce::AudioBuffer<float> buffer(1, block);
            const auto run = [&](double seconds, std::vector<EngineMidiEvent> events)
            {
                for (int done = 0; done < at(seconds); done += block)
                {
                    buffer.clear();
                    engine->render(buffer, done == 0 ? std::span<const EngineMidiEvent>(events) : std::span<const EngineMidiEvent>(), s);
                    x.insert(x.end(), buffer.getReadPointer(0), buffer.getReadPointer(0) + block);
                }
            };
            // the square high from 0.1 s, low from 0.6, high 1.1, low 1.6; the next phrase at 1.85
            run(0.1, {});
            run(0.6, { on(57) });
            run(1.15, { off(57) });
            run(0.6, { on(57) });
            const auto band = highBand(x);
            const double restart = loudestMs(band, ix(1.84), ix(1.87));
            const double edges = std::max(loudestMs(band, ix(1.09), ix(1.12)), loudestMs(band, ix(1.59), ix(1.62)));
            logMessage("block " + juce::String(block) + ": above 3 kHz at the next phrase's start " + juce::String(restart, 1)
                       + " dBFS, at the square's own edges in the echoes " + juce::String(edges, 1));
            expectLessThan(restart - edges, 3.0, "block " + juce::String(block));
        }
    }
    /** L10: the mod wheel reached the voices as its raw value, where the expression pedal and pressure are smoothed
        over 10 ms. The wheel, channel pressure and a key's own pressure jumped 0 to 1 on a route to the level and to
        the pan of a held 220 Hz sine: above 3 kHz at the jump no louder than the expression pedal on the same route. */
    void controllersOnAVoice()
    {
        beginTest("the wheel and pressure jumped on a voice's level or pan move it no faster than the pedal");
        struct Route { const char* name; int destination; float amount; };
        for (const Route route : { Route { "level", modDestination::vca, -0.5f }, Route { "pan", modDestination::pan, 1.0f } })
            for (const int block : { 1, 32, 512 })
            {
                const auto jump = [&](ModSource source, EngineMidiEvent move)
                {
                    auto part = makePart();
                    const auto x = play(*part, routedSine(source, route.destination, route.amount), { { at(0.1), {} }, { at(0.3), { on(57) } }, { at(0.2), { move } } }, block);
                    return loudestMs(highBand(x), ix(0.398), ix(0.42));
                };
                const double pedal = jump(ModSource::expression, controller(Type::expression, 1.0f));
                struct Moved { const char* name; ModSource source; EngineMidiEvent move; };
                for (const Moved m : { Moved { "the wheel", ModSource::wheel, controller(Type::modWheel, 1.0f) },
                                       Moved { "channel pressure", ModSource::aftertouch, controller(Type::channelPressure, 1.0f) },
                                       Moved { "a key's pressure", ModSource::aftertouch, controller(Type::polyPressure, 1.0f, 57) } })
                {
                    const double moved = jump(m.source, m.move);
                    const juce::String label = juce::String(m.name) + " on the " + route.name + ", block " + juce::String(block);
                    logMessage(label + ": above 3 kHz at the jump " + juce::String(moved, 1) + " dBFS, the pedal's " + juce::String(pedal, 1));
                    expectLessThan(moved - pedal, 1.0, label);
                }
            }
    }

    /** L10 for the effects: the wheel, pressure and the pedal reached the effect routes raw, with only the routes'
        one-block ramp. Each jumped 0 to 1 on a delay's mix over a held 220 Hz sine: above 3 kHz at the jump no
        louder than a macro (smoothed over 10 ms) jumped on the same route. */
    void controllersOnAnEffect()
    {
        beginTest("the wheel, pressure and the pedal jumped on an effect move it no faster than a macro");
        for (const int block : { 1, 32 })
        {
            const auto jump = [&](ModSource source, std::vector<EngineMidiEvent> move, bool macro)
            {
                auto engine = std::make_unique<EngineV3>();
                engine->prepare(kRate, block, 1);
                EngineSettings s;
                s.parts[0] = sineSound(PlayMode::poly);
                s.inserts[0][0] = InsertSettings::of(insertType::delay, { { 0, 120.0f }, { 1, 0.0f }, { 2, 0.0f } });
                s.parts[0].effectRoutes[0].source = source;
                s.parts[0].effectRoutes[0].destination = effectDestination::insert(0, 2);
                s.parts[0].effectRoutes[0].amount = 1.0f;
                auto x = playEngine(*engine, s, { { at(0.1), {} }, { at(0.3), { on(57) } } }, block);
                if (macro)
                    s.parts[0].macros[0] = 1.0f;
                const auto y = playEngine(*engine, s, { { at(0.2), move } }, block);
                x.insert(x.end(), y.begin(), y.end());
                return loudestMs(highBand(x), ix(0.398), ix(0.42));
            };
            const double macro = jump(ModSource::macro1, {}, true);
            struct Moved { const char* name; ModSource source; EngineMidiEvent move; };
            for (const Moved m : { Moved { "the wheel", ModSource::wheel, controller(Type::modWheel, 1.0f) },
                                   Moved { "channel pressure", ModSource::aftertouch, controller(Type::channelPressure, 1.0f) },
                                   Moved { "the pedal", ModSource::expression, controller(Type::expression, 1.0f) } })
            {
                const double moved = jump(m.source, { m.move }, false);
                const juce::String label = juce::String(m.name) + " on a delay's mix, block " + juce::String(block);
                logMessage(label + ": above 3 kHz at the jump " + juce::String(moved, 1) + " dBFS, a macro's " + juce::String(macro, 1));
                expectLessThan(moved - macro, 1.0, label);
            }
        }
    }

    /** C19: the macros' and Brightness's 10 ms smoothing was reckoned for a whole 32-sample frame and applied to every
        frame, though a frame can be shorter: at a block of 1 it ran 16 times as fast. A macro on the VCA and
        Brightness on a ladder, each jumped end to end: their 10 to 90 % time at a block of 1 within 20 % of at 512. */
    void macroSmoothingAtAnyBlock()
    {
        beginTest("a macro and Brightness move over the same time at any block size");
        const auto macroTime = [&](int block)
        {
            const auto render = [&](float amount)
            {
                auto part = makePart();
                auto settings = routedSine(ModSource::macro1, modDestination::vca, amount);
                auto x = play(*part, settings, { { at(0.1), {} }, { at(0.3), { on(57) } } }, block);
                settings.macros[0] = 1.0f;
                const auto y = play(*part, settings, { { at(0.2), {} } }, block);
                x.insert(x.end(), y.begin(), y.end());
                return x;
            };
            const auto with = render(-0.5f), without = render(0.0f);
            std::vector<double> gain(with.size(), 1.0);
            double last = 1.0;
            for (std::size_t i = 0; i < with.size(); ++i)
            {
                if (std::abs(without[i]) > 0.05f)
                    last = static_cast<double>(with[i]) / without[i];
                gain[i] = last;
            }
            return travelTime(gain, ix(0.39), ix(0.6));
        };
        const auto brightnessTime = [&](int block)
        {
            auto part = makePart();
            auto settings = restartSound(Route::env2OnCutoff, PlayMode::poly);
            settings.voice.env2ToP1 = 0.0f;
            auto x = play(*part, settings, { { at(0.1), {} }, { at(0.3), { on(69) } } }, block);
            settings.voice.brightness = 0.3f;
            const auto y = play(*part, settings, { { at(0.2), {} } }, block);
            x.insert(x.end(), y.begin(), y.end());
            const auto band = highBand(x);
            // the band's level over two of the note's cycles, every 12 samples
            constexpr std::size_t span = 218;
            std::vector<double> level(band.size(), 0.0);
            for (std::size_t s = ix(0.3); s + span < band.size(); s += 12)
            {
                double sum = 0.0;
                for (std::size_t i = s; i < s + span; ++i)
                    sum += band[i] * band[i];
                for (std::size_t i = s; i < s + 12; ++i)
                    level[i] = std::sqrt(sum / static_cast<double>(span));
            }
            return travelTime(level, ix(0.39) - span, ix(0.48));
        };
        const double macro1 = macroTime(1), macro512 = macroTime(512);
        const double bright1 = brightnessTime(1), bright512 = brightnessTime(512);
        logMessage("10 to 90 %: a macro on the VCA " + juce::String(macro1 / kRate * 1000.0, 2) + " ms at a block of 1, "
                   + juce::String(macro512 / kRate * 1000.0, 2) + " at 512; Brightness above 3 kHz " + juce::String(bright1 / kRate * 1000.0, 2)
                   + " and " + juce::String(bright512 / kRate * 1000.0, 2));
        expectWithinAbsoluteError(macro1 / macro512, 1.0, 0.2, "the macro");
        expectWithinAbsoluteError(bright1 / bright512, 1.0, 0.2, "Brightness");
    }

    /** L10, M3's second half: the pitch bend reaches the voices raw; a 7-bit bend at 12 semitones steps 0.19 semitone
        a message. A bend swept up an octave in 300 ms in 7-bit and in 14-bit steps on a held sine: the 7-bit sweep's
        band above 3 kHz within 6 dB of the 14-bit one's. */
    void bendSteps()
    {
        beginTest("a 7-bit bend sweep is no rougher than a 14-bit one");
        const auto sweep = [&](int steps)
        {
            auto part = makePart();
            auto settings = sineSound(PlayMode::poly);
            settings.bendRangeSemitones = 12.0f;
            std::vector<Step> line { { at(0.1), {} }, { at(0.3), { on(57) } } };
            const int each = std::max(32, at(0.3) / steps);
            for (int done = 0, k = 0; done < at(0.3); done += each, ++k)
            {
                const double t = static_cast<double>(done + each) / at(0.3);
                line.push_back({ each, { controller(Type::pitchBend, static_cast<float>(std::round(std::min(1.0, t) * steps) / steps)) } });
            }
            line.push_back({ at(0.2), {} });
            return loudestMs(highBand(play(*part, settings, line, 32)), ix(0.4), ix(0.72));
        };
        const double coarse = sweep(64), fine = sweep(8192);
        logMessage("a bend up an octave in 300 ms: above 3 kHz in 7-bit steps " + juce::String(coarse, 1) + " dBFS, in 14-bit steps " + juce::String(fine, 1));
        expectLessThan(coarse - fine, 6.0);
    }
    /** C4, M11: a Folder with Symmetry, or a Drive on the Tube curve, put its DC into the first 20 ms of every fresh
        note, a low thump, which the output's 5 Hz blocker passes. A 220 Hz sine from silence through Folder drive 6,
        Symmetry 0.5, and through Drive Tube 24: the mean of the first 20 ms (four whole cycles) within 2 % of the
        note's peak of the same through Folder drive 6, Symmetry 0, a fold with no DC through the same 10 Hz blocker
        (whose own start on the sine's first half-cycle is -1.7 %; the paper's sweep set 2 % against no blocker at all).
        A 55 Hz sine the same over its four cycles, its first 20 ms not thinned. */
    void noteStartDc()
    {
        beginTest("a fresh note through a Folder with Symmetry or a Tube drive starts without a thump");
        struct Case { const char* name; int type; std::vector<std::pair<int, float>> units; };
        struct Measured { double mean, kept; };
        const Case noDc { "Folder drive 6, Symmetry 0", processorType::folder, { { FolderProcessor::drive, 6.0f }, { FolderProcessor::symmetry, 0.0f } } };
        const auto measure = [&](const Case& c, int block, int key, double hz)
        {
            auto settings = sineSound(PlayMode::poly);
            auto& p1 = settings.voice.processors[0];
            p1.type = c.type;
            if (c.type != processorType::off)
            {
                const auto& d = ProcessorSlot::typeTable().descriptor(c.type);
                for (int i = 0; i < d.usedParams; ++i)
                    p1.p[static_cast<std::size_t>(i)] = unitsToNormalised(d.params[static_cast<std::size_t>(i)], d.params[static_cast<std::size_t>(i)].def);
                for (const auto& [index, value] : c.units)
                    p1.p[static_cast<std::size_t>(index)] = unitsToNormalised(d.params[static_cast<std::size_t>(index)], value);
            }
            auto part = makePart();
            const auto x = play(*part, settings, { { at(0.1), {} }, { at(0.4), { on(key) } } }, block);
            // The first 20 ms as whole cycles of the note (four, 18.2 ms at 220 Hz) from its first sample: over a part
            // cycle a plain sine's own mean is 3 %.
            std::size_t first = ix(0.1);
            while (first < x.size() && x[first] == 0.0f)
                ++first;
            const auto span = static_cast<std::size_t>(std::lround(4.0 * kRate / hz));
            const auto ms = static_cast<std::size_t>(kRate / 1000.0);
            double sum = 0.0, peak = 0.0, early = 0.0, later = 0.0;
            for (std::size_t i = first; i < first + span; ++i)
                sum += x[i];
            for (std::size_t i = first; i < x.size(); ++i)
                peak = std::max(peak, std::abs(static_cast<double>(x[i])));
            for (std::size_t i = first; i < first + 20 * ms; ++i)
                early += static_cast<double>(x[i]) * x[i];
            for (std::size_t i = first + 200 * ms; i < first + 220 * ms; ++i)
                later += static_cast<double>(x[i]) * x[i];
            const Measured m { sum / static_cast<double>(span) / peak, std::sqrt(early / later) };
            logMessage(juce::String(c.name) + ", " + juce::String(hz, 0) + " Hz, block " + juce::String(block) + ": the first four cycles' mean "
                       + juce::String(100.0 * m.mean, 2) + " % of the peak; the first 20 ms at " + juce::String(m.kept, 3) + " of the level at 200 ms");
            return m;
        };
        for (const auto& [key, hz, blocks] : { std::tuple { 57, 220.0, std::vector<int> { 1, 32, 512 } }, std::tuple { 33, 55.0, std::vector<int> { 32 } } })
            for (const int block : blocks)
            {
                const auto floor = measure(noDc, block, key, hz);
                const auto plain = measure(Case { "nothing after the sine", processorType::off, {} }, block, key, hz);
                expectLessThan(std::abs(plain.mean), 0.02, "the plain sine");
                for (const Case& c : { Case { "Folder drive 6, Symmetry 0.5", processorType::folder, { { FolderProcessor::drive, 6.0f }, { FolderProcessor::symmetry, 0.5f } } },
                                       Case { "Drive Tube 24", processorType::drive, { { DriveProcessor::drive, 24.0f }, { DriveProcessor::curve, 2.0f } } } })
                {
                    const auto m = measure(c, block, key, hz);
                    const auto label = juce::String(c.name) + ", " + juce::String(hz, 0) + " Hz, block " + juce::String(block);
                    expectLessThan(std::abs(m.mean - floor.mean), 0.02, label);
                    // The fast blocker must not thin a low note's start: 0.97 through the 10 Hz blocker alone, 0.95
                    // through the paper's 50 Hz glide on the output.
                    if (hz < 100.0)
                        expectGreaterThan(m.kept, 0.96, label);
                }
            }
    }

    /** L5: LoFi Bandwidth and the Drive's Tone switch their low-pass out at 0.999 and brought it back from the state it
        had when it stopped; the low-pass at 20 kHz against none is a step too. Each value swept by a 2 Hz sine across
        its top on a held sound: no millisecond above 3 kHz more than 10 dB over the same render held at 0.98 (they
        were 59 to 69 dB over). The same kind tested first: Noise Tone, LoFi Rate and the
        plate's Low Cut at its bottom (6.7 dB over its held render, the same with its state following: the sweep's own). */
    void bypassPoints()
    {
        beginTest("a filter switched out at the top of its range comes back settled");
        // In a voice: LFO 1, 2 Hz, on one value of a slot, against the value held.
        struct VoiceCase { const char* name; bool generator; int type; int parameter; float centre, depth; int note; double seconds; };
        for (const VoiceCase c : { VoiceCase { "the Drive's Tone", false, processorType::drive, DriveProcessor::tone, 0.985f, 0.015f, 57, 1.5 },
                                   VoiceCase { "Noise Tone", true, generatorType::noise, NoiseGenerator::tone, 0.95f, 0.05f, 57, 1.5 } })
        {
            const auto render = [&](bool swept)
            {
                auto part = makePart();
                auto settings = c.generator ? plainSound(c.type, PlayMode::poly) : sineSound(PlayMode::poly);
                auto& slot = c.generator ? settings.voice.generators[0].p : settings.voice.processors[0].p;
                if (! c.generator)
                {
                    settings.voice.processors[0].type = c.type;
                    const auto& d = ProcessorSlot::typeTable().descriptor(c.type);
                    for (int i = 0; i < d.usedParams; ++i)
                        slot[static_cast<std::size_t>(i)] = unitsToNormalised(d.params[static_cast<std::size_t>(i)], d.params[static_cast<std::size_t>(i)].def);
                }
                slot[static_cast<std::size_t>(c.parameter)] = swept ? c.centre : 0.98f;
                if (swept)
                {
                    settings.voice.lfos[0].rateHz = 2.0f;
                    MatrixSlot sweep;
                    sweep.source = ModSource::lfo1;
                    sweep.destination = c.generator ? modDestination::generatorParameter(0, c.parameter) : modDestination::processorParameter(0, c.parameter);
                    sweep.amount = c.depth;
                    settings.voice.matrix.add(sweep);
                }
                return loudestMs(highBand(play(*part, settings, { { at(0.1), {} }, { at(c.seconds), { on(c.note) } } }, 32)), ix(0.12), ix(0.1 + c.seconds));
            };
            const double swept = render(true), held = render(false);
            logMessage(juce::String(c.name) + " swept across its top: above 3 kHz the loudest ms " + juce::String(swept, 1) + " dBFS, held at 0.98 "
                       + juce::String(held, 1));
            expectLessThan(swept - held, 10.0, c.name);
        }
        // An insert: the part's global LFO 1, 2 Hz, on one value, against the value held.
        struct InsertCase { const char* name; int type; int parameter; float centre, depth, held; std::vector<std::pair<int, float>> units; };
        for (const InsertCase& c : { InsertCase { "LoFi Bandwidth", insertType::lofi, 4, 0.985f, 0.015f, 0.98f, { { 0, 0.0f }, { 1, 0.0f } } },
                                     InsertCase { "LoFi Rate", insertType::lofi, 6, 0.99f, 0.01f, 0.98f, { { 0, 0.0f }, { 1, 0.0f }, { 4, 1.0f } } },
                                     InsertCase { "the plate's Low Cut", insertType::reverb, 4, 0.0063f, 0.006f, 0.02f, { { 2, 0.5f } } } })
        {
            const auto render = [&](bool swept)
            {
                auto engine = std::make_unique<EngineV3>();
                engine->prepare(kRate, 32, 1);
                EngineSettings s;
                s.parts[0] = sineSound(PlayMode::poly);
                s.inserts[0][0] = InsertSettings::of(c.type, {});
                for (const auto& [index, value] : c.units)
                    s.inserts[0][0].p[static_cast<std::size_t>(index)] = value;
                s.inserts[0][0].p[static_cast<std::size_t>(c.parameter)] = c.held;
                if (swept)
                {
                    s.parts[0].globalLfos[0].rateHz = 2.0f;
                    s.parts[0].effectRoutes[0].source = ModSource::glfo1;
                    s.parts[0].effectRoutes[0].destination = effectDestination::insert(0, c.parameter);
                    s.parts[0].effectRoutes[0].amount = c.depth; // the sine moves it centre - depth to centre + depth
                    s.parts[0].effectRoutes[0].curve = ModCurve::linear;
                    s.inserts[0][0].p[static_cast<std::size_t>(c.parameter)] = c.centre;
                }
                return loudestMs(highBand(playEngine(*engine, s, { { at(0.1), {} }, { at(1.5), { on(57) } } }, 32)), ix(0.2), ix(1.6));
            };
            const double swept = render(true), held = render(false);
            logMessage(juce::String(c.name) + " swept across its end: above 3 kHz the loudest ms " + juce::String(swept, 1) + " dBFS, held at " + juce::String(c.held, 2) + " "
                       + juce::String(held, 1));
            expectLessThan(swept - held, 10.0, c.name);
        }
    }

    /** The test library's first instrument (TestSampleLibrary.h: keys 57 to 66 at 0.25 up to velocity 63, at 0.5
        above), its loop as given, played from Start. */
    PartSettings sampledSound(bool loop, float start = 0.0f)
    {
        auto s = plainSound(generatorType::sample, PlayMode::poly);
        const auto& d = GeneratorSlot::typeTable().descriptor(generatorType::sample);
        auto& g = s.voice.generators[0];
        g.p[SampleGenerator::sample] = unitsToNormalised(d.params[SampleGenerator::sample], static_cast<float>(SampleGenerator::firstInstrument));
        g.p[SampleGenerator::loop] = unitsToNormalised(d.params[SampleGenerator::loop], loop ? 1.0f : 0.0f);
        g.p[SampleGenerator::start] = unitsToNormalised(d.params[SampleGenerator::start], start);
        return s;
    }

    /** The largest absolute sample in [from, to). */
    double peakOf(const std::vector<float>& x, std::size_t from, std::size_t to)
    {
        double peak = 0.0;
        for (std::size_t i = from; i < std::min(to, x.size()); ++i)
            peak = std::max(peak, std::abs(static_cast<double>(x[i])));
        return peak;
    }

    /** The sweep: a Sample voice struck again while it sounds kept its first note's velocity, for its level and its
        velocity layer. Velocity 30, then the same key at 127 in its release: the second note's peak within 1 dB of a
        127 on a fresh voice. */
    void sampleRestrikeVelocity()
    {
        beginTest("a sampled key struck again plays at its new velocity");
        expect(SampleLibrary::instance().loadNow(0, 0) != nullptr, "the test library's first instrument loads");
        const auto settings = sampledSound(true);
        auto part = makePart();
        const auto x = play(*part, settings, { { at(0.1), {} }, { at(0.2), { on(60, 30.0f / 127.0f) } }, { at(0.05), { off(60) } }, { at(0.2), { on(60, 1.0f) } } }, 32);
        auto freshPart = makePart();
        const auto y = play(*freshPart, settings, { { at(0.35), {} }, { at(0.2), { on(60, 1.0f) } } }, 32);
        const double struck = peakOf(x, ix(0.36), ix(0.55)), fresh = peakOf(y, ix(0.36), ix(0.55)), soft = peakOf(x, ix(0.15), ix(0.3));
        logMessage("velocity 30 peaks at " + juce::String(juce::Decibels::gainToDecibels(soft), 1) + " dBFS; struck again at 127 "
                   + juce::String(juce::Decibels::gainToDecibels(struck), 1) + ", a fresh 127 " + juce::String(juce::Decibels::gainToDecibels(fresh), 1));
        expectWithinAbsoluteError(juce::Decibels::gainToDecibels(struck), juce::Decibels::gainToDecibels(fresh), 1.0);
    }

    /** L6: a finished one-shot struck again started with no 2 ms rise, as the rise was set only when something still
        sounded; with Start above 0 the step is the sample's value there. A one-shot from Start 0.3 played to its end
        and struck again under the pedal: no step over the wave's own. */
    void finishedOneShotStruckAgain()
    {
        beginTest("a finished one-shot struck again starts without a step");
        expect(SampleLibrary::instance().loadNow(0, 0) != nullptr, "the test library's first instrument loads");
        auto settings = sampledSound(false, 0.3f);
        settings.voice.envelopes[0].release = 1.0f;
        auto part = makePart();
        // The recording lasts 0.25 s, from 0.3 of it 0.175 s; held 0.4 s, let go under the pedal, struck again 0.1 s
        // later. Let go without the pedal, a finished one-shot's voice ends at once (TODO 10) and the key is a fresh note.
        const auto x = play(*part, settings, { { at(0.1), { pedal(true) } }, { at(0.4), { on(60) } }, { at(0.1), { off(60) } }, { at(0.3), { on(60) } } }, 32);
        const double own = largestStep(x, ix(0.12), ix(0.2));
        const double struck = largestStep(x, ix(0.599), ix(0.61));
        logMessage("a finished one-shot struck again: its largest step " + juce::String(struck, 5) + ", the wave's own " + juce::String(own, 5)
                   + (part->voiceForTesting(0).isActive() ? "" : " (the voice had ended)"));
        expectLessThan(struck, own * 1.05);
    }
    /** 0.24.0: a recorded loop's crossfade swelled on matched windows (equal power on correlated sound: Tuba's seams,
        +1.9 dB). Now its gains are evened to the windows' correlation, measured at load. The test library's C4 sine
        (0.5, TestSampleLibrary.h) loops over 4410 frames, 26.16 cycles: its two windows sit 58 degrees apart, where
        equal power peaked 1.6 dB over the body. Held for ten loops, the peak through each crossfade's middle third
        stays within 0.3 dB of the body's; Loop off plays the same samples whatever the zone's correlation. */
    void recordedLoopKeepsItsLevel()
    {
        beginTest("a recorded loop keeps its level through ten crossfades, and Loop off is untouched");
        // A sustaining style carries the test library's loops: Violins' first, Sustain
        const int violins = InstrumentCatalogue::instance().find("Violins");
        const auto* style = violins >= 0 ? SampleLibrary::instance().loadNow(violins, 0) : nullptr;
        expect(style != nullptr, "the test library's Violins load");
        const auto sound = [&](bool loop)
        {
            auto s = sampledSound(loop);
            s.voice.generators[0].p[SampleGenerator::sample] = unitsToNormalised(GeneratorSlot::typeTable().descriptor(generatorType::sample)
                                                                                      .params[SampleGenerator::sample],
                                                                                  static_cast<float>(SampleGenerator::firstInstrument + violins));
            return s;
        };
        if (style == nullptr)
            return;
        const auto* zone = style->pick(60.0f, 1.0f, 0);
        expect(zone != nullptr && zone->loopEnd == coolsynth::testing::testLoopEnd && zone->loopFade == coolsynth::testing::testLoopFade, "C4's looped zone");
        if (zone == nullptr)
            return;
        logMessage("C4's loop windows correlate at " + juce::String(zone->loopCorrelation, 3) + " (a sine 58 degrees apart: 0.52)");
        expectWithinAbsoluteError(zone->loopCorrelation, 0.52f, 0.05f, "the measured correlation");

        const double step = static_cast<double>(coolsynth::testing::testSampleRate) / kRate; // the recording's frames per output sample at its own key
        auto part = makePart();
        const auto x = play(*part, sound(true), { { at(0.1), { on(60, 1.0f) } }, { at(1.4), {} } }, 32);
        const auto out = [&](double frame) { return static_cast<std::size_t>(std::lround(frame / step)); };
        const int S = coolsynth::testing::testLoopStart, E = coolsynth::testing::testLoopEnd, F = coolsynth::testing::testLoopFade, L = E - S;
        double worst = 0.0;
        for (int n = 0; n < 10; ++n)
        {
            const double body = peakOf(x, out(S + F + 200 + n * L), out(E - F - 200 + n * L));
            const double fade = peakOf(x, out(E - F + F / 3 + n * L), out(E - F / 3 + n * L));
            const double db = juce::Decibels::gainToDecibels(fade / body);
            if (std::abs(db) > std::abs(worst))
                worst = db;
        }
        logMessage("ten crossfades: the peak through each one's middle third against the loop's body, worst " + juce::String(worst, 2) + " dB");
        expectLessThan(std::abs(worst), 0.3, "the level through the crossfades");

        // Loop off: the zone's correlation plays no part (the same samples with it changed)
        auto& measured = const_cast<SampleZone&>(*zone).loopCorrelation;
        const float kept = measured;
        auto oneShot = makePart();
        const auto a = play(*oneShot, sound(false), { { at(0.05), { on(60, 1.0f) } }, { at(0.35), {} } }, 32);
        measured = 0.9f;
        auto again = makePart();
        const auto b = play(*again, sound(false), { { at(0.05), { on(60, 1.0f) } }, { at(0.35), {} } }, 32);
        measured = kept;
        expect(a == b, "Loop off plays the same samples");
    }
    // ---- Files arriving and leaving --------------------------------------------------------------------------------

    /** Steps played one after another on one part, each with its own settings. */
    struct Stage
    {
        PartSettings settings;
        int samples;
        std::vector<EngineMidiEvent> events;
    };

    std::vector<float> playStages(Part& part, const std::vector<Stage>& stages, int block)
    {
        std::vector<float> out;
        for (const auto& stage : stages)
        {
            const auto x = play(part, stage.settings, { { stage.samples, stage.events } }, block);
            out.insert(out.end(), x.begin(), x.end());
        }
        return out;
    }

    /** Mono audio as a 24-bit WAV at kRate, with sampler metadata if given. */
    static void writeWav(const juce::File& file, const std::vector<float>& mono, const juce::StringPairArray& metadata = {})
    {
        file.deleteFile();
        std::unordered_map<juce::String, juce::String> values;
        for (const auto& key : metadata.getAllKeys())
            values[key] = metadata[key];
        juce::WavAudioFormat wav;
        std::unique_ptr<juce::OutputStream> stream = std::make_unique<juce::FileOutputStream>(file);
        if (auto writer = wav.createWriterFor(stream, juce::AudioFormatWriterOptions {}.withSampleRate(kRate).withNumChannels(1).withBitsPerSample(24)
                                                          .withMetadataValues(values)))
        {
            juce::AudioBuffer<float> buffer(1, static_cast<int>(mono.size()));
            std::copy(mono.begin(), mono.end(), buffer.getWritePointer(0));
            writer->writeFromAudioSampleBuffer(buffer, 0, buffer.getNumSamples());
        }
    }

    /** A cosine of `hz` at `level` over `offset`, `samples` long, at its crest on its last sample. */
    static std::vector<float> toneEndingAtCrest(int samples, double hz, float level, float offset = 0.0f)
    {
        std::vector<float> x(static_cast<std::size_t>(samples));
        for (int i = 0; i < samples; ++i)
            x[static_cast<std::size_t>(i)] = offset + level * static_cast<float>(std::cos(2.0 * juce::MathConstants<double>::pi * hz * (i - (samples - 1)) / kRate));
        return x;
    }

    /** One generator of `type` at its defaults, some values in its units, playing the user's sound `handle`. */
    static PartSettings userSound(int type, int handle, std::initializer_list<std::pair<int, float>> units = {})
    {
        auto s = plainSound(type, PlayMode::poly);
        auto& g = s.voice.generators[0];
        const auto& d = GeneratorSlot::typeTable().descriptor(type);
        for (const auto& [index, value] : units)
            g.p[static_cast<std::size_t>(index)] = unitsToNormalised(d.params[static_cast<std::size_t>(index)], value);
        g.userSound = handle;
        return s;
    }

    static PartSettings namingSound(PartSettings s, int handle)
    {
        s.voice.generators[0].userSound = handle;
        return s;
    }

    /** G1 a sine the mix does not hear; G2 a Grain cloud set to Live on it, as V3LiveGrainTests' cloud. */
    static PartSettings liveCloudSound(float position, float scan)
    {
        auto s = sineSound(PlayMode::poly);
        s.voice.generators[0].level = 0.0f; // heard only through the grains
        auto& cloud = s.voice.generators[1];
        cloud.type = generatorType::grain;
        const auto& d = GrainGenerator::descriptor();
        for (int i = 0; i < d.usedParams; ++i)
            cloud.p[static_cast<std::size_t>(i)] = unitsToNormalised(d.params[static_cast<std::size_t>(i)], d.params[static_cast<std::size_t>(i)].def);
        for (const auto& [index, value] : { std::pair<int, float> { GrainGenerator::position, position }, { GrainGenerator::scan, scan },
                                            { GrainGenerator::size, 80.0f }, { GrainGenerator::density, 40.0f }, { GrainGenerator::spray, 0.0f },
                                            { GrainGenerator::pitchSpray, 0.0f }, { GrainGenerator::spread, 0.0f } })
            cloud.p[static_cast<std::size_t>(index)] = unitsToNormalised(d.params[static_cast<std::size_t>(index)], value);
        cloud.level = 0.5f;
        cloud.combine = Combine::live;
        return s;
    }

    /** C10 and the tests first of L6, M6 and M10: the user's files coming and going under a note, one-shots ending,
        grains at a source's edges. Each against the sound's own largest step, under 1.5 times it. */
    void filesArrivingAndLeaving()
    {
        auto& library = UserLibrary::instance();
        const auto folder = juce::File::getSpecialLocation(juce::File::tempDirectory)
                                .getChildFile("CoolSynthNoClickTests_" + juce::String::toHexString(juce::Random::getSystemRandom().nextInt()));
        folder.createDirectory();
        library.setFolder(folder);

        // 230 Hz for a quarter second, 57.5 cycles: it ends on its crest at 0.5 and starts at -0.5.
        writeWav(folder.getChildFile("ends high.wav"), toneEndingAtCrest(at(0.25), 230.0, 0.5f));
        writeWav(folder.getChildFile("long a.wav"), toneEndingAtCrest(at(1.5), 220.0, 0.5f));
        writeWav(folder.getChildFile("long b.wav"), toneEndingAtCrest(at(1.5), 330.0, 0.5f));
        writeWav(folder.getChildFile("cycle.wav"), toneEndingAtCrest(600, kRate / 600.0, 0.5f)); // one cycle: a wavetable of one frame
        writeWav(folder.getChildFile("offset.wav"), toneEndingAtCrest(at(1.0), 220.0, 0.3f, 0.2f));
        juce::StringPairArray loopMeta;
        loopMeta.set("MidiUnityNote", "60");
        loopMeta.set("NumSampleLoops", "1");
        loopMeta.set("Loop0Type", "0");
        loopMeta.set("Loop0Start", "1000");
        loopMeta.set("Loop0End", "20000"); // 87.08 cycles of 220 Hz: the loop does not meet itself
        writeWav(folder.getChildFile("looped.wav"), toneEndingAtCrest(at(1.0), 220.0, 0.5f), loopMeta);

        const int endsHigh = library.acquire("ends high.wav"), longA = library.acquire("long a.wav"), longB = library.acquire("long b.wav"),
                  cycle = library.acquire("cycle.wav"), offset = library.acquire("offset.wav"), looped = library.acquire("looped.wav"),
                  missing = library.acquire("not there.wav");
        bool loaded = true;
        for (const int handle : { endsHigh, longA, longB, cycle, offset, looped })
            loaded = library.waitUntilLoaded(handle, 20000) && loaded;
        library.waitUntilLoaded(missing, 20000);
        expect(loaded, "the test files load");
        expect(library.sample(missing) == nullptr && library.wavetable(missing) == nullptr && library.grains(missing) == nullptr, "a missing file holds nothing");

        if (loaded)
        {
            oneShotEndingHigh(endsHigh);
            fileChangedUnderANote(longA, longB, missing);
            wavetableArrivingAndLeaving(cycle, missing);
            grainSourceChanged(longA, longB, missing);
            grainAcrossTheEnd(endsHigh);
            userFilesPlayAsTheyAre(offset, looped);
            endInTheMiddle(longA);
        }

        for (const int handle : { endsHigh, longA, longB, cycle, offset, looped, missing })
            library.release(handle);
        library.setFolder(juce::File());
        folder.deleteRecursively();

        frozenLiveSeam();
        liveCloudAtANoteStart();
        sampleSourceSwitched();
        loopEndSwept();
    }

    void reportStep(const juce::String& what, double step, double own, double limit = 1.5)
    {
        logMessage(what + ": the largest step " + juce::String(step, 5) + ", the sound's own " + juce::String(own, 5) + " ("
                   + juce::String(step / std::max(1.0e-12, own), 2) + " times)");
        expectLessThan(step, own * limit, what);
    }

    void oneShotEndingHigh(int endsHigh)
    {
        beginTest("a user's one-shot ending above silence fades out at its end");
        auto part = makePart();
        // The file lasts 0.25 s from 0.1 s in: it ends about 0.35 s in, the key still held.
        const auto x = play(*part, userSound(generatorType::sample, endsHigh), { { at(0.1), {} }, { at(0.4), { on(60) } } }, 32);
        reportStep("the end of a one-shot at its crest", largestStep(x, ix(0.32), ix(0.4)), largestStep(x, ix(0.15), ix(0.32)));
    }

    void fileChangedUnderANote(int longA, int longB, int missing)
    {
        beginTest("a user's file replaced or let go under a held note fades out");
        for (const int next : { longB, missing })
        {
            auto part = makePart();
            const auto a = userSound(generatorType::sample, longA);
            const auto x = playStages(*part, { { a, at(0.1), {} }, { a, at(0.3), { on(60) } }, { namingSound(a, next), at(0.2), {} } }, 32);
            reportStep(next == missing ? "the file let go" : "the file replaced", largestStep(x, ix(0.4), ix(0.45)), largestStep(x, ix(0.15), ix(0.4)));
        }
    }

    void wavetableArrivingAndLeaving(int cycle, int missing)
    {
        beginTest("a user's wavetable arriving or leaving under a held note fades in or out");
        const auto there = userSound(generatorType::wavetable, cycle), gone = userSound(generatorType::wavetable, missing);
        for (const bool arriving : { true, false })
        {
            auto part = makePart();
            const auto& first = arriving ? gone : there;
            const auto& second = arriving ? there : gone;
            const auto x = playStages(*part, { { first, at(0.1), {} }, { first, at(0.3), { on(57) } }, { second, at(0.3), {} } }, 32);
            const double own = arriving ? largestStep(x, ix(0.5), ix(0.7)) : largestStep(x, ix(0.15), ix(0.4));
            reportStep(arriving ? "the table arriving" : "the table leaving", largestStep(x, ix(0.4), ix(0.45)), own);
        }
    }

    void grainSourceChanged(int longA, int longB, int missing)
    {
        beginTest("a Grain slot's user source changed or let go under a held note fades its grains");
        for (const int next : { longB, missing })
        {
            auto part = makePart();
            const auto a = userSound(generatorType::grain, longA, { { GrainGenerator::spray, 0.0f }, { GrainGenerator::spread, 0.0f } });
            const auto x = playStages(*part, { { a, at(0.1), {} }, { a, at(0.5), { on(60) } }, { namingSound(a, next), at(0.2), {} } }, 32);
            reportStep(next == missing ? "the grains' file let go" : "the grains' file replaced", largestStep(x, ix(0.6), ix(0.62)),
                       largestStep(x, ix(0.25), ix(0.6)));
        }
    }

    void grainAcrossTheEnd(int endsHigh)
    {
        beginTest("a grain across the end of a user's file passes it without a step");
        // Frozen (Scan 0), no spray: every grain starts at Position; at 0.97 it starts 7.5 ms before the end (0.5)
        // and reads on into the start (-0.5).
        const auto render = [&](float position)
        {
            auto part = makePart();
            const auto settings = userSound(generatorType::grain, endsHigh, { { GrainGenerator::position, position }, { GrainGenerator::scan, 0.0f },
                                                                             { GrainGenerator::spray, 0.0f }, { GrainGenerator::spread, 0.0f },
                                                                             { GrainGenerator::size, 80.0f } });
            return largestStep(play(*part, settings, { { at(0.1), {} }, { at(0.6), { on(60) } } }, 32), ix(0.15), ix(0.7));
        };
        reportStep("grains across the file's end", render(0.97f), render(0.3f));
    }

    void userFilesPlayAsTheyAre(int offset, int looped)
    {
        beginTest("a user's file plays as it is: its offset, and its loop without a crossfade (D433)");
        {
            auto part = makePart();
            const auto x = play(*part, userSound(generatorType::sample, offset), { { at(0.1), {} }, { at(0.6), { on(60) } } }, 32);
            double mean = 0.0;
            for (std::size_t i = ix(0.3); i < ix(0.6); ++i)
                mean += x[i];
            mean /= static_cast<double>(ix(0.6) - ix(0.3));
            logMessage("a file 0.2 over zero: its held mean " + juce::String(mean, 4) + ", the largest step at the note's start "
                       + juce::String(largestStep(x, ix(0.1), ix(0.12)), 5) + ", the tone's own " + juce::String(largestStep(x, ix(0.3), ix(0.6)), 5));
            expectGreaterThan(mean, 0.02, "the offset is kept");
        }
        {
            const LoadedStyle* style = UserLibrary::instance().sample(looped);
            expect(style != nullptr && ! style->zones.empty() && style->zones.front().loopEnd > 0 && style->zones.front().loopFade == 0,
                   "the file's own loop, with no crossfade added");
            auto part = makePart();
            auto settings = userSound(generatorType::sample, looped);
            const auto x = play(*part, settings, { { at(0.1), {} }, { at(1.5), { on(60) } } }, 32);
            logMessage("a loop that does not meet itself: the largest step over 1.5 s " + juce::String(largestStep(x, ix(0.15), ix(1.6)), 5)
                       + ", the tone's own " + juce::String(largestStep(x, ix(0.15), ix(0.45)), 5));
        }
    }

    void frozenLiveSeam()
    {
        beginTest("a frozen live cloud at the newest of its recording does not read across the seam");
        // Running 1.2 s, then frozen (Scan 0): at Position 0 the grains start where the recording stopped.
        const auto render = [&](float position)
        {
            auto part = makePart();
            const auto running = liveCloudSound(position, 0.25f);
            auto frozen = running;
            frozen.voice.generators[1].p[GrainGenerator::scan] = unitsToNormalised(GrainGenerator::descriptor().params[GrainGenerator::scan], 0.0f);
            const auto x = playStages(*part, { { running, at(0.1), {} }, { running, at(1.2), { on(57) } }, { frozen, at(0.6), {} } }, 32);
            return largestStep(x, ix(1.35), ix(1.9));
        };
        reportStep("frozen at Position 0", render(0.0f), render(0.5f));
    }

    void liveCloudAtANoteStart()
    {
        beginTest("a live cloud reaching back past its note's start does not step into the recording");
        auto part = makePart();
        // Position 0.5: the grains reach about half a second back, into what was not recorded yet.
        const auto x = play(*part, liveCloudSound(0.5f, 0.25f), { { at(0.1), {} }, { at(1.6), { on(57) } } }, 32);
        reportStep("the first grains to reach the recording", largestStep(x, ix(0.1), ix(0.9)), largestStep(x, ix(1.2), ix(1.7)));
    }

    void sampleSourceSwitched()
    {
        beginTest("the Sample Source switched under a held note does not step");
        expect(SampleLibrary::instance().loadNow(0, 0) != nullptr, "the test library's first instrument loads");
        struct SourceCase { const char* name; float from, to; };
        const auto instrument = static_cast<float>(SampleGenerator::firstInstrument);
        for (const SourceCase& c : { SourceCase { "a generated sample to an instrument", 0.0f, instrument },
                                     SourceCase { "an instrument to a generated sample", instrument, 0.0f },
                                     SourceCase { "one generated sample to another", 0.0f, 1.0f } })
        {
            const auto source = [&](float value)
            {
                auto s = sampledSound(true);
                s.voice.generators[0].p[SampleGenerator::sample] = unitsToNormalised(GeneratorSlot::typeTable().descriptor(generatorType::sample)
                                                                                          .params[SampleGenerator::sample], value);
                return s;
            };
            // Switched 0.15 s into the note, while the instrument's quarter-second recording still sounds; against
            // the rougher of the two sources' own.
            auto part = makePart();
            const auto x = playStages(*part, { { source(c.from), at(0.1), {} }, { source(c.from), at(0.15), { on(60) } }, { source(c.to), at(0.2), {} } }, 32);
            auto other = makePart();
            const auto y = play(*other, source(c.to), { { at(0.1), {} }, { at(0.15), { on(60) } } }, 32);
            reportStep(c.name, largestStep(x, ix(0.25), ix(0.28)), std::max(largestStep(x, ix(0.12), ix(0.25)), largestStep(y, ix(0.12), ix(0.25))));
        }
    }

    void loopEndSwept()
    {
        beginTest("a loop end swept by an LFO moves without a step");
        const auto render = [&](bool swept)
        {
            auto part = makePart();
            auto settings = sampledSound(true, 0.1f);
            const auto& d = GeneratorSlot::typeTable().descriptor(generatorType::sample);
            auto& g = settings.voice.generators[0].p;
            g[SampleGenerator::sample] = unitsToNormalised(d.params[SampleGenerator::sample], 0.0f);
            g[SampleGenerator::loopStart] = unitsToNormalised(d.params[SampleGenerator::loopStart], 0.1f);
            g[SampleGenerator::loopEnd] = unitsToNormalised(d.params[SampleGenerator::loopEnd], 0.2f);
            if (swept)
            {
                settings.voice.lfos[0].rateHz = 2.0f;
                MatrixSlot sweep;
                sweep.source = ModSource::lfo1;
                sweep.destination = modDestination::generatorParameter(0, SampleGenerator::loopEnd);
                sweep.amount = 0.05f;
                settings.voice.matrix.add(sweep);
            }
            const auto x = play(*part, settings, { { at(0.1), {} }, { at(1.5), { on(60) } } }, 32);
            return std::pair { loudestMs(highBand(x), ix(0.15), ix(1.6)), largestStep(x, ix(0.15), ix(1.6)) };
        };
        const auto swept = render(true), held = render(false);
        logMessage("Loop End swept 0.15 to 0.25 at 2 Hz: above 3 kHz the loudest ms " + juce::String(swept.first, 1) + " dBFS, held at 0.2 "
                   + juce::String(held.first, 1) + "; the largest step " + juce::String(swept.second, 5) + " against " + juce::String(held.second, 5));
        expectLessThan(swept.first - held.first, 10.0, "Loop End swept");
    }

    /** 0.28.0: End in the middle of a loud sustained sample stops the note over the one-shot's 10 ms, forward and with
        Reverse, and on a file of the player's; End moved behind the read under a held note fades it the same way. Each
        against the sound's own largest step, and silent after. */
    void endInTheMiddle(int longA)
    {
        beginTest("End in the middle of a loud sustained sample stops it without a step, forward and reversed");
        const auto& d = GeneratorSlot::typeTable().descriptor(generatorType::sample);
        const auto strings = [&](bool reversed, float end)
        {
            auto s = plainSound(generatorType::sample, PlayMode::poly);
            auto& g = s.voice.generators[0];
            g.p[SampleGenerator::sample] = unitsToNormalised(d.params[SampleGenerator::sample], 2.0f); // Strings, 4 s
            g.p[SampleGenerator::loop] = unitsToNormalised(d.params[SampleGenerator::loop], 0.0f);
            g.p[SampleGenerator::reverse] = unitsToNormalised(d.params[SampleGenerator::reverse], reversed ? 1.0f : 0.0f);
            g.end = end;
            return s;
        };
        for (const bool reversed : { false, true })
        {
            auto part = makePart();
            // C4 plays the sample at its own speed: End 25 % is 1 s into the note, which starts 0.1 s in
            const auto x = play(*part, strings(reversed, 0.25f), { { at(0.1), {} }, { at(1.5), { on(60) } } }, 32);
            reportStep(reversed ? "End 25 % with Reverse" : "End 25 %", largestStep(x, ix(1.05), ix(1.15)), largestStep(x, ix(0.3), ix(1.05)));
            expectGreaterThan(peakOf(x, ix(0.9), ix(1.0)), 0.01, "it sounds up to End");
            expectLessThan(peakOf(x, ix(1.15), ix(1.6)), 1.0e-6, "silent after End");
        }
        {
            auto part = makePart();
            // End taken from 100 % to 10 % 0.8 s into the note, 20 % of the sample played: behind the read
            const auto x = playStages(*part, { { strings(false, 1.0f), at(0.1), {} }, { strings(false, 1.0f), at(0.8), { on(60) } },
                                               { strings(false, 0.1f), at(0.3), {} } }, 32);
            reportStep("End jumped behind the read", largestStep(x, ix(0.89), ix(0.95)), largestStep(x, ix(0.3), ix(0.89)));
            expectLessThan(peakOf(x, ix(0.95), ix(1.2)), 1.0e-6, "silent once faded");
        }
        {
            auto part = makePart();
            auto own = userSound(generatorType::sample, longA); // 1.5 s of 220 Hz at 0.5
            own.voice.generators[0].end = 0.5f;
            const auto x = play(*part, own, { { at(0.1), {} }, { at(1.2), { on(60) } } }, 32);
            reportStep("End 50 % on a file of the player's", largestStep(x, ix(0.8), ix(0.9)), largestStep(x, ix(0.15), ix(0.8)));
            expectLessThan(peakOf(x, ix(0.9), ix(1.3)), 1.0e-6, "silent after End");
        }
    }
    // ---- Modal -----------------------------------------------------------------------------------------------------

    /** A Modal generator on its own at 96 kHz, sub-blocks of 32, as V3ModalTests drives it. */
    struct ModalRig
    {
        SlotMemory memory;
        ModalGenerator generator;
    };

    static constexpr double kModalRate = 96000.0;

    static std::unique_ptr<ModalRig> makeModal()
    {
        auto m = std::make_unique<ModalRig>();
        m->memory.allocate(ModalGenerator::memoryFloats(kModalRate, 32));
        m->generator.prepare(kModalRate, 32, m->memory);
        m->generator.noteOn(NoteContext {});
        return m;
    }

    /** Tine, a 4 s decay, Hardness 1 (every partial in the band answers), no damping. */
    static SlotParams tineParams(double hz, float position)
    {
        SlotParams p;
        p.p[ModalGenerator::material] = 3.0f;
        p.p[ModalGenerator::decay] = 4.0f;
        p.p[ModalGenerator::hardness] = 1.0f;
        p.p[ModalGenerator::position] = position;
        p.p[ModalGenerator::damping] = 0.0f;
        p.p[ModalGenerator::release] = 0.0f;
        p.frequencyHz = static_cast<float>(hz);
        return p;
    }

    static void renderModal(ModalGenerator& g, const SlotParams& p, int samples, std::vector<float>& out)
    {
        std::array<float, 32> l {}, r {};
        for (int s = 0; s < samples; s += 32)
        {
            const int n = std::min(32, samples - s);
            g.process(l.data(), r.data(), n, p);
            for (int i = 0; i < n; ++i)
                out.push_back(g.link().signal[static_cast<std::size_t>(i)]);
        }
    }

    /** The amplitude of the component at f over n samples from `from`, through a Hann window. */
    static double modalLevelAt(const std::vector<float>& x, std::size_t from, int n, double f)
    {
        double re = 0.0, im = 0.0;
        for (int i = 0; i < n; ++i)
        {
            const double w = 0.5 - 0.5 * std::cos(2.0 * juce::MathConstants<double>::pi * (i + 0.5) / n);
            const double v = w * x[from + static_cast<std::size_t>(i)];
            const double t = 2.0 * juce::MathConstants<double>::pi * f * i / kModalRate;
            re += v * std::cos(t);
            im += v * std::sin(t);
        }
        return 4.0 * std::sqrt(re * re + im * im) / n;
    }

    /** C9: the strike's weights were applied at the excitation but their norm to the ringing output, worked out again
        whenever material, damping, position or pitch moved, so any such move re-levelled the whole ringing bar at
        once; a partial leaving the band (20 kHz) was zeroed and left the norm's sum, so it stepped the others too.
        Struck, rung 0.1 s, then one change: the fundamental's level over the 2048 samples after it, against the same
        with no change (Position) or with a pitch move that crosses no partial out of the band, within 0.1 dB. */
    void modalRelevel()
    {
        beginTest("a ringing Modal bar keeps its partials' levels when Position or the pitch moves");
        const int rung = static_cast<int>(0.1 * kModalRate), window = 2048;
        const auto run = [&](const SlotParams& first, const SlotParams& second)
        {
            auto m = makeModal();
            std::vector<float> x;
            renderModal(m->generator, first, rung, x);
            renderModal(m->generator, second, window, x);
            return std::pair { modalLevelAt(x, static_cast<std::size_t>(rung - window), window, first.frequencyHz),
                               modalLevelAt(x, static_cast<std::size_t>(rung), window, second.frequencyHz) };
        };
        {
            // At C6 the Tine's first three partials are in the band; Position 0.3 to 0.45 changes their weights.
            const auto moved = run(tineParams(1046.5, 0.3f), tineParams(1046.5, 0.45f));
            const auto held = run(tineParams(1046.5, 0.3f), tineParams(1046.5, 0.3f));
            const double jump = juce::Decibels::gainToDecibels(moved.second / held.second);
            logMessage("Position 0.3 to 0.45 on a ringing C6: the fundamental " + juce::String(jump, 2) + " dB against held");
            expectLessThan(std::abs(jump), 0.1, "Position moved");
        }
        {
            // At 3000 Hz the second partial (6.267) sounds at 18.8 kHz; to 3400 Hz it is at 21.3 kHz, out of the band.
            const auto crossing = run(tineParams(3000.0, 0.3f), tineParams(3400.0, 0.3f));
            const auto inside = run(tineParams(3000.0, 0.3f), tineParams(3100.0, 0.3f));
            const double jump = juce::Decibels::gainToDecibels((crossing.second / crossing.first) / (inside.second / inside.first));
            logMessage("the pitch 3000 to 3400 Hz, a partial leaving the band: the fundamental " + juce::String(jump, 2)
                       + " dB against a move to 3100 Hz that leaves none");
            expectLessThan(std::abs(jump), 0.1, "a partial leaving the band");
        }
    }
};

static V3NoClickTests v3NoClickTests;

namespace
{
    // ---- Shared by the second run's groups (switching, stepping values, layers and stopping) ------------------------

    /** A part whose voices run at the host's own rate, 48 kHz, so a crossfade at the voice rate is one at the output. */
    std::unique_ptr<Part> makeHostRatePart()
    {
        auto part = std::make_unique<Part>();
        part->prepare(kRate, 512, 1, false);
        return part;
    }

    /** A fourth-order Butterworth band edge (two RBJ biquads): a high-pass or a low-pass at hz. */
    std::vector<double> butterworth(const std::vector<float>& x, double hz, bool highPass)
    {
        struct Biquad
        {
            double b0, b1, b2, a1, a2, x1 = 0, x2 = 0, y1 = 0, y2 = 0;
            double run(double v)
            {
                const double y = b0 * v + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
                x2 = x1; x1 = v; y2 = y1; y1 = y;
                return y;
            }
        };
        const auto section = [&](double q)
        {
            const double w = 2.0 * juce::MathConstants<double>::pi * hz / kRate, alpha = std::sin(w) / (2.0 * q), a0 = 1.0 + alpha, c = std::cos(w);
            if (highPass)
                return Biquad { (1.0 + c) / 2.0 / a0, -(1.0 + c) / a0, (1.0 + c) / 2.0 / a0, -2.0 * c / a0, (1.0 - alpha) / a0 };
            return Biquad { (1.0 - c) / 2.0 / a0, (1.0 - c) / a0, (1.0 - c) / 2.0 / a0, -2.0 * c / a0, (1.0 - alpha) / a0 };
        };
        Biquad one = section(0.5412), two = section(1.3066);
        std::vector<double> band(x.size());
        for (std::size_t i = 0; i < x.size(); ++i)
            band[i] = two.run(one.run(x[i]));
        return band;
    }

    /** The low band, below 150 Hz: where a thump shows. */
    std::vector<double> lowBand(const std::vector<float>& x) { return butterworth(x, 150.0, false); }

    /** `from` until sample `at`, then the slot's raised-cosine crossfade (Module.h) of `total` samples into `to`, in
        the same float arithmetic as the slot. */
    std::vector<float> slotCrossfade(const std::vector<float>& from, const std::vector<float>& to, std::size_t at, int total)
    {
        std::vector<float> out(from.size());
        const float scale = 1.0f / static_cast<float>(total);
        for (std::size_t i = 0; i < out.size(); ++i)
        {
            if (i < at)
            {
                out[i] = from[i];
                continue;
            }
            const int remaining = std::max(0, total - static_cast<int>(i - at) - 1);
            const float done = 1.0f - static_cast<float>(remaining) * scale;
            const float gainIn = 0.5f - 0.5f * std::cos(juce::MathConstants<float>::pi * done);
            out[i] = to[i] * gainIn + from[i] * (1.0f - gainIn);
        }
        return out;
    }

    /** The largest difference in [from, to), dBFS. */
    double residualDb(const std::vector<float>& a, const std::vector<float>& b, std::size_t from, std::size_t to)
    {
        double worst = 1.0e-12;
        for (std::size_t i = from; i < std::min({ to, a.size(), b.size() }); ++i)
            worst = std::max(worst, std::abs(static_cast<double>(a[i]) - b[i]));
        return juce::Decibels::gainToDecibels(worst, -240.0);
    }

    /** A slot's values all at its type's defaults. */
    template <typename Settings>
    void atDefaults(Settings& slot, const ModuleDescriptor& d)
    {
        for (int i = 0; i < d.usedParams; ++i)
            slot.p[static_cast<std::size_t>(i)] = unitsToNormalised(d.params[static_cast<std::size_t>(i)], d.params[static_cast<std::size_t>(i)].def);
    }

    template <std::size_t count> // twelve for a source or filter, seventeen for an effect (0.35.0)
    void setUnits(std::array<float, count>& p, const ModuleDescriptor& d, int index, float units)
    {
        p[static_cast<std::size_t>(index)] = unitsToNormalised(d.params[static_cast<std::size_t>(index)], units);
    }

    /** The strongest line between lo and hi Hz over `n` samples from `from` (a Hann window), dBFS for a sine. */
    double strongestLine(const std::vector<float>& x, std::size_t from, int n, double lo, double hi)
    {
        double strongest = 1.0e-30;
        const double binHz = kRate / n;
        std::vector<double> w(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i)
            w[static_cast<std::size_t>(i)] = (0.5 - 0.5 * std::cos(2.0 * juce::MathConstants<double>::pi * (i + 0.5) / n)) * x[from + static_cast<std::size_t>(i)];
        for (int k = static_cast<int>(lo / binHz); k <= static_cast<int>(hi / binHz); ++k)
        {
            // a rotating phasor: one cos and sin per bin, a multiply per sample
            const double t = 2.0 * juce::MathConstants<double>::pi * k / n;
            const double cr = std::cos(t), ci = std::sin(t);
            double pr = 1.0, pi = 0.0, re = 0.0, im = 0.0;
            for (int i = 0; i < n; ++i)
            {
                re += w[static_cast<std::size_t>(i)] * pr;
                im += w[static_cast<std::size_t>(i)] * pi;
                const double nr = pr * cr - pi * ci;
                pi = pr * ci + pi * cr;
                pr = nr;
            }
            strongest = std::max(strongest, 4.0 * std::sqrt(re * re + im * im) / n);
        }
        return juce::Decibels::gainToDecibels(strongest, -240.0);
    }

    /** One stretch of a played line on a whole engine, with its own settings. */
    struct EngineStage
    {
        EngineSettings settings;
        int samples;
        std::vector<EngineMidiEvent> events;
    };

    std::vector<float> playEngineStages(EngineV3& engine, const std::vector<EngineStage>& stages, int block)
    {
        std::vector<float> out;
        for (const auto& stage : stages)
        {
            const auto x = playEngine(engine, stage.settings, { { stage.samples, stage.events } }, block);
            out.insert(out.end(), x.begin(), x.end());
        }
        return out;
    }
}

/*
    The second run of the click fixes, bundle 1: switching while sound plays ("Slot switches", "Lists and modes",
    "Insert switching" in ENGINE-CLICK-FIXES.md). A class of its own: MSVC's runTest frames overflow with many
    rigs on one stack.
*/
class V3NoClickSwitchTests final : public juce::UnitTest
{
public:
    V3NoClickSwitchTests() : juce::UnitTest("V3 never clicks on its own: switching", "V3") {}

    void runTest() override
    {
        SampleLibrary::instance().loadNow(0, 0);
        slotsSwitchedOff();
        slotsSwitchedOnAndChanged();
        combineInputCut();
        combineModeSwitched();
        combineAmountLine();
        listsAndModes();
        insertSwitching();
    }

private:
    friend class V3NoClickValueTests; // the same sounds, stepped instead of switched
    static constexpr int kFade = 240; // the slot's 5 ms crossfade at 48 kHz

    /** Steps played one after another on one part, each with its own settings. */
    struct Stage
    {
        PartSettings settings;
        int samples;
        std::vector<EngineMidiEvent> events;
    };

    static std::vector<float> playStages(Part& part, const std::vector<Stage>& stages, int block)
    {
        std::vector<float> out;
        for (const auto& stage : stages)
        {
            const auto x = play(part, stage.settings, { { stage.samples, stage.events } }, block);
            out.insert(out.end(), x.begin(), x.end());
        }
        return out;
    }

    /** The key each generator type is played on: an A. */
    static int keyFor(int)
    {
        return 57;
    }

    static PartSettings generatorSound(int type)
    {
        auto s = plainSound(type, PlayMode::poly);
        if (type == generatorType::sample)
            setUnits(s.voice.generators[0].p, SampleGenerator::descriptor(), SampleGenerator::sample, static_cast<float>(SampleGenerator::firstInstrument));
        return s;
    }

    /** A 110 Hz saw through one processor at its defaults (a Drive and a Folder pushed, so they change the sound). */
    static PartSettings processorSound(int type)
    {
        auto s = plainSound(generatorType::va, PlayMode::poly);
        auto& p = s.voice.processors[0];
        p.type = type;
        const auto& d = ProcessorSlot::typeTable().descriptor(type);
        atDefaults(p, d);
        if (type == processorType::drive)
            setUnits(p.p, d, DriveProcessor::drive, 18.0f);
        if (type == processorType::ladder || type == processorType::svf)
            p.p[0] = unitsToNormalised(d.params[0], 800.0f);
        return s;
    }

    /** C2: a slot switched off fed the module fading out the Off type's values, every one at its minimum. Each
        generator type and each processor switched off on a held note, at the voices' own rate: the residual against the
        slot's 5 ms crossfade of the two steady renders under -80 dBFS. */
    void slotsSwitchedOff()
    {
        beginTest("a slot switched off fades out with its own values");
        const std::size_t t0 = ix(0.25);
        const auto check = [&](const juce::String& what, const PartSettings& on, const PartSettings& off, int key)
        {
            const auto render = [&](const PartSettings& first, const PartSettings& second)
            {
                auto part = makeHostRatePart();
                return playStages(*part, { { first, at(0.05), {} }, { first, at(0.2), { on_(key) } }, { second, at(0.1), {} } }, 32);
            };
            const auto switched = render(on, off), steadyOn = render(on, on), steadyOff = render(off, off);
            const auto expected = slotCrossfade(steadyOn, steadyOff, t0, kFade);
            const double residual = residualDb(switched, expected, t0 - 32, t0 + kFade + 64);
            const double level = juce::Decibels::gainToDecibels(peakAt(steadyOn, t0 - 4800, t0), -240.0);
            logMessage(what + " switched off: the residual against the 5 ms crossfade " + juce::String(residual, 1) + " dBFS (the sound at "
                       + juce::String(level, 1) + ")");
            expectLessThan(residual, -80.0, what);
        };
        for (int type = 1; type < GeneratorSlot::typeCount; ++type)
        {
            const auto on = generatorSound(type);
            auto off = on;
            off.voice.generators[0].on = false;
            check(GeneratorSlot::typeTable().descriptor(type).name, on, off, keyFor(type));
        }
        for (int type = 1; type < ProcessorSlot::typeCount; ++type)
        {
            const auto on = processorSound(type);
            auto off = on;
            off.voice.processors[0].on = false;
            check(juce::String(ProcessorSlot::typeTable().descriptor(type).name) + " (P1)", on, off, 45);
        }
    }

    static EngineMidiEvent on_(int note) { return on(note); }

    static double peakAt(const std::vector<float>& x, std::size_t from, std::size_t to)
    {
        double peak = 0.0;
        for (std::size_t i = from; i < std::min(to, x.size()); ++i)
            peak = std::max(peak, std::abs(static_cast<double>(x[i])));
        return peak;
    }

    /** A change on a held note against the same change made as the slot's 5 ms crossfade of the two steady renders:
        the band above 3 kHz and the band below 150 Hz around the change no more than 6 dB over the crossfade's own.
        `oversampled`: the part as the engine runs it (the voices at 96 kHz). `freshAfter`: the new type starts its note
        at the change (a struck type, Modal), so the crossfade is into that note struck there. `lowBandSettles`: the
        change moves a DC that the module's own blocker settles, as at a note start (D437); the low band is only logged.
        Above 3 kHz, under -90 dBFS counts as clean (the crackle paper's floor). */
    void changeAgainstCrossfade(const juce::String& what, const PartSettings& before, const PartSettings& after, int key, bool oversampled = true,
                                double seconds = 0.2, std::vector<Stage> lead = {}, bool freshAfter = false, bool lowBandSettles = false)
    {
        const std::size_t t0 = ix(0.05 + seconds) + [&] { std::size_t n = 0; for (const auto& s : lead) n += static_cast<std::size_t>(s.samples); return n; }();
        const auto render = [&](const PartSettings& first, const PartSettings& second)
        {
            auto part = oversampled ? makePart() : makeHostRatePart();
            std::vector<Stage> stages { { first, at(0.05), {} } };
            for (auto s : lead)
            {
                stages.push_back(s);
                if (stages.size() == 2)
                    stages.back().events.push_back(on(key));
            }
            stages.push_back({ first, at(seconds), lead.empty() ? std::vector<EngineMidiEvent> { on(key) } : std::vector<EngineMidiEvent> {} });
            stages.push_back({ second, at(0.15), {} });
            return playStages(*part, stages, 32);
        };
        const auto struckAtTheChange = [&]
        {
            auto part = oversampled ? makePart() : makeHostRatePart();
            return playStages(*part, { { after, at(0.05), {} }, { after, at(seconds), {} }, { after, at(0.15), { on(key) } } }, 32);
        };
        const auto switched = render(before, after), steadyBefore = render(before, before);
        const auto steadyAfter = freshAfter ? struckAtTheChange() : render(after, after);
        const auto expected = slotCrossfade(steadyBefore, steadyAfter, t0, kFade);
        const std::size_t from = t0 - ix(0.002), to = t0 + ix(0.02);
        const double high = loudestMs(highBand(switched), from, to), highExpected = loudestMs(highBand(expected), from, to);
        const double low = loudestMs(lowBand(switched), from, to), lowExpected = loudestMs(lowBand(expected), from, to);
        const double level = juce::Decibels::gainToDecibels(peakAt(steadyBefore, t0 - ix(0.1), t0), -240.0);
        logMessage(what + ": above 3 kHz " + juce::String(high, 1) + " dBFS against the crossfade's " + juce::String(highExpected, 1) + "; below 150 Hz "
                   + juce::String(low, 1) + " against " + juce::String(lowExpected, 1) + " (the sound at " + juce::String(level, 1) + ")");
        expectLessThan(high < -90.0 ? 0.0 : high - std::max(highExpected, -140.0), 6.0, what + " above 3 kHz");
        if (! lowBandSettles)
            expectLessThan(low - std::max(lowExpected, -140.0), 6.0, what + " below 150 Hz");
    }

    static PartSettings sineGenerator(int slot, PartSettings s, float semitones = 0.0f)
    {
        auto& g = s.voice.generators[static_cast<std::size_t>(slot)];
        g.type = generatorType::va;
        atDefaults(g, VaGenerator::descriptor());
        setUnits(g.p, VaGenerator::descriptor(), VaGenerator::shape, static_cast<float>(Wave::sine));
        setUnits(g.p, VaGenerator::descriptor(), VaGenerator::unison, 1.0f);
        g.level = 0.5f;
        g.pitchSemitones = semitones;
        return s;
    }

    static PartSettings ofType(int type)
    {
        if (type == generatorType::va)
            return sineSound(PlayMode::poly);
        return generatorSound(type);
    }

    static PartSettings sineThrough(int processor)
    {
        auto s = sineSound(PlayMode::poly);
        auto& p = s.voice.processors[0];
        p.type = processor;
        const auto& d = ProcessorSlot::typeTable().descriptor(processor);
        atDefaults(p, d);
        if (processor == processorType::drive)
            setUnits(p.p, d, DriveProcessor::drive, 12.0f);
        if (processor == processorType::ladder || processor == processorType::svf)
            p.p[0] = unitsToNormalised(d.params[0], 2000.0f);
        return s;
    }

    /** C2's other half: a slot switched on, and one type changed to another, on a held note. */
    void slotsSwitchedOnAndChanged()
    {
        beginTest("a slot switched on or to another type crossfades its own values");
        {
            auto on = sineSound(PlayMode::poly);
            auto off = on;
            off.voice.generators[0].on = false;
            changeAgainstCrossfade("G1 switched on", off, on, 57);
        }
        for (const auto& [from, to] : { std::pair { generatorType::va, generatorType::fm2 }, { generatorType::fm2, generatorType::wavetable },
                                        { generatorType::wavetable, generatorType::va }, { generatorType::va, generatorType::modal } })
            changeAgainstCrossfade(juce::String(GeneratorSlot::typeTable().descriptor(from).name) + " to " + GeneratorSlot::typeTable().descriptor(to).name,
                                   ofType(from), ofType(to), 57, true, 0.2, {}, to == generatorType::modal); // Modal strikes its bar as it comes in
        {
            auto on = sineThrough(processorType::drive);
            auto off = on;
            off.voice.processors[0].on = false;
            changeAgainstCrossfade("P1 switched on", off, on, 57);
        }
        for (const auto& [from, to] : { std::pair { processorType::ladder, processorType::svf }, { processorType::drive, processorType::folder },
                                        { processorType::comb, processorType::formant }, { processorType::svf, processorType::crusher } })
            changeAgainstCrossfade(juce::String(ProcessorSlot::typeTable().descriptor(from).name) + " to " + ProcessorSlot::typeTable().descriptor(to).name,
                                   sineThrough(from), sineThrough(to), 57);
    }

    /** G1 a sine a fifth up that the mix does not hear; G2 a sine (a saw for sync) combining from it. */
    static PartSettings combined(Combine mode, float amount)
    {
        auto s = sineGenerator(0, sineSound(PlayMode::poly), 7.0f);
        s.voice.generators[0].level = 0.0f;
        s = sineGenerator(1, s);
        auto& g2 = s.voice.generators[1];
        if (mode == Combine::sync)
            setUnits(g2.p, VaGenerator::descriptor(), VaGenerator::shape, static_cast<float>(Wave::saw));
        g2.combine = mode;
        g2.combineAmount = amount;
        return s;
    }

    /** C3: G2's combine input was cut at once when G1 was switched off or changed type. Ring and AM at the voices' own
        rate against the crossfade exactly (they are linear in the input); FM and sync by their bands. */
    void combineInputCut()
    {
        beginTest("a generator switched off under one that combines from it fades its link");
        for (const auto& [mode, what] : { std::pair { Combine::ring, "ring" }, { Combine::am, "AM" } })
        {
            const auto on = combined(mode, 1.0f);
            auto off = on;
            off.voice.generators[0].on = false;
            const std::size_t t0 = ix(0.25);
            const auto render = [&](const PartSettings& first, const PartSettings& second)
            {
                auto part = makeHostRatePart();
                return playStages(*part, { { first, at(0.05), {} }, { first, at(0.2), { on_(57) } }, { second, at(0.1), {} } }, 32);
            };
            const auto switched = render(on, off), steadyOn = render(on, on), steadyOff = render(off, off);
            const double residual = residualDb(switched, slotCrossfade(steadyOn, steadyOff, t0, kFade), t0 - 32, t0 + kFade + 64);
            logMessage(juce::String("G1 switched off under G2's ") + what + ": the residual against the 5 ms crossfade " + juce::String(residual, 1) + " dBFS");
            expectLessThan(residual, -80.0, what);
        }
        for (const auto& [mode, what] : { std::pair { Combine::fm, "FM" }, { Combine::sync, "sync" } })
        {
            const auto on = combined(mode, 0.3f);
            auto off = on;
            off.voice.generators[0].on = false;
            changeAgainstCrossfade(juce::String("G1 switched off under G2's ") + what, on, off, 57);
            auto other = on;
            other.voice.generators[0].type = generatorType::fm2;
            atDefaults(other.voice.generators[0], FmGenerator::descriptor());
            changeAgainstCrossfade(juce::String("G1 changed to FM2 under G2's ") + what, on, other, 57);
        }
    }

    /** L3: the combine mode switched on a held note, and VA's FM switched off and back on (its phase offset stale). */
    void combineModeSwitched()
    {
        beginTest("a combine mode switched on a held note crossfades");
        changeAgainstCrossfade("G2's combine off to ring", combined(Combine::off, 1.0f), combined(Combine::ring, 1.0f), 57);
        changeAgainstCrossfade("G2's combine ring to FM", combined(Combine::ring, 1.0f), combined(Combine::fm, 0.3f), 57);
        changeAgainstCrossfade("G2's combine off to AM", combined(Combine::off, 1.0f), combined(Combine::am, 1.0f), 57);
        // FM on, off for 0.1 s, on again: the second switch against FM switched on from steady off.
        changeAgainstCrossfade("VA's FM back on", combined(Combine::off, 0.3f), combined(Combine::fm, 0.3f), 57, true, 0.1,
                               { Stage { combined(Combine::fm, 0.3f), at(0.1), {} } });
    }

    /** L3's amount: held for a sub-block, so a smooth LFO on it steps at the sub-block rate (3 kHz at 96 kHz). Ring
        from a 330 Hz sine on a 220 Hz sine, its amount 0.5 under a 20 Hz LFO at full depth: no line from 2 to 20 kHz
        above -90 dBFS (the sound has none above 600 Hz). */
    void combineAmountLine()
    {
        beginTest("the combine amount under an LFO moves without a line at the sub-block rate");
        auto s = combined(Combine::ring, 0.5f);
        s.voice.lfos[0].shape = LfoShape::sine;
        s.voice.lfos[0].rateHz = 20.0f;
        MatrixSlot route;
        route.source = ModSource::lfo1;
        route.destination = modDestination::generator(1, modDestination::generatorField::amount);
        route.amount = 0.5f;
        s.voice.matrix.add(route);
        auto part = makePart();
        const auto x = play(*part, s, { { at(0.05), {} }, { at(0.6), { on(57) } } }, 32);
        const double line = strongestLine(x, ix(0.2), 16384, 2000.0, 20000.0);
        logMessage("ring amount under a 20 Hz LFO: the strongest line from 2 to 20 kHz " + juce::String(line, 1) + " dBFS");
        expectLessThan(line, -90.0);
    }

    struct ListCase
    {
        const char* name;
        bool generator;
        int type;
        int parameter;
        float from, to; // in the type's units
    };

    /** L4, L5: a list or a mode inside a slot changed on a held note, an open sound (no filter after it). */
    void listsAndModes()
    {
        beginTest("a list or mode changed on a held note crossfades");
        for (const ListCase& c : { ListCase { "VA unison 1 to 7", true, generatorType::va, VaGenerator::unison, 1.0f, 7.0f },
                                   ListCase { "FM4 algorithm Two Pairs to Stack", true, generatorType::fm4, Fm4Generator::algorithm, 3.0f, 0.0f },
                                   ListCase { "FM4 operator 1's wave", true, generatorType::fm4, Fm4Generator::wave1, 0.0f, 3.0f },
                                   ListCase { "Wavetable table Classic to Vocal", true, generatorType::wavetable, WavetableGenerator::table, 0.0f, 2.0f },
                                   ListCase { "Wavetable unison 1 to 5", true, generatorType::wavetable, WavetableGenerator::unison, 1.0f, 5.0f },
                                   ListCase { "Noise White to Brown", true, generatorType::noise, NoiseGenerator::type, 0.0f, 4.0f },
                                   ListCase { "Noise Pink to Band", true, generatorType::noise, NoiseGenerator::type, 1.0f, 2.0f },
                                   ListCase { "Chip output Chip to Clean", true, generatorType::chip, ChipGenerator::output, 0.0f, 1.0f },
                                   ListCase { "Ladder LP24 to HP12", false, processorType::ladder, LadderProcessor::mode, 0.0f, 3.0f },
                                   ListCase { "SVF LP to HP", false, processorType::svf, SvfProcessor::mode, 0.0f, 1.0f },
                                   ListCase { "SVF Clean to SID 6581", false, processorType::svf, SvfProcessor::character, 0.0f, 1.0f },
                                   ListCase { "Comb polarity", false, processorType::comb, CombProcessor::polarity, 0.0f, 1.0f },
                                   ListCase { "Drive Soft to Tube", false, processorType::drive, DriveProcessor::curve, 0.0f, 2.0f } })
        {
            auto before = c.generator ? ofType(c.type) : sineThrough(c.type);
            const auto& d = c.generator ? GeneratorSlot::typeTable().descriptor(c.type) : ProcessorSlot::typeTable().descriptor(c.type);
            auto& p = c.generator ? before.voice.generators[0].p : before.voice.processors[0].p;
            setUnits(p, d, c.parameter, c.from);
            auto after = before;
            setUnits(c.generator ? after.voice.generators[0].p : after.voice.processors[0].p, d, c.parameter, c.to);
            const int key = c.generator ? keyFor(c.type) : 57;
            if (c.type == generatorType::noise && c.generator)
            {
                // A filter's state goes stale only once it has run: the second kind first, then the first, then back.
                changeAgainstCrossfade(c.name, before, after, key, true, 0.1, { Stage { after, at(0.1), {} } });
                continue;
            }
            // FM4's carrier wave brings another DC under modulation, which its 5 Hz blocker settles (D426).
            const bool settles = c.generator && c.type == generatorType::fm4;
            changeAgainstCrossfade(c.name, before, after, key, true, 0.2, {}, false, settles);
        }
    }

    /** C13: a second change within an insert's 10 ms fade replayed the type before, and a change after a silent output
        skipped its fade though the input sounded. A 220 Hz sine at -12 dBFS; the largest step around the change no more
        than 1.5 times the larger of the two steady sounds' own. */
    void insertSwitching()
    {
        beginTest("an insert switched twice within its fade, or out of a silent gap, does not step");
        const auto engineSound = [](InsertSettings insert)
        {
            EngineSettings s;
            s.parts[0] = sineSound(PlayMode::poly);
            s.inserts[0][0] = insert;
            return s;
        };
        const auto steps = [&](const std::vector<EngineStage>& stages)
        {
            auto engine = std::make_unique<EngineV3>();
            engine->prepare(kRate, 32, 1);
            return playEngineStages(*engine, stages, 32);
        };
        const auto ownStep = [&](const EngineSettings& s)
        {
            const auto x = steps({ { s, at(0.05), {} }, { s, at(0.4), { on(57) } } });
            return largestStep(x, ix(0.2), ix(0.45));
        };
        for (const int type : { insertType::drive, insertType::phaser, insertType::chorus })
        {
            const auto effect = engineSound(InsertSettings::of(type));
            auto none = effect;
            none.inserts[0][0].on = false;
            const auto x = steps({ { none, at(0.05), {} }, { none, at(0.2), { on(57) } }, { effect, at(0.005), {} }, { none, at(0.1), {} } });
            const double step = largestStep(x, ix(0.25) - 32, ix(0.29)), own = std::max(ownStep(effect), ownStep(none));
            const juce::String what = juce::String(insertDescriptor(type).name) + " switched on and off 5 ms apart";
            logMessage(what + ": the largest step " + juce::String(step, 5) + ", the steady sounds' own " + juce::String(own, 5));
            expectLessThan(step, 1.5 * own, what);
        }
        {
            // A Stutter gating (passing only its repeats, which start on beat 3) replaced by a nearly clean Drive at
            // 0.2 s, in its silent gap.
            auto gated = InsertSettings::of(insertType::stutter);
            gated.p[11] = 1.0f; // Mode: Gate
            const auto stutter = engineSound(gated), drive = engineSound(InsertSettings::of(insertType::drive, { { 0, 0.05f } }));
            const auto x = steps({ { stutter, at(0.05), {} }, { stutter, at(0.15), { on(57) } }, { drive, at(0.1), {} } });
            const double step = largestStep(x, ix(0.2) - 32, ix(0.24)), own = ownStep(drive);
            logMessage("a gated Stutter replaced by a Drive in its gap: the largest step " + juce::String(step, 5) + ", the Drive's own " + juce::String(own, 5));
            expectLessThan(step, 1.5 * own, "Stutter to Drive in its gap");
        }
    }
};

static V3NoClickSwitchTests v3NoClickSwitchTests;

/**
    The second run of the click fixes, bundle 2: values that step ("Values held per sub-block", "Effect values without
    a ramp", "Effects reaching zero", "Shimmer ceiling"; TODO 48's glide, pan route and effect route). A value moved by
    a fast source is rendered in host blocks of 1, where every value already moves sample by sample, and of 64; held
    for a sub-block or a 32-sample piece it steps at that rate, and the band above 3 kHz at 64 is louder.
*/
class V3NoClickValueTests final : public juce::UnitTest
{
public:
    V3NoClickValueTests() : juce::UnitTest("V3 never clicks on its own: values", "V3") {}

    void runTest() override
    {
        SampleLibrary::instance().loadNow(0, 0);
        voiceValuesMoveSmoothly();
        glideMovesSmoothly();
        effectValuesMoveSmoothly();
        effectsReachingZero();
        delayModeSwitched();
        brokenSampleInADelay();
        pumpUnderLoops();
        shimmerSwitchedOnMidTail();
        grainCloudChanges();
        shimmerTailDecays();
    }

private:
    static constexpr double kMargin = 3.0;   // dB the band at 64 may be over the band at 1
    static constexpr double kFloor = -90.0;  // dBFS above 3 kHz under which a band counts as clean (the crackle paper's)

    /** The band above 3 kHz at block 64 against block 1: over by at most kMargin, or under kFloor. */
    void compareBlocks(const juce::String& what, double at1, double at64)
    {
        logMessage(what + ": above 3 kHz " + juce::String(at64, 1) + " dBFS at a block of 64, " + juce::String(at1, 1) + " at 1");
        expectLessThan(at64 < kFloor ? 0.0 : at64 - std::max(at1, -140.0), kMargin, what);
    }

    static PartSettings underLfo(PartSettings s, int destination)
    {
        s.voice.lfos[0].shape = LfoShape::sine;
        s.voice.lfos[0].rateHz = 20.0f;
        MatrixSlot route;
        route.source = ModSource::lfo1;
        route.destination = destination;
        route.amount = 1.0f;
        s.voice.matrix.add(route);
        return s;
    }

    static double voiceBand(const PartSettings& s, int key, int block)
    {
        auto part = makePart();
        const auto x = play(*part, s, { { at(0.05), {} }, { at(0.3), { on(key) } } }, block);
        return loudestMs(highBand(x), ix(0.1), ix(0.35));
    }

    /** M1 and TODO 48's pan: every value a route can move in every generator and processor, and each generator's pan
        (the voice's pan route lands there too), under a 20 Hz sine at full depth. */
    void voiceValuesMoveSmoothly()
    {
        beginTest("a voice's values under a fast LFO move without a step at the sub-block rate");
        for (int type = 1; type < GeneratorSlot::typeCount; ++type)
        {
            const auto sound = V3NoClickSwitchTests::ofType(type);
            const int key = V3NoClickSwitchTests::keyFor(type);
            const auto& d = GeneratorSlot::typeTable().descriptor(type);
            const juce::String typeName = d.name;
            const auto check = [&](const juce::String& value, int destination)
            {
                const auto s = underLfo(sound, destination);
                compareBlocks(typeName + " " + value, voiceBand(s, key, 1), voiceBand(s, key, 64));
            };
            check("pan", modDestination::generator(0, modDestination::generatorField::pan));
            for (int i = 0; i < d.usedParams; ++i)
                if (d.params[static_cast<std::size_t>(i)].modulatable)
                    check(d.params[static_cast<std::size_t>(i)].name, modDestination::generatorParameter(0, i));
        }
        {
            const auto s = underLfo(sineSound(PlayMode::poly), modDestination::pan);
            compareBlocks("the voice's pan", voiceBand(s, 57, 1), voiceBand(s, 57, 64));
        }
        for (int type = 1; type < ProcessorSlot::typeCount; ++type)
        {
            const auto& d = ProcessorSlot::typeTable().descriptor(type);
            for (int i = 0; i < d.usedParams; ++i)
                if (d.params[static_cast<std::size_t>(i)].modulatable)
                {
                    const auto s = underLfo(V3NoClickSwitchTests::sineThrough(type), modDestination::processorParameter(0, i));
                    compareBlocks(juce::String(d.name) + " " + d.params[static_cast<std::size_t>(i)].name, voiceBand(s, 57, 1), voiceBand(s, 57, 64));
                }
        }
    }

    /** TODO 48: a glide set in the sound moved the pitch once a sub-block. A two-octave legato glide on a 110 Hz sine,
        of 2 ms and of 50 ms. */
    void glideMovesSmoothly()
    {
        beginTest("a glide set in the sound moves without a step at the sub-block rate");
        for (const float seconds : { 0.002f, 0.05f })
        {
            const auto band = [&](int block)
            {
                auto part = makePart();
                auto s = sineSound(PlayMode::legato);
                s.voice.glideSeconds = seconds;
                const auto x = play(*part, s, { { at(0.1), {} }, { at(0.4), { on(45) } }, { at(0.3), { on(69) } } }, block);
                return loudestMs(highBand(x), ix(0.498), ix(0.5 + seconds + 0.01));
            };
            compareBlocks("a " + juce::String(seconds * 1000.0f, 0) + " ms glide two octaves up", band(1), band(64));
        }
    }

    /** One insert on the sine sound's part. */
    static EngineSettings withInsert(const InsertSettings& insert)
    {
        EngineSettings s;
        s.parts[0] = sineSound(PlayMode::poly);
        s.inserts[0][0] = insert;
        return s;
    }

    /** TODO 48's effect route and "Effect values without a ramp": every value a route can move in every insert type,
        under a global 20 Hz sine at half depth around its default, on a held 220 Hz sine. */
    void effectValuesMoveSmoothly()
    {
        beginTest("an effect's values under a fast global LFO move without a step at the route's 32-sample rate");
        for (int type = 1; type < insertType::count; ++type)
        {
            const auto& d = insertDescriptor(type);
            for (int i = 0; i < d.usedParams; ++i)
            {
                if (! d.params[static_cast<std::size_t>(i)].modulatable)
                    continue;
                const auto band = [&](int block)
                {
                    auto engine = std::make_unique<EngineV3>();
                    engine->prepare(kRate, block, 1);
                    auto s = withInsert(InsertSettings::of(type));
                    s.parts[0].globalLfos[0].shape = LfoShape::sine;
                    s.parts[0].globalLfos[0].rateHz = 20.0f;
                    s.parts[0].effectRoutes[0].source = ModSource::glfo1;
                    s.parts[0].effectRoutes[0].destination = effectDestination::insert(0, i);
                    s.parts[0].effectRoutes[0].amount = 0.5f;
                    const auto x = playEngine(*engine, s, { { at(0.05), {} }, { at(0.3), { on(57) } } }, block);
                    return loudestMs(highBand(x), ix(0.1), ix(0.35));
                };
                compareBlocks(juce::String(d.name) + " " + d.params[static_cast<std::size_t>(i)].name, band(1), band(64));
            }
        }
    }

    /** C12: an effect taken to exactly 0 cut instead of fading, and came back from an emptied or stale state. Each
        value taken to 0 and back on a held 220 Hz sine, over 300 ms and in one block: above 3 kHz no more than 20 dB
        over the same moves stopping at 0.01. */
    void effectsReachingZero()
    {
        beginTest("an effect taken to 0 and back fades as one stopping short of 0");
        struct Case { const char* name; int type; int index; float value; std::vector<std::pair<int, float>> units; };
        const std::vector<Case> cases {
            { "Chorus Depth", insertType::chorus, 1, 0.5f, {} },
            { "Phaser Depth", insertType::phaser, 1, 0.6f, {} },
            { "Drive Mix", insertType::drive, 1, 1.0f, { { 0, 0.5f } } },
            { "Delay Mix", insertType::delay, 2, 0.4f, { { 0, 120.0f }, { 1, 0.5f } } },
            { "Compressor Mix", insertType::compressor, 1, 1.0f, { { 0, 0.7f } } } };
        for (const auto& c : cases)
            for (const bool slowly : { true, false })
            {
                const auto band = [&](float bottom)
                {
                    std::vector<std::pair<int, float>> units(c.units);
                    units.push_back({ c.index, c.value });
                    const auto at_ = [&](float value)
                    {
                        auto insert = InsertSettings::of(c.type, {});
                        for (const auto& [i, u] : units)
                            setUnits(insert.p, insertDescriptor(c.type), i, u);
                        setUnits(insert.p, insertDescriptor(c.type), c.index, value);
                        return withInsert(insert);
                    };
                    std::vector<EngineStage> stages { { at_(c.value), at(0.05), {} }, { at_(c.value), at(0.3), { on(57) } } };
                    const int steps = slowly ? 30 : 1;
                    for (int k = 1; k <= steps; ++k)
                        stages.push_back({ at_(c.value + (bottom - c.value) * static_cast<float>(k) / static_cast<float>(steps)), at(0.01), {} });
                    stages.push_back({ at_(bottom), at(0.2), {} });
                    for (int k = 1; k <= steps; ++k)
                        stages.push_back({ at_(bottom + (c.value - bottom) * static_cast<float>(k) / static_cast<float>(steps)), at(0.01), {} });
                    stages.push_back({ at_(c.value), at(0.3), {} });
                    auto engine = std::make_unique<EngineV3>();
                    engine->prepare(kRate, 32, 1);
                    const auto x = playEngineStages(*engine, stages, 32);
                    return loudestMs(highBand(x), ix(0.34), x.size());
                };
                const double zero = band(0.0f), near = band(0.01f);
                const juce::String what = juce::String(c.name) + (slowly ? " over 300 ms" : " in one block");
                logMessage(what + ": above 3 kHz to 0 and back " + juce::String(zero, 1) + " dBFS, to 0.01 and back " + juce::String(near, 1));
                expectLessThan(zero - std::max(near, -140.0), 20.0, what);
            }
    }

    /** C12: the Delay's Mode switched cleared both lines in one sample. Tape to Ping-Pong and back with echoes
        ringing: the band above 3 kHz around the switch no louder than in either mode's steady echoes (under the floor
        counts as clean). The paper's "largest step no larger than the echoes' own" cannot hold for any fade: the
        echoes partly cancel the held sine (120 ms is 26.4 of its periods), so the steady sound's steepest step is a
        third of the dry sine's, and fading the echoes out passes through the dry sine. */
    void delayModeSwitched()
    {
        beginTest("the Delay's mode switched with echoes ringing fades the echoes out and in");
        const auto sound = [](float mode)
        {
            return withInsert(InsertSettings::of(insertType::delay, { { 0, 120.0f }, { 1, 0.6f }, { 2, 0.5f }, { 5, mode } }));
        };
        const auto run = [&](const std::vector<EngineStage>& stages)
        {
            auto engine = std::make_unique<EngineV3>();
            engine->prepare(kRate, 32, 1);
            return playEngineStages(*engine, stages, 32);
        };
        double steady = -240.0;
        for (const float mode : { 0.0f, 1.0f })
        {
            const auto x = run({ { sound(mode), at(0.05), {} }, { sound(mode), at(1.0), { on(57) } } });
            steady = std::max(steady, loudestMs(highBand(x), ix(0.6), ix(1.05)));
        }
        for (const float mode : { 1.0f, 0.0f })
        {
            const auto x = run({ { sound(1.0f - mode), at(0.05), {} }, { sound(1.0f - mode), at(0.6), { on(57) } }, { sound(mode), at(0.4), {} } });
            const double band = loudestMs(highBand(x), ix(0.65) - 32, ix(0.75));
            const juce::String what = mode > 0.5f ? "Tape to Ping-Pong" : "Ping-Pong to Tape";
            logMessage(what + ": above 3 kHz around the switch " + juce::String(band, 1) + " dBFS, the steady echoes' " + juce::String(steady, 1));
            expectLessThan(band < kFloor ? 0.0 : band - std::max(steady, -140.0), 6.0, what);
        }
    }

    /** L12: the rack zeroed a broken sample itself, so the slot's guard never cleared the effect, and a NaN in a
        delay's line muted it until a panic. One NaN into a delay: the slot sounds again from the next block. */
    void brokenSampleInADelay()
    {
        beginTest("a broken sample into a delay leaves it sounding from the next block");
        InsertSlot slot;
        slot.prepare(kRate, 64);
        const auto settings = InsertSettings::of(insertType::delay, { { 0, 120.0f }, { 1, 0.6f }, { 2, 0.5f } });
        juce::AudioBuffer<float> block(2, 64);
        std::vector<float> out;
        double phase = 0.0;
        for (int b = 0; b < at(1.0) / 64; ++b)
        {
            for (int i = 0; i < 64; ++i)
            {
                const float v = 0.3f * static_cast<float>(std::sin(phase));
                phase += 2.0 * juce::MathConstants<double>::pi * 220.0 / kRate;
                block.setSample(0, i, v);
                block.setSample(1, i, v);
            }
            if (b == at(0.5) / 64)
            {
                block.setSample(0, 10, std::numeric_limits<float>::quiet_NaN());
                block.setSample(1, 10, std::numeric_limits<float>::quiet_NaN());
            }
            slot.process(block, settings, {});
            out.insert(out.end(), block.getReadPointer(0), block.getReadPointer(0) + 64);
        }
        const auto rms = [&](std::size_t from, std::size_t to)
        {
            double sum = 0.0;
            for (std::size_t i = from; i < to; ++i)
                sum += static_cast<double>(out[i]) * out[i];
            return juce::Decibels::gainToDecibels(std::sqrt(sum / static_cast<double>(to - from)), -240.0);
        };
        const std::size_t broken = static_cast<std::size_t>(at(0.5) / 64 * 64);
        const double before = rms(ix(0.3), broken), next = rms(broken + 64, broken + 128), later = rms(ix(0.8), ix(1.0));
        logMessage("the delay's level before the NaN " + juce::String(before, 1) + " dBFS, the next block " + juce::String(next, 1)
                   + ", 300 ms on " + juce::String(later, 1));
        expectGreaterThan(next, before - 10.0, "the next block");
        expectGreaterThan(later, before - 6.0, "300 ms on");
    }

    /** C14: the Pump's gain was a pure function of the beat, so a host loop or a division change stepped it. A DC
        through the Pump: its gain's change per sample no larger than its designed curve's steepest. */
    void pumpUnderLoops()
    {
        beginTest("the Pump under a host loop and a division change moves no faster than its own curve");
        const double perSample = 2.0 / kRate; // 120 bpm
        const auto gains = [&](const std::function<double(double)>& beatAt, const std::function<int(double)>& divisionAt, double seconds)
        {
            InsertSlot slot;
            slot.prepare(kRate, 64);
            juce::AudioBuffer<float> block(2, 64);
            std::vector<float> g;
            for (int b = 0; b < at(seconds) / 64; ++b)
            {
                const double t = static_cast<double>(b * 64) / kRate;
                block.clear();
                for (int i = 0; i < 64; ++i)
                {
                    block.setSample(0, i, 0.5f);
                    block.setSample(1, i, 0.5f);
                }
                InsertContext context;
                context.bpm = 120.0;
                context.beatsAtStart = beatAt(t);
                context.beatsPerSample = perSample;
                slot.process(block, InsertSettings::of(insertType::pump, { { 0, 0.8f }, { 1, static_cast<float>(divisionAt(t)) }, { 2, 0.5f } }), context);
                for (int i = 0; i < 64; ++i)
                    g.push_back(block.getSample(0, i) / 0.5f);
            }
            return g;
        };
        const auto steepest = [](const std::vector<float>& g, std::size_t from)
        {
            double worst = 0.0;
            for (std::size_t i = std::max<std::size_t>(from, 1); i < g.size(); ++i)
                worst = std::max(worst, std::abs(static_cast<double>(g[i]) - g[i - 1]));
            return worst;
        };
        const auto steady = [&](int division) { return steepest(gains([](double t) { return 2.0 * t; }, [=](double) { return division; }, 4.0), 64); };
        const int bar = 13, quarter = 8, eighth = 5;
        const double ownBar = steady(bar), ownQuarter = steady(quarter), ownEighth = steady(eighth);
        for (const double loop : { 3.0, 15.0 })
        {
            const auto g = gains([=](double t) { return std::fmod(2.0 * t, loop); }, [=](double) { return bar; }, 9.0);
            const double worst = steepest(g, 64);
            const juce::String what = "a loop of " + juce::String(loop, 0) + " beats under a bar's Pump";
            logMessage(what + ": the gain's largest step " + juce::String(worst, 5) + ", its curve's own " + juce::String(ownBar, 5));
            expectLessThan(worst, ownBar * 1.01, what);
        }
        {
            const auto g = gains([](double t) { return 2.0 * t; }, [](double t) { return t < 1.13 ? quarter : eighth; }, 3.0);
            const double worst = steepest(g, 64), own = std::max(ownQuarter, ownEighth);
            logMessage("a quarter's Pump changed to an eighth's mid-beat: the gain's largest step " + juce::String(worst, 5) + ", the curves' own "
                       + juce::String(own, 5));
            expectLessThan(worst, own * 1.01, "a division change mid-beat");
        }
    }

    /** The plate's shimmer switched on replayed what its shifter held from the last time it was on. A plate whose
        shimmer played on one note, was off through 6 s of silence and a second note, and comes on: against the same
        with the first note never played, nothing left over. */
    void shimmerSwitchedOnMidTail()
    {
        beginTest("shimmer switched on mid-tail starts from an empty shifter");
        const auto render = [&](bool firstNote)
        {
            InsertSlot slot;
            slot.prepare(kRate, 64);
            juce::AudioBuffer<float> block(2, 64);
            std::vector<float> out;
            double phase = 0.0;
            for (int b = 0; b < at(8.0) / 64; ++b)
            {
                const double t = static_cast<double>(b * 64) / kRate;
                const bool sounding = (firstNote && t < 0.5) || (t >= 6.5 && t < 7.5);
                const double hz = t < 0.5 ? 880.0 : 220.0;
                for (int i = 0; i < 64; ++i)
                {
                    const float v = sounding ? 0.3f * static_cast<float>(std::sin(phase)) : 0.0f;
                    phase += 2.0 * juce::MathConstants<double>::pi * hz / kRate;
                    block.setSample(0, i, v);
                    block.setSample(1, i, v);
                }
                const float shimmer = t < 0.5 || t >= 7.0 ? 0.5f : 0.0f;
                slot.process(block, InsertSettings::of(insertType::reverb, { { 0, 0.2f }, { 1, 0.5f }, { 2, 0.5f }, { 6, shimmer } }), {});
                out.insert(out.end(), block.getReadPointer(0), block.getReadPointer(0) + 64);
            }
            return out;
        };
        const auto stale = render(true), fresh = render(false);
        const double before = residualDb(stale, fresh, ix(6.5), ix(7.0)), after = residualDb(stale, fresh, ix(7.0), ix(7.2));
        logMessage("against a plate that never played the first note: " + juce::String(before, 1) + " dBFS before the shimmer comes on, "
                   + juce::String(after, 1) + " after");
        expectLessThan(after, std::max(before, -100.0) + 6.0, "after the shimmer comes on");
    }

    /** C15: the Grain insert's cloud level fell at once when it thinned, and a freeze let grains run into the oldest
        sound, an unfreeze into the newest. A held 220 Hz sine through a cloud: above 3 kHz at each change within
        6 dB of the steady cloud's, or under -90 dBFS. */
    void grainCloudChanges()
    {
        beginTest("the Grain insert's density, freeze and unfreeze move without a step");
        const auto grain = [](float density, bool freeze)
        {
            return withInsert(InsertSettings::of(insertType::grain, { { 0, 200.0f }, { 1, density }, { 2, 50.0f }, { 3, 0.0f },
                                                                       { 5, 0.0f }, { 6, freeze ? 1.0f : 0.0f }, { 7, 0.5f } }));
        };
        const auto run = [&](const std::vector<EngineStage>& stages)
        {
            auto engine = std::make_unique<EngineV3>();
            engine->prepare(kRate, 64, 1);
            return playEngineStages(*engine, stages, 64);
        };
        const auto steadyBand = [&](float density, bool freeze)
        {
            const auto x = run({ { grain(density, false), at(0.05), {} }, { grain(density, false), at(0.6), { on(57) } }, { grain(density, freeze), at(0.6), {} } });
            return loudestMs(highBand(x), ix(0.8), ix(1.25));
        };
        const double steady = std::max({ steadyBand(20.0f, false), steadyBand(25.0f, false), steadyBand(20.0f, true) });
        const auto check = [&](const juce::String& what, double band)
        {
            logMessage(what + ": above 3 kHz " + juce::String(band, 1) + " dBFS, the steady cloud's " + juce::String(steady, 1));
            expectLessThan(band < kFloor ? 0.0 : band - std::max(steady, -140.0), 6.0, what);
        };
        {
            const auto x = run({ { grain(20.0f, false), at(0.05), {} }, { grain(20.0f, false), at(0.6), { on(57) } }, { grain(25.0f, false), at(0.4), {} } });
            check("Density 20 to 25", loudestMs(highBand(x), ix(0.64), ix(1.0)));
        }
        {
            const auto x = run({ { grain(20.0f, false), at(0.05), {} }, { grain(20.0f, false), at(0.6), { on(57) } }, { grain(20.0f, true), at(0.4), {} } });
            check("freeze with Position under Size", loudestMs(highBand(x), ix(0.64), ix(1.0)));
        }
        {
            // frozen on the A, the sine moved to the E while frozen, then unfrozen: the recording starts again on the E
            const auto x = run({ { grain(20.0f, false), at(0.05), {} }, { grain(20.0f, false), at(0.6), { on(57) } }, { grain(20.0f, true), at(0.3), { off(57), on(64) } },
                                 { grain(20.0f, false), at(0.5), {} } });
            check("unfreeze", loudestMs(highBand(x), ix(0.94), ix(1.4)));
        }
    }

    /** The sweep (D432): at Size 1 and Damping 0 with Shimmer 0.75 or more the plate's tail grew to full scale and
        stayed. Size 1, Damping 0, Shimmer 1, a 220 Hz sine for 3 s, soft and hot: the tail 10 s after the key-up under
        its level while held, and falling at least a third as fast as the plate's own without shimmer (a lone sine is
        the hardest case measured; the sweep's two-note sound falls at half the plain plate's rate or more). A plain
        plate at Size 1 rings for about 45 s, so the paper's "40 dB down 10 s after the key-up" cannot be met. */
    void shimmerTailDecays()
    {
        beginTest("the plate's shimmer never holds its tail");
        const auto render = [&](float shimmer, float level = 0.3f)
        {
            InsertSlot slot;
            slot.prepare(kRate, 512);
            juce::AudioBuffer<float> block(2, 512);
            std::vector<float> out;
            double phase = 0.0;
            for (int b = 0; b < at(24.0) / 512; ++b)
            {
                const bool sounding = b * 512 < at(3.0);
                for (int i = 0; i < 512; ++i)
                {
                    const float v = sounding ? level * static_cast<float>(std::sin(phase)) : 0.0f;
                    phase += 2.0 * juce::MathConstants<double>::pi * 220.0 / kRate;
                    block.setSample(0, i, v);
                    block.setSample(1, i, v);
                }
                slot.process(block, InsertSettings::of(insertType::reverb, { { 0, 1.0f }, { 1, 0.0f }, { 2, 1.0f }, { 6, shimmer } }), {});
                out.insert(out.end(), block.getReadPointer(0), block.getReadPointer(0) + 512);
            }
            return out;
        };
        const auto peak = [](const std::vector<float>& x, double from, double to)
        {
            double p = 1.0e-12;
            for (std::size_t i = ix(from); i < std::min(ix(to), x.size()); ++i)
                p = std::max(p, std::abs(static_cast<double>(x[i])));
            return juce::Decibels::gainToDecibels(p, -240.0);
        };
        // the late fall in dB a second: a line through each second's peak from 8 to 23 s
        const auto fall = [&](const std::vector<float>& x)
        {
            double st = 0.0, sp = 0.0, stt = 0.0, stp = 0.0;
            int n = 0;
            for (double t = 8.0; t < 23.0; t += 1.0, ++n)
            {
                const double p = peak(x, t, t + 1.0);
                st += t; sp += p; stt += t * t; stp += t * p;
            }
            return -(n * stp - st * sp) / (n * stt - st * st);
        };
        for (const float level : { 0.03f, 0.3f })
        {
            const auto shimmer = render(1.0f, level), plain = render(0.0f, level);
            const double held = peak(shimmer, 0.5, 3.0), after10 = peak(shimmer, 13.0, 14.0), rate = fall(shimmer), plainRate = fall(plain);
            const juce::String what = "a sine at " + juce::String(juce::Decibels::gainToDecibels(level), 1) + " dBFS";
            logMessage("Size 1, Damping 0, Shimmer 1, " + what + ": held " + juce::String(held, 1) + " dBFS, 10 s after the key-up "
                       + juce::String(after10, 1) + "; falling " + juce::String(rate, 2) + " dB a second, the plate without shimmer "
                       + juce::String(plainRate, 2));
            expectLessThan(after10, held, what + ", 10 s after the key-up");
            expectGreaterThan(rate, plainRate / 3.0, what + ", the tail's fall");
        }
    }
};

static V3NoClickValueTests v3NoClickValueTests;

/**
    The second run of the click fixes, bundle 3: layers and stopping ("Layer mix", "Layer tails", "Kill fades",
    "Unison phases" in ENGINE-CLICK-FIXES.md). On a whole engine, mono out.
*/
class V3NoClickLayerTests final : public juce::UnitTest
{
public:
    V3NoClickLayerTests() : juce::UnitTest("V3 never clicks on its own: layers and stopping", "V3") {}

    void runTest() override
    {
        layerMixMoves();
        layerTails();
        stopFades();
        allSoundOffFades();
        cutSoundFades();
        soundChangeEndsTheSoundBefore();
        layerSoundChangeKeepsTheOther();
        layerChangeReadsValuesNotPadding();
        unisonStackPhases();
    }

private:
    static constexpr double kMargin = 3.0;  // dB a move may be over the steady sound above 3 kHz
    static constexpr double kFloor = -90.0; // dBFS above 3 kHz under which a band counts as clean (the crackle paper's)

    /** The band above 3 kHz around a move against the steady sound's: over by at most kMargin, or under kFloor. */
    void againstSteady(const juce::String& what, double moving, double steady)
    {
        logMessage(what + ": above 3 kHz " + juce::String(moving, 1) + " dBFS, steady " + juce::String(steady, 1));
        expectLessThan(moving < kFloor ? 0.0 : moving - std::max(steady, -140.0), kMargin, what);
    }

    static PartSettings sawSound(PlayMode mode)
    {
        auto s = sineSound(mode);
        setUnits(s.voice.generators[0].p, VaGenerator::descriptor(), VaGenerator::shape, static_cast<float>(Wave::saw));
        return s;
    }

    static EngineSettings twoSines()
    {
        EngineSettings s;
        s.parts[0] = sineSound(PlayMode::poly);
        s.parts[1] = sineSound(PlayMode::poly);
        return s;
    }

    /** 0.23.0: a sound loaded into layer A while layer B holds a note: A fades out over 10 ms in the same unit and B's
        note plays on as if nothing happened (sample for sample against B alone, after A's fade), with no click; the
        next key plays A's new sound. */
    void layerSoundChangeKeepsTheOther()
    {
        beginTest("a layer's own sound change keeps the other layer's held note, with no cut and no click");
        for (const int block : { 1, 64, 512 })
        {
            const juce::String what = "a block of " + juce::String(block);
            auto before = twoSines();
            before.mix[1].transpose = 7;
            auto after = before;
            after.parts[0].voice.generators[0].level = 0.4f;
            for (auto& part : after.parts)
                part.soundGeneration = before.parts[0].soundGeneration + 1;
            auto engine = std::make_unique<EngineV3>();
            engine->prepare(kRate, block, 1);
            const auto x = playEngineStages(*engine, { { before, at(0.2), { on(45) } },
                                                      { after, at(0.4), {} },
                                                      { after, at(0.2), { on(57) } } }, block);
            expectEquals(engine->earlierSoundsRinging(), 0, "no unit faded: " + what);
            expectEquals(engine->layerChangingForTesting(), -1, "the layer's change done: " + what);

            // B alone, the same key held through the same change (A empty before and after)
            auto bBefore = before;
            for (auto& g : bBefore.parts[0].voice.generators)
                g.type = generatorType::off;
            for (auto& p : bBefore.parts[0].voice.processors)
                p.type = processorType::off;
            auto bAfter = bBefore;
            for (auto& part : bAfter.parts)
                part.soundGeneration = before.parts[0].soundGeneration + 1;
            auto alone = std::make_unique<EngineV3>();
            alone->prepare(kRate, block, 1);
            const auto y = playEngineStages(*alone, { { bBefore, at(0.2), { on(45) } }, { bAfter, at(0.4), {} } }, block);

            const std::size_t change = ix(0.2);
            double bPeak = 0.0, apart = 0.0;
            for (std::size_t i = change + ix(0.1); i < std::min(y.size(), x.size()) && i < change + ix(0.4); ++i)
            {
                bPeak = std::max(bPeak, std::abs(static_cast<double>(y[i])));
                apart = std::max(apart, std::abs(static_cast<double>(x[i]) - y[i]));
            }
            logMessage("  " + what + ": layer B's held note 100 to 400 ms after A's change, against B alone: "
                       + juce::String(juce::Decibels::gainToDecibels(apart / std::max(bPeak, 1.0e-12), -240.0), 1) + " dB apart");
            expectGreaterThan(bPeak, 0.05, "B's note sounds, " + what);
            expectLessThan(apart, 0.01 * bPeak, "B's note plays on as B alone does, " + what);
            const auto band = highBand(x);
            againstSteady("A's change under B's held note, " + what, loudestMs(band, change - 48, change + 1200), loudestMs(band, ix(0.1), change - 48));
            double next = 0.0;
            for (std::size_t i = ix(0.65); i < x.size(); ++i)
                next = std::max(next, std::abs(static_cast<double>(x[i])));
            expectGreaterThan(next, bPeak * 1.2, "the next key plays A's new sound with B, " + what);
        }
    }

    /** 0.26.0 (D623): which layer changed is read from the values. The bytes between them (an LFO's after its Sync
        switch) are whatever the copy that filled them left, and differed from block to block in a Release build: a
        load into layer B found layer A "changed" and ended its notes there, while the Debug build kept them. */
    void layerChangeReadsValuesNotPadding()
    {
        beginTest("a layer's own sound change is found by the values, whatever lies between them");
        static_assert(offsetof(LfoSettings, division) > offsetof(LfoSettings, sync) + sizeof(bool), "an LFO's settings have a gap after Sync");
        const auto before = std::make_unique<EngineSettings>(twoSines());
        auto after = std::make_unique<EngineSettings>(*before);
        after->parts[1].voice.generators[0].level = 0.4f; // layer B's new sound
        // layer A's values as they were, the gap after its first LFO's Sync filled otherwise
        auto* bytes = reinterpret_cast<unsigned char*>(&after->parts[0].voice.lfos[0]);
        for (auto i = offsetof(LfoSettings, sync) + sizeof(bool); i < offsetof(LfoSettings, division); ++i)
            bytes[i] = static_cast<unsigned char>(bytes[i] ^ 0xa5u);
        expect(after->parts[0] == before->parts[0], "layer A's values are the same");
        expectEquals(EngineV3::onlyLayerChanged(*after, *before), 1, "layer B alone changed");
        expect(*before == *std::make_unique<EngineSettings>(*before), "a copy is the same sound");
    }

    /** C5: a layer's level, pan and effects share ramped over one host block, one sample at a block of 1. Two layers
        of a 110 Hz sine, each move made at 0.3 s at blocks of 1, 32, 64 and 512. Solo silences the other layer and
        Detune moves both layers' fine tuning (the app's, SynthAudioProcessor.cpp): both are moves of the mix here. */
    void layerMixMoves()
    {
        beginTest("a layer's level, pan and effects share move without a step at any block size");
        struct Case { const char* name; std::function<void(EngineSettings&)> change; bool chorus; };
        const std::vector<Case> cases {
            { "layer B silenced, as Solo A does", [](EngineSettings& s) { s.mix[1].levelDb = -100.0f; }, false },
            { "layer A 12 dB down", [](EngineSettings& s) { s.mix[0].levelDb = -12.0f; }, false },
            { "layer A panned hard right", [](EngineSettings& s) { s.mix[0].pan = 1.0f; }, false },
            { "layer A's effects share to 0, past a chorus", [](EngineSettings& s) { s.mix[0].fx = 0.0f; }, true },
            { "layer B 7 cents up, as Detune moves it", [](EngineSettings& s) { s.mix[1].fineCents = 7.0f; }, false },
        };
        for (const auto& c : cases)
            for (const int block : { 1, 32, 64, 512 })
            {
                auto before = twoSines();
                if (c.chorus)
                    before.master[0] = InsertSettings::of(insertType::chorus);
                auto after = before;
                c.change(after);
                auto engine = std::make_unique<EngineV3>();
                engine->prepare(kRate, block, 1);
                const auto x = playEngineStages(*engine, { { before, at(0.3), { on(45) } }, { after, at(0.4), {} } }, block);
                const auto band = highBand(x);
                const double moving = loudestMs(band, ix(0.3) - 48, ix(0.36));
                const double steady = std::max(loudestMs(band, ix(0.1), ix(0.29)), loudestMs(band, ix(0.45), ix(0.7)));
                againstSteady(juce::String(c.name) + ", a block of " + juce::String(block), moving, steady);
            }
    }

    /** C8: a layer whose slots were all switched Off stopped running its inserts the block its voices ended: its
        plate's tail stopped there, and came back from where it stopped when the layer played again. Layer B alone, a
        220 Hz sine into a large plate; its generator switched Off after the key-up; played again 1 s later. */
    void layerTails()
    {
        beginTest("a layer switched Off keeps its effects' tails, and plays again from clean lines");
        EngineSettings playing;
        playing.parts[0] = PartSettings {}; // layer A empty: B plays alone
        playing.parts[1] = sineSound(PlayMode::poly);
        playing.inserts[1][0] = InsertSettings::of(insertType::reverb, { { 0, 0.9f }, { 1, 0.3f }, { 2, 0.5f } });
        auto empty = playing;
        empty.parts[1].voice.generators[0].type = generatorType::off;
        const auto render = [&](const EngineSettings& middle)
        {
            auto engine = std::make_unique<EngineV3>();
            engine->prepare(kRate, 64, 1);
            return playEngineStages(*engine, { { playing, at(0.3), { on(57) } }, { playing, at(0.05), { off(57) } },
                                               { middle, at(1.0), {} }, { playing, at(0.5), { on(57) } } }, 64);
        };
        const auto kept = render(playing), switched = render(empty);
        const auto band = highBand(switched), keptBand = highBand(kept);
        // The voice ends in the middle stretch (its 0.3 s release, then the slot's own fade): the tail runs through it.
        const double moving = loudestMs(band, ix(0.35), ix(1.35));
        const double steady = loudestMs(keptBand, ix(0.35), ix(1.35));
        againstSteady("the tail through the voice's end", moving, steady);
        double tail = 0.0;
        for (std::size_t i = ix(1.0); i < ix(1.3); ++i)
            tail = std::max(tail, std::abs(static_cast<double>(switched[i])));
        logMessage("the tail 0.65 to 0.95 s after the key-up: " + juce::String(juce::Decibels::gainToDecibels(tail, -240.0), 1) + " dBFS");
        expectGreaterThan(tail, 1.0e-4, "the plate rings on after the voice has ended");
        // Played again: its start as the layer that never went Off starts again (no line coming back from where it stopped).
        againstSteady("played again", loudestMs(band, ix(1.35), ix(1.45)), loudestMs(keptBand, ix(1.35), ix(1.45)));
    }

    /** C6: Stop faded the host's buffer over 3 ms or the block, a cut at a block of 1. A held 55 Hz saw stopped at
        blocks of 1, 32 and 512: the stop no brighter than the saw, silent 10 ms on. */
    void stopFades()
    {
        beginTest("Stop fades the whole output over 10 ms at any block size");
        for (const int block : { 1, 32, 512 })
        {
            auto engine = std::make_unique<EngineV3>();
            engine->prepare(kRate, block, 1);
            EngineSettings s;
            s.parts[0] = sawSound(PlayMode::poly);
            auto x = playEngine(*engine, s, { { at(0.3), { on(33) } } }, block);
            engine->stopWithFade();
            const auto rest = playEngine(*engine, s, { { at(0.2), {} } }, block);
            x.insert(x.end(), rest.begin(), rest.end());
            const auto band = highBand(x);
            const std::size_t stop = ix(0.3);
            againstSteady("Stop at a block of " + juce::String(block), loudestMs(band, stop - 48, stop + 600), loudestMs(band, ix(0.1), stop - 48));
            std::size_t last = stop;
            for (std::size_t i = stop; i < x.size(); ++i)
                if (x[i] != 0.0f)
                    last = i;
            logMessage("  sounding " + juce::String(static_cast<double>(last + 1 - stop) / kRate * 1000.0, 2) + " ms after Stop");
            expectWithinAbsoluteError(static_cast<double>(last + 1 - stop), kRate * EngineV3::killFadeSeconds, 1.0, "10 ms long");
        }
    }

    /** C7: All Sound Off dropped the output to 0 in one sample (the sweep: -35.9 dBFS above 3 kHz on a dry 110 Hz
        sine), the effects and earlier sounds at the block's start. A held 110 Hz sine at -18 dBFS, a plate ringing on the
        master, the event mid-block. */
    void allSoundOffFades()
    {
        beginTest("All Sound Off fades the whole output over 10 ms");
        auto engine = std::make_unique<EngineV3>();
        engine->prepare(kRate, 64, 1);
        EngineSettings s;
        s.parts[0] = sineSound(PlayMode::poly);
        s.parts[0].voice.generators[0].level = juce::Decibels::decibelsToGain(-18.0f) * 2.0f;
        s.master[0] = InsertSettings::of(insertType::reverb);
        auto soundOff = event(Type::allSoundOff);
        soundOff.sampleOffset = 20;
        const auto x = playEngine(*engine, s, { { at(0.3), { on(45) } }, { at(0.3), { soundOff } } }, 64);
        const std::size_t at0 = ix(0.3) + 20;
        againstSteady("All Sound Off", loudestMs(highBand(x), at0 - 48, at0 + 600), loudestMs(highBand(x), ix(0.1), at0 - 48));
        double after = 0.0;
        for (std::size_t i = at0 + static_cast<std::size_t>(kRate * EngineV3::killFadeSeconds); i < x.size(); ++i)
            after = std::max(after, std::abs(static_cast<double>(x[i])));
        expectEquals(after, 0.0, "silent 10 ms after the event, the plate's tail too");
        expectEquals(engine->earlierSoundsRinging(), 0);
    }

    /** C20: a fourth quick preset change found no idle unit and cut the fading one furthest down at once, a step of
        up to its level times its fade. Five sounds 100 ms apart, each with its own held note. */
    void cutSoundFades()
    {
        beginTest("a sound cut to make room for a new one fades out over 10 ms");
        auto engine = std::make_unique<EngineV3>();
        engine->prepare(kRate, 64, 1);
        std::vector<EngineStage> stages;
        for (int k = 0; k < 5; ++k)
        {
            EngineSettings s;
            s.parts[0] = sineSound(PlayMode::poly);
            s.parts[0].voice.generators[0].level = 0.3f + 0.05f * static_cast<float>(k); // a sound of its own each
            s.parts[0].soundGeneration = static_cast<std::uint32_t>(k);
            // the change alone first, its note 50 ms later: a note's own start is not the change's
            stages.push_back({ s, at(0.05), {} });
            stages.push_back({ s, at(0.05), { on(45 + 4 * k) } });
        }
        stages.push_back({ stages.back().settings, at(0.3), {} });
        const auto x = playEngineStages(*engine, stages, 64);
        const auto band = highBand(x);
        for (int k = 1; k < 5; ++k)
        {
            // the fourth change finds no idle unit: the one furthest down is cut, over 10 ms
            const std::size_t change = ix(0.1 * k);
            againstSteady("change " + juce::String(k), loudestMs(band, change - 48, change + 1200), loudestMs(band, change - 1200, change - 48));
        }
        double last = 0.0;
        for (std::size_t i = ix(0.6); i < ix(0.8); ++i)
            last = std::max(last, std::abs(static_cast<double>(x[i])));
        expectGreaterThan(last, 0.01, "the last sound plays its note");
    }

    /** CoolSynth 0.10.4: a sound change ends the sound before over 10 ms, whatever it was doing, so nothing of it ever
        needs Stop (D158's earlier sounds rang on while a key or the pedal was down, and five seconds after; a latched
        arp loaded over in a gap between its steps went on in the new sound). A saw with a 3 s release into a plate and
        a delay at full feedback, a key held, another on the pedal; the change; the keys and the pedal let go after it;
        then a key on the new sound. And a latched arp, its keys up, changed to a sound that latches too. (A sine: the
        click measure is above 3 kHz, where a sine's own sound leaves the change alone to be heard.) */
    void soundChangeEndsTheSoundBefore()
    {
        beginTest("a sound change ends the sound before over 10 ms: held keys, the pedal, release and effect tails, a latched arp");
        const auto peakIn = [](const std::vector<float>& x, std::size_t from, std::size_t to)
        {
            double p = 0.0;
            for (std::size_t i = from; i < std::min(to, x.size()); ++i)
                p = std::max(p, std::abs(static_cast<double>(x[i])));
            return p;
        };
        for (const int block : { 1, 64, 512 })
        {
            auto engine = std::make_unique<EngineV3>();
            engine->prepare(kRate, block, 1);
            EngineSettings before;
            before.parts[0] = sineSound(PlayMode::poly);
            before.parts[0].voice.envelopes[0].release = 3.0f;
            before.master[0] = InsertSettings::of(insertType::reverb, { { 0, 0.9f }, { 1, 0.3f }, { 2, 0.5f } });
            before.master[1] = InsertSettings::of(insertType::delay, { { 0, 300.0f }, { 1, 0.85f }, { 2, 0.5f } }); // feedback at its top
            EngineSettings after;
            after.parts[0] = sineSound(PlayMode::poly);
            after.parts[0].voice.generators[0].level = 0.4f;
            for (auto& part : after.parts)
                part.soundGeneration = before.parts[0].soundGeneration + 1;
            const auto x = playEngineStages(*engine, { { before, at(0.2), { on(45), on(52), pedal(true) } },
                                                      { before, at(0.2), { off(45) } },
                                                      { after, at(0.2), {} },
                                                      { after, at(0.4), { off(52), pedal(false) } },
                                                      { after, at(0.3), { on(57) } } }, block);
            const std::size_t change = ix(0.4);
            const auto band = highBand(x);
            const juce::String what = "a block of " + juce::String(block);
            againstSteady("the change, " + what, loudestMs(band, change - 48, change + 1200), loudestMs(band, ix(0.25), change - 48));
            // After the 10 ms fade only the output's DC blocker settles (5 Hz, 32 ms: D426's), well under the sound;
            // from 150 ms on nothing is left at all.
            const double settling = peakIn(x, change + ix(0.02), change + ix(0.15));
            const double left = peakIn(x, change + ix(0.15), ix(1.0));
            logMessage("  " + what + ": 20 to 150 ms after the change " + juce::String(juce::Decibels::gainToDecibels(settling, -240.0), 1)
                       + " dBFS, then to the new key " + juce::String(juce::Decibels::gainToDecibels(left, -240.0), 1) + " dBFS");
            expectLessThan(settling, 1.0e-2, "the sound before is gone 20 ms after the change (the blocker's settling only), " + what);
            expectLessThan(left, 1.0e-4, "nothing is left 150 ms after the change, its keys and pedal let go after it, " + what);
            expectGreaterThan(peakIn(x, ix(1.02), ix(1.3)), 0.05, "a key after the change plays the new sound, " + what);
            expectEquals(engine->earlierSoundsRinging(), 0, what);
        }
        {
            auto engine = std::make_unique<EngineV3>();
            engine->prepare(kRate, 64, 1);
            EngineSettings latched;
            latched.parts[0] = sineSound(PlayMode::poly);
            latched.parts[0].arp.enabled = true;
            latched.parts[0].arp.latch = true;
            auto next = latched;
            next.parts[0].voice.generators[0].level = 0.3f;
            for (auto& part : next.parts)
                part.soundGeneration = latched.parts[0].soundGeneration + 1;
            const auto x = playEngineStages(*engine, { { latched, at(0.1), { on(48), on(55) } },
                                                      { latched, at(0.4), { off(48), off(55) } },
                                                      { next, at(1.5), {} } }, 64);
            const std::size_t change = ix(0.5);
            expectGreaterThan(peakIn(x, ix(0.2), change), 0.05, "the latched arp plays before the change");
            const double settling = peakIn(x, change + ix(0.02), change + ix(0.15));
            const double left = peakIn(x, change + ix(0.15), x.size());
            logMessage("  a latched arp: 20 to 150 ms after the change " + juce::String(juce::Decibels::gainToDecibels(settling, -240.0), 1)
                       + " dBFS, then " + juce::String(juce::Decibels::gainToDecibels(left, -240.0), 1) + " dBFS");
            expectLessThan(settling, 1.0e-2, "the latched line ends with the sound before (the blocker's settling only)");
            expectLessThan(left, 1.0e-4, "nothing is left 150 ms after the change: the new sound's arp waits for keys");
        }
    }

    /** D433's way B: in Unison play mode every voice of the stack drew the same phases from one stream, so an 8-voice
        stack at detune 0 started, and stayed, one saw eight voices strong. Against the same stack with Phase Rand at 0
        (every voice at phase 0): the largest step from one sample to the next, against the level. */
    void unisonStackPhases()
    {
        beginTest("in Unison play mode each voice of the stack starts at its own phase");
        const auto stepToLevel = [&](float phaseRand)
        {
            auto part = makePart();
            auto s = sawSound(PlayMode::unison);
            s.unisonVoices = 8;
            s.unisonDetuneCents = 0.0f;
            s.unisonSpread = 0.0f;
            setUnits(s.voice.generators[0].p, VaGenerator::descriptor(), VaGenerator::randomPhase, phaseRand);
            const auto x = play(*part, s, { { at(0.3), { on(45) } } }, 64);
            double sum = 0.0;
            for (std::size_t i = ix(0.1); i < ix(0.3); ++i)
                sum += static_cast<double>(x[i]) * x[i];
            const double rms = std::sqrt(sum / static_cast<double>(ix(0.3) - ix(0.1)));
            return largestStep(x, ix(0.1), ix(0.3)) / std::max(rms, 1.0e-12);
        };
        const double together = stepToLevel(0.0f), apart = stepToLevel(1.0f);
        logMessage("the largest step against the level: every voice at phase 0 " + juce::String(together, 3) + ", Phase Rand 100 % "
                   + juce::String(apart, 3));
        expectLessThan(apart, 0.6 * together, "the stack's edges spread over the cycle");
    }
};

static V3NoClickLayerTests v3NoClickLayerTests;

/**
    What the click fixes' second run left (TODO 49, CoolSynth's D440): an effect's values and a glide that depended on
    the host's block, and a hard-driven Folder's start. Every block of 1, 7, 17, 32, 64, 256 and 512 and one of uneven
    lengths must sound the same.
*/
class V3NoClickBlockTests final : public juce::UnitTest
{
public:
    V3NoClickBlockTests() : juce::UnitTest("V3 never clicks on its own: any host block", "V3") {}

    void runTest() override
    {
        SampleLibrary::instance().loadNow(0, 0);
        effectValuesAtAnyBlock();
        glideAtAnyBlock();
        folderStartGrid();
    }

private:
    static constexpr double kMargin = 3.0;  // dB two blocks' bands above 3 kHz may differ by
    static constexpr double kFloor = -90.0; // dBFS above 3 kHz under which a band counts as clean (the crackle paper's)

    using Blocks = std::vector<int>;
    static std::vector<std::pair<juce::String, Blocks>> patterns()
    {
        return { { "1", { 1 } }, { "7", { 7 } }, { "17", { 17 } }, { "32", { 32 } }, { "64", { 64 } }, { "256", { 256 } },
                 { "512", { 512 } }, { "uneven", { 3, 17, 250, 1, 64, 13, 500, 9 } } };
    }

    /** `samples` of a whole engine in host blocks cycling through `blocks`, each block played with `settingsAt` its
        first sample; `events` at their samples. A block that would run over `cut` ends there. Mono out. */
    template <typename SettingsAt>
    static std::vector<float> render(EngineV3& engine, SettingsAt&& settingsAt, const Blocks& blocks, int samples,
                                     const std::vector<std::pair<int, EngineMidiEvent>>& events, int cut = -1)
    {
        std::vector<float> out;
        juce::AudioBuffer<float> buffer(1, 512);
        std::vector<EngineMidiEvent> now;
        for (int done = 0, k = 0; done < samples; ++k)
        {
            int n = std::min(blocks[static_cast<std::size_t>(k) % blocks.size()], samples - done);
            if (done < cut)
                n = std::min(n, cut - done);
            now.clear();
            for (const auto& [when, e] : events)
                if (when >= done && when < done + n)
                {
                    auto moved = e;
                    moved.sampleOffset = when - done;
                    now.push_back(moved);
                }
            juce::AudioBuffer<float> piece(buffer.getArrayOfWritePointers(), 1, n);
            piece.clear();
            engine.render(piece, now, settingsAt(done));
            out.insert(out.end(), piece.getReadPointer(0), piece.getReadPointer(0) + n);
            done += n;
        }
        return out;
    }

    /** A band above 3 kHz no more than kMargin over the reference, or under kFloor (the guard's rule). */
    void notLouder(const juce::String& what, double band, double reference)
    {
        expectLessThan(std::max(band, kFloor) - std::max(reference, kFloor), kMargin, what);
    }

    /** TODO 49: the effects ramped a new value across the call it came in (BlockRamp), one sample long at a block of 1;
        the guard (CoolSynth's ClickDetectorTests) found 18 settings louder above 3 kHz at small blocks. Each moved as a
        host moves it, once a block: up (or down) over 0.2 s from 0.2 s, held, and back in one step at 1.269 s (60,928
        samples, where every block of 1, 7, 17, 32, 64, 256 and 512 starts, so the effects' own LFOs meet it alike), on a
        held 220 Hz sine; and Space, which scales a reverb's mix. Now each slot's values glide over
        effectValueGlideSeconds, carried across blocks. COOLSYNTH_EFFECT_GLIDE_MS="5.3 10 20" measures other lengths:
        20 ms left the smallest gaps (7.2 dB at worst, against 9.3 at 10 ms and 8.7 at 5.3), all from the two ramps
        logged below. */
    void effectValuesAtAnyBlock()
    {
        beginTest("an effect's value moved by the host sounds the same at any host block");
        struct Case { const char* name; int type; std::vector<std::pair<int, float>> units; int moved; };
        const std::vector<Case> cases {
            { "Reverb Mix", insertType::reverb, { { 0, 0.5f }, { 1, 0.5f }, { 2, 0.4f } }, 2 },
            { "Phaser Depth", insertType::phaser, { { 0, 0.5f }, { 1, 0.6f } }, 1 },
            { "Flanger Depth", insertType::flanger, { { 0, 0.3f }, { 1, 0.7f }, { 2, 0.5f }, { 3, 0.5f } }, 1 },
            { "Flanger Feedback", insertType::flanger, { { 0, 0.3f }, { 1, 0.7f }, { 2, 0.5f }, { 3, 0.5f } }, 2 },
            { "Flanger Mix", insertType::flanger, { { 0, 0.3f }, { 1, 0.7f }, { 2, 0.5f }, { 3, 0.5f } }, 3 },
            { "Drive Amount", insertType::drive, { { 0, 0.3f }, { 1, 1.0f } }, 0 },
            { "LoFi Bits", insertType::lofi, { { 0, 0.2f }, { 1, 0.1f }, { 4, 0.8f }, { 5, 16.0f } }, 5 },
            { "LoFi Mix", insertType::lofi, { { 0, 0.2f }, { 1, 0.1f }, { 4, 0.8f }, { 7, 1.0f } }, 7 },
            { "LoFi Bandwidth", insertType::lofi, { { 0, 0.0f }, { 1, 0.0f }, { 4, 0.95f } }, 4 },
            { "EQ High", insertType::eq, { { 1, 3.0f }, { 10, 3.0f } }, 10 }, // 0.35.0: band 4's Gain
            { "EQ Low", insertType::eq, { { 1, 3.0f }, { 10, 3.0f } }, 1 },   // band 1's Gain
            { "Pump Depth", insertType::pump, { { 0, 0.6f }, { 1, 8.0f }, { 2, 0.5f } }, 0 },
            { "Pump Release", insertType::pump, { { 0, 0.6f }, { 1, 8.0f }, { 2, 0.5f } }, 2 },
            { "Grain Mix", insertType::grain, { { 0, 120.0f }, { 1, 20.0f }, { 2, 250.0f }, { 3, 0.2f }, { 7, 0.5f } }, 7 },
            { "Room Size", insertType::room, { { 0, 0.4f }, { 1, 0.5f }, { 3, 0.3f } }, 0 },
            { "Room Mix", insertType::room, { { 0, 0.4f }, { 1, 0.5f }, { 3, 0.3f } }, 3 },
            { "Pitch Mix", insertType::pitch, { { 0, 12.0f }, { 3, 0.5f } }, 3 },
            { "Pitch Delay", insertType::pitch, { { 0, 12.0f }, { 3, 0.5f }, { 4, 0.0f } }, 4 },
            { "Space, on a Reverb", insertType::reverb, { { 0, 0.5f }, { 1, 0.5f }, { 2, 0.4f } }, -1 },
        };
        std::vector<double> lengths { SoundUnit::effectValueGlideSeconds };
        if (const auto asked = juce::SystemStats::getEnvironmentVariable("COOLSYNTH_EFFECT_GLIDE_MS", {}); asked.isNotEmpty())
        {
            lengths.clear();
            for (const auto& ms : juce::StringArray::fromTokens(asked, " ", ""))
                lengths.push_back(ms.getDoubleValue() / 1000.0);
        }
        const int samples = at(1.4);
        const int stepBack = 60928; // 7 x 17 x 512
        for (const double length : lengths)
        {
            double worst = -300.0, worstGap = 0.0;
            juce::String worstWhat;
            for (const auto& c : cases)
            {
                auto base = InsertSettings::of(c.type);
                for (const auto& [index, units] : c.units)
                    setUnits(base.p, insertDescriptor(c.type), index, units);
                const float from = c.moved >= 0 ? base.p[static_cast<std::size_t>(c.moved)] : 0.0f;
                const float to = c.moved >= 0 ? (from < 0.5f ? 1.0f : 0.0f) : 1.0f;
                const auto band = [&](const Blocks& blocks, const juce::String& pattern)
                {
                    auto engine = std::make_unique<EngineV3>();
                    engine->prepare(kRate, 512, 1);
                    for (int u = 0; u < EngineV3::unitCount; ++u)
                        engine->unitForTesting(u).setEffectValueGlideForTesting(length);
                    EngineSettings s;
                    s.parts[0] = sineSound(PlayMode::poly);
                    s.inserts[0][0] = base;
                    const auto x = render(*engine, [&](int done) -> const EngineSettings&
                    {
                        const double t = done / kRate;
                        const float v = t < 0.2 ? from : t < 0.4 ? from + (to - from) * static_cast<float>((t - 0.2) / 0.2) : done < stepBack ? to : from;
                        if (c.moved >= 0)
                            s.inserts[0][0].p[static_cast<std::size_t>(c.moved)] = v;
                        else
                            s.space = v;
                        return s;
                    }, blocks, samples, { { at(0.02), on(57) }, { at(1.38), off(57) } }, stepBack);
                    // COOLSYNTH_DUMP_DIR: each render written there as the renderer's raw float, both sides alike, to look
                    // at with the click detector (TODO 50: Room Size moved).
                    if (const auto dump = juce::SystemStats::getEnvironmentVariable("COOLSYNTH_DUMP_DIR", {}); dump.isNotEmpty())
                    {
                        juce::FileOutputStream raw(juce::File(dump).getChildFile(juce::String(c.name).replaceCharacter(' ', '-').removeCharacters(",")
                                                                                 + "-" + pattern + ".raw"));
                        if (raw.openedOk())
                        {
                            raw.setPosition(0);
                            raw.truncate();
                            for (const float v : x)
                            {
                                raw.writeFloat(v);
                                raw.writeFloat(v);
                            }
                        }
                    }
                    const auto h = highBand(x);
                    const auto back = static_cast<std::size_t>(stepBack);
                    return std::pair { loudestMs(h, ix(0.15), ix(1.4)), loudestMs(h, back - ix(0.002), back + ix(0.07)) };
                };
                // The host moves the ramp once a block, so the ramp itself differs from block to block; the step back
                // is the same move at every block (the uneven host's block that holds it ends there). Pump Release
                // answers the ramp's own steps with its gain limit, louder at 512 and at 1 than at 256 by chance, not
                // by the block's size: its ramp is logged, its step held. A band is held not to be louder than at 256
                // (the guard's rule); one quieter is logged. Room Size rebuilt its room after a fade out and in, and the
                // new late field's first echoes stepped (-55 to -66 dBFS above 3 kHz at every block, 4.1 times a 220 Hz
                // sine's own step); now the new room is crossfaded in with its reflections rising from nothing (TODO
                // 50), and its band is held under the clean floor too.
                const bool rampLogged = juce::String(c.name) == "Pump Release";
                const bool stepLogged = false;
                if (juce::String(c.name) == "Room Size")
                    for (const auto& [pattern, blocks] : patterns())
                        expectLessThan(band(blocks, pattern).first, kFloor, "Room Size moved, at blocks of " + pattern);
                std::pair<double, double> reference {};
                juce::String line = juce::String(c.name) + ", glide " + juce::String(length * 1000.0, 1) + " ms, above 3 kHz (the whole, the step):";
                std::vector<std::pair<juce::String, std::pair<double, double>>> bands;
                for (const auto& [pattern, blocks] : patterns())
                {
                    const auto b = band(blocks, pattern);
                    bands.emplace_back(pattern, b);
                    if (pattern == "256")
                        reference = b;
                    line << " " << pattern << " " << juce::String(b.first, 1) << "/" << juce::String(b.second, 1);
                }
                logMessage(line);
                for (const auto& [pattern, b] : bands)
                {
                    if (b.first > worst)
                    {
                        worst = b.first;
                        worstWhat = juce::String(c.name) + " at " + pattern;
                    }
                    worstGap = std::max(worstGap, std::max(b.first, kFloor) - std::max(reference.first, kFloor));
                    if (length != SoundUnit::effectValueGlideSeconds)
                        continue;
                    // where the effect's own sound above 3 kHz is over -50 dBFS (LoFi Bits' crush, the Drive, the Pitch
                    // insert's grain), a step cannot show over it in the band: held by the whole render only
                    if (! stepLogged && reference.first < -50.0)
                        notLouder(juce::String(c.name) + "'s step at blocks of " + pattern + " against 256", b.second, reference.second);
                    if (! rampLogged)
                        notLouder(juce::String(c.name) + " at blocks of " + pattern + " against 256", b.first, reference.first);
                }
            }
            logMessage("glide " + juce::String(length * 1000.0, 1) + " ms: the loudest band " + juce::String(worst, 1) + " dBFS (" + worstWhat
                       + "), the largest gap over 256 " + juce::String(worstGap, 1) + " dB");
        }
    }

    /** TODO 49: a glide cuts the sub-block so its pitch moves 0.02 semitones at most at a time (TODO 48), and the cells
        started again at every host block, so a gliding note's start depended on the block (Laser Lead -32.5 dB between
        17 and 256). Now the cells start where the glide began. A legato saw through a ladder, 60 ms glides up and down
        an octave, and a mono restart's 2 ms slide, at blocks of 16, 17, 100 and 256: the difference from 256 over the
        glides, against the level. */
    void glideAtAnyBlock()
    {
        beginTest("a gliding note sounds the same at any host block");
        // TODO 50: the cells started again at a block that does not divide 32 (17, 100), and Laser Lead's notes (a saw
        // hard-synced to a silent one, its pitch swept by env2, legato with a 60 ms glide) differed by -32.2 dB between
        // blocks of 17 and 256. Now a voice's cells carry on across host blocks (as Surge XT's fixed internal block runs
        // on across host calls). Blocks of 7, 16, 17, 100 and an uneven run against 256, over the first note's start and
        // the glides.
        // A cell cut by the host's block plays in pieces: a slot's own ramps (a unison's pan gains, a filter's cutoff)
        // run to the cell's end, not the piece's, or a host block of 1 or 7 moved a swept pan or cutoff 30 dB louder above
        // 3 kHz than at 256 (the bank-wide guard). Pressure Reese's case: three saws spread, their pan and the ladder's
        // cutoff swept by an LFO, gliding.
        // The part's own sources (the global LFOs, chaos, the macros) lie on one grid too: chaos's steps and smoothing
        // restarted at each host block left Pressure Reese 60 dB apart between 17 and 256. The ladder moved by chaos and
        // the pan by a global LFO, gliding.
        struct Case { const char* name; PlayMode mode; float glide; bool laser; bool swept = false; bool part = false; };
        for (const Case c : { Case { "a 60 ms legato glide", PlayMode::legato, 0.06f, false }, Case { "a mono slide with no glide", PlayMode::mono, 0.0f, false },
                              Case { "Laser Lead's hard sync swept by env2, gliding", PlayMode::legato, 0.06f, true },
                              Case { "three saws spread, their pan and the ladder swept by an LFO, gliding", PlayMode::legato, 0.06f, false, true },
                              Case { "the ladder moved by chaos and the pan by a global LFO, gliding", PlayMode::legato, 0.06f, false, false, true } })
        {
            const auto renderAt = [&](const Blocks& blocks)
            {
                auto engine = std::make_unique<EngineV3>();
                engine->prepare(kRate, 512, 1);
                EngineSettings s;
                s.parts[0] = sineSound(c.mode);
                auto& voice = s.parts[0].voice;
                setUnits(voice.generators[0].p, VaGenerator::descriptor(), VaGenerator::shape, static_cast<float>(Wave::saw));
                voice.glideSeconds = c.glide;
                auto& p1 = voice.processors[0];
                p1.type = processorType::ladder;
                atDefaults(p1, ProcessorSlot::typeTable().descriptor(processorType::ladder));
                setUnits(p1.p, ProcessorSlot::typeTable().descriptor(processorType::ladder), LadderProcessor::cutoff, c.laser ? 4200.0f : 2000.0f);
                if (c.laser)
                {
                    voice.generators[0].level = 0.0f; // G1 only drives the sync
                    auto& g2 = voice.generators[1];
                    g2.type = generatorType::va;
                    atDefaults(g2, VaGenerator::descriptor());
                    setUnits(g2.p, VaGenerator::descriptor(), VaGenerator::shape, static_cast<float>(Wave::saw));
                    setUnits(g2.p, VaGenerator::descriptor(), VaGenerator::unison, 1.0f);
                    g2.level = 0.85f;
                    g2.pitchSemitones = 5.0f;
                    g2.combine = Combine::sync;
                    voice.envelopes[1].attack = 0.002f;
                    voice.envelopes[1].decay = 0.9f;
                    voice.envelopes[1].sustain = 0.2f;
                    voice.envelopes[1].release = 0.25f;
                    MatrixSlot sweep;
                    sweep.source = ModSource::env2;
                    sweep.destination = modDestination::generator(1, modDestination::generatorField::pitch);
                    sweep.amount = 0.6f;
                    voice.matrix.add(sweep);
                }
                if (c.swept)
                {
                    setUnits(voice.generators[0].p, VaGenerator::descriptor(), VaGenerator::unison, 3.0f);
                    setUnits(voice.generators[0].p, VaGenerator::descriptor(), VaGenerator::detune, 12.0f);
                    setUnits(voice.generators[0].p, VaGenerator::descriptor(), VaGenerator::spread, 0.5f);
                    voice.lfos[0].rateHz = 3.0f;
                    voice.lfos[0].retrigger = false;
                    MatrixSlot pan;
                    pan.source = ModSource::lfo1;
                    pan.destination = modDestination::generator(0, modDestination::generatorField::pan);
                    pan.amount = 0.8f;
                    voice.matrix.add(pan);
                    MatrixSlot cutoff;
                    cutoff.source = ModSource::lfo1;
                    cutoff.destination = modDestination::processorParameter(0, LadderProcessor::cutoff);
                    cutoff.amount = 0.4f;
                    voice.matrix.add(cutoff);
                }
                if (c.part)
                {
                    setUnits(voice.generators[0].p, VaGenerator::descriptor(), VaGenerator::unison, 3.0f);
                    setUnits(voice.generators[0].p, VaGenerator::descriptor(), VaGenerator::spread, 0.5f);
                    s.parts[0].chaosRateHz = 6.0f;
                    s.parts[0].globalLfos[0].rateHz = 2.5f;
                    MatrixSlot pan;
                    pan.source = ModSource::glfo1;
                    pan.destination = modDestination::generator(0, modDestination::generatorField::pan);
                    pan.amount = 0.8f;
                    voice.matrix.add(pan);
                    MatrixSlot cutoff;
                    cutoff.source = ModSource::chaos;
                    cutoff.destination = modDestination::processorParameter(0, LadderProcessor::cutoff);
                    cutoff.amount = 0.5f;
                    voice.matrix.add(cutoff);
                }
                return render(*engine, [&](int) -> const EngineSettings& { return s; }, blocks, at(0.9),
                              { { at(0.1), on(45) }, { at(0.3), on(57) }, { at(0.31), off(45) }, { at(0.5), on(45) }, { at(0.51), off(57) },
                                { at(0.8), off(45) } });
            };
            const auto reference = renderAt({ 256 });
            for (const auto& [pattern, blocks] : std::vector<std::pair<juce::String, Blocks>> { { "7", { 7 } }, { "16", { 16 } }, { "17", { 17 } },
                                                                                                 { "100", { 100 } }, { "uneven", { 3, 17, 250, 1, 64, 13, 500, 9 } } })
            {
                const auto x = renderAt(blocks);
                double diff = 0.0, level = 0.0;
                for (const auto span : { std::pair { ix(0.1), ix(0.25) }, std::pair { ix(0.3), ix(0.45) }, std::pair { ix(0.5), ix(0.65) } })
                    for (std::size_t i = span.first; i < span.second; ++i)
                    {
                        diff += (static_cast<double>(x[i]) - reference[i]) * (static_cast<double>(x[i]) - reference[i]);
                        level += static_cast<double>(reference[i]) * reference[i];
                    }
                const double db = 10.0 * std::log10(std::max(diff, 1.0e-30) / std::max(level, 1.0e-30));
                logMessage(juce::String(c.name) + ", blocks of " + pattern + " against 256: the difference over the start and the glides " + juce::String(db, 1) + " dB");
                expectLessThan(db, -80.0, juce::String(c.name) + " at blocks of " + pattern);
            }
        }
    }

    /** TODO 49: D437 started a Folder's blocker on the fold of the bias and settled it fast on the even part, and a
        hard-driven Folder began with a pulse 3.6 to 6.6 times the note's body. Every drive (0 to 30) and Symmetry (-1
        to 1) of a Folder, and every Tube drive (0 to 36), on a 220 and a 55 Hz sine and a 110 Hz saw, alone and into a
        600 Hz ladder: the first 20 ms' mean (the thump) and the first 10 ms' peak (the pulse) against the body's peak
        (50 to 300 ms). The old thump was 29.9 % of the body; a perfect start's pulse is 1.0 to 1.1. No start found
        both at once: the 20 ms weighted mean brought the worst pulse from 5.4 to about 1.2 times the body and the
        worst thump from 53 % to about 17 % (drive 18, Symmetry 1, a 220 Hz sine into the ladder, which D437 had at
        4 %), so the bound is 20 %, under the old 29.9. */
    void folderStartGrid()
    {
        beginTest("a fresh note through a Folder at any drive and Symmetry, or a Tube drive, starts without a thump or a pulse");
        struct Worst { double value = 0.0; juce::String where; };
        Worst thump, pulse, tubeThump, tubePulse;
        const auto measure = [&](const juce::String& what, int key, bool saw, bool ladder, int type, std::vector<std::pair<int, float>> units)
        {
            auto settings = sineSound(PlayMode::poly);
            if (saw)
                setUnits(settings.voice.generators[0].p, VaGenerator::descriptor(), VaGenerator::shape, static_cast<float>(Wave::saw));
            auto& p1 = settings.voice.processors[0];
            p1.type = type;
            const auto& d = ProcessorSlot::typeTable().descriptor(type);
            atDefaults(p1, d);
            for (const auto& [index, value] : units)
                setUnits(p1.p, d, index, value);
            if (ladder)
            {
                auto& p2 = settings.voice.processors[1];
                p2.type = processorType::ladder;
                const auto& l = ProcessorSlot::typeTable().descriptor(processorType::ladder);
                atDefaults(p2, l);
                setUnits(p2.p, l, LadderProcessor::cutoff, 600.0f);
                setUnits(p2.p, l, LadderProcessor::resonance, 0.0f);
                setUnits(p2.p, l, LadderProcessor::keyTrack, 0.0f);
            }
            auto part = makePart();
            const auto x = play(*part, settings, { { at(0.1), {} }, { at(0.4), { on(key) } } }, 64);
            std::size_t first = ix(0.1);
            while (first < x.size() && std::abs(x[first]) < 1.0e-7f)
                ++first;
            double body = 1.0e-12, sum = 0.0, early = 0.0;
            for (std::size_t i = first + ix(0.05); i < std::min(x.size(), first + ix(0.3)); ++i)
                body = std::max(body, std::abs(static_cast<double>(x[i])));
            for (std::size_t i = first; i < first + ix(0.02); ++i)
                sum += x[i];
            for (std::size_t i = first; i < first + ix(0.01); ++i)
                early = std::max(early, std::abs(static_cast<double>(x[i])));
            const double t = 100.0 * sum / static_cast<double>(ix(0.02)) / body, p = early / body;
            const juce::String where = what + (saw ? ", a 110 Hz saw" : key == 57 ? ", a 220 Hz sine" : ", a 55 Hz sine") + (ladder ? " into the ladder" : "");
            auto& wt = type == processorType::folder ? thump : tubeThump;
            auto& wp = type == processorType::folder ? pulse : tubePulse;
            if (std::abs(t) > std::abs(wt.value))
                wt = { t, where };
            if (p > wp.value)
                wp = { p, where };
            expectLessThan(std::abs(t), 20.0, where + ": the first 20 ms' mean, % of the body");
            expectLessThan(p, 1.3, where + ": the first 10 ms' peak against the body's");
        };
        for (const auto& [key, saw] : { std::pair { 57, false }, std::pair { 33, false }, std::pair { 45, true } })
            for (const bool ladder : { false, true })
            {
                for (const float drive : { 0.0f, 6.0f, 12.0f, 18.0f, 24.0f, 30.0f })
                    for (const float symmetry : { -1.0f, -0.5f, -0.25f, 0.1f, 0.25f, 0.5f, 1.0f })
                        measure("Folder drive " + juce::String(drive, 0) + ", Symmetry " + juce::String(symmetry, 2), key, saw, ladder, processorType::folder,
                                { { FolderProcessor::drive, drive }, { FolderProcessor::symmetry, symmetry } });
                for (const float drive : { 0.0f, 6.0f, 12.0f, 18.0f, 24.0f, 30.0f, 36.0f })
                    measure("Tube drive " + juce::String(drive, 0), key, saw, ladder, processorType::drive,
                            { { DriveProcessor::drive, drive }, { DriveProcessor::curve, 2.0f } });
            }
        logMessage("Folder: the worst thump " + juce::String(thump.value, 1) + " % (" + thump.where + "), the worst pulse " + juce::String(pulse.value, 2)
                   + " x the body (" + pulse.where + ")");
        logMessage("Tube: the worst thump " + juce::String(tubeThump.value, 1) + " % (" + tubeThump.where + "), the worst pulse "
                   + juce::String(tubePulse.value, 2) + " x the body (" + tubePulse.where + ")");
    }
};

static V3NoClickBlockTests v3NoClickBlockTests;
