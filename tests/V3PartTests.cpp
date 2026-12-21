#include <juce_core/juce_core.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <optional>
#include <span>
#include <set>
#include <vector>

#include "diagnostics/AudioThreadAlarm.h"
#include "synth/v3/EngineV3.h"

namespace
{
    using namespace coolsynth::synth::v3;
    using Wave = VaGenerator::Wave;
    using Type = coolsynth::synth::EngineMidiEventType;

    constexpr double kRate = 48000.0;
    constexpr int kBlock = 256;

    float vaNorm(int param, float units)
    {
        return unitsToNormalised(VaGenerator::descriptor().params[static_cast<std::size_t>(param)], units);
    }

    PartSettings basicPart(Wave wave = Wave::sine)
    {
        PartSettings s;
        auto& g = s.voice.generators[0];
        g.type = generatorType::va;
        g.p[VaGenerator::shape] = vaNorm(VaGenerator::shape, static_cast<float>(wave));
        g.p[VaGenerator::pulseWidth] = vaNorm(VaGenerator::pulseWidth, 0.5f);
        g.p[VaGenerator::unison] = 0.0f;
        g.p[VaGenerator::mix] = vaNorm(VaGenerator::mix, 0.67f);
        g.level = 1.0f;

        Envelope::Parameters held;
        held.attack = 0.002f;
        held.decay = 0.1f;
        held.sustain = 1.0f;
        held.release = 0.01f;
        s.voice.envelopes = { held, held, held };
        return s;
    }

    std::unique_ptr<Part> makePart()
    {
        auto part = std::make_unique<Part>();
        part->prepare(kRate, 512, 1);
        return part;
    }

    EngineMidiEvent event(Type type, int note = 0, float value = 1.0f, int offset = 0)
    {
        EngineMidiEvent e;
        e.type = type;
        e.sampleOffset = offset;
        e.noteNumber = static_cast<uint8_t>(note);
        e.value = value;
        return e;
    }

    EngineMidiEvent on(int note, float velocity = 1.0f, int offset = 0) { return event(Type::noteOn, note, velocity, offset); }
    EngineMidiEvent off(int note) { return event(Type::noteOff, note, 0.0f); }

    struct Rendered
    {
        std::vector<float> left, right;
    };

    /** Renders `samples`, with `events` in the first block. */
    Rendered render(Part& part, const PartSettings& settings, int samples, std::vector<EngineMidiEvent> events = {})
    {
        Rendered out { std::vector<float>(static_cast<std::size_t>(samples)), std::vector<float>(static_cast<std::size_t>(samples)) };
        for (int start = 0; start < samples; start += kBlock)
        {
            const int n = std::min(kBlock, samples - start);
            const std::span<const EngineMidiEvent> span = start == 0 ? std::span<const EngineMidiEvent>(events) : std::span<const EngineMidiEvent>();
            part.render(out.left.data() + start, out.right.data() + start, n, span, settings, {});
        }
        return out;
    }

    std::set<int> soundingNotes(const Part& part)
    {
        std::set<int> notes;
        for (int i = 0; i < Part::maxVoices; ++i)
            if (part.voiceForTesting(i).isActive() && part.voiceKeyDownForTesting(i))
                notes.insert(part.voiceForTesting(i).currentNote());
        return notes;
    }

    double measureFrequency(const std::vector<float>& x, std::size_t from)
    {
        std::vector<double> crossings;
        for (std::size_t i = std::max<std::size_t>(from, 1); i < x.size(); ++i)
            if (x[i - 1] < 0.0f && x[i] >= 0.0f)
                crossings.push_back(static_cast<double>(i - 1) - static_cast<double>(x[i - 1]) / static_cast<double>(x[i] - x[i - 1]));
        if (crossings.size() < 2)
            return 0.0;
        return kRate / ((crossings.back() - crossings.front()) / static_cast<double>(crossings.size() - 1));
    }

    float peakAbs(const std::vector<float>& x, std::size_t from = 0)
    {
        float peak = 0.0f;
        for (std::size_t i = from; i < x.size(); ++i)
            peak = std::max(peak, std::abs(x[i]));
        return peak;
    }
}

class V3PartTests final : public juce::UnitTest
{
public:
    V3PartTests() : juce::UnitTest("V3 part", "V3") {}

    void runTest() override
    {
        beginTest("poly_chord_takes_one_voice_per_note_and_releases");
        {
            auto part = makePart();
            const auto settings = basicPart();
            render(*part, settings, 4800, { on(60), on(64), on(67) });
            expectEquals(part->activeVoiceCountForTesting(), 3);
            expect(soundingNotes(*part) == std::set<int> { 60, 64, 67 });
            render(*part, settings, 4800, { off(60), off(64), off(67) });
            expectEquals(part->activeVoiceCountForTesting(), 0);
        }

        beginTest("a_repeated_key_reuses_its_own_voice");
        {
            auto part = makePart();
            const auto settings = basicPart();
            render(*part, settings, 2400, { on(60) });
            render(*part, settings, 96, { off(60) });
            render(*part, settings, 2400, { on(60) });
            expectEquals(part->activeVoiceCountForTesting(), 1);
        }

        beginTest("voice_spread_gives_each_voice_its_place_and_a_note_struck_again_moves");
        {
            // The places: sides alternate, four distances; the second eight voices mirror the first.
            expectWithinAbsoluteError(Part::voicePlace(0), -1.0f, 1.0e-6f);
            expectWithinAbsoluteError(Part::voicePlace(1), 1.0f, 1.0e-6f);
            expectWithinAbsoluteError(Part::voicePlace(2), -0.4f, 1.0e-6f);
            expectWithinAbsoluteError(Part::voicePlace(5), 0.7f, 1.0e-6f);
            expectWithinAbsoluteError(Part::voicePlace(7), 0.15f, 1.0e-6f);
            expectWithinAbsoluteError(Part::voicePlace(8), 1.0f, 1.0e-6f);
            expectWithinAbsoluteError(Part::voicePlace(15), -0.15f, 1.0e-6f);

            // -1 all left .. 1 all right, from the energy of the two channels once the note has settled
            auto side = [](const Rendered& r)
            {
                double l = 0.0, rr = 0.0;
                for (std::size_t i = r.left.size() / 2; i < r.left.size(); ++i)
                {
                    l += static_cast<double>(r.left[i]) * r.left[i];
                    rr += static_cast<double>(r.right[i]) * r.right[i];
                }
                return (rr - l) / (rr + l + 1.0e-18);
            };

            auto part = makePart();
            auto settings = basicPart();
            expectWithinAbsoluteError(side(render(*part, settings, 4800, { on(60) })), 0.0, 0.01); // no spread: the middle
            render(*part, settings, 4800, { off(60) });

            settings.voiceSpread = 1.0f;
            std::vector<double> places;
            for (int strike = 0; strike < 4; ++strike)
            {
                places.push_back(side(render(*part, settings, 4800, { on(60) })));
                render(*part, settings, 4800, { off(60) }); // the release is over: the next strike takes the next voice
            }
            // voices 1, 2, 3, 4 in turn: hard right, left of centre, right of centre, further left
            expectGreaterThan(places[0], 0.95);
            expectLessThan(places[1], -0.2);
            expectGreaterThan(places[2], 0.2);
            expectLessThan(places[3], places[1] - 0.2);

            // a chord is spread: neither channel is empty, and they differ
            const auto chord = render(*part, settings, 4800, { on(48), on(55), on(60), on(64) });
            expect(std::abs(side(chord)) < 0.9);
            double difference = 0.0;
            for (std::size_t i = 2400; i < chord.left.size(); ++i)
                difference = std::max(difference, static_cast<double>(std::abs(chord.left[i] - chord.right[i])));
            expectGreaterThan(difference, 0.01);
        }

        beginTest("fixed_headroom_sets_one_voice_level");
        {
            auto part = makePart();
            const auto out = render(*part, basicPart(), 9600, { on(69) });
            const float peak = peakAbs(out.left, 4800);
            logMessage("one centred sine voice peaks at " + juce::String(peak, 4));
            expectWithinAbsoluteError(peak, 0.70711f * Part::voiceHeadroom, 0.01f);
        }

        beginTest("polyphony_limit_steals_the_oldest_held_note");
        {
            auto part = makePart();
            auto settings = basicPart();
            settings.polyphony = 2;
            render(*part, settings, 2400, { on(60) });
            render(*part, settings, 2400, { on(64) });
            render(*part, settings, 2400, { on(67) });
            expectEquals(part->activeVoiceCountForTesting(), 2);
            expect(soundingNotes(*part) == std::set<int> { 64, 67 });
        }

        beginTest("a_released_voice_is_taken_before_a_held_one");
        {
            auto part = makePart();
            auto settings = basicPart();
            settings.polyphony = 2;
            settings.voice.envelopes[0].release = 1.0f; // still ringing when the third note comes
            render(*part, settings, 2400, { on(60), on(64) });
            render(*part, settings, 2400, { off(60) });
            render(*part, settings, 2400, { on(67) });
            expect(soundingNotes(*part) == std::set<int> { 64, 67 });
        }

        beginTest("sustain_pedal_holds_released_keys_until_lifted");
        {
            auto part = makePart();
            const auto settings = basicPart();
            render(*part, settings, 2400, { event(Type::sustainPedal, 0, 1.0f), on(60) });
            render(*part, settings, 9600, { off(60) });
            expectEquals(part->activeVoiceCountForTesting(), 1);
            render(*part, settings, 4800, { event(Type::sustainPedal, 0, 0.0f) });
            expectEquals(part->activeVoiceCountForTesting(), 0);
        }

        beginTest("mono_last_priority_returns_to_the_held_key");
        {
            auto part = makePart();
            auto settings = basicPart();
            settings.playMode = PlayMode::mono;
            render(*part, settings, 2400, { on(60) });
            render(*part, settings, 2400, { on(64) });
            expectEquals(part->activeVoiceCountForTesting(), 1);
            expectEquals(part->voiceForTesting(0).currentNote(), 64);
            render(*part, settings, 2400, { off(64) });
            expectEquals(part->voiceForTesting(0).currentNote(), 60);
            render(*part, settings, 4800, { off(60) });
            expectEquals(part->activeVoiceCountForTesting(), 0);
        }

        beginTest("mono_low_priority_keeps_the_lowest_key");
        {
            auto part = makePart();
            auto settings = basicPart();
            settings.playMode = PlayMode::mono;
            settings.keyPriority = KeyPriority::low;
            render(*part, settings, 2400, { on(64) });
            render(*part, settings, 2400, { on(60) });
            expectEquals(part->voiceForTesting(0).currentNote(), 60);
            render(*part, settings, 2400, { on(67) });
            expectEquals(part->voiceForTesting(0).currentNote(), 60);
            render(*part, settings, 2400, { off(60) });
            expectEquals(part->voiceForTesting(0).currentNote(), 64);
        }

        beginTest("legato_keeps_the_envelope_and_mono_restarts_it");
        {
            for (const auto mode : { PlayMode::legato, PlayMode::mono })
            {
                auto part = makePart();
                auto settings = basicPart();
                settings.playMode = mode;
                settings.voice.envelopes[0].attack = 0.010f;
                settings.voice.envelopes[0].decay = 0.050f;
                settings.voice.envelopes[0].sustain = 0.3f;
                render(*part, settings, 4800, { on(60) });
                const float before = part->voiceForTesting(0).ampLevel();
                render(*part, settings, 240, { on(64) });
                const float after = part->voiceForTesting(0).ampLevel();
                logMessage(juce::String(mode == PlayMode::legato ? "legato" : "mono") + ": amp " + juce::String(before, 3) + " then " + juce::String(after, 3));
                if (mode == PlayMode::legato)
                    expectWithinAbsoluteError(after, before, 0.01f);
                else
                    expect(after > before + 0.2f);
            }
        }

        beginTest("a_key_that_restarts_a_sounding_voice_brings_no_tick");
        {
            // A dark saw (F1 through a 600 Hz ladder), the amplifier's attack 2 ms on its usual curve, a 300 ms release.
            // Every way a key restarts a voice that still sounds (docs/research/crackle-investigation.md, Folded Reese;
            // docs/research/engine-click-audit.md, C1): mono and legato keys that do not overlap, the same key again in
            // poly, a Kit strike while the last one rings, an arp at 1/32. The band above 3 kHz around each restart
            // must stay within a few dB of the held note's own.
            const auto highBand = [](const std::vector<float>& x)
            {
                // Two RBJ high-pass biquads at 3 kHz (Q 0.54 and 1.31, a fourth-order Butterworth).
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
            };
            const auto loudestMs = [](const std::vector<double>& band, std::size_t from, std::size_t to)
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
            };
            const auto darkSaw = [](PlayMode mode)
            {
                auto settings = basicPart(Wave::saw);
                settings.playMode = mode;
                auto& p1 = settings.voice.processors[0];
                p1.type = processorType::ladder;
                p1.p[LadderProcessor::cutoff] = unitsToNormalised(LadderProcessor::descriptor().params[LadderProcessor::cutoff], 600.0f);
                p1.p[LadderProcessor::resonance] = 0.0f;
                settings.voice.envelopes[0] = {};
                settings.voice.envelopes[0].attack = 0.002f;
                settings.voice.envelopes[0].sustain = 1.0f;
                settings.voice.envelopes[0].release = 0.3f;
                return settings;
            };
            // Renders the steps one after the other; each step's events at its start.
            const auto play = [](Part& part, const PartSettings& settings, const std::vector<std::pair<int, std::vector<EngineMidiEvent>>>& steps)
            {
                std::vector<float> x;
                for (const auto& [samples, events] : steps)
                {
                    const auto r = render(part, settings, samples, events);
                    x.insert(x.end(), r.left.begin(), r.left.end());
                }
                return x;
            };

            // The held note's own band, a little after its start.
            double own = 0.0;
            {
                auto part = makePart();
                const auto x = play(*part, darkSaw(PlayMode::poly), { { 24000, { on(29, 0.8f) } } });
                own = loudestMs(highBand(x), 4800, 19200);
            }

            struct Case { const char* name; PlayMode mode; bool arp; };
            for (const Case c : { Case { "mono", PlayMode::mono, false }, Case { "legato", PlayMode::legato, false },
                                  Case { "poly, the same key again", PlayMode::poly, false }, Case { "arp at 1/32", PlayMode::poly, true } })
            {
                auto part = makePart();
                auto settings = darkSaw(c.mode);
                double atRestart = 0.0;
                float levelAtRestart = 0.0f;
                if (c.arp)
                {
                    // One key held under a 1/32 arp at 120 BPM: each hit after the first restarts the voice still
                    // ringing from the last.
                    settings.arp.enabled = true;
                    settings.arp.rate = coolsynth::parameters::ArpRateChoice::thirtySecond;
                    const auto x = play(*part, settings, { { 48000, { on(29, 0.8f) } } });
                    atRestart = loudestMs(highBand(x), 2400, 48000);
                    levelAtRestart = 1.0f; // not one moment; the voice is never let go between hits
                }
                else
                {
                    // The second key 150 ms after the first is let go: mono and legato a new key, poly the same.
                    auto a = play(*part, settings, { { 24000, { on(29, 0.8f) } }, { 7200, { off(29) } } });
                    levelAtRestart = part->voiceForTesting(0).ampLevel();
                    const auto restart = a.size();
                    const auto b = play(*part, settings, { { 24000, { on(c.mode == PlayMode::poly ? 29 : 32, 0.8f) } } });
                    a.insert(a.end(), b.begin(), b.end());
                    atRestart = loudestMs(highBand(a), restart - 96, restart + 480);
                }
                logMessage(juce::String(c.name) + ": restarted at an amplifier of " + juce::String(levelAtRestart, 3)
                           + "; above 3 kHz the loudest ms at the restarts " + juce::String(atRestart, 1) + " dBFS, the held note's own "
                           + juce::String(own, 1) + " dBFS");
                expect(levelAtRestart > 0.01f, juce::String(c.name) + ": the voice still sounds when the key comes");
                expectLessThan(atRestart - own, 6.0, juce::String(c.name) + ": no tick at the restart");
            }

            // The Kit: every note on its one voice, so a strike on a ringing voice restarts it. A saw struck soft, then
            // hard 100 ms later while the amplifier has fallen to 0.3 of the first peak or below: the amplifier climbs to
            // the new peak from where it is. Followed sample by sample, its first step up must be a small part of its
            // mean step (the attack's curve starts at 2.6 times it).
            {
                auto part = makePart();
                PartSettings settings;
                settings.playMode = PlayMode::kit;
                auto& g = settings.voice.generators[0];
                g.type = generatorType::va;
                g.level = 0.5f;
                const auto& d = GeneratorSlot::typeTable().descriptor(g.type);
                for (int i = 0; i < d.usedParams; ++i)
                    g.p[static_cast<std::size_t>(i)] = unitsToNormalised(d.params[static_cast<std::size_t>(i)], d.params[static_cast<std::size_t>(i)].def);
                Envelope::Parameters amp;
                amp.attack = 0.005f;
                amp.decay = 0.02f;
                amp.sustain = 0.3f;
                amp.release = 0.3f;
                amp.velocitySensitivity = 1.0f;
                amp.oneShot = true; // the voice is let go at each strike: a one-shot envelope rings its attack and decay out
                settings.voice.envelopes = { amp, amp, amp };
                render(*part, settings, 4800, { on(36, 0.5f) });
                const float before = part->voiceForTesting(0).ampLevel();
                std::vector<float> level;
                for (int i = 0; i < 600; ++i)
                {
                    render(*part, settings, 1, i == 0 ? std::vector<EngineMidiEvent> { on(36, 1.0f) } : std::vector<EngineMidiEvent> {});
                    level.push_back(part->voiceForTesting(0).ampLevel());
                }
                std::size_t top = 0;
                for (std::size_t i = 0; i < level.size(); ++i)
                    if (level[i] > level[top])
                        top = i;
                std::size_t firstRise = 0;
                while (firstRise + 1 < level.size() && level[firstRise + 1] <= level[firstRise])
                    ++firstRise;
                const bool rises = firstRise + 1 < level.size();
                expect(rises, "kit: the amplifier climbs after the second strike");
                const float firstStep = rises ? level[firstRise + 1] - level[firstRise] : 0.0f;
                const float meanStep = (level[top] - level[firstRise]) / static_cast<float>(std::max<std::size_t>(1, top - firstRise));
                logMessage("kit: struck again at an amplifier of " + juce::String(before, 3) + ", climbing to " + juce::String(level[top], 3)
                           + " over " + juce::String(static_cast<int>(top - firstRise)) + " samples; its first step " + juce::String(firstStep, 5)
                           + ", its mean step " + juce::String(meanStep, 5));
                expect(before > 0.01f && level[top] > before + 0.3f, "kit: the ringing voice is struck again and climbs");
                expectLessThan(firstStep, 0.25f * meanStep, "kit: the climb starts with no corner");
            }
        }

        beginTest("a_slow_climb_back_keeps_the_attacks_own_curve");
        {
            // A pad's amplifier, a 400 ms attack on its usual curve, the same key again while it sounds: once in its
            // release, once halfway up its attack. Only a climb steeper than a straight 2 ms ramp over it takes the
            // raised cosine, so this one follows, sample for sample, the envelope without it: the engine before
            // f772e7c (CoolSynth's docs/research/engine-click-trial.md, a pad's swell is the sound's own).
            const auto run = [](float attack, bool smooth)
            {
                Envelope envelope;
                envelope.setSampleRate(kRate);
                envelope.setSmoothReattack(smooth);
                Envelope::Parameters p;
                p.attack = attack;
                p.decay = 0.5f;
                p.sustain = 0.7f;
                p.release = 1.0f;
                envelope.setParameters(p);
                std::vector<float> out;
                const auto samples = [&](double seconds)
                {
                    for (int i = 0; i < static_cast<int>(seconds * kRate); ++i)
                        out.push_back(envelope.getNextSample());
                };
                envelope.noteOn(0.8f);
                samples(1.0);
                envelope.noteOff();
                samples(0.3);
                envelope.noteOn(0.8f); // in the release
                samples(0.2);
                envelope.noteOn(0.8f); // halfway up the attack
                samples(1.0);
                return out;
            };
            const auto pad = run(0.4f, true);
            const auto before = run(0.4f, false);
            int differing = 0;
            for (std::size_t i = 0; i < pad.size(); ++i)
                differing += pad[i] != before[i] ? 1 : 0;
            logMessage("a 400 ms attack struck again: " + juce::String(differing) + " samples differ from the curve's own");
            expectEquals(differing, 0, "a pad's climb back is the attack's own curve");
            expect(pad[static_cast<std::size_t>(1.3 * kRate)] > 0.1f, "the key comes while the pad still sounds");

            // The same keys on a 2 ms attack: steep, so they climb over the raised cosine.
            const auto sharp = run(0.002f, true);
            const auto sharpBefore = run(0.002f, false);
            expect(sharp != sharpBefore, "a steep climb back takes the raised cosine");
        }

        beginTest("unison_stacks_detuned_voices_on_one_note");
        {
            auto part = makePart();
            auto settings = basicPart();
            settings.playMode = PlayMode::unison;
            settings.unisonVoices = 4;
            settings.unisonDetuneCents = 20.0f;
            render(*part, settings, 2400, { on(60) });
            expectEquals(part->activeVoiceCountForTesting(), 4);
            std::vector<float> pitches;
            for (int i = 0; i < 4; ++i)
                pitches.push_back(part->voiceForTesting(i).pitchForTesting());
            std::sort(pitches.begin(), pitches.end());
            expectWithinAbsoluteError(pitches.front(), 59.8f, 1.0e-4f);
            expectWithinAbsoluteError(pitches.back(), 60.2f, 1.0e-4f);
            expect(pitches[1] > 59.8f && pitches[2] < 60.2f && pitches[1] < pitches[2]);
        }

        beginTest("legato_only_glide_jumps_on_detached_keys");
        {
            auto part = makePart();
            auto settings = basicPart();
            settings.playMode = PlayMode::mono;
            settings.voice.glideSeconds = 0.1f;
            settings.glideLegatoOnly = true;
            render(*part, settings, 2400, { on(60) });
            render(*part, settings, 96, { off(60) });
            render(*part, settings, 96, { on(67) }); // no glide: over 2 ms (CoolSynth's D432, D433), not the 100 ms glide
            expectEquals(part->voiceForTesting(0).pitchForTesting(), 67.0f);
            render(*part, settings, 64, { on(72) });
            const float moving = part->voiceForTesting(0).pitchForTesting();
            expect(moving > 67.0f && moving < 72.0f);
        }

        beginTest("pitch_bend_follows_the_range");
        {
            auto part = makePart();
            auto settings = basicPart();
            settings.bendRangeSemitones = 7.0f;
            const auto out = render(*part, settings, 24000, { event(Type::pitchBend, 0, 1.0f), on(69) });
            expectEquals(part->bendSemitonesForTesting(), 7.0f);
            const double cents = 1200.0 * std::log2(measureFrequency(out.left, 4800) / (440.0 * std::pow(2.0, 7.0 / 12.0)));
            expect(std::abs(cents) < 2.0, "bent pitch off by " + juce::String(cents, 2) + " cents");
        }

        beginTest("all_notes_off_releases_and_all_sound_off_silences");
        {
            auto part = makePart();
            auto settings = basicPart();
            settings.voice.envelopes[0].release = 0.05f;
            render(*part, settings, 2400, { on(60), on(64) });
            render(*part, settings, 240, { event(Type::allNotesOff) });
            expectEquals(part->activeVoiceCountForTesting(), 2);
            render(*part, settings, 4800);
            expectEquals(part->activeVoiceCountForTesting(), 0);

            render(*part, settings, 2400, { on(60), on(64) });
            const auto out = render(*part, settings, 2400, { event(Type::allSoundOff) });
            expectEquals(part->activeVoiceCountForTesting(), 0);
            expect(peakAbs(out.left, 256) < 1.0e-6f);
        }

        beginTest("a_note_starts_at_its_sample_offset");
        {
            auto part = makePart();
            const auto out = render(*part, basicPart(Wave::saw), 512, { on(69, 1.0f, 200) });
            const auto onsetLimit = static_cast<std::size_t>(200 + part->latencySamples());
            expect(peakAbs(std::vector<float>(out.left.begin(), out.left.begin() + static_cast<std::ptrdiff_t>(onsetLimit - 2))) < 1.0e-4f);
            expect(peakAbs(std::vector<float>(out.left.begin() + static_cast<std::ptrdiff_t>(onsetLimit), out.left.begin() + 400)) > 0.01f);
        }

        beginTest("the_arp_plays_held_keys_and_a_tap_inside_one_block_still_fires");
        {
            auto part = makePart();
            auto settings = basicPart();
            settings.arp.enabled = true;
            settings.voice.envelopes[0].release = 0.005f;

            std::set<int> heard;
            render(*part, settings, kBlock, { on(60), on(64) });
            for (int block = 0; block < 100; ++block) // about half a second: four steps of 1/16 at 120 BPM
            {
                render(*part, settings, kBlock);
                for (int note : soundingNotes(*part))
                    heard.insert(note);
            }
            expect(heard.count(60) == 1 && heard.count(64) == 1);
            render(*part, settings, 24000, { off(60), off(64) });

            auto tap = makePart();
            render(*tap, settings, kBlock, { on(67), event(Type::noteOff, 67, 0.0f, 100) });
            bool fired = false;
            for (int block = 0; block < 20 && ! fired; ++block)
            {
                fired = tap->activeVoiceCountForTesting() > 0;
                render(*tap, settings, kBlock);
            }
            expect(fired);
        }

        beginTest("the_arp_keeps_a_key_ended_and_struck_again_on_the_same_sample");
        {
            // CoolSynth 0.31.0: a DAW clip repeating a chord ends each note and strikes it again on one sample. The arp
            // took the block's presses before its steps and the ends after, so the old note's end removed the new press.
            auto part = makePart();
            auto settings = basicPart();
            settings.arp.enabled = true;
            settings.voice.envelopes[0].release = 0.005f;
            render(*part, settings, kBlock, { on(60), on(64) });
            for (int block = 0; block < 20; ++block)
                render(*part, settings, kBlock);
            for (int again = 0; again < 4; ++again)
            {
                render(*part, settings, kBlock,
                       { event(Type::noteOff, 60, 0.0f, 100), event(Type::noteOff, 64, 0.0f, 100), on(60, 1.0f, 100), on(64, 1.0f, 100) });
                std::set<int> heard;
                for (int block = 0; block < 100; ++block) // about half a second: four steps of 1/16 at 120 BPM
                {
                    render(*part, settings, kBlock);
                    for (int note : soundingNotes(*part))
                        heard.insert(note);
                }
                expect(heard.count(60) == 1 && heard.count(64) == 1, "struck again " + juce::String(again + 1) + ": both keys still play");
            }
            // ended and not struck again: the arp stops
            render(*part, settings, kBlock, { event(Type::noteOff, 60, 0.0f, 100), event(Type::noteOff, 64, 0.0f, 100) });
            render(*part, settings, 24000);
            expect(soundingNotes(*part).empty(), "ended: silent");
            // struck and ended within one block: a tap, the end kept
            render(*part, settings, kBlock, { on(62, 1.0f, 10), event(Type::noteOff, 62, 0.0f, 50) });
            render(*part, settings, 24000);
            expect(soundingNotes(*part).empty(), "a tap ends");
        }

        beginTest("a_block_longer_than_prepared_is_split");
        {
            auto part = makePart();
            std::vector<float> left(2000, 0.0f), right(2000, 0.0f);
            const std::vector<EngineMidiEvent> events { on(69, 1.0f, 0), on(72, 1.0f, 1500) };
            part->render(left.data(), right.data(), 2000, events, basicPart(), {});
            expectEquals(part->activeVoiceCountForTesting(), 2);
            expect(peakAbs(left, 1600) > 0.1f);
        }
    }
};

class V3EngineTests final : public juce::UnitTest
{
public:
    V3EngineTests() : juce::UnitTest("V3 engine", "V3") {}

    void runTest() override
    {
        beginTest("the_outputs_dc_blocker_takes_an_offset_away_and_leaves_the_sound");
        {
            // CoolSynth's D426: a constant fed in decays to nothing; a 30 Hz bass loses about a tenth of a dB, 1 kHz none.
            OutputDcBlocker blocker;
            blocker.prepare(48000.0);
            float last = 1.0f;
            for (int i = 0; i < 48000; ++i)
                last = blocker.process(0, 0.5f);
            expectLessThan(std::abs(last), 1.0e-6f, "the offset gone after a second");
            const auto gainAt = [](double hz)
            {
                OutputDcBlocker b;
                b.prepare(48000.0);
                double in = 0.0, out = 0.0;
                for (int i = 0; i < 96000; ++i)
                {
                    const auto x = static_cast<float>(std::sin(2.0 * juce::MathConstants<double>::pi * hz * i / 48000.0));
                    const float y = b.process(1, x);
                    if (i >= 48000)
                    {
                        in += static_cast<double>(x) * x;
                        out += static_cast<double>(y) * y;
                    }
                }
                return 10.0 * std::log10(out / in);
            };
            logMessage("the output's DC blocker: " + juce::String(gainAt(30.0), 3) + " dB at 30 Hz, " + juce::String(gainAt(1000.0), 4) + " dB at 1 kHz");
            expectWithinAbsoluteError(gainAt(30.0), -0.12, 0.03);
            expectWithinAbsoluteError(gainAt(1000.0), 0.0, 0.005); // the one pole's own +0.003 dB above its corner
        }

        beginTest("latency_master_gain_clipper_and_panic");
        {
            auto engine = std::make_unique<EngineV3>();
            engine->prepare(kRate, kBlock, 2);
            expectEquals(engine->getLatencySamples(), engine->partForTesting().latencySamples());
            logMessage("engine latency: " + juce::String(engine->getLatencySamples()) + " samples");

            EngineSettings settings;
            settings.parts[0] = basicPart();
            juce::AudioBuffer<float> buffer(2, kBlock);

            auto renderPeak = [&](EngineSettings s, std::vector<EngineMidiEvent> events, int blocks)
            {
                float peak = 0.0f;
                for (int b = 0; b < blocks; ++b)
                {
                    buffer.clear();
                    engine->render(buffer, b == 0 ? std::span<const EngineMidiEvent>(events) : std::span<const EngineMidiEvent>(), s);
                    if (b > blocks / 2)
                        peak = std::max(peak, buffer.getMagnitude(0, 0, kBlock));
                }
                return peak;
            };

            const float full = renderPeak(settings, { on(69) }, 40);
            settings.masterGainLinear = 0.5f;
            const float half = renderPeak(settings, {}, 40);
            expectWithinAbsoluteError(20.0f * std::log10(half / full), -6.02f, 0.1f);

            settings.masterGainLinear = 4.0f;
            settings.parts[0].voice.generators[0].p[VaGenerator::shape] = vaNorm(VaGenerator::shape, 2.0f);
            const float loud = renderPeak(settings, { on(48), on(52), on(55), on(59), on(62), on(65), on(69), on(72) }, 40);
            logMessage("eight saws at +12 dB master peak at " + juce::String(loud, 3));
            expect(loud <= 1.0f);

            engine->panic();
            expectEquals(engine->partForTesting().activeVoiceCountForTesting(), 0);
            buffer.clear();
            engine->render(buffer, {}, settings);
            expect(buffer.getMagnitude(0, 0, kBlock) < 1.0e-6f);
        }

        beginTest("master_gain_starts_at_its_setting_after_prepare");
        {
            // A note at the very first block must not come out louder while the gain ramps from unity.
            auto engine = std::make_unique<EngineV3>();
            engine->prepare(kRate, kBlock, 2);
            EngineSettings settings;
            settings.parts[0] = basicPart();
            settings.masterGainLinear = 0.25f;
            juce::AudioBuffer<float> buffer(2, kBlock);
            const std::vector<EngineMidiEvent> events { on(69) };
            float firstPeak = 0.0f, laterPeak = 0.0f;
            for (int b = 0; b < 40; ++b)
            {
                buffer.clear();
                engine->render(buffer, b == 0 ? std::span<const EngineMidiEvent>(events) : std::span<const EngineMidiEvent>(), settings);
                const float peak = buffer.getMagnitude(0, 0, kBlock);
                if (b < 2)
                    firstPeak = std::max(firstPeak, peak);
                else
                    laterPeak = std::max(laterPeak, peak);
            }
            logMessage("peak in the first two blocks " + juce::String(firstPeak, 4) + ", later " + juce::String(laterPeak, 4));
            expect(firstPeak <= laterPeak * 1.02f);
        }

        beginTest("mono_output_buffer_gets_the_sum");
        {
            auto engine = std::make_unique<EngineV3>();
            engine->prepare(kRate, kBlock, 1);
            EngineSettings settings;
            settings.parts[0] = basicPart();
            juce::AudioBuffer<float> buffer(1, kBlock);
            const std::vector<EngineMidiEvent> events { on(69) };
            float peak = 0.0f;
            for (int b = 0; b < 20; ++b)
            {
                buffer.clear();
                engine->render(buffer, b == 0 ? std::span<const EngineMidiEvent>(events) : std::span<const EngineMidiEvent>(), settings);
                peak = std::max(peak, buffer.getMagnitude(0, 0, kBlock));
            }
            expect(peak > 0.3f);
        }

        // D270: an engine that plays one layer with no effects holds one unit, one part, no slots.
        beginTest("a_single_layer_engine_sounds_as_the_whole_one_and_ignores_what_it_leaves_out");
        {
            auto renderAll = [&](EngineV3& engine, const EngineSettings& s, std::vector<EngineMidiEvent> events, int blocks)
            {
                std::vector<float> out;
                juce::AudioBuffer<float> buffer(2, kBlock);
                for (int b = 0; b < blocks; ++b)
                {
                    buffer.clear();
                    engine.render(buffer, b == 0 ? std::span<const EngineMidiEvent>(events) : std::span<const EngineMidiEvent>(), s);
                    for (int ch = 0; ch < 2; ++ch)
                        out.insert(out.end(), buffer.getReadPointer(ch), buffer.getReadPointer(ch) + kBlock);
                }
                return out;
            };
            auto whole = std::make_unique<EngineV3>();
            auto lean = std::make_unique<EngineV3>(EngineShape { false, false, false });
            whole->prepare(kRate, kBlock, 2);
            lean->prepare(kRate, kBlock, 2);

            EngineSettings layerA;
            layerA.parts[0] = basicPart(Wave::saw);
            layerA.masterGainLinear = 0.7f;
            const std::vector<EngineMidiEvent> chord { on(48), on(55), on(64, 0.6f, 100) };
            const auto a = renderAll(*whole, layerA, chord, 30);
            const auto b = renderAll(*lean, layerA, chord, 30);
            expect(a == b, "layer A alone: the same samples");
            expect(peakAbs(a) > 0.1f);

            // Layer B and the effects asked for are left out: the lean engine sounds as the whole one without them.
            auto withRest = layerA;
            withRest.parts[1] = basicPart(Wave::sine);
            withRest.inserts[0][0].type = insertType::drive;
            withRest.master[0].type = insertType::delay;
            whole->restart();
            lean->restart();
            const auto c = renderAll(*whole, layerA, chord, 30);
            const auto d = renderAll(*lean, withRest, chord, 30);
            expect(c == d, "layer B and the effects ignored");

            // A sound change while a note rings: the one unit plays on with the new settings.
            lean->restart();
            auto changed = layerA;
            changed.parts[0].soundGeneration = layerA.parts[0].soundGeneration + 1;
            (void) renderAll(*lean, layerA, { on(60) }, 4);
            const auto after = renderAll(*lean, changed, {}, 4);
            expectEquals(lean->earlierSoundsRinging(), 0);
            expect(peakAbs(after) > 0.1f, "the note rings on");
            expectEquals(lean->activeVoiceCount(), 1);
        }

        // D222, D436: a restart is a defined start. A sampled instrument's takes come round in turn per part; after a
        // restart the count begins again, so the first note plays the take a fresh engine plays (Mallet Clocks
        // played the kalimba's other take after a reset). The test library's key 72 has two takes, the second the
        // first upside down.
        beginTest("after_a_restart_a_sampled_instrument_starts_on_its_first_take_again");
        {
            auto renderAll = [&](EngineV3& engine, const EngineSettings& s, std::vector<EngineMidiEvent> events, int blocks)
            {
                std::vector<float> out;
                juce::AudioBuffer<float> buffer(2, kBlock);
                for (int b = 0; b < blocks; ++b)
                {
                    buffer.clear();
                    engine.render(buffer, b == 0 ? std::span<const EngineMidiEvent>(events) : std::span<const EngineMidiEvent>(), s);
                    for (int ch = 0; ch < 2; ++ch)
                        out.insert(out.end(), buffer.getReadPointer(ch), buffer.getReadPointer(ch) + kBlock);
                }
                return out;
            };
            const auto& d = SampleGenerator::descriptor();
            EngineSettings sampled;
            sampled.parts[0] = basicPart();
            auto& g = sampled.parts[0].voice.generators[0];
            g.type = generatorType::sample;
            for (int i = 0; i < d.usedParams; ++i)
                g.p[static_cast<std::size_t>(i)] = unitsToNormalised(d.params[static_cast<std::size_t>(i)], d.params[static_cast<std::size_t>(i)].def);
            g.p[SampleGenerator::sample] = unitsToNormalised(d.params[SampleGenerator::sample], static_cast<float>(SampleGenerator::firstInstrument));
            g.p[SampleGenerator::loop] = 0.0f;
            expect(SampleLibrary::instance().loadNow(0, 0) != nullptr, "the test library's first instrument loads");

            auto fresh = std::make_unique<EngineV3>();
            auto used = std::make_unique<EngineV3>();
            fresh->prepare(kRate, kBlock, 2);
            used->prepare(kRate, kBlock, 2);
            (void) renderAll(*used, sampled, { on(72) }, 10);
            (void) renderAll(*used, sampled, { off(72) }, 40);
            used->restart();
            const auto a = renderAll(*fresh, sampled, { on(72) }, 10);
            const auto b = renderAll(*used, sampled, { on(72) }, 10);
            expect(peakAbs(a) > 0.05f, "the take sounds");
            expect(a == b, "the same take as a fresh engine's");
        }

        wheelOnLayerLfo1();
    }

private:
    // Wheel on GLFO1 (CoolSynth's D582, the panel's Layer LFO 1), wheelToLfo1's law: 1 - amount + amount x wheel.
    void wheelOnLayerLfo1()
    {
        const auto settingsWith = [](float wheelAmount, bool routed)
        {
            auto s = basicPart(Wave::sine);
            s.globalLfos[0].rateHz = 5.0f;
            s.voice.wheelToGlfo1 = wheelAmount;
            s.voice.env2Target = env2Target::cutoff; // the other setting along (no filter here: it moves nothing), for the alarm and determinism below
            s.voice.env2ToP1 = 0.1f;
            if (routed)
                s.voice.matrix.add({ ModSource::glfo1, modDestination::pitch, 2.0f / matrixPitchSemitones, ModSource::none, ModCurve::linear });
            return s;
        };
        const auto play = [](const PartSettings& s, std::optional<float> wheelAt)
        {
            auto part = makePart();
            std::vector<EngineMidiEvent> events;
            if (wheelAt.has_value())
                events.push_back(event(Type::modWheel, 0, *wheelAt));
            events.push_back(on(57));
            return render(*part, s, 48000, events);
        };
        const auto largest = [](const Rendered& a, const Rendered& b)
        {
            float most = 0.0f;
            for (std::size_t i = 0; i < a.left.size(); ++i)
                most = std::max({ most, std::abs(a.left[i] - b.left[i]), std::abs(a.right[i] - b.right[i]) });
            return most;
        };

        beginTest("wheel_on_layer_lfo_1_at_0_changes_nothing");
        {
            const auto plain = play(settingsWith(0.0f, true), std::nullopt);
            const auto wheelUp = play(settingsWith(0.0f, true), 1.0f);
            expect(peakAbs(plain.left) > 0.1f, "it sounds");
            expect(plain.left == wheelUp.left && plain.right == wheelUp.right, "at 0 the wheel moves nothing, sample for sample");
        }

        beginTest("wheel_on_layer_lfo_1_at_100_closed_with_the_wheel_down_whole_with_it_up");
        {
            const auto dry = play(settingsWith(1.0f, false), 0.0f);
            const auto down = play(settingsWith(1.0f, true), 0.0f);
            const auto moving = play(settingsWith(0.0f, true), std::nullopt);
            logMessage("wheel down against no route: " + juce::String(largest(dry, down), 9) + " at most; the LFO moving against no route: "
                       + juce::String(largest(dry, moving), 4));
            expect(largest(dry, down) < 1.0e-6f, "the wheel down: Layer LFO 1 moves nothing");
            expect(largest(dry, moving) > 0.05f, "the LFO set moves the pitch");

            auto asSet = makePart(), byWheel = makePart();
            (void) render(*asSet, settingsWith(0.0f, true), 50400, { on(57) }); // 5.25 cycles: near a peak
            (void) render(*byWheel, settingsWith(1.0f, true), 50400, { event(Type::modWheel, 0, 1.0f), on(57) });
            const float a = asSet->lastFrameForTesting().values[0], b = byWheel->lastFrameForTesting().values[0];
            expect(std::abs(a - b) < 1.0e-6f && std::abs(a) > 0.0f, "the wheel up: the LFO whole, " + juce::String(a, 6) + " and " + juce::String(b, 6));
            expect(std::abs(asSet->effectSources().get(ModSource::glfo1) - byWheel->effectSources().get(ModSource::glfo1)) < 1.0e-6f,
                   "the effect routes read it the same");

            auto half = makePart();
            (void) render(*half, settingsWith(1.0f, true), 50400, { event(Type::modWheel, 0, 0.5f), on(57) });
            expect(std::abs(half->lastFrameForTesting().values[0] - 0.5f * a) < 1.0e-5f, "the wheel half up: half the depth");
        }

        beginTest("wheel_and_eg_target_play_the_same_twice_and_allocate_nothing_on_the_audio_thread");
        {
            auto s = settingsWith(0.6f, true);
            s.voice.generators[1] = s.voice.generators[0];
            const auto a = play(s, 0.7f);
            const auto b = play(s, 0.7f);
            expect(a.left == b.left && a.right == b.right, "the same twice, sample for sample");

            auto part = makePart();
            (void) render(*part, s, kBlock * 4, { event(Type::modWheel, 0, 0.3f), on(57) });
            const bool watching = coolsynth::diag::watchBlockingCalls();
            coolsynth::diag::resetAudioAllocations();
            std::vector<float> left(kBlock), right(kBlock);
            {
                const coolsynth::diag::AudioBlockScope block;
                for (int i = 0; i < 200; ++i)
                {
                    const std::array<EngineMidiEvent, 1> wheel { event(Type::modWheel, 0, static_cast<float>(i % 10) / 9.0f) };
                    s.voice.env2Target = i % env2Target::count; // the target switched under the note
                    part->render(left.data(), right.data(), kBlock, std::span<const EngineMidiEvent>(wheel), s, {});
                }
            }
            expectEquals(coolsynth::diag::audioAllocations.count.load(), 0, "no allocation");
            if (watching)
                expectEquals(coolsynth::diag::audioBlockingCalls.count.load(), 0, "no lock, wait, sleep or file");
        }
    }
};

static V3PartTests v3PartTests;
static V3EngineTests v3EngineTests;

/*
    Times (CoolSynth's D382): each envelope's own factor on all its times at once, on top of what the matrix's
    envelope-time routes give a note. Times 1 changes nothing.
*/
class V3EnvelopeTimesTests final : public juce::UnitTest
{
public:
    V3EnvelopeTimesTests() : juce::UnitTest("V3 envelope times", "V3") {}

    void runTest() override
    {
        // The sample after a note-on at which the attack, hold, decay and sustain start, then the release's length.
        const auto stageEnds = [](float times, float timeFactor)
        {
            Envelope envelope;
            envelope.setSampleRate(kRate);
            Envelope::Parameters p;
            p.delay = 0.004f;
            p.attack = 0.010f;
            p.hold = 0.005f;
            p.decay = 0.020f;
            p.sustain = 0.5f;
            p.release = 0.030f;
            p.times = times;
            envelope.setParameters(p);
            envelope.noteOn(1.0f, 0.0f, timeFactor);
            std::vector<int> ends;
            auto stage = envelope.getStage();
            for (int i = 1; i < 60 * static_cast<int>(kRate) && ends.size() < 4; ++i)
            {
                (void) envelope.getNextSample();
                if (envelope.getStage() != stage)
                {
                    stage = envelope.getStage();
                    ends.push_back(i);
                }
            }
            envelope.noteOff();
            int released = 0;
            while (envelope.isActive() && released < 60 * static_cast<int>(kRate))
            {
                (void) envelope.getNextSample();
                ++released;
            }
            ends.push_back(released);
            return ends;
        };
        const auto times = [](const std::vector<int>& ends, int k)
        {
            std::vector<int> out;
            for (const int e : ends)
                out.push_back(e * k);
            return out;
        };
        const auto text = [](const std::vector<int>& ends)
        {
            juce::StringArray s;
            for (const int e : ends)
                s.add(juce::String(e));
            return s.joinIntoString(" ");
        };

        beginTest("times_2_takes_twice_as_long_at_every_stage_end");
        {
            const auto one = stageEnds(1.0f, 1.0f);
            const auto two = stageEnds(2.0f, 1.0f);
            logMessage("stage ends at Times 1: " + text(one) + "; at Times 2: " + text(two));
            expect(one == std::vector<int> { 192, 672, 912, 1872, 1440 }, text(one));
            expect(two == times(one, 2), text(two));
            expect(stageEnds(0.5f, 1.0f) == std::vector<int> { 96, 336, 456, 936, 720 }, "Times 0.5: half");
            expect(stageEnds(1.0f, 2.0f) == two, "Times 1 leaves a route's factor as it is");
        }

        beginTest("a_route_on_the_time_and_times_both_apply");
        {
            expect(stageEnds(2.0f, 2.0f) == times(stageEnds(1.0f, 1.0f), 4), "Times 2 and a route's 2: four times");
            expect(stageEnds(16.0f, 16.0f) == stageEnds(1.0f, 256.0f), "together up to the clamp");
            expect(stageEnds(16.0f, 32.0f) == stageEnds(1.0f, 256.0f), "and no further");

            // Through a part: a velocity route of one octave on ENV1's time (velocity 1), as the matrix gives it.
            const auto attackSamples = [](float envTimes, float routeAmount)
            {
                auto part = makePart();
                auto settings = basicPart();
                settings.voice.envelopes[0].attack = 0.010f;
                settings.voice.envelopes[0].attackCurve = 0.0f;
                settings.voice.envelopes[0].times = envTimes;
                if (routeAmount != 0.0f)
                    settings.voice.matrix.add({ ModSource::velocity, modDestination::envelopeTimeBase, routeAmount });
                std::vector<float> l(1), r(1);
                const std::vector<EngineMidiEvent> first { on(60) };
                for (int i = 1; i < 48000; ++i)
                {
                    part->render(l.data(), r.data(), 1, i == 1 ? std::span<const EngineMidiEvent>(first) : std::span<const EngineMidiEvent>(),
                                 settings, {});
                    for (int v = 0; v < Part::maxVoices; ++v)
                        if (part->voiceForTesting(v).isActive() && part->voiceForTesting(v).ampLevel() >= 1.0f)
                            return i;
                }
                return -1;
            };
            const int one = attackSamples(1.0f, 0.0f), two = attackSamples(2.0f, 0.0f), both = attackSamples(2.0f, 0.25f);
            logMessage("a 10 ms attack ends after " + juce::String(one) + " samples, at Times 2 after " + juce::String(two)
                       + ", at Times 2 with the route after " + juce::String(both));
            expectEquals(two - one, 480, "Times 2: 10 ms longer");
            expectEquals(both - two, 960, "and the route doubles that again");
        }
    }
};

static V3EnvelopeTimesTests v3EnvelopeTimesTests;
