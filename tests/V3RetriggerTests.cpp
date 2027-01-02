#include <juce_core/juce_core.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <span>
#include <vector>

#include "synth/v3/EngineV3.h"

/*
    Retrigger of the modulators a part shares (the global LFOs and the step modulator): they restart at the first note
    after silence and, with Retrigger (or an LFO's One Shot) on, at the first key after every key was up for a sample at
    least, whatever still rings (a long release, the pedal). A key over a held one leaves them running, and so do notes end
    to end, in whichever order a sample's note-off and note-on come, and a latched arp's line.
*/
namespace
{
    using namespace coolsynth::synth::v3;
    using Wave = VaGenerator::Wave;
    using Type = coolsynth::synth::EngineMidiEventType;

    constexpr double kRate = 48000.0;
    constexpr int kBlock = 240; // 5 ms

    EngineMidiEvent event(Type type, int note = 0, float value = 1.0f)
    {
        EngineMidiEvent e;
        e.type = type;
        e.noteNumber = static_cast<std::uint8_t>(note);
        e.value = value;
        return e;
    }
    EngineMidiEvent on(int note) { return event(Type::noteOn, note, 0.8f); }
    EngineMidiEvent off(int note) { return event(Type::noteOff, note, 0.0f); }
    EngineMidiEvent at(int sample, EngineMidiEvent e)
    {
        e.sampleOffset = sample;
        return e;
    }
    EngineMidiEvent pedal(bool down) { return event(Type::sustainPedal, 0, down ? 1.0f : 0.0f); }

    /** A sine with a long release; the step modulator at 1/4 and Layer LFO 1 at 1 Hz, both with Retrigger on. At the
        part's 120 BPM a step lasts 0.5 s. */
    PartSettings ringing(float release = 4.0f)
    {
        PartSettings s;
        auto& g = s.voice.generators[0];
        g.type = generatorType::va;
        const auto& va = VaGenerator::descriptor();
        for (int i = 0; i < va.usedParams; ++i)
            g.p[static_cast<std::size_t>(i)] = unitsToNormalised(va.params[static_cast<std::size_t>(i)], va.params[static_cast<std::size_t>(i)].def);
        g.p[VaGenerator::shape] = unitsToNormalised(va.params[VaGenerator::shape], static_cast<float>(Wave::sine));
        g.p[VaGenerator::unison] = 0.0f;
        g.level = 0.4f;
        Envelope::Parameters amp;
        amp.attack = 0.002f;
        amp.decay = 0.1f;
        amp.sustain = 1.0f;
        amp.release = release;
        s.voice.envelopes = { amp, amp, amp };
        s.arp.internalTempoBpm = 120.0f;
        for (std::size_t i = 0; i < lfoDivisions.size(); ++i)
            if (std::abs(lfoDivisions[i].beats - 1.0) < 1.0e-9)
                s.step.division = static_cast<int>(i);
        s.step.values = { 0.0f, 0.25f, 0.5f, 0.75f, 1.0f, 0.75f, 0.5f, 0.25f };
        s.step.length = 8;
        s.step.retrigger = true;
        s.globalLfos[0].sync = false;
        s.globalLfos[0].rateHz = 1.0f;
        s.globalLfos[0].retrigger = true;
        return s;
    }

    /** A part played in blocks of 5 ms, each call's events in its first. */
    struct Player
    {
        PartSettings settings;
        std::unique_ptr<Part> part = std::make_unique<Part>();
        std::vector<float> left, right; // all it played

        explicit Player(PartSettings s) : settings(std::move(s)) { part->prepare(kRate, 512, 1); }

        void play(double seconds, std::vector<EngineMidiEvent> events = {})
        {
            const int blocks = std::max(1, static_cast<int>(std::lround(seconds * kRate / kBlock)));
            for (int b = 0; b < blocks; ++b)
            {
                const auto at = left.size();
                left.resize(at + kBlock);
                right.resize(at + kBlock);
                const auto now = b == 0 ? std::span<const EngineMidiEvent>(events) : std::span<const EngineMidiEvent>();
                part->render(left.data() + at, right.data() + at, kBlock, now, settings, {});
            }
        }
        double step() const { return part->stepForTesting().positionForTesting(); }
        double lfo() const { return part->globalLfoForTesting(0).phaseForTesting(); }
    };

    /** The largest jump between neighbouring samples in a span. */
    float largestJump(const std::vector<float>& x, std::size_t from, std::size_t to)
    {
        float most = 0.0f;
        for (std::size_t i = std::max<std::size_t>(1, from); i < std::min(to, x.size()); ++i)
            most = std::max(most, std::abs(x[i] - x[i - 1]));
        return most;
    }
}

class V3RetriggerTests final : public juce::UnitTest
{
public:
    V3RetriggerTests() : juce::UnitTest("V3 Retrigger of the shared modulators", "V3") {}

    void runTest() override
    {
        // a block's 5 ms is 0.01 of a step and 0.005 of the LFO's cycle: what a restart leaves after its first block
        constexpr double stepBlock = 0.0101, lfoBlock = 0.0051;

        beginTest("a_key_after_every_key_was_up_restarts_them_while_the_release_rings");
        {
            Player p(ringing());
            p.play(0.6, { on(60) });
            p.play(0.2, { off(60) });
            expect(p.part->isSounding(), "the first note still rings");
            const double stepBefore = p.step(), lfoBefore = p.lfo();
            p.play(0.005, { on(67) });
            logMessage("the release rings: the step modulator at " + juce::String(stepBefore, 3) + " steps before the second note, "
                       + juce::String(p.step(), 3) + " in it; Layer LFO 1 at " + juce::String(lfoBefore, 3) + " of its cycle, then " + juce::String(p.lfo(), 3));
            expectWithinAbsoluteError(stepBefore, 1.6, 0.01);
            expectWithinAbsoluteError(lfoBefore, 0.8, 0.01);
            expect(p.step() < stepBlock, "the pattern starts on its first step");
            expect(p.lfo() < lfoBlock, "the LFO at its start");
        }

        beginTest("a_note_only_the_pedal_holds_is_no_key");
        {
            // Hold with the arp off is the pedal held down
            Player p(ringing(0.05f));
            p.play(0.6, { pedal(true), on(60) });
            p.play(0.2, { off(60) });
            expect(p.part->isSounding(), "the pedal holds the note");
            const double before = p.step();
            p.play(0.005, { on(67) });
            logMessage("the pedal down: the step modulator at " + juce::String(before, 3) + " steps before the second note, " + juce::String(p.step(), 3) + " in it");
            expect(p.step() < stepBlock && p.lfo() < lfoBlock);
        }

        beginTest("a_key_over_a_held_one_leaves_them_running");
        {
            Player p(ringing());
            p.play(0.6, { on(60) });
            p.play(0.005, { on(67) });
            expectWithinAbsoluteError(p.step(), 1.21, 0.005);
            expectWithinAbsoluteError(p.lfo(), 0.605, 0.005);
            p.play(0.2, { off(60) }); // the other key still down
            p.play(0.005, { on(72) });
            expectWithinAbsoluteError(p.step(), 1.62, 0.005);
        }

        beginTest("with_retrigger_off_a_ringing_note_leaves_them_running");
        {
            auto s = ringing();
            s.step.retrigger = false;
            s.globalLfos[0].retrigger = false;
            s.globalLfos[0].fadeSeconds = 0.5f; // its fade-in does not start again either
            Player p(s);
            p.play(0.6, { on(60) });
            p.play(0.195, { off(60) });
            const double stepBefore = p.step(), lfoBefore = p.lfo();
            p.play(0.005, { on(67) });
            expectWithinAbsoluteError(p.step(), stepBefore + 0.01, 1.0e-6);
            expectWithinAbsoluteError(p.lfo(), lfoBefore + 0.005, 1.0e-6);
            expect(std::abs(p.part->globalLfoForTesting(0).value()) > 0.9f, "at 0.8 of a sine, its depth whole");
        }

        beginTest("after_silence_they_restart_as_before_a_key_still_down_or_not");
        {
            auto s = ringing(0.05f);
            s.voice.envelopes[0].sustain = 0.0f; // a struck sound: over under its held key
            s.voice.envelopes[0].oneShot = true;
            Player p(s);
            p.play(0.8, { on(60) });
            expect(! p.part->isSounding(), "the pluck is over, its key down");
            p.play(0.005, { on(67) });
            expect(p.step() < stepBlock && p.lfo() < lfoBlock);
        }

        beginTest("one_shot_restarts_an_lfo_as_retrigger_does");
        for (const bool retrigger : { false, true })
        {
            auto s = ringing();
            s.globalLfos[0].retrigger = retrigger;
            s.globalLfos[0].oneShot = true;
            Player p(s);
            p.play(1.3, { on(60) });
            p.play(0.2, { off(60) });
            expect(p.part->isSounding(), "the first note still rings");
            const double over = p.lfo();
            p.play(0.1);
            expectEquals(p.lfo(), over, "its one cycle is over: it stands still");
            p.play(0.005, { on(67) });
            expect(p.lfo() < lfoBlock, "fired again: " + juce::String(p.lfo(), 3));
            p.play(0.3);
            p.play(0.005, { on(72) });
            expectWithinAbsoluteError(p.lfo(), 0.31, 0.005, "not by a legato key");
        }

        // `second` plays the next note over the first's release; its sound against the same with Retrigger off from there
        // on, which is the engine without the restart
        const auto untouched = [&](const juce::String& which, const std::vector<EngineMidiEvent>& second, bool mono)
        {
            auto s = ringing();
            s.voice.matrix.add({ ModSource::step, modDestination::pitch, 0.25f, ModSource::none, ModCurve::linear });
            s.voice.matrix.add({ ModSource::glfo1, modDestination::vca, -0.5f, ModSource::none, ModCurve::linear });
            if (mono)
                s.playMode = PlayMode::mono;
            Player p(s), plain(s);
            p.play(0.6, { on(60) });
            plain.play(0.6, { on(60) });
            plain.settings.step.retrigger = false;
            plain.settings.globalLfos[0].retrigger = false;
            p.play(0.8, second);
            plain.play(0.8, second);
            expect(largestJump(p.left, 0, p.left.size()) > 0.0f, which + ": it plays");
            const bool same = p.left == plain.left && p.right == plain.right;
            return std::pair { same, p.step() };
        };
        beginTest("notes_end_to_end_play_on_whichever_event_of_the_sample_comes_first");
        for (const bool mono : { false, true })
            for (const int sample : { 0, 100, 239 })
                for (const int next : { 67, 60 }) // another key, and the same one struck again
                {
                    const auto which = juce::String(mono ? "mono " : "poly ") + juce::String(next) + " at " + juce::String(sample);
                    const auto offFirst = untouched(which + ", off first", { at(sample, off(60)), at(sample, on(next)) }, mono);
                    const auto onFirst = untouched(which + ", on first", { at(sample, on(next)), at(sample, off(60)) }, mono);
                    expect(offFirst.first && onFirst.first, which + ": bit for bit as without a restart");
                    expectWithinAbsoluteError(offFirst.second, 2.8, 0.005, which);
                    expectWithinAbsoluteError(onFirst.second, 2.8, 0.005, which);
                }

        beginTest("a_clip_of_one_key_end_to_end_stays_one_phrase_in_either_order");
        for (const bool onFirst : { false, true })
        {
            Player p(ringing());
            p.play(0.2, { on(60) });
            for (int i = 0; i < 4; ++i)
                p.play(0.2, onFirst ? std::vector { on(60), off(60) } : std::vector { off(60), on(60) });
            expectWithinAbsoluteError(p.step(), 2.0, 0.005);
            p.play(0.1, { off(60) });
            p.play(0.005, { on(60) });
            expect(p.step() < stepBlock, "its last note's end is one: the next starts a phrase");
        }

        beginTest("one_sample_with_no_key_down_is_a_gap_within_a_block_and_over_its_edge");
        {
            const auto within = untouched("within", { at(100, off(60)), at(101, on(67)) }, false);
            expect(! within.first && std::abs(within.second - 1.6) < 0.005, juce::String(within.second, 3));

            Player p(ringing()); // off on a block's last sample, on at the next one's first
            p.play(0.6, { on(60) });
            p.play(0.005, { at(kBlock - 1, off(60)) });
            expectWithinAbsoluteError(p.step(), 1.21, 0.005);
            p.play(0.005, { on(67) });
            logMessage("off on a block's last sample, on at the next's first: " + juce::String(p.step(), 3) + " steps");
            expect(p.step() < stepBlock && p.lfo() < lfoBlock);
        }

        beginTest("the_pedal_and_the_last_key_up_on_an_arp_step_keep_the_layer_envelope_open");
        {
            auto s = ringing();
            s.arp.enabled = true;
            s.globalEnvelope.attack = 0.001f;
            s.globalEnvelope.sustain = 1.0f;
            s.globalEnvelope.release = 0.0f;
            s.voice.matrix.add({ ModSource::genv, modDestination::vca, 0.1f, ModSource::none, ModCurve::linear });
            int steps = 0;
            for (int block = 1; block <= 50; ++block) // on every 5 ms, the arp's steps among them
            {
                Player p(s);
                p.play(0.005 * block, { on(60) });
                const auto notes = p.part->arpRingingNoteCountForTesting();
                p.play(0.005, { pedal(true), off(60) });
                steps += p.part->arpRingingNoteCountForTesting() > notes ? 1 : 0;
                float least = 1.0f;
                for (int i = 0; i < 8; ++i)
                {
                    least = std::min(least, p.part->effectSources().get(ModSource::genv));
                    p.play(0.005);
                }
                expect(least > 0.999f, "pedal and key up " + juce::String(5 * block) + " ms in: " + juce::String(least, 3));
            }
            expect(steps > 0, "one of them on a step");
        }

        beginTest("an_arps_phrase_restarts_them_once_and_its_steps_do_not");
        {
            auto s = ringing();
            s.arp.enabled = true;
            Player p(s);
            p.play(0.6, { on(60), on(64) });
            p.play(0.005);
            expectWithinAbsoluteError(p.step(), 1.21, 0.005); // 1/16 or 1/8 notes went by, all ringing
            p.play(0.2, { off(60), off(64) });
            p.play(0.6, { on(55), on(59) });
            logMessage("an arp's second phrase, 0.6 s in: the step modulator at " + juce::String(p.step(), 3) + " steps");
            expect(p.step() < 1.21, "the second phrase began the pattern again");
        }

        beginTest("a_latched_arps_line_keeps_them_running");
        {
            auto s = ringing();
            s.arp.enabled = true;
            s.arp.latch = true;
            Player p(s);
            p.play(0.3, { on(60), on(64) });
            p.play(0.3, { off(60), off(64) });
            expectWithinAbsoluteError(p.step(), 1.2, 0.005);
            p.play(0.2, { on(55), on(59) }); // another chord taken by the line
            expectWithinAbsoluteError(p.step(), 1.6, 0.005);
        }

        beginTest("a_restart_over_a_ringing_note_brings_no_click");
        {
            // Layer LFO 1 on the loudness of a ringing low sine, put back to its start from where it ducks it most
            auto s = ringing(8.0f);
            s.voice.envelopes[0].velocitySensitivity = 1.0f;
            s.voice.matrix.add({ ModSource::glfo1, modDestination::vca, -0.8f, ModSource::none, ModCurve::linear });
            Player p(s);
            p.play(1.25, { on(45) }); // a quarter in: the loudness at 0.2
            p.play(0.005, { off(45) });
            const auto at = p.left.size();
            p.play(0.1, { event(Type::noteOn, 45 + 12, 0.0001f) }); // all but silent itself
            const float own = largestJump(p.left, static_cast<std::size_t>(0.9 * kRate), static_cast<std::size_t>(1.1 * kRate));
            const float there = largestJump(p.left, at, at + static_cast<std::size_t>(0.05 * kRate));
            logMessage("the largest step between samples: " + juce::String(own, 5) + " in the held note, " + juce::String(there, 5) + " at the restart");
            expect(p.lfo() < 0.11, "it restarted");
            expect(there < 1.5f * own, "no jump at the restart");
        }
    }
};

static V3RetriggerTests v3RetriggerTests;
