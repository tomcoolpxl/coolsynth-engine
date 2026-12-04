#include <juce_core/juce_core.h>

#include <array>
#include <vector>

#include "synth/Arpeggiator.h"

/*
    The arpeggiator's line under Latch (CoolSynth's D373): every key press is a step, the same key again too, up to
    64; As Played plays the line as pressed, the other patterns its notes once each. On its own clock, 120 BPM,
    sixteenths.
*/
namespace
{
    using namespace coolsynth::synth;

    struct ArpRig
    {
        Arpeggiator arp;
        ArpParametersV2 settings;

        ArpRig(bool latch, coolsynth::parameters::ArpPatternChoice pattern)
        {
            arp.prepare(48000.0);
            settings.enabled = true;
            settings.latch = latch;
            settings.pattern = pattern;
            arp.setParameters(settings);
        }

        /** The next `count` notes the arp starts. */
        std::vector<int> next(int count)
        {
            std::vector<int> notes;
            std::array<EngineMidiEvent, maxArpEventsPerBlock> events {};
            for (int block = 0; block < 4000 && static_cast<int>(notes.size()) < count; ++block)
            {
                const int written = arp.generateEventsForBlock(256, 48000.0, events.data(), static_cast<int>(events.size()));
                for (int i = 0; i < written && static_cast<int>(notes.size()) < count; ++i)
                    if (events[static_cast<std::size_t>(i)].type == EngineMidiEventType::noteOn)
                        notes.push_back(events[static_cast<std::size_t>(i)].noteNumber);
            }
            return notes;
        }
    };

    juce::String text(const std::vector<int>& notes)
    {
        juce::StringArray parts;
        for (const int n : notes)
            parts.add(juce::String(n));
        return parts.joinIntoString(" ");
    }
}

class ArpeggiatorTests final : public juce::UnitTest
{
public:
    ArpeggiatorTests() : juce::UnitTest("Arpeggiator", "Arpeggiator") {}

    void runTest() override
    {
        using Pattern = coolsynth::parameters::ArpPatternChoice;

        beginTest("under_latch_every_press_is_a_step_the_same_key_too");
        {
            ArpRig rig(true, Pattern::asPlayed);
            rig.arp.onNoteOn(60, 0.8f);
            rig.arp.onNoteOn(64, 0.8f);
            rig.arp.onNoteOff(60);
            rig.arp.onNoteOn(60, 0.8f); // again, with E still down
            rig.arp.onNoteOn(67, 0.8f);
            rig.arp.onNoteOff(60);
            rig.arp.onNoteOff(64);
            rig.arp.onNoteOff(67);
            expectEquals(rig.arp.getLatchedNoteCountForTesting(), 4);
            expectEquals(text(rig.next(8)), juce::String("60 64 60 67 60 64 60 67"));
        }

        beginTest("a_note_on_for_a_key_that_is_down_is_not_a_new_step");
        {
            ArpRig rig(true, Pattern::asPlayed);
            rig.arp.onNoteOn(60, 0.8f);
            rig.arp.onNoteOn(60, 0.5f); // the same press, sent twice
            rig.arp.onNoteOn(64, 0.8f);
            expectEquals(rig.arp.getLatchedNoteCountForTesting(), 2);
            expectEquals(text(rig.next(4)), juce::String("60 64 60 64"));
        }

        beginTest("the_other_patterns_play_each_note_of_the_line_once");
        {
            ArpRig rig(true, Pattern::up);
            rig.arp.onNoteOn(64, 0.8f);
            rig.arp.onNoteOn(60, 0.8f);
            rig.arp.onNoteOff(64);
            rig.arp.onNoteOn(64, 0.8f);
            rig.arp.onNoteOn(67, 0.8f);
            expectEquals(text(rig.next(6)), juce::String("60 64 67 60 64 67"));
        }

        beginTest("the_line_holds_64_presses_and_drops_its_oldest_after");
        {
            ArpRig rig(true, Pattern::asPlayed);
            rig.arp.onNoteOn(36, 0.8f); // kept down throughout
            for (int press = 0; press < 70; ++press)
            {
                rig.arp.onNoteOn(60 + press % 2, 0.8f);
                rig.arp.onNoteOff(60 + press % 2);
            }
            expectEquals(rig.arp.getLatchedNoteCountForTesting(), 64);

            // Up, Down and the rest still take 16 notes at most from it.
            ArpRig wide(true, Pattern::up);
            wide.arp.onNoteOn(36, 0.8f);
            for (int key = 0; key < 30; ++key)
            {
                wide.arp.onNoteOn(40 + key, 0.8f);
                wide.arp.onNoteOff(40 + key);
            }
            const auto notes = wide.next(17);
            expectEquals(notes.front(), 54, "the 16 pressed last, from the lowest");
            expectEquals(notes[15], 69);
            expectEquals(notes[16], 54, "and round again");
        }

        beginTest("after_every_key_is_up_the_next_key_starts_a_new_line");
        {
            ArpRig rig(true, Pattern::asPlayed);
            rig.arp.onNoteOn(60, 0.8f);
            rig.arp.onNoteOn(64, 0.8f);
            rig.arp.onNoteOff(60);
            rig.arp.onNoteOff(64);
            rig.arp.onNoteOn(72, 0.8f);
            expectEquals(rig.arp.getLatchedNoteCountForTesting(), 1);
            expectEquals(text(rig.next(3)), juce::String("72 72 72"));
        }

        beginTest("without_latch_as_played_follows_the_keys_that_are_down");
        {
            ArpRig rig(false, Pattern::asPlayed);
            rig.arp.onNoteOn(64, 0.8f);
            rig.arp.onNoteOn(60, 0.8f);
            expectEquals(text(rig.next(4)), juce::String("64 60 64 60"));
            rig.arp.onNoteOff(64);
            expectEquals(rig.arp.getHeldNoteCountForTesting(), 1);
        }
    }
};

static ArpeggiatorTests arpeggiatorTests;

/*
    When the arp's first note sounds (CoolSynth's D416, docs/design/LATENCY.md): on its own clock, with nothing held and
    no latched line playing, the first key starts the clock at its own sample; a key added to a held chord does not; with
    a host playing the steps stay on its beat; a latched line keeps its running clock. And a step never plays a key
    before the sample it went down at. 120 BPM, sixteenths: a step is 6000 samples at 48 kHz.
*/
class ArpeggiatorTimingTests final : public juce::UnitTest
{
public:
    ArpeggiatorTimingTests() : juce::UnitTest("Arpeggiator timing", "Arpeggiator") {}

    void runTest() override
    {
        using Pattern = coolsynth::parameters::ArpPatternChoice;
        constexpr int block = 256;
        constexpr double rate = 48000.0;

        struct Rig
        {
            Arpeggiator arp;
            ArpParametersV2 settings;
            long long sample = 0; // the start of the next block
            std::vector<std::pair<long long, int>> starts; // each note-on: its sample and note

            explicit Rig(Pattern pattern, bool latch = false)
            {
                arp.prepare(rate);
                settings.enabled = true;
                settings.latch = latch;
                settings.pattern = pattern;
                arp.setParameters(settings);
            }

            /** One block; `keys` (note, offset) go down at their offsets first, as the part hands them over. */
            void blockWith(std::vector<std::pair<int, int>> keys = {}, const EngineTransportInfo& transport = {})
            {
                arp.setParameters(settings);
                arp.setTransportInfo(transport);
                for (const auto& [noteNumber, offset] : keys)
                    arp.onNoteOn(noteNumber, 0.8f, offset);
                std::array<EngineMidiEvent, maxArpEventsPerBlock> events {};
                const int written = arp.generateEventsForBlock(block, rate, events.data(), static_cast<int>(events.size()));
                for (int i = 0; i < written; ++i)
                    if (events[static_cast<std::size_t>(i)].type == EngineMidiEventType::noteOn)
                        starts.emplace_back(sample + events[static_cast<std::size_t>(i)].sampleOffset, events[static_cast<std::size_t>(i)].noteNumber);
                sample += block;
            }

            void blocks(int count, const EngineTransportInfo& transport = {})
            {
                for (int b = 0; b < count; ++b)
                    blockWith({}, transport);
            }
        };

        beginTest("the_first_key_after_silence_sounds_at_once_on_the_free_clock");
        {
            Rig rig(Pattern::up);
            rig.blocks(190); // the clock has run for about a second, nothing held
            const long long key = rig.sample + 37;
            rig.blockWith({ { 60, 37 } });
            expect(! rig.starts.empty(), "a note");
            logMessage("key at sample " + juce::String(key) + ", first note at " + juce::String(rig.starts.front().first));
            expectEquals(static_cast<int>(rig.starts.front().first - key), 0, "at the key's own sample");
            rig.blocks(30);
            expect(rig.starts.size() >= 2);
            expectEquals(static_cast<int>(rig.starts[1].first - rig.starts[0].first), 6000, "the next step one step later");
        }

        beginTest("a_second_key_while_notes_are_held_does_not_restart_the_clock");
        {
            Rig rig(Pattern::up);
            rig.blockWith({ { 60, 10 } });
            const long long first = rig.starts.front().first;
            rig.blocks(30); // 7680 samples: the second step at first + 6000 has played
            rig.blockWith({ { 64, 100 } });
            rig.blocks(60);
            for (std::size_t i = 0; i < rig.starts.size(); ++i)
                expectEquals(static_cast<int>((rig.starts[i].first - first) % 6000), 0, "every step on the first key's grid");
            expect(rig.starts.size() >= 4);
        }

        beginTest("a_step_never_plays_a_key_before_it_went_down");
        {
            Rig rig(Pattern::chord);
            rig.blockWith({ { 60, 0 } });
            // The clock is now on 0, 6000, 12000 ...: find the block a step falls in and press a key after the step.
            while (rig.sample + block <= 6000)
                rig.blocks(1);
            const int stepOffset = static_cast<int>(6000 - rig.sample);
            const int keyOffset = std::min(block - 1, stepOffset + 50);
            rig.blockWith({ { 64, keyOffset } });
            const auto& chord = rig.starts.back();
            logMessage("step due at block offset " + juce::String(stepOffset) + ", key at " + juce::String(keyOffset));
            expectEquals(static_cast<int>(chord.first - (rig.sample - block)), keyOffset, "the chord with the new key waits for it");
        }

        beginTest("with_a_host_playing_the_steps_stay_on_its_beat");
        {
            Rig rig(Pattern::up);
            EngineTransportInfo host;
            host.hostHasTempo = host.hostHasPpq = host.hostIsPlaying = true;
            host.hostBpm = 120.0;
            const auto at = [&] { auto t = host; t.hostPpqAtBlockStart = static_cast<double>(rig.sample) / 24000.0; return t; };
            for (int b = 0; b < 190; ++b)
                rig.blockWith({}, at());
            const long long key = rig.sample + 37;
            rig.blockWith({ { 60, 37 } }, at());
            for (int b = 0; b < 30; ++b)
                rig.blockWith({}, at());
            expect(! rig.starts.empty());
            const long long grid = (key + 5999) / 6000 * 6000;
            logMessage("key at " + juce::String(key) + ", first note at " + juce::String(rig.starts.front().first) + ", the next 1/16 at "
                       + juce::String(grid));
            expectEquals(static_cast<int>(rig.starts.front().first - grid), 0, "on the host's next sixteenth");
        }

        beginTest("a_latched_line_keeps_its_running_clock");
        {
            Rig rig(Pattern::up, true);
            rig.blockWith({ { 60, 10 } });
            rig.arp.onNoteOff(60);
            const long long first = rig.starts.front().first;
            rig.blocks(40);
            rig.blockWith({ { 64, 77 } }); // all keys up, the line playing: a new line on the same clock
            rig.blocks(60);
            for (const auto& [at, noteNumber] : rig.starts)
                expectEquals(static_cast<int>((at - first) % 6000), 0, "every step on the line's running clock");
            expect(rig.starts.back().second == 64, "the new line plays");
        }
    }
};

static ArpeggiatorTimingTests arpeggiatorTimingTests;
