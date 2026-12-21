#include <juce_core/juce_core.h>

#include <array>
#include <vector>

#include "synth/Arpeggiator.h"
#include "synth/v3/ChordMemory.h"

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

        beginTest("the_euclidean_rhythm_starts_at_its_first_step_with_the_key");
        {
            // CoolSynth 0.23.0: the rhythm's position ran on through silence, so a phrase began wherever it had got to
            const auto startsAfter = [](int silentBlocks)
            {
                ArpRig rig(false, Pattern::up);
                rig.settings.rhythm = coolsynth::parameters::ArpRhythmChoice::euclidean;
                rig.settings.euclideanPulses = 3;
                rig.settings.euclideanSteps = 8;
                rig.arp.setParameters(rig.settings);
                std::array<EngineMidiEvent, maxArpEventsPerBlock> events {};
                for (int block = 0; block < silentBlocks; ++block)
                    (void) rig.arp.generateEventsForBlock(256, 48000.0, events.data(), static_cast<int>(events.size()));
                rig.arp.onNoteOn(60, 0.8f);
                std::vector<int> times;
                for (int block = 0; block < 200 && times.size() < 4; ++block)
                {
                    const int written = rig.arp.generateEventsForBlock(256, 48000.0, events.data(), static_cast<int>(events.size()));
                    for (int i = 0; i < written; ++i)
                        if (events[static_cast<std::size_t>(i)].type == EngineMidiEventType::noteOn && times.size() < 4)
                            times.push_back(block * 256 + events[static_cast<std::size_t>(i)].sampleOffset);
                }
                juce::StringArray parts;
                for (const int t : times)
                    parts.add(juce::String(t));
                return parts.joinIntoString(" ");
            };
            const auto fresh = startsAfter(0);
            expect(fresh.isNotEmpty(), "it plays");
            for (const int silence : { 7, 23, 37 })
                expectEquals(startsAfter(silence), fresh, "after " + juce::String(silence) + " silent blocks");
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

        // CoolSynth 0.10.4 (TODO 66, the arp's start against the pattern screen): swing counted every step ever played, so
        // after an odd number of steps a new chord's first step came half a swung step late, where the screen and D416
        // put it on the key.
        beginTest("a_new_chord_after_silence_starts_unswung");
        {
            Rig rig(Pattern::up);
            rig.settings.swingAmount = 0.5f;
            rig.blockWith({ { 60, 0 } });
            while (rig.starts.size() < 3)
                rig.blocks(1); // three steps: an odd count
            rig.arp.onNoteOff(60);
            rig.blocks(60);
            const auto before = rig.starts.size();
            const long long key = rig.sample + 37;
            rig.blockWith({ { 64, 37 } });
            rig.blocks(30);
            expect(rig.starts.size() > before, "a note");
            if (rig.starts.size() > before)
            {
                logMessage("key at sample " + juce::String(key) + ", first note at " + juce::String(rig.starts[before].first));
                expectEquals(static_cast<int>(rig.starts[before].first - key), 0, "the new chord's first step on its key");
            }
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

/*
    The arp at the block's edge (CoolSynth 0.10.2, TODO 66 "Found while building 0.10.1"): a swung step that falls past
    the block's end starts in the block it falls in, so the same pattern starts and stops its
    notes on the same samples whatever the host's buffer size, and no hit is lost. An event written at or past the
    block's end counts as lost, as V3 Part::renderChunk stops at the chunk's end. 48 kHz; a 1/16 at 120 BPM is 6000
    samples.
*/
class ArpeggiatorBlockEdgeTests final : public juce::UnitTest
{
public:
    ArpeggiatorBlockEdgeTests() : juce::UnitTest("Arpeggiator block edge", "Arpeggiator") {}

    struct Event
    {
        long long at = 0;
        int type = 0, note = 0;
        bool operator==(const Event&) const = default;
    };
    struct Played
    {
        std::vector<Event> events;
        int lost = 0;
        [[nodiscard]] int count(EngineMidiEventType type) const
        {
            int n = 0;
            for (const auto& e : events)
                n += e.type == static_cast<int>(type) ? 1 : 0;
            return n;
        }
    };

    /** The arp alone over `total` samples in blocks of `block`; `keys` (sample, note) go down at their samples. With
        `hostFrom` >= 0 a host plays at 120 BPM from that song position, in quarter notes, at the first block. */
    static Played play(const ArpParametersV2& settings, int block, long long total, const std::vector<std::pair<long long, int>>& keys,
                       double hostFrom = -1.0)
    {
        Arpeggiator arp;
        arp.prepare(48000.0);
        Played out;
        std::array<EngineMidiEvent, maxArpEventsPerBlock> events {};
        std::size_t k = 0;
        for (long long at = 0; at < total; at += block)
        {
            const int n = static_cast<int>(std::min<long long>(block, total - at));
            arp.setParameters(settings);
            EngineTransportInfo transport;
            if (hostFrom >= 0.0)
            {
                transport.hostHasTempo = transport.hostHasPpq = transport.hostIsPlaying = true;
                transport.hostBpm = 120.0;
                transport.hostPpqAtBlockStart = hostFrom + static_cast<double>(at) / 24000.0;
            }
            arp.setTransportInfo(transport);
            for (; k < keys.size() && keys[k].first < at + n; ++k)
                arp.onNoteOn(keys[k].second, 0.8f, static_cast<int>(keys[k].first - at));
            const int written = arp.generateEventsForBlock(n, 48000.0, events.data(), static_cast<int>(events.size()));
            for (int i = 0; i < written; ++i)
            {
                const auto& e = events[static_cast<std::size_t>(i)];
                if (e.sampleOffset < 0 || e.sampleOffset >= n)
                    ++out.lost;
                else
                    out.events.push_back({ at + e.sampleOffset, static_cast<int>(e.type), e.noteNumber });
            }
        }
        return out;
    }

    /** The same pattern at 32, 64, 441, 512 and 4096 samples a block: every block size plays what 32 plays, and loses
        nothing. Returns the 32-sample run. */
    Played sameAtEveryBlockSize(const ArpParametersV2& settings, long long total, const std::vector<std::pair<long long, int>>& keys,
                                double hostFrom = -1.0)
    {
        const auto first = play(settings, 32, total, keys, hostFrom);
        expectEquals(first.lost, 0, "block 32: nothing lost");
        for (const int block : { 64, 441, 512, 4096 })
        {
            const auto other = play(settings, block, total, keys, hostFrom);
            expectEquals(other.lost, 0, "block " + juce::String(block) + ": nothing lost");
            std::size_t same = 0;
            while (same < first.events.size() && same < other.events.size() && first.events[same] == other.events[same])
                ++same;
            if (same < first.events.size() || same < other.events.size())
            {
                const auto say = [](const Played& p, std::size_t i)
                {
                    return i < p.events.size() ? juce::String(p.events[i].at) + (p.events[i].type == static_cast<int>(EngineMidiEventType::noteOn) ? " on " : " off ")
                                                     + juce::String(p.events[i].note)
                                               : juce::String("none");
                };
                logMessage("block " + juce::String(block) + " parts from block 32 at event " + juce::String(static_cast<int>(same)) + ": 32 has "
                           + say(first, same) + ", " + juce::String(block) + " has " + say(other, same));
            }
            expect(other.events == first.events, "block " + juce::String(block) + ": the same events on the same samples as block 32 ("
                                                     + juce::String(static_cast<int>(other.events.size())) + " against "
                                                     + juce::String(static_cast<int>(first.events.size())) + ")");
        }
        return first;
    }

    void runTest() override
    {
        using Pattern = coolsynth::parameters::ArpPatternChoice;
        const std::vector<std::pair<long long, int>> chord { { 0, 60 }, { 0, 64 }, { 0, 67 } };
        const long long twoSeconds = 96000;

        ArpParametersV2 base;
        base.enabled = true;
        base.pattern = Pattern::up;
        base.rate = coolsynth::parameters::ArpRateChoice::sixteenth;
        base.gateLength = 0.5f;

        beginTest("a_swung_step_starts_on_the_same_sample_at_every_block_size");
        {
            auto s = base;
            s.swingAmount = 0.5f;
            const auto played = sameAtEveryBlockSize(s, twoSeconds, chord);
            // every second step 0.5 x half a step (1500 samples) late
            std::vector<long long> ons;
            for (const auto& e : played.events)
                if (e.type == static_cast<int>(EngineMidiEventType::noteOn))
                    ons.push_back(e.at);
            expectEquals(static_cast<int>(ons.size()), 16, "16 steps in two seconds");
            for (std::size_t i = 0; i < ons.size(); ++i)
                expectEquals(static_cast<int>(ons[i]), static_cast<int>(i) * 6000 + ((i & 1u) != 0u ? 1500 : 0), "step " + juce::String(static_cast<int>(i)));
        }

        beginTest("the_two_loops_play_the_same_at_every_block_size");
        {
            auto s = base;
            s.gateLength = 0.9f;
            s.rhythm = coolsynth::parameters::ArpRhythmChoice::euclidean;
            s.euclideanSteps = 8;
            s.euclideanPulses = 5;
            s.noteSteps = 2;
            s.notePulses = 1;
            const auto played = sameAtEveryBlockSize(s, twoSeconds, chord);
            expectEquals(played.count(EngineMidiEventType::noteOn), 10, "five triggers in eight steps, 16 steps");
            expectEquals(played.count(EngineMidiEventType::noteOff), 10, "each note ends");
        }

        beginTest("swing_on_a_chord_pattern");
        {
            auto s = base;
            s.pattern = Pattern::chord;
            s.swingAmount = 0.75f;
            const auto played = sameAtEveryBlockSize(s, twoSeconds, chord);
            expectEquals(played.count(EngineMidiEventType::noteOn), 16 * 3, "three notes, 16 steps");
        }

        beginTest("gate_ends_that_cross_the_block_edge_fall_on_the_same_samples");
        {
            auto s = base;
            s.rate = coolsynth::parameters::ArpRateChoice::thirtySecond;
            s.gateLength = 0.95f;
            sameAtEveryBlockSize(s, twoSeconds, chord);
        }

        beginTest("two_loops_with_swing_and_an_offset");
        {
            auto s = base;
            s.rhythm = coolsynth::parameters::ArpRhythmChoice::euclidean;
            s.euclideanPulses = 5;
            s.euclideanSteps = 8;
            s.notePulses = 3;
            s.noteSteps = 7;
            s.offset = -3;
            s.swingAmount = 0.5f;
            sameAtEveryBlockSize(s, twoSeconds, chord);
        }

        beginTest("chance_and_random_draw_the_same_at_every_block_size");
        {
            auto s = base;
            s.pattern = Pattern::random;
            s.chance = 0.7f;
            s.swingAmount = 0.3f;
            s.rhythm = coolsynth::parameters::ArpRhythmChoice::euclidean;
            s.euclideanPulses = 6;
            s.euclideanSteps = 8;
            s.notePulses = 3;
            s.noteSteps = 7;
            sameAtEveryBlockSize(s, twoSeconds * 2, chord);
        }

        beginTest("with_a_host_playing_from_mid_block_swing_and_the_loops_keep_time");
        {
            auto s = base;
            s.swingAmount = 0.5f;
            s.rhythm = coolsynth::parameters::ArpRhythmChoice::euclidean;
            s.euclideanPulses = 5;
            s.euclideanSteps = 7;
            s.offset = 2;
            // the song starts 0.1 of a quarter in: the host's first sixteenth falls inside the first block
            sameAtEveryBlockSize(s, twoSeconds, chord, 0.1);
        }

        beginTest("a_latched_line_and_the_patterns_last_step_wrap_the_same_way");
        {
            auto s = base;
            s.latch = true;
            s.pattern = Pattern::upDown;
            s.octaveRange = 2;
            s.swingAmount = 0.6f;
            sameAtEveryBlockSize(s, twoSeconds * 2, { { 0, 60 }, { 3000, 63 }, { 7001, 67 } });
        }

        beginTest("a_tempo_whose_step_is_not_a_whole_number_of_samples");
        {
            // 110 BPM, 1/8 triplets: a step of 8727.27 samples, carried from block to block
            auto s = base;
            s.internalTempoBpm = 110.0f;
            s.rate = coolsynth::parameters::ArpRateChoice::eighthTriplet;
            sameAtEveryBlockSize(s, twoSeconds * 4, chord);
        }
    }
};

static ArpeggiatorBlockEdgeTests arpeggiatorBlockEdgeTests;

/*
    Strum at the block's edge (CoolSynth 0.10.2): chord memory's strummed notes that fall past a block's end wait and
    sound in the block they fall in, on the same samples at every block size.
*/
class ChordStrumBlockEdgeTests final : public juce::UnitTest
{
public:
    ChordStrumBlockEdgeTests() : juce::UnitTest("Chord strum block edge", "Arpeggiator") {}

    static std::vector<std::pair<long long, int>> strum(int block)
    {
        coolsynth::synth::v3::ChordMemory memory;
        memory.prepare(48000.0);
        coolsynth::synth::v3::ChordSettings settings;
        settings.enabled = true;
        settings.type = coolsynth::synth::v3::chordType::minor9;
        settings.strumMs = 37.0f;
        std::vector<std::pair<long long, int>> ons;
        std::vector<EngineMidiEvent> out(static_cast<std::size_t>(coolsynth::synth::v3::ChordMemory::maxEventsPerInput * 4
                                                                  + coolsynth::synth::v3::ChordMemory::maxPending));
        std::vector<std::uint16_t> before(out.size());
        const long long keyAt = 1000;
        for (long long at = 0; at < 48000; at += block)
        {
            std::vector<EngineMidiEvent> in;
            if (keyAt >= at && keyAt < at + block)
            {
                EngineMidiEvent key {};
                key.type = EngineMidiEventType::noteOn;
                key.noteNumber = 60;
                key.value = 0.8f;
                key.sampleOffset = static_cast<int>(keyAt - at);
                in.push_back(key);
            }
            const int written = memory.process(in, 0, block, settings, out, before);
            for (int i = 0; i < written; ++i)
                if (out[static_cast<std::size_t>(i)].type == EngineMidiEventType::noteOn)
                    ons.emplace_back(at + out[static_cast<std::size_t>(i)].sampleOffset, out[static_cast<std::size_t>(i)].noteNumber);
        }
        return ons;
    }

    void runTest() override
    {
        beginTest("strummed_notes_fall_on_the_same_samples_at_every_block_size");
        const auto first = strum(32);
        expect(first.size() >= 4, "a minor 9 strums its notes");
        for (const int block : { 64, 441, 512, 4096 })
            expect(strum(block) == first, "block " + juce::String(block) + " as block 32");
    }
};

static ChordStrumBlockEdgeTests chordStrumBlockEdgeTests;

/*
    The arp of CoolSynth 0.29.0 (the designer's note items 6, 7 and 12): Div's thirteen divisions, the two loops on one
    clock (the trigger loop starts a note, the note loop moves the walk on; the pitch is read at a trigger, then the walk
    moves), Offset shifting both loops, Swing on every other clock step, Hold, Chance; and chord memory's Custom 1 to 3.
    48 kHz, 120 BPM: a 1/16 is 6000 samples.
*/
class ArpeggiatorTwoLoopsTests final : public juce::UnitTest
{
public:
    ArpeggiatorTwoLoopsTests() : juce::UnitTest("Arpeggiator two loops", "Arpeggiator") {}

    /** Every note-on over `total` samples in blocks of `block`, the keys down at sample 0, as (sample, note). */
    static std::vector<std::pair<long long, int>> run(const ArpParametersV2& settings, int block, long long total,
                                                      const std::vector<int>& keys, const EngineTransportInfo* host = nullptr)
    {
        Arpeggiator arp;
        arp.prepare(48000.0);
        std::vector<std::pair<long long, int>> ons;
        std::array<EngineMidiEvent, maxArpEventsPerBlock> events {};
        for (long long at = 0; at < total; at += block)
        {
            const int n = static_cast<int>(std::min<long long>(block, total - at));
            arp.setParameters(settings);
            EngineTransportInfo transport;
            if (host != nullptr)
            {
                transport = *host;
                transport.hostPpqAtBlockStart = host->hostPpqAtBlockStart + static_cast<double>(at) / 24000.0;
            }
            arp.setTransportInfo(transport);
            if (at == 0)
                for (const int key : keys)
                    arp.onNoteOn(key, 0.8f, 0);
            const int written = arp.generateEventsForBlock(n, 48000.0, events.data(), static_cast<int>(events.size()));
            for (int i = 0; i < written; ++i)
                if (events[static_cast<std::size_t>(i)].type == EngineMidiEventType::noteOn)
                    ons.emplace_back(at + events[static_cast<std::size_t>(i)].sampleOffset, events[static_cast<std::size_t>(i)].noteNumber);
        }
        return ons;
    }

    static juce::String say(const std::vector<std::pair<long long, int>>& ons, long long step = 6000)
    {
        juce::StringArray parts;
        for (const auto& [at, note] : ons)
            parts.add(juce::String(at / step) + ":" + juce::String(note));
        return parts.joinIntoString(" ");
    }

    static ArpParametersV2 euclid(int trigLength, int trigs, int noteLength, int noteTrigs, int offset = 0)
    {
        ArpParametersV2 s;
        s.enabled = true;
        s.pattern = coolsynth::parameters::ArpPatternChoice::up;
        s.rate = coolsynth::parameters::ArpRateChoice::sixteenth;
        s.gateLength = 0.5f;
        s.rhythm = coolsynth::parameters::ArpRhythmChoice::euclidean;
        s.euclideanSteps = trigLength;
        s.euclideanPulses = trigs;
        s.noteSteps = noteLength;
        s.notePulses = noteTrigs;
        s.offset = offset;
        return s;
    }

    void runTest() override
    {
        using Pattern = coolsynth::parameters::ArpPatternChoice;
        using Rate = coolsynth::parameters::ArpRateChoice;
        const std::vector<int> ceg { 60, 64, 67 };

        beginTest("the_worked_example_trigger_loop_7_4_note_loop_5_2_step_for_step");
        {
            // E(4,7) x.x.x.x: triggers at 0 2 4 6 7 9 11 13 14 16; E(2,5) x.x..: moves at 0 2 5 7 10 12 15.
            // Heard: C . E . G . C C . E . G . C C . | E
            const auto s = euclid(7, 4, 5, 2);
            Arpeggiator loops;
            loops.prepare(48000.0);
            loops.setParameters(s);
            juce::String trig, move;
            for (long long k = 0; k < 14; ++k)
            {
                trig << (loops.triggersAtStepForTesting(k) ? "x" : ".");
                move << (loops.movesAtStepForTesting(k) ? "x" : ".");
            }
            expectEquals(trig, juce::String("x.x.x.xx.x.x.x"), "the trigger loop E(4,7)");
            expectEquals(move, juce::String("x.x..x.x..x.x."), "the note loop E(2,5)");
            const juce::String want = "0:60 2:64 4:67 6:60 7:60 9:64 11:67 13:60 14:60 16:64";
            for (const int block : { 17, 256 })
            {
                const auto ons = run(s, block, 17 * 6000 - 1, ceg);
                expectEquals(say(ons), want, "block " + juce::String(block));
                for (const auto& [at, note] : ons)
                    expectEquals(static_cast<int>(at % 6000), 0, "on the step's sample");
            }
        }

        beginTest("the_pattern_repeats_after_the_two_lengths_multiplied");
        {
            // The rhythm and the moves repeat after 7 x 5 = 35 steps; with 14 moves in them over C E G (3 notes) the
            // pitches come round again after 3 x 35 = 105.
            const auto ons = run(euclid(7, 4, 5, 2), 256, 210 * 6000, ceg);
            std::vector<int> firstTimes, secondTimes, firstNotes, secondNotes;
            for (const auto& [at, note] : ons)
            {
                const auto step = static_cast<int>(at / 6000);
                if (step < 70)
                    (step < 35 ? firstTimes : secondTimes).push_back(step % 35);
                (step < 105 ? firstNotes : secondNotes).push_back((step % 105) * 1000 + note);
            }
            expect(! firstTimes.empty() && firstTimes == secondTimes, "steps 35 to 69 trigger as 0 to 34");
            expect(! firstNotes.empty() && firstNotes == secondNotes, "steps 105 to 209 play as 0 to 104");
        }

        beginTest("offset_moves_both_loops_together_positive_later");
        {
            const auto plain = run(euclid(8, 3, 8, 3), 256, 16 * 6000, ceg);
            const auto later = run(euclid(8, 3, 8, 3, 1), 256, 17 * 6000, ceg);
            const auto earlier = run(euclid(8, 3, 8, 3, -1), 256, 16 * 6000, ceg);
            expect(! plain.empty() && ! later.empty() && ! earlier.empty());
            if (! plain.empty() && ! later.empty())
            {
                expectEquals(static_cast<int>(plain.front().first), 0, "Offset 0: the first trigger at once");
                expectEquals(static_cast<int>(later.front().first), 6000, "Offset +1: one step later");
                // the same notes in the same order, one step later
                for (std::size_t i = 0; i < plain.size() && i < later.size(); ++i)
                {
                    expectEquals(static_cast<int>(later[i].first - plain[i].first), 6000, "step " + juce::String(static_cast<int>(i)));
                    expectEquals(later[i].second, plain[i].second);
                }
            }
            // Offset -1: E(3,8) x..x..x. read one step on, ..x..x.x
            expectEquals(say(earlier), juce::String("2:60 5:64 7:67 10:60 13:64 15:67"), "Offset -1: one step earlier");
        }

        beginTest("euclid_off_every_step_triggers_and_moves_and_the_loops_and_offset_do_nothing");
        {
            ArpParametersV2 s = euclid(7, 2, 5, 1, 3);
            s.rhythm = coolsynth::parameters::ArpRhythmChoice::straight;
            expectEquals(say(run(s, 256, 6 * 6000, ceg)), juce::String("0:60 1:64 2:67 3:60 4:64 5:67"));
        }

        beginTest("a_note_loop_equal_to_the_trigger_loop_moves_at_each_trigger");
        {
            expectEquals(say(run(euclid(8, 5, 8, 5), 256, 8 * 6000, ceg)), juce::String("0:60 2:64 3:67 5:60 6:64"));
        }

        beginTest("a_note_sounding_keeps_its_pitch_when_the_note_loop_moves_under_it");
        {
            // gate 0.95 of a step; the note loop moves at every step, the trigger loop plays every fourth: the walk is
            // three places on when the next note starts, and each note's off is the note it started
            auto s = euclid(4, 1, 1, 1);
            s.gateLength = 0.95f;
            Arpeggiator arp;
            arp.prepare(48000.0);
            arp.setParameters(s);
            for (const int key : ceg)
                arp.onNoteOn(key, 0.8f);
            std::array<EngineMidiEvent, maxArpEventsPerBlock> events {};
            std::vector<int> ons, offs;
            for (long long at = 0; at + 256 <= 12 * 6000; at += 256)
            {
                const int written = arp.generateEventsForBlock(256, 48000.0, events.data(), static_cast<int>(events.size()));
                for (int i = 0; i < written; ++i)
                    (events[static_cast<std::size_t>(i)].type == EngineMidiEventType::noteOn ? ons : offs)
                        .push_back(events[static_cast<std::size_t>(i)].noteNumber);
            }
            expect(ons == std::vector<int> { 60, 64, 67 }, "C, then E four places on (60 64 67 60: 4 moves), then G");
            expect(offs == ons, "each note ends as itself");
        }

        beginTest("swing_delays_every_other_clock_step_under_euclid");
        {
            auto s = euclid(8, 8, 8, 8);
            s.swingAmount = 0.5f;
            const auto ons = run(s, 256, 4 * 6000, ceg);
            expect(ons.size() == 4u);
            for (std::size_t i = 0; i < ons.size(); ++i)
                expectEquals(static_cast<int>(ons[i].first), static_cast<int>(i) * 6000 + ((i & 1u) != 0u ? 1500 : 0));
            // a trigger loop that plays odd steps only: every note it plays is swung
            auto odd = euclid(2, 1, 2, 1, 1);
            odd.swingAmount = 0.5f;
            for (const auto& [at, note] : run(odd, 256, 8 * 6000, ceg))
                expectEquals(static_cast<int>(at % 6000), 1500, "an odd step");
        }

        beginTest("chance_drops_notes_and_the_walk_still_moves");
        {
            auto s = euclid(1, 1, 1, 1);
            s.chance = 0.0f;
            expect(run(s, 256, 8 * 6000, ceg).empty(), "Chance 0: nothing");
            s.chance = 0.5f;
            const auto some = run(s, 256, 64 * 6000, ceg);
            expect(some.size() > 10 && some.size() < 54, "Chance 0.5: about half of 64, " + juce::String(static_cast<int>(some.size())));
            for (const auto& [at, note] : some)
                expectEquals(note, ceg[static_cast<std::size_t>(at / 6000 % 3)], "the note of its step: the walk moved on a dropped step");
        }

        beginTest("hold_keeps_playing_after_the_keys_go_up_and_the_loops_run_on");
        {
            auto s = euclid(4, 3, 3, 2);
            s.latch = true;
            Arpeggiator arp;
            arp.prepare(48000.0);
            arp.setParameters(s);
            for (const int key : ceg)
                arp.onNoteOn(key, 0.8f);
            for (const int key : ceg)
                arp.onNoteOff(key);
            std::array<EngineMidiEvent, maxArpEventsPerBlock> events {};
            int ons = 0;
            for (long long at = 0; at + 256 <= 12 * 6000; at += 256)
            {
                const int written = arp.generateEventsForBlock(256, 48000.0, events.data(), static_cast<int>(events.size()));
                for (int i = 0; i < written; ++i)
                    ons += events[static_cast<std::size_t>(i)].type == EngineMidiEventType::noteOn ? 1 : 0;
            }
            expectEquals(ons, 9, "three of four steps, 12 steps, no key down");
            expectEquals(arp.getLatchedNoteCountForTesting(), 3);
        }

        beginTest("every_division_is_its_length_in_samples");
        {
            struct Want { Rate rate; int samples; const char* name; };
            for (const auto& w : { Want { Rate::whole, 96000, "1" }, Want { Rate::half, 48000, "1/2" }, Want { Rate::quarter, 24000, "1/4" },
                                   Want { Rate::eighth, 12000, "1/8" }, Want { Rate::sixteenth, 6000, "1/16" }, Want { Rate::thirtySecond, 3000, "1/32" },
                                   Want { Rate::quarterTriplet, 16000, "1/4T" }, Want { Rate::eighthTriplet, 8000, "1/8T" },
                                   Want { Rate::sixteenthTriplet, 4000, "1/16T" }, Want { Rate::thirtySecondTriplet, 2000, "1/32T" },
                                   Want { Rate::quarterDotted, 36000, "1/4D" }, Want { Rate::eighthDotted, 18000, "1/8D" },
                                   Want { Rate::sixteenthDotted, 9000, "1/16D" } })
            {
                ArpParametersV2 s;
                s.enabled = true;
                s.rate = w.rate;
                const auto ons = run(s, 256, 3LL * w.samples + 1, { 60 });
                expect(ons.size() >= 3u, w.name);
                if (ons.size() >= 3u)
                {
                    expectEquals(static_cast<int>(ons[1].first - ons[0].first), w.samples, w.name);
                    expectEquals(static_cast<int>(ons[2].first - ons[1].first), w.samples, w.name);
                }
            }
        }

        beginTest("a_rate_saved_before_0_29_0_is_the_same_division");
        {
            using coolsynth::parameters::arpRateFromBefore0290;
            expect(arpRateFromBefore0290(0) == Rate::quarter);
            expect(arpRateFromBefore0290(1) == Rate::eighth);
            expect(arpRateFromBefore0290(2) == Rate::eighthTriplet);
            expect(arpRateFromBefore0290(3) == Rate::sixteenth);
            expect(arpRateFromBefore0290(4) == Rate::sixteenthTriplet);
            expect(arpRateFromBefore0290(5) == Rate::thirtySecond);
        }

        beginTest("with_a_host_playing_the_loops_count_from_the_songs_start");
        {
            // Trigger loop 2 of 7 (x..x...): a bar holds 16 steps, so the loop no longer restarts at each bar
            EngineTransportInfo host;
            host.hostHasTempo = host.hostHasPpq = host.hostIsPlaying = true;
            host.hostBpm = 120.0;
            const auto s = euclid(7, 2, 7, 2);
            const auto fromZero = run(s, 256, 40 * 6000, ceg, &host);
            host.hostPpqAtBlockStart = 4.0; // start at the second bar: song step 16
            const auto fromBar2 = run(s, 256, 24 * 6000, ceg, &host);
            std::vector<long long> a, b;
            for (const auto& [at, note] : fromZero)
                if (at >= 16 * 6000)
                    a.push_back(at - 16 * 6000);
            for (const auto& [at, note] : fromBar2)
                b.push_back(at);
            expect(a == b, "the second bar's triggers are the song's steps 16 on, not the loop's start");
            expect(! b.empty() && b.front() != 0, "song step 16 is step 2 of the loop, a rest");
        }

        beginTest("random_draws_once_per_move_at_the_next_trigger");
        {
            // the note loop moves every step, the trigger loop plays every second: the same block size plays the same
            auto s = euclid(2, 1, 1, 1);
            s.pattern = Pattern::random;
            s.octaveRange = 2;
            const auto a = run(s, 17, 40 * 6000, ceg);
            const auto b = run(s, 512, 40 * 6000, ceg);
            expect(a == b && a.size() == 20u, "20 triggers, the same at 17 and 512");
            // a note loop that moves every fourth step (after step 0's note): steps 1 to 4 play one draw, 5 to 7 the next
            auto still = euclid(1, 1, 4, 1);
            still.pattern = Pattern::random;
            still.octaveRange = 3;
            const auto held = run(still, 256, 8 * 6000, ceg);
            expect(held.size() == 8u);
            if (held.size() == 8u)
                for (int i = 1; i < 8; ++i)
                    expectEquals(held[static_cast<std::size_t>(i)].second, held[static_cast<std::size_t>(1 + (i - 1) / 4 * 4)].second,
                                 "steps without a move repeat the draw, step " + juce::String(i));
        }

        beginTest("custom_chords_1_to_3_each_play_their_own_notes_an_empty_one_the_key_alone");
        {
            namespace v3 = coolsynth::synth::v3;
            v3::ChordSettings settings;
            settings.enabled = true;
            settings.custom[0] = { 4, 7, 0, 0, 0 };
            settings.custom[1] = { 3, 10, 14, 0, 0 };
            const auto shapeOf = [&](int type)
            {
                settings.type = type;
                const auto shape = v3::chordShape(settings);
                std::vector<int> notes;
                for (int i = 0; i < shape.count; ++i)
                    notes.push_back(shape.semitones[static_cast<std::size_t>(i)]);
                return notes;
            };
            expect(shapeOf(v3::chordType::custom1) == std::vector<int> { 0, 4, 7 });
            expect(shapeOf(v3::chordType::custom2) == std::vector<int> { 0, 3, 10, 14 });
            expect(shapeOf(v3::chordType::custom3) == std::vector<int> { 0 }, "an empty Custom 3: the key alone");
            expectEquals(v3::chordType::count, 15, "Octave to Custom 3 (0.31.0: no Off)");
            settings.enabled = false;
            expect(shapeOf(v3::chordType::custom1) == std::vector<int> { 0 }, "the chord switched off: the key alone");
            expect(shapeOf(v3::chordType::major) == std::vector<int> { 0 });
        }

        beginTest("learn_collects_on_a_custom_chord_and_nothing_on_a_built_in_one");
        {
            namespace v3 = coolsynth::synth::v3;
            const auto learnOn = [&](int type, bool enabled = true)
            {
                v3::ChordMemory memory;
                memory.prepare(48000.0);
                v3::ChordSettings settings;
                settings.enabled = enabled;
                settings.type = type;
                settings.learn = true;
                std::vector<EngineMidiEvent> out(256);
                std::vector<std::uint16_t> before(out.size());
                std::vector<EngineMidiEvent> in;
                for (const int key : { 60, 63, 67 })
                {
                    EngineMidiEvent e {};
                    e.type = EngineMidiEventType::noteOn;
                    e.noteNumber = static_cast<std::uint8_t>(key);
                    e.value = 0.8f;
                    in.push_back(e);
                }
                for (const int key : { 60, 63, 67 })
                {
                    EngineMidiEvent e {};
                    e.type = EngineMidiEventType::noteOff;
                    e.noteNumber = static_cast<std::uint8_t>(key);
                    in.push_back(e);
                }
                (void) memory.process(in, 0, 256, settings, out, before);
                return memory.consumeLearned();
            };
            const auto learned = learnOn(v3::chordType::custom2);
            expect(learned != 0u, "Custom 2 learns");
            const auto intervals = v3::unpackLearnedChord(learned);
            expectEquals(intervals[0], 3);
            expectEquals(intervals[1], 7);
            expect(learnOn(v3::chordType::major) == 0u, "Major learns nothing");
            expect(learnOn(v3::chordType::custom2, false) == 0u, "the chord switched off learns nothing");
        }
    }
};

static ArpeggiatorTwoLoopsTests arpeggiatorTwoLoopsTests;
