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
    The arp at the block's edge (CoolSynth 0.10.2, TODO 66 "Found while building 0.10.1"): a swung step and a ratchet's
    later hits that fall past the block's end start in the block they fall in, so the same pattern starts and stops its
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
        using Ratchet = coolsynth::parameters::ArpRatchetChoice;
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

        beginTest("every_ratchet_hit_plays_at_every_block_size");
        {
            auto s = base;
            s.gateLength = 0.9f;
            s.ratchetCount = Ratchet::x4;
            s.ratchetChance = 1.0f;
            const auto played = sameAtEveryBlockSize(s, twoSeconds, chord);
            expectEquals(played.count(EngineMidiEventType::noteOn), 64, "four hits a step, 16 steps");
            expectEquals(played.count(EngineMidiEventType::noteOff), 64, "each hit ends");
        }

        beginTest("swing_and_ratchets_together_on_a_chord_pattern");
        {
            auto s = base;
            s.pattern = Pattern::chord;
            s.swingAmount = 0.75f;
            s.ratchetCount = Ratchet::x3;
            s.ratchetChance = 1.0f;
            const auto played = sameAtEveryBlockSize(s, twoSeconds, chord);
            expectEquals(played.count(EngineMidiEventType::noteOn), 16 * 3 * 3, "three notes, three hits, 16 steps");
        }

        beginTest("gate_ends_that_cross_the_block_edge_fall_on_the_same_samples");
        {
            auto s = base;
            s.rate = coolsynth::parameters::ArpRateChoice::thirtySecond;
            s.gateLength = 0.95f;
            sameAtEveryBlockSize(s, twoSeconds, chord);
        }

        beginTest("a_euclidean_rhythm_with_swing_and_ratchets");
        {
            auto s = base;
            s.rhythm = coolsynth::parameters::ArpRhythmChoice::euclidean;
            s.euclideanPulses = 5;
            s.euclideanSteps = 8;
            s.swingAmount = 0.5f;
            s.ratchetCount = Ratchet::x2;
            s.ratchetChance = 1.0f;
            sameAtEveryBlockSize(s, twoSeconds, chord);
        }

        beginTest("chance_and_ratchet_chance_draw_the_same_at_every_block_size");
        {
            auto s = base;
            s.pattern = Pattern::random;
            s.chance = 0.7f;
            s.swingAmount = 0.3f;
            s.ratchetCount = Ratchet::x3;
            s.ratchetChance = 0.4f;
            sameAtEveryBlockSize(s, twoSeconds * 2, chord);
        }

        beginTest("with_a_host_playing_from_mid_block_swing_and_ratchets_keep_time");
        {
            auto s = base;
            s.swingAmount = 0.5f;
            s.ratchetCount = Ratchet::x2;
            s.ratchetChance = 1.0f;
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
            // 110 BPM, 1/8 triplets (Mallet Clocks' layer B): a step of 8727.27 samples, carried from block to block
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
