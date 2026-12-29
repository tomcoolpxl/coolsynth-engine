#include <juce_core/juce_core.h>

#include <algorithm>
#include <array>
#include <memory>
#include <set>
#include <span>
#include <vector>

#include "synth/v3/EngineV3.h"

/*
    The arp follows a changed chord at once (CoolSynth 0.43.0, v3/ArpKeys.h): it keeps the keys pressed and builds its
    line again from them when the chord's notes change, under Hold and under keys held by hand, the walk going on from
    its place, a sounding step ending by its gate, and no note left stuck. Also the sustain pedal under a Poly arp.
*/
namespace
{
    using namespace coolsynth::synth::v3;
    using Wave = VaGenerator::Wave;
    using Type = coolsynth::synth::EngineMidiEventType;
    using Pattern = coolsynth::parameters::ArpPatternChoice;

    constexpr double kRate = 48000.0;
    constexpr int kBlock = 256;

    PartSettings arpPart(Pattern pattern = Pattern::asPlayed, bool latch = true)
    {
        PartSettings s;
        auto& g = s.voice.generators[0];
        g.type = generatorType::va;
        g.p[VaGenerator::shape] = unitsToNormalised(VaGenerator::descriptor().params[VaGenerator::shape], static_cast<float>(Wave::sine));
        g.level = 1.0f;
        Envelope::Parameters held;
        held.attack = 0.002f;
        held.decay = 0.1f;
        held.sustain = 1.0f;
        held.release = 0.01f;
        s.voice.envelopes = { held, held, held };
        s.arp.enabled = true;
        s.arp.pattern = pattern;
        s.arp.latch = latch;
        s.chord.enabled = true;
        s.chord.type = chordType::major;
        return s;
    }

    EngineMidiEvent event(Type type, int note, float value = 1.0f, int offset = 0)
    {
        EngineMidiEvent e;
        e.type = type;
        e.sampleOffset = offset;
        e.noteNumber = static_cast<std::uint8_t>(note);
        e.value = value;
        return e;
    }
    EngineMidiEvent on(int note) { return event(Type::noteOn, note); }
    EngineMidiEvent off(int note) { return event(Type::noteOff, note, 0.0f); }

    struct Player
    {
        std::unique_ptr<Part> part = std::make_unique<Part>();
        std::vector<float> left = std::vector<float>(kBlock), right = std::vector<float>(kBlock);
        std::array<bool, Part::maxVoices> wasDown {}; // each voice held by a step at the last block's end
        std::vector<int> stepNotes;                   // the note each step played, in order (one step per block at most)

        Player() { part->prepare(kRate, 512, 1); }

        void block(const PartSettings& s, std::vector<EngineMidiEvent> events = {})
        {
            part->render(left.data(), right.data(), kBlock, events, s, {});
            for (int i = 0; i < Part::maxVoices; ++i)
            {
                const bool down = part->voiceForTesting(i).isActive() && part->voiceKeyDownForTesting(i);
                if (down && ! wasDown[static_cast<std::size_t>(i)])
                    stepNotes.push_back(part->voiceForTesting(i).currentNote());
                wasDown[static_cast<std::size_t>(i)] = down;
            }
        }
        void blocks(const PartSettings& s, int count)
        {
            for (int i = 0; i < count; ++i)
                block(s);
        }
        /** Blocks until `total` steps played in all. */
        void stepsTo(const PartSettings& s, int total)
        {
            stepsMore(s, std::max(0, total - static_cast<int>(stepNotes.size())));
        }
        /** Blocks until `count` more steps played. */
        void stepsMore(const PartSettings& s, int count)
        {
            const auto target = stepNotes.size() + static_cast<std::size_t>(count);
            for (int guard = 0; guard < 2000 && stepNotes.size() < target; ++guard)
                block(s);
        }
        [[nodiscard]] std::vector<int> line() const
        {
            const auto view = part->arpViewForTesting();
            return { view.notes.begin(), view.notes.begin() + view.noteCount };
        }
        [[nodiscard]] std::set<int> keyDownNotes() const
        {
            std::set<int> notes;
            for (int i = 0; i < Part::maxVoices; ++i)
                if (part->voiceForTesting(i).isActive() && part->voiceKeyDownForTesting(i))
                    notes.insert(part->voiceForTesting(i).currentNote());
            return notes;
        }
        [[nodiscard]] bool chordMemoryQuiet() const
        {
            for (int n = 0; n < 128; ++n)
                if (part->chordMemoryForTesting().soundingCountForTesting(n) != 0)
                    return false;
            return true;
        }
    };

    juce::String text(const std::vector<int>& notes)
    {
        juce::StringArray words;
        for (int n : notes)
            words.add(juce::String(n));
        return words.joinIntoString(" ");
    }
}

class V3ArpChordFollowTests final : public juce::UnitTest
{
public:
    V3ArpChordFollowTests() : juce::UnitTest("V3 arp chord follow", "V3") {}

    void runTest() override
    {
        beginTest("a type change under Hold rebuilds the latched line at once");
        {
            Player p;
            auto s = arpPart();
            p.block(s, { on(60) });
            p.block(s, { off(60) });
            p.blocks(s, 40);
            expect(p.line() == std::vector<int> { 60, 64, 67 }, text(p.line()));
            s.chord.type = chordType::minor7;
            p.block(s);
            expect(p.line() == std::vector<int> { 60, 63, 67, 70 }, "Minor 7: " + text(p.line()));
            const auto from = p.stepNotes.size();
            p.stepsMore(s, 8);
            const std::set<int> heard(p.stepNotes.begin() + static_cast<long>(from), p.stepNotes.end());
            expect(heard == std::set<int> { 60, 63, 67, 70 }, "the steps play the new chord");
            // Hold off: the line goes, nothing rings on
            s.arp.latch = false;
            p.blocks(s, 200);
            expect(p.keyDownNotes().empty() && p.part->activeVoiceCountForTesting() == 0, "silent after Hold off");
            expect(p.chordMemoryQuiet());
        }

        beginTest("a type change under keys held rebuilds the held notes, and the keys' release ends them");
        {
            Player p;
            auto s = arpPart(Pattern::up, false);
            p.block(s, { on(60) });
            p.blocks(s, 30);
            expect(p.line() == std::vector<int> { 60, 64, 67 });
            s.chord.type = chordType::minor;
            p.block(s);
            expect(p.line() == std::vector<int> { 60, 63, 67 }, "Minor: " + text(p.line()));
            const auto from = p.stepNotes.size();
            p.stepsMore(s, 6);
            const std::set<int> heard(p.stepNotes.begin() + static_cast<long>(from), p.stepNotes.end());
            expect(heard == std::set<int> { 60, 63, 67 }, "the steps play the new chord");
            p.block(s, { off(60) });
            expectEquals(p.part->arpHeldNoteCountForTesting(), 0, "the key's release lets go of the new notes");
            expect(p.chordMemoryQuiet(), "chord memory holds nothing");
            p.blocks(s, 200);
            expect(p.keyDownNotes().empty() && p.part->activeVoiceCountForTesting() == 0, "silent");
        }

        beginTest("the chord switched off plays the keys, on again the chords");
        {
            Player p;
            auto s = arpPart();
            p.block(s, { on(60), on(65) });
            p.block(s, { off(60), off(65) });
            p.blocks(s, 10);
            expect(p.line() == std::vector<int> { 60, 64, 67, 65, 69, 72 }, text(p.line()));
            s.chord.enabled = false;
            p.block(s);
            expect(p.line() == std::vector<int> { 60, 65 }, "off: " + text(p.line()));
            s.chord.enabled = true;
            p.block(s);
            expect(p.line() == std::vector<int> { 60, 64, 67, 65, 69, 72 }, "on: " + text(p.line()));
        }

        beginTest("a custom chord's notes edited");
        {
            Player p;
            auto s = arpPart();
            s.chord.type = chordType::custom1;
            s.chord.custom[0] = { 4, 7, 0, 0, 0 };
            p.block(s, { on(60) });
            p.block(s, { off(60) });
            expect(p.line() == std::vector<int> { 60, 64, 67 }, text(p.line()));
            s.chord.custom[0] = { 3, 7, 10, 0, 0 };
            p.block(s);
            expect(p.line() == std::vector<int> { 60, 63, 67, 70 }, "edited: " + text(p.line()));
            // another custom slot edited changes nothing
            s.chord.custom[1] = { 5, 0, 0, 0, 0 };
            p.block(s);
            expect(p.line() == std::vector<int> { 60, 63, 67, 70 });
        }

        beginTest("a key pressed twice stays twice in the line (D373), a note the keys down hold once");
        {
            Player p;
            auto s = arpPart();
            p.block(s, { on(60) });
            p.block(s, { on(64) });
            p.block(s, { off(64) });
            p.block(s, { on(64) });
            p.block(s, { off(64), off(60) });
            expect(p.line() == std::vector<int> { 60, 64, 67, 68, 71, 68, 71 }, "as played: " + text(p.line()));
            s.chord.type = chordType::minor;
            p.block(s);
            expect(p.line() == std::vector<int> { 60, 63, 67, 64, 71, 64, 71 }, "rebuilt: " + text(p.line()));
            s.chord.type = chordType::major;
            p.block(s);
            expect(p.line() == std::vector<int> { 60, 64, 67, 68, 71, 68, 71 }, "back: " + text(p.line()));
        }

        beginTest("a change mid-step lets the sounding step end by its gate");
        {
            Player p;
            auto s = arpPart(Pattern::up);
            p.block(s, { on(60) });
            p.block(s, { off(60) });
            p.stepsTo(s, 2);
            const auto sounding = p.keyDownNotes();
            expect(sounding.size() == 1, "a step sounds");
            s.chord.type = chordType::major7;
            p.block(s);
            expect(p.keyDownNotes() == sounding, "not cut by the change");
            p.stepsMore(s, 2);
            expect(p.stepNotes.back() == 71 || p.stepNotes[p.stepNotes.size() - 2] == 71, "the new note plays: " + text(p.stepNotes));
        }

        beginTest("the walk goes on from its place");
        {
            for (const auto pattern : { Pattern::up, Pattern::down })
            {
                Player p;
                auto s = arpPart(pattern);
                p.block(s, { on(60) });
                p.block(s, { off(60) });
                p.stepsTo(s, 2);
                const bool up = pattern == Pattern::up;
                expect(p.stepNotes == (up ? std::vector<int> { 60, 64 } : std::vector<int> { 67, 64 }), text(p.stepNotes));
                s.chord.type = chordType::major7;
                p.block(s);
                p.stepsMore(s, 3);
                // Up after E: G, B, C; Down after E: C, B, G
                const std::vector<int> next(p.stepNotes.end() - 3, p.stepNotes.end());
                expect(next == (up ? std::vector<int> { 67, 71, 60 } : std::vector<int> { 60, 71, 67 }), (up ? "Up: " : "Down: ") + text(p.stepNotes));
            }
            // As Played over two keys, on the second key's notes: it stays on the second key's
            Player p;
            auto s = arpPart(Pattern::asPlayed);
            p.block(s, { on(60), on(65) });
            p.block(s, { off(60), off(65) });
            p.stepsTo(s, 4); // 60 64 67 65
            expect(p.stepNotes.back() == 65, text(p.stepNotes));
            s.chord.type = chordType::minor7; // 60 63 67 70 65 68 72 75
            p.block(s);
            p.stepsMore(s, 2);
            const std::vector<int> next(p.stepNotes.end() - 2, p.stepNotes.end());
            expect(next == std::vector<int> { 68, 72 }, "As Played: " + text(p.stepNotes));
        }

        beginTest("the sustain pedal under a Poly arp holds one voice per pitch the steps played (reported in TODO)");
        {
            // Found 0.43.0: the steps' ends are held by the pedal as a key's are, so every pitch the arp has played rings
            // on until the pedal goes up; a pitch played again takes its own voice again, so they do not pile up past
            // one voice per pitch. Pinned here as it is; whether the pedal should hold arp steps is open (TODO.md).
            const auto voicesAfter = [](bool pedal, bool lift)
            {
                Player p;
                auto s = arpPart(Pattern::up, false);
                s.chord.enabled = false;
                s.arp.octaveRange = 2; // six pitches
                if (pedal)
                    p.block(s, { event(Type::sustainPedal, 64, 1.0f) });
                p.block(s, { on(60), on(64), on(67) });
                p.stepsTo(s, 18);
                if (lift)
                {
                    p.block(s, { event(Type::sustainPedal, 64, 0.0f), off(60), off(64), off(67) });
                    p.blocks(s, 200);
                }
                return p.part->activeVoiceCountForTesting();
            };
            const int without = voicesAfter(false, false), with = voicesAfter(true, false), lifted = voicesAfter(true, true);
            logMessage("arp voices after 18 steps: pedal up " + juce::String(without) + ", pedal down " + juce::String(with)
                       + ", pedal and keys lifted " + juce::String(lifted));
            expect(without <= 2);
            expectEquals(with, 6, "one voice per pitch played");
            expectEquals(lifted, 0, "all end when the pedal and keys go up");
        }
    }
};

static V3ArpChordFollowTests v3ArpChordFollowTests;
