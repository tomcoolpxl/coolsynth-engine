#include <juce_core/juce_core.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <memory>
#include <random>
#include <span>
#include <vector>

#include "TestSampleLibrary.h"
#include "diagnostics/AudioThreadAlarm.h"
#include "synth/v3/EngineV3.h"

/*
    A latched arp's line over a sound change (EngineV3::carryArpLineSince): on the program's word its key presses, and
    nothing else, go on in the new sound, when its arp and Hold are on; every other way ends it, and nothing hangs.
*/
namespace
{
    using namespace coolsynth::synth::v3;
    using Wave = VaGenerator::Wave;
    using Type = coolsynth::synth::EngineMidiEventType;
    using Pattern = coolsynth::parameters::ArpPatternChoice;

    constexpr double kRate = 48000.0;
    constexpr int kFade = 480; // killFadeSeconds

    EngineMidiEvent event(Type type, int note = 0, float value = 1.0f, int offset = 0)
    {
        EngineMidiEvent e;
        e.type = type;
        e.sampleOffset = offset;
        e.noteNumber = static_cast<std::uint8_t>(note);
        e.value = value;
        return e;
    }
    EngineMidiEvent on(int note, float velocity = 0.8f) { return event(Type::noteOn, note, velocity); }
    EngineMidiEvent off(int note) { return event(Type::noteOff, note, 0.0f); }
    EngineMidiEvent pedal(bool down) { return event(Type::sustainPedal, 0, down ? 1.0f : 0.0f); }

    /** A sine under a latched arp, 1/16 at 120 BPM. */
    PartSettings arpLayer(float level = 0.4f, bool arp = true, bool latch = true)
    {
        PartSettings s;
        auto& g = s.voice.generators[0];
        g.type = generatorType::va;
        const auto& va = VaGenerator::descriptor();
        for (int i = 0; i < va.usedParams; ++i)
            g.p[static_cast<std::size_t>(i)] = unitsToNormalised(va.params[static_cast<std::size_t>(i)], va.params[static_cast<std::size_t>(i)].def);
        g.p[VaGenerator::shape] = unitsToNormalised(va.params[VaGenerator::shape], static_cast<float>(Wave::sine));
        g.p[VaGenerator::unison] = 0.0f;
        g.level = level;
        Envelope::Parameters amp;
        amp.attack = 0.002f;
        amp.decay = 0.1f;
        amp.sustain = 1.0f;
        amp.release = 0.02f;
        s.voice.envelopes = { amp, amp, amp };
        s.arp.enabled = arp;
        s.arp.pattern = Pattern::asPlayed;
        s.arp.latch = latch;
        return s;
    }

    EngineSettings sound(float level = 0.4f, bool arp = true, bool latch = true)
    {
        EngineSettings s;
        s.parts[0] = arpLayer(level, arp, latch);
        return s;
    }
    EngineSettings twoLayers(float levelA = 0.2f, float levelB = 0.2f)
    {
        auto s = sound(levelA);
        s.parts[1] = arpLayer(levelB);
        return s;
    }

    /** An engine played as the processor plays it: a sound count per load, and the mark, moved by loads that are no pick. */
    struct Player
    {
        std::unique_ptr<EngineV3> engine = std::make_unique<EngineV3>();
        EngineSettings now;
        std::uint32_t count = 0, since = 0;
        bool marks = true; // false: a program that never says a line may cross
        int blockSize;
        coolsynth::synth::EngineTransportInfo transport;
        juce::AudioBuffer<float> buffer;
        std::vector<float> out;
        std::vector<std::pair<std::size_t, int>> steps; // when a voice of the sound played was struck, and its note
        std::array<std::array<bool, Part::maxVoices>, partCount> wasDown {};
        int unitBefore = 0;

        explicit Player(const EngineSettings& first, int block = 64) : now(first), blockSize(block), buffer(2, block)
        {
            engine->prepare(kRate, block, 2);
            engine->setMultiCore(false);
        }

        /** From the start again on the same engine, as a new Player. */
        void again(const EngineSettings& first)
        {
            engine->restart();
            now = first;
            count = since = 0;
            out.clear();
            steps.clear();
            wasDown = {};
            unitBefore = 0;
        }
        /** Another size of block, up to the one prepared. */
        void blocksOf(int samples)
        {
            blockSize = samples;
            buffer.setSize(2, samples);
        }

        /** A sound loaded, whole or into `layer`. */
        void change(EngineSettings next, bool pick = true, int layer = -1)
        {
            ++count;
            if (! pick)
                since = count;
            for (int p = 0; p < partCount; ++p)
                next.parts[static_cast<std::size_t>(p)].soundGeneration =
                    layer < 0 || p == layer ? count : now.parts[static_cast<std::size_t>(p)].soundGeneration;
            now = next;
        }

        void block(const std::vector<EngineMidiEvent>& events = {})
        {
            buffer.clear();
            if (marks)
                engine->carryArpLineSince(since);
            {
                const coolsynth::diag::AudioBlockScope audio;
                engine->render(buffer, events, now, transport);
            }
            if (transport.hostIsPlaying)
                transport.hostPpqAtBlockStart += transport.hostBpm / 60.0 / kRate * blockSize;
            if (std::exchange(unitBefore, engine->currentUnitForTesting()) != engine->currentUnitForTesting())
                wasDown = {};
            for (int p = 0; p < partCount; ++p)
                for (int v = 0; v < Part::maxVoices; ++v)
                {
                    auto& part = engine->partForTesting(p);
                    const bool down = part.voiceForTesting(v).isActive() && part.voiceKeyDownForTesting(v);
                    if (down && ! std::exchange(wasDown[static_cast<std::size_t>(p)][static_cast<std::size_t>(v)], down))
                        steps.emplace_back(out.size(), part.voiceForTesting(v).currentNote());
                    wasDown[static_cast<std::size_t>(p)][static_cast<std::size_t>(v)] = down;
                }
            out.insert(out.end(), buffer.getReadPointer(0), buffer.getReadPointer(0) + blockSize);
        }
        void run(double seconds, const std::vector<EngineMidiEvent>& events = {})
        {
            const auto end = out.size() + static_cast<std::size_t>(std::lround(seconds * kRate));
            block(events);
            while (out.size() < end)
                block();
        }
        /** The keys pressed and let go: a latched line. */
        void latch(std::initializer_list<int> notes)
        {
            std::vector<EngineMidiEvent> down, up;
            for (const int n : notes)
            {
                down.push_back(on(n));
                up.push_back(off(n));
            }
            run(0.05, down);
            run(0.35, up);
        }
        void play(bool playing)
        {
            transport.hostHasTempo = transport.hostHasPpq = true;
            transport.hostIsPlaying = playing;
        }

        [[nodiscard]] double peak(std::size_t from, std::size_t to = SIZE_MAX) const
        {
            double p = 0.0;
            for (std::size_t i = from; i < std::min(to, out.size()); ++i)
                p = std::max(p, std::abs(static_cast<double>(out[i])));
            return p;
        }
        [[nodiscard]] double roughness(std::size_t from, std::size_t to = SIZE_MAX) const
        {
            double worst = 0.0;
            for (std::size_t i = std::max<std::size_t>(from, 2); i < std::min(to, out.size()); ++i)
                worst = std::max(worst, std::abs(static_cast<double>(out[i]) - 2.0 * out[i - 1] + out[i - 2]));
            return worst;
        }
        [[nodiscard]] std::vector<int> notesFrom(std::size_t at, std::size_t most = 6) const
        {
            std::vector<int> notes;
            for (const auto& [when, note] : steps)
                if (when >= at && notes.size() < most)
                    notes.push_back(note);
            return notes;
        }
        [[nodiscard]] int latched(int part = 0) { return engine->partForTesting(part).arpLatchedNoteCountForTesting(); }
        /** Voices of every unit, the played one's and the faded ones'. */
        [[nodiscard]] int voices() const { return engine->activeVoiceCount(); }
        /** Voices of the sound played whose key is down (an arp's: whose gate runs). */
        [[nodiscard]] int held(int part)
        {
            int down = 0;
            auto& layer = engine->partForTesting(part);
            for (int v = 0; v < Part::maxVoices; ++v)
                down += layer.voiceForTesting(v).isActive() && layer.voiceKeyDownForTesting(v) ? 1 : 0;
            return down;
        }
    };

    juce::String list(const std::vector<int>& notes)
    {
        juce::StringArray s;
        for (const int n : notes)
            s.add(juce::String(n));
        return s.joinIntoString(" ");
    }
}

/** The line crosses: what plays, when, and what does not cross. */
class V3ArpCarryTests final : public juce::UnitTest
{
public:
    V3ArpCarryTests() : juce::UnitTest("V3 arp line over a sound change: it goes on", "V3") {}

    void expectNotes(const Player& p, std::size_t at, const std::vector<int>& wanted, const juce::String& what)
    {
        const auto got = p.notesFrom(at, wanted.size());
        expect(got == wanted, what + ": played " + list(got) + ", wanted " + list(wanted));
    }

    void runTest() override
    {
        SampleLibrary::instance().loadNow(0, 0);
        crosses();
        sumOfBoth();
        mapping();
        layers();
        quick();
        host();
        waits();
        library();
        clicks();
        realTime();
    }

    void crosses()
    {
        for (const int size : { 1, 64, 512 })
        {
            beginTest("The line goes on from its first step at once, and the sound before is gone; blocks of " + juce::String(size));
            Player p(sound(), size);
            p.latch({ 48, 55, 60 });
            const auto at = p.out.size();
            p.change(sound(0.3f));
            p.block();
            expect(p.engine->arpLineGoesOn(), "the engine says so");
            expectEquals(static_cast<int>(p.engine->soundCount()), 1);
            p.run(0.02);
            expectEquals(p.engine->earlierSoundsRinging(), 0, "the unit before is idle after its fade");
            p.run(0.8);
            expectNotes(p, at, { 48, 55, 60, 48, 55, 60 }, "from the first step");
            expect(! p.notesFrom(at, 1).empty() && p.steps.size() > 0);
            for (const auto& [when, note] : p.steps)
                if (when >= at)
                {
                    expectLessOrEqual(static_cast<int>(when - at), size, "the first step in the change's own block");
                    break;
                }

            // One of its own keys again starts a new line: nothing of the old one is left in it.
            const auto key = p.out.size();
            p.run(0.05, { on(72) });
            p.run(0.4, { off(72) });
            expectEquals(p.latched(), 1, "a new key replaces the line");
            const auto after = p.notesFrom(key + static_cast<std::size_t>(size), 2);
            expect(! after.empty() && after.back() == 72, "and plays alone: " + list(after));

            // Hold off ends it.
            p.now.parts[0].arp.latch = false;
            p.run(0.3);
            const auto quiet = p.out.size();
            p.run(0.3);
            expectEquals(p.voices(), 0, "Hold off ends the line");
            expectLessThan(p.peak(quiet), 1.0e-4);
        }

        beginTest("Each way to end a line that crossed");
        const std::vector<std::pair<juce::String, std::function<void(Player&)>>> ends {
            { "Stop", [](Player& p) { p.engine->stopWithFade(); } },
            { "panic", [](Player& p) { p.engine->panic(); } },
            { "a restart", [](Player& p) { p.engine->restart(); } },
            { "prepare", [](Player& p) { p.engine->prepare(kRate, p.blockSize, 2); } },
            { "the arp off", [](Player& p) { p.now.parts[0].arp.enabled = false; } },
            { "Hold off", [](Player& p) { p.now.parts[0].arp.latch = false; } },
            { "a sound that is no pick", [](Player& p) { p.change(sound(0.2f), false); } },
            { "a pick without the arp", [](Player& p) { p.change(sound(0.2f, false)); } },
            { "a pick without Hold", [](Player& p) { p.change(sound(0.2f, true, false)); } },
        };
        for (const auto& [way, end] : ends)
        {
            Player p(sound());
            p.latch({ 48, 55 });
            p.change(sound(0.3f));
            p.run(0.4);
            expect(p.latched() == 2 && p.engine->arpLineGoesOn(), way + ": the line crossed first");
            end(p);
            p.run(0.4);
            const auto at = p.out.size();
            p.run(0.4);
            expectEquals(p.voices(), 0, way + ": no voice is left");
            expectLessThan(p.peak(at), 1.0e-4, way + ": silence");
            expect(! p.engine->arpLineGoesOn(), way);
        }

        beginTest("All Notes Off and All Sound Off leave a latched line playing, one that crossed as one just pressed");
        for (const auto type : { Type::allNotesOff, Type::allSoundOff })
            for (const bool crossed : { false, true })
            {
                Player p(sound());
                p.latch({ 48, 55 });
                if (crossed)
                {
                    p.change(sound(0.3f));
                    p.run(0.3);
                }
                p.run(0.4, { event(type) });
                expectEquals(p.latched(), 2);
                expect(! p.engine->arpLineGoesOn(), "but it would not cross another change");
                p.change(sound(0.2f));
                p.run(0.4);
                expectEquals(p.latched() + p.voices(), 0);
            }

        beginTest("Keys still down at the change: the line goes on, their releases end nothing and hang nothing");
        {
            Player p(sound());
            p.run(0.3, { on(48), on(55) });
            const auto at = p.out.size();
            p.change(sound(0.3f));
            p.run(0.2);
            p.run(0.4, { off(48), off(55) });
            expectNotes(p, at, { 48, 55, 48, 55 }, "held keys under Hold are the line");
            p.engine->stopWithFade();
            p.run(0.1);
            expectEquals(p.voices(), 0);
        }
    }

    /** What is heard is the old sound's own fade and a fresh engine given the same keys, nothing more. */
    void sumOfBoth()
    {
        beginTest("The output is the sound before's fade and the new sound as its keys would start it, summed");
        const auto old = sound(0.3f), next = sound(0.25f);
        Player carried(old), faded(old), fresh(next);
        faded.marks = false;
        for (auto* p : { &carried, &faded })
            p->latch({ 48, 55, 60 });
        const auto at = carried.out.size();
        for (auto* p : { &carried, &faded })
        {
            p->change(next);
            p->run(0.6);
        }
        expect(! faded.engine->arpLineGoesOn(), "without the program's word nothing crosses");
        fresh.block({ on(48), on(55), on(60), off(48), off(55), off(60) });
        fresh.run(0.6);
        double worst = 0.0;
        for (std::size_t i = 0; i + at < carried.out.size() && i < fresh.out.size(); ++i)
            worst = std::max(worst, std::abs(static_cast<double>(carried.out[at + i]) - faded.out[at + i] - fresh.out[i]));
        logMessage("  the largest difference " + juce::String(juce::Decibels::gainToDecibels(worst, -240.0), 1) + " dBFS");
        expectLessThan(worst, 1.0e-4);
    }

    void mapping()
    {
        beginTest("The keys go through the new sound's transpose, chord, key and velocity ranges");
        {
            Player p(sound());
            p.now.mix[0].transpose = 12;
            p.latch({ 48, 55 });
            auto next = sound(0.3f);
            next.mix[0].transpose = -5;
            const auto at = p.out.size();
            p.change(next);
            p.run(0.5);
            expectNotes(p, at, { 43, 50, 43 }, "the keys as pressed, transposed anew");
        }
        {
            Player p(sound());
            p.latch({ 48 });
            auto next = sound(0.3f);
            next.parts[0].chord.enabled = true;
            next.parts[0].chord.type = chordType::major;
            const auto at = p.out.size();
            p.change(next);
            p.run(0.6);
            expectNotes(p, at, { 48, 52, 55, 48 }, "the new sound's chord");
        }
        {
            Player p(sound());
            p.latch({ 48, 55, 72 });
            auto next = twoLayers();
            next.partMode = PartMode::split;
            next.mix[0].keyHigh = 59;
            next.mix[1].keyLow = 60;
            p.change(next);
            p.run(0.3);
            expectEquals(p.latched(0), 2, "layer A its side of the split");
            expectEquals(p.latched(1), 1, "layer B its side");
            // and back: both hands' keys are one line again
            p.change(sound(0.35f));
            p.run(0.3);
            expectEquals(p.latched(0), 3, "a split's two lines are one line in a sound of one layer");
        }
        {
            Player p(sound());
            p.latch({ 0 });
            auto next = sound(0.3f);
            next.mix[0].transpose = -12;
            p.change(next);
            p.run(0.3);
            expectEquals(p.latched(), 0, "a key the new sound cannot play is left out");
            expect(! p.engine->arpLineGoesOn());
            expectEquals(p.voices(), 0);
        }
        {
            Player p(sound());
            for (int i = 0; i < 80; ++i)
                p.block({ on(40 + i % 30), off(40 + i % 30) });
            p.run(0.02, { on(40) }); // a new line each time nothing is held: keep one key down to build a long one
            for (int i = 0; i < 80; ++i)
                p.block({ on(41 + i % 30), off(41 + i % 30) });
            p.block({ off(40) });
            const int before = p.latched();
            p.change(sound(0.3f));
            p.run(0.1);
            expectEquals(p.latched(), before, "a full line of 64 crosses whole");
            expectEquals(before, 64);
        }
    }

    void layers()
    {
        beginTest("A sound picked into one layer: that layer's line goes on, the other layer is not touched");
        Player p(twoLayers());
        p.latch({ 48, 55 });
        auto next = p.now;
        next.parts[1] = arpLayer(0.1f);
        const int unit = p.engine->currentUnitForTesting();
        p.change(next, true, 1);
        p.block();
        expectEquals(p.engine->layerChangingForTesting(), 1, "layer B alone changes");
        expect(p.engine->arpLineGoesOn());
        p.run(0.4);
        expectEquals(p.engine->currentUnitForTesting(), unit, "in the same unit");
        expectEquals(p.latched(0), 2);
        expectEquals(p.latched(1), 2, "layer B's line went on in its new sound");

        next.parts[1] = arpLayer(0.15f, true, false);
        p.change(next, true, 1);
        p.run(0.4);
        expectEquals(p.latched(0), 2, "layer A plays on");
        expectEquals(p.latched(1), 0, "a sound without Hold in layer B gets none");

        next.parts[1] = arpLayer(0.12f);
        p.change(next, false, 1);
        p.run(0.4);
        expectEquals(p.latched(1), 0, "nor does one that was not picked");
        p.engine->stopWithFade();
        p.run(0.1);
        expectEquals(p.voices(), 0);
    }

    void quick()
    {
        beginTest("Four and more changes within 10 ms: the last one plays the line, one that is no pick ends it");
        for (const int refused : { -1, 0, 2, 5 })
        {
            Player p(sound(0.4f), 64);
            p.latch({ 48, 55 });
            for (int i = 0; i < 6; ++i)
            {
                p.change(sound(0.3f - 0.02f * static_cast<float>(i)), i != refused);
                p.block();
            }
            const auto at = p.out.size() + 2 * kFade;
            p.run(0.5);
            expectEquals(p.engine->earlierSoundsRinging(), 0);
            expectEquals(p.latched(), refused < 0 ? 2 : 0, "the change refused: " + juce::String(refused));
            if (refused >= 0)
            {
                expectEquals(p.voices(), 0);
                p.run(0.3);
                expectLessThan(p.peak(at + 24000), 1.0e-4);
            }
            p.engine->stopWithFade();
            p.run(0.1);
            expectEquals(p.voices(), 0);
        }

        beginTest("Two loads between two blocks, the first no pick: nothing crosses");
        {
            Player p(sound());
            p.latch({ 48, 55 });
            p.change(sound(0.3f), false);
            p.change(sound(0.25f), true);
            p.run(0.4);
            expectEquals(p.latched(), 0);
            expectEquals(p.voices(), 0);
        }
    }

    void host()
    {
        beginTest("With the host playing the line goes on, on the host's beat");
        Player p(sound());
        p.play(true);
        p.latch({ 48, 55 });
        const auto at = p.out.size();
        const double ppq = p.transport.hostPpqAtBlockStart;
        p.change(sound(0.3f));
        p.run(0.6);
        expectNotes(p, at, { 48, 55, 48 }, "from its first note");
        for (const auto& [when, note] : p.steps)
            if (when >= at)
            {
                const double beat = (ppq + static_cast<double>(when - at) / kRate * 2.0) * 4.0; // in sixteenths
                expectLessThan(std::abs(beat - std::round(beat)), 0.03, "a step on the grid");
            }
        p.play(false);
        p.run(0.2);
        expectEquals(p.voices(), 0, "the host's stop quiets it");
        p.change(sound(0.2f));
        p.run(0.3);
        expectEquals(p.latched(), 0, "and it does not cross after that");
    }

    void waits()
    {
        const auto waiting = [](Player& p)
        {
            p.latch({ 48, 55 });
            p.engine->holdArpLineForTesting(true); // as an instrument still being read
            p.change(sound(0.3f));
            p.run(0.3);
        };
        beginTest("While the new sound's instrument is read in the line waits in silence, then starts from its first step");
        {
            Player p(sound());
            waiting(p);
            expect(p.engine->arpLineWaitingForTesting() && p.engine->arpLineGoesOn());
            expectEquals(p.voices(), 0);
            const auto at = p.out.size();
            p.engine->holdArpLineForTesting(false);
            p.run(0.5);
            expectNotes(p, at, { 48, 55, 48 }, "then");
        }
        beginTest("A pick while it waits: the newest sound gets it");
        {
            Player p(sound());
            waiting(p);
            p.change(sound(0.2f));
            p.run(0.1);
            p.engine->holdArpLineForTesting(false);
            p.run(0.2);
            expectEquals(p.latched(), 2);
        }

        beginTest("What ends a line while it waits");
        const std::vector<std::pair<juce::String, std::function<void(Player&)>>> ends {
            { "Stop", [](Player& p) { p.engine->stopWithFade(); } },
            { "panic", [](Player& p) { p.engine->panic(); } },
            { "prepare", [](Player& p) { p.engine->prepare(kRate, p.blockSize, 2); } },
            { "the arp off", [](Player& p) { p.now.parts[0].arp.enabled = false; p.block(); p.now.parts[0].arp.enabled = true; } },
            { "Hold off", [](Player& p) { p.now.parts[0].arp.latch = false; p.block(); p.now.parts[0].arp.latch = true; } },
            { "All Notes Off", [](Player& p) { p.block({ event(Type::allNotesOff) }); } },
            { "All Sound Off", [](Player& p) { p.block({ event(Type::allSoundOff) }); } },
            { "Reset Controllers", [](Player& p) { p.block({ event(Type::resetControllers) }); } },
            { "the pedal down", [](Player& p) { p.block({ pedal(true) }); p.block({ pedal(false) }); } },
            { "the host's stop", [](Player& p) { p.play(true); p.block(); p.play(false); p.block(); } },
            { "a load that is no pick", [](Player& p) { p.change(sound(0.2f), false); p.block(); } },
            { "20 s", [](Player& p) { p.run(EngineV3::arpLineWaitSeconds + 0.1); } },
        };
        for (const auto& [way, end] : ends)
        {
            Player p(sound());
            waiting(p);
            expect(p.engine->arpLineWaitingForTesting(), way);
            end(p);
            p.run(0.05);
            expect(! p.engine->arpLineWaitingForTesting(), way + " ends it");
            p.engine->holdArpLineForTesting(false);
            p.run(0.3);
            expectEquals(p.latched(), 0, way);
            expectEquals(p.voices(), 0, way);
            expect(! p.engine->arpLineGoesOn(), way);
        }
        {
            Player p(sound());
            waiting(p);
            p.run(0.05, { on(72) });
            p.run(0.05, { off(72) });
            p.engine->holdArpLineForTesting(false);
            p.run(0.3);
            expectEquals(p.latched(), 1, "a key played while it waits is the line");
        }
    }

    void library()
    {
        auto& samples = SampleLibrary::instance();
        const auto sampled = [](int instrument)
        {
            auto s = sound(0.3f);
            const auto& d = SampleGenerator::descriptor();
            auto& g = s.parts[0].voice.generators[0];
            g.type = generatorType::sample;
            for (int i = 0; i < d.usedParams; ++i)
                g.p[static_cast<std::size_t>(i)] = unitsToNormalised(d.params[static_cast<std::size_t>(i)], d.params[static_cast<std::size_t>(i)].def);
            g.p[SampleGenerator::sample] = unitsToNormalised(d.params[SampleGenerator::sample], static_cast<float>(SampleGenerator::firstInstrument + instrument));
            g.p[SampleGenerator::style] = 0.0f;
            return s;
        };
        const int last = InstrumentCatalogue::instance().count() - 1;

        beginTest("A sampled instrument read in for real: the line starts once it is there");
        {
            Player p(sound());
            p.latch({ 48, 55 });
            const auto next = sampled(last);
            p.change(next);
            for (int i = 0; i < 1000 && EngineV3::sampledInstrumentPending(next); ++i)
            {
                p.block();
                juce::Thread::sleep(5);
            }
            expect(! EngineV3::sampledInstrumentPending(next), "the stand-in instrument was read in");
            p.run(0.3);
            expectEquals(p.latched(), 2);
            expect(! p.engine->arpLineWaitingForTesting());
            const auto at = p.out.size();
            p.run(0.3);
            expectGreaterThan(p.peak(at), 0.01, "and is heard");
        }

        beginTest("An instrument that is not installed keeps nothing waiting");
        {
            const auto root = samples.root();
            samples.setRoot(root.getSiblingFile("CoolSynthNoLibraryHere"));
            Player p(sound());
            p.latch({ 48, 55 });
            p.change(sampled(std::max(0, last - 1)));
            for (int i = 0; i < 400 && (p.engine->arpLineWaitingForTesting() || i < 10); ++i)
            {
                p.block();
                juce::Thread::sleep(5);
            }
            expect(! p.engine->arpLineWaitingForTesting(), "it does not wait");
            p.engine->stopWithFade();
            p.run(0.1);
            expectEquals(p.voices(), 0);
            samples.setRoot(root);
            samples.loadNow(0, 0);
        }
    }

    void clicks()
    {
        beginTest("The change is no rougher than the two sounds themselves");
        for (const double moment : { 0.0, 0.011, 0.031, 0.047, 0.0625, 0.09 })
            for (const int size : { 64, 512 })
            {
                Player p(sound(0.4f), size);
                p.latch({ 45, 52 });
                if (moment > 0.0)
                    p.run(moment);
                const auto at = p.out.size();
                const double before = p.roughness(at - 14400, at);
                p.change(sound(0.35f));
                p.run(0.6);
                const double during = p.roughness(at, at + 1440), after = p.roughness(at + 4800);
                expect(during < 1.0e-3 || during < 1.5 * std::max(before, after),
                       "at " + juce::String(moment * 1000.0, 0) + " ms, a block of " + juce::String(size) + ": " + juce::String(during, 5)
                           + " against " + juce::String(before, 5) + " and " + juce::String(after, 5));
            }
    }

    void realTime()
    {
        beginTest("No allocation in the blocks of a change that carries a line, waits and drops one");
        {
            Player p(twoLayers());
            p.latch({ 48, 55, 60 });
            coolsynth::diag::resetAudioAllocations();
            for (int i = 0; i < 12; ++i)
            {
                auto next = i % 3 == 2 ? p.now : twoLayers(0.1f + 0.01f * static_cast<float>(i));
                if (i % 3 == 2)
                    next.parts[1] = arpLayer(0.05f + 0.01f * static_cast<float>(i));
                p.engine->holdArpLineForTesting(i % 4 == 1);
                p.change(next, i % 7 != 6, i % 3 == 2 ? 1 : -1);
                p.run(0.03, i % 5 == 4 ? std::vector<EngineMidiEvent> { on(50), off(50) } : std::vector<EngineMidiEvent> {});
            }
            expectEquals(coolsynth::diag::audioAllocations.count.load(), 0);
        }

        beginTest("The same run twice, on one core and on several, is the same bit for bit");
        {
            std::array<std::vector<float>, 3> runs;
            for (std::size_t r = 0; r < runs.size(); ++r)
            {
                Player p(twoLayers());
                p.engine->setMultiCore(r == 2);
                p.latch({ 48, 55, 60 });
                for (int i = 0; i < 6; ++i)
                {
                    p.change(twoLayers(0.1f + 0.02f * static_cast<float>(i)));
                    p.run(i % 2 == 0 ? 0.004 : 0.2);
                }
                runs[r] = p.out;
            }
            expect(runs[0] == runs[1], "twice the same");
            expect(runs[0] == runs[2], "on several cores the same");
        }
    }
};

static V3ArpCarryTests v3ArpCarryTests;

/** Every reason to end the line at the change itself: after it no voice, no gate, no line. */
class V3ArpCarryRefusalTests final : public juce::UnitTest
{
public:
    V3ArpCarryRefusalTests() : juce::UnitTest("V3 arp line over a sound change: every refusal", "V3") {}

    void runTest() override
    {
        struct Refusal
        {
            juce::String name;
            std::function<void(Player&)> before;    // after the line is latched
            std::vector<EngineMidiEvent> with {};   // in the change's own block
            std::function<void(Player&)> at = {};   // together with the change
            bool pick = true;
            EngineSettings next = sound(0.3f);
        };
        const auto nothing = [](Player&) {};
        auto emptyLayer = sound(0.3f);
        emptyLayer.parts[0].voice.generators[0].type = generatorType::off;
        const std::vector<Refusal> refusals {
            { "no word from the program", [](Player& p) { p.marks = false; p.engine = std::make_unique<EngineV3>();
                                                          p.engine->prepare(kRate, p.blockSize, 2); p.latch({ 48, 55 }); } },
            { "a load that is no pick", nothing, {}, {}, false },
            { "the old arp off", [](Player& p) { p.now.parts[0].arp.enabled = false; p.run(0.1); } },
            { "the old Hold off", [](Player& p) { p.now.parts[0].arp.latch = false; p.run(0.1); } },
            { "an empty line", [](Player& p) { p.engine->stopWithFade(); p.run(0.1); } },
            { "the new arp off", nothing, {}, {}, true, sound(0.3f, false) },
            { "the new Hold off", nothing, {}, {}, true, sound(0.3f, true, false) },
            { "the new layer empty", nothing, {}, {}, true, emptyLayer },
            { "the host stopped before", [](Player& p) { p.play(true); p.run(0.3); p.play(false); p.run(0.1); } },
            { "the host stops in the same block", [](Player& p) { p.play(true); p.run(0.3); }, {}, [](Player& p) { p.play(false); } },
            { "a transport without a beat stopped before", // a MIDI clock's stop: only the tempo stays
              [](Player& p) { p.play(true); p.run(0.3); p.play(false); p.transport.hostHasPpq = false; p.run(0.1); } },
            { "a transport without a beat stops in the same block", [](Player& p) { p.play(true); p.run(0.3); }, {},
              [](Player& p) { p.play(false); p.transport.hostHasPpq = false; } },
            { "Stop's fade running", [](Player& p) { p.engine->stopWithFade(); p.block(); } },
            { "Stop in the same block", nothing, {}, [](Player& p) { p.engine->stopWithFade(); } },
            { "All Sound Off's fade running", [](Player& p) { p.block({ event(Type::allSoundOff) }); } },
            { "All Notes Off before", [](Player& p) { p.run(0.05, { event(Type::allNotesOff) }); } },
            { "All Sound Off before", [](Player& p) { p.run(0.05, { event(Type::allSoundOff) }); } },
            { "Reset Controllers before", [](Player& p) { p.run(0.05, { event(Type::resetControllers) }); } },
            { "All Notes Off in the same block", nothing, { event(Type::allNotesOff) } },
            { "All Sound Off in the same block", nothing, { event(Type::allSoundOff) } },
            { "Reset Controllers in the same block", nothing, { event(Type::resetControllers) } },
            { "the pedal down", [](Player& p) { p.run(0.05, { pedal(true) }); } },
            { "the pedal down in the same block", nothing, { pedal(true) } },
        };
        for (const int size : { 64, 512 })
            for (const auto& r : refusals)
            {
                beginTest(r.name + ", blocks of " + juce::String(size));
                Player p(sound(), size);
                p.latch({ 48, 55 });
                expect(p.latched() == 2 && p.peak(p.out.size() - 9600) > 0.05, "the line plays before");
                r.before(p);
                p.change(r.next, r.pick);
                if (r.at)
                    r.at(p);
                p.block(r.with);
                expect(! p.engine->arpLineGoesOn(), "the engine says none goes on");
                p.run(0.4);
                const auto at = p.out.size();
                p.run(0.4);
                expectEquals(p.latched(), 0, "no line");
                expectEquals(p.voices(), 0, "no voice");
                expectEquals(p.engine->earlierSoundsRinging(), 0);
                expectLessThan(p.peak(at), 1.0e-4, "silence");
            }

        beginTest("After a refusal's cause a new key makes a line that may cross again");
        for (const auto type : { Type::allNotesOff, Type::allSoundOff, Type::resetControllers })
        {
            Player p(sound());
            p.latch({ 48, 55 });
            p.run(0.05, { event(type) });
            p.latch({ 60 });
            const int line = p.latched();
            p.change(sound(0.3f));
            p.run(0.3);
            expectEquals(p.latched(), line);
            expectGreaterThan(line, 0);
        }
        {
            Player p(sound());
            p.play(true);
            p.latch({ 48, 55 });
            p.play(false);
            p.run(0.1);
            p.latch({ 60 });
            p.change(sound(0.3f));
            p.run(0.3);
            expectEquals(p.latched(), 1, "a key after the host's stop");
        }

        beginTest("An engine that keeps one unit (no earlier sounds) carries nothing and plays as before");
        {
            Player p(sound());
            p.engine = std::make_unique<EngineV3>(EngineShape { false, true, false });
            p.engine->prepare(kRate, p.blockSize, 2);
            p.latch({ 48, 55 });
            p.change(sound(0.3f));
            p.run(0.1);
            expect(! p.engine->arpLineWaitingForTesting());
        }
    }
};

static V3ArpCarryRefusalTests v3ArpCarryRefusalTests;

/** A load in the 10 ms in which one layer fades for its own new sound is a sound change like any other: what it
    replaces ends, held keys and arps, and a line crosses only on a pick. */
class V3LoadInLayerFadeTests final : public juce::UnitTest
{
public:
    V3LoadInLayerFadeTests() : juce::UnitTest("V3 a load while a layer fades for its own sound", "V3") {}

    enum class Second { whole, sameLayer, otherLayer };

    void runTest() override
    {
        positions();
        keysBetween();
        nothingChanged();
    }

private:
    static juce::String nameOf(Second second)
    {
        return second == Second::whole ? "the whole sound" : second == Second::sameLayer ? "layer B again" : "layer A";
    }

    static EngineSettings with(float levelA, float levelB, bool arps)
    {
        EngineSettings s;
        s.parts[0] = arpLayer(levelA, arps, arps);
        s.parts[1] = arpLayer(levelB, arps, arps);
        return s;
    }

    /** Layer B loaded, then `samples` later, in blocks of `block`, the second load. */
    void run(Player& p, int block, int samples, Second second, bool pick, bool arps)
    {
        const auto what = nameOf(second) + (pick ? ", a pick" : ", no pick") + (arps ? ", Arp and Hold on" : ", keys held") + ", "
                          + juce::String(samples) + " samples on in blocks of " + juce::String(block);
        p.again(with(0.2f, 0.2f, arps));
        p.blocksOf(64);
        p.run(0.03, { on(48), on(55) });
        p.run(0.1, arps ? std::vector<EngineMidiEvent> { off(48), off(55) } : std::vector<EngineMidiEvent> {});
        const auto before = p.out.size();
        auto next = p.now;
        next.parts[1] = arpLayer(0.1f, arps, arps);
        p.change(next, true, 1);
        p.blocksOf(block);
        for (int at = 0; at < samples; at += block)
            p.block();
        const auto change = p.out.size();
        if (second == Second::whole)
            p.change(with(0.15f, 0.12f, arps), pick);
        else
        {
            const int layer = second == Second::sameLayer ? 1 : 0;
            next.parts[static_cast<std::size_t>(layer)] = arpLayer(0.15f, arps, arps);
            p.change(next, pick, layer);
        }
        p.block();
        p.blocksOf(64);
        p.run(0.02);

        // What plays on: layer A beside a load into layer B, and on a pick the lines.
        const bool keepsA = second == Second::sameLayer;
        const int lineA = arps && (keepsA || pick) ? 2 : 0, lineB = arps && pick ? 2 : 0;
        expectEquals(p.latched(0), lineA, "layer A's line: " + what);
        expectEquals(p.latched(1), lineB, "layer B's line: " + what);
        if (! arps)
        {
            expectEquals(p.held(0), keepsA ? 2 : 0, "layer A's held keys: " + what);
            expectEquals(p.held(1), 0, "layer B's held keys: " + what);
        }
        expectEquals(p.engine->earlierSoundsRinging(), 0, what);
        expectEquals(p.engine->layerChangingForTesting(), -1, what);
        const bool silent = ! keepsA && (! arps || ! pick);
        if (silent)
            expectEquals(p.voices(), 0, "a voice after the fade: " + what);
        const auto after = p.out.size();
        p.run(0.15);
        if (silent)
            expectLessThan(p.peak(after + 6000), 1.0e-4, "a sound after the fade: " + what);

        const double during = p.roughness(before, change + static_cast<std::size_t>(std::max(block, 64) + 2 * kFade));
        const double own = std::max(p.roughness(before - 4800, before), p.roughness(after));
        worst = std::max(worst, during / std::max(own, 1.0e-9));
        expect(during <= 1.0e-3 || during <= 1.5 * own, "a click: " + what + ", " + juce::String(during, 6) + " against " + juce::String(own, 6));

        if (! silent)
        {
            p.engine->stopWithFade();
            p.run(0.02);
            expectEquals(p.voices(), 0, "a voice after Stop: " + what);
            const auto stopped = p.out.size();
            p.run(0.03);
            expectLessThan(p.peak(stopped), 1.0e-4, "a sound after Stop: " + what);
        }
        ++runs;
    }

    void positions()
    {
        struct Case
        {
            Second second;
            bool pick, arps;
        };
        std::vector<Case> cases;
        for (const auto second : { Second::whole, Second::sameLayer, Second::otherLayer })
            for (const bool pick : { true, false })
                for (const bool arps : { true, false })
                    cases.push_back({ second, pick, arps });
        Player p(with(0.2f, 0.2f, true), 512);
        for (const int block : { 1, 64, 512 })
        {
            beginTest("A second load at each place of the 10 ms, blocks of " + juce::String(block));
            worst = 0.0;
            runs = 0;
            // 0: both loads before one block. At blocks of 1 each sample has one of the cases, in turn, so each case
            // meets the whole fade; its first and last sample have them all.
            for (int samples = 0; samples <= kFade; samples += block)
            {
                if (block == 1 && samples > 1 && samples < kFade - 1)
                {
                    const auto& c = cases[static_cast<std::size_t>(samples) % cases.size()];
                    run(p, block, samples, c.second, c.pick, c.arps);
                    continue;
                }
                for (const auto& c : cases)
                    if (samples > 0 || c.second != Second::whole) // two loads at once are the newest alone (quick)
                        run(p, block, samples, c.second, c.pick, c.arps);
            }
            if (block > kFade)
                for (const auto& c : cases)
                    run(p, block, block, c.second, c.pick, c.arps);
            logMessage("  blocks of " + juce::String(block) + ": " + juce::String(runs) + " runs, the roughest change "
                       + juce::String(worst, 2) + " times the sounds' own");
        }
    }

    void keysBetween()
    {
        beginTest("A key pressed between the two loads plays only the layer the second leaves alone");
        for (const auto second : { Second::whole, Second::sameLayer, Second::otherLayer })
        {
            Player p(with(0.2f, 0.2f, false));
            p.run(0.1, { on(48) });
            auto next = p.now;
            next.parts[1] = arpLayer(0.1f, false, false);
            p.change(next, true, 1);
            p.block();
            p.block({ on(60) });
            const int layer = second == Second::sameLayer ? 1 : 0;
            next.parts[static_cast<std::size_t>(layer)] = arpLayer(0.15f, false, false);
            if (second == Second::whole)
                next.parts[1] = arpLayer(0.12f, false, false);
            p.change(next, true, second == Second::whole ? -1 : layer);
            p.run(0.05);
            expectEquals(p.held(0), second == Second::sameLayer ? 2 : 0, "layer A, " + nameOf(second));
            expectEquals(p.held(1), 0, "layer B, " + nameOf(second));
            p.run(0.05, { on(64) });
            expectEquals(p.held(1), 1, "a key after it plays, " + nameOf(second));
            p.run(0.2, { off(48), off(60), off(64) });
            expectEquals(p.voices(), 0, "and all end with their keys, " + nameOf(second));
        }

        beginTest("A key pressed while the newest of many quick loads waits is silent in a newer one");
        {
            Player p(sound(0.4f, false));
            p.run(0.1, { on(48) });
            for (int i = 0; i < 4; ++i)
            {
                p.change(sound(0.3f - 0.02f * static_cast<float>(i), false));
                p.block();
            }
            p.block({ on(60) });
            p.change(sound(0.1f, false));
            p.run(0.05);
            expectEquals(p.voices(), 0);
            p.run(0.05, { on(64) });
            expectEquals(p.held(0), 1);
            p.run(0.2, { off(48), off(60), off(64) });
            expectEquals(p.voices(), 0);
        }
    }

    /** The settings the same, the count new: a sound change as any other. */
    void nothingChanged()
    {
        beginTest("The same sound loaded again ends what plays; on a pick the line goes on from its first note");
        for (const bool pick : { true, false })
            for (const int layer : { -1, 0, 1 })
            {
                const auto what = juce::String(layer < 0 ? "whole" : layer == 0 ? "into layer A" : "into layer B") + (pick ? ", a pick" : ", no pick");
                for (const bool arps : { true, false })
                {
                    Player p(with(0.2f, 0.2f, arps));
                    p.run(0.03, { on(48), on(55) });
                    p.run(0.2, arps ? std::vector<EngineMidiEvent> { off(48), off(55) } : std::vector<EngineMidiEvent> {});
                    const auto at = p.out.size();
                    p.change(p.now, pick, layer);
                    p.run(0.03);
                    for (int part = 0; part < partCount; ++part)
                    {
                        const bool kept = layer >= 0 && part != layer;
                        if (arps)
                            expectEquals(p.latched(part), kept || pick ? 2 : 0, "layer " + juce::String(part) + "'s line, " + what);
                        else
                            expectEquals(p.held(part), kept ? 2 : 0, "layer " + juce::String(part) + "'s keys, " + what);
                    }
                    if (layer < 0 && arps && pick)
                    {
                        const auto notes = p.notesFrom(at, 1);
                        expect(notes == std::vector<int> { 48 }, "from its first note: " + list(notes));
                    }
                    if (layer < 0 && ! (arps && pick))
                        expectEquals(p.voices(), 0, what);
                    p.engine->stopWithFade();
                    p.run(0.05);
                    expectEquals(p.voices(), 0, "after Stop, " + what);
                }
            }

        beginTest("A whole sound loaded that changes one layer's settings alone ends both layers");
        {
            Player p(with(0.2f, 0.2f, false));
            p.run(0.1, { on(48) });
            p.change(with(0.2f, 0.1f, false), false);
            p.run(0.03);
            expectEquals(p.voices(), 0);
        }

        beginTest("The same count changes nothing: a setting moved is no load");
        {
            Player p(with(0.2f, 0.2f, true));
            p.latch({ 48, 55 });
            const int unit = p.engine->currentUnitForTesting();
            p.now.parts[1].voice.generators[0].level = 0.1f;
            p.run(0.1);
            expectEquals(p.engine->currentUnitForTesting(), unit);
            expectEquals(p.latched(0) + p.latched(1), 4);
        }
    }

    double worst = 0.0;
    int runs = 0;
};

static V3LoadInLayerFadeTests v3LoadInLayerFadeTests;

/** Anything in any order: every voice held has a reason, a load that is no pick ends everything, Stop is silence. */
class V3ArpCarryRandomTests final : public juce::UnitTest
{
public:
    V3ArpCarryRandomTests() : juce::UnitTest("V3 arp line over a sound change: random play, nothing hangs", "V3") {}

    void runTest() override
    {
        beginTest("Seeded random runs");
        int crossed = 0, refused = 0, insideFade = 0;
        bool shortly = false; // the next load comes a block after this one
        for (int seed = 1; seed <= 60; ++seed)
        {
            std::mt19937 random(static_cast<unsigned>(seed));
            const auto pick = [&](int n) { return static_cast<int>(random() % static_cast<unsigned>(n)); };
            const auto randomSound = [&]
            {
                auto s = sound(0.05f + 0.01f * static_cast<float>(pick(20)), pick(6) != 0, pick(6) != 0);
                if (pick(3) == 0)
                    s.parts[1] = arpLayer(0.05f + 0.01f * static_cast<float>(pick(20)), pick(6) != 0, pick(6) != 0);
                s.partMode = static_cast<PartMode>(pick(3));
                if (s.partMode == PartMode::split)
                {
                    s.mix[0].keyHigh = 59;
                    s.mix[1].keyLow = 60;
                }
                s.mix[0].transpose = pick(25) - 12;
                s.parts[0].chord.enabled = pick(4) == 0;
                s.parts[0].chord.type = pick(6);
                return s;
            };
            const std::array<int, 4> sizes { 32, 64, 256, 512 };
            Player p(randomSound(), sizes[static_cast<std::size_t>(pick(4))]);
            std::array<bool, 128> held {};
            bool pedalDown = false, keysSinceChange = true;
            juce::String story;

            for (int step = 0; step < 120; ++step)
            {
                std::vector<EngineMidiEvent> events;
                bool changed = false;
                switch (std::exchange(shortly, false) ? 5 : pick(12))
                {
                    case 0: case 1: case 2: case 3:
                    {
                        const int note = 40 + pick(40);
                        if (! held[static_cast<std::size_t>(note)])
                        {
                            events.push_back(on(note, 0.1f + 0.9f * static_cast<float>(pick(100)) / 100.0f));
                            keysSinceChange = true;
                        }
                        else
                            events.push_back(off(note));
                        held[static_cast<std::size_t>(note)] = ! held[static_cast<std::size_t>(note)];
                        break;
                    }
                    case 4:
                        for (int n = 0; n < 128; ++n)
                            if (std::exchange(held[static_cast<std::size_t>(n)], false))
                                events.push_back(off(n));
                        break;
                    case 5: case 6: case 7:
                    {
                        const bool fading = p.engine->layerChangingForTesting() >= 0;
                        const bool picked = pick(fading ? 2 : 4) != 0;
                        if (picked && pick(4) == 0 && ! layerEmpty(p.now.parts[1]))
                        {
                            // into one layer, now and then the same sound; often another load right behind it
                            auto next = p.now;
                            const int layer = pick(2);
                            if (pick(4) != 0)
                                next.parts[static_cast<std::size_t>(layer)] = arpLayer(0.05f + 0.01f * static_cast<float>(pick(20)), pick(6) != 0, pick(6) != 0);
                            p.change(next, true, layer);
                            shortly = pick(4) != 0;
                        }
                        else
                        {
                            p.change(randomSound(), picked);
                            changed = ! picked;
                            insideFade += changed && fading ? 1 : 0;
                        }
                        story << (picked ? "P" : "N");
                        break;
                    }
                    case 8:
                        pedalDown = ! pedalDown;
                        events.push_back(pedal(pedalDown));
                        break;
                    case 9:
                        p.play(! p.transport.hostIsPlaying);
                        break;
                    case 10:
                        if (pick(3) == 0)
                            events.push_back(event(std::array { Type::allNotesOff, Type::allSoundOff, Type::resetControllers }[static_cast<std::size_t>(pick(3))]));
                        break;
                    default:
                        p.engine->holdArpLineForTesting(pick(4) == 0);
                        break;
                }
                if (changed)
                    keysSinceChange = false;
                const int latchedBefore = p.latched(0) + p.latched(1);
                const auto countBefore = p.engine->soundCount();
                for (int b = shortly ? 1 : 1 + pick(24); b > 0; --b)
                {
                    p.block(events);
                    events.clear();
                    reasons(p, held, pedalDown, "seed " + juce::String(seed) + " step " + juce::String(step) + " " + story);
                }
                if (p.engine->soundCount() != countBefore && latchedBefore > 0)
                    ++(p.engine->arpLineGoesOn() ? crossed : refused);
                // A load that was no pick, and no key since: its 10 ms fade over, nothing plays.
                if (! keysSinceChange)
                {
                    p.run(0.03);
                    expect(p.voices() == 0 && p.latched(0) + p.latched(1) == 0,
                           "seed " + juce::String(seed) + " step " + juce::String(step) + ": something crossed a load that is no pick, " + story);
                }
            }
            p.engine->stopWithFade();
            p.run(0.1);
            const auto at = p.out.size();
            p.run(1.0);
            expectEquals(p.voices(), 0, "seed " + juce::String(seed) + ": a voice after Stop");
            expectLessThan(p.peak(at), 1.0e-4, "seed " + juce::String(seed) + ": a sound after Stop");
        }
        logMessage("  over sound changes with a line latched: " + juce::String(crossed) + " went on, " + juce::String(refused) + " ended");
        expectGreaterThan(crossed, 50, "the runs reach the carry");
        expectGreaterThan(refused, 50, "and the refusals");
        logMessage("  loads that are no pick while a layer faded for its own: " + juce::String(insideFade));
        expectGreaterThan(insideFade, 20, "and loads in a layer's fade");
    }

    /** Every voice struck and not let go has a key down, the pedal, or an arp whose gate runs or line is held. */
    void reasons(Player& p, const std::array<bool, 128>& held, bool pedalDown, const juce::String& where)
    {
        const bool key = std::any_of(held.begin(), held.end(), [](bool h) { return h; });
        for (int part = 0; part < partCount; ++part)
        {
            auto& layer = p.engine->partForTesting(part);
            for (int v = 0; v < Part::maxVoices; ++v)
                if (layer.voiceForTesting(v).isActive() && layer.voiceKeyDownForTesting(v) && ! key && ! pedalDown
                    && layer.arpRingingNoteCountForTesting() == 0)
                    expect(false, where + ": a voice on note " + juce::String(layer.voiceForTesting(v).currentNote()) + " is held by nothing");
        }
    }
};

static V3ArpCarryRandomTests v3ArpCarryRandomTests;

/** An audition's notes under a latched arp (CoolSynth's D719): played while they last, never in the line. */
class V3ArpAuditionTests final : public juce::UnitTest
{
public:
    V3ArpAuditionTests() : juce::UnitTest("V3 arp and an audition's notes: played, never latched", "V3") {}

    static EngineMidiEvent phraseOn(int note, float velocity = 0.8f)
    {
        auto e = on(note, velocity);
        e.audition = true;
        return e;
    }
    /** The notes of the line, or of what the steps play now. */
    static std::vector<int> playing(Player& p, int part = 0)
    {
        const auto view = p.engine->partForTesting(part).arpViewForTesting();
        return { view.notes.begin(), view.notes.begin() + view.noteCount };
    }
    /** `seconds` of a phrase of two notes, then a block with its releases. */
    static void phrase(Player& p, double seconds, std::vector<EngineMidiEvent> with = {})
    {
        p.transport.auditionPlays = true;
        with.push_back(phraseOn(72));
        with.push_back(phraseOn(79));
        p.run(seconds, with);
    }
    static void phraseEnds(Player& p)
    {
        p.block({ off(72), off(79) });
        p.transport.auditionPlays = false;
    }

    void expectPlaying(Player& p, const std::vector<int>& wanted, const juce::String& what)
    {
        const auto got = playing(p);
        expect(got == wanted, what + ": " + list(got) + ", wanted " + list(wanted));
    }
    void expectSilent(Player& p, const juce::String& what)
    {
        p.run(0.4);
        const auto at = p.out.size();
        p.run(0.3);
        expectEquals(p.voices(), 0, what + ": no voice");
        expectLessThan(p.peak(at), 1.0e-4, what + ": silence");
    }

    void runTest() override
    {
        for (const int size : { 32, 64, 512 })
            for (const bool plays : { false, true })
            {
                const auto where = juce::String(plays ? ", the host playing" : "") + ", blocks of " + juce::String(size);
                beginTest("With no line it plays and ends" + where);
                {
                    Player p(sound(), size);
                    p.play(plays);
                    p.run(0.05);
                    phrase(p, 0.6);
                    expectEquals(p.latched(), 0);
                    expectPlaying(p, { 72, 79 }, "the phrase");
                    expect(p.notesFrom(0, 3) == std::vector<int> { 72, 79, 72 }, "through the arp: " + list(p.notesFrom(0, 3)));
                    phraseEnds(p);
                    expectSilent(p, "after it");
                    expectEquals(p.latched(), 0);
                }
                beginTest("A line waits under it, keeps its keys and goes on from its first note" + where);
                {
                    Player p(sound(), size);
                    p.play(plays);
                    p.latch({ 48, 55, 60 });
                    const auto from = p.out.size();
                    phrase(p, 0.6);
                    expectEquals(p.latched(), 3, "during it");
                    for (const int n : p.notesFrom(from + static_cast<std::size_t>(size), 20))
                        expect(n == 72 || n == 79, "the phrase alone is heard, not " + juce::String(n));
                    phraseEnds(p);
                    const auto at = p.out.size();
                    p.run(0.9);
                    expectEquals(p.latched(), 3, "after it");
                    expect(p.notesFrom(at, 6) == std::vector<int> { 48, 55, 60, 48, 55, 60 }, "the line: " + list(p.notesFrom(at, 6)));
                }
            }

        beginTest("A key pressed under it starts a new line at once; the rest of the phrase is not heard and not kept");
        for (const bool line : { false, true })
        {
            Player p(sound());
            if (line)
                p.latch({ 48, 55 });
            phrase(p, 0.3);
            p.run(0.2, { on(40) });
            expectEquals(p.latched(), 1);
            expectPlaying(p, { 40 }, "the key");
            const auto at = p.out.size();
            p.run(0.3, { phraseOn(76), off(40) });
            p.run(0.1, { off(76) });
            for (const int n : p.notesFrom(at, 20))
                expectEquals(n, 40, "the key alone");
            phraseEnds(p);
            p.run(0.3);
            expectPlaying(p, { 40 }, "after it");
            p.run(0.2, { on(41), off(41) });
            expectPlaying(p, { 41 }, "the next key starts a line of its own");
        }

        beginTest("A key held before it: its line waits, the key let go under it ends nothing");
        {
            Player p(sound());
            p.run(0.2, { on(48) });
            phrase(p, 0.3);
            expectPlaying(p, { 72, 79 }, "the phrase");
            p.run(0.1, { off(48) });
            phraseEnds(p);
            p.run(0.2);
            expectPlaying(p, { 48 }, "the line after it");
        }

        beginTest("The same note as a key of the line, pressed or in the phrase: neither takes the other's");
        {
            Player p(sound());
            p.latch({ 72 });
            phrase(p, 0.3);
            phraseEnds(p);
            p.run(0.1);
            expectPlaying(p, { 72 }, "the line's own 72");
            p.run(0.1, { on(72) }); // held under the phrase
            phrase(p, 0.3);
            expectPlaying(p, { 72, 79 }, "the phrase has both its notes");
            phraseEnds(p);
            p.run(0.1);
            expectPlaying(p, { 72 }, "after it");
            expectEquals(p.latched(), 1);
        }

        beginTest("Hold switched on under it keeps none of it; the player's held key becomes the line");
        for (const bool key : { false, true })
        {
            Player p(sound(0.4f, true, false));
            if (key)
                p.run(0.1, { on(48) });
            phrase(p, 0.3);
            p.now.parts[0].arp.latch = true;
            p.run(0.3);
            expectEquals(p.latched(), key ? 1 : 0);
            expectPlaying(p, { 72, 79 }, "the phrase goes on");
            phraseEnds(p);
            p.run(0.1, { off(48) });
            if (key)
                expectPlaying(p, { 48 }, "the line");
            else
                expectSilent(p, "nothing of it");
        }

        beginTest("The arp switched on, with Hold, over its held notes keeps none of them");
        {
            Player p(sound(0.4f, false, false));
            phrase(p, 0.3);
            p.now.parts[0].arp.enabled = p.now.parts[0].arp.latch = true;
            p.run(0.3);
            expectEquals(p.latched(), 0);
            expectPlaying(p, { 72, 79 }, "the arp plays them");
            phraseEnds(p);
            expectSilent(p, "nothing of it");
        }

        beginTest("The chord changed under it: the line is built again without it, and it without the line");
        {
            Player p(sound());
            p.latch({ 48 });
            phrase(p, 0.3);
            p.now.parts[0].chord.enabled = true;
            p.now.parts[0].chord.type = chordType::fifth;
            p.run(0.3);
            expectEquals(p.latched(), 3);
            expectPlaying(p, { 72, 84, 79, 86, 91 }, "the phrase's chords, 79 last struck by its second note");
            phraseEnds(p);
            p.run(0.1);
            expectPlaying(p, { 48, 55, 60 }, "the line's chord");
        }

        beginTest("A strummed chord's later notes are the phrase's too");
        {
            Player p(sound());
            p.now.parts[0].chord.enabled = true;
            p.now.parts[0].chord.type = chordType::major;
            p.now.parts[0].chord.strumMs = 30.0f;
            p.run(0.05);
            phrase(p, 0.4);
            expectEquals(p.latched(), 0);
            phraseEnds(p);
            expectSilent(p, "after it");
        }

        beginTest("A sound picked under it: the player's keys cross, none of the phrase's");
        for (const bool line : { false, true })
        {
            Player p(sound());
            if (line)
                p.latch({ 48, 55 });
            phrase(p, 0.3);
            p.change(sound(0.3f));
            p.transport.auditionPlays = false;
            p.run(0.3);
            expect(p.engine->arpLineGoesOn() == line);
            if (line)
                expectPlaying(p, { 48, 55 }, "the line");
            else
                expectSilent(p, "nothing");
        }

        beginTest("After the host's stop it plays, and the stopped line stays quiet after it");
        {
            Player p(sound());
            p.play(true);
            p.latch({ 48, 55 });
            p.play(false);
            p.run(0.2);
            const auto at = p.out.size();
            phrase(p, 0.4);
            const auto notes = p.notesFrom(at, 20);
            expect(! notes.empty() && std::all_of(notes.begin(), notes.end(), [](int n) { return n == 72 || n == 79; }), "it plays: " + list(notes));
            phraseEnds(p);
            expectSilent(p, "the line, stopped by the host");
            p.run(0.2, { on(50) });
            expectPlaying(p, { 50 }, "a key starts the arp again");
        }

        beginTest("Without Hold, and without the arp, an audition's notes play bit for bit as keys");
        for (const bool arp : { false, true })
        {
            Player marked(sound(0.4f, arp, false)), plain(sound(0.4f, arp, false));
            marked.run(0.1, { on(48) });
            plain.run(0.1, { on(48) });
            phrase(marked, 0.5);
            plain.run(0.5, { on(72), on(79) });
            phraseEnds(marked);
            plain.block({ off(72), off(79) });
            marked.run(0.3);
            plain.run(0.3);
            expect(marked.out == plain.out);
        }

        random();
    }

    /** Keys, phrases, Hold, chords and picks in any order: the line is the player's presses and nothing else. */
    void random()
    {
        beginTest("Seeded random runs: the line is always the player's own keys, and nothing hangs");
        int phrases = 0, takenOver = 0;
        for (int seed = 1; seed <= 60; ++seed)
        {
            std::mt19937 random(static_cast<unsigned>(seed));
            const auto pick = [&](int n) { return static_cast<int>(random() % static_cast<unsigned>(n)); };
            const std::array<int, 4> sizes { 32, 64, 256, 512 };
            Player p(sound(), sizes[static_cast<std::size_t>(pick(4))]);
            std::vector<int> line, down, sounding; // the presses of the line; the player's keys down; the phrase's
            for (int step = 0; step < 150; ++step)
            {
                std::vector<EngineMidiEvent> events;
                switch (pick(8))
                {
                    case 0: case 1: case 2:
                    {
                        const int note = 40 + pick(12);
                        if (const auto it = std::find(down.begin(), down.end(), note); it != down.end())
                        {
                            events.push_back(off(note));
                            down.erase(it);
                            std::erase(sounding, note);
                            break;
                        }
                        takenOver += p.transport.auditionPlays ? 1 : 0;
                        if (down.empty())
                            line.clear();
                        events.push_back(on(note));
                        down.push_back(note);
                        line.push_back(note);
                        break;
                    }
                    case 3: case 4: // the phrase starts, or strikes and ends notes, now and then on the player's
                        p.transport.auditionPlays = true;
                        ++phrases;
                        if (const int note = 46 + pick(12); std::find(sounding.begin(), sounding.end(), note) == sounding.end()
                                                             && std::find(down.begin(), down.end(), note) == down.end())
                        {
                            events.push_back(phraseOn(note));
                            sounding.push_back(note);
                        }
                        break;
                    case 5:
                        for (const int note : sounding) // one the player pressed since is let go with it: one key to the synth
                        {
                            events.push_back(off(note));
                            std::erase(down, note);
                        }
                        sounding.clear();
                        p.block(events);
                        events.clear();
                        p.transport.auditionPlays = false;
                        break;
                    case 6:
                        p.change(sound(0.1f + 0.05f * static_cast<float>(pick(6))));
                        down.clear();
                        sounding.clear();
                        p.transport.auditionPlays = false;
                        p.run(0.03);
                        break;
                    default:
                        break;
                }
                p.block(events);
                for (int b = pick(12); b > 0; --b)
                    p.block();
                const auto where = "seed " + juce::String(seed) + " step " + juce::String(step);
                expectEquals(p.latched(), static_cast<int>(line.size()), where);
                if (! p.transport.auditionPlays && ! line.empty())
                    expect(playing(p) == line, where + ": " + list(playing(p)) + ", wanted " + list(line));
            }
            std::vector<EngineMidiEvent> up;
            for (const auto& notes : { down, sounding })
                for (const int n : notes)
                    up.push_back(off(n));
            p.block(up);
            p.transport.auditionPlays = false;
            p.now.parts[0].arp.latch = false;
            expectSilent(p, "seed " + juce::String(seed) + ", Hold off");
        }
        logMessage("  notes of phrases " + juce::String(phrases) + ", keys pressed under one " + juce::String(takenOver));
        expectGreaterThan(phrases, 1000);
        expectGreaterThan(takenOver, 200);
    }
};

static V3ArpAuditionTests v3ArpAuditionTests;
