// A host's per-note modulation (CoolSynth 0.30.0, synth/v3/HostModulation.h): the voices a host note started add its
// offsets as one more Matrix row would; with none the sound is the same bit for bit, and when the host's offset goes
// the sound comes back exactly.

#include <juce_core/juce_core.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <span>
#include <vector>

#include "synth/v3/EngineV3.h"
#include "synth/v3/HostModulation.h"

namespace
{
    using namespace coolsynth::synth::v3;
    using Type = coolsynth::synth::EngineMidiEventType;
    namespace dest = modDestination;

    constexpr double kRate = 48000.0;
    constexpr int kBlock = 256;

    float vaNorm(int param, float units)
    {
        return unitsToNormalised(VaGenerator::descriptor().params[static_cast<std::size_t>(param)], units);
    }

    /** One saw through no filter, held: what a level offset does is all there is to hear. */
    PartSettings plainPart()
    {
        PartSettings s;
        auto& g = s.voice.generators[0];
        g.type = generatorType::va;
        g.p[VaGenerator::shape] = vaNorm(VaGenerator::shape, static_cast<float>(VaGenerator::Wave::saw));
        g.p[VaGenerator::pulseWidth] = vaNorm(VaGenerator::pulseWidth, 0.5f);
        g.p[VaGenerator::unison] = 0.0f;
        g.p[VaGenerator::mix] = vaNorm(VaGenerator::mix, 0.67f);
        g.level = 0.8f;
        Envelope::Parameters held;
        held.attack = 0.002f;
        held.decay = 0.1f;
        held.sustain = 1.0f;
        held.release = 0.01f;
        s.voice.envelopes = { held, held, held };
        return s;
    }

    coolsynth::synth::EngineMidiEvent note(Type type, int key, std::uint32_t hostNote = 0, int offset = 0)
    {
        coolsynth::synth::EngineMidiEvent e;
        e.type = type;
        e.sampleOffset = offset;
        e.noteNumber = static_cast<std::uint8_t>(key);
        e.value = type == Type::noteOn ? 1.0f : 0.0f;
        e.hostNote = hostNote;
        return e;
    }

    struct Rendered
    {
        std::vector<float> left, right;
    };

    /** Renders `blocks` blocks; `before(b)` runs before block b and returns that block's events. */
    template <typename Before>
    Rendered render(Part& part, const PartSettings& settings, int blocks, Before&& before)
    {
        Rendered out { std::vector<float>(static_cast<std::size_t>(blocks * kBlock)), std::vector<float>(static_cast<std::size_t>(blocks * kBlock)) };
        for (int b = 0; b < blocks; ++b)
        {
            const std::vector<coolsynth::synth::EngineMidiEvent> events = before(b);
            part.render(out.left.data() + b * kBlock, out.right.data() + b * kBlock, kBlock,
                        std::span<const coolsynth::synth::EngineMidiEvent>(events), settings, {});
        }
        return out;
    }

    std::unique_ptr<Part> makePart(const HostModulation* table)
    {
        auto part = std::make_unique<Part>();
        part->prepare(kRate, 512, 1);
        part->setHostModulation(table, 0);
        return part;
    }

    float largestDifference(const Rendered& a, const Rendered& b, std::size_t from = 0)
    {
        float worst = 0.0f;
        for (std::size_t i = from; i < a.left.size(); ++i)
            worst = std::max({ worst, std::abs(a.left[i] - b.left[i]), std::abs(a.right[i] - b.right[i]) });
        return worst;
    }

    float peak(const Rendered& r, std::size_t from, std::size_t to)
    {
        float most = 0.0f;
        for (std::size_t i = from; i < std::min(to, r.left.size()); ++i)
            most = std::max(most, std::abs(r.left[i]));
        return most;
    }

    /** A handle at `place`, as the plugin gives one: the place and a count of its uses. */
    std::uint32_t handleAt(HostModulation& table, int place, std::uint32_t use = 1)
    {
        const auto handle = static_cast<std::uint32_t>(place) + static_cast<std::uint32_t>(hostNoteCapacity) * use;
        auto& n = table.notes[static_cast<std::size_t>(place)];
        n.handle = handle;
        for (auto& l : n.layers)
            l.clear();
        return handle;
    }
}

class V3HostModulationTests final : public juce::UnitTest
{
public:
    V3HostModulationTests() : juce::UnitTest("V3 host modulation", "V3") {}

    void runTest() override
    {
        const auto settings = plainPart();
        const auto chord = [](std::uint32_t handle)
        {
            return [handle](int b) -> std::vector<coolsynth::synth::EngineMidiEvent>
            {
                if (b == 0)
                    return { note(Type::noteOn, 48, handle), note(Type::noteOn, 55), note(Type::noteOn, 60, handle) };
                if (b == 40)
                    return { note(Type::noteOff, 48), note(Type::noteOff, 55), note(Type::noteOff, 60) };
                return {};
            };
        };

        beginTest("with no host modulation, or a table with nothing in it, the sound is the same bit for bit");
        {
            auto none = makePart(nullptr);
            auto table = std::make_unique<HostModulation>();
            const auto handle = handleAt(*table, 3);
            auto empty = makePart(table.get());
            const auto a = render(*none, settings, 60, chord(0));
            const auto b = render(*empty, settings, 60, chord(handle));
            expectEquals(largestDifference(a, b), 0.0f, "nothing set: nothing changes");
            expectGreaterThan(peak(a, 0, a.left.size()), 0.01f, "it plays");
        }

        beginTest("a per-note offset moves only the voices of its note");
        {
            auto table = std::make_unique<HostModulation>();
            const auto handle = handleAt(*table, 5);
            table->notes[5].layers[0].set(dest::generator(0, dest::generatorField::level), -0.6f);
            auto modulated = makePart(table.get());
            auto plain = makePart(nullptr);
            // one key alone: the note's own voice is quieter
            const auto single = [](std::uint32_t h)
            {
                return [h](int b) -> std::vector<coolsynth::synth::EngineMidiEvent>
                {
                    if (b == 0)
                        return { note(Type::noteOn, 57, h) };
                    return {};
                };
            };
            const auto a = render(*plain, settings, 20, single(0));
            const auto b = render(*modulated, settings, 20, single(handle));
            expectLessThan(peak(b, 2000, 5000), 0.6f * peak(a, 2000, 5000), "its level came down");
            // another note's voice, struck with no handle beside it, is untouched
            auto other = makePart(table.get());
            const auto c = render(*other, settings, 20, single(0));
            expectEquals(largestDifference(a, c), 0.0f, "a note without the handle plays as before");
            // and on layer B the offset is not there
            auto layerB = std::make_unique<Part>();
            layerB->prepare(kRate, 512, 1);
            layerB->setHostModulation(table.get(), 1);
            const auto d = render(*layerB, settings, 20, single(handle));
            expectEquals(largestDifference(a, d), 0.0f, "layer A's offset is not layer B's");
        }

        beginTest("a host's offset sums with the Matrix's own rows");
        {
            auto withRow = settings;
            withRow.voice.matrix.add({ ModSource::velocity, dest::generator(0, dest::generatorField::level), -0.25f });
            auto wholeRow = settings;
            wholeRow.voice.matrix.add({ ModSource::velocity, dest::generator(0, dest::generatorField::level), -0.5f });
            auto table = std::make_unique<HostModulation>();
            const auto handle = handleAt(*table, 9);
            table->notes[9].layers[0].set(dest::generator(0, dest::generatorField::level), -0.25f);
            auto summed = makePart(table.get());
            auto whole = makePart(nullptr);
            const auto single = [](std::uint32_t h)
            {
                return [h](int b) -> std::vector<coolsynth::synth::EngineMidiEvent>
                {
                    return b == 0 ? std::vector<coolsynth::synth::EngineMidiEvent> { note(Type::noteOn, 52, h) }
                                  : std::vector<coolsynth::synth::EngineMidiEvent> {};
                };
            };
            const auto a = render(*whole, wholeRow, 20, single(0));
            const auto b = render(*summed, withRow, 20, single(handle));
            expectLessThan(largestDifference(a, b), 1.0e-6f, "a row of -0.25 and the host's -0.25 are a row of -0.5");
        }

        beginTest("when the host's offset goes, the sound comes back exactly");
        {
            auto table = std::make_unique<HostModulation>();
            const auto handle = handleAt(*table, 2);
            const int levelDestination = dest::generator(0, dest::generatorField::level);
            table->notes[2].layers[0].set(levelDestination, -0.5f);
            auto modulated = makePart(table.get());
            auto plain = makePart(nullptr);
            const auto a = render(*plain, settings, 60, [](int b) -> std::vector<coolsynth::synth::EngineMidiEvent>
            {
                return b == 0 ? std::vector<coolsynth::synth::EngineMidiEvent> { note(Type::noteOn, 50) } : std::vector<coolsynth::synth::EngineMidiEvent> {};
            });
            const auto b = render(*modulated, settings, 60, [&](int b) -> std::vector<coolsynth::synth::EngineMidiEvent>
            {
                if (b == 20)
                    table->notes[2].layers[0].set(levelDestination, 0.0f); // the host sends 0
                return b == 0 ? std::vector<coolsynth::synth::EngineMidiEvent> { note(Type::noteOn, 50, handle) } : std::vector<coolsynth::synth::EngineMidiEvent> {};
            });
            expectGreaterThan(largestDifference(a, b), 0.01f, "it moved while set");
            // 10 ms to glide back, then the slot's own 10 ms: from block 30 on, the same
            expectEquals(largestDifference(a, b, static_cast<std::size_t>(30 * kBlock)), 0.0f, "back to the sound itself, bit for bit");
        }

        beginTest("a note's place given to another, its voices drop the offset");
        {
            auto table = std::make_unique<HostModulation>();
            const auto handle = handleAt(*table, 4);
            table->notes[4].layers[0].set(dest::generator(0, dest::generatorField::level), -0.5f);
            auto modulated = makePart(table.get());
            auto plain = makePart(nullptr);
            const auto a = render(*plain, settings, 60, [](int b) -> std::vector<coolsynth::synth::EngineMidiEvent>
            {
                return b == 0 ? std::vector<coolsynth::synth::EngineMidiEvent> { note(Type::noteOn, 62) } : std::vector<coolsynth::synth::EngineMidiEvent> {};
            });
            const auto b = render(*modulated, settings, 60, [&](int b) -> std::vector<coolsynth::synth::EngineMidiEvent>
            {
                if (b == 20)
                    (void) handleAt(*table, 4, 2); // the plugin ended the note and gave its place to a new one
                return b == 0 ? std::vector<coolsynth::synth::EngineMidiEvent> { note(Type::noteOn, 62, handle) } : std::vector<coolsynth::synth::EngineMidiEvent> {};
            });
            expectEquals(largestDifference(a, b, static_cast<std::size_t>(30 * kBlock)), 0.0f, "the old handle reads nothing");
        }

        beginTest("the voices tell which host notes they hold, until they end");
        {
            auto table = std::make_unique<HostModulation>();
            const auto handle = handleAt(*table, 7);
            auto part = makePart(table.get());
            auto ringing = settings; // a release of 0.3 s, so the voice is still in it a block after the key
            for (auto& e : ringing.voice.envelopes)
                e.release = 0.3f;
            const auto holds = [&]
            {
                bool held = false;
                part->markHostNotes([&](std::uint32_t h) { held = held || h == handle; });
                return held;
            };
            (void) render(*part, ringing, 4, [&](int b) -> std::vector<coolsynth::synth::EngineMidiEvent>
            {
                return b == 0 ? std::vector<coolsynth::synth::EngineMidiEvent> { note(Type::noteOn, 64, handle) } : std::vector<coolsynth::synth::EngineMidiEvent> {};
            });
            expect(holds(), "held while it sounds");
            (void) render(*part, ringing, 1, [&](int b) -> std::vector<coolsynth::synth::EngineMidiEvent>
            {
                return b == 0 ? std::vector<coolsynth::synth::EngineMidiEvent> { note(Type::noteOff, 64) } : std::vector<coolsynth::synth::EngineMidiEvent> {};
            });
            expect(holds(), "and through its release");
            (void) render(*part, ringing, 200, [](int) { return std::vector<coolsynth::synth::EngineMidiEvent> {}; });
            expect(! holds(), "not once the voice has ended");
        }

        beginTest("a chord memory's notes belong to the key that played them");
        {
            auto table = std::make_unique<HostModulation>();
            const auto handle = handleAt(*table, 11);
            auto withChord = settings;
            withChord.chord.enabled = true;
            withChord.chord.type = chordType::fifth;
            auto part = makePart(table.get());
            (void) render(*part, withChord, 4, [&](int b) -> std::vector<coolsynth::synth::EngineMidiEvent>
            {
                return b == 0 ? std::vector<coolsynth::synth::EngineMidiEvent> { note(Type::noteOn, 48, handle) } : std::vector<coolsynth::synth::EngineMidiEvent> {};
            });
            int voicesOfIt = 0;
            part->markHostNotes([&](std::uint32_t h) { voicesOfIt += h == handle ? 1 : 0; });
            expectGreaterOrEqual(voicesOfIt, 2, "both notes of the chord hold the key's handle");
        }
    }
};

static V3HostModulationTests v3HostModulationTests;
