#include <juce_core/juce_core.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#include "diagnostics/AudioThreadAlarm.h"
#include "synth/v3/EngineV3.h"
#include "synth/v3/LiveTap.h"

/*
    The live tap (CoolSynth's D375, interface package WP02): the record a window reads of what the engine just did. It
    must not change one sample, must hold the block's own values, and a reader must never see a record half written.
*/
namespace
{
    using namespace coolsynth::synth::v3;
    using Wave = VaGenerator::Wave;
    using Type = coolsynth::synth::EngineMidiEventType;

    constexpr double kRate = 48000.0;
    constexpr int kBlock = 256;

    EngineMidiEvent note(Type type, int number, float velocity = 1.0f)
    {
        EngineMidiEvent e;
        e.type = type;
        e.noteNumber = static_cast<std::uint8_t>(number);
        e.value = velocity;
        return e;
    }

    float vaNorm(int param, float units)
    {
        return unitsToNormalised(VaGenerator::descriptor().params[static_cast<std::size_t>(param)], units);
    }

    PartSettings ladderPart(Wave wave)
    {
        PartSettings s;
        auto& g = s.voice.generators[0];
        g.type = generatorType::va;
        g.p[VaGenerator::shape] = vaNorm(VaGenerator::shape, static_cast<float>(wave));
        g.p[VaGenerator::pulseWidth] = vaNorm(VaGenerator::pulseWidth, 0.5f);
        g.p[VaGenerator::mix] = vaNorm(VaGenerator::mix, 0.67f);
        g.level = 0.8f;
        auto& p1 = s.voice.processors[0];
        p1.type = processorType::ladder;
        p1.p[LadderProcessor::cutoff] = 0.3f;
        p1.p[LadderProcessor::resonance] = 0.2f;

        Envelope::Parameters amp;
        amp.attack = 0.002f;
        amp.decay = 0.05f;
        amp.sustain = 1.0f;
        amp.release = 0.2f;
        s.voice.envelopes = { amp, amp, amp };
        return s;
    }

    /** Both layers, every kind of modulation moving: LFOs on the cutoff and the pitch, the built-in envelope and
        velocity connections, Brightness, the macros, and the global LFOs on an insert and a master effect. */
    EngineSettings movingSound(float macro)
    {
        EngineSettings s;
        for (int p = 0; p < partCount; ++p)
        {
            auto& part = s.parts[static_cast<std::size_t>(p)];
            part = ladderPart(p == 0 ? Wave::saw : Wave::pulse);
            auto& v = part.voice;
            v.env2ToP1 = 0.2f;
            v.velocityToP1 = 0.1f;
            v.brightness = 0.1f;
            v.lfos[0].rateHz = 3.0f + static_cast<float>(p);
            v.lfos[1].rateHz = 0.7f;
            v.matrix.add({ ModSource::lfo1, modDestination::processorParameter(0, LadderProcessor::cutoff), 0.3f });
            v.matrix.add({ ModSource::macro1, modDestination::processorParameter(0, LadderProcessor::cutoff), 0.5f });
            v.matrix.add({ ModSource::lfo2, modDestination::pitch, 0.01f });
            part.globalLfos[0].rateHz = 1.5f;
            part.macros[0] = macro;
            part.effectRoutes[0] = { ModSource::glfo1, effectDestination::insert(0, 0), 0.3f };
            part.effectRoutes[1] = { ModSource::glfo1, effectDestination::master(0, 1), 0.2f };
            s.inserts[static_cast<std::size_t>(p)][0] = InsertSettings::of(insertType::drive);
        }
        s.master[0] = InsertSettings::of(insertType::chorus);
        s.masterGainLinear = 0.5f;
        return s;
    }

    enum class Tap { none, notWanted, wanted };

    struct Played
    {
        std::vector<float> samples;
        std::uint64_t published = 0;
        bool soundAfterChangeSeen = false; // a record after the sound change carries the new sound's macro
        bool everyBlockRead = true;
    };

    /** 200 blocks of moving modulation: two keys, one let go, a sound change while the other rings (so the tap moves
        to another unit and an earlier sound renders beside it, on a helper where there is one), a key on the new
        sound, then every key up. */
    Played play(Tap tap)
    {
        auto engine = std::make_unique<EngineV3>();
        engine->prepare(kRate, kBlock, 2);
        auto liveTap = std::make_unique<LiveTap>();
        if (tap != Tap::none)
            engine->setLiveTap(liveTap.get());
        liveTap->setWanted(tap == Tap::wanted);
        auto first = movingSound(0.6f);
        auto second = movingSound(0.2f);
        for (auto& part : second.parts)
            part.soundGeneration = first.parts[0].soundGeneration + 1;

        Played out;
        auto frame = std::make_unique<LiveFrame>();
        juce::AudioBuffer<float> buffer(2, kBlock);
        // Flush to zero, as a host's audio thread and the engine's helpers have it: a unit rendered on a helper in one
        // run and here in another must meet the same arithmetic.
        const juce::ScopedNoDenormals noDenormals;
        for (int b = 0; b < 200; ++b)
        {
            std::vector<EngineMidiEvent> events;
            if (b == 0)
                events = { note(Type::noteOn, 60), note(Type::noteOn, 64, 0.7f) };
            else if (b == 40)
                events = { note(Type::noteOff, 60) };
            else if (b == 70)
                events = { note(Type::noteOn, 67, 0.9f) };
            else if (b == 120)
                events = { note(Type::noteOff, 64), note(Type::noteOff, 67) };
            buffer.clear();
            engine->render(buffer, events, b < 60 ? first : second);
            for (int ch = 0; ch < 2; ++ch)
                out.samples.insert(out.samples.end(), buffer.getReadPointer(ch), buffer.getReadPointer(ch) + kBlock);
            if (tap == Tap::wanted)
            {
                out.everyBlockRead = liveTap->read(*frame) && out.everyBlockRead;
                if (b == 100 && std::abs(frame->layers[0].sources[static_cast<std::size_t>(ModSource::macro1)] - 0.2f) < 0.01f)
                    out.soundAfterChangeSeen = true;
            }
        }
        out.published = liveTap->publishCount();
        return out;
    }
}

class V3LiveTapTests final : public juce::UnitTest
{
public:
    V3LiveTapTests() : juce::UnitTest("V3 live tap", "V3") {}

    void runTest() override
    {
        beginTest("the_sound_is_bit_for_bit_the_same_with_no_tap_one_not_wanted_and_one_wanted");
        {
            const auto none = play(Tap::none);
            const auto notWanted = play(Tap::notWanted);
            const auto wanted = play(Tap::wanted);
            float peak = 0.0f;
            for (const float s : none.samples)
                peak = std::max(peak, std::abs(s));
            logMessage("the moving sound's peak " + juce::String(peak, 3));
            expect(peak > 0.05f, "the sound plays");
            expect(none.samples == notWanted.samples, "a tap not wanted: the same samples");
            expect(none.samples == wanted.samples, "a tap wanted: the same samples");
            expectEquals(static_cast<int>(notWanted.published), 0, "not wanted: publish was not called");
            expectEquals(static_cast<int>(wanted.published), 200, "wanted: one record a block");
            expect(wanted.everyBlockRead, "each block's record read after it");
            expect(wanted.soundAfterChangeSeen, "after the sound change the record is the new sound's");
        }

        beginTest("a_record_read_after_a_block_holds_that_blocks_values");
        {
            auto engine = std::make_unique<EngineV3>();
            engine->prepare(kRate, kBlock, 2);
            auto tap = std::make_unique<LiveTap>();
            engine->setLiveTap(tap.get());
            tap->setWanted(true);

            EngineSettings settings;
            settings.parts[0] = ladderPart(Wave::saw);
            constexpr float cutoffBase = 0.3f, routeAmount = 0.5f, macro = 0.4f;
            settings.parts[0].voice.matrix.add({ ModSource::macro1, modDestination::processorParameter(0, LadderProcessor::cutoff), routeAmount });
            settings.parts[0].macros[0] = macro;
            settings.inserts[0][0] = InsertSettings::of(insertType::drive);
            settings.parts[0].effectRoutes[0] = { ModSource::macro1, effectDestination::insert(0, 0), 0.25f };

            auto frame = std::make_unique<LiveFrame>();
            juce::AudioBuffer<float> buffer(2, kBlock);
            const auto block = [&](std::vector<EngineMidiEvent> events)
            {
                buffer.clear();
                engine->render(buffer, events, settings);
                return tap->read(*frame);
            };
            const auto& cutoff = LadderProcessor::descriptor().params[LadderProcessor::cutoff];
            const auto at = [](ModSource s) { return static_cast<std::size_t>(s); };
            const auto& layer = frame->layers[0];

            expect(block({ note(Type::noteOn, 60) }), "a record after the first block");
            for (int b = 0; b < 40; ++b)
                (void) block({});
            expect(block({}), "a record after each block");
            expect(! tap->read(*frame), "no new block: nothing new");
            expect(! tap->read(*frame), "and again nothing new");

            const float macroNow = layer.sources[at(ModSource::macro1)];
            expectWithinAbsoluteError(macroNow, macro, 1.0e-3f);
            const float given = layer.slots[3].value[LadderProcessor::cutoff];
            const float expected = descriptorToUnits(cutoff, cutoffBase + routeAmount * macroNow);
            logMessage("P1 cutoff given " + juce::String(given, 2) + " Hz, from the macro's route " + juce::String(expected, 2)
                       + " Hz, its base alone " + juce::String(descriptorToUnits(cutoff, cutoffBase), 2) + " Hz");
            expectWithinAbsoluteError(given, expected, expected * 1.0e-4f);
            expectWithinAbsoluteError(given, descriptorToUnits(cutoff, cutoffBase + routeAmount * macro), expected * 2.0e-3f);

            const auto& drive = insertDescriptor(insertType::drive).params[0];
            const float insertBase = settings.inserts[0][0].p[0];
            expectWithinAbsoluteError(layer.inserts[0][0], drive.modulatable ? std::clamp(insertBase + 0.25f * macroNow, 0.0f, 1.0f) : insertBase,
                                      1.0e-4f);

            expectEquals(static_cast<int>(layer.voices), 1);
            expectEquals(static_cast<int>(layer.envelopeStage[0]), static_cast<int>(Envelope::Stage::sustain), "a held key: ENV1 sustains");
            expectWithinAbsoluteError(layer.envelopeLevel[0], 1.0f, 1.0e-3f);
            expect(layer.peakLeft > 0.01f && frame->peakLeft > 0.01f, "the layer and the sound peak");

            expect(block({ note(Type::noteOn, 64) }));
            expectEquals(static_cast<int>(layer.voices), 2, "two keys, two voices");
            expectWithinAbsoluteError(layer.sources[at(ModSource::key)], 4.0f / 64.0f, 1.0e-6f, "the newest voice's key");

            expect(block({ note(Type::noteOff, 60), note(Type::noteOff, 64) }));
            const float released = layer.envelopeLevel[0];
            expectEquals(static_cast<int>(layer.envelopeStage[0]), static_cast<int>(Envelope::Stage::release), "let go: ENV1 releases");
            expect(released < 1.0f && released > 0.5f, "early in its release: " + juce::String(released, 3));
            for (int b = 0; b < 4; ++b)
                expect(block({}));
            expect(layer.envelopeLevel[0] < released, "the release falls");

            for (int b = 0; b < 80; ++b)
                (void) block({});
            expectEquals(static_cast<int>(layer.voices), 0, "rung out: no voice");
            expectEquals(static_cast<int>(layer.envelopeStage[0]), 0, "no voice: no envelope");
            expectWithinAbsoluteError(layer.sources[at(ModSource::macro1)], macro, 1.0e-3f, "the layer-wide sources");
            expectWithinAbsoluteError(layer.slots[3].value[LadderProcessor::cutoff], descriptorToUnits(cutoff, cutoffBase), 1.0e-3f,
                                      "the slot's base value");

            tap->setWanted(false);
            const auto before = tap->publishCount();
            for (int b = 0; b < 10; ++b)
                expect(! block({}));
            expectEquals(static_cast<int>(tap->publishCount() - before), 0, "not wanted: nothing published");
        }

        beginTest("a_reader_never_sees_a_record_half_written");
        {
            // Every word of each record is the same rising count (its bits, so no float rounding hides a tear).
            // Three times, a second each: records back to back, where nearly every read meets a store and gives up,
            // then with a short and a longer wait between records, where many reads land whole and many are cut.
            constexpr std::size_t words = sizeof(LiveFrame) / sizeof(std::uint32_t);
            for (const int spinsBetween : { 0, 40, 400 })
            {
            auto tap = std::make_unique<LiveTap>();
            std::atomic<bool> stop { false };
            std::atomic<std::uint64_t> written { 0 };
            std::thread writer([&]
            {
                auto frame = std::make_unique<LiveFrame>();
                auto* bytes = reinterpret_cast<unsigned char*>(frame.get());
                std::atomic<int> spun { 0 };
                for (std::uint32_t count = 1; ! stop.load(std::memory_order_relaxed); ++count)
                {
                    for (std::size_t i = 0; i < words; ++i)
                        std::memcpy(bytes + i * sizeof(count), &count, sizeof(count));
                    tap->publish(*frame);
                    written.store(count, std::memory_order_relaxed);
                    for (int s = 0; s < spinsBetween; ++s)
                        spun.fetch_add(1, std::memory_order_relaxed); // a wait the compiler keeps
                }
            });

            auto frame = std::make_unique<LiveFrame>();
            const auto* bytes = reinterpret_cast<const unsigned char*>(frame.get());
            long long reads = 0, empty = 0, torn = 0, backwards = 0;
            std::uint32_t last = 0;
            const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(1);
            while (std::chrono::steady_clock::now() < end)
            {
                if (! tap->read(*frame))
                {
                    ++empty;
                    continue;
                }
                ++reads;
                std::uint32_t first;
                std::memcpy(&first, bytes, sizeof(first));
                for (std::size_t i = 1; i < words; ++i)
                {
                    std::uint32_t word;
                    std::memcpy(&word, bytes + i * sizeof(word), sizeof(word));
                    if (word != first)
                    {
                        ++torn;
                        break;
                    }
                }
                backwards += first < last ? 1 : 0;
                last = first;
            }
            stop.store(true);
            writer.join();
            logMessage("in a second, " + juce::String(spinsBetween) + " spins between records: "
                       + juce::String(static_cast<juce::int64>(written.load())) + " published, "
                       + juce::String(reads) + " read whole, " + juce::String(empty) + " reads gave none (nothing new or three tries), "
                       + juce::String(torn) + " torn");
            // Published back to back, with no block's time between, most reads meet a store and give up after three tries.
            expect(reads >= 10, "the reader got records");
            expectEquals(static_cast<int>(torn), 0, "no record read holds two different numbers");
            expectEquals(static_cast<int>(backwards), 0, "the records come in order");
            }
        }

        beginTest("publish_takes_little_time_and_never_allocates_or_waits");
        {
            // A measurement, reported, not asserted: the aim is under 2 us a call.
            auto tap = std::make_unique<LiveTap>();
            auto frame = std::make_unique<LiveFrame>();
            frame->layers[0].voices = 3;
            const bool watching = coolsynth::diag::watchBlockingCalls();
            coolsynth::diag::resetAudioAllocations();
            constexpr int calls = 1000000;
            double seconds = 0.0;
            {
                const coolsynth::diag::AudioBlockScope inBlock;
                const auto start = std::chrono::steady_clock::now();
                for (int i = 0; i < calls; ++i)
                {
                    frame->peakLeft = static_cast<float>(i);
                    tap->publish(*frame);
                }
                seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            }
            const int allocations = coolsynth::diag::audioAllocations.count.load();
            const int blocking = coolsynth::diag::audioBlockingCalls.count.load();
            logMessage("publish: " + juce::String(1.0e6 * seconds / calls, 3) + " us a call over " + juce::String(calls)
                       + " calls (" + juce::String(static_cast<int>(sizeof(LiveFrame))) + " bytes a record)");
            expectEquals(allocations, 0, "no allocation in publish");
            if (watching)
                expectEquals(blocking, 0, "no lock, wait, sleep, file or C heap in publish");
            expectEquals(static_cast<int>(tap->publishCount()), calls);
            auto back = std::make_unique<LiveFrame>();
            expect(tap->read(*back));
            expectEquals(back->peakLeft, static_cast<float>(calls - 1));
            expectEquals(static_cast<int>(back->layers[0].voices), 3);
        }
    }
};

static V3LiveTapTests v3LiveTapTests;

/*
    The sound's 8 macros (CoolSynth's D375, D380): both parts are given the same 8, and each part's voices, inserts and
    effect routes read every one of them as they read the first four: the tracked sources, the frame slots, the live
    record and the part-wide sources of the effect routes. A class of its own: many engines on one runTest's stack
    overflow it in MSVC Debug.
*/
class V3EightMacrosTests final : public juce::UnitTest
{
public:
    V3EightMacrosTests() : juce::UnitTest("V3 eight macros", "V3") {}

    void runTest() override
    {
        beginTest("the_eight_macros_are_their_mod_sources_and_all_are_part_wide");
        {
            const ModSource expected[] = { ModSource::macro1, ModSource::macro2, ModSource::macro3, ModSource::macro4,
                                           ModSource::macro5, ModSource::macro6, ModSource::macro7, ModSource::macro8 };
            expectEquals(macroCount, 8);
            for (int k = 0; k < macroCount; ++k)
            {
                expect(macroSource(k) == expected[k], "macro " + juce::String(k + 1));
                expect(isPartWideSource(macroSource(k)), "an effect may follow macro " + juce::String(k + 1));
            }
            expectEquals(static_cast<int>(LiveLayer {}.sources.size()), ModSources::count);
        }

        beginTest("each_macro_moves_both_parts_voices_and_inserts");
        {
            constexpr float macro = 0.4f, routeAmount = 0.5f, insertAmount = 0.25f;
            const auto& cutoff = LadderProcessor::descriptor().params[LadderProcessor::cutoff];
            const auto& drive = insertDescriptor(insertType::drive).params[0];
            for (int k = 0; k < macroCount; ++k)
            {
                auto engine = std::make_unique<EngineV3>();
                engine->prepare(kRate, kBlock, 2);
                auto tap = std::make_unique<LiveTap>();
                engine->setLiveTap(tap.get());
                tap->setWanted(true);

                EngineSettings settings;
                for (int p = 0; p < partCount; ++p)
                {
                    auto& part = settings.parts[static_cast<std::size_t>(p)];
                    part = ladderPart(p == 0 ? Wave::saw : Wave::pulse);
                    part.voice.matrix.add({ macroSource(k), modDestination::processorParameter(0, LadderProcessor::cutoff), routeAmount });
                    part.effectRoutes[0] = { macroSource(k), effectDestination::insert(0, 0), insertAmount };
                    part.macros[static_cast<std::size_t>(k)] = macro; // the sound's value, the same for both
                    settings.inserts[static_cast<std::size_t>(p)][0] = InsertSettings::of(insertType::drive);
                }

                auto frame = std::make_unique<LiveFrame>();
                juce::AudioBuffer<float> buffer(2, kBlock);
                for (int b = 0; b < 40; ++b)
                {
                    buffer.clear();
                    engine->render(buffer, b == 0 ? std::vector<EngineMidiEvent> { note(Type::noteOn, 60) } : std::vector<EngineMidiEvent> {},
                                   settings);
                    (void) tap->read(*frame);
                }

                const juce::String which = "macro " + juce::String(k + 1);
                for (int p = 0; p < partCount; ++p)
                {
                    const auto& layer = frame->layers[static_cast<std::size_t>(p)];
                    const juce::String where = which + ", layer " + juce::String(p == 0 ? "A" : "B");
                    for (int other = 0; other < macroCount; ++other)
                        expectWithinAbsoluteError(layer.sources[static_cast<std::size_t>(macroSource(other))], other == k ? macro : 0.0f,
                                                  1.0e-3f, where + ": macro " + juce::String(other + 1) + "'s value");
                    const float given = layer.slots[3].value[LadderProcessor::cutoff];
                    const float wanted = descriptorToUnits(cutoff, 0.3f + routeAmount * macro);
                    expectWithinAbsoluteError(given, wanted, wanted * 2.0e-3f, where + ": P1's cutoff");
                    const float base = settings.inserts[static_cast<std::size_t>(p)][0].p[0];
                    expectWithinAbsoluteError(layer.inserts[0][0], drive.modulatable ? std::clamp(base + insertAmount * macro, 0.0f, 1.0f) : base,
                                              1.0e-3f, where + ": I1's first setting");
                }
            }
        }

        beginTest("a_route_on_macro_8_at_0_changes_no_sample");
        {
            const auto render = [](bool routed)
            {
                auto engine = std::make_unique<EngineV3>();
                engine->prepare(kRate, kBlock, 2);
                EngineSettings settings;
                settings.parts[0] = ladderPart(Wave::saw);
                settings.inserts[0][0] = InsertSettings::of(insertType::drive);
                if (routed)
                {
                    settings.parts[0].voice.matrix.add({ ModSource::macro8, modDestination::processorParameter(0, LadderProcessor::cutoff), 0.7f });
                    settings.parts[0].effectRoutes[0] = { ModSource::macro8, effectDestination::insert(0, 0), 0.5f };
                }
                std::vector<float> out;
                juce::AudioBuffer<float> buffer(2, kBlock);
                for (int b = 0; b < 60; ++b)
                {
                    buffer.clear();
                    engine->render(buffer, b == 0 ? std::vector<EngineMidiEvent> { note(Type::noteOn, 57) } : std::vector<EngineMidiEvent> {},
                                   settings);
                    out.insert(out.end(), buffer.getReadPointer(0), buffer.getReadPointer(0) + kBlock);
                }
                return out;
            };
            const auto without = render(false);
            const auto idle = render(true);
            float peak = 0.0f;
            for (const float s : without)
                peak = std::max(peak, std::abs(s));
            expect(peak > 0.05f, "it plays");
            expect(without == idle, "the same samples");
        }
    }
};

static V3EightMacrosTests v3EightMacrosTests;

/*
    The record's main output and effects (CoolSynth's D382): the output's peak is that of what the engine wrote, after
    the sum of every sounding unit and the soft clip, earlier sounds' tails included; the clip's flag is up only in a
    block where the clip worked; an effect's values are those it is processed with, after Space. A class of its own:
    many engines on one runTest's stack overflow it in MSVC Debug.
*/
class V3LiveOutputTests final : public juce::UnitTest
{
public:
    V3LiveOutputTests() : juce::UnitTest("V3 live output", "V3") {}

    void runTest() override
    {
        const auto peakOf = [](const juce::AudioBuffer<float>& buffer, int channel)
        {
            float peak = 0.0f;
            for (int i = 0; i < buffer.getNumSamples(); ++i)
                peak = std::max(peak, std::abs(buffer.getSample(channel, i)));
            return peak;
        };

        beginTest("the_output_peak_is_what_the_engine_wrote_earlier_sounds_tails_included");
        {
            auto engine = std::make_unique<EngineV3>();
            engine->prepare(kRate, kBlock, 2);
            auto tap = std::make_unique<LiveTap>();
            engine->setLiveTap(tap.get());
            tap->setWanted(true);
            EngineSettings first;
            first.parts[0] = ladderPart(Wave::saw);
            first.parts[0].voice.envelopes[0].release = 2.0f; // a long tail
            first.masterGainLinear = 0.5f;
            auto second = first;
            second.parts[0].voice.generators[0].level = 0.5f; // another sound: the same settings again would play on in one unit
            for (auto& part : second.parts)
                part.soundGeneration = first.parts[0].soundGeneration + 1;

            auto frame = std::make_unique<LiveFrame>();
            juce::AudioBuffer<float> buffer(2, kBlock);
            int checked = 0, tailBlocks = 0;
            bool allEqual = true;
            for (int b = 0; b < 120; ++b)
            {
                std::vector<EngineMidiEvent> events;
                if (b == 0)
                    events = { note(Type::noteOn, 60) };
                else if (b == 20)
                    events = { note(Type::noteOff, 60) };
                else if (b == 60)
                    events = { note(Type::noteOn, 67) };
                buffer.clear();
                // The sound changes while the first one rings on its release: an earlier sound, beside the new one.
                engine->render(buffer, events, b < 10 ? first : second);
                expect(tap->read(*frame), "a record each block");
                allEqual = allEqual && frame->outputPeakLeft == peakOf(buffer, 0) && frame->outputPeakRight == peakOf(buffer, 1);
                ++checked;
                // Before the new sound's first key: it is silent itself, and the output is the earlier sound's tail.
                if (b == 30)
                {
                    expectEquals(engine->earlierSoundsRinging(), 1, "the first sound rings on as an earlier sound");
                    logMessage("block 30: the playing sound's peak " + juce::String(frame->peakLeft, 6) + ", the output's "
                               + juce::String(frame->outputPeakLeft, 6));
                }
                if (b > 20 && b < 60)
                {
                    tailBlocks += frame->peakLeft == 0.0f && frame->outputPeakLeft > 1.0e-4f ? 1 : 0;
                    expectEquals(static_cast<int>(frame->outputClipped), 0, "a quiet sound: the clip did not work");
                }
            }
            expectEquals(checked, 120);
            expect(allEqual, "each block's output peak equals the peak of what the engine wrote, left and right");
            logMessage(juce::String(tailBlocks) + " of 39 blocks: the playing sound silent, the output the earlier sound's tail");
            expect(tailBlocks >= 30, "the tail of the earlier sound is in the output's peak, not in the sound's own");
        }

        beginTest("the_clip_flag_is_up_only_while_the_clip_works");
        {
            for (const float gain : { 0.3f, 30.0f })
            {
                auto engine = std::make_unique<EngineV3>();
                engine->prepare(kRate, kBlock, 2);
                auto tap = std::make_unique<LiveTap>();
                engine->setLiveTap(tap.get());
                tap->setWanted(true);
                EngineSettings settings;
                settings.parts[0] = ladderPart(Wave::saw);
                settings.masterGainLinear = gain;
                auto frame = std::make_unique<LiveFrame>();
                juce::AudioBuffer<float> buffer(2, kBlock);
                int up = 0, wrong = 0;
                float loudest = 0.0f, loudestBefore = 0.0f;
                for (int b = 0; b < 60; ++b)
                {
                    buffer.clear();
                    engine->render(buffer, b == 0 ? std::vector<EngineMidiEvent> { note(Type::noteOn, 48) } : std::vector<EngineMidiEvent> {},
                                   settings);
                    expect(tap->read(*frame));
                    const float peak = std::max(peakOf(buffer, 0), peakOf(buffer, 1));
                    expectEquals(std::max(frame->outputPeakLeft, frame->outputPeakRight), peak);
                    const bool flag = frame->outputClipped != 0;
                    up += flag ? 1 : 0;
                    // The clip leaves a sample of 0.8 or less as it is and bends one above: above 0.8 out means the clip
                    // worked, and where it worked the output reaches 0.8.
                    wrong += (peak > 0.8f && ! flag) || (flag && peak < 0.8f) ? 1 : 0;
                    loudest = std::max(loudest, peak);
                    loudestBefore = std::max(loudestBefore, std::max(frame->peakLeft, frame->peakRight));
                }
                logMessage("master gain " + juce::String(gain, 1) + ": output peak " + juce::String(loudest, 3) + ", the sound before the clip "
                           + juce::String(loudestBefore, 3) + ", the clip's flag up in " + juce::String(up) + " of 60 blocks");
                expectEquals(wrong, 0, "the flag follows the clip");
                if (gain < 1.0f)
                    expectEquals(up, 0, "a quiet sound: never up");
                else
                {
                    expect(up > 40, "driven into the clip: up");
                    expect(loudest <= 1.0f && loudestBefore > 1.0f, "the output after the clip, the sound's own before it");
                }
            }
        }

        beginTest("an_effects_values_in_the_record_follow_space");
        {
            for (const float space : { 0.0f, 0.5f, -1.0f })
            {
                auto engine = std::make_unique<EngineV3>();
                engine->prepare(kRate, kBlock, 2);
                auto tap = std::make_unique<LiveTap>();
                engine->setLiveTap(tap.get());
                tap->setWanted(true);
                EngineSettings settings;
                settings.parts[0] = ladderPart(Wave::saw);
                settings.inserts[0][0] = InsertSettings::of(insertType::delay);
                settings.inserts[0][1] = InsertSettings::of(insertType::drive);
                settings.master[0] = InsertSettings::of(insertType::reverb);
                settings.master[1] = InsertSettings::of(insertType::room);
                settings.inserts[0][0].p[2] = 0.3f;
                settings.master[0].p[2] = 0.4f;
                settings.master[1].p[3] = 0.6f;
                settings.space = space;
                auto frame = std::make_unique<LiveFrame>();
                juce::AudioBuffer<float> buffer(2, kBlock);
                for (int b = 0; b < 4; ++b)
                {
                    buffer.clear();
                    engine->render(buffer, b == 0 ? std::vector<EngineMidiEvent> { note(Type::noteOn, 60) } : std::vector<EngineMidiEvent> {},
                                   settings);
                }
                expect(tap->read(*frame));
                const float factor = std::exp2(space);
                const juce::String at = "Space " + juce::String(space, 1) + ": ";
                expectWithinAbsoluteError(frame->layers[0].inserts[0][2], std::min(1.0f, 0.3f * factor), 1.0e-6f, at + "the delay's Mix");
                expectWithinAbsoluteError(frame->master[0][2], std::min(1.0f, 0.4f * factor), 1.0e-6f, at + "the reverb's Mix");
                expectWithinAbsoluteError(frame->master[1][3], std::min(1.0f, 0.6f * factor), 1.0e-6f, at + "the room's Mix");
                expect(frame->layers[0].inserts[1] == settings.inserts[0][1].p, at + "a drive is as set");
                expect(frame->master[0][0] == settings.master[0].p[0], at + "the reverb's other values as set");
            }
        }
    }
};

static V3LiveOutputTests v3LiveOutputTests;

/*
    The glass's traces (CoolSynth's WP10, D389, D415): each filled block's waveform as heard, every voice of it summed,
    about two cycles of the lowest note from a rising zero crossing, so a steady note stands still; an empty slot's is
    zero. A slot switched off (D390, D415): a source silent, a filter or an effect passed by, without a click, and on again
    it plays. And how far each envelope is through its stage (D397).
*/
class V3LiveTraceTests final : public juce::UnitTest
{
public:
    V3LiveTraceTests() : juce::UnitTest("V3 live traces and slot switches", "V3") {}

    void runTest() override
    {
        const auto defaultsOf = [](const ModuleDescriptor& d)
        {
            std::array<float, maxSlotParameters> p {};
            for (int i = 0; i < d.usedParams; ++i)
                p[static_cast<std::size_t>(i)] = unitsToNormalised(d.params[static_cast<std::size_t>(i)], d.params[static_cast<std::size_t>(i)].def);
            return p;
        };
        // A sine through an SVF at its defaults, a flat EQ as I1 and as F1: every block's trace should be the sine.
        const auto sineSound = [&]
        {
            EngineSettings s;
            s.parts[0] = ladderPart(Wave::sine);
            auto& p1 = s.parts[0].voice.processors[0];
            p1.type = processorType::svf;
            p1.p = defaultsOf(SvfProcessor::descriptor());
            p1.p[SvfProcessor::cutoff] = 1.0f; // wide open
            s.parts[0].voice.env2ToP1 = 0.0f;
            s.inserts[0][0] = InsertSettings::of(insertType::eq);
            s.master[0] = InsertSettings::of(insertType::eq);
            s.masterGainLinear = 1.0f;
            return s;
        };
        const auto correlation = [](const LiveTrace& t)
        {
            // against two cycles of a sine starting at its rising zero crossing
            double xy = 0.0, xx = 0.0, yy = 0.0;
            for (int k = 0; k < liveTracePoints; ++k)
            {
                const double x = t.points[static_cast<std::size_t>(k)];
                const double y = std::sin(2.0 * juce::MathConstants<double>::pi * 2.0 * k / (liveTracePoints - 1));
                xy += x * y;
                xx += x * x;
                yy += y * y;
            }
            return xx > 0.0 ? xy / std::sqrt(xx * yy) : 0.0;
        };
        struct Rig
        {
            std::unique_ptr<EngineV3> engine = std::make_unique<EngineV3>();
            std::unique_ptr<LiveTap> tap = std::make_unique<LiveTap>();
            std::unique_ptr<LiveFrame> frame = std::make_unique<LiveFrame>();
            juce::AudioBuffer<float> buffer { 2, kBlock };
            Rig()
            {
                engine->prepare(kRate, kBlock, 2);
                engine->setLiveTap(tap.get());
                tap->setWanted(true);
            }
            void block(const EngineSettings& s, std::vector<EngineMidiEvent> events = {})
            {
                buffer.clear();
                engine->render(buffer, events, s);
                (void) tap->read(*frame);
            }
        };

        beginTest("each_filled_blocks_trace_is_its_waveform_two_cycles_from_a_rising_zero_crossing");
        {
            Rig rig;
            const auto s = sineSound();
            rig.block(s, { note(Type::noteOn, 57) }); // 220 Hz
            for (int b = 0; b < 40; ++b)
                rig.block(s);
            const auto& layer = rig.frame->layers[0];
            const std::pair<const char*, const LiveTrace*> filled[] {
                { "G1", &layer.traces[0] }, { "P1", &layer.traces[3] }, { "Amp", &layer.traces[liveTraceAmp] },
                { "I1", &layer.traces[static_cast<std::size_t>(liveTraceInsert(0))] }, { "F1", &rig.frame->masterTraces[0] } };
            for (const auto& [name, trace] : filled)
            {
                const double c = correlation(*trace);
                logMessage(juce::String(name) + ": peak " + juce::String(trace->peak, 4) + ", first points " + juce::String(trace->points[0]) + " "
                           + juce::String(trace->points[1]) + " " + juce::String(trace->points[2]) + ", like two cycles of the sine "
                           + juce::String(c, 4));
                expect(c > 0.99, juce::String(name) + ": two cycles of a sine from its rising zero crossing");
                expect(std::abs(trace->points[0]) <= 8 && trace->points[2] > trace->points[0], juce::String(name) + ": starts at 0, rising");
            }
            // The scale is the sound's: the source's trace as heard is what the Amp passes on, and the last effect's is
            // what leaves the engine (master gain 1, below the clip).
            expectWithinAbsoluteError(layer.traces[0].peak, layer.traces[liveTraceAmp].peak, 0.05f * layer.traces[liveTraceAmp].peak, "G1 as the Amp hears it");
            float outPeak = 0.0f;
            for (int i = 0; i < kBlock; ++i)
                outPeak = std::max(outPeak, std::abs(0.5f * (rig.buffer.getSample(0, i) + rig.buffer.getSample(1, i))));
            expectWithinAbsoluteError(rig.frame->masterTraces[0].peak, outPeak, 0.01f * outPeak, "F1's trace is what the engine wrote");
            expectWithinAbsoluteError(layer.traces[static_cast<std::size_t>(liveTraceInsert(0))].peak, layer.peakLeft, 0.01f * layer.peakLeft,
                                      "I1's trace is what the layer gave out");
            for (const LiveTrace* empty : std::initializer_list<const LiveTrace*> { &layer.traces[1], &layer.traces[2], &layer.traces[4], &layer.traces[5],
                                       &layer.traces[static_cast<std::size_t>(liveTraceInsert(1))], &rig.frame->masterTraces[1],
                                       &rig.frame->layers[1].traces[liveTraceAmp] })
                expect(empty->peak == 0.0f && empty->points == std::array<std::int8_t, liveTracePoints> {}, "an empty block's trace is zero");

            // A steady note stands still: the next blocks' traces are the same picture.
            const auto before = layer.traces[0];
            int moved = 0;
            for (int b = 0; b < 10; ++b)
            {
                rig.block(s);
                for (int k = 0; k < liveTracePoints; ++k)
                    moved = std::max(moved, std::abs(layer.traces[0].points[static_cast<std::size_t>(k)] - before.points[static_cast<std::size_t>(k)]));
            }
            logMessage("over ten blocks a point moved at most " + juce::String(moved) + " of 127");
            expect(moved <= 3, "it stands still");
        }

        beginTest("a_trace_is_every_voice_of_its_slot_summed");
        {
            float peaks[2] {};
            for (int voices = 1; voices <= 2; ++voices)
            {
                Rig rig;
                const auto s = sineSound();
                rig.block(s, voices == 1 ? std::vector<EngineMidiEvent> { note(Type::noteOn, 57) }
                                         : std::vector<EngineMidiEvent> { note(Type::noteOn, 57), note(Type::noteOn, 64) });
                for (int b = 0; b < 40; ++b)
                    rig.block(s);
                peaks[voices - 1] = rig.frame->layers[0].traces[0].peak;
            }
            logMessage("G1's trace peak, one voice " + juce::String(peaks[0], 4) + ", two " + juce::String(peaks[1], 4));
            expect(peaks[1] > 1.3f * peaks[0], "two voices sum");
        }

        // A switch's worst step between samples, against the steady sine's: a cut would jump by its whole height.
        const auto worstStep = [](const std::vector<float>& x, std::size_t from, std::size_t to)
        {
            float worst = 0.0f;
            for (std::size_t i = std::max<std::size_t>(from, 1); i < to; ++i)
                worst = std::max(worst, std::abs(x[i] - x[i - 1]));
            return worst;
        };

        beginTest("a_source_switched_off_is_silent_and_back_on_plays_without_a_click");
        {
            Rig rig;
            auto s = sineSound();
            s.inserts[0][0] = {};
            s.master[0] = {};
            std::vector<float> out;
            const auto play = [&](int blocks, std::vector<EngineMidiEvent> events = {})
            {
                for (int b = 0; b < blocks; ++b)
                {
                    rig.block(s, b == 0 ? events : std::vector<EngineMidiEvent> {});
                    out.insert(out.end(), rig.buffer.getReadPointer(0), rig.buffer.getReadPointer(0) + kBlock);
                }
            };
            play(20, { note(Type::noteOn, 57) });
            const float steady = worstStep(out, out.size() - 4 * kBlock, out.size());
            const auto offAt = out.size();
            s.parts[0].voice.generators[0].on = false;
            play(50); // long enough for the output's DC blocker (D426), whose tail falls by e in 32 ms, to go quiet too
            const float offStep = worstStep(out, offAt, offAt + 2 * kBlock);
            float silent = 0.0f;
            for (std::size_t i = out.size() - 4 * kBlock; i < out.size(); ++i)
                silent = std::max(silent, std::abs(out[i]));
            expect(silent < 1.0e-6f, "off: silent, but for the filter's last ringing: " + juce::String(silent));
            expectEquals(rig.frame->layers[0].traces[0].peak, 0.0f, "its trace: nothing heard");
            expect(s.parts[0].voice.generators[0].type == generatorType::va, "its settings kept");
            const auto onAt = out.size();
            s.parts[0].voice.generators[0].on = true;
            play(10);
            const float onStep = worstStep(out, onAt, onAt + 2 * kBlock);
            float back = 0.0f;
            for (std::size_t i = out.size() - 4 * kBlock; i < out.size(); ++i)
                back = std::max(back, std::abs(out[i]));
            logMessage("the steady sine's largest step " + juce::String(steady, 5) + "; switching off " + juce::String(offStep, 5) + ", on "
                       + juce::String(onStep, 5) + "; back on its peak " + juce::String(back, 4));
            expect(back > 0.05f, "on again: it plays");
            expect(offStep <= 1.5f * steady && onStep <= 1.5f * steady, "no click either way");
        }

        beginTest("a_filter_or_effect_switched_off_is_passed_by_without_a_click");
        {
            // A saw through a low ladder; a chorus in I1, a drive in F1, each alone. Each switched off while it plays must
            // end as the same sound with that slot empty from the start, bit for bit, once its fade is done; on again, it
            // works on the sound.
            enum class Which { filter, insert, master };
            for (const Which which : { Which::filter, Which::insert, Which::master })
            {
                const auto sawSound = [which]
                {
                    EngineSettings s;
                    s.parts[0] = ladderPart(Wave::saw);
                    if (which == Which::insert)
                        s.inserts[0][0] = InsertSettings::of(insertType::chorus);
                    if (which == Which::master)
                        s.master[0] = InsertSettings::of(insertType::drive, { { 0, 0.6f } });
                    return s;
                };
                const juce::String name = which == Which::filter ? "P1" : which == Which::insert ? "I1" : "F1";
                auto switched = sawSound();
                auto empty = sawSound();
                const auto setOn = [&](EngineSettings& s, bool on)
                {
                    if (which == Which::filter) s.parts[0].voice.processors[0].on = on;
                    else if (which == Which::insert) s.inserts[0][0].on = on;
                    else s.master[0].on = on;
                };
                if (which == Which::filter) empty.parts[0].voice.processors[0].type = processorType::off;
                else if (which == Which::insert) empty.inserts[0][0].type = insertType::off;
                else empty.master[0].type = insertType::off;

                Rig a, b;
                std::vector<float> outA, outB;
                // 2 s: the output's DC blocker (D426) keeps the earlier difference in its memory, falling by e in 32 ms,
                // until it is under the last bit of the double that holds it and the two rigs' blockers agree again.
                for (int k = 0; k < 375; ++k)
                {
                    if (k == 10)
                        setOn(switched, false);
                    const auto events = k == 0 ? std::vector<EngineMidiEvent> { note(Type::noteOn, 48) } : std::vector<EngineMidiEvent> {};
                    a.block(switched, events);
                    b.block(empty, events);
                    outA.insert(outA.end(), a.buffer.getReadPointer(0), a.buffer.getReadPointer(0) + kBlock);
                    outB.insert(outB.end(), b.buffer.getReadPointer(0), b.buffer.getReadPointer(0) + kBlock);
                }
                // The delay's and the chorus's tails of before the switch fade with them (10 ms); the filter's in 5 ms.
                const std::vector<float> tailA(outA.end() - 20 * kBlock, outA.end()), tailB(outB.end() - 20 * kBlock, outB.end());
                expect(tailA == tailB, name + " off: the sound as with the slot empty, bit for bit");
                // No click: the switch's largest step between samples no larger than the sound's own, with the slot or
                // without it, over the same stretch (a cut would jump by the wave's height).
                const float steady = std::max(worstStep(outA, 6 * kBlock, 10 * kBlock), worstStep(outB, 10 * kBlock, 13 * kBlock));
                const float atSwitch = worstStep(outA, 10 * kBlock, 13 * kBlock);
                logMessage(name + " off: the largest step " + juce::String(atSwitch, 5) + " against " + juce::String(steady, 5) + " steady");
                expect(atSwitch <= 1.5f * steady, name + ": no click");

                setOn(switched, true);
                std::vector<float> backA;
                for (int k = 0; k < 20; ++k)
                {
                    a.block(switched);
                    b.block(empty);
                    backA.insert(backA.end(), a.buffer.getReadPointer(0), a.buffer.getReadPointer(0) + kBlock);
                }
                bool differs = false;
                for (int i = 0; i < kBlock && ! differs; ++i)
                    differs = a.buffer.getSample(0, i) != b.buffer.getSample(0, i);
                expect(differs, name + " on again: it works on the sound");
                expect(worstStep(backA, 1, 3 * kBlock) <= 1.5f * steady, name + " on: no click");
            }
        }

        beginTest("the_record_gives_a_sources_level_pan_and_pitch_and_the_amps_level_and_pan_in_use");
        {
            for (const float macro : { 0.0f, 0.5f })
            {
                Rig rig;
                auto s = sineSound();
                auto& g = s.parts[0].voice.generators[0];
                g.level = 0.6f;
                g.pan = 0.3f;
                g.pitchSemitones = 7.0f;
                s.parts[0].unisonSpread = 0.0f;
                s.parts[0].voiceSpread = 0.0f;
                s.mix[0].levelDb = -6.0f;
                s.mix[0].pan = -0.2f;
                auto& m = s.parts[0].voice.matrix;
                m.add({ ModSource::macro1, modDestination::generator(0, modDestination::generatorField::level), 0.4f });
                m.add({ ModSource::macro1, modDestination::generator(0, modDestination::generatorField::pan), 0.4f });
                m.add({ ModSource::macro1, modDestination::generator(0, modDestination::generatorField::pitch), 0.4f });
                m.add({ ModSource::macro1, modDestination::vca, -0.5f });
                m.add({ ModSource::macro1, modDestination::pan, 0.4f });
                s.parts[0].macros[0] = macro;
                rig.block(s, { note(Type::noteOn, 57) });
                for (int b = 0; b < 20; ++b)
                    rig.block(s);
                const auto& layer = rig.frame->layers[0];
                const auto& slot = layer.slots[0];
                logMessage("macro " + juce::String(macro, 1) + ": G1 level " + juce::String(slot.level, 4) + ", pan " + juce::String(slot.pan, 4) + ", pitch "
                           + juce::String(slot.pitch, 3) + " st; the Amp " + juce::String(layer.ampLevelDb, 2) + " dB, pan " + juce::String(layer.ampPan, 3));
                if (macro == 0.0f)
                {
                    expectWithinAbsoluteError(slot.level, 0.6f, 1.0e-4f, "the level as set");
                    expectWithinAbsoluteError(slot.pan, 0.3f, 1.0e-4f, "its own pan as set");
                    expectWithinAbsoluteError(slot.pitch, 7.0f, 1.0e-4f, "octave, semitone and fine together");
                    expectWithinAbsoluteError(layer.ampLevelDb, -6.0f, 1.0e-3f, "the Amp's level as set");
                    expectWithinAbsoluteError(layer.ampPan, -0.2f, 1.0e-4f, "the Amp's pan as set");
                }
                else
                {
                    expect(slot.level > 0.6f + 0.05f && slot.pan > 0.3f + 0.05f && slot.pitch > 7.0f + 0.05f, "each moved by its route");
                    expectWithinAbsoluteError(layer.ampLevelDb, -6.0f + juce::Decibels::gainToDecibels(1.0f - 0.25f), 0.05f, "the level route, in dB");
                    expect(layer.ampPan > -0.2f + 0.05f, "the pan route");
                }
            }
        }

        beginTest("an_envelopes_progress_runs_0_to_1_through_each_stage");
        {
            Envelope e;
            e.setSampleRate(kRate);
            Envelope::Parameters p;
            p.delay = p.attack = p.hold = p.decay = p.release = 0.01f;
            p.sustain = 0.5f;
            e.setParameters(p);
            e.noteOn();
            struct Seen { float first = -1.0f, last = -1.0f; bool rising = true; };
            std::array<Seen, 7> seen {};
            const auto look = [&]
            {
                auto& s = seen[static_cast<std::size_t>(e.getStage())];
                const float now = e.progress();
                if (s.first < 0.0f)
                    s.first = now;
                s.rising = s.rising && now >= s.last;
                s.last = now;
            };
            look();
            for (int i = 0; i < 2400; ++i)
            {
                (void) e.getNextSample();
                look();
            }
            expect(e.getStage() == Envelope::Stage::sustain);
            e.noteOff();
            for (int i = 0; i < 600 && e.isActive(); ++i)
            {
                look();
                (void) e.getNextSample();
            }
            using Stage = Envelope::Stage;
            for (const Stage stage : { Stage::delay, Stage::attack, Stage::hold, Stage::decay, Stage::release })
            {
                const auto& s = seen[static_cast<std::size_t>(stage)];
                logMessage("stage " + juce::String(static_cast<int>(stage)) + ": from " + juce::String(s.first, 4) + " to " + juce::String(s.last, 4));
                expect(s.first >= 0.0f && s.first < 0.01f && s.last > 0.99f && s.last <= 1.0f && s.rising, "0 to 1, rising");
            }
            expectEquals(seen[static_cast<std::size_t>(Stage::sustain)].last, 0.0f, "the sustain has no length");
        }

        beginTest("the_record_gives_the_global_envelopes_stage_and_progress");
        {
            Rig rig;
            auto s = sineSound();
            s.parts[0].globalEnvelope.attack = 0.5f; // 94 blocks
            s.parts[0].globalEnvelope.delay = 0.1f;
            float lastProgress = -1.0f;
            bool rising = true;
            rig.block(s, { note(Type::noteOn, 57) });
            expectEquals(static_cast<int>(rig.frame->layers[0].globalEnvelopeStage), static_cast<int>(Envelope::Stage::delay), "its delay first");
            for (int b = 0; b < 30; ++b)
                rig.block(s);
            expectEquals(static_cast<int>(rig.frame->layers[0].globalEnvelopeStage), static_cast<int>(Envelope::Stage::attack));
            for (int b = 0; b < 40; ++b)
            {
                rig.block(s);
                rising = rising && rig.frame->layers[0].globalEnvelopeProgress > lastProgress;
                lastProgress = rig.frame->layers[0].globalEnvelopeProgress;
            }
            expect(rising && lastProgress > 0.3f && lastProgress < 1.0f, "its progress rises through the attack: " + juce::String(lastProgress, 3));
            expect(rig.frame->layers[0].envelopeProgress[0] == 0.0f && rig.frame->layers[0].envelopeStage[0] == static_cast<int>(Envelope::Stage::sustain),
                   "ENV1 sustains, progress 0");
        }
    }
};

static V3LiveTraceTests v3LiveTraceTests;

/*
    What the record costs the audio thread (CoolSynth's WP10): a sound with every slot of both layers and the master
    filled, four keys on both layers, 48 kHz and 128 samples. Blocks with the tap wanted and not wanted are timed in
    turn, the best of five runs each; the difference is what filling and publishing the record costs, against the
    block's own time and against a core (a block's period). A measurement, reported; the aim is under 1 % of a core.
*/
class V3LiveTapCostTests final : public juce::UnitTest
{
public:
    V3LiveTapCostTests() : juce::UnitTest("V3 live tap cost", "V3") {}

    void runTest() override
    {
        beginTest("the_record_with_every_slot_filled_costs_little_of_a_block");
        {
            constexpr double rate = 48000.0;
            constexpr int block = 128;
            const auto defaultsOf = [](const ModuleDescriptor& d)
            {
                std::array<float, maxSlotParameters> p {};
                for (int i = 0; i < d.usedParams; ++i)
                    p[static_cast<std::size_t>(i)] = unitsToNormalised(d.params[static_cast<std::size_t>(i)], d.params[static_cast<std::size_t>(i)].def);
                return p;
            };
            EngineSettings settings;
            for (int p = 0; p < partCount; ++p)
            {
                auto& part = settings.parts[static_cast<std::size_t>(p)];
                part = ladderPart(Wave::saw);
                const int generators[] { generatorType::va, generatorType::va, generatorType::noise };
                const int processors[] { processorType::ladder, processorType::svf, processorType::drive };
                for (int g = 0; g < generatorSlotCount; ++g)
                {
                    auto& slot = part.voice.generators[static_cast<std::size_t>(g)];
                    slot.type = generators[g];
                    slot.p = defaultsOf(GeneratorSlot::descriptorFor(slot.type));
                    slot.level = 0.5f;
                }
                for (int k = 0; k < processorSlotCount; ++k)
                {
                    auto& slot = part.voice.processors[static_cast<std::size_t>(k)];
                    slot.type = processors[k];
                    slot.p = defaultsOf(ProcessorSlot::descriptorFor(slot.type));
                }
                const int inserts[] { insertType::chorus, insertType::delay, insertType::phaser, insertType::flanger, insertType::eq,
                                      insertType::reverb };
                for (int i = 0; i < insertSlotCount; ++i)
                    settings.inserts[static_cast<std::size_t>(p)][static_cast<std::size_t>(i)] = InsertSettings::of(inserts[i]);
            }
            const int masters[] { insertType::compressor, insertType::delay, insertType::reverb, insertType::chorus, insertType::eq,
                                  insertType::drive };
            for (int i = 0; i < masterSlotCount; ++i)
                settings.master[static_cast<std::size_t>(i)] = InsertSettings::of(masters[i]);
            settings.masterGainLinear = 0.3f;

            auto engine = std::make_unique<EngineV3>();
            engine->prepare(rate, block, 2);
            auto tap = std::make_unique<LiveTap>();
            engine->setLiveTap(tap.get());
            auto frame = std::make_unique<LiveFrame>();
            juce::AudioBuffer<float> buffer(2, block);
            const juce::ScopedNoDenormals noDenormals;
            const auto timed = [&](std::vector<EngineMidiEvent> events)
            {
                buffer.clear();
                const auto start = std::chrono::steady_clock::now();
                engine->render(buffer, events, settings);
                return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
            };
            (void) timed({ note(Type::noteOn, 36), note(Type::noteOn, 48), note(Type::noteOn, 55), note(Type::noteOn, 64) });
            for (int b = 0; b < 400; ++b)
                (void) timed({});
            // Wanted and not wanted in turns of 70 blocks (ten of the traces' snapshots each), so a drift of the machine
            // meets both alike; each turn's first block, where the traces start again, and the slowest tenth of each (the
            // system's interruptions) are left out.
            std::vector<double> offTimes, onTimes;
            for (int turn = 0; turn < 160; ++turn)
            {
                const bool wanted = (turn & 1) != 0;
                tap->setWanted(wanted);
                for (int b = 0; b < 70; ++b)
                {
                    const double us = timed({});
                    if (b > 0)
                        (wanted ? onTimes : offTimes).push_back(us);
                }
                if (wanted)
                    (void) tap->read(*frame);
            }
            const auto trimmedMean = [](std::vector<double> times)
            {
                std::sort(times.begin(), times.end());
                times.resize(times.size() * 9 / 10);
                double sum = 0.0;
                for (const double t : times)
                    sum += t;
                return sum / static_cast<double>(times.size());
            };
            const double off = trimmedMean(offTimes), on = trimmedMean(onTimes);
            const double period = 1.0e6 * block / rate;
            logMessage("every slot filled, " + juce::String(frame->layers[0].voices + frame->layers[1].voices) + " voices, "
                       + juce::String(static_cast<int>(sizeof(LiveFrame))) + " bytes a record: a block " + juce::String(off, 2)
                       + " us with the tap not wanted, " + juce::String(on, 2) + " us wanted; the record costs " + juce::String(on - off, 2)
                       + " us a block, " + juce::String(100.0 * (on - off) / period, 3) + " % of a core at 48 kHz and 128 samples ("
                       + juce::String(period, 1) + " us a block)");
            expect(frame->layers[0].voices > 0 && frame->layers[1].voices > 0, "both layers sound");

            // Its parts, alone: 32 rings each given a block, and 32 snapshots of two cycles of C2.
            {
                std::vector<TraceRing> rings(32);
                for (auto& ring : rings)
                    ring.prepare(rate);
                LiveTrace trace;
                std::array<float, 1024> wave {};
                for (std::size_t i = 0; i < wave.size(); ++i)
                    wave[i] = static_cast<float>(std::sin(0.01 * static_cast<double>(i)));
                const auto pushStart = std::chrono::steady_clock::now();
                constexpr int rounds = 2000;
                for (int r = 0; r < rounds; ++r)
                    for (auto& ring : rings)
                        ring.push(wave.data() + (r & 7) * block, block);
                const double pushUs = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - pushStart).count() / rounds;
                const auto snapStart = std::chrono::steady_clock::now();
                float sum = 0.0f;
                for (int r = 0; r < rounds; ++r)
                    for (auto& ring : rings)
                    {
                        ring.snapshot(TraceRing::spanFor(36, rate), trace);
                        sum += trace.peak;
                    }
                const double snapUs = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - snapStart).count() / rounds;
                logMessage("32 rings: a block's pushes " + juce::String(pushUs, 2) + " us, 32 snapshots " + juce::String(snapUs, 2)
                           + " us" + (sum < 0.0f ? "" : " "));
            }
        }
    }
};

static V3LiveTapCostTests v3LiveTapCostTests;
