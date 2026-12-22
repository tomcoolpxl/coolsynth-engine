#include <juce_core/juce_core.h>
#include <juce_dsp/juce_dsp.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

#include "synth/v3/Voice.h"

namespace
{
    using namespace coolsynth::synth::v3;
    using Wave = VaGenerator::Wave;

    constexpr double kRate = 48000.0;
    constexpr int kFftOrder = 13;
    constexpr int kFftSize = 1 << kFftOrder;

    float vaNorm(int param, float units)
    {
        return unitsToNormalised(VaGenerator::descriptor().params[static_cast<std::size_t>(param)], units);
    }

    float ladderNorm(int param, float units)
    {
        return unitsToNormalised(LadderProcessor::descriptor().params[static_cast<std::size_t>(param)], units);
    }

    GeneratorSettings vaGenerator(Wave wave, float level = 1.0f)
    {
        GeneratorSettings g;
        g.type = generatorType::va;
        g.p[VaGenerator::shape] = vaNorm(VaGenerator::shape, static_cast<float>(wave));
        g.p[VaGenerator::pulseWidth] = vaNorm(VaGenerator::pulseWidth, 0.5f);
        g.p[VaGenerator::unison] = vaNorm(VaGenerator::unison, 1.0f);
        g.p[VaGenerator::detune] = 0.0f;
        g.p[VaGenerator::spread] = 0.0f;
        g.p[VaGenerator::mix] = vaNorm(VaGenerator::mix, 0.67f);
        g.p[VaGenerator::randomPhase] = 0.0f;
        g.p[VaGenerator::sub] = 0.0f;
        g.level = level;
        return g;
    }

    ProcessorSettings ladder(float cutoffHz, float resonance)
    {
        ProcessorSettings p;
        p.type = processorType::ladder;
        p.p[LadderProcessor::cutoff] = ladderNorm(LadderProcessor::cutoff, cutoffHz);
        p.p[LadderProcessor::resonance] = ladderNorm(LadderProcessor::resonance, resonance);
        p.p[LadderProcessor::drive] = 0.0f;
        p.p[LadderProcessor::keyTrack] = 0.0f;
        p.p[LadderProcessor::mode] = 0.0f;
        p.p[LadderProcessor::bass] = ladderNorm(LadderProcessor::bass, 0.5f);
        return p;
    }

    Envelope::Parameters heldEnvelope()
    {
        Envelope::Parameters p;
        p.attack = 0.002f;
        p.decay = 0.1f;
        p.sustain = 1.0f;
        p.release = 0.01f;
        return p;
    }

    VoiceSettings basicSettings(Wave wave)
    {
        VoiceSettings s;
        s.generators[0] = vaGenerator(wave);
        s.envelopes = { heldEnvelope(), heldEnvelope(), heldEnvelope() };
        return s;
    }

    std::unique_ptr<Voice> makeVoice(std::uint32_t seed = 1)
    {
        auto voice = std::make_unique<Voice>();
        voice->prepare(kRate, seed);
        return voice;
    }

    NoteStart noteAt(int note, float velocity = 1.0f)
    {
        NoteStart n;
        n.note = note;
        n.velocity = velocity;
        return n;
    }

    struct Stereo
    {
        std::vector<float> left, right;
    };

    Stereo renderVoice(Voice& voice, const VoiceSettings& settings, int samples, const VoiceGlobals& globals = {})
    {
        Stereo out { std::vector<float>(static_cast<std::size_t>(samples), 0.0f), std::vector<float>(static_cast<std::size_t>(samples), 0.0f) };
        constexpr int block = 256;
        for (int start = 0; start < samples; start += block)
            voice.render(out.left.data() + start, out.right.data() + start, std::min(block, samples - start), settings, globals);
        return out;
    }

    void append(std::vector<float>& to, const std::vector<float>& from) { to.insert(to.end(), from.begin(), from.end()); }

    double measureFrequency(const std::vector<float>& x, std::size_t from, std::size_t to)
    {
        std::vector<double> crossings;
        for (std::size_t i = std::max<std::size_t>(from, 1); i < std::min(to, x.size()); ++i)
            if (x[i - 1] < 0.0f && x[i] >= 0.0f)
                crossings.push_back(static_cast<double>(i - 1) - static_cast<double>(x[i - 1]) / static_cast<double>(x[i] - x[i - 1]));
        if (crossings.size() < 2)
            return 0.0;
        return kRate / ((crossings.back() - crossings.front()) / static_cast<double>(crossings.size() - 1));
    }

    double cents(double measured, double target) { return 1200.0 * std::log2(measured / target); }

    float rms(const std::vector<float>& x, std::size_t from, std::size_t to)
    {
        double sum = 0.0;
        for (std::size_t i = from; i < to; ++i)
            sum += static_cast<double>(x[i]) * static_cast<double>(x[i]);
        return static_cast<float>(std::sqrt(sum / static_cast<double>(to - from)));
    }

    float maxStep(const std::vector<float>& x, std::size_t from, std::size_t to)
    {
        float step = 0.0f;
        for (std::size_t i = std::max<std::size_t>(from, 1); i < std::min(to, x.size()); ++i)
            step = std::max(step, std::abs(x[i] - x[i - 1]));
        return step;
    }

    float brightness(const std::vector<float>& x, std::size_t from, std::size_t to)
    {
        double diff = 0.0, level = 0.0;
        for (std::size_t i = from + 1; i < to; ++i)
        {
            const double d = static_cast<double>(x[i]) - static_cast<double>(x[i - 1]);
            diff += d * d;
            level += static_cast<double>(x[i]) * static_cast<double>(x[i]);
        }
        return static_cast<float>(std::sqrt(diff / std::max(level, 1.0e-30)));
    }

    std::vector<float> spectrum(const std::vector<float>& x, std::size_t skip)
    {
        std::vector<float> buffer(static_cast<std::size_t>(kFftSize) * 2, 0.0f);
        for (int i = 0; i < kFftSize; ++i)
            buffer[static_cast<std::size_t>(i)] = x[skip + static_cast<std::size_t>(i)];
        juce::dsp::WindowingFunction<float> window(static_cast<std::size_t>(kFftSize), juce::dsp::WindowingFunction<float>::blackmanHarris);
        window.multiplyWithWindowingTable(buffer.data(), static_cast<std::size_t>(kFftSize));
        juce::dsp::FFT fft(kFftOrder);
        fft.performFrequencyOnlyForwardTransform(buffer.data());
        buffer.resize(static_cast<std::size_t>(kFftSize / 2));
        return buffer;
    }

    float peakNear(const std::vector<float>& mags, double hz)
    {
        const int bin = static_cast<int>(std::round(hz * kFftSize / kRate));
        float peak = 0.0f;
        for (int b = std::max(1, bin - 4); b <= std::min(kFftSize / 2 - 1, bin + 4); ++b)
            peak = std::max(peak, mags[static_cast<std::size_t>(b)]);
        return peak;
    }

    float hzFor(float pitch) { return 440.0f * std::exp2((pitch - 69.0f) / 12.0f); }
}

class V3VoiceTests final : public juce::UnitTest
{
public:
    V3VoiceTests() : juce::UnitTest("V3 voice", "V3") {}

    void runTest() override
    {
        beginTest("a_note_plays_at_its_pitch_centred");
        {
            auto voice = makeVoice();
            voice->start(noteAt(69));
            const auto out = renderVoice(*voice, basicSettings(Wave::saw), 48000);
            const double hz = measureFrequency(out.left, 4800, out.left.size());
            expect(std::abs(cents(hz, 440.0)) < 1.0, "measured " + juce::String(hz, 3) + " Hz");
            float difference = 0.0f;
            for (std::size_t i = 0; i < out.left.size(); ++i)
                difference = std::max(difference, std::abs(out.left[i] - out.right[i]));
            expect(difference < 1.0e-6f);
        }

        beginTest("pitch_offsets_and_key_tracking");
        {
            auto settings = basicSettings(Wave::sine);
            settings.generators[0].pitchSemitones = 12.0f;
            auto up = makeVoice();
            up->start(noteAt(69));
            const auto octave = renderVoice(*up, settings, 24000);
            expect(std::abs(cents(measureFrequency(octave.left, 2400, octave.left.size()), 880.0)) < 1.0);

            settings.generators[0].pitchSemitones = 0.0f;
            settings.generators[0].keyTrack = false;
            auto fixed = makeVoice();
            fixed->start(noteAt(81));
            const auto untracked = renderVoice(*fixed, settings, 24000);
            expect(std::abs(cents(measureFrequency(untracked.left, 2400, untracked.left.size()), 261.6256)) < 1.0);
        }

        beginTest("mixer_levels_scale_each_generator");
        {
            auto settings = basicSettings(Wave::saw);
            auto full = makeVoice();
            full->start(noteAt(57));
            const auto a = renderVoice(*full, settings, 9600);
            settings.generators[0].level = 0.5f;
            auto half = makeVoice();
            half->start(noteAt(57));
            const auto b = renderVoice(*half, settings, 9600);
            const float db = 20.0f * std::log10(rms(b.left, 960, 9600) / rms(a.left, 960, 9600));
            expectWithinAbsoluteError(db, -6.0206f, 0.05f);
        }

        beginTest("ring_combine_gives_sum_and_difference_from_a_silent_modulator");
        {
            auto settings = basicSettings(Wave::sine);
            settings.generators[0].level = 0.0f;
            settings.generators[0].pitchSemitones = 7.0f;
            settings.generators[1] = vaGenerator(Wave::sine);
            settings.generators[1].combine = Combine::ring;
            settings.generators[1].combineAmount = 1.0f;
            auto voice = makeVoice();
            voice->start(noteAt(69));
            const auto out = renderVoice(*voice, settings, 4096 + kFftSize);
            const auto mags = spectrum(out.left, 4096);
            const double modulator = hzFor(76.0f);
            const float sum = peakNear(mags, 440.0 + modulator);
            const float difference = peakNear(mags, modulator - 440.0);
            expect(peakNear(mags, 440.0) / sum < 0.01f);
            expect(peakNear(mags, modulator) / sum < 0.01f);
            expect(difference / sum > 0.5f);
        }

        beginTest("sync_combine_locks_the_slave_to_the_master");
        {
            auto settings = basicSettings(Wave::saw);
            settings.generators[0].level = 0.0f;
            settings.generators[1] = vaGenerator(Wave::saw);
            settings.generators[1].pitchSemitones = 7.0f;
            settings.generators[1].combine = Combine::sync;
            auto voice = makeVoice();
            voice->start(noteAt(69));
            const auto out = renderVoice(*voice, settings, 4096 + kFftSize);
            const auto mags = spectrum(out.left, 4096);
            const float ratio = peakNear(mags, hzFor(76.0f)) / peakNear(mags, 440.0);
            logMessage("synced: free-running slave pitch vs master pitch " + juce::String(20.0f * std::log10(ratio), 1) + " dB");
            expect(ratio < 0.03f);
        }

        beginTest("fm_combine_adds_sidebands");
        {
            auto settings = basicSettings(Wave::sine);
            auto plain = makeVoice();
            plain->start(noteAt(69));
            const auto dry = spectrum(renderVoice(*plain, settings, 4096 + kFftSize).left, 4096);
            expect(peakNear(dry, 880.0) / peakNear(dry, 440.0) < 0.001f);

            settings.generators[0].level = 0.0f;
            settings.generators[1] = vaGenerator(Wave::sine);
            settings.generators[1].combine = Combine::fm;
            settings.generators[1].combineAmount = 0.5f;
            auto voice = makeVoice();
            voice->start(noteAt(69));
            const auto wet = spectrum(renderVoice(*voice, settings, 4096 + kFftSize).left, 4096);
            expect(peakNear(wet, 880.0) / peakNear(wet, 440.0) > 0.1f);
        }

        beginTest("ladder_in_p1_filters_and_env2_opens_it");
        {
            auto settings = basicSettings(Wave::saw);
            auto open = makeVoice();
            open->start(noteAt(45));
            const auto dry = renderVoice(*open, settings, 9600);

            settings.processors[0] = ladder(200.0f, 0.0f);
            auto closed = makeVoice();
            closed->start(noteAt(45));
            const auto filtered = renderVoice(*closed, settings, 9600);
            expect(brightness(filtered.left, 4800, 9600) < 0.5f * brightness(dry.left, 4800, 9600));

            Envelope::Parameters sweep;
            sweep.attack = 0.001f;
            sweep.decay = 0.3f;
            sweep.sustain = 0.0f;
            settings.envelopes[1] = sweep;
            settings.env2ToP1 = 0.5f;
            auto swept = makeVoice();
            swept->start(noteAt(45));
            const auto out = renderVoice(*swept, settings, 28800);
            const float early = brightness(out.left, 480, 2880);
            const float late = brightness(out.left, 24000, 26400);
            logMessage("env2 sweep brightness early " + juce::String(early, 3) + ", late " + juce::String(late, 3));
            expect(early > 2.0f * late);
        }

        envelopeTarget();

        beginTest("release_ends_the_voice_and_an_idle_voice_adds_nothing");
        {
            auto settings = basicSettings(Wave::saw);
            settings.envelopes[0].release = 0.02f;
            auto voice = makeVoice();
            voice->start(noteAt(60));
            renderVoice(*voice, settings, 4800);
            voice->release();
            expect(voice->isReleased());
            renderVoice(*voice, settings, 9600);
            expect(! voice->isActive());

            std::vector<float> left(512, 0.25f), right(512, 0.25f);
            voice->render(left.data(), right.data(), 512, settings, {});
            for (auto v : left)
                expectEquals(v, 0.25f);
        }

        beginTest("steal_fades_out_then_starts_the_new_note_without_a_step");
        {
            auto settings = basicSettings(Wave::sine);
            auto voice = makeVoice();
            voice->start(noteAt(57));
            std::vector<float> out;
            append(out, renderVoice(*voice, settings, 9600).left);
            const int stealSamples = static_cast<int>(std::lround(Voice::stealFadeSeconds * 48000.0)); // 5 ms (D170)
            voice->start(noteAt(69));
            expect(voice->isStealing());
            append(out, renderVoice(*voice, settings, stealSamples).left);
            expect(! voice->isStealing());
            expectEquals(voice->currentNote(), 69);
            append(out, renderVoice(*voice, settings, 9600).left);

            const float oldSteady = maxStep(out, 4800, 9600);
            const float newSteady = maxStep(out, 9600 + stealSamples + 4800, out.size());
            const float handover = maxStep(out, 9599, 9600 + stealSamples + 960);
            logMessage("steal: steady steps " + juce::String(oldSteady, 4) + " and " + juce::String(newSteady, 4)
                       + ", handover " + juce::String(handover, 4));
            expect(handover <= 1.1f * std::max(oldSteady, newSteady));
            expect(std::abs(cents(measureFrequency(out, out.size() - 4800, out.size()), 440.0)) < 1.0);
        }

        beginTest("release_during_a_handover_still_plays_and_ends");
        {
            auto settings = basicSettings(Wave::saw);
            auto voice = makeVoice();
            voice->start(noteAt(57));
            renderVoice(*voice, settings, 4800);
            voice->start(noteAt(69));
            voice->release(0.4f);
            expectEquals(voice->currentNote(), 69);
            renderVoice(*voice, settings, 24000);
            expect(! voice->isActive());
        }

        beginTest("type_change_while_held_crossfades");
        {
            auto settings = basicSettings(Wave::sine);
            auto voice = makeVoice();
            voice->start(noteAt(57));
            std::vector<float> out;
            append(out, renderVoice(*voice, settings, 9600).left);
            const float steady = maxStep(out, 4800, 9600);
            settings.generators[0].type = generatorType::off;
            append(out, renderVoice(*voice, settings, 4800).left);
            expectEquals(voice->generatorTypeForTesting(0), generatorType::off);
            expect(rms(out, 9600 + 480, out.size()) < 1.0e-6f);
            settings.generators[0].type = generatorType::va;
            append(out, renderVoice(*voice, settings, 4800).left);
            expect(maxStep(out, 9599, out.size()) <= 1.1f * steady);
            expect(rms(out, out.size() - 2400, out.size()) > 0.3f);
        }

        beginTest("glide_and_legato_move_pitch_in_constant_time");
        {
            auto settings = basicSettings(Wave::sine);
            settings.glideSeconds = 0.1f;
            auto voice = makeVoice();
            auto start = noteAt(69);
            start.glideFrom = 57;
            voice->start(start);
            renderVoice(*voice, settings, 2400);
            expectWithinAbsoluteError(voice->pitchForTesting(), 63.0f, 0.02f);
            renderVoice(*voice, settings, 3200);
            expectEquals(voice->pitchForTesting(), 69.0f);

            auto glideDown = noteAt(57);
            glideDown.glideFrom = 69;
            voice->legato(glideDown);
            renderVoice(*voice, settings, 2400);
            expectWithinAbsoluteError(voice->pitchForTesting(), 63.0f, 0.02f);
            expect(voice->ampLevel() >= 0.999f);

            voice->legato(noteAt(48)); // no glide source: slides over 2 ms (CoolSynth's D432, D433), 96 samples here
            renderVoice(*voice, settings, 32);
            expect(voice->pitchForTesting() > 48.0f && voice->pitchForTesting() < 62.9f); // from mid-glide, near 63
            renderVoice(*voice, settings, 96);
            expectEquals(voice->pitchForTesting(), 48.0f);
        }

        beginTest("glide_by_rate_takes_longer_for_a_wider_interval_and_may_be_slower_down"); // decision D126
        {
            auto settings = basicSettings(Wave::sine);
            settings.glideSeconds = 0.1f; // an octave in a tenth of a second
            settings.glideByRate = true;
            auto voice = makeVoice();
            auto up = noteAt(72);
            up.glideFrom = 60;
            voice->start(up);
            renderVoice(*voice, settings, 2400); // 50 ms: half the octave
            expectWithinAbsoluteError(voice->pitchForTesting(), 66.0f, 0.05f);
            renderVoice(*voice, settings, 2880);
            expectEquals(voice->pitchForTesting(), 72.0f);

            auto fifth = noteAt(79); // seven semitones: 7/12 of the time, so the same speed
            fifth.glideFrom = 72;
            voice->legato(fifth);
            renderVoice(*voice, settings, 2400);
            expectWithinAbsoluteError(voice->pitchForTesting(), 78.0f, 0.05f);
            renderVoice(*voice, settings, 960);
            expectEquals(voice->pitchForTesting(), 79.0f);

            settings.glideDownFactor = 2.0f; // down at half the speed
            auto down = noteAt(67);
            down.glideFrom = 79;
            voice->legato(down);
            renderVoice(*voice, settings, 2400); // 50 ms: three semitones, not six
            expectWithinAbsoluteError(voice->pitchForTesting(), 76.0f, 0.05f);
        }

        beginTest("local_and_global_sources");
        {
            auto settings = basicSettings(Wave::saw);
            VoiceGlobals globals;
            globals.sources.set(ModSource::wheel, 0.7f);
            auto voice = makeVoice();
            voice->start(noteAt(81, 0.6f));
            renderVoice(*voice, settings, 256, globals);
            const auto& sources = voice->sourcesForTesting();
            expectEquals(sources.get(ModSource::velocity), 0.6f);
            expectWithinAbsoluteError(sources.get(ModSource::key), 21.0f / 64.0f, 1.0e-6f);
            expect(std::abs(sources.get(ModSource::noteRandom)) <= 1.0f);
            expectEquals(sources.get(ModSource::env1), voice->ampLevel());
            expectEquals(sources.get(ModSource::wheel), 0.7f);
            voice->release(0.3f);
            renderVoice(*voice, settings, 32, globals);
            expectEquals(voice->sourcesForTesting().get(ModSource::releaseVelocity), 0.3f);
        }

        beginTest("drift_wanders_within_its_range_and_differs_per_voice");
        {
            auto settings = basicSettings(Wave::sine);
            settings.driftCents = 10.0f;
            auto a = makeVoice(1);
            auto b = makeVoice(2);
            a->start(noteAt(60));
            b->start(noteAt(60));
            float lowest = 1.0f, highest = -1.0f, largestGap = 0.0f;
            std::vector<float> scratch(256);
            for (int block = 0; block < 750; ++block) // 4 s
            {
                renderVoice(*a, settings, 256);
                renderVoice(*b, settings, 256);
                lowest = std::min(lowest, a->driftForTesting());
                highest = std::max(highest, a->driftForTesting());
                largestGap = std::max(largestGap, std::abs(a->driftForTesting() - b->driftForTesting()));
            }
            logMessage("drift range " + juce::String(lowest, 3) + " .. " + juce::String(highest, 3));
            expect(lowest >= -1.0f && highest <= 1.0f);
            expect(highest - lowest > 0.2f);
            expect(largestGap > 0.05f);
        }

        beginTest("a_note_on_a_silent_voice_uses_the_current_patch_from_its_first_sample");
        {
            // Regression: the envelopes used to start with the previous patch's times, because the
            // note began before the block read the new settings; after a preset change the first
            // note on every voice then sounded like the old preset.
            auto voice = makeVoice();
            auto slow = basicSettings(Wave::sine);
            slow.envelopes[0].attack = 0.5f;
            slow.envelopes[0].release = 0.01f;
            voice->start(noteAt(60));
            renderVoice(*voice, slow, 48000);
            voice->release();
            renderVoice(*voice, slow, 4800);
            expect(! voice->isActive());

            auto fast = basicSettings(Wave::sine);
            fast.envelopes[0].attack = 0.001f;
            voice->start(noteAt(60));
            renderVoice(*voice, fast, 96); // 2 ms
            expect(voice->ampLevel() > 0.99f, "the attack still runs at the previous patch's speed: amp " + juce::String(voice->ampLevel(), 3));
        }

        beginTest("voice_pan_shifts_the_image");
        {
            auto voice = makeVoice();
            auto start = noteAt(69);
            start.pan = -1.0f;
            voice->start(start);
            const auto out = renderVoice(*voice, basicSettings(Wave::saw), 4800);
            expect(rms(out.left, 480, 4800) > 0.3f);
            expect(rms(out.right, 480, 4800) < 1.0e-6f);
        }

        beginTest("amplifier_minimum_times_keep_onsets_and_cutoffs_soft");
        {
            auto settings = basicSettings(Wave::pulse);
            settings.envelopes[0].attack = 0.0f;
            settings.envelopes[0].release = 0.0f;
            auto voice = makeVoice();
            voice->start(noteAt(69));
            const auto onset = renderVoice(*voice, settings, 48);
            const float onsetStep = maxStep(onset.left, 0, onset.left.size());
            logMessage("largest step at a zero-attack onset: " + juce::String(onsetStep, 3));
            expect(onsetStep < 0.15f);

            auto sine = basicSettings(Wave::sine);
            sine.envelopes[0].release = 0.0f;
            auto held = makeVoice();
            held->start(noteAt(69));
            std::vector<float> out;
            append(out, renderVoice(*held, sine, 4800).left);
            held->release();
            append(out, renderVoice(*held, sine, 480).left);
            const float releaseStep = maxStep(out, 4799, out.size());
            logMessage("largest step at a zero-release cutoff: " + juce::String(releaseStep, 3));
            expect(releaseStep < 0.12f);
        }

        beginTest("a_released_voice_whose_recording_has_ended_frees_itself");
        {
            // TODO 10: a one-shot recording, the built-in strings two octaves up (one second), released after 0.2 s
            // into a 20 s release. Once the recording has ended and the voice has been silent 100 ms, it is free.
            auto sampled = [](bool loop)
            {
                VoiceSettings s;
                auto& g = s.generators[0];
                g.type = generatorType::sample;
                const auto& d = SampleGenerator::descriptor();
                for (int i = 0; i < d.usedParams; ++i)
                    g.p[static_cast<std::size_t>(i)] = unitsToNormalised(d.params[static_cast<std::size_t>(i)], d.params[static_cast<std::size_t>(i)].def);
                g.p[SampleGenerator::sample] = unitsToNormalised(d.params[SampleGenerator::sample], static_cast<float>(SampleBank::Sample::strings));
                g.p[SampleGenerator::loop] = loop ? 1.0f : 0.0f;
                g.p[SampleGenerator::start] = 0.0f;
                g.p[SampleGenerator::reverse] = 0.0f;
                g.level = 1.0f;
                auto envelope = heldEnvelope();
                envelope.release = 20.0f;
                s.envelopes = { envelope, envelope, envelope };
                return s;
            };
            // Seconds until the voice is free, or -1 if it still plays after `limit` seconds.
            auto freedAfter = [](const VoiceSettings& settings, float limit, std::vector<float>* output = nullptr)
            {
                auto voice = makeVoice();
                voice->start(noteAt(84));
                std::vector<float> out = renderVoice(*voice, settings, 9600).left;
                voice->release();
                for (int block = 0; block * 4800 < static_cast<int>(limit * kRate); ++block)
                {
                    append(out, renderVoice(*voice, settings, 4800).left);
                    if (! voice->isActive())
                    {
                        if (output != nullptr)
                            *output = out;
                        return static_cast<float>(out.size()) / static_cast<float>(kRate);
                    }
                }
                if (output != nullptr)
                    *output = out;
                return -1.0f;
            };

            std::vector<float> ended;
            const float oneShot = freedAfter(sampled(false), 5.0f, &ended);
            logMessage("a one-shot recording of one second, released at 0.2 s into 20 s: free after " + juce::String(oneShot, 2) + " s");
            expect(oneShot > 1.0f && oneShot < 1.3f, "free soon after the recording ends: " + juce::String(oneShot, 2) + " s");
            expectGreaterThan(rms(ended, 9600, 43200), 0.01f, "it played");

            expectEquals(freedAfter(sampled(true), 3.0f), -1.0f, "a loop never ends: the release plays out");

            auto singing = sampled(false);
            singing.processors[0] = ladder(1000.0f, 0.95f);
            expectEquals(freedAfter(singing, 3.0f), -1.0f, "a ladder past its oscillation point sings on its own");

            auto swept = sampled(false);
            swept.processors[0] = ladder(1000.0f, 0.5f);
            MatrixSlot route;
            route.source = ModSource::lfo1;
            route.destination = modDestination::processorParameter(0, LadderProcessor::resonance);
            route.amount = 0.5f;
            swept.matrix.add(route);
            expectEquals(freedAfter(swept, 3.0f), -1.0f, "a ladder whose resonance moves could start to sing");

            auto calm = sampled(false);
            calm.processors[0] = ladder(1000.0f, 0.3f);
            const float filtered = freedAfter(calm, 5.0f);
            expect(filtered > 1.0f && filtered < 1.4f, "a calm ladder rings down and lets the voice go: " + juce::String(filtered, 2) + " s");
        }

        beginTest("the_amplifier_reaches_full_level_within_its_attack");
        {
            // TODO 15: what comes out, not the envelope's own value: a sine's level, one cycle at a time (A4, 109
            // samples a cycle), reaches its held level by the programmed attack, and is not there long before.
            for (const float attack : { 0.010f, 0.050f, 0.200f })
            {
                auto settings = basicSettings(Wave::sine);
                settings.envelopes[0].attack = attack;
                settings.envelopes[0].decay = 0.1f;
                settings.envelopes[0].sustain = 1.0f;
                auto voice = makeVoice();
                voice->start(noteAt(69));
                const int attackSamples = static_cast<int>(attack * kRate);
                const auto out = renderVoice(*voice, settings, attackSamples + 24000).left;
                constexpr std::size_t cycle = 109; // 48000 / 440
                auto levelAt = [&](std::size_t end) { return rms(out, end - cycle, end); };
                const float held = levelAt(out.size());
                // The level of the cycle that ends a cycle after the attack, and of the one ending at half of it.
                const float atAttack = levelAt(static_cast<std::size_t>(attackSamples) + cycle);
                const float atHalf = levelAt(static_cast<std::size_t>(attackSamples / 2) + cycle / 2);
                logMessage("attack " + juce::String(attack * 1000.0f, 0) + " ms: "
                           + juce::String(20.0f * std::log10(atAttack / held), 2) + " dB a cycle after it, "
                           + juce::String(20.0f * std::log10(atHalf / held), 2) + " dB halfway");
                expect(held > 0.1f, "the note sounds");
                expect(20.0f * std::log10(atAttack / held) > -0.5f, "full level by the attack's end");
                expect(20.0f * std::log10(atHalf / held) < -1.0f, "not full long before it");
            }
        }
    }

private:
    // EG int's Target (CoolSynth's D582; 0.31.0's three): Cutoff (every filter), Pitch (every source), C + P; 1 is 48
    // semitones.
    void envelopeTarget()
    {
        const auto hzOf = [](const VoiceSettings& settings, int note)
        {
            auto voice = makeVoice();
            voice->start(noteAt(note));
            const auto out = renderVoice(*voice, settings, 48000);
            return measureFrequency(out.left, 9600, out.left.size());
        };

        beginTest("eg_target_pitch_moves_every_source_cutoff_no_pitch");
        {
            auto settings = basicSettings(Wave::sine); // Env 2 held at 1: EG int 50 % is 12 semitones (the curve, 0.23.0)
            settings.env2ToP1 = 0.5f;
            settings.env2Target = env2Target::cutoff;
            expect(std::abs(cents(hzOf(settings, 57), 220.0)) < 2.0, "Cutoff: the pitch stays");
            settings.env2Target = env2Target::pitch;
            expect(std::abs(cents(hzOf(settings, 57), 440.0)) < 2.0, "Pitch: source 1 an octave up");
            settings.env2Target = env2Target::cutoffPitch;
            expect(std::abs(cents(hzOf(settings, 57), 440.0)) < 2.0, "C + P: source 1 an octave up");
            settings.generators[0].level = 0.0f;
            settings.generators[1] = vaGenerator(Wave::sine);
            expect(std::abs(cents(hzOf(settings, 57), 440.0)) < 2.0, "C + P: source 2 an octave up");
            settings.env2Target = env2Target::pitch;
            expect(std::abs(cents(hzOf(settings, 57), 440.0)) < 2.0, "Pitch: source 2 an octave up too");
            settings.generators[1].keyTrack = false; // a source that does not follow the keys moves as well
            settings.env2Target = env2Target::cutoff;
            const double fixedHz = hzOf(settings, 57);
            settings.env2Target = env2Target::pitch;
            expect(std::abs(cents(hzOf(settings, 57), 2.0 * fixedHz)) < 2.0, "Pitch: an untracked source an octave up");
            settings.env2ToP1 = -0.5f;
            settings.generators[1].keyTrack = true;
            expect(std::abs(cents(hzOf(settings, 57), 110.0)) < 2.0, "negative EG int: an octave down");
        }

        beginTest("eg_target_pitch_leaves_the_cutoff_where_it_is");
        {
            auto withTarget = basicSettings(Wave::saw);
            withTarget.processors[0] = ladder(400.0f, 0.0f);
            withTarget.env2ToP1 = 0.5f;
            withTarget.env2Target = env2Target::pitch;
            auto reference = basicSettings(Wave::saw);
            reference.processors[0] = ladder(400.0f, 0.0f);
            reference.generators[0].pitchSemitones = 12.0f;
            const auto levelOf = [](const VoiceSettings& s)
            {
                auto voice = makeVoice();
                voice->start(noteAt(33));
                const auto out = renderVoice(*voice, s, 28800);
                return rms(out.left, 9600, 28800);
            };
            const float a = levelOf(withTarget), b = levelOf(reference);
            logMessage("Pitch target through a 400 Hz ladder " + juce::String(20.0f * std::log10(a / b), 3) + " dB from the same note set an octave up");
            expect(std::abs(20.0f * std::log10(a / b)) < 0.2f, "the cutoff not moved");
        }

        beginTest("eg_int_at_zero_is_silent_on_every_target");
        {
            auto settings = basicSettings(Wave::saw);
            settings.generators[1] = vaGenerator(Wave::saw, 0.5f);
            settings.generators[1].pitchSemitones = 7.0f;
            settings.processors[0] = ladder(800.0f, 0.3f);
            Envelope::Parameters sweep;
            sweep.attack = 0.01f;
            sweep.decay = 0.2f;
            sweep.sustain = 0.2f;
            settings.envelopes[1] = sweep;
            settings.env2ToP1 = 0.0f;
            std::vector<float> first;
            for (int target = 0; target < env2Target::count; ++target)
            {
                settings.env2Target = target;
                auto voice = makeVoice();
                voice->start(noteAt(48));
                const auto out = renderVoice(*voice, settings, 24000);
                if (target == 0)
                    first = out.left;
                else
                {
                    int differ = 0;
                    for (std::size_t i = 0; i < out.left.size(); ++i)
                        differ += out.left[i] != first[i] ? 1 : 0;
                    expectEquals(differ, 0, "EG int 0: target " + juce::String(target) + " the same as Cutoff, sample for sample");
                }
            }
        }

        beginTest("eg_target_switched_under_a_note_glides_without_a_step_and_plays_the_same_twice");
        {
            auto settings = basicSettings(Wave::sine);
            settings.env2ToP1 = 0.5f;
            std::array<std::vector<float>, 2> runs;
            for (auto& run : runs)
            {
                settings.env2Target = env2Target::cutoff;
                auto voice = makeVoice();
                voice->start(noteAt(57));
                append(run, renderVoice(*voice, settings, 9600).left);
                settings.env2Target = env2Target::pitch;
                append(run, renderVoice(*voice, settings, 9600).left);
            }
            const auto& out = runs[0];
            expect(runs[0] == runs[1], "the same twice, sample for sample");
            const double during = measureFrequency(out, 9600, 9600 + 480);
            const double after = measureFrequency(out, 14400, out.size());
            logMessage("switched to Pitch: " + juce::String(during, 1) + " Hz over its first 10 ms, " + juce::String(after, 1) + " Hz after");
            expect(during > 240.0 && during < 420.0, "it glides: " + juce::String(during, 1) + " Hz");
            expect(std::abs(cents(after, 440.0)) < 2.0, "then an octave up");
            const float steady = maxStep(out, 14400, out.size());
            const float across = maxStep(out, 9000, 10600);
            expect(across <= steady * 1.02f, "no step where it switched: " + juce::String(across, 5) + " against " + juce::String(steady, 5));
        }

        beginTest("eg_int_towards_pitch_follows_its_square_law");
        {
            // CoolSynth 0.23.0: semitones = 48 x EG int x |EG int|, measured at five settings (Env 2 held at 1)
            auto settings = basicSettings(Wave::sine);
            settings.env2Target = env2Target::pitch;
            for (const float amount : { 0.1f, 0.25f, 0.5f, 0.75f, -0.5f })
            {
                settings.env2ToP1 = amount;
                const double heard = cents(hzOf(settings, 45), 110.0);
                const double wanted = 4800.0 * static_cast<double>(amount) * std::abs(static_cast<double>(amount));
                logMessage("EG int " + juce::String(amount * 100.0f, 0) + " %: " + juce::String(heard, 1) + " cents (" + juce::String(wanted, 1) + " wanted)");
                expect(std::abs(heard - wanted) < 3.0, "the square law at " + juce::String(amount));
            }
            expectEquals(egIntPitchCurve(0.5f), 0.25f, "a half is a quarter");
            expectEquals(egIntPitchCurve(-0.5f), -0.25f, "the sign kept");
        }

        const auto tailOf = [](VoiceSettings s, int target)
        {
            s.env2Target = target;
            auto voice = makeVoice();
            voice->start(noteAt(33));
            const auto out = renderVoice(*voice, s, 28800);
            return std::vector<float>(out.left.begin() + 9600, out.left.end());
        };

        beginTest("eg_target_cutoff_and_pitch_moves_both_with_one_amount");
        {
            // C + P: the cutoff as Cutoff moves it and every source's pitch as Pitch moves it (0.31.0)
            auto filtered = basicSettings(Wave::saw);
            filtered.processors[0] = ladder(400.0f, 0.0f);
            filtered.env2ToP1 = 0.3f;
            const auto pitchAlone = tailOf(filtered, env2Target::pitch);
            const auto both = tailOf(filtered, env2Target::cutoffPitch);
            const float opened = rms(both, 0, both.size()), closed = rms(pitchAlone, 0, pitchAlone.size());
            logMessage("C + P through a 400 Hz ladder: " + juce::String(20.0f * std::log10(opened / closed), 2) + " dB over Pitch alone");
            expect(opened > 1.1f * closed, "the cutoff opened");
            auto sine = basicSettings(Wave::sine);
            sine.env2ToP1 = 0.5f;
            sine.env2Target = env2Target::cutoffPitch;
            expect(std::abs(cents(hzOf(sine, 57), 440.0)) < 2.0, "and the pitch an octave up");
        }

        beginTest("eg_target_cutoff_moves_every_filter_with_a_cutoff_and_nothing_else");
        {
            // 0.31.0: Cutoff moves the cutoff of every filter slot of the layer (Ladder, SVF, Diode), not only slot 1's
            auto settings = basicSettings(Wave::saw);
            settings.processors[0] = ladder(20000.0f, 0.0f); // wide open: the second filter decides the level
            settings.processors[1] = ladder(400.0f, 0.0f);
            settings.env2ToP1 = 0.3f;
            auto still = settings;
            still.env2ToP1 = 0.0f;
            const auto moved = tailOf(settings, env2Target::cutoff), plain = tailOf(still, env2Target::cutoff);
            const float opened = rms(moved, 0, moved.size()), closed = rms(plain, 0, plain.size());
            logMessage("Cutoff on filter slot 2: " + juce::String(20.0f * std::log10(opened / closed), 2) + " dB over EG int 0");
            expect(opened > 1.1f * closed, "slot 2's cutoff opened");

            // a slot without a cutoff in slot 1 (a Drive, whose first setting EG int moved before 0.31.0) is not moved:
            // the same sound as EG int 0, sample for sample
            auto noFilter = basicSettings(Wave::saw);
            noFilter.processors[0].type = processorType::drive;
            noFilter.env2ToP1 = 0.6f;
            auto noFilterStill = noFilter;
            noFilterStill.env2ToP1 = 0.0f;
            expect(tailOf(noFilter, env2Target::cutoff) == tailOf(noFilterStill, env2Target::cutoff), "no filter: nothing moves");
        }

        beginTest("velocity_to_cutoff_moves_every_filter_with_a_cutoff_and_nothing_else");
        {
            // CoolSynth 0.34.0 (D664): Velocity to Cutoff opens every Ladder, SVF and Diode of the layer, in any slot,
            // as Env Amount does; before, it moved slot 1's first parameter whatever its type and never slots 2 and 3
            auto settings = basicSettings(Wave::saw);
            settings.processors[0] = ladder(20000.0f, 0.0f); // wide open: the second filter decides the level
            settings.processors[1] = ladder(400.0f, 0.0f);
            settings.env2ToP1 = 0.0f;
            settings.velocityToP1 = 0.3f;
            auto still = settings;
            still.velocityToP1 = 0.0f;
            const auto moved = tailOf(settings, env2Target::cutoff), plain = tailOf(still, env2Target::cutoff);
            const float opened = rms(moved, 0, moved.size()), closed = rms(plain, 0, plain.size());
            logMessage("Velocity to Cutoff on filter slot 2: " + juce::String(20.0f * std::log10(opened / closed), 2) + " dB over 0");
            expect(opened > 1.1f * closed, "slot 2's cutoff opened");

            // a Crusher in slot 1 (its first setting, Bits, moved before) is not moved: the same sound as 0, sample for
            // sample
            auto crushed = basicSettings(Wave::saw);
            auto& crusher = crushed.processors[0];
            crusher.type = processorType::crusher;
            const auto& d = ProcessorSlot::descriptorFor(processorType::crusher);
            for (int i = 0; i < d.usedParams; ++i)
                crusher.p[static_cast<std::size_t>(i)] = unitsToNormalised(d.params[static_cast<std::size_t>(i)], d.params[static_cast<std::size_t>(i)].def);
            crushed.env2ToP1 = 0.0f;
            crushed.velocityToP1 = 0.8f;
            auto crushedStill = crushed;
            crushedStill.velocityToP1 = 0.0f;
            const auto crushedOut = tailOf(crushed, env2Target::cutoff);
            expect(rms(crushedOut, 0, crushedOut.size()) > 0.01f, "the crushed note sounds");
            expect(crushedOut == tailOf(crushedStill, env2Target::cutoff), "a Crusher in slot 1: nothing moves");
        }
    }
};

static V3VoiceTests v3VoiceTests;
