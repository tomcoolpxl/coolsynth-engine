#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <span>
#include <utility>

#include <juce_core/juce_core.h>

#include "Module.h"
#include "SampleGenerator.h"
#include "LiveBuffer.h"
#include "Samples.h"
#include "UserLibrary.h"

/*
    V3 grain generator (docs/design/DESIGN_V3.md section 3.1; docs/design/REQUIREMENTS_V3.md: source, density, size,
    pitch spray, position scan, freeze).

    A cloud of up to twelve grains read from one of the factory samples (Samples.h), or from the
    user's own sample when the slot names a file (UserLibrary.h, decision D137: its first minute,
    its root note's pitch at its own speed; silent while it loads). Density is
    how many grains start each second and Size how long each lasts; every grain is a short piece
    of the sample under a smooth window, read at the note's pitch (C4 is the sample's own), and
    placed somewhere in the stereo field (Spread). Position is where in the sample the grains
    come from. Scan moves that spot through the sample on its own, at that many times the
    sample's speed: 1 plays the sample through in grains, 0 freezes the cloud on one spot,
    negative values run backwards. Spray scatters each grain's start around the spot (up to a
    second either way) and loosens the grains' timing; at 0 the grains fall on a strict grid,
    which at high densities is heard as a tone of its own. Pitch Spray detunes each grain at
    random, a few cents at small settings and up to an octave either way at full.

    With combine Live (decision D139) the grains come instead from the generator just before this
    slot, as it plays: the voice records its last second (LiveBuffer.h) and the cloud reads that.

    The level follows the square root of the overlap, so thin and thick clouds are about as
    loud. A new note starts its scan at Position; grains already sounding in a retriggered voice
    finish. A new note's cloud starts full: with the grains a running cloud would be playing at
    that moment, each partway through its window and rising over 5 ms, so the note speaks at the
    cloud's level at once rather than one grain's rise later. The output is stereo and two
    samples late like every generator; the next generator's combine input gets the sum of both
    sides.
*/
namespace coolsynth::synth::v3
{
    class GrainGenerator final
    {
    public:
        enum Param : int { sample = 0, position, scan, size, density, spray, pitchSpray, spread, paramCount };
        static constexpr int maxGrains = 12;
        static constexpr int latencySamples = generatorLatencySamples;
        static constexpr double sprayFrames = SampleBank::sourceRate; // a second either way at full Spray
        static constexpr double pitchSpraySemitones = 12.0;

        static const ModuleDescriptor& descriptor()
        {
            static const ModuleDescriptor d {
                "Grain", 3,
                {{ { "sample",  "Sample",      0.0f,  static_cast<float>(SampleBank::sampleCount - 1), 0.0f, Skew::linear, Unit::choice, false, SampleBank::optionNames },
                   { "pos",     "Position",    0.0f,  1.0f,   0.2f,   Skew::linear,      Unit::percent,      true },
                   { "scan",    "Scan",        -2.0f, 2.0f,   0.25f,  Skew::linear,      Unit::generic,      true },
                   { "size",    "Size",        10.0f, 500.0f, 120.0f, Skew::logarithmic, Unit::milliseconds, true },
                   { "density", "Density",     1.0f,  80.0f,  20.0f,  Skew::logarithmic, Unit::generic,      true },
                   { "spray",   "Spray",       0.0f,  1.0f,   0.3f,   Skew::linear,      Unit::percent,      true },
                   { "pitch",   "Pitch Spray", 0.0f,  1.0f,   0.0f,   Skew::linear,      Unit::percent,      true },
                   { "spread",  "Spread",      0.0f,  1.0f,   0.7f,   Skew::linear,      Unit::percent,      true } }},
                paramCount };
            return d;
        }

        static std::size_t memoryFloats(double, int maxSubBlock) { return 3u * static_cast<std::size_t>(std::max(1, maxSubBlock)); }

        void prepare(double newSampleRate, int maxSubBlock, SlotMemory& memory) noexcept
        {
            sampleRate = std::max(1000.0, newSampleRate);
            fadeStep = static_cast<float>(1.0 / (0.005 * sampleRate));
            bank = &SampleBank::instance();
            const auto n = static_cast<std::size_t>(std::max(1, maxSubBlock));
            signalTrack = memory.take(n);
            sumLeft = memory.take(n);
            sumRight = memory.take(n);
            // Its own sequence from the slot's seed (no global count: D162 rule 3).
            rng = (memory.seed() + 1u) * 2654435761u ^ 0x6A09E667u;
            if (rng == 0)
                rng = 1;
            rngStart = rng;
            reset();
        }

        /** Back to the random numbers it was prepared with: a defined start (D222). Not per note: a note's reset keeps
            them running, so every note differs. */
        void reseed() noexcept { rng = rngStart; }

        void reset() noexcept
        {
            for (auto& g : grains)
                g.active = false;
            grainSource = nullptr;
            liveMode = false;
            std::fill(signalTrack.begin(), signalTrack.end(), 0.0f);
            untilNext = 0.0;
            scanFrames = 0.0;
            fillCloud = false;
            ringLeft.fill(0.0f);
            ringRight.fill(0.0f);
            cursor = 0;
            input = {};
        }

        void noteOn(const NoteContext&) noexcept
        {
            scanFrames = 0.0;
            untilNext = 0.0;
            fillCloud = true;
        }

        void setLink(const GeneratorLink& in) noexcept { input = in; }
        [[nodiscard]] GeneratorLink link() const noexcept { return { signalTrack.data(), nullptr }; }

        [[nodiscard]] double scanFramesForTesting() const noexcept { return scanFrames; }
        [[nodiscard]] int activeGrainsForTesting() const noexcept
        {
            return static_cast<int>(std::count_if(grains.begin(), grains.end(), [](const Grain& g) { return g.active; }));
        }

        void process(float* left, float* right, int numSamples, const SlotParams& params) noexcept
        {
            if (params.combine == Combine::live && params.live != nullptr)
            {
                processLive(left, right, numSamples, params, *params.live);
                return;
            }
            if (liveMode)
            {
                // Grains reading the live recording fade out over 5 ms: the source is a sample again.
                fadeOutGrains();
                liveMode = false;
            }

            // The user's own sample when the slot names one. Grains still reading a source that was swapped or let go
            // fade out over 5 ms, reading it meanwhile: a file no slot names stays in memory for seconds (UserLibrary).
            const UserGrainSource* user = params.userSound >= 0 ? UserLibrary::instance().grains(params.userSound) : nullptr;
            if (user != grainSource)
            {
                fadeOutGrains();
                grainSource = user;
            }
            const bool silent = params.userSound >= 0 && user == nullptr;
            const double frames = user != nullptr ? static_cast<double>(user->length) : static_cast<double>(SampleBank::length);
            const double sourceRate = user != nullptr ? user->rate : SampleBank::sourceRate;
            // Tune Auto: the user's file at the note found in it, else at its own root.
            const double rootHz = user == nullptr ? SampleBank::rootHz
                                : params.userRootNote >= 0.0f ? 440.0 * std::exp2((static_cast<double>(params.userRootNote) - 69.0) / 12.0)
                                                              : user->rootHz;

            const int n = std::min(numSamples, static_cast<int>(sumLeft.size()));
            const int which = juce::jlimit(0, SampleBank::sampleCount - 1, static_cast<int>(std::lround(params.p[sample])));
            const double ratio = juce::jlimit(1.0 / 64.0, 16.0, static_cast<double>(params.frequencyHz) / rootHz);
            const double framesPerSample = sourceRate / sampleRate;

            const double sizeSamples = std::max(32.0, 0.001 * juce::jlimit(10.0, 500.0, static_cast<double>(params.p[size])) * sampleRate);
            const double interval = sampleRate / juce::jlimit(1.0, 80.0, static_cast<double>(params.p[density]));
            const double sprayAmount = juce::jlimit(0.0, 1.0, static_cast<double>(params.p[spray]));
            const double pitchAmount = juce::jlimit(0.0, 1.0, static_cast<double>(params.p[pitchSpray]));
            const float spreadAmount = juce::jlimit(0.0f, 1.0f, params.p[spread]);
            const double spot = juce::jlimit(0.0, 1.0, static_cast<double>(params.p[position])) * frames;

            // Overlapping grains add in power, and the window's mean square is 0.41: the level follows the
            // root of the overlap. A thin cloud's single grains are left at the sample's own level.
            const double overlap = std::min(static_cast<double>(maxGrains), sizeSamples / interval);
            const float level = static_cast<float>(std::min(1.0, 0.9 / std::sqrt(0.41 * overlap)));

            std::fill_n(sumLeft.begin(), n, 0.0f);
            std::fill_n(sumRight.begin(), n, 0.0f);

            // A grain from `from` (before the scan's share), starting at `offset` in this block.
            auto start = [&](Grain& g, int offset, double from)
            {
                const double detune = pitchAmount * pitchAmount * pitchSpraySemitones * nextBipolar();
                const double grainRatio = ratio * std::exp2(detune / 12.0);
                const double scatter = sprayAmount * sprayAmount * sprayFrames * (sourceRate / SampleBank::sourceRate) * nextBipolar();
                from += scatter;
                from -= frames * std::floor(from / frames);

                g.active = true;
                g.fading = false;
                g.rising = false;
                g.offset = offset;
                g.frame = from;
                g.frames = frames;
                g.step = grainRatio * framesPerSample;
                g.data = user != nullptr ? user->data(SampleBank::levelFor(grainRatio)) : bank->data(which, SampleBank::levelFor(grainRatio));
                g.phase = 0.0f;
                g.phaseStep = static_cast<float>(1.0 / sizeSamples);
                const float pan = juce::jlimit(-1.0f, 1.0f, params.pan + spreadAmount * static_cast<float>(nextBipolar()));
                const float angle = (pan + 1.0f) * 0.25f * juce::MathConstants<float>::pi;
                g.gainLeft = level * std::cos(angle);
                g.gainRight = level * std::sin(angle);
            };

            // A new note's cloud starts full (TODO 58, D423): the grains a running cloud would be playing at the key,
            // each as far through its window and its reading as it would be, rising over 5 ms. The note speaks at the
            // cloud's own level at once instead of after one grain's rise (10.7 ms to a tenth at the default Size).
            // A cloud thinner than one grain at a time has none; a voice whose grains still sound is left as it is.
            if (std::exchange(fillCloud, false) && ! silent && std::none_of(grains.begin(), grains.end(), [](const Grain& g) { return g.active; }))
            {
                double elapsed = 0.0;
                for (int k = 1; k < maxGrains; ++k) // the grain on the key's own sample comes from the loop below
                {
                    elapsed += std::max(1.0, interval * (1.0 + 0.5 * sprayAmount * nextBipolar()));
                    Grain* g = elapsed < sizeSamples ? freeGrain() : nullptr;
                    if (g == nullptr)
                        break;
                    start(*g, 0, spot + scanFrames - elapsed * params.p[scan] * framesPerSample);
                    g->frame += elapsed * g->step;
                    g->frame -= frames * std::floor(g->frame / frames);
                    g->phase = static_cast<float>(elapsed / sizeSamples);
                    g->rising = true;
                    g->rise = 0.0f;
                }
            }

            // Start this block's grains, each at its own sample.
            while (untilNext < static_cast<double>(n))
            {
                const int offset = std::max(0, static_cast<int>(untilNext));
                if (Grain* g = silent ? nullptr : freeGrain())
                    start(*g, offset, spot + scanFrames + static_cast<double>(offset) * params.p[scan] * framesPerSample);
                // Spray loosens the grid: the next grain comes up to half an interval early or late.
                untilNext += std::max(1.0, interval * (1.0 + 0.5 * sprayAmount * nextBipolar()));
            }
            untilNext -= static_cast<double>(n);

            renderGrains(n, liveSource);

            scanFrames += static_cast<double>(n) * juce::jlimit(-2.0, 2.0, static_cast<double>(params.p[scan])) * framesPerSample;
            scanFrames -= frames * std::floor(scanFrames / frames);

            finish(left, right, numSamples, n, params);
        }

    private:
        /**
            Live (decision D139): the grains come from the voice's recording of the generator before this one.
            Position is how far back they reach, from a grain's length behind now to a second ago; Scan at 0
            freezes the recording, any other value keeps it running. The source already sounds the note, so
            only the slot's own transposition (octave, semitone, fine, pitch modulation) moves the grains.
        */
        void processLive(float* left, float* right, int numSamples, const SlotParams& params, LiveBuffer& live) noexcept
        {
            if (! liveMode)
            {
                fadeOutGrains(); // grains reading a sample fade out over 5 ms: the source is the recording now
                liveMode = true;
                grainSource = nullptr;
            }
            liveSource = &live;
            fillCloud = false; // the recording starts with the note: there is nothing earlier to fill a cloud from
            const int n = std::min(numSamples, static_cast<int>(sumLeft.size()));
            const bool frozen = std::abs(params.p[scan]) < 0.01f;
            if (! frozen)
                live.record(input.signal, numSamples);

            const double frames = live.frames();
            const double framesPerSample = live.sampleRate() / sampleRate;
            const double ratio = std::exp2(juce::jlimit(-48.0, 48.0, static_cast<double>(params.pitchSemitones)) / 12.0);
            const double sizeSamples = std::max(32.0, 0.001 * juce::jlimit(10.0, 500.0, static_cast<double>(params.p[size])) * sampleRate);
            const double interval = sampleRate / juce::jlimit(1.0, 80.0, static_cast<double>(params.p[density]));
            const double sprayAmount = juce::jlimit(0.0, 1.0, static_cast<double>(params.p[spray]));
            const double pitchAmount = juce::jlimit(0.0, 1.0, static_cast<double>(params.p[pitchSpray]));
            const float spreadAmount = juce::jlimit(0.0f, 1.0f, params.p[spread]);
            const double overlap = std::min(static_cast<double>(maxGrains), sizeSamples / interval);
            const float level = static_cast<float>(std::min(1.0, 0.9 / std::sqrt(0.41 * overlap)));

            // A grain must not catch up with the recording: it starts at least as far back as it reads in its life. Frozen,
            // Position counts from the newest frame as before, but no grain starts nearer than it reads either: there the
            // newest frame meets the oldest, a second earlier, and a grain read across them stepped (M10).
            const double fastest = ratio * std::exp2(pitchAmount * pitchAmount * pitchSpraySemitones / 12.0);
            const double room = frames - 4.0;
            const double nearest = std::min(room, sizeSamples * framesPerSample * std::max(1.0, fastest) + 4.0);
            const double ahead = frozen ? std::min(room, 4.0) : nearest;
            const double reach = std::max(0.0, room - ahead);
            const double back = ahead + juce::jlimit(0.0, 1.0, static_cast<double>(params.p[position])) * reach;

            std::fill_n(sumLeft.begin(), n, 0.0f);
            std::fill_n(sumRight.begin(), n, 0.0f);

            while (untilNext < static_cast<double>(n))
            {
                const int offset = std::max(0, static_cast<int>(untilNext));
                if (Grain* g = freeGrain())
                {
                    const double detune = pitchAmount * pitchAmount * pitchSpraySemitones * nextBipolar();
                    const double grainRatio = ratio * std::exp2(detune / 12.0);
                    const double distance = juce::jlimit(nearest, room, back + sprayAmount * sprayAmount * 0.5 * reach * nextBipolar());
                    // The recording's newest frame is at the end of this block; a grain starting earlier in it starts further back.
                    double from = static_cast<double>(live.writePosition()) - static_cast<double>(n - offset) * framesPerSample - distance;
                    from -= frames * std::floor(from / frames);

                    g->active = true;
                    g->fading = false;
                    g->rising = false;
                    g->offset = offset;
                    g->frame = from;
                    g->frames = frames;
                    g->step = grainRatio * framesPerSample;
                    g->data = nullptr;
                    g->level = SampleBank::levelFor(grainRatio);
                    g->phase = 0.0f;
                    g->phaseStep = static_cast<float>(1.0 / sizeSamples);
                    const float pan = juce::jlimit(-1.0f, 1.0f, params.pan + spreadAmount * static_cast<float>(nextBipolar()));
                    const float angle = (pan + 1.0f) * 0.25f * juce::MathConstants<float>::pi;
                    g->gainLeft = level * std::cos(angle);
                    g->gainRight = level * std::sin(angle);
                }
                untilNext += std::max(1.0, interval * (1.0 + 0.5 * sprayAmount * nextBipolar()));
            }
            untilNext -= static_cast<double>(n);

            renderGrains(n, &live);
            finish(left, right, numSamples, n, params);
        }

        /** Every sounding grain into this block's sums: a sample's grains from their data, the live recording's from
            `live` (when there is none, they end). A fading grain falls to silence over 5 ms. */
        void renderGrains(int n, const LiveBuffer* live) noexcept
        {
            for (auto& g : grains)
            {
                if (! g.active)
                    continue;
                if (g.data == nullptr && live == nullptr)
                {
                    g.active = false;
                    continue;
                }
                for (int s = g.offset; s < n; ++s)
                {
                    float v;
                    if (g.data != nullptr)
                    {
                        const int index = static_cast<int>(g.frame);
                        v = SampleGenerator::hermite(g.data + index, static_cast<float>(g.frame - index));
                    }
                    else
                        v = live->read(g.level, g.frame);
                    // A smooth bump, close to a Hann window and far cheaper: (4 x (1 - x)) squared.
                    const float bump = 4.0f * g.phase * (1.0f - g.phase);
                    float windowed = v * bump * bump;
                    if (g.rising)
                    {
                        // a grain a new note's cloud starts with, already partway through its window (process)
                        windowed *= g.rise;
                        g.rise += fadeStep;
                        g.rising = g.rise < 1.0f;
                    }
                    if (g.fading)
                    {
                        windowed *= g.fade;
                        g.fade -= fadeStep;
                    }
                    sumLeft[static_cast<std::size_t>(s)] += windowed * g.gainLeft;
                    sumRight[static_cast<std::size_t>(s)] += windowed * g.gainRight;

                    g.frame += g.step;
                    if (g.frame >= g.frames)
                        g.frame -= g.frames;
                    g.phase += g.phaseStep;
                    if (g.phase >= 1.0f || (g.fading && g.fade <= 0.0f))
                    {
                        g.active = false;
                        break;
                    }
                }
                g.offset = 0;
            }
        }

        /** The sounding grains' source is going: they fade out over 5 ms, reading it meanwhile. */
        void fadeOutGrains() noexcept
        {
            for (auto& g : grains)
                if (g.active && ! g.fading)
                {
                    g.fading = true;
                    g.fade = 1.0f;
                }
        }

        /** The block's sums out, two samples late, with the previous generator's ring or AM on them. */
        void finish(float* left, float* right, int numSamples, int n, const SlotParams& params) noexcept
        {
            // The amount ramps across the sub-block from the last one's (audit L3, combineAmountRamp).
            const SubBlockRamp amountRamp = combineAmountRamp(params, numSamples);
            const bool useRing = params.combine == Combine::ring && input.signal != nullptr;
            const bool useAm = params.combine == Combine::am && input.signal != nullptr;
            for (int s = 0; s < numSamples; ++s)
            {
                const unsigned int now = cursor & 3u;
                ringLeft[now] = s < n ? sumLeft[static_cast<std::size_t>(s)] : 0.0f;
                ringRight[now] = s < n ? sumRight[static_cast<std::size_t>(s)] : 0.0f;
                const unsigned int delayed = (cursor + 2u) & 3u;
                float outLeft = ringLeft[delayed], outRight = ringRight[delayed];
                ++cursor;

                if (useRing || useAm)
                {
                    const float m = input.signal[s];
                    const float amountNow = amountRamp.at(s);
                    const float k = useRing ? 1.0f - amountNow + amountNow * m : 1.0f - 0.5f * amountNow * (1.0f - m);
                    outLeft *= k;
                    outRight *= k;
                }
                left[s] = outLeft;
                right[s] = outRight;
                signalTrack[static_cast<std::size_t>(s)] = 0.7071f * (outLeft + outRight);
            }
        }

        struct Grain
        {
            bool active = false;
            int offset = 0;        // where in the current block it begins
            double frame = 0.0;    // in source frames
            double step = 0.0;
            double frames = 0.0;   // its source's length, where it wraps
            const float* data = nullptr; // a sample's band level, or null when reading the live recording
            int level = 0;               // the live recording's band level
            float phase = 0.0f, phaseStep = 0.0f; // through its window
            float gainLeft = 0.0f, gainRight = 0.0f;
            bool fading = false; // its source went: it falls to silence
            float fade = 1.0f;
            bool rising = false; // a new note's cloud started with it: it rises over 5 ms
            float rise = 1.0f;
        };

        Grain* freeGrain() noexcept
        {
            for (auto& g : grains)
                if (! g.active)
                    return &g;
            return nullptr;
        }

        /** Uniform in -1..1. */
        double nextBipolar() noexcept
        {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            return static_cast<double>(rng >> 8) * (2.0 / 16777216.0) - 1.0;
        }

        double sampleRate = 96000.0;
        const SampleBank* bank = nullptr;
        const UserGrainSource* grainSource = nullptr; // the user's sample the grains read, or none (the factory's)
        bool liveMode = false;                        // the grains read the voice's live recording
        const LiveBuffer* liveSource = nullptr;       // the voice's recording, for live grains fading out after it
        float fadeStep = 1.0f;                        // a fading grain's fall per sample: 5 ms
        std::array<Grain, maxGrains> grains {};
        bool fillCloud = false;  // a note began: its cloud starts full at the next block (process)
        double untilNext = 0.0;  // output samples until the next grain starts
        double scanFrames = 0.0; // how far Scan has moved the spot
        std::uint32_t rng = 1, rngStart = 1;
        std::array<float, 4> ringLeft {}, ringRight {};
        unsigned int cursor = 0;
        std::span<float> signalTrack, sumLeft, sumRight;
        GeneratorLink input {};
    };

    static_assert(Module<GrainGenerator>);
}
