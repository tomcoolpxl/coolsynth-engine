#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include <juce_audio_basics/juce_audio_basics.h>

#include "SincKernels.h"
#include "synth/BlockRamp.h"

/*
    The granular effect on a part (decision D82): an insert that remembers the last four seconds
    of whatever the part plays, chords and all, and plays them back as a cloud of short grains.

    Size is a grain's length and Density how many start per second. Position is how far back in
    time the grains are taken from, Spray scatters that by up to a second further back. Pitch
    reads the grains faster or slower, Spread scatters them across the stereo field. Freeze
    stops the recording: the cloud then keeps playing what was caught for as long as it is on,
    whatever the part does. Mix sets the cloud against the part's own sound.

    The grains' level follows the root of their overlap (as the Grain generator's does), so a
    thin and a thick cloud are about as loud. A grain never reads across the point where the
    recording is being written: one that would catch up with it, or run back past the oldest
    sound, starts where it has room instead. Grains are read with the sampled instruments'
    windowed sinc, narrower when a grain is pitched up, so a cloud two octaves up does not fold
    back on itself.

    Replayed attacks are softened (decision D106): a cloud that plays a struck note's attack
    again and again, at odd moments and perhaps an octave up, is sharp where the playing was
    not. As the effect records it marks where the sound's level jumps (its peak level against
    the same level smoothed over 20 ms), and a grain passing over a mark is turned down by up
    to 20 dB and comes back over a tenth of a second: it swells into the note instead of striking
    it. The part's own sound is not touched. Nothing is allocated while playing.
*/
namespace coolsynth::synth::v3
{
    class GrainInsert final
    {
    public:
        static constexpr int maxGrains = 32;
        static constexpr double bufferSeconds = 4.0;

        struct Settings
        {
            float sizeMs = 120.0f;
            float density = 20.0f;     // grains per second
            float positionMs = 250.0f; // how far back the grains are taken from
            float spray = 0.2f;        // 0..1: up to a second further back, at random
            float pitchSemitones = 0.0f;
            float spread = 0.5f;       // 0..1: how far a grain may sit from the middle
            bool freeze = false;
            float mix = 0.5f;
        };

        void prepare(double sampleRate)
        {
            rate = std::max(8000.0, sampleRate);
            length = static_cast<int>(std::ceil(bufferSeconds * rate));
            buffer.assign(2u * static_cast<std::size_t>(length), 0.0f);
            marks.assign(static_cast<std::size_t>(length / markHop + 2), 0.0f);
            peakFall = static_cast<float>(std::exp(-1.0 / (0.015 * rate)));
            smoothRise = static_cast<float>(1.0 - std::exp(-1.0 / (0.020 * rate)));
            duckFall = static_cast<float>(1.0 - std::exp(-1.0 / (0.002 * rate)));
            duckRise = static_cast<float>(1.0 - std::exp(-1.0 / (0.060 * rate)));
            duckAhead = 0.004 * rate;
            levelFall = static_cast<float>(1.0 - std::exp(-1.0 / (0.005 * rate)));
            clear();
        }

        /** The slot's own random numbers (D222); clear and reseed start them again. */
        void setSeed(std::uint32_t newSeed) noexcept { seedStart = newSeed == 0 ? 0x9E3779B9u : newSeed; seed = seedStart; }
        void reseed() noexcept { seed = seedStart; }

        /** Silence: the recording and every grain gone. */
        void clear() noexcept
        {
            seed = seedStart;
            std::fill(buffer.begin(), buffer.end(), 0.0f);
            std::fill(marks.begin(), marks.end(), 0.0f);
            peak = smoothed = 0.0f;
            for (auto& grain : grains)
                grain.remaining = 0;
            write = 0;
            recorded = 0;
            untilNext = 0.0;
            level = 1.0f;
            levelPrimed = false;
            wasFrozen = false;
            seamToMark = false;
            mixRamp.reset();
        }

        [[nodiscard]] int activeGrainsForTesting() const noexcept
        {
            return static_cast<int>(std::count_if(grains.begin(), grains.end(), [](const Grain& g) { return g.remaining > 0; }));
        }

        void process(juce::AudioBuffer<float>& stereo, const Settings& settings) noexcept
        {
            if (length <= 0 || stereo.getNumChannels() < 2)
                return;

            const double sizeSamples = std::clamp(static_cast<double>(settings.sizeMs) * 0.001 * rate, 32.0, 0.5 * static_cast<double>(length));
            const double interval = rate / std::clamp(static_cast<double>(settings.density), 0.5, 200.0);
            const double step = std::exp2(std::clamp(static_cast<double>(settings.pitchSemitones), -36.0, 36.0) / 12.0);
            const int cutoff = SincKernels::cutoffFor(step);
            const double mix = std::clamp(static_cast<double>(settings.mix), 0.0, 1.0);
            // Overlapping grains of different sound add in power, and the window's mean square is 0.41: the level
            // follows the root of the overlap. A thin cloud's single grains are left at the sound's own level.
            // With no Spray and no Pitch, while recording, every grain plays the same moment of the past: they are
            // one delayed copy and add in amplitude (the window's mean is a half), so the level follows the overlap.
            const double overlap = std::max(1.0e-9, std::min(static_cast<double>(maxGrains), sizeSamples / interval));
            const double scattered = std::min(1.0, 0.9 / std::sqrt(0.41 * overlap));
            const double together = std::min(1.0, 1.0 / (0.5 * overlap));
            const double alike = settings.freeze ? 0.0
                                                 : std::clamp(1.0 - 25.0 * static_cast<double>(settings.spray), 0.0, 1.0)
                                                       * std::clamp(1.0 - 2.0 * std::abs(static_cast<double>(settings.pitchSemitones)), 0.0, 1.0);
            const float cloudLevel = static_cast<float>(alike * together + (1.0 - alike) * scattered);
            // A cloud made thinner still has its thick grains playing for one grain's length: the level comes
            // down at once and goes up only as slowly as those grains end.
            const float rise = static_cast<float>(1.0 - std::exp(-3.0 / sizeSamples));
            const float wetMix = static_cast<float>(mix);
            const float dry = static_cast<float>(1.0 - mix);
            mixRamp.begin(wetMix, stereo.getNumSamples()); // Mix moves across the block from the last block's (C15)

            // Frozen, the write head stops and the grains move on toward it, where the oldest sound begins: a grain
            // that would reach it fades out first (C15). Unfrozen, the recording starts again over the oldest sound
            // and the seam between is marked as an attack, so a grain crossing it is turned down (D106's duck).
            if (settings.freeze && ! wasFrozen)
                fadeGrainsReachingTheHead();
            if (! settings.freeze && wasFrozen)
                seamToMark = true;
            wasFrozen = settings.freeze;

            float* left = stereo.getWritePointer(0);
            float* right = stereo.getWritePointer(1);
            for (int s = 0; s < stereo.getNumSamples(); ++s)
            {
                if (! settings.freeze)
                {
                    buffer[2u * static_cast<std::size_t>(write)] = left[s];
                    buffer[2u * static_cast<std::size_t>(write) + 1u] = right[s];
                    // Where the level jumps: the peak level against itself smoothed. A steady sound gives 1,
                    // a note struck from silence, or well above what was sounding, gives 1.7 and more.
                    peak = std::max(std::max(std::abs(left[s]), std::abs(right[s])), peak * peakFall);
                    smoothed += (peak - smoothed) * smoothRise;
                    const float jump = peak > 1.0e-3f ? std::clamp((peak / (smoothed + 1.0e-4f) - 1.2f) / 0.5f, 0.0f, 1.0f) : 0.0f;
                    auto& mark = marks[static_cast<std::size_t>(write / markHop)];
                    mark = write % markHop == 0 ? jump : std::max(mark, jump);
                    if (seamToMark)
                    {
                        mark = 1.0f;
                        seamToMark = false;
                    }
                    write = write + 1 == length ? 0 : write + 1;
                    recorded = std::min(recorded + 1, length);
                }

                untilNext -= 1.0;
                if (untilNext <= 0.0)
                {
                    start(settings, sizeSamples, step);
                    untilNext += interval * (0.75 + 0.5 * random()); // a quarter early or late: no pitch of its own
                }

                float sumLeft = 0.0f, sumRight = 0.0f;
                for (auto& grain : grains)
                {
                    if (grain.remaining <= 0)
                        continue;
                    // The raised-cosine window, its cosine turned one step per sample instead of worked out each time.
                    const float window = 0.5f - 0.5f * grain.windowCos;
                    const float turned = grain.windowCos * grain.turnCos - grain.windowSin * grain.turnSin;
                    grain.windowSin = grain.windowSin * grain.turnCos + grain.windowCos * grain.turnSin;
                    grain.windowCos = turned;
                    float valueLeft = 0.0f, valueRight = 0.0f;
                    read(grain.position, cutoff, valueLeft, valueRight);
                    // Down quickly as an attack comes up (it is looked for a little ahead), back slowly after it.
                    const float wanted = 1.0f - attackDuck * std::max(markAt(grain.position), markAt(grain.position + duckAhead * grain.step));
                    grain.duck += (wanted - grain.duck) * (wanted < grain.duck ? duckFall : duckRise);
                    sumLeft += valueLeft * window * grain.duck * grain.gainLeft * grain.fade;
                    sumRight += valueRight * window * grain.duck * grain.gainRight * grain.fade;
                    grain.position += grain.step;
                    if (grain.position >= static_cast<double>(length))
                        grain.position -= static_cast<double>(length);
                    --grain.remaining;
                    if (grain.fadeStep > 0.0f)
                    {
                        // a raised cosine: a straight fade's corners are heard on a bright cloud
                        grain.fadeDone += grain.fadeStep;
                        grain.fade = 0.5f + 0.5f * std::cos(juce::MathConstants<float>::pi * std::min(1.0f, grain.fadeDone));
                        if (grain.fadeDone >= 1.0f)
                            grain.remaining = 0;
                    }
                }
                // Down over 5 ms (at once, it stepped: C15), up only as slowly as thick grains end; a fresh cloud at once.
                if (! levelPrimed)
                {
                    level = cloudLevel;
                    levelPrimed = true;
                }
                else
                    level = cloudLevel < level ? level + (cloudLevel - level) * levelFall : level + (cloudLevel - level) * rise;
                const float wetNow = mixRamp.at(s), dryNow = mixRamp.moving() ? 1.0f - wetNow : dry;
                left[s] = dryNow * left[s] + wetNow * level * sumLeft;
                right[s] = dryNow * right[s] + wetNow * level * sumRight;
            }
        }

    private:
        struct Grain
        {
            double position = 0.0; // in the recording, in frames
            double step = 1.0;
            int remaining = 0, total = 1;
            float gainLeft = 1.0f, gainRight = 1.0f;
            float windowCos = 1.0f, windowSin = 0.0f; // where the window's cosine stands
            float turnCos = 1.0f, turnSin = 0.0f;     // one sample's turn of it
            float duck = 1.0f;                        // turned down while it passes over an attack
            float fade = 1.0f, fadeStep = 0.0f;       // a grain ended early fades out (a freeze, toward the write head)
            float fadeDone = 0.0f;                    // how far that fade has gone, 0..1
        };

        /** At a freeze: each grain that would reach the stopped write head before its end fades out over 5 ms, or
            over the time it has left before it gets there. */
        void fadeGrainsReachingTheHead() noexcept
        {
            constexpr double margin = static_cast<double>(SincKernels::points / 2 + 2);
            const double longest = 0.005 * rate;
            for (auto& grain : grains)
            {
                if (grain.remaining <= 0 || grain.fadeStep > 0.0f)
                    continue;
                double ahead = static_cast<double>(write) - grain.position;
                if (ahead < 0.0)
                    ahead += static_cast<double>(length);
                const double reach = (ahead - margin) / std::max(1.0e-6, grain.step); // samples before it gets there
                if (reach >= static_cast<double>(grain.remaining))
                    continue;
                grain.fadeStep = static_cast<float>(1.0 / std::clamp(reach, 1.0, longest));
            }
        }

        /** How much of an attack the recording holds at a frame, 0..1. */
        [[nodiscard]] float markAt(double position) const noexcept
        {
            int frame = static_cast<int>(position);
            frame = frame >= length ? frame - length : frame;
            return marks[static_cast<std::size_t>(frame / markHop)];
        }

        /** Starts one grain if a place is free and the recording has room for it. */
        void start(const Settings& settings, double sizeSamples, double step) noexcept
        {
            auto free = std::find_if(grains.begin(), grains.end(), [](const Grain& g) { return g.remaining <= 0; });
            if (free == grains.end())
                return;

            // How far behind the newest sound a grain may begin. While recording, the newest sound moves on one frame
            // for every frame played: a grain read faster than that must begin far enough back not to catch up with
            // it, and one read slower falls back and must not reach the oldest sound. Frozen, nothing moves.
            constexpr double margin = static_cast<double>(SincKernels::points / 2 + 2);
            const double advance = settings.freeze ? 0.0 : 1.0;
            const double gained = (step - advance) * sizeSamples; // how much nearer the newest sound the grain ends
            const double nearest = margin + std::max(0.0, gained);
            const double farthest = static_cast<double>(recorded) - margin - std::max(0.0, -gained);
            if (farthest < nearest)
                return; // not enough recorded yet for a grain of this size and pitch

            const double wanted = static_cast<double>(settings.positionMs) * 0.001 * rate
                                  + std::clamp(static_cast<double>(settings.spray), 0.0, 1.0) * random() * rate;
            const double behind = std::clamp(wanted, nearest, farthest);

            double position = static_cast<double>(write) - behind;
            if (position < 0.0)
                position += static_cast<double>(length);

            const float pan = static_cast<float>(std::clamp(static_cast<double>(settings.spread), 0.0, 1.0) * (2.0 * random() - 1.0));
            free->position = position;
            free->step = step;
            free->total = std::max(8, static_cast<int>(sizeSamples));
            free->remaining = free->total;
            free->duck = 1.0f - attackDuck * markAt(position);
            free->fade = 1.0f;
            free->fadeStep = 0.0f;
            free->fadeDone = 0.0f;
            const double turn = 2.0 * juce::MathConstants<double>::pi / static_cast<double>(free->total);
            free->windowCos = 1.0f;
            free->windowSin = 0.0f;
            free->turnCos = static_cast<float>(std::cos(turn));
            free->turnSin = static_cast<float>(std::sin(turn));
            // A balance, not a pan: the recording is stereo already.
            free->gainLeft = pan > 0.0f ? 1.0f - pan : 1.0f;
            free->gainRight = pan < 0.0f ? 1.0f + pan : 1.0f;
        }

        /** The recording at a fractional frame, through the windowed sinc, wrapping round its end. */
        void read(double position, int cutoff, float& outLeft, float& outRight) const noexcept
        {
            const int index = static_cast<int>(position);
            std::array<float, SincKernels::points> w {};
            kernels->weights(cutoff, static_cast<float>(position - static_cast<double>(index)), w.data());
            const int first = index - (SincKernels::points / 2 - 1);
            float sumLeft = 0.0f, sumRight = 0.0f;
            if (first >= 0 && first + SincKernels::points <= length)
            {
                const float* frame = buffer.data() + 2 * first;
                for (int k = 0; k < SincKernels::points; ++k)
                {
                    sumLeft += frame[2 * k] * w[static_cast<std::size_t>(k)];
                    sumRight += frame[2 * k + 1] * w[static_cast<std::size_t>(k)];
                }
            }
            else
            {
                for (int k = 0; k < SincKernels::points; ++k)
                {
                    int i = first + k;
                    i = i < 0 ? i + length : i >= length ? i - length : i;
                    sumLeft += buffer[2u * static_cast<std::size_t>(i)] * w[static_cast<std::size_t>(k)];
                    sumRight += buffer[2u * static_cast<std::size_t>(i) + 1u] * w[static_cast<std::size_t>(k)];
                }
            }
            outLeft = sumLeft;
            outRight = sumRight;
        }

        /** 0..1 */
        double random() noexcept
        {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            return static_cast<double>(seed >> 8) / 16777216.0;
        }

        const SincKernels* kernels = &SincKernels::instance();
        double rate = 48000.0;
        int length = 0;
        static constexpr int markHop = 64;       // frames one attack mark stands for
        static constexpr float attackDuck = 0.9f; // a replayed attack comes 20 dB down
        std::vector<float> buffer; // interleaved left, right
        std::vector<float> marks;  // per markHop frames of the recording: how much of an attack is there, 0..1
        float peak = 0.0f, smoothed = 0.0f; // the recording's peak level, and that smoothed over 20 ms
        float peakFall = 0.999f, smoothRise = 0.001f, duckFall = 0.01f, duckRise = 0.001f;
        double duckAhead = 192.0; // frames of the cloud's own time an attack is looked for ahead
        std::array<Grain, maxGrains> grains {};
        int write = 0;     // where the next frame is recorded
        int recorded = 0;  // how many frames back from there hold sound
        double untilNext = 0.0;
        float level = 1.0f; // the cloud's level as it is now: down over 5 ms, up slowly
        float levelFall = 0.004f; // the 5 ms fall's one-pole coefficient
        bool levelPrimed = false; // a fresh cloud takes its level at once
        bool wasFrozen = false;   // the last sample's freeze
        bool seamToMark = false;  // the recording has just started again after a freeze: mark its first frame
        coolsynth::synth::BlockRamp mixRamp;
        std::uint32_t seed = 0x9E3779B9u, seedStart = 0x9E3779B9u;
    };
}
