#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "LiveTap.h"

/*
    One block's recent output for the panel's glass (CoolSynth's WP10, D389, D415): a ring of mono samples at the host's
    rate, written only while the live tap is wanted, and the rising zero crossings seen as they were written. A snapshot
    takes about two cycles of the lowest note sounding from the latest crossing that leaves that span inside the ring, as
    an oscilloscope's trigger does, so a steady note stands still; with no crossing near (noise, a held offset) it takes
    the newest span. Sized in prepare, so the audio thread never allocates; a push is a store and a compare.
*/
namespace coolsynth::synth::v3
{
    class TraceRing final
    {
    public:
        /** The longest span kept: two cycles of a note down to about 20 Hz at 48 kHz (D415: "about two cycles"). */
        static constexpr double keptSeconds = 0.1;

        /** Message thread. */
        void prepare(double hostRate)
        {
            std::size_t size = 1;
            while (static_cast<double>(size) < keptSeconds * hostRate)
                size <<= 1;
            samples.assign(size, 0.0f);
            crossings.assign(crossingCapacity, 0.0);
            restart();
        }

        /** What is held is forgotten (a gap: the tap was not wanted, the slot was empty): the next snapshot uses only what
            comes after. */
        void restart() noexcept
        {
            written = 0;
            crossingCount = 0;
            last = 0.0f;
        }

        /** A block of samples, each times `gain`. */
        void push(const float* x, int n, float gain = 1.0f) noexcept
        {
            pushWith(n, [x, gain](int i) noexcept { return x[i] * gain; });
        }

        /** A block of stereo samples, the two sides' mean. */
        void pushMean(const float* left, const float* right, int n) noexcept
        {
            pushWith(n, [left, right](int i) noexcept { return 0.5f * (left[i] + right[i]); });
        }

        /** About `span` samples (two cycles) into `out`, from a rising zero crossing where one is near. */
        void snapshot(double span, LiveTrace& out) const noexcept
        {
            out = {};
            const std::uint64_t held = std::min<std::uint64_t>(written, samples.size());
            if (held < 4)
                return;
            const double oldest = static_cast<double>(written - held);
            const double newest = static_cast<double>(written - 1); // the last sample written
            span = std::clamp(span, 2.0, newest - oldest - 1.0);
            const double latestStart = newest - span;
            // The latest crossing that leaves the whole span written, no further back than one more span.
            double start = latestStart;
            const std::uint64_t kept = std::min<std::uint64_t>(crossingCount, crossingCapacity);
            for (std::uint64_t k = 1; k <= kept; ++k)
            {
                const double at = crossings[(crossingCount - k) & (crossingCapacity - 1)];
                if (at > latestStart)
                    continue;
                if (at >= latestStart - span && at >= oldest)
                    start = at;
                break;
            }

            // From the whole sample the span starts in, in floats: a span is at most a few thousand samples.
            const auto mask = samples.size() - 1;
            const auto base = static_cast<std::uint64_t>(start);
            const auto newestAt = static_cast<float>(newest - static_cast<double>(base));
            const auto from = static_cast<float>(start - static_cast<double>(base));
            const auto step = static_cast<float>(span / static_cast<double>(liveTracePoints - 1));
            float peak = 0.0f;
            std::array<float, liveTracePoints> sampled;
            float* const values = sampled.data(); // indexed per point: plain pointers (D423)
            const float* const ring = samples.data();
            for (int k = 0; k < liveTracePoints; ++k)
            {
                const float t = std::min(from + step * static_cast<float>(k), newestAt);
                const auto whole = static_cast<std::uint64_t>(t);
                const float f = t - static_cast<float>(whole);
                const auto i = base + whole;
                const float a = ring[i & mask];
                const float b = ring[(i + 1) & mask]; // past the newest only at f = 0, where it counts for nothing
                const float v = a + (b - a) * f;
                values[k] = v;
                peak = std::max(peak, std::abs(v));
            }
            out.peak = peak;
            if (peak <= 0.0f)
                return;
            const float scale = 127.0f / peak;
            std::int8_t* const points = out.points.data();
            for (int k = 0; k < liveTracePoints; ++k)
            {
                const float v = values[k] * scale;
                points[k] = static_cast<std::int8_t>(static_cast<int>(v + (v < 0.0f ? -0.5f : 0.5f)));
            }
        }

        /** Two cycles of a note at this rate, in samples. */
        [[nodiscard]] static double spanFor(int note, double hostRate) noexcept
        {
            const double hz = 440.0 * std::exp2((static_cast<double>(note) - 69.0) / 12.0);
            return 2.0 * hostRate / hz;
        }

    private:
        /** Stores the block in runs up to the ring's end (a plain loop the compiler vectorises), then notes its rising
            zero crossings in a second pass. */
        template <typename Sample>
        void pushWith(int n, Sample&& sample) noexcept
        {
            if (samples.empty() || n <= 0)
                return;
            const std::size_t size = samples.size();
            int done = 0;
            while (done < n)
            {
                const std::size_t at = static_cast<std::size_t>(written & (size - 1));
                const int count = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(n - done), size - at));
                float* to = samples.data() + at;
                for (int i = 0; i < count; ++i)
                    to[i] = sample(done + i);
                float before = written > 0 ? last : 0.0f;
                for (int i = 0; i < count; ++i)
                {
                    const float x = to[i];
                    if (before < 0.0f && x >= 0.0f)
                        crossings[crossingCount++ & (crossingCapacity - 1)]
                            = static_cast<double>(written + static_cast<std::uint64_t>(i) - 1) + static_cast<double>(-before / (x - before));
                    before = x;
                }
                last = before;
                written += static_cast<std::uint64_t>(count);
                done += count;
            }
        }

        static constexpr std::uint64_t crossingCapacity = 256;
        std::vector<float> samples;
        std::vector<double> crossings; // where each rising zero crossing fell, in samples written, with its fraction
        std::uint64_t written = 0;
        std::uint64_t crossingCount = 0;
        float last = 0.0f;
    };

    /*
        The scope (CoolSynth's WP32): one stage's recent output, mono at the host's rate, and a window of two cycles of
        the pitch it is synced to, as 192 columns of each slice's smallest and largest sample. The trigger is locked to the
        period: each window starts a whole number of periods after the last, moved to the nearest rising zero crossing
        within a quarter period, so a vibrato or a glide moves the window with the pitch and a noisy crossing cannot make
        it jump. Unpitched (hz 0) it shows the newest 10 ms. Sized in prepare; the audio thread never allocates.
    */
    class ScopeRing final
    {
    public:
        static constexpr double keptSeconds = 0.25; // two cycles down to 8 Hz, with room to look back
        static constexpr double freeSeconds = 0.01;

        /** Message thread. */
        void prepare(double hostRate)
        {
            rate = hostRate;
            std::size_t size = 1;
            while (static_cast<double>(size) < keptSeconds * hostRate)
                size <<= 1;
            samples.assign(size, 0.0f);
            mask = size - 1;
            restart();
        }

        /** A new voice or stage: what is held is forgotten, and no window is ready until two cycles are written. */
        void restart() noexcept
        {
            since = 0;
            lastStart = -1;
        }

        void push(const float* x, int n, float gain) noexcept
        {
            for (int i = 0; i < n; ++i)
                samples[static_cast<std::size_t>(written++) & mask] = x[i] * gain;
            since += static_cast<std::uint64_t>(n);
        }
        void pushMean(const float* left, const float* right, int n) noexcept
        {
            for (int i = 0; i < n; ++i)
                samples[static_cast<std::size_t>(written++) & mask] = 0.5f * (left[i] + right[i]);
            since += static_cast<std::uint64_t>(n);
        }

        /** The window's length in samples: two cycles of `hz`, or 10 ms free-running. */
        [[nodiscard]] std::int64_t windowFor(float hz) const noexcept
        {
            const double most = static_cast<double>(samples.size()) * 0.5;
            const double w = hz > 0.0f ? 2.0 * rate / static_cast<double>(hz) : freeSeconds * rate;
            return static_cast<std::int64_t>(std::clamp(w, static_cast<double>(liveScopeColumns), most));
        }
        /** A whole window written since the last restart. */
        [[nodiscard]] bool ready(float hz) const noexcept
        {
            return ! samples.empty() && static_cast<std::int64_t>(since) >= windowFor(hz);
        }

        /** The newest window into `out` (its hz, peak and columns; the caller sets the rest). */
        void snapshot(float hz, LiveScope& out) noexcept
        {
            out.hz = hz;
            out.peak = 0.0f;
            out.minMax.fill(0);
            if (samples.empty())
                return;
            const auto end = static_cast<std::int64_t>(written);
            const std::int64_t w = windowFor(hz);
            const std::int64_t newest = end - w; // the latest start that fits
            const std::int64_t oldest = end - std::min<std::int64_t>(static_cast<std::int64_t>(samples.size()), static_cast<std::int64_t>(since));
            std::int64_t start = newest;
            if (hz > 0.0f)
            {
                const double period = rate / static_cast<double>(hz);
                const auto at = [this](std::int64_t i) { return samples[static_cast<std::size_t>(i) & mask]; };
                const auto rising = [&](std::int64_t i) { return i - 1 >= oldest && at(i - 1) < 0.0f && at(i) >= 0.0f; };
                double aim = static_cast<double>(newest);
                double reach = period; // with no start before: the latest crossing in the last period
                if (lastStart >= oldest && lastStart <= newest)
                {
                    aim = static_cast<double>(lastStart) + std::floor((static_cast<double>(newest - lastStart)) / period) * period;
                    reach = period * 0.25;
                }
                const auto span = static_cast<std::int64_t>(std::ceil(reach));
                const auto nearest = [&](std::int64_t centre)
                {
                    for (std::int64_t d = 0; d <= span; ++d)
                    {
                        // the nearest first; with no start before, only back from the newest
                        if (centre - d >= oldest + 1 && centre - d <= newest && rising(centre - d))
                            return centre - d;
                        if (lastStart >= 0 && d > 0 && centre + d >= oldest + 1 && centre + d <= newest && rising(centre + d))
                            return centre + d;
                    }
                    return std::int64_t { -1 };
                };
                // The aim, or a period before it: a crossing just after the aim may lie past the newest start that fits
                // (a rising pitch's crossings come a little later than the period now predicts).
                const auto centre = static_cast<std::int64_t>(std::llround(aim));
                std::int64_t best = nearest(centre);
                if (best < 0 && lastStart >= 0)
                    best = nearest(static_cast<std::int64_t>(std::llround(aim - period)));
                // Lost the lock (a vibrato faster than the pictures moves the pitch between two of them by more than the
                // period now predicts, CoolSynth TODO 66): the latest crossing in the last period, as at a voice's start,
                // never a start mid-cycle.
                if (best < 0)
                    for (std::int64_t i = newest; best < 0 && i >= std::max(oldest + 1, newest - static_cast<std::int64_t>(std::ceil(period))); --i)
                        if (rising(i))
                            best = i;
                start = best >= 0 ? best : std::clamp(centre, oldest, newest);
                lastStart = start;
            }
            else
                lastStart = -1;
            start = std::max(start, oldest);

            float peak = 0.0f;
            for (std::int64_t i = start; i < start + w && i < end; ++i)
                peak = std::max(peak, std::abs(samples[static_cast<std::size_t>(i) & mask]));
            out.peak = peak;
            const float scale = 127.0f / std::max(peak, 0.001f);
            for (int c = 0; c < liveScopeColumns; ++c)
            {
                const std::int64_t from = start + w * c / liveScopeColumns;
                const std::int64_t to = std::max(from + 1, start + w * (c + 1) / liveScopeColumns);
                float lo = 0.0f, hi = 0.0f;
                bool first = true;
                for (std::int64_t i = from; i < to && i < end; ++i)
                {
                    const float v = samples[static_cast<std::size_t>(i) & mask];
                    lo = first ? v : std::min(lo, v);
                    hi = first ? v : std::max(hi, v);
                    first = false;
                }
                const auto byte = [scale](float v) { return static_cast<std::int8_t>(std::clamp(std::lround(v * scale), -127L, 127L)); };
                out.minMax[static_cast<std::size_t>(2 * c)] = byte(lo);
                out.minMax[static_cast<std::size_t>(2 * c + 1)] = byte(hi);
            }
        }

    private:
        std::vector<float> samples;
        std::size_t mask = 0;
        double rate = 48000.0;
        std::uint64_t written = 0; // every sample ever pushed: the windows' starts count in it
        std::uint64_t since = 0;   // pushed since the last restart
        std::int64_t lastStart = -1;
    };
}
