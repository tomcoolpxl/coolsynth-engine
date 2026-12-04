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
}
