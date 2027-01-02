#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

/*
    V3 LFO (docs/design/DESIGN_V3.md sections 4.3 and 5), one class for the local LFO1..2 of every voice and
    the global GLFO1..2 of a part.

    Output is bipolar, -1..1, times a depth that a delay and a fade-in build up from the last
    restart. Sine and triangle start at 0 rising, the saws and the steps at their low end (saw
    down at its top), square high. Steps is a 16-level staircase rising over the cycle;
    sample-and-hold takes a new value at every cycle start and smoothed random glides there along
    a raised cosine.

    restart() runs at a note (local) or at the first note after silence (global); a global one with
    Retrigger or One Shot on also restarts at the first key after every key was up (restartRinging). The delay and
    the fade always start again; with retrigger (or one-shot) on, the phase starts at its start
    phase and waits for the delay, so the first cycle begins when the LFO is heard. Off, the
    phase runs freely. One-shot runs a single cycle from the restart and holds its last value.
    On a voice that still sounds, an LFO with a delay or a fade-in does not drop to its new value
    at once: it gets there over 5 ms (CoolSynth's D433, audit C17).

    Rate is in Hz, or with sync a note division of the tempo. A synced LFO that does not restart
    follows the host's song position while the transport plays, so every voice and every pass
    of the loop sees the same phase at the same beat. Where the song position jumps (a loop, a
    locate), its value moves to the new phase's over 5 ms (audit C18).
*/
namespace coolsynth::synth::v3
{
    enum class LfoShape : int { sine = 0, triangle, sawUp, sawDown, square, sampleHold, smoothRandom, steps, drawn };
    inline constexpr int lfoShapeCount = 9;

    /**
        A drawn shape (CoolSynth 0.33.0, D648 and D661, after Serum's LFO editor): points across one cycle, the first at
        0 and the last at 1, each a level from 0 to 1 (the output -1 to 1); the line from each point to the next bent by
        the envelopes' law (Envelope.h: a bend of -1 to 1 is an exponent of up to 8, negative moving fast first) or a
        step (the point's level held to the next point's place, the next level taken there). At most 17 points, 16
        lines: the 16 steps the Steps shape and the step modulator have fit as steps. Smooth (0 to 1) averages the shape
        over up to half a cycle round each phase, so its corners round off and a step becomes a ramp. prepareDrawn()
        puts a shape in order (the places rising, the levels and bends in range) and works out the area under it, once
        a block; read per span as the other shapes are.
    */
    struct LfoDrawnShape
    {
        static constexpr int mostPoints = 17;
        static constexpr float bendRange = 8.0f; // as Envelope::curveRange
        int points = 4;
        // the starting shape is the Triangle's: from the middle up, down to the foot, back to the middle
        std::array<float, mostPoints> x { 0.0f, 0.25f, 0.75f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
        std::array<float, mostPoints> level { 0.5f, 1.0f, 0.0f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f };
        std::array<float, mostPoints - 1> bend {};
        std::array<bool, mostPoints - 1> step {};
        float smooth = 0.0f;
        // prepareDrawn's: the area under the shape from 0 to each point's place
        std::array<double, mostPoints> area {};
        bool prepared = false;

        bool operator==(const LfoDrawnShape&) const = default;
    };

    /** The share of a line travelled at t (0 to 1) for a bend (-1 to 1): (e^(c t) - 1) / (e^c - 1), c = 8 bend, the
        envelopes' law; a straight line near 0. */
    [[nodiscard]] inline double drawnShare(double t, float bend) noexcept
    {
        const double c = static_cast<double>(std::clamp(bend, -1.0f, 1.0f)) * LfoDrawnShape::bendRange;
        if (std::abs(c) < 1.0e-3)
            return t;
        return (std::exp(c * t) - 1.0) / (std::exp(c) - 1.0);
    }

    /** The area under drawnShare from 0 to u. */
    [[nodiscard]] inline double drawnShareArea(double u, float bend) noexcept
    {
        const double c = static_cast<double>(std::clamp(bend, -1.0f, 1.0f)) * LfoDrawnShape::bendRange;
        if (std::abs(c) < 1.0e-3)
            return 0.5 * u * u;
        return ((std::exp(c * u) - 1.0) / c - u) / (std::exp(c) - 1.0);
    }

    /** The bend whose line passes `share` of the way at its middle (0 to 1), the inverse of drawnShare at t = 0.5:
        1 / (e^(c/2) + 1) = share. Clamped to -1 to 1. */
    [[nodiscard]] inline float drawnBendThrough(double share) noexcept
    {
        const double s = std::clamp(share, 1.0e-6, 1.0 - 1.0e-6);
        const double c = 2.0 * std::log(1.0 / s - 1.0);
        return std::clamp(static_cast<float>(c / static_cast<double>(LfoDrawnShape::bendRange)), -1.0f, 1.0f);
    }

    /** Puts a shape in order: 2 to 17 points, the first at 0 and the last at 1, the places rising, levels 0 to 1, bends
        -1 to 1, Smooth 0 to 1; the area under it to each point worked out. */
    inline void prepareDrawn(LfoDrawnShape& d) noexcept
    {
        const int n = std::clamp(d.points, 2, LfoDrawnShape::mostPoints);
        d.points = n;
        for (int i = 0; i < LfoDrawnShape::mostPoints; ++i)
        {
            auto& x = d.x[static_cast<std::size_t>(i)];
            x = i == 0 ? 0.0f : i >= n - 1 ? 1.0f : std::clamp(x, d.x[static_cast<std::size_t>(i - 1)], 1.0f);
            d.level[static_cast<std::size_t>(i)] = std::clamp(d.level[static_cast<std::size_t>(i)], 0.0f, 1.0f);
        }
        for (auto& b : d.bend)
            b = std::clamp(b, -1.0f, 1.0f);
        d.smooth = std::clamp(d.smooth, 0.0f, 1.0f);
        d.area[0] = 0.0;
        for (int i = 0; i + 1 < LfoDrawnShape::mostPoints; ++i)
        {
            const auto at = static_cast<std::size_t>(i);
            double piece = 0.0;
            if (i + 1 < n)
            {
                const double w = static_cast<double>(d.x[at + 1] - d.x[at]);
                const double l0 = d.level[at], l1 = d.level[at + 1];
                piece = d.step[at] ? w * l0 : w * (l0 + (l1 - l0) * drawnShareArea(1.0, d.bend[at]));
            }
            d.area[at + 1] = d.area[at] + piece;
        }
        d.prepared = true;
    }

    /** The line a phase (0 to 1) lies on: the last point at or before it, short of the last point. */
    [[nodiscard]] inline int drawnLineAt(const LfoDrawnShape& d, double p) noexcept
    {
        const int n = std::clamp(d.points, 2, LfoDrawnShape::mostPoints);
        int i = 0;
        while (i + 2 < n && static_cast<double>(d.x[static_cast<std::size_t>(i + 1)]) <= p)
            ++i;
        return i;
    }

    /** The drawn shape's level (0 to 1) at a phase (0 to 1), Smooth aside. */
    [[nodiscard]] inline float drawnLevelAt(const LfoDrawnShape& d, double p) noexcept
    {
        p = std::clamp(p, 0.0, 1.0);
        const int i = drawnLineAt(d, p);
        const auto at = static_cast<std::size_t>(i);
        const double x0 = d.x[at], x1 = d.x[at + 1], w = x1 - x0;
        const double l0 = d.level[at], l1 = d.level[at + 1];
        if (w <= 1.0e-9)
            return static_cast<float>(p >= x1 ? l1 : l0);
        const double t = std::clamp((p - x0) / w, 0.0, 1.0);
        if (d.step[at])
            return static_cast<float>(t >= 1.0 ? l1 : l0);
        return static_cast<float>(l0 + (l1 - l0) * drawnShare(t, d.bend[at]));
    }

    /** The area under the drawn shape from 0 to a phase (0 to 1); from the prepared areas. */
    [[nodiscard]] inline double drawnAreaTo(const LfoDrawnShape& d, double p) noexcept
    {
        p = std::clamp(p, 0.0, 1.0);
        const int i = drawnLineAt(d, p);
        const auto at = static_cast<std::size_t>(i);
        const double x0 = d.x[at], x1 = d.x[at + 1], w = x1 - x0;
        const double l0 = d.level[at], l1 = d.level[at + 1];
        if (w <= 1.0e-9)
            return d.area[at];
        const double t = std::clamp((p - x0) / w, 0.0, 1.0);
        return d.area[at] + (d.step[at] ? w * l0 * t : w * (l0 * t + (l1 - l0) * drawnShareArea(t, d.bend[at])));
    }

    /** The drawn shape's output (-1 to 1) at a phase, Smooth's average applied: the mean of the level over a box
        Smooth x half a cycle wide round the phase, the cycle repeating. A shape not prepared is read without it. */
    [[nodiscard]] inline float drawnValueAt(const LfoDrawnShape& d, double p) noexcept
    {
        p -= std::floor(p);
        const double half = 0.25 * static_cast<double>(std::clamp(d.smooth, 0.0f, 1.0f));
        if (! d.prepared || half < 1.0e-6)
            return 2.0f * drawnLevelAt(d, p) - 1.0f;
        const auto n = static_cast<std::size_t>(std::clamp(d.points, 2, LfoDrawnShape::mostPoints));
        const double whole = d.area[n - 1];
        const auto running = [&](double q)
        {
            const double turns = std::floor(q);
            return turns * whole + drawnAreaTo(d, q - turns);
        };
        const double mean = (running(p + half) - running(p - half)) / (2.0 * half);
        return static_cast<float>(2.0 * std::clamp(mean, 0.0, 1.0) - 1.0);
    }

    struct LfoDivision
    {
        const char* name;
        double beats; // quarter notes per cycle
    };

    inline constexpr std::array<LfoDivision, 16> lfoDivisions { {
        { "8 Bars", 32.0 },  { "4 Bars", 16.0 },     { "2 Bars", 8.0 },  { "1 Bar", 4.0 },
        { "1/2", 2.0 },      { "1/2T", 4.0 / 3.0 },  { "1/4.", 1.5 },    { "1/4", 1.0 },
        { "1/4T", 2.0 / 3.0 }, { "1/8.", 0.75 },     { "1/8", 0.5 },     { "1/8T", 1.0 / 3.0 },
        { "1/16.", 0.375 },  { "1/16", 0.25 },       { "1/16T", 1.0 / 6.0 }, { "1/32", 0.125 },
    } };
    inline constexpr int lfoDefaultDivision = 7; // 1/4

    struct LfoSettings
    {
        LfoShape shape = LfoShape::sine;
        float rateHz = 2.0f;
        bool sync = false;
        int division = lfoDefaultDivision;
        float startPhase = 0.0f; // 0..1 of a cycle
        bool retrigger = true;
        float delaySeconds = 0.0f;
        float fadeSeconds = 0.0f;
        bool oneShot = false;
        LfoDrawnShape drawn; // the Drawn shape's points (0.33.0)

        bool operator==(const LfoSettings&) const = default;
    };

    /** Tempo and song position at the start of a span. */
    struct LfoClock
    {
        double bpm = 120.0;
        double ppq = 0.0;     // quarter notes, valid while playing
        bool playing = false; // the host transport runs and reports its position
    };

    class Lfo final
    {
    public:
        static constexpr int stepCount = 16;
        static constexpr double glideSeconds = 0.005; // a restart over a sounding voice, a jump of the song position

        void prepare(double newSampleRate, std::uint32_t seed) noexcept
        {
            sampleRate = std::max(1.0, newSampleRate);
            rng = seed * 2654435761u + 0x6C8E9CF5u;
            if (rng == 0)
                rng = 1;
            reset();
            keepAsStart();
        }

        /** The random state as it is now becomes the defined start a reseed returns to: the owner calls it once its
            own preparation is done, as each reset there draws new values (D222). */
        void keepAsStart() noexcept
        {
            rngStart = rng;
            heldStart = held;
            fromStart = from;
            toStart = to;
        }

        /** As it was prepared, from phase 0: a defined start (D222). */
        void reseed() noexcept
        {
            reset();
            rng = rngStart;
            held = heldStart;
            from = fromStart;
            to = toStart;
        }

        /** Free-running from phase 0 at full depth. */
        void reset() noexcept
        {
            phase = 0.0;
            progress = 0.0;
            sinceRestart = kLongAgo;
            waitForDelay = false;
            finished = false;
            held = nextRandom();
            from = held;
            to = nextRandom();
            lastValue = 0.0f;
            glideLeft = 0.0;
            lockedNext = -1.0;
        }

        /** `overSound`: the voice still sounds, so a delay or a fade-in starting again glides there (D433). */
        void restart(const LfoSettings& s, bool overSound = false) noexcept
        {
            if (overSound)
            {
                if (s.delaySeconds > 0.0f || s.fadeSeconds > 0.0f)
                    startGlide();
            }
            else
            {
                glideLeft = 0.0;
                lockedNext = -1.0; // a note from silence: no song position to keep to
            }
            sinceRestart = 0.0;
            if (s.retrigger || s.oneShot)
            {
                phase = wrap(static_cast<double>(s.startPhase));
                progress = 0.0;
                finished = false;
                waitForDelay = true;
                held = nextRandom();
                from = nextRandom();
                to = nextRandom();
            }
            else
            {
                waitForDelay = false;
            }
        }

        /** A shared LFO restarted while other notes still ring: they hear it, so it always glides to its start. */
        void restartRinging(const LfoSettings& s) noexcept
        {
            restart(s, true);
            startGlide();
        }

        [[nodiscard]] static double cyclesPerSecond(const LfoSettings& s, double bpm) noexcept
        {
            if (! s.sync)
                return std::max(0.0, static_cast<double>(s.rateHz));
            const auto& d = lfoDivisions[static_cast<std::size_t>(std::clamp(s.division, 0, static_cast<int>(lfoDivisions.size()) - 1))];
            return std::max(1.0, bpm) / 60.0 / d.beats;
        }

        /**
            The value for a span of numSamples starting now (what the span's modulation uses),
            then moves the LFO on to the span's end. rateScale multiplies the rate.
        */
        float advance(int numSamples, const LfoSettings& s, const LfoClock& clock, float rateScale = 1.0f) noexcept
        {
            const bool locked = clock.playing && s.sync && ! s.retrigger && ! s.oneShot;
            if (locked)
            {
                const auto& d = lfoDivisions[static_cast<std::size_t>(std::clamp(s.division, 0, static_cast<int>(lfoDivisions.size()) - 1))];
                const double next = wrap(clock.ppq / d.beats + static_cast<double>(s.startPhase));
                // Not where the last span's advance would have put it: the song position jumped (or the transport
                // started), so the value glides to the new phase's instead of stepping.
                const double expected = lockedNext >= 0.0 ? lockedNext : phase;
                const double apart = std::abs(next - expected);
                if (std::min(apart, 1.0 - apart) > kJumpCycles && sinceRestart > 0.0)
                    startGlide();
                if (next < phase)
                    newCycle();
                phase = next;
                finished = false;
                lockedNext = wrap(next + cyclesPerSecond(s, clock.bpm) * static_cast<double>(std::max(0, numSamples)) / sampleRate);
            }
            else
                lockedNext = -1.0;

            const bool inDelay = sinceRestart < static_cast<double>(s.delaySeconds);
            float depth = 0.0f;
            if (! inDelay)
            {
                const double faded = sinceRestart - static_cast<double>(s.delaySeconds);
                depth = s.fadeSeconds > 0.0f ? static_cast<float>(std::min(1.0, faded / static_cast<double>(s.fadeSeconds))) : 1.0f;
            }
            const double readAt = finished ? wrap(static_cast<double>(s.startPhase) + kJustBelowOne) : phase;
            lastValue = depth * (s.shape == LfoShape::drawn ? drawnValueAt(s.drawn, readAt) : shapeValue(s.shape, readAt));

            const double seconds = static_cast<double>(std::max(0, numSamples)) / sampleRate;
            if (glideLeft > 0.0)
            {
                const auto t = static_cast<float>(1.0 - glideLeft / glideSeconds);
                lastValue = glideFrom + (lastValue - glideFrom) * t;
                glideLeft = std::max(0.0, glideLeft - seconds);
            }
            if (! locked && ! finished && ! (inDelay && waitForDelay))
            {
                const double increment = cyclesPerSecond(s, clock.bpm) * std::max(0.0f, rateScale) * seconds;
                if (s.oneShot)
                {
                    progress += increment;
                    if (progress >= 1.0)
                    {
                        progress = 1.0;
                        finished = true;
                    }
                    const double next = wrap(static_cast<double>(s.startPhase) + progress);
                    if (next < phase && ! finished)
                        newCycle();
                    phase = next;
                }
                else
                {
                    phase += increment;
                    if (phase >= 1.0)
                    {
                        phase -= std::floor(phase);
                        newCycle();
                    }
                }
            }
            sinceRestart = std::min(kLongAgo, sinceRestart + seconds);
            return lastValue;
        }

        [[nodiscard]] float value() const noexcept { return lastValue; }
        [[nodiscard]] double phaseForTesting() const noexcept { return phase; }
        [[nodiscard]] bool isFinished() const noexcept { return finished; }

        /** The shape at a phase in 0..1; the random shapes read this LFO's own values. */
        [[nodiscard]] float shapeValue(LfoShape shape, double p) const noexcept
        {
            switch (shape)
            {
                case LfoShape::sine:
                    return static_cast<float>(std::sin(kTwoPi * p));
                case LfoShape::triangle:
                    return static_cast<float>(p < 0.25 ? 4.0 * p : (p < 0.75 ? 2.0 - 4.0 * p : 4.0 * p - 4.0));
                case LfoShape::sawUp:
                    return static_cast<float>(2.0 * p - 1.0);
                case LfoShape::sawDown:
                    return static_cast<float>(1.0 - 2.0 * p);
                case LfoShape::square:
                    return p < 0.5 ? 1.0f : -1.0f;
                case LfoShape::sampleHold:
                    return held;
                case LfoShape::smoothRandom:
                {
                    const float t = static_cast<float>(0.5 - 0.5 * std::cos(kPi * p));
                    return from + (to - from) * t;
                }
                case LfoShape::steps:
                {
                    const double level = std::min(static_cast<double>(stepCount - 1), std::floor(p * stepCount));
                    return static_cast<float>(level * (2.0 / (stepCount - 1)) - 1.0);
                }
                case LfoShape::drawn:
                    return 0.0f; // its points are in the settings: drawnValueAt
            }
            return 0.0f;
        }

    private:
        static constexpr double kPi = 3.14159265358979323846;
        static constexpr double kTwoPi = 2.0 * kPi;
        static constexpr double kLongAgo = 1.0e6;
        static constexpr double kJustBelowOne = 0.999999;
        static constexpr double kJumpCycles = 1.0e-3; // a song position this far off its course is a jump

        static double wrap(double p) noexcept { return p - std::floor(p); }

        /** The value from where it is now towards the new one over glideSeconds. */
        void startGlide() noexcept
        {
            glideFrom = lastValue;
            glideLeft = glideSeconds;
        }

        void newCycle() noexcept
        {
            held = nextRandom();
            from = to;
            to = nextRandom();
        }

        float nextRandom() noexcept
        {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            return static_cast<float>(rng >> 8) * (2.0f / 16777216.0f) - 1.0f;
        }

        double sampleRate = 48000.0;
        double phase = 0.0;
        double progress = 0.0;     // one-shot: cycles since the restart, up to 1
        double sinceRestart = 0.0; // seconds
        bool waitForDelay = false;
        bool finished = false;
        float held = 0.0f, from = 0.0f, to = 0.0f;
        float lastValue = 0.0f;
        float glideFrom = 0.0f;
        double glideLeft = 0.0;   // seconds of the glide still to go
        double lockedNext = -1.0; // song-locked: the phase the next span should start at, -1 for none
        std::uint32_t rng = 1, rngStart = 1;
        float heldStart = 0.0f, fromStart = 0.0f, toStart = 0.0f;
    };
}
