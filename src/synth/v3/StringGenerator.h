#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstdint>
#include <span>

#include <juce_core/juce_core.h>

#include "Module.h"

/*
    V3 plucked-string generator (docs/design/DESIGN_V3.md section 3.1; docs/design/REQUIREMENTS_V3.md Karplus-Strong:
    excitation, pick position, damping, string decay, release damping, a loop filter that tracks
    pitch without going sharp). After Karplus and Strong, and Jaffe and Smith, "Extensions of the
    Karplus-Strong Plucked-String Algorithm", Computer Music Journal 7(2), 1983.

    A delay line one period long feeds back through a one-pole low-pass (Damping) and a gain set
    from Decay, the time the string takes to fall 60 dB. The line's length is the period minus
    the low-pass's phase delay at the fundamental, so the string stays in tune however dark the
    damping; the read is a 4-point Hermite one and the length ramps per sample, so bends, glides
    and vibrato do not click.

    A pluck injects one period of excitation into the loop. Noise: through a low-pass whose
    cutoff is counted in harmonics of the note (Pick: 1.5 harmonics, soft, to 40, bright); every
    pluck is a little different and has a breath of noise in it, a plectrum or a nail. The balance of
    its harmonics is drawn afresh each time, their loudness together is not (PluckEvening). Click: one
    smooth pulse, half a period wide at Pick 0 and a twentieth at Pick 1; its harmonics fall
    away steeply and the same way every time, the pad of a finger. A recorded harp's first ten
    harmonics match the wide pulse within a few decibels and are 20 to 60 dB under the noise
    pluck's (decision D101). Pick Position is a comb on the output, the same filter as
    plucking the string at that share of its length: at 0.5 the even harmonics vanish. When the
    key goes up, Release shortens the decay (0 lets it ring, 1 stops it in 30 ms), the damper of
    a harp or a hand on the strings. A retriggered note plucks the ringing string again instead
    of replacing it. Output is mono, panned, DC-blocked, two samples late like every generator.
*/
namespace coolsynth::synth::v3
{
    /*
        Even loudness from one noise pluck to the next (CoolSynth's decision D713).

        A burst of noise draws the strength of every harmonic at random, and the note is as loud as the few harmonics
        that ring on: equal notes were 1 dB apart at C3 and over 2 dB at C6 (standard deviation), as a high string keeps
        fewer of them. At the strike the burst about to be played is run through once, from a copy of the random
        numbers' state, and its first harmonics are measured, each weighed by what Pick Position lets out, by what the
        loop keeps of it over the first 300 ms, and a little less the higher it is, as most sounds have a low-pass after
        the string. One gain then brings their loudness together to what this pluck has on
        average. A harmonic takes the gain by the share it rings on: the ones that last take all of it, the quick ones of
        the attack stay as drawn, and the balance between the harmonics stays as random as it was.

        The correction is those harmonics added to the burst, rising over the first period and falling over the second:
        each period the loop then holds the whole of it, and it starts and ends at nothing. A strike while one still runs
        lets the old one fall from where it is.
    */
    class PluckEvening final
    {
    public:
        /** Everything the burst and the string will be at the strike, in the generator's own terms. */
        struct Strike
        {
            std::uint32_t rng;
            float state, coefficient; // the pick's low-pass
            int length;               // the burst, samples
            double period, hz, sampleRate;
            float damping, loopGain;  // the loop's low-pass and gain
            double delay, tap;        // the loop's read and Pick Position's, samples back
        };

        /** The next random number, -1..1. */
        static float randomAfter(std::uint32_t& rng) noexcept
        {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            return static_cast<float>(rng >> 8) * (2.0f / 16777216.0f) - 1.0f;
        }

        void reset() noexcept
        {
            at = 2.0f;
            oldLevel = 0.0f;
        }

        [[nodiscard]] bool running() const noexcept { return at < 2.0f; }

        /** The correction's next sample, in the units of the pick's low-pass. */
        float next() noexcept
        {
            float out = sumOf(now) * (at < 1.0f ? at : 2.0f - at);
            rotate(now, rotation);
            if (oldLevel > 0.0f)
            {
                out += sumOf(old) * oldLevel;
                rotate(old, rotation);
                oldLevel -= step;
            }
            at += step;
            return out;
        }

        void strike(const Strike& s) noexcept
        {
            leaveOld();
            now = {};
            step = static_cast<float>(1.0 / s.period);
            at = 0.0f;

            using Complex = std::complex<double>;
            const double omega = 2.0 * juce::MathConstants<double>::pi * s.hz / s.sampleRate;
            const auto count = static_cast<std::size_t>(std::clamp(audibleHz / s.hz, 1.0, static_cast<double>(harmonics)));

            // The burst, summed in blocks of at most an eighth of the highest harmonic's own period.
            const int block = std::max(1, static_cast<int>(s.period / (8.0 * harmonics)));
            Bank burst {}, phasor {}, perBlock {};
            const Complex blockTurn = std::polar(1.0, -omega * block), centre = std::polar(1.0, -0.5 * omega * (block - 1));
            const Complex sampleTurn = std::polar(1.0, omega);
            Complex turnOfBlock = blockTurn, start = centre, turnOfSample = sampleTurn;
            for (std::size_t k = 0; k < harmonics; ++k)
            {
                perBlock.set(k, turnOfBlock);
                phasor.set(k, start);
                rotation.set(k, turnOfSample);
                turnOfBlock *= blockTurn;
                start *= centre;
                turnOfSample *= sampleTurn;
            }
            std::uint32_t rng = s.rng;
            float state = s.state;
            for (int i = 0; i < s.length; i += block)
            {
                float sum = 0.0f;
                for (int j = std::min(block, s.length - i); j > 0; --j)
                {
                    state += (randomAfter(rng) - state) * s.coefficient;
                    sum += state;
                }
                for (std::size_t k = 0; k < harmonics; ++k)
                {
                    burst.re[k] += sum * phasor.re[k];
                    burst.im[k] += sum * phasor.im[k];
                }
                rotate(phasor, perBlock);
            }

            // What of each harmonic is heard over the window (its energy, the comb and the passes round the loop), and what
            // a burst from this low-pass holds of it on average: the sum over its random numbers of what each one leaves.
            const double passes = std::max(1.0, windowSeconds * s.hz);
            const double keep = 1.0 - static_cast<double>(s.coefficient);
            const double keepAll = std::pow(keep, s.length);
            const double squares = keep * keep * (1.0 - keepAll * keepAll) / (1.0 - keep * keep);
            const double readAt = std::ceil(s.delay) - s.delay; // the loop's 4-point read: its loss by where it reads
            const double r0 = ((-0.5 * readAt + 1.0) * readAt - 0.5) * readAt, r1 = (1.5 * readAt - 2.5) * readAt * readAt + 1.0;
            const double r2 = ((-1.5 * readAt + 2.0) * readAt + 0.5) * readAt, r3 = (0.5 * readAt - 0.5) * readAt * readAt;
            const Complex one = std::polar(1.0, -omega), oneTap = std::polar(1.0, -omega * s.tap), oneBurst = std::polar(1.0, -omega * s.length);
            Complex z = one, tap = oneTap, whole = oneBurst;
            std::array<double, harmonics> heard {}, share {};
            double drawn = 0.0, mean = 0.0, meanSquares = 0.0, longest = 0.0;
            for (std::size_t k = 0; k < count; ++k)
            {
                const double pass = std::norm(s.loopGain * (1.0 - static_cast<double>(s.damping)) / (1.0 - static_cast<double>(s.damping) * z)
                                              * (r0 * z + r1 + (r2 + r3 * std::conj(z)) * std::conj(z)));
                share[k] = pass < 1.0 - 1.0e-9 ? (1.0 - std::pow(pass, passes)) / (1.0 - pass) : passes;
                longest = std::max(longest, share[k]);
                const double weight = share[k] * std::norm(1.0 - tap) * std::pow(static_cast<double>(k + 1), -lowerCountMore);

                const Complex q = keep * z, qAll = keepAll * whole;
                const double fresh = static_cast<double>(s.coefficient) * s.coefficient / 3.0
                                     * (s.length - 2.0 * (q * (1.0 - qAll) / (1.0 - q)).real() + squares);
                const double left = static_cast<double>(s.state) * s.state * std::norm(keep * (1.0 - qAll)); // of the pluck before
                const double expected = weight * (fresh + left) / std::norm(1.0 - q);

                const double harmonic = 0.5 * omega * static_cast<double>(k + 1);
                const double blockLoss = std::sin(block * harmonic) / (block * std::sin(harmonic));
                burst.re[k] = static_cast<float>(burst.re[k] / blockLoss);
                burst.im[k] = static_cast<float>(burst.im[k] / blockLoss);
                heard[k] = weight * (static_cast<double>(burst.re[k]) * burst.re[k] + static_cast<double>(burst.im[k]) * burst.im[k]);

                drawn += heard[k];
                mean += expected;
                meanSquares += expected * expected;
                z *= one;
                tap *= oneTap;
                whole *= oneBurst;
            }
            if (! (drawn > 0.0 && mean > 0.0))
                return;

            // The target is the average in dB, not in energy, so the sound keeps its level: a sum of n equal random
            // energies lies ln(n) - digamma(n) under its mean, n being how many harmonics count here.
            const double n = mean * mean / meanSquares;
            const double target = std::log(mean) - 0.5 / n - 1.0 / (12.0 * n * n);
            constexpr double most = mostGainDb * 0.11512925464970229; // dB to the logarithm of a gain
            double gain = 0.0;                                       // the logarithm of the gain, found by Newton's steps
            for (int i = 0; i < 12; ++i)
            {
                double energy = 0.0, slope = 0.0;
                for (std::size_t k = 0; k < count; ++k)
                {
                    const double e = heard[k] * std::exp(2.0 * share[k] / longest * gain);
                    energy += e;
                    slope += 2.0 * share[k] / longest * e;
                }
                const double move = (target - std::log(energy)) * energy / slope;
                gain = std::clamp(gain + move, -most, most);
                if (std::abs(move) < 1.0e-4)
                    break;
            }

            for (std::size_t k = 0; k < count; ++k)
            {
                const auto add = static_cast<float>(2.0 / s.period * (std::exp(share[k] / longest * gain) - 1.0));
                now.re[k] = add * burst.re[k]; // the harmonic as drawn, times what its gain adds
                now.im[k] = add * burst.im[k];
            }
        }

    private:
        // Measured (D713): fewer harmonics leave the bass less even, more cost more at the strike; a shorter window leaves
        // the 300 ms less even; a gain held to 20 dB leaves the highest keys less even, 30 dB is as good as none. The harmonics
        // count by k^-0.25: evenly counted, a string behind a low-pass is less even; by k^-0.5, every string is.
        static constexpr std::size_t harmonics = 32;
        static constexpr double windowSeconds = 0.3;
        static constexpr double audibleHz = 20000.0;
        static constexpr double mostGainDb = 30.0;
        static constexpr double lowerCountMore = 0.25;

        struct Bank
        {
            // plain arrays: the compiler takes them four at a time in the optimised Debug build too
            alignas(16) float re[harmonics] {};
            alignas(16) float im[harmonics] {};

            void set(std::size_t k, std::complex<double> v) noexcept
            {
                re[k] = static_cast<float>(v.real());
                im[k] = static_cast<float>(v.imag());
            }
        };

        static void rotate(Bank& bank, const Bank& by) noexcept
        {
            for (std::size_t k = 0; k < harmonics; ++k)
            {
                const float re = bank.re[k] * by.re[k] - bank.im[k] * by.im[k];
                bank.im[k] = bank.re[k] * by.im[k] + bank.im[k] * by.re[k];
                bank.re[k] = re;
            }
        }

        /** What still runs, as it stands, falls to nothing over a period of its own while the new one rises. */
        void leaveOld() noexcept
        {
            const float level = ! running() ? 0.0f : at < 1.0f ? at : 2.0f - at;
            const float before = std::max(0.0f, oldLevel);
            oldLevel = level > 0.0f || before > 0.0f ? 1.0f : 0.0f;
            for (std::size_t k = 0; k < harmonics; ++k)
            {
                old.re[k] = now.re[k] * level + old.re[k] * before;
                old.im[k] = now.im[k] * level + old.im[k] * before;
            }
        }

        static float sumOf(const Bank& bank) noexcept
        {
            float lanes[4] {};
            for (std::size_t k = 0; k < harmonics; k += 4)
                for (std::size_t lane = 0; lane < 4; ++lane)
                    lanes[lane] += bank.re[k + lane];
            return lanes[0] + lanes[1] + (lanes[2] + lanes[3]);
        }

        Bank now, old, rotation;
        float at = 2.0f, step = 0.0f; // how far now's rise and fall are, in periods
        float oldLevel = 0.0f;        // old's, falling to 0
    };

    class StringGenerator final
    {
    public:
        enum Param : int { decay = 0, damping, pick, position, release, excitation, paramCount };
        static constexpr int latencySamples = generatorLatencySamples;
        static constexpr float lowestHz = 20.0f;

        static const ModuleDescriptor& descriptor()
        {
            static const ModuleDescriptor d {
                "String", 1,
                {{ { "decay",   "Decay",         0.1f,  20.0f, 4.0f, Skew::logarithmic, Unit::generic, true },
                   { "damp",    "Damping",       0.0f,  1.0f,  0.3f, Skew::linear,      Unit::percent, true },
                   { "pick",    "Pick",          0.0f,  1.0f,  0.7f, Skew::linear,      Unit::percent, true },
                   { "pos",     "Pick Position", 0.02f, 0.5f,  0.2f, Skew::linear,      Unit::percent, true },
                   { "release", "Release Damp",  0.0f,  1.0f,  0.6f, Skew::linear,      Unit::percent, true },
                   { "excite",  "Excitation",    0.0f,  1.0f,  0.0f, Skew::linear,      Unit::choice,  false, "Noise|Click" } }},
                paramCount };
            return d;
        }

        static int lineLength(double sampleRate) noexcept { return static_cast<int>(std::ceil(sampleRate / lowestHz)) + 8; }

        static std::size_t memoryFloats(double sampleRate, int maxSubBlock)
        {
            return static_cast<std::size_t>(lineLength(sampleRate)) + static_cast<std::size_t>(std::max(1, maxSubBlock));
        }

        void prepare(double newSampleRate, int maxSubBlock, SlotMemory& memory) noexcept
        {
            sampleRate = std::max(1000.0, newSampleRate);
            length = lineLength(sampleRate);
            line = memory.take(static_cast<std::size_t>(length));
            signalTrack = memory.take(static_cast<std::size_t>(std::max(1, maxSubBlock)));
            dcCoefficient = static_cast<float>(1.0 - 2.0 * juce::MathConstants<double>::pi * 15.0 / sampleRate);
            // Its own sequence from the slot's seed (no global count: D162 rule 3).
            rng = (memory.seed() + 1u) * 2654435761u ^ 0x7F4A7C15u;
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
            std::fill(line.begin(), line.end(), 0.0f);
            std::fill(signalTrack.begin(), signalTrack.end(), 0.0f);
            write = 0;
            loopState = exciteState = dcIn = dcOut = 0.0f;
            exciteRemaining = exciteTotal = 0;
            evening.reset();
            strikePending = false;
            gateOpen = false;
            primed = false;
            ring.fill(0.0f);
            cursor = 0;
            input = {};
        }

        void noteOn(const NoteContext&) noexcept
        {
            strikePending = true;
            gateOpen = true;
        }

        /** The same voice again: pluck the ringing string. */
        void strike() noexcept
        {
            strikePending = true;
            gateOpen = true;
        }

        void noteOff() noexcept { gateOpen = false; }

        void setLink(const GeneratorLink& in) noexcept { input = in; }
        [[nodiscard]] GeneratorLink link() const noexcept { return { signalTrack.data(), nullptr }; }

        /** The loop low-pass's phase delay in samples at a frequency, for a coefficient a. */
        [[nodiscard]] static double loopFilterDelay(double a, double omega) noexcept
        {
            return omega > 0.0 ? std::atan2(a * std::sin(omega), 1.0 - a * std::cos(omega)) / omega : a / (1.0 - a);
        }

        /** The loop low-pass's coefficient at the voices' rate, for one meant for 96 kHz. A one-pole low-pass takes
            1 + 4a / (1 - a)^2 * sin^2(omega / 2) of a harmonic's energy each time round, and at twice the rate the sine is
            half as large: the same coefficient lets the string ring longer. So a / (1 - a)^2 goes by the square of the rate
            (CoolSynth's D715). 88.2 and 96 kHz, the voices at Quality Standard, keep the coefficient as it is. */
        [[nodiscard]] static float dampingAtRate(float a, double rate) noexcept
        {
            const double times = std::exp2(std::round(std::log2(rate / 96000.0)));
            if (times == 1.0 || a <= 0.0f)
                return a;
            const double k = times * times * static_cast<double>(a) / ((1.0 - static_cast<double>(a)) * (1.0 - static_cast<double>(a)));
            return static_cast<float>((2.0 * k + 1.0 - std::sqrt(4.0 * k + 1.0)) / (2.0 * k));
        }

        void process(float* left, float* right, int numSamples, const SlotParams& params) noexcept
        {
            if (line.size() < static_cast<std::size_t>(length) || length < 16)
            {
                std::fill_n(left, numSamples, 0.0f);
                std::fill_n(right, numSamples, 0.0f);
                return;
            }

            const double hz = juce::jlimit(static_cast<double>(lowestHz), 0.2 * sampleRate, static_cast<double>(params.frequencyHz));
            const double period = sampleRate / hz;
            const double omega = 2.0 * juce::MathConstants<double>::pi * hz / sampleRate;
            const float a = dampingAtRate(0.9f * juce::jlimit(0.0f, 1.0f, params.p[damping]), sampleRate);
            const double targetDelay = juce::jlimit(2.0, static_cast<double>(length - 4), period - loopFilterDelay(a, omega));

            double t60 = juce::jlimit(0.1, 20.0, static_cast<double>(params.p[decay]));
            if (! gateOpen)
            {
                const double releaseAmount = juce::jlimit(0.0, 1.0, static_cast<double>(params.p[release]));
                if (releaseAmount > 0.0)
                    t60 = std::min(t60, 3.0 * std::pow(0.01, releaseAmount)); // 3 s down to 30 ms
            }
            const float loopGain = static_cast<float>(std::pow(10.0, -3.0 / (hz * t60)));

            // The pluck's brightness is a cutoff counted in harmonics of the note (1.5 soft to 40 bright),
            // so its energy sits where the string can ring, not in an ultrasonic tick that dies at once.
            const float pickAmount = juce::jlimit(0.0f, 1.0f, params.p[pick]);
            const double pickHz = std::min(18000.0, hz * (1.5 + 38.5 * static_cast<double>(pickAmount * pickAmount)));
            const float exciteCoefficient = static_cast<float>(1.0 - std::exp(-2.0 * juce::MathConstants<double>::pi * pickHz / sampleRate));
            const bool click = params.p[excitation] >= 0.5f;
            // At least two samples back, so the 4-point read stays behind the write position.
            const double targetTap = std::max(2.0, juce::jlimit(0.02, 0.5, static_cast<double>(params.p[position])) * period);

            if (strikePending)
            {
                exciteTotal = std::max(8, static_cast<int>(std::ceil(period)));
                exciteRemaining = exciteTotal;
                strikePending = false;
                if (! click)
                    evening.strike({ rng, exciteState, exciteCoefficient, exciteTotal, period, hz, sampleRate, a, loopGain,
                                     targetDelay, targetTap });
            }
            if (! primed)
            {
                delay = targetDelay;
                tapOffset = targetTap;
                primed = true;
            }
            const double delayStep = (targetDelay - delay) / static_cast<double>(std::max(1, rampLength(params, numSamples)));
            // The pick tap moves with the delay, a step every sample, not once a sub-block (audit C11).
            const double tapStep = (targetTap - tapOffset) / static_cast<double>(std::max(1, rampLength(params, numSamples)));
            // Filtered noise loses level as the filter closes: bring it back, so Pick changes colour, not loudness.
            const float exciteMakeup = std::sqrt((2.0f - exciteCoefficient) / exciteCoefficient);

            const PanRamp panRamp(params, numSamples); // the pan moves across the sub-block (M1)
            // The amount ramps across the sub-block from the last one's (audit L3, combineAmountRamp).
            const SubBlockRamp amountRamp = combineAmountRamp(params, numSamples);
            const bool useRing = params.combine == Combine::ring && input.signal != nullptr;
            const bool useAm = params.combine == Combine::am && input.signal != nullptr;

            for (int s = 0; s < numSamples; ++s)
            {
                delay += delayStep;
                tapOffset += tapStep;

                float excite = 0.0f;
                if (exciteRemaining > 0)
                {
                    const int index = exciteTotal - exciteRemaining;
                    if (click)
                    {
                        // A raised-cosine pulse: half the period wide at Pick 0 (a finger's pad), a twentieth at Pick 1.
                        const float share = 0.5f - 0.45f * pickAmount;
                        const float width = std::max(4.0f, static_cast<float>(exciteTotal) * share);
                        const float x = static_cast<float>(index) / width;
                        // The narrower the pulse the taller, so Pick changes colour and not loudness: equal energy.
                        excite = x < 1.0f ? (0.5f - 0.5f * std::cos(juce::MathConstants<float>::twoPi * x)) / std::sqrt(share) : 0.0f;
                    }
                    else
                    {
                        exciteState += (nextRandom() - exciteState) * exciteCoefficient;
                        excite = 0.6f * exciteMakeup * exciteState;
                    }
                    --exciteRemaining;
                }

                if (evening.running())
                    excite += 0.6f * exciteMakeup * evening.next();

                const float delayed = read(delay);
                loopState = (1.0f - a) * delayed + a * loopState;
                const float in = excite + loopGain * loopState;
                line[static_cast<std::size_t>(write)] = std::abs(in) < 1.0e-20f ? 0.0f : in;

                // Pick position: the string against itself that share of a period earlier.
                const float tapped = 0.6f * (in - read(tapOffset));
                write = (write + 1) % length;

                const float blocked = tapped - dcIn + dcCoefficient * dcOut;
                dcIn = tapped;
                dcOut = blocked;

                const unsigned int now = cursor & 3u;
                ring[now] = blocked;
                float out = ring[(cursor + 2u) & 3u];
                ++cursor;

                if (useRing || useAm)
                {
                    const float m = input.signal[s];
                    const float amountNow = amountRamp.at(s);
                    out *= useRing ? 1.0f - amountNow + amountNow * m : 1.0f - 0.5f * amountNow * (1.0f - m);
                }
                left[s] = out * panRamp.leftAt(s);
                right[s] = out * panRamp.rightAt(s);
                signalTrack[static_cast<std::size_t>(s)] = out;
            }
        }

    private:
        /** The line's content `delaySamples` before the write position, 4-point Hermite. */
        float read(double delaySamples) const noexcept
        {
            const double position = static_cast<double>(write) - delaySamples;
            const double f = std::floor(position);
            const float t = static_cast<float>(position - f);
            const int base = static_cast<int>(f);
            auto at = [&](int index)
            {
                index %= length;
                if (index < 0)
                    index += length;
                return line[static_cast<std::size_t>(index)];
            };
            const float xm1 = at(base - 1), x0 = at(base), x1 = at(base + 1), x2 = at(base + 2);
            const float c1 = 0.5f * (x1 - xm1);
            const float c2 = xm1 - 2.5f * x0 + 2.0f * x1 - 0.5f * x2;
            const float c3 = 0.5f * (x2 - xm1) + 1.5f * (x0 - x1);
            return ((c3 * t + c2) * t + c1) * t + x0;
        }

        float nextRandom() noexcept { return PluckEvening::randomAfter(rng); }

        double sampleRate = 96000.0;
        int length = 0;
        int write = 0;
        double delay = 100.0;
        double tapOffset = 2.0; // the pick tap's distance behind the write position, samples
        bool primed = false;
        bool strikePending = false;
        bool gateOpen = false;
        int exciteRemaining = 0, exciteTotal = 0;
        float loopState = 0.0f, exciteState = 0.0f;
        float dcCoefficient = 0.999f, dcIn = 0.0f, dcOut = 0.0f;
        std::array<float, 4> ring {};
        unsigned int cursor = 0;
        std::uint32_t rng = 1, rngStart = 1;
        PluckEvening evening;
        std::span<float> line, signalTrack;
        GeneratorLink input {};
    };

    static_assert(Module<StringGenerator>);
}
