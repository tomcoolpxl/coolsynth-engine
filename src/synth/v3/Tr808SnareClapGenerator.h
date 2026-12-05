#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>

#include <juce_core/juce_core.h>

#include "CircuitWatch.h"
#include "Module.h"
#include "Tr808Clap.h"
#include "Tr808Snare.h"

/*
    The 808 Snare & Clap generator (D256): the TR-808's snare drum and its hand clap or maracas, each its own circuit
    (Tr808Snare.h, Tr808Clap.h), in one slot that a kit voice plays (the part's Kit play mode, Part.h): each note
    strikes its instrument, the instruments ring together.

    The keys are General MIDI's with an alternate: snare 38 and 40, clap 39, maracas 70. The clap and the maracas share
    their circuit, as on the machine: the key sets its switch (SW12) before the hit; a struck maracas leaves a ringing
    clap's tail ringing, and the other way round.

    The knobs are the 808's own four (the snare's Level, Tone and Snappy; the clap's and maracas' Level) with its pots'
    tapers (levels audio, Tone and Snappy linear), then Accent, which moves each hit's trigger between 4.7 and 11.5 V
    with its velocity (D258), and six bends, each at the machine's own value at 12 o'clock: the snare's Tune (its shells'
    capacitors, an octave either way) and Decay (its shells' damping, a quarter to four times), Snappy Decay (its
    envelope's capacitors), the clap's Decay (its reverb's envelope), Spread (its claps' timing, half to twice) and the
    maracas' Decay. The circuits share the machine's white noise bus: 130 mV rms at TP4, its band as C202 (22 pF across
    R130) sets it. The key does not tune the drums, nor do the slot's pitch and the bend. Mono, two samples late like
    every generator; a circuit runs from its hit until it has rung down, then rests and costs nothing, and its next hit
    starts from rest.
*/
namespace coolsynth::synth::v3
{
    class Tr808SnareClapGenerator final
    {
    public:
        enum Param : int { sdLevel = 0, sdTone, sdSnappy, cpLevel, accent, sdTune, sdDecay, snappyDecay, cpDecay, cpSpread, maDecay,
                           paramCount };
        enum Instrument : int { snareDrum = 0, clapPair, instrumentCount };

        static constexpr int latencySamples = generatorLatencySamples;
        static constexpr double circuitVoltsToLevel = 0.18; // as the Kick's 808: the circuits' volts to the slot's level
        static constexpr double silentLevel = 1.0e-4;       // -80 dB: an instrument has rung down
        static constexpr double shedFadeSeconds = 0.005;    // a shed instrument's fade: the voice's steal fade (D170)
        /** The white noise's density, volts per root hertz: 130 mV rms over C202's band, a pole at 7.2 kHz. */
        static constexpr double noiseDensity = 0.13 / 106.60; // the band: pi / 2 times 1 / (2 pi 1 MOhm 22 pF), 11.36 kHz
        static constexpr double noisePoleHz = 1.0 / (2.0 * 3.141592653589793 * 1.0e6 * 22.0e-12);

        static const ModuleDescriptor& descriptor()
        {
            static const ModuleDescriptor d {
                "808 Snare & Clap", 1,
                {{ { "sdLevel",  "SD Level",      0.0f, 1.0f, 0.8f, Skew::linear, Unit::percent, true },
                   { "sdTone",   "SD Tone",       0.0f, 1.0f, 0.5f, Skew::linear, Unit::percent, true },
                   { "sdSnappy", "SD Snappy",     0.0f, 1.0f, 0.5f, Skew::linear, Unit::percent, true },
                   { "cpLevel",  "CP/MA Level",   0.0f, 1.0f, 0.8f, Skew::linear, Unit::percent, true },
                   { "accent",   "Accent",        0.0f, 1.0f, 0.5f, Skew::linear, Unit::percent, true },
                   { "sdTune",   "SD Tune",       0.0f, 1.0f, 0.5f, Skew::linear, Unit::percent, true },
                   { "sdDecay",  "SD Decay",      0.0f, 1.0f, 0.5f, Skew::linear, Unit::percent, true },
                   { "snDecay",  "Snappy Decay",  0.0f, 1.0f, 0.5f, Skew::linear, Unit::percent, true },
                   { "cpDecay",  "CP Decay",      0.0f, 1.0f, 0.5f, Skew::linear, Unit::percent, true },
                   { "cpSpread", "CP Spread",     0.0f, 1.0f, 0.5f, Skew::linear, Unit::percent, true },
                   { "maDecay",  "MA Decay",      0.0f, 1.0f, 0.5f, Skew::linear, Unit::percent, true } }},
                paramCount };
            return d;
        }

        /** The instrument a key strikes, and whether it is the pair's other one (maracas); -1 for no instrument. */
        static constexpr int instrumentFor(int note, bool& other) noexcept
        {
            other = false;
            switch (note)
            {
                case 38: case 40: return snareDrum;
                case 39:          return clapPair;
                case 70:          other = true; return clapPair;
                default:          return -1;
            }
        }

        /** A bend knob's factor: the machine's own value at 12 o'clock, `span` times either way at the ends. */
        static double bendScale(double turn, double span) noexcept { return std::pow(span, 2.0 * (std::clamp(turn, 0.0, 1.0) - 0.5)); }

        static std::size_t memoryFloats(double, int maxSubBlock) { return static_cast<std::size_t>(std::max(1, maxSubBlock)); }

        /** The circuits' rest states, solved once: call it off the audio thread. */
        static void warmUp() noexcept
        {
            Tr808Snare::warmUp();
            Tr808Clap::warmUp();
        }

        /** Every instrument starts each hit from rest, silent by itself: the voice may open its amplifier at once (D251). */
        static bool startsFromRest(const float*) noexcept { return true; }

        void prepare(double newSampleRate, int maxSubBlock, SlotMemory& memory) noexcept
        {
            sampleRate = std::max(1000.0, newSampleRate);
            signalTrack = memory.take(static_cast<std::size_t>(std::max(1, maxSubBlock)));
            rngStart = ((memory.seed() + 1u) * 2654435761u) ^ 0x5DC9u;
            if (rngStart == 0)
                rngStart = 1;
            rng = rngStart;
            snare.prepare(sampleRate);
            clap.prepare(sampleRate);
            noiseSigma = noiseDensity * std::sqrt(0.5 * sampleRate);
            // C202's pole by the bilinear transform, prewarped to it.
            const double k = std::tan(3.141592653589793 * noisePoleHz / sampleRate);
            noiseB = k / (1.0 + k);
            noiseA = (k - 1.0) / (k + 1.0);
            reset();
        }

        /** Back to the random numbers it was prepared with: a defined start (D222). */
        void reseed() noexcept { rng = rngStart; }

        void reset() noexcept
        {
            // The clap's switch back on the clap, as a fresh kit.
            clap.setMaracas(false);
            snare.rest();
            clap.rest();
            capture.stop(); // a capture under way ends with the reset (D317)
            board.stop();
            pending.fill(false);
            pendingOther.fill(false);
            pendingVelocity.fill(1.0f);
            running.fill(false);
            level.fill(0.0);
            shedding.fill(false);
            shedGain.fill(1.0);
            sinceHit.fill(1.0e9);
            noiseState = 0.0;
            noiseLast = 0.0;
            ring.fill(0.0f);
            cursor = 0;
            ownOutputs.reset();
            std::fill(signalTrack.begin(), signalTrack.end(), 0.0f);
            input = {};
            applied.fill(-1.0f);
            currentNote = 60;
        }

        void noteOn(const NoteContext& note) noexcept
        {
            currentNote = note.noteNumber;
            hit(note.noteNumber, note.velocity);
        }

        /** The kit voice plays another key: the next strike is that key's instrument. */
        void noteChanged(int noteNumber) noexcept { currentNote = noteNumber; }

        /** The kit voice struck again: the key's instrument is hit while the others ring. */
        void strike(float velocity) noexcept { hit(currentNote, velocity); }

        void setLink(const GeneratorLink& in) noexcept { input = in; }
        [[nodiscard]] GeneratorLink link() const noexcept { return { signalTrack.data(), nullptr }; }

        /** The voice waits for every instrument to ring down before it releases. */
        [[nodiscard]] bool holdsRelease() const noexcept { return anyPending() || anyRunning(); }
        /** The overload's emergency (D222, D258): the quietest ringing instrument's level, -1 with none ringing. */
        [[nodiscard]] float quietestInstrumentLevel() const noexcept
        {
            const int k = quietestRinging();
            return k < 0 ? -1.0f : static_cast<float>(level[static_cast<std::size_t>(k)]);
        }
        /** ... and it fades out over the steal fade, the other instruments ringing on. */
        bool shedQuietestInstrument() noexcept
        {
            const int k = quietestRinging();
            if (k < 0)
                return false;
            shedding[static_cast<std::size_t>(k)] = true;
            return true;
        }
        [[nodiscard]] bool silentUntilNextNote() const noexcept { return ! anyPending() && ! anyRunning(); }

        void process(float* left, float* right, int numSamples, const SlotParams& params) noexcept
        {
            configure(params);
            const float accentAmount = juce::jlimit(0.0f, 1.0f, params.p[accent]);
            const double follow = std::exp(-1.0 / (0.02 * sampleRate)); // each instrument's level follower, for its end
            const double settleSamples = 0.05 * sampleRate;             // a hit runs at least this long
            const double shedStep = 1.0 / (shedFadeSeconds * sampleRate); // a shed instrument's fade a sample
            const float amount = juce::jlimit(0.0f, 1.0f, params.combineAmount);
            // The amount ramps across the sub-block from the last one's (audit L3, combineAmountRamp).
            const SubBlockRamp amountRamp = combineAmountRamp(params, numSamples);
            const bool useRing = params.combine == Combine::ring && input.signal != nullptr;
            const bool useAm = params.combine == Combine::am && input.signal != nullptr;
            // Each instrument's light; and those heard (the 808's WAV export, CoolSynth's D331): all play as ever, only
            // these sound.
            static constexpr std::array<int, instrumentCount> lights { CircuitWatch::snare, CircuitWatch::clap };
            const std::uint32_t heard = params.watch != nullptr ? params.watch->heardMask() : CircuitWatch::allHeard;
            // Those on their own outputs (CoolSynth's D343), out of the sum; mono, at the pan's two gains' mean.
            const std::uint32_t separate = ownOutputs.begin(params.taps, lights, ring, cursor);
            const float panAngle = (juce::jlimit(-1.0f, 1.0f, params.pan) + 1.0f) * 0.25f * juce::MathConstants<float>::pi;
            const float gainLeft = std::cos(panAngle), gainRight = std::sin(panAngle);
            const float gainMono = 0.5f * (gainLeft + gainRight);

            for (int s = 0; s < numSamples; ++s)
            {
                for (int k = 0; k < instrumentCount; ++k)
                {
                    const auto i = static_cast<std::size_t>(k);
                    if (! pending[i])
                        continue;
                    pending[i] = false;
                    const double volts = Tr808BassDrum::triggerFor(static_cast<double>(accentAmount * pendingVelocity[i]));
                    if (k == snareDrum)
                    {
                        if (! running[i])
                            snare.rest(); // rung down: its next hit starts from rest
                        snare.trigger(volts);
                        capture.begin<Tr808Snare>(params.watch, CircuitWatch::snare, snareDrum); // D318
                        board.hit(params.watch, CircuitWatch::snare, snare); // the board's nodes (D320)
                    }
                    else
                    {
                        if (! running[i])
                            clap.rest();
                        clap.select(pendingOther[i]);
                        clap.trigger(volts);
                        if (! pendingOther[i]) // the clap's sheet; not the maracas
                            capture.begin<Tr808Clap>(params.watch, CircuitWatch::clap, clapPair);
                        board.hit(params.watch, CircuitWatch::clap, clap);
                    }
                    running[i] = true;
                    shedding[i] = false;
                    shedGain[i] = 1.0;
                    sinceHit[i] = 0.0;
                }

                // The white noise bus, while an instrument may pass it.
                double white = 0.0;
                if (running[snareDrum] || running[clapPair])
                    white = nextWhite();

                double sum = 0.0;
                for (int k = 0; k < instrumentCount; ++k)
                {
                    const auto i = static_cast<std::size_t>(k);
                    if (! running[i])
                        continue;
                    double y = 0.0;
                    if (k == snareDrum)
                    {
                        y = snare.process(white);
                        if (capture.instrument() == snareDrum)
                            capture.after(snare, sampleRate);
                        board.after(params.watch, CircuitWatch::snare, snare, sampleRate);
                    }
                    else
                    {
                        y = clap.process(white);
                        if (capture.instrument() == clapPair)
                            capture.after(clap, sampleRate);
                        board.after(params.watch, CircuitWatch::clap, clap, sampleRate);
                    }
                    y *= circuitVoltsToLevel;
                    if (shedding[i])
                    {
                        // Shed by the overload's emergency (D258): out over the steal fade; its next hit starts from
                        // rest, as after it rings down.
                        shedGain[i] = std::max(0.0, shedGain[i] - shedStep);
                        y *= shedGain[i];
                        if (shedGain[i] <= 0.0)
                        {
                            shedding[i] = false;
                            running[i] = false;
                            continue;
                        }
                    }
                    level[i] = std::max(std::abs(y), level[i] * follow);
                    sinceHit[i] += 1.0;
                    if (level[i] <= silentLevel && sinceHit[i] > settleSamples)
                        running[i] = false; // rung down: it rests until its next hit
                    if (((heard >> lights[i]) & 1u) == 0u)
                        continue;
                    if (((separate >> k) & 1u) != 0u)
                        ownOutputs.put(k, y);
                    else
                        sum += y;
                }

                // Two samples late, as every generator.
                const unsigned int now = cursor & 3u;
                ring[now] = static_cast<float>(sum);
                float out = ring[(cursor + 2u) & 3u];
                const float apart = separate != 0u ? ownOutputs.step(cursor) : 0.0f;
                ++cursor;

                float shape = 1.0f;
                if (useRing || useAm)
                {
                    const float m = input.signal[s];
                    const float amountNow = amountRamp.at(s);
                    shape = useRing ? 1.0f - amountNow + amountNow * m : 1.0f - 0.5f * amountNow * (1.0f - m);
                    out *= shape;
                }
                left[s] = out;
                right[s] = out;
                signalTrack[static_cast<std::size_t>(s)] = out;
                if (separate != 0u)
                {
                    // the next slot's link is the whole generator, the separated instruments too
                    signalTrack[static_cast<std::size_t>(s)] = out + apart * shape;
                    ownOutputs.write(params.taps, lights, s, shape * gainMono);
                }
            }

            for (int s = 0; s < numSamples; ++s)
            {
                left[s] *= gainLeft;
                right[s] *= gainRight;
            }
            // Each instrument's level, for a panel to show as it plays (CoolSynth's D313); nothing without a watch.
            if (params.watch != nullptr)
            {
                for (int k = 0; k < instrumentCount; ++k)
                    if (running[static_cast<std::size_t>(k)])
                        params.watch->raise(lights[static_cast<std::size_t>(k)], static_cast<float>(level[static_cast<std::size_t>(k)]));
                params.watch->reported();
            }
        }

        // For tests.
        [[nodiscard]] bool isRunningForTesting(int instrument) const noexcept { return running[static_cast<std::size_t>(instrument)]; }
        /** The clap's circuit, for fitting its parts (D258). */
        Tr808Clap& clapForTesting() noexcept { return clap; }
        [[nodiscard]] const Tr808Snare& snareForTesting() const noexcept { return snare; }
        [[nodiscard]] const Tr808Clap& clapForTesting() const noexcept { return clap; }

    private:
        /** The knobs to the circuits, once a block; a circuit's part is set again only when its knob has moved. */
        void configure(const SlotParams& params) noexcept
        {
            const auto moved = [this, &params](int index)
            {
                const auto i = static_cast<std::size_t>(index);
                const float value = params.p[i];
                if (std::abs(value - applied[i]) <= 1.0e-5f)
                    return false;
                applied[i] = value;
                return true;
            };
            const auto knob = [&params](int index) { return juce::jlimit(0.0, 1.0, static_cast<double>(params.p[static_cast<std::size_t>(index)])); };
            if (moved(sdLevel))
                snare.setLevel(knob(sdLevel));
            if (moved(sdTone))
                snare.setTone(knob(sdTone));
            if (moved(sdSnappy))
                snare.setSnappy(knob(sdSnappy));
            if (moved(cpLevel))
                clap.setLevel(knob(cpLevel));
            if (moved(sdTune))
                snare.setTuneScale(bendScale(knob(sdTune), 2.0));
            if (moved(sdDecay))
                snare.setDecayScale(bendScale(knob(sdDecay), 4.0));
            if (moved(snappyDecay))
                snare.setSnappyDecayScale(bendScale(knob(snappyDecay), 4.0));
            if (moved(cpDecay))
                clap.setDecayScale(bendScale(knob(cpDecay), 4.0));
            if (moved(cpSpread))
                clap.setSpreadScale(bendScale(knob(cpSpread), 2.0));
            if (moved(maDecay))
                clap.setMaracasDecayScale(bendScale(knob(maDecay), 4.0));
        }

        void hit(int note, float velocity) noexcept
        {
            bool other = false;
            const int k = instrumentFor(note, other);
            if (k < 0)
                return;
            const auto i = static_cast<std::size_t>(k);
            pending[i] = true;
            pendingOther[i] = other;
            pendingVelocity[i] = juce::jlimit(0.0f, 1.0f, velocity);
        }

        [[nodiscard]] bool anyPending() const noexcept { return std::any_of(pending.begin(), pending.end(), [](bool p) { return p; }); }
        [[nodiscard]] bool anyRunning() const noexcept { return std::any_of(running.begin(), running.end(), [](bool r) { return r; }); }
        [[nodiscard]] int quietestRinging() const noexcept
        {
            int best = -1;
            for (int k = 0; k < instrumentCount; ++k)
            {
                const auto i = static_cast<std::size_t>(k);
                if (running[i] && ! shedding[i] && ! pending[i] && (best < 0 || level[i] < level[static_cast<std::size_t>(best)]))
                    best = k;
            }
            return best;
        }

        /** One sample of the white noise bus, volts: Gaussian white noise (four uniforms summed) through C202's pole. */
        double nextWhite() noexcept
        {
            double u = 0.0;
            for (int j = 0; j < 4; ++j)
            {
                rng ^= rng << 13;
                rng ^= rng >> 17;
                rng ^= rng << 5;
                u += static_cast<double>(rng >> 8) * (1.0 / 16777216.0) - 0.5;
            }
            const double white = u * std::sqrt(3.0) * noiseSigma; // four uniforms on +-0.5 have a variance of 1/3
            // A one-pole low-pass, (1 + z^-1) b / (1 + a z^-1).
            const double y = noiseB * (white + noiseLast) - noiseA * noiseState;
            noiseLast = white;
            noiseState = y;
            return y;
        }

        double sampleRate = 96000.0;
        Tr808Snare snare;
        Tr808Clap clap;
        CircuitCapture capture; // a hit's circuit captured for a panel (D317)
        BoardFeed board;        // and every instrument's board nodes (D320)
        std::array<bool, instrumentCount> pending {}, pendingOther {}, running {};
        std::array<float, instrumentCount> pendingVelocity {};
        std::array<double, instrumentCount> level {}, sinceHit {};
        std::array<bool, instrumentCount> shedding {}; // the overload's emergency fades it out (D258)
        std::array<double, instrumentCount> shedGain {};
        std::array<float, paramCount> applied {};
        int currentNote = 60;
        double noiseSigma = 0.0, noiseB = 0.0, noiseA = 0.0, noiseState = 0.0, noiseLast = 0.0;
        std::array<float, 4> ring {};
        unsigned int cursor = 0;
        OwnOutputs<instrumentCount> ownOutputs; // the instruments on their own outputs (CoolSynth's D343)
        std::uint32_t rng = 1, rngStart = 1;
        std::span<float> signalTrack;
        GeneratorLink input {};
    };

    static_assert(Module<Tr808SnareClapGenerator>);
}
