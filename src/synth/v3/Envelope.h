#pragma once

#include <algorithm>
#include <cmath>

/*
    V3 envelope (docs/design/DESIGN_V3.md section 4.3).

    Delay, attack, hold, decay, sustain, release. Every segment lasts exactly its programmed time
    and follows an exponential curve of adjustable sign and depth,
        shape(t) = (e^(c t) - 1) / (e^c - 1),   t in 0..1,
    where a negative curve starts fast and settles slowly (an RC charge, the analogue feel), zero
    is a straight line and a positive curve starts slowly. Velocity sets the peak, so a retrigger
    with a different velocity moves to the new level without a jump. A retrigger continues from the
    current level and shortens the attack by the distance already covered. Times can shrink with
    the key, as plucked and struck instruments do. Loop cycles attack, hold and decay while the
    gate is held; one-shot runs to the end of the decay whatever the gate does. Sustain changes
    are followed with 5 ms smoothing.
*/
namespace coolsynth::synth::v3
{
    class Envelope final
    {
    public:
        struct Parameters
        {
            float delay = 0.0f;   // seconds before the attack; from silence only
            float attack = 0.005f;
            float attackFromSilence = -1.0f; // an attack that starts from silence takes this, when 0 or more (D251)
            float hold = 0.0f;    // seconds at the peak
            float decay = 0.2f;
            float sustain = 1.0f; // share of the peak
            float release = 0.2f;
            float attackCurve = -0.3f;  // -1..1, see above
            float decayCurve = -0.6f;
            float releaseCurve = -0.6f;
            float velocitySensitivity = 0.0f; // 0: peak 1 always; 1: peak equals velocity
            float keyTimeTracking = 0.0f;     // 1: every time halves per octave above C4
            float times = 1.0f;               // Times (CoolSynth's D382): a factor on every time at once, from a note's start
            bool loop = false;
            bool oneShot = false;

            bool operator==(const Parameters&) const = default;
        };

        enum class Stage { idle, delay, attack, hold, decay, sustain, release };

        static constexpr float curveRange = 8.0f; // curve 1 is an exponent of 8

        void setSampleRate(double newSampleRate) noexcept
        {
            sampleRate = std::max(1.0, newSampleRate);
            sustainCoefficient = static_cast<float>(1.0 - std::exp(-1.0 / (0.005 * sampleRate)));
        }

        /** Times and curves apply from the next segment; the sustain level is followed at once. */
        void setParameters(const Parameters& p) noexcept
        {
            parameters = p;
            parameters.delay = std::max(0.0f, p.delay);
            parameters.attack = std::max(0.0f, p.attack);
            parameters.hold = std::max(0.0f, p.hold);
            parameters.decay = std::max(0.0f, p.decay);
            parameters.release = std::max(0.0f, p.release);
            parameters.sustain = std::clamp(p.sustain, 0.0f, 1.0f);
            parameters.attackCurve = std::clamp(p.attackCurve, -1.0f, 1.0f);
            parameters.decayCurve = std::clamp(p.decayCurve, -1.0f, 1.0f);
            parameters.releaseCurve = std::clamp(p.releaseCurve, -1.0f, 1.0f);
            parameters.velocitySensitivity = std::clamp(p.velocitySensitivity, 0.0f, 1.0f);
            parameters.keyTimeTracking = std::clamp(p.keyTimeTracking, 0.0f, 1.0f);
            parameters.times = std::clamp(p.times, 1.0f / 256.0f, 256.0f);
        }

        /** The amplifier's envelope (env1): a key that restarts it while it still sounds, with a climb steeper than a
            straight 2 ms ramp over the same climb, climbs back over a raised cosine, from zero slope, instead of the attack's
            curve. A slower climb and every other start keep the curve. */
        void setSmoothReattack(bool smooth) noexcept { smoothReattack = smooth; }

        /** The filter envelope and the third (env2, env3; CoolSynth's D432): a key that restarts it while it still sounds,
            with a climb steeper than a straight 2 ms ramp over the same climb, climbs back over a raised cosine of its
            own length or 2 ms, whichever is longer. A slower climb and every other start keep the curve. */
        void setFloorReattack(bool floor) noexcept { floorReattack = floor; }

        [[nodiscard]] const Parameters& getParameters() const noexcept { return parameters; }
        [[nodiscard]] bool isActive() const noexcept { return stage != Stage::idle; }
        [[nodiscard]] Stage getStage() const noexcept { return stage; }
        [[nodiscard]] float getValue() const noexcept { return value; }
        [[nodiscard]] float getPeak() const noexcept { return peak; }
        /** How far through its stage, 0 to 1 (CoolSynth's WP10, D397): delay and hold by their time, attack, decay and
            release by their segment. The sustain has no length, so it and idle read 0. */
        [[nodiscard]] float progress() const noexcept
        {
            switch (stage)
            {
                case Stage::delay:
                case Stage::hold:
                    return stageLength > 0 ? std::clamp(static_cast<float>(stageLength - remaining) / static_cast<float>(stageLength), 0.0f, 1.0f) : 0.0f;
                case Stage::attack:
                case Stage::decay:
                case Stage::release:
                    return std::clamp(static_cast<float>(segmentIndex) / static_cast<float>(segmentLength), 0.0f, 1.0f);
                case Stage::idle:
                case Stage::sustain:
                    break;
            }
            return 0.0f;
        }

        void reset() noexcept
        {
            stage = Stage::idle;
            value = 0.0f;
            gate = false;
            remaining = 0;
        }

        /**
            keyOctaves: the note's distance from C4 in octaves, for key time tracking. timeFactor
            stretches every time of this note (the matrix's envelope-time destinations), on top of Times.
        */
        void noteOn(float velocity = 1.0f, float keyOctaves = 0.0f, float timeFactor = 1.0f, bool overSound = false) noexcept
        {
            restartOverSound = overSound; // a sounding voice restarted: a floorReattack envelope at 0 climbs as one above it
            const float sensitivity = parameters.velocitySensitivity;
            peak = 1.0f - sensitivity + sensitivity * std::clamp(velocity, 0.0f, 1.0f);
            // Times 1 leaves the factor as it was, bit for bit.
            timeScale = std::exp2(-parameters.keyTimeTracking * keyOctaves)
                      * std::clamp(timeFactor * parameters.times, 1.0f / 256.0f, 256.0f);
            gate = true;

            if (value <= kSilent && parameters.delay > 0.0f)
            {
                value = 0.0f;
                stage = Stage::delay;
                remaining = samplesFor(parameters.delay);
                stageLength = remaining;
                return;
            }
            startAttack(true);
        }

        void noteOff() noexcept
        {
            gate = false;
            if (stage == Stage::idle || stage == Stage::release)
                return;
            if (parameters.oneShot && stage != Stage::sustain)
                return; // finishes its decay first
            startRelease();
        }

        float getNextSample() noexcept
        {
            switch (stage)
            {
                case Stage::idle:
                    return 0.0f;

                case Stage::delay:
                    if (--remaining <= 0)
                        startAttack();
                    break;

                case Stage::attack:
                    value = segmentStep(peak);
                    if (segmentDone())
                    {
                        value = peak;
                        startHold();
                    }
                    break;

                case Stage::hold:
                    if (--remaining <= 0)
                        startDecay();
                    break;

                case Stage::decay:
                    // towards the sustain it started for: a sustain moved meanwhile is followed from the decay's end
                    // (audit C16), as the sustain stage follows it, not stepped into the segment
                    value = segmentStep(decayTarget);
                    if (segmentDone())
                    {
                        value = decayTarget;
                        endDecay();
                    }
                    break;

                case Stage::sustain:
                    value += (sustainLevel() - value) * sustainCoefficient;
                    break;

                case Stage::release:
                    value = segmentStep(0.0f);
                    if (segmentDone())
                    {
                        value = 0.0f;
                        stage = Stage::idle;
                    }
                    break;
            }
            return value;
        }

        /** Runs n samples and returns the last value, for modulation envelopes read once per sub-block. */
        float advance(int numSamples) noexcept
        {
            for (int i = 0; i < numSamples; ++i)
                getNextSample();
            return value;
        }

    private:
        static constexpr float kSilent = 1.0e-6f;

        [[nodiscard]] float sustainLevel() const noexcept { return parameters.sustain * peak; }

        [[nodiscard]] int samplesFor(float seconds) const noexcept
        {
            return static_cast<int>(std::lround(static_cast<double>(seconds) * static_cast<double>(timeScale) * sampleRate));
        }

        void startSegment(Stage newStage, float seconds, float curve) noexcept
        {
            stage = newStage;
            segmentFrom = value;
            segmentLength = std::max(1, samplesFor(seconds));
            segmentIndex = 0;
            segmentRaisedCosine = false;
            const double c = static_cast<double>(curve) * curveRange;
            segmentLinear = std::abs(c) < 1.0e-3;
            if (! segmentLinear)
            {
                segmentRatio = std::exp(c / static_cast<double>(segmentLength));
                segmentPower = 1.0;
                segmentDenominator = std::exp(c) - 1.0;
            }
        }

        float segmentStep(float to) noexcept
        {
            ++segmentIndex;
            double shape = 0.0;
            if (segmentRaisedCosine)
                shape = 0.5 - 0.5 * std::cos(3.14159265358979323846 * static_cast<double>(segmentIndex) / static_cast<double>(segmentLength));
            else if (segmentLinear)
                shape = static_cast<double>(segmentIndex) / static_cast<double>(segmentLength);
            else
            {
                segmentPower *= segmentRatio;
                shape = (segmentPower - 1.0) / segmentDenominator;
            }
            return segmentFrom + (to - segmentFrom) * static_cast<float>(shape);
        }

        [[nodiscard]] bool segmentDone() const noexcept { return segmentIndex >= segmentLength; }

        static constexpr float reattackFloorSeconds = 0.002f;

        void startAttack(bool restrike = false) noexcept
        {
            if (value >= peak)
            {
                // Already at or above the new peak: settle towards the sustain of this velocity. A softer key struck
                // again comes down that way no steeper than a climb back would go up: a decay of 0 would drop the
                // level in one sample (found at engine 05465dc).
                if (value > peak + kSilent)
                {
                    startDecay();
                    if (restrike && climbsSteeperThanFloor(parameters.decayCurve))
                        floorSegment();
                }
                else
                {
                    value = peak;
                    startHold();
                }
                return;
            }
            const float remainingShare = peak > 0.0f ? (peak - value) / peak : 1.0f;
            const bool fromSilence = value <= kSilent && parameters.attackFromSilence >= 0.0f;
            float seconds = (fromSilence ? parameters.attackFromSilence : parameters.attack) * remainingShare;
            // A key struck again while the note still sounds climbs back from where it is: over its share of the
            // attack, but never faster than the attack's first 2 ms, or a released note jumps back up in a fraction
            // of a millisecond and ticks (a repeated piano key, the user's listening pass, 2026-11-21).
            const bool reattack = restrike && value > kSilent;
            if (reattack)
                seconds = std::max(seconds, std::min(parameters.attack, reattackFloorSeconds));
            startSegment(Stage::attack, seconds, parameters.attackCurve);
            // The amplifier's envelope climbing back that way starts and ends with zero slope, a raised cosine, when
            // its curve would be steeper than a straight 2 ms ramp over the climb: that curve turns a corner at the first
            // sample over a wave at full swing, which the processors before the amplifier cannot round off
            // (docs/research/crackle-investigation.md, Folded Reese). A slower climb keeps its curve, sample for
            // sample: a pad's swell is the sound's own (CoolSynth's docs/research/engine-click-trial.md).
            // env2 and env3 the same way, but never shorter than the 2 ms they are measured against, and from 0 too when
            // the voice still sounds: at an attack of 0 they would otherwise move a filter or a level in one sample under
            // a sounding wave (audit C1, the trial's rule).
            const bool overSound = reattack || (restrike && floorReattack && restartOverSound);
            if (overSound && climbsSteeperThanFloor(parameters.attackCurve))
            {
                if (floorReattack)
                    floorSegment();
                else
                    segmentRaisedCosine = smoothReattack;
            }
        }

        /** The segment just started: is its steepest point steeper than a straight ramp over the same distance in
            reattackFloorSeconds? (The click trial's rule, CoolSynth's docs/research/engine-click-trial.md.) */
        [[nodiscard]] bool climbsSteeperThanFloor(float curve) const noexcept
        {
            // The curve's steepest slope over its mean: at its start when it moves fast first, at its end otherwise.
            const double c = static_cast<double>(curve) * curveRange;
            double steepest = 1.0;
            if (! segmentLinear)
                steepest = c < 0.0 ? c / (std::exp(c) - 1.0) : c * std::exp(c) / (std::exp(c) - 1.0);
            return static_cast<double>(segmentLength) < steepest * floorSamples();
        }

        [[nodiscard]] double floorSamples() const noexcept { return std::max(1.0, static_cast<double>(reattackFloorSeconds) * sampleRate); }

        /** The segment just started becomes a raised cosine of its own length or the floor's, whichever is longer. */
        void floorSegment() noexcept
        {
            segmentRaisedCosine = true;
            segmentLength = std::max(segmentLength, static_cast<int>(std::lround(floorSamples())));
        }

        void startHold() noexcept
        {
            const int samples = samplesFor(parameters.hold);
            if (samples < 1)
            {
                startDecay();
                return;
            }
            stage = Stage::hold;
            remaining = samples;
            stageLength = samples;
        }

        void startDecay() noexcept
        {
            decayTarget = sustainLevel();
            startSegment(Stage::decay, parameters.decay, parameters.decayCurve);
        }

        void endDecay() noexcept
        {
            // A gate that closed during a one-shot decay releases now, even if the patch has
            // since turned one-shot off: otherwise the voice would wait at sustain for a note-off
            // that already came.
            if (parameters.oneShot || ! gate)
                startRelease();
            else if (parameters.loop && gate)
                startAttack();
            else
                stage = Stage::sustain;
        }

        void startRelease() noexcept
        {
            if (value <= kSilent)
            {
                value = 0.0f;
                stage = Stage::idle;
                return;
            }
            startSegment(Stage::release, parameters.release, parameters.releaseCurve);
        }

        Parameters parameters;
        Stage stage = Stage::idle;
        double sampleRate = 48000.0;
        float sustainCoefficient = 0.004f;
        float value = 0.0f;
        float peak = 1.0f;
        float timeScale = 1.0f;
        bool gate = false;
        int remaining = 0;
        int stageLength = 0; // delay and hold: the samples the stage began with, for progress()

        float segmentFrom = 0.0f;
        int segmentLength = 1;
        int segmentIndex = 0;
        bool segmentLinear = true;
        bool segmentRaisedCosine = false; // a re-attack of a sounding envelope (smoothReattack, floorReattack)
        bool smoothReattack = false;
        bool floorReattack = false;
        bool restartOverSound = false; // the last noteOn restarted a voice that still sounds
        float decayTarget = 0.0f; // the sustain level the running decay was started for
        double segmentRatio = 1.0;
        double segmentPower = 1.0;
        double segmentDenominator = 1.0;
    };
}
