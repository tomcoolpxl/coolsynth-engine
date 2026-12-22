#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <span>
#include <string>
#include <vector>

#include <juce_core/juce_core.h>

#include "SincKernels.h"

#include "InstrumentCatalogue.h"
#include "Module.h"
#include "SampleLibrary.h"
#include "FolderPlay.h"
#include "Samples.h"
#include "UserLibrary.h"

/*
    V3 sample generator (docs/design/DESIGN_V3.md section 3.1; docs/design/REQUIREMENTS_V3.md: one-shot or loop, start,
    loop points, pitch tracking on or off, factory samples; decisions D83 and D96 to D98).

    It plays one of two kinds of source, chosen by Sample:

    The five generated samples (Samples.h). C4 is the sample's own speed; with the slot's key
    tracking off every key plays it there. With Loop off the sample plays once to its end and
    fades out over its last 10 ms; with Loop on it runs to Loop End and continues from Loop
    Start, and over the last part of the loop (Loop Fade) what comes before Loop Start is faded in
    under what is going out. Reverse plays it backwards. The read is a 4-point Hermite one between
    two band levels.

    A sampled instrument from the catalogue (InstrumentCatalogue.h), in the Style chosen. Every
    note picks the recording mapped to its key and velocity (the mapping is the one the
    recordings' author publishes) and the next of several takes, and plays it in stereo at the
    speed that gives the note, at the level its velocity gives it on that instrument: the square
    of the velocity for most, none at all for an organ or a harpsichord. Loop on keeps
    a sustaining style going on the loop its recording carries, crossfaded; Loop off, and every
    struck or plucked style, lets the recording ring out. Start skips into the recording. The
    read is a 16-point windowed-sinc one (Kaiser, 256 phases, interpolated), with a narrower
    kernel when a note lies so far above its recording that it would alias. The instrument's
    audio comes from the sample library, which loads it in the background: until it is in
    memory the generator is silent, and a note never starts in the middle of a recording.

    Or the user's own sample when the slot names a file (UserLibrary.h, decision D137), played as
    an instrument of one recording over every key: at its root note's speed on its root key, its
    loop when the file has one and Loop is on, its level following velocity squared. Silent while
    the file loads.

    Slices (D207): with Slices at Equal or Attacks the user's file is cut into pieces, one per key
    from First Key up: Count equal pieces, or a cut at every attack the loader found (Sensitivity
    1 keeps them all, 0 only the strongest), each cut 2 ms before its attack and at least 20 ms
    after the last. A slot that names a folder is a kit: one file per key, in name order. A slice
    or a kit's file plays at its own speed on every key (the slot's octave, fine tuning, bend and
    pitch modulation still move it), once, to its end, even after the key is let go: the voice
    waits for it before it releases (holdsRelease). Reverse plays it from its end; Start skips
    into it. It fades in over 1 ms and out over its last 4 ms, so no cut clicks. A key outside the
    pieces is silent.

    End (CoolSynth 0.28.0, a slot setting beside Start, SlotParams::end): the sample's last point, measured as Start is,
    in the direction it plays (with Reverse, from the sample's end). A note that does not loop stops at End over the
    one-shot's 10 ms fade; at 100 % everything plays as before, bit for bit. A loop never passes End: a generated sample's
    Loop End is held at End, and a recording's own loop plays only when it lies within End. End at or below Start plays a
    hundredth of the sample (at least the fade) from Start. A slice or a kit's file ignores it. Moved under a note, the
    gain follows End no faster than the fade's own line, so a jump never clicks.

    Output is two samples late like every generator; a retriggered voice starts again, what was sounding fading out
    under the new start over 5 ms while the new start rises over 2 ms (captureTail), so a repeated key never clicks.
*/
namespace coolsynth::synth::v3
{
    class SampleGenerator final
    {
    public:
        enum Param : int { sample = 0, start, loop, loopStart, loopEnd, fade, reverse, style, slices, count, sense, firstKey, paramCount };
        static constexpr int fewestSlices = 2, mostSlices = 64;  // Equal
        static constexpr int mostAttackSlices = 128;              // Attacks
        static constexpr int latencySamples = generatorLatencySamples;
        static constexpr double endFadeFrames = 480.0; // 10 ms of a generated sample
        static constexpr double endFadeSeconds = 0.010; // and of a recording played to its end
        static constexpr double shortestLoopFrames = 64.0;
        static constexpr int firstInstrument = SampleBank::sampleCount; // Sample values from here on are catalogue instruments

        /** Every source by name: the generated samples, then the catalogue's instruments. */
        static const std::string& sourceNames()
        {
            static const std::string names = std::string(SampleBank::optionNames) + (InstrumentCatalogue::instance().count() > 0 ? "|" : "")
                                             + InstrumentCatalogue::instance().joinedNames();
            return names;
        }

        /** "2|3|..|64": the equal slice counts. */
        static const std::string& countNames()
        {
            static const std::string names = []
            {
                std::string s;
                for (int n = fewestSlices; n <= mostSlices; ++n)
                    s += (s.empty() ? "" : "|") + std::to_string(n);
                return s;
            }();
            return names;
        }

        /** "C-1|C#-1|..|G9": every key by name, middle C as C4. */
        static const std::string& keyNames()
        {
            static const std::string names = []
            {
                static constexpr const char* letters[] = { "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B" };
                std::string s;
                for (int key = 0; key < 128; ++key)
                    s += (key == 0 ? "" : "|") + std::string(letters[key % 12]) + std::to_string(key / 12 - 1);
                return s;
            }();
            return names;
        }

        static const ModuleDescriptor& descriptor()
        {
            static const ModuleDescriptor d {
                "Sample", 2,
                {{ { "sample",  "Sample",     0.0f, static_cast<float>(firstInstrument + InstrumentCatalogue::instance().count() - 1), 0.0f,
                     Skew::linear, Unit::choice, false, sourceNames().c_str() },
                   { "start",   "Start",      0.0f, 1.0f, 0.0f, Skew::linear, Unit::percent, true },
                   { "loop",    "Loop",       0.0f, 1.0f, 1.0f, Skew::linear, Unit::choice,  false, "Off|On" },
                   { "lstart",  "Loop Start", 0.0f, 1.0f, 0.0f, Skew::linear, Unit::percent, true },
                   { "lend",    "Loop End",   0.0f, 1.0f, 1.0f, Skew::linear, Unit::percent, true },
                   { "xfade",   "Loop Fade",  0.0f, 1.0f, 0.2f, Skew::linear, Unit::percent, true },
                   { "reverse", "Reverse",    0.0f, 1.0f, 0.0f, Skew::linear, Unit::choice,  false, "Off|On" },
                   { "style",   "Style",      0.0f, static_cast<float>(maxInstrumentStyles - 1), 0.0f, Skew::linear, Unit::choice, false, "1|2|3|4" },
                   // The user's file cut into slices, one per key (D207): the fourth page.
                   { "slices",   "Slices",      0.0f, 2.0f,  0.0f,  Skew::linear, Unit::choice,  false, "Off|Equal|Attacks" },
                   { "count",    "Count",       0.0f, static_cast<float>(mostSlices - fewestSlices), static_cast<float>(16 - fewestSlices),
                     Skew::linear, Unit::choice, false, countNames().c_str() },
                   { "sense",    "Sensitivity", 0.0f, 1.0f,  0.5f,  Skew::linear, Unit::percent, false },
                   { "firstkey", "First Key",   0.0f, 127.0f, 48.0f, Skew::linear, Unit::choice,  false, keyNames().c_str() } }},
                paramCount };
            return d;
        }

        /**
            Where slice `index` of the user's sound lies (D207), in the recording's frames: Equal cuts it into `count`
            pieces; Attacks (mode 2) cuts 2 ms before each of the strongest attacks, as many of them as `sensitivity`
            says (at least one; D225, by rank, as Ableton's Simpler and Logic's Quick Sampler do), at least 20 ms after the
            last cut. False when there is no such slice.
        */
        static bool sliceRange(const LoadedStyle& style, const SampleZone& zone, int mode, int count, float sensitivity,
                               int index, int& from, int& to) noexcept
        {
            const int frames = zone.frames;
            if (index < 0 || frames <= 1)
                return false;
            if (mode == 1)
            {
                const int pieces = juce::jlimit(fewestSlices, mostSlices, count);
                if (index >= pieces)
                    return false;
                from = static_cast<int>(static_cast<long long>(frames) * index / pieces);
                to = static_cast<int>(static_cast<long long>(frames) * (index + 1) / pieces);
                return to > from;
            }
            const int keep = std::max(1, static_cast<int>(std::lround(juce::jlimit(0.0f, 1.0f, sensitivity) * static_cast<float>(style.attacks.size()))));
            const int preRoll = static_cast<int>(std::lround(0.002 * zone.rate));
            const int apart = static_cast<int>(std::lround(0.020 * zone.rate));
            int start = 0, n = 0;
            for (const auto& attack : style.attacks)
            {
                if (attack.rank >= keep)
                    continue;
                const int cut = std::max(0, attack.frame - preRoll);
                if (cut - start < apart || frames - cut < apart)
                    continue;
                if (n == index)
                {
                    from = start;
                    to = cut;
                    return true;
                }
                start = cut;
                if (++n >= mostAttackSlices - 1)
                    break;
            }
            if (n != index)
                return false;
            from = start;
            to = frames;
            return to > from;
        }

        static constexpr double tailSeconds = 0.005; // a strike on a sounding recording fades the old out over 5 ms
        static constexpr double riseSeconds = 0.002; // and the new start rises over 2 ms, as a fresh note's attack
        static constexpr int tailCapacity = 1024;     // 5 ms up to 192 kHz

        static std::size_t memoryFloats(double, int maxSubBlock)
        {
            return static_cast<std::size_t>(std::max(1, maxSubBlock)) + 2 * static_cast<std::size_t>(tailCapacity);
        }

        void prepare(double newSampleRate, int maxSubBlock, SlotMemory& memory) noexcept
        {
            sampleRate = std::max(1000.0, newSampleRate);
            bank = &SampleBank::instance();
            kernels = &SincKernels::instance();
            signalTrack = memory.take(static_cast<std::size_t>(std::max(1, maxSubBlock)));
            tailLeft = memory.take(static_cast<std::size_t>(tailCapacity));
            tailRight = memory.take(static_cast<std::size_t>(tailCapacity));
            reset();
        }

        SampleGenerator() = default;
        SampleGenerator(const SampleGenerator&) = default;
        SampleGenerator& operator=(const SampleGenerator&) = default;
        ~SampleGenerator() { hold(nullptr); }

        void reset() noexcept
        {
            std::fill(signalTrack.begin(), signalTrack.end(), 0.0f);
            position = 0.0;
            noteFrom = 0.0;
            endGain = 1.0f;
            startPending = false;
            finished = true;
            hold(nullptr);
            playingStyle = nullptr;
            zone = nullptr;
            ringLeft.fill(0.0f);
            ringRight.fill(0.0f);
            ringMono.fill(0.0f);
            cursor = 0;
            input = {};
            slicing = false;
            tailLength = 0;
            tailIndex = 0;
            riseLength = 0;
            riseIndex = 0;
            capturing = false;
            struck = false;
            loopHeld.valid = false;
            jump = {};
            tunedRoot = -1.0f;
        }

        void noteOn(const NoteContext& context) noexcept
        {
            startPending = true;
            struck = false;
            noteVelocity = context.velocity;
            noteNumber = context.noteNumber;
        }

        /** Another key on the same voice (a retrigger): the next start picks that key's slice (D207). */
        void noteChanged(int newNote) noexcept { noteNumber = newNote; }

        /** A slice or a kit's file plays to its end after the key is let go (D207): the voice waits while this is true. */
        [[nodiscard]] bool holdsRelease() const noexcept { return (slicing && ! finished) || (startPending && armed); }

        /** The same voice again: the sample starts over, at the new note's velocity (its level and its velocity layer). */
        void strike(float velocity) noexcept
        {
            startPending = true;
            struck = true;
            noteVelocity = velocity;
        }

        /** A one-shot recording that has played to its end, with no start waiting: silence until the next note, so
            a released voice need not ring out its envelope (TODO 10). A loop never ends. */
        [[nodiscard]] bool silentUntilNextNote() const noexcept { return finished && ! startPending; }

        void setLink(const GeneratorLink& in) noexcept { input = in; }
        [[nodiscard]] GeneratorLink link() const noexcept { return { signalTrack.data(), nullptr }; }

        [[nodiscard]] double positionForTesting() const noexcept { return position; }
        [[nodiscard]] const SampleZone* zoneForTesting() const noexcept { return zone; }

        /** CoolSynth 0.35.0 (the sample's big screen, D667): where the note plays now, 0 to 1 of the recording as it is
            stored (a generated sample's frames with Reverse undone, a recording's zone's frames); -1 while silent. */
        [[nodiscard]] float playedPlace() const noexcept
        {
            if (finished || startPending)
                return -1.0f;
            if (zone != nullptr)
                return zone->frames > 0 ? static_cast<float>(std::clamp(position / static_cast<double>(zone->frames), 0.0, 1.0)) : -1.0f;
            constexpr double frames = SampleBank::length;
            double p = generatedBackwards ? frames - position : position;
            p -= frames * std::floor(p / frames);
            return static_cast<float>(p / frames);
        }

        void process(float* left, float* right, int numSamples, const SlotParams& params) noexcept
        {
            blockSamples = numSamples; // emit()'s combine amount ramps across this block
            const int which = std::max(0, static_cast<int>(std::lround(params.p[sample])));
            // The Sample Source changed under a sounding note: what sounded fades out over 5 ms. Another generated
            // sample goes on from the same place, rising over 2 ms; an instrument or the user's file waits for the next
            // note, as it would have to start. An instrument's note keeps its own instrument and style (D155).
            const int source = params.userSound >= 0 ? userSource : which >= firstInstrument ? instrumentSource : std::min(which, SampleBank::sampleCount - 1);
            if (! startPending && ! finished && sourcePlaying != noSource && source != sourcePlaying)
            {
                captureTail(params);
                if (source < 0 || sourcePlaying < 0)
                {
                    finished = true;
                    zone = nullptr;
                    slicing = false;
                    hold(nullptr);
                    playingStyle = nullptr;
                }
            }
            sourcePlaying = source;
            if (params.userSound >= 0)
            {
                const LoadedStyle* user = UserLibrary::instance().sample(params.userSound);
                // a slice, or a folder played one file a key (Kit), is about to start: it plays to its end (D207)
                armed = user != nullptr && user->kit ? folderMode::byKey(*user, params.filesMode) : std::lround(params.p[slices]) > 0;
                renderStyle(left, right, numSamples, params, user);
            }
            else
            {
                armed = false;
                if (which >= firstInstrument)
                    renderInstrument(left, right, numSamples, params, which - firstInstrument);
                else
                    renderGenerated(left, right, numSamples, params, std::min(which, SampleBank::sampleCount - 1));
            }
        }

        /** 4-point, 3rd-order Hermite read between frame[0] and frame[1]; frame[-1] and frame[2] must exist. */
        static float hermite(const float* frame, float t) noexcept
        {
            const float xm1 = frame[-1], x0 = frame[0], x1 = frame[1], x2 = frame[2];
            const float c1 = 0.5f * (x1 - xm1);
            const float c2 = xm1 - 2.5f * x0 + 2.0f * x1 - 0.5f * x2;
            const float c3 = 0.5f * (x2 - xm1) + 1.5f * (x0 - x1);
            return ((c3 * t + c2) * t + c1) * t + x0;
        }

    private:
        /** Hands one stereo sample out two samples late, with the previous generator's ring or AM on it.
            `valueMono` is what the next generator's combine input gets: the signal before panning. */
        void emit(float* left, float* right, int s, float valueLeft, float valueRight, float valueMono, const SlotParams& params) noexcept
        {
            if (capturing)
            {
                // Reading ahead for captureTail: the plain values, nothing delayed or combined.
                left[s] = valueLeft;
                right[s] = valueRight;
                return;
            }
            if (riseIndex < riseLength)
            {
                // The new start after a strike rises as a fresh note's 2 ms attack would: the voice's envelope is open.
                const float x = (static_cast<float>(riseIndex++) + 0.5f) / static_cast<float>(riseLength);
                const float h = 0.5f - 0.5f * std::cos(juce::MathConstants<float>::pi * x);
                valueLeft *= h;
                valueRight *= h;
                valueMono *= h;
            }
            if (tailIndex < tailLength)
            {
                // What was sounding before a strike, fading out under the new start (a raised cosine).
                const float x = (static_cast<float>(tailIndex) + 0.5f) / static_cast<float>(tailLength);
                const float g = 0.5f + 0.5f * std::cos(juce::MathConstants<float>::pi * x);
                const auto i = static_cast<std::size_t>(tailIndex++);
                valueLeft += tailLeft[i] * g;
                valueRight += tailRight[i] * g;
                valueMono += 0.5f * (tailLeft[i] + tailRight[i]) * g;
            }
            const unsigned int now = cursor & 3u;
            ringLeft[now] = valueLeft;
            ringRight[now] = valueRight;
            ringMono[now] = valueMono;
            const unsigned int delayed = (cursor + 2u) & 3u;
            float outLeft = ringLeft[delayed], outRight = ringRight[delayed], outMono = ringMono[delayed];
            ++cursor;

            if (input.signal != nullptr && (params.combine == Combine::ring || params.combine == Combine::am))
            {
                // The amount ramps across the sub-block from the last one's (audit L3, combineAmountRamp).
                const SubBlockRamp amountRamp = combineAmountRamp(params, blockSamples);
                const float amountNow = amountRamp.at(s);
                const float m = input.signal[s];
                const float k = params.combine == Combine::ring ? 1.0f - amountNow + amountNow * m : 1.0f - 0.5f * amountNow * (1.0f - m);
                outLeft *= k;
                outRight *= k;
                outMono *= k;
            }
            left[s] = outLeft;
            right[s] = outRight;
            signalTrack[static_cast<std::size_t>(s)] = outMono;
        }

        void renderGenerated(float* left, float* right, int numSamples, const SlotParams& params, int which) noexcept
        {
            constexpr double frames = SampleBank::length;
            const bool looping = params.p[loop] >= 0.5f;
            const bool reversed = params.p[reverse] >= 0.5f; // its own, not the slice player's member (C4458)

            // How far the note transposes the sample, and the frames that is per output sample.
            const double ratio = juce::jlimit(1.0 / 64.0, 16.0, static_cast<double>(params.frequencyHz) / SampleBank::rootHz);
            const double step = ratio * SampleBank::sourceRate / sampleRate;

            // Two band levels around the transposition: the full band up to an octave, then one level per octave.
            const double levelPosition = juce::jlimit(0.0, static_cast<double>(SampleBank::levels - 1), std::log2(std::max(1.0, ratio)) - 1.0);
            const int lowerLevel = std::min(SampleBank::levels - 2, static_cast<int>(levelPosition));
            const float levelBlend = static_cast<float>(levelPosition - lowerLevel);
            const float* fuller = bank->data(which, lowerLevel);
            const float* darker = bank->data(which, lowerLevel + 1);

            double newFrom = juce::jlimit(0.0, frames - shortestLoopFrames, static_cast<double>(params.p[loopStart]) * frames);
            double newTo = juce::jlimit(newFrom + shortestLoopFrames, frames, static_cast<double>(params.p[loopEnd]) * frames);
            // End (0.28.0) is the sample's last point: a loop never reaches past it, as a sampler's loop end never passes
            // its sample end; at 100 % nothing here changes
            const bool toEnd = params.end >= 1.0f;
            if (! toEnd && newTo > static_cast<double>(params.end) * frames)
            {
                newTo = std::max(shortestLoopFrames, static_cast<double>(params.end) * frames);
                newFrom = std::min(newFrom, newTo - shortestLoopFrames);
            }
            const bool wholeSample = newTo - newFrom >= frames - 0.5;
            const double newFade = wholeSample ? 0.0 : 0.5 * (newTo - newFrom) * juce::jlimit(0.0, 1.0, static_cast<double>(params.p[fade]));

            if (startPending)
            {
                if (! finished && zone == nullptr)
                    captureTail(params); // a strike while it sounds: what was playing fades out under the new start
                else
                    riseAfterStrike();
                position = juce::jlimit(0.0, frames - 1.0, static_cast<double>(params.p[start]) * frames);
                noteFrom = position;
                endGain = 1.0f;
                finished = false;
                startPending = false;
                zone = nullptr;
                hold(nullptr);
                playingStyle = nullptr;
                loopHeld.valid = false;
                jump = {};
            }

            // The loop's points as the values set them, except while the play position is in the crossfade before the
            // loop's end, the old one's or the new one's: there the points it is fading by hold until it wraps, so a
            // pass always meets its end through its crossfade (a Loop End under an LFO stepped, audit M6).
            if (! looping || ! loopHeld.valid || position < std::min(loopHeld.to - loopHeld.fade, newTo - newFade))
                loopHeld = { true, newFrom, newTo, newFade };
            double loopFrom = loopHeld.from, loopTo = loopHeld.to, loopFrames = loopTo - loopFrom, fadeFrames = loopHeld.fade;

            const PanRamp panRamp(params, numSamples); // the pan moves across the sub-block (M1)

            auto read = [&](double at) noexcept
            {
                // The sample is a loop: any position has a frame, and backwards counts from the end.
                double p = reversed ? frames - at : at;
                p -= frames * std::floor(p / frames);
                const int index = std::min(SampleBank::length - 1, static_cast<int>(p));
                const float t = static_cast<float>(p - index);
                float v = hermite(fuller + index, t);
                if (levelBlend > 0.0f)
                    v += (hermite(darker + index, t) - v) * levelBlend;
                return v;
            };

            for (int s = 0; s < numSamples; ++s)
            {
                float value = 0.0f;
                if (! finished)
                {
                    value = read(position);
                    if (looping)
                    {
                        const double intoFade = position - (loopTo - fadeFrames);
                        if (fadeFrames > 0.0 && intoFade > 0.0 && position < loopTo)
                        {
                            // What comes before the loop's start rises under what is going out.
                            const float x = static_cast<float>(intoFade / fadeFrames) * juce::MathConstants<float>::halfPi;
                            value = value * std::cos(x) + read(position - loopFrames) * std::sin(x);
                        }
                        if (jump.index < jump.length)
                        {
                            // Where the play position was before a jump into the loop, fading out (a raised cosine).
                            const float x = (static_cast<float>(jump.index++) + 0.5f) / static_cast<float>(jump.length);
                            const float g = 0.5f + 0.5f * std::cos(juce::MathConstants<float>::pi * x);
                            value += (read(jump.position) - value) * g;
                            jump.position += step;
                        }
                        position += step;
                        if (position >= loopTo)
                        {
                            position -= loopFrames;
                            // The wrap: the values' points take over. A position already in their crossfade or past their
                            // end goes to their loop's start, the old place fading out over 5 ms.
                            if (position >= newTo - newFade)
                            {
                                jump = { 0, std::max(1, static_cast<int>(std::lround(tailSeconds * sampleRate))), position };
                                position = newFrom;
                            }
                            loopHeld = { true, newFrom, newTo, newFade };
                            loopFrom = newFrom;
                            loopTo = newTo;
                            loopFrames = newTo - newFrom;
                            fadeFrames = newFade;
                        }
                    }
                    else if (toEnd)
                    {
                        const double remaining = frames - position;
                        endGain = 1.0f;
                        if (remaining < endFadeFrames)
                        {
                            endGain = static_cast<float>(std::max(0.0, remaining / endFadeFrames));
                            value *= endGain;
                        }
                        position += step;
                        if (position >= frames)
                            finished = true;
                    }
                    else
                    {
                        value *= towardsEnd(endOf(params, frames, endFadeFrames), endFadeFrames, step);
                        position += step;
                        if (position >= frames || endGain <= 0.0f)
                            finished = true;
                    }
                }
                emit(left, right, s, value * panRamp.leftAt(s), value * panRamp.rightAt(s), value, params);
            }
            if (! capturing)
            {
                lastGenerated = which;
                generatedBackwards = reversed; // 0.35.0: playedPlace's direction
            }
        }

        /** End's place (0.28.0) in the `frames` the note plays, in the direction it plays: never past the sample's end,
            and at least a hundredth of the sample (or the end fade, if longer) after where the note started, so End at or
            below Start still plays a short stretch instead of nothing. */
        [[nodiscard]] double endOf(const SlotParams& params, double frames, double fade) const noexcept
        {
            const double least = std::max(fade, 0.01 * frames);
            return std::min(frames, std::max(static_cast<double>(params.end) * frames, noteFrom + least));
        }

        /** The read's gain before End (0.28.0): the end fade's straight line down to End, as a one-shot's last 10 ms,
            moving at most at that line's own speed either way, so an End moved under a note (a knob, a modulation)
            fades the read out, or back in, over the fade's length instead of stepping it. */
        float towardsEnd(double endAt, double fade, double step) noexcept
        {
            const double target = std::clamp((endAt - position) / fade, 0.0, 1.0);
            const double most = step / fade;
            endGain = static_cast<float>(endGain + std::clamp(target - static_cast<double>(endGain), -most, most));
            return endGain;
        }

        /** The next few milliseconds of what is sounding, read ahead before a strike starts the recording over, so emit()
            fades it out under the new start instead of cutting it (repeated keys clicked: the user's listening pass,
            2026-11-21). The playing state is left as it was. */
        void captureTail(const SlotParams& params) noexcept
        {
            tailLength = 0;
            tailIndex = 0;
            const int frames = std::min(tailCapacity, std::max(1, static_cast<int>(std::lround(tailSeconds * sampleRate))));
            if (tailLeft.size() < static_cast<std::size_t>(frames) || tailRight.size() < static_cast<std::size_t>(frames))
                return; // not prepared
            const double savedPosition = position, savedPlayed = played;
            const float savedEndGain = endGain;
            const bool savedFinished = finished;
            const LoopHeld savedLoop = loopHeld;
            const Jump savedJump = jump;
            capturing = true;
            const bool savedStart = startPending;
            startPending = false;
            if (zone != nullptr)
            {
                const double hz = std::max(1.0, static_cast<double>(params.frequencyHz));
                const auto [gainLeft, gainRight] = balanceRamps(params.pan, params.pan, frames);
                switch (zone->format)
                {
                    case SampleFormat::int16:
                        renderZone(tailLeft.data(), tailRight.data(), frames, params, hz, gainLeft, gainRight, Int16Numbers { static_cast<const std::int16_t*>(zone->data) });
                        break;
                    case SampleFormat::int24:
                        renderZone(tailLeft.data(), tailRight.data(), frames, params, hz, gainLeft, gainRight, Int24Numbers { static_cast<const std::uint8_t*>(zone->data) });
                        break;
                    case SampleFormat::float32:
                    default:
                        renderZone(tailLeft.data(), tailRight.data(), frames, params, hz, gainLeft, gainRight, FloatNumbers { static_cast<const float*>(zone->data) });
                        break;
                }
            }
            else
                renderGenerated(tailLeft.data(), tailRight.data(), frames, params, lastGenerated); // the sample that sounded
            capturing = false;
            startPending = savedStart;
            position = savedPosition;
            played = savedPlayed;
            endGain = savedEndGain;
            finished = savedFinished;
            loopHeld = savedLoop;
            jump = savedJump;
            tailLength = frames;
            riseLength = std::max(1, static_cast<int>(std::lround(riseSeconds * sampleRate)));
            riseIndex = 0;
            struck = false;
        }

        /** A key struck again on a voice whose recording had finished (or was not yet sounding): nothing to fade out,
            but the voice's envelope is open, so the new start rises over 2 ms as after a tail (audit L6). */
        void riseAfterStrike() noexcept
        {
            if (! struck)
                return;
            struck = false;
            riseLength = std::max(1, static_cast<int>(std::lround(riseSeconds * sampleRate)));
            riseIndex = 0;
        }

        void renderInstrument(float* left, float* right, int numSamples, const SlotParams& params, int instrument) noexcept
        {
            // A note takes its style when it starts and keeps it to its end, whatever the slot is set to meanwhile; its
            // count among the style's users keeps that memory from being reused (D155, D158).
            const LoadedStyle* playing = playingStyle;
            if (startPending)
            {
                const int styleIndex = juce::jlimit(0, maxInstrumentStyles - 1, static_cast<int>(std::lround(params.p[style])));
                playing = SampleLibrary::instance().request(instrument, styleIndex);
            }
            renderStyle(left, right, numSamples, params, playing, true);
        }

        /** A style in memory (an instrument's, or the user's one recording), or silence while there is none. An
            instrument's (`held`) is the note's own until it ends; the user's file is the one the slot names now. */
        void renderStyle(float* left, float* right, int numSamples, const SlotParams& params, const LoadedStyle* loaded, bool held = false) noexcept
        {
            const double hz = std::max(1.0, static_cast<double>(params.frequencyHz));
            // Tune Auto: the user's one file sounds from the note found in it; a folder's files from their own.
            tunedRoot = ! held && loaded != nullptr && ! loaded->kit ? params.userRootNote : -1.0f;

            if (startPending)
            {
                // A strike while the recording sounds: it fades out under the new start, read while its memory is
                // still this note's (an instrument's held style, or the user's file the slot still names).
                if (! finished && zone != nullptr && playingStyle != nullptr
                    && (held ? heldStyle.style == playingStyle : loaded == playingStyle))
                    captureTail(params);
                else
                    riseAfterStrike();
                startPending = false;
                hold(held ? loaded : nullptr);
                playingStyle = loaded;
                finished = true;
                zone = nullptr;
                slicing = false;
                const int sliceMode = held ? 0 : juce::jlimit(0, 2, static_cast<int>(std::lround(params.p[slices])));
                // A folder one file a key (Kit, D207), or the user's file in slices; a folder's other modes play below.
                const bool byKey = loaded != nullptr && ! held && loaded->kit && folderMode::byKey(*loaded, params.filesMode);
                if (loaded != nullptr && ! held && (byKey || (! loaded->kit && sliceMode > 0)))
                {
                    // A slice of the user's file, or a kit's file, for this key (D207).
                    velocityLevel = loaded->velocityGain(noteVelocity);
                    const int index = noteNumber - juce::jlimit(0, 127, static_cast<int>(std::lround(params.p[firstKey])));
                    int from = 0, to = 0;
                    const SampleZone* chosen = nullptr;
                    if (loaded->kit)
                    {
                        if (index >= 0 && index < static_cast<int>(loaded->zones.size()))
                        {
                            chosen = &loaded->zones[static_cast<std::size_t>(index)];
                            to = chosen->frames;
                        }
                    }
                    else if (! loaded->zones.empty()
                             && sliceRange(*loaded, loaded->zones.front(), sliceMode,
                                           static_cast<int>(std::lround(params.p[count])) + fewestSlices, params.p[sense], index, from, to))
                        chosen = &loaded->zones.front();
                    if (chosen != nullptr && to - from > 1)
                    {
                        zone = chosen;
                        slicing = true;
                        backwards = params.p[reverse] >= 0.5f;
                        sliceFrom = static_cast<double>(from);
                        sliceTo = static_cast<double>(to);
                        const double skip = juce::jlimit(0.0, 1.0, static_cast<double>(params.p[start])) * (sliceTo - sliceFrom - 1.0);
                        position = backwards ? sliceTo - 1.0 - skip : sliceFrom + skip;
                        played = 0.0;
                        finished = false;
                    }
                }
                else if (loaded != nullptr)
                {
                    const float midi = static_cast<float>(69.0 + 12.0 * std::log2(hz / 440.0));
                    if (! held && loaded->kit)
                    {
                        // A folder's file for this note: Keymap by the names, Round Robin, Random; the slot's place in its
                        // files is the part's, so every voice takes the next.
                        FolderTurn& turns = params.folderTurn != nullptr ? *params.folderTurn : ownFolderTurn;
                        const int file = folderMode::pick(*loaded, params.filesMode, static_cast<int>(std::lround(midi)), turns);
                        zone = file >= 0 && file < static_cast<int>(loaded->zones.size()) ? &loaded->zones[static_cast<std::size_t>(file)] : nullptr;
                    }
                    else
                    {
                        // The next take: the part's own count (no global, D162 rule 3); a generator alone counts for itself.
                        std::uint32_t& turn = params.takeTurn != nullptr ? *params.takeTurn : ownTurn;
                        zone = loaded->pick(midi, noteVelocity, turn++);
                    }
                    velocityLevel = loaded->velocityGain(noteVelocity);
                    if (zone != nullptr && zone->frames > 0)
                    {
                        position = juce::jlimit(0.0, static_cast<double>(zone->frames - 1), static_cast<double>(params.p[start]) * zone->frames);
                        noteFrom = position;
                        endGain = 1.0f;
                        finished = false;
                    }
                }
            }
            // The user's file was replaced or let go under this note: what sounded fades out over 5 ms (captureTail), read
            // now, in the block that sees the change; a file no slot names stays in memory for seconds after (UserLibrary:
            // five before it leaves the audio thread's reach, two more before it is freed). Then the note is silent.
            if (loaded != playingStyle)
            {
                if (! finished && zone != nullptr)
                    captureTail(params);
                zone = nullptr;
                finished = true;
            }

            // A balance, not a pan: the recording is stereo already. It moves across the sub-block from the last one's (M1).
            const auto [gainLeft, gainRight] = balanceRamps(params.pan, params.previous != nullptr ? params.previous->pan : params.pan, rampLength(params, numSamples));

            if (finished || zone == nullptr)
            {
                hold(nullptr);
                for (int s = 0; s < numSamples; ++s)
                    emit(left, right, s, 0.0f, 0.0f, 0.0f, params);
                return;
            }

            // The recording as it is held (D155): 16-bit, packed 24-bit or float numbers, mono or stereo.
            switch (zone->format)
            {
                case SampleFormat::int16:
                    renderZone(left, right, numSamples, params, hz, gainLeft, gainRight, Int16Numbers { static_cast<const std::int16_t*>(zone->data) });
                    break;
                case SampleFormat::int24:
                    renderZone(left, right, numSamples, params, hz, gainLeft, gainRight, Int24Numbers { static_cast<const std::uint8_t*>(zone->data) });
                    break;
                case SampleFormat::float32:
                default:
                    renderZone(left, right, numSamples, params, hz, gainLeft, gainRight, FloatNumbers { static_cast<const float*>(zone->data) });
                    break;
            }
            if (finished)
                hold(nullptr); // the note has ended: its instrument's memory may be reused
        }

        struct FloatNumbers
        {
            const float* d;
            float operator()(std::ptrdiff_t i) const noexcept { return d[i]; }
        };
        struct Int16Numbers
        {
            const std::int16_t* d;
            float operator()(std::ptrdiff_t i) const noexcept { return static_cast<float>(d[i]); }
        };
        struct Int24Numbers
        {
            const std::uint8_t* d;
            float operator()(std::ptrdiff_t i) const noexcept
            {
                const std::uint8_t* p = d + i * 3;
                return static_cast<float>(static_cast<std::int32_t>((static_cast<std::uint32_t>(p[0]) << 8) | (static_cast<std::uint32_t>(p[1]) << 16)
                                                                    | (static_cast<std::uint32_t>(p[2]) << 24)) >> 8);
            }
        };

        /** Counts this note among its style's users while it plays (D155): memory with users is never reused. */
        void hold(const LoadedStyle* style) noexcept
        {
            if (heldStyle.style == style)
                return;
            if (heldStyle.style != nullptr)
                heldStyle.style->users.fetch_sub(1, std::memory_order_acq_rel);
            heldStyle.style = style;
            if (style != nullptr)
                style->users.fetch_add(1, std::memory_order_acq_rel);
        }

        /** A recording's balance, as its two gains across `numSamples` from the pan `before` to `now`; with the instrument's
            own dynamics: its recordings are levelled for a square law of velocity (an organ's for none). */
        [[nodiscard]] std::pair<SubBlockRamp, SubBlockRamp> balanceRamps(float now, float before, int numSamples) const noexcept
        {
            const auto gains = [this](float pan)
            {
                pan = juce::jlimit(-1.0f, 1.0f, pan);
                return std::pair<float, float> { velocityLevel * (pan > 0.0f ? 1.0f - pan : 1.0f), velocityLevel * (pan < 0.0f ? 1.0f + pan : 1.0f) };
            };
            const auto a = gains(now), b = before == now ? a : gains(before);
            return { SubBlockRamp(a.first, b.first, numSamples), SubBlockRamp(a.second, b.second, numSamples) };
        }

        template <typename Numbers>
        void renderZone(float* left, float* right, int numSamples, const SlotParams& params, double hz,
                        const SubBlockRamp& gainLeft, const SubBlockRamp& gainRight, const Numbers& numbers) noexcept
        {
            // The pitch the recording sounds at: its note, and the cents the manifest says it is off it. A slice sounds at
            // its own speed on every key: only what moves the note's pitch (octave, fine, bend, glide, modulation) moves it.
            // Tune Auto's note when the slot has one, else the zone's root and its cents.
            const double rootNote = tunedRoot >= 0.0f ? static_cast<double>(tunedRoot)
                                                      : static_cast<double>(zone->root) + 0.01 * static_cast<double>(zone->tuneCents);
            const double rootHz = slicing ? 440.0 * std::exp2((static_cast<double>(noteNumber) - 69.0) / 12.0)
                                          : 440.0 * std::exp2((rootNote - 69.0) / 12.0);
            const double step = juce::jlimit(1.0 / 64.0, 32.0, hz / rootHz) * zone->rate / sampleRate;
            const int cutoff = SincKernels::cutoffFor(step);
            // End (0.28.0): at 100 % the recording plays as before. Before it the note stops at End, fading over the
            // one-shot's 10 ms; a recording's own loop plays when it lies within End and is not reached when it does not
            const double frames = static_cast<double>(zone->frames);
            const double endFade = std::max(1.0, endFadeSeconds * zone->rate);
            const bool toEnd = params.end >= 1.0f;
            const double endAt = toEnd ? frames : endOf(params, frames, endFade);
            const bool looping = params.p[loop] >= 0.5f && zone->loopEnd > 0 && (toEnd || endAt >= static_cast<double>(zone->loopEnd));
            const double loopFrames = static_cast<double>(zone->loopEnd - zone->loopStart);
            const double fadeFrames = static_cast<double>(zone->loopFade);
            const float loopRho = std::clamp(zone->loopCorrelation, 0.0f, 1.0f);
            const int channels = zone->channels;
            const float scale = zone->scale;

            std::array<float, SincKernels::points> w {};
            auto read = [&](double at, float& outLeft, float& outRight) noexcept
            {
                const int index = static_cast<int>(at);
                kernels->weights(cutoff, static_cast<float>(at - index), w.data());
                const std::ptrdiff_t first = static_cast<std::ptrdiff_t>(index - (SincKernels::points / 2 - 1)) * channels;
                float sumLeft = 0.0f, sumRight = 0.0f;
                if (channels == 2)
                    for (int k = 0; k < SincKernels::points; ++k)
                    {
                        sumLeft += numbers(first + 2 * k) * w[static_cast<std::size_t>(k)];
                        sumRight += numbers(first + 2 * k + 1) * w[static_cast<std::size_t>(k)];
                    }
                else
                {
                    for (int k = 0; k < SincKernels::points; ++k)
                        sumLeft += numbers(first + k) * w[static_cast<std::size_t>(k)];
                    sumRight = sumLeft;
                }
                outLeft = sumLeft * scale;
                outRight = sumRight * scale;
            };

            // A slice's fades: in over 1 ms, out over its last 4 ms (at most a third of it), in the recording's frames.
            const double fadeIn = std::max(1.0, 0.001 * zone->rate);
            const double fadeOut = std::max(1.0, std::min(0.004 * zone->rate, (sliceTo - sliceFrom) / 3.0));

            for (int s = 0; s < numSamples; ++s)
            {
                float valueLeft = 0.0f, valueRight = 0.0f;
                if (! finished && slicing)
                {
                    read(position, valueLeft, valueRight);
                    const double remaining = backwards ? position - sliceFrom : sliceTo - position;
                    const float gain = static_cast<float>(std::min(1.0, played / fadeIn) * std::clamp(remaining / fadeOut, 0.0, 1.0));
                    valueLeft *= gain;
                    valueRight *= gain;
                    played += step;
                    position += backwards ? -step : step;
                    if (backwards ? position < sliceFrom : position >= sliceTo)
                        finished = true;
                }
                else if (! finished)
                {
                    read(position, valueLeft, valueRight);
                    if (looping)
                    {
                        const double intoFade = position - (static_cast<double>(zone->loopEnd) - fadeFrames);
                        if (fadeFrames > 0.0 && intoFade > 0.0)
                        {
                            float earlierLeft = 0.0f, earlierRight = 0.0f;
                            read(position - loopFrames, earlierLeft, earlierRight);
                            // A raised cosine evened to the windows' correlation (PitchInsert's spliceGains, character
                            // 0): matched windows keep their level instead of swelling as under equal power (0.24.0).
                            const float t = static_cast<float>(std::min(1.0, intoFade / fadeFrames));
                            const float v = 0.5f - 0.5f * std::cos(juce::MathConstants<float>::pi * t);
                            const float u = 1.0f - v;
                            const float even = 1.0f / std::sqrt(std::max(1.0e-6f, u * u + v * v + 2.0f * loopRho * u * v));
                            valueLeft = valueLeft * (u * even) + earlierLeft * (v * even);
                            valueRight = valueRight * (u * even) + earlierRight * (v * even);
                        }
                        position += step;
                        if (position >= static_cast<double>(zone->loopEnd))
                            position -= loopFrames;
                    }
                    else if (toEnd)
                    {
                        // A one-shot's last 10 ms fade out, as a generated sample's: a recording ending above silence
                        // would stop on a step (D430).
                        const double remaining = frames - position;
                        endGain = 1.0f;
                        if (remaining < endFade)
                        {
                            const auto g = static_cast<float>(std::max(0.0, remaining / endFade));
                            endGain = g;
                            valueLeft *= g;
                            valueRight *= g;
                        }
                        position += step;
                        if (position >= frames)
                            finished = true;
                    }
                    else
                    {
                        // End before the recording's end: the same 10 ms fade, ending at End
                        const float g = towardsEnd(endAt, endFade, step);
                        valueLeft *= g;
                        valueRight *= g;
                        position += step;
                        if (position >= frames || endGain <= 0.0f)
                            finished = true;
                    }
                }
                emit(left, right, s, valueLeft * gainLeft.at(s), valueRight * gainRight.at(s), 0.5f * velocityLevel * (valueLeft + valueRight), params);
            }
        }

        double sampleRate = 96000.0;
        const SampleBank* bank = nullptr;
        const SincKernels* kernels = nullptr;
        double position = 0.0; // in source frames
        double noteFrom = 0.0; // where the note started, for End's least distance (0.28.0)
        float endGain = 1.0f;  // the read's gain before End (towardsEnd)
        bool startPending = false;
        bool struck = false; // the pending start is a key struck again on this voice, not a fresh note
        bool finished = true;
        float noteVelocity = 1.0f;
        int noteNumber = 60;
        float velocityLevel = 1.0f; // the level this note's velocity gives it on a sampled instrument
        // A slice or a kit's file playing (D207): its frames, which way, how far it has come.
        bool slicing = false, backwards = false;
        bool armed = false; // the slot is set to slices or names a kit: a note about to start will be a slice
        double sliceFrom = 0.0, sliceTo = 0.0, played = 0.0;
        const LoadedStyle* playingStyle = nullptr; // the style in memory this note started on
        // The Sample Source the last block played: a generated sample's index, or one of these.
        static constexpr int noSource = -1000, instrumentSource = -1, userSource = -2;
        int sourcePlaying = noSource;
        int lastGenerated = 0; // the generated sample the last block played
        bool generatedBackwards = false; // the last block played a generated sample reversed (0.35.0, playedPlace)
        int blockSamples = 1;  // the block process() is rendering, for emit()'s combine amount ramp
        // A generated sample's loop points while its play position is in their crossfade, and a jump into the loop.
        struct LoopHeld
        {
            bool valid = false;
            double from = 0.0, to = 0.0, fade = 0.0;
        };
        struct Jump
        {
            int index = 0, length = 0;
            double position = 0.0;
        };
        LoopHeld loopHeld;
        Jump jump;
        /** The style this note counts itself a user of. A copy of the generator holds nothing of its own. */
        struct Held
        {
            const LoadedStyle* style = nullptr;
            Held() = default;
            Held(const Held&) noexcept {}
            Held& operator=(const Held&) noexcept { return *this; }
        };
        Held heldStyle;
        std::uint32_t ownTurn = 0; // the take count when no part gives one (a generator tested on its own)
        FolderTurn ownFolderTurn {}; // a folder's place when no part gives one (a generator tested on its own)
        float tunedRoot = -1.0f;     // Tune Auto's note for the user's file this block, or below 0
        const SampleZone* zone = nullptr;
        std::array<float, 4> ringLeft {}, ringRight {}, ringMono {};
        unsigned int cursor = 0;
        std::span<float> signalTrack;
        GeneratorLink input {};
        // A strike's fade (captureTail): what was sounding, read ahead, and how far emit() has faded it out.
        std::span<float> tailLeft, tailRight;
        int tailLength = 0, tailIndex = 0;
        int riseLength = 0, riseIndex = 0;
        bool capturing = false;
    };

    static_assert(Module<SampleGenerator>);
}
