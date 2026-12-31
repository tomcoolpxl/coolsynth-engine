#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>

#include "synth/SynthParameters.h"

/*
    V3 chord memory (docs/design/DESIGN_V3.md section 6; docs/design/REQUIREMENTS_V3.md 3.4): the first stage of a part's
    note layer. One key plays a stored chord: one of twelve types, or one of three custom chords
    (Custom 1 to 3, learned from the keys) of up to six notes. What it plays goes on to the arpeggiator, the play mode and the allocator as if
    the keys had been pressed.

    Every note-on becomes the chord's notes on that key; with Strum they follow one another
    (a positive time from the bottom up, a negative one from the top down), and the notes still
    waiting are dropped if the key goes up first. Each key remembers what it started, so its
    release ends exactly those notes even if the chord type changed meanwhile (under the arp, revoice
    gives the keys the new chord: CoolSynth 0.43.0, ArpKeys.h). A note two keys
    share is struck again by the second key and ends when the last of them lets go. Everything
    that is not a note passes through in place; All Notes Off and All Sound Off also forget
    every key.

    Learning: while Learn is on, keys play plain notes and are collected; when the last of them
    goes up, the lowest is the root and up to five others within three octaves above it become
    the learned chord, handed over once through consumeLearned().

    process() also reports, for every event it writes, how many of the incoming events had been
    read by then, so the part can follow the keys as played in step with what they cause.
*/
namespace coolsynth::synth::v3
{
    inline constexpr int maxChordNotes = 6;
    inline constexpr int learnedIntervalCount = maxChordNotes - 1;
    inline constexpr int maxLearnedInterval = 36;

    // The chord's types (CoolSynth 0.31.0: "Off" is no type any more; ChordSettings::enabled turns the chord on and off,
    // so every type moved one place down from 0.29.0's numbers, Off having been 0).
    namespace chordType
    {
        inline constexpr int octave = 0;
        inline constexpr int fifth = 1;
        inline constexpr int major = 2;
        inline constexpr int minor = 3;
        inline constexpr int sus2 = 4;
        inline constexpr int sus4 = 5;
        inline constexpr int major7 = 6;
        inline constexpr int minor7 = 7;
        inline constexpr int dominant7 = 8;
        inline constexpr int major9 = 9;
        inline constexpr int minor9 = 10;
        inline constexpr int minor11 = 11;
        // Custom 1, 2 and 3 (CoolSynth 0.29.0, the designer's note item 8): three learned chords; Custom 1 is what was
        // "Learned" before.
        inline constexpr int custom1 = 12;
        inline constexpr int custom2 = 13;
        inline constexpr int custom3 = 14;
        inline constexpr int count = 15;
        inline constexpr int customCount = 3;

        [[nodiscard]] constexpr bool isCustom(int type) noexcept { return type >= custom1 && type <= custom3; }
    }

    struct ChordSettings
    {
        bool enabled = false; // the Chord switch: off, a key plays itself alone (0.31.0; type Off before)
        int type = chordType::octave;
        float strumMs = 0.0f; // from one note to the next; negative strums downwards
        // Custom 1 to 3: semitones above the played key, 0 = unused
        std::array<std::array<int, learnedIntervalCount>, chordType::customCount> custom {};
        bool learn = false;   // collect the next chord played

        bool operator==(const ChordSettings&) const = default;
    };

    struct ChordShape
    {
        int count = 1;
        std::array<int, maxChordNotes> semitones {}; // ascending, the first is 0
    };

    /** The notes of the chord a key plays, as semitones above it. */
    [[nodiscard]] inline ChordShape chordShape(const ChordSettings& settings) noexcept
    {
        static constexpr ChordShape shapes[chordType::custom1] = {
            { 2, { 0, 12 } },               // Octave
            { 3, { 0, 7, 12 } },            // Fifth
            { 3, { 0, 4, 7 } },             // Major
            { 3, { 0, 3, 7 } },             // Minor
            { 3, { 0, 2, 7 } },             // Sus2
            { 3, { 0, 5, 7 } },             // Sus4
            { 4, { 0, 4, 7, 11 } },         // Major 7
            { 4, { 0, 3, 7, 10 } },         // Minor 7
            { 4, { 0, 4, 7, 10 } },         // Dominant 7
            { 5, { 0, 4, 7, 11, 14 } },     // Major 9
            { 5, { 0, 3, 7, 10, 14 } },     // Minor 9
            { 6, { 0, 3, 7, 10, 14, 17 } }, // Minor 11
        };
        if (! settings.enabled)
            return {}; // the key alone
        if (! chordType::isCustom(settings.type))
            return shapes[std::clamp(settings.type, 0, chordType::custom1 - 1)];

        // An empty custom slot plays the key alone.
        ChordShape shape;
        auto intervals = settings.custom[static_cast<std::size_t>(settings.type - chordType::custom1)];
        std::sort(intervals.begin(), intervals.end());
        for (int interval : intervals)
            if (interval >= 1 && interval <= maxLearnedInterval && interval != shape.semitones[static_cast<std::size_t>(shape.count - 1)])
                shape.semitones[static_cast<std::size_t>(shape.count++)] = interval;
        return shape;
    }

    /** A learned chord in one word: bit 31 set, then six bits per interval. 0 means none. */
    [[nodiscard]] inline std::uint32_t packLearnedChord(const std::array<int, learnedIntervalCount>& intervals) noexcept
    {
        std::uint32_t packed = 0x80000000u;
        for (std::size_t i = 0; i < intervals.size(); ++i)
            packed |= static_cast<std::uint32_t>(std::clamp(intervals[i], 0, maxLearnedInterval)) << (6u * static_cast<std::uint32_t>(i));
        return packed;
    }

    [[nodiscard]] inline std::array<int, learnedIntervalCount> unpackLearnedChord(std::uint32_t packed) noexcept
    {
        std::array<int, learnedIntervalCount> intervals {};
        for (std::size_t i = 0; i < intervals.size(); ++i)
            intervals[i] = static_cast<int>((packed >> (6u * static_cast<std::uint32_t>(i))) & 63u);
        return intervals;
    }

    class ChordMemory final
    {
    public:
        static constexpr int maxPending = 64;
        /** The most events one incoming event can become: a key struck again lets go of six notes and starts six. */
        static constexpr int maxEventsPerInput = 2 * maxChordNotes;

        void prepare(double hostSampleRate) noexcept
        {
            rate = std::max(1000.0, hostSampleRate);
            reset();
            learnedResult = 0;
        }

        /** Panic: every key forgotten, nothing waiting. */
        void reset() noexcept
        {
            keys.fill({});
            sounding.fill(0);
            pendingCount = 0;
            learnKeyDown.fill(false);
            learnCollected.fill(false);
            learnHeld = learnCount = 0;
        }

        /**
            Expands one chunk's events. Offsets written are relative to the chunk, in 0..numSamples-1,
            never decreasing. `inputsBefore[i]` is how many of `in` had been read when out[i] was written.
            Returns the number written; both spans must hold maxEventsPerInput events per incoming
            event plus maxPending.
        */
        int process(std::span<const EngineMidiEvent> in, int offsetBase, int numSamples, const ChordSettings& settings,
                    std::span<EngineMidiEvent> out, std::span<std::uint16_t> inputsBefore) noexcept
        {
            Writer writer { out, inputsBefore, 0 };
            if (numSamples <= 0)
                return 0;

            // Learn works on Custom 1, 2 and 3 only (CoolSynth 0.29.0), with the chord on: on a built-in chord, or with
            // the chord switched off, it collects nothing.
            const bool learnNow = settings.learn && settings.enabled && chordType::isCustom(settings.type);
            if (learnNow && ! learning)
            {
                learnKeyDown.fill(false);
                learnCollected.fill(false);
                learnHeld = learnCount = 0;
            }
            learning = learnNow;

            for (std::size_t j = 0; j < in.size(); ++j)
            {
                const auto& event = in[j];
                const int offset = std::clamp(event.sampleOffset - offsetBase, 0, numSamples - 1);
                firePending(offset, static_cast<int>(j), writer);

                const int inputs = static_cast<int>(j) + 1;
                const int key = std::min(127, static_cast<int>(event.noteNumber));
                switch (event.type)
                {
                    case EngineMidiEventType::noteOn:
                        keyDown(key, event.value, event.gain, event.hostNote, event.audition, offset, inputs, settings, writer);
                        break;
                    case EngineMidiEventType::noteOff:
                        keyUp(key, event.value, offset, inputs, writer);
                        break;
                    case EngineMidiEventType::polyPressure:
                    {
                        // The pressure on a key reaches every note of the chord it plays.
                        const auto& held = keys[static_cast<std::size_t>(key)];
                        if (held.count == 0)
                        {
                            auto passed = event;
                            passed.sampleOffset = offset;
                            writer.write(passed, inputs);
                            break;
                        }
                        for (int i = 0; i < held.count; ++i)
                            writer.note(EngineMidiEventType::polyPressure, held.notes[static_cast<std::size_t>(i)], event.value, offset, inputs);
                        break;
                    }
                    case EngineMidiEventType::allNotesOff:
                    case EngineMidiEventType::allSoundOff:
                        reset();
                        [[fallthrough]];
                    default:
                    {
                        auto passed = event;
                        passed.sampleOffset = offset;
                        writer.write(passed, inputs);
                        break;
                    }
                }
            }
            firePending(numSamples - 1, static_cast<int>(in.size()), writer);
            for (int i = 0; i < pendingCount; ++i)
                pending[static_cast<std::size_t>(i)].due -= numSamples;
            return writer.count;
        }

        /** The chord just learned, packed (see packLearnedChord), or 0. Reading clears it. */
        [[nodiscard]] std::uint32_t consumeLearned() noexcept
        {
            const auto result = learnedResult;
            learnedResult = 0;
            return result;
        }

        /** The notes key `k` plays with `shape`, in the order struck (from the top down with a negative Strum); notes past
            127 are left out. Returns how many. */
        static int notesOf(int k, const ChordShape& shape, bool downwards, std::array<std::uint8_t, maxChordNotes>& notes) noexcept
        {
            int count = 0;
            for (int i = 0; i < shape.count; ++i)
                if (const int note = k + shape.semitones[static_cast<std::size_t>(i)]; note <= 127)
                    notes[static_cast<std::size_t>(count++)] = static_cast<std::uint8_t>(note);
            if (downwards)
                std::reverse(notes.begin(), notes.begin() + count);
            return count;
        }

        /** Every key down plays the chord `settings` makes now, at once and with no event (CoolSynth 0.43.0: the arp,
            which was given the keys' notes again, follows a changed chord; its release then ends the new notes). The
            notes a Strum still had waiting are struck with the rest. Not while learning. */
        void revoice(const ChordSettings& settings) noexcept
        {
            if (learning)
                return;
            const ChordShape shape = chordShape(settings);
            pendingCount = 0;
            sounding.fill(0);
            for (int k = 0; k < 128; ++k)
            {
                auto& key = keys[static_cast<std::size_t>(k)];
                if (key.count == 0)
                    continue;
                key.count = static_cast<std::uint8_t>(notesOf(k, shape, settings.strumMs < 0.0f, key.notes));
                key.started = static_cast<std::uint8_t>((1u << key.count) - 1u);
                for (int i = 0; i < key.count; ++i)
                    ++sounding[key.notes[static_cast<std::size_t>(i)]];
            }
        }

        [[nodiscard]] int pendingCountForTesting() const noexcept { return pendingCount; }
        [[nodiscard]] int soundingCountForTesting(int note) const noexcept { return sounding[static_cast<std::size_t>(std::clamp(note, 0, 127))]; }

    private:
        struct Writer
        {
            std::span<EngineMidiEvent> out;
            std::span<std::uint16_t> inputsBefore;
            int count = 0;

            void write(const EngineMidiEvent& event, int inputs) noexcept
            {
                if (count >= static_cast<int>(std::min(out.size(), inputsBefore.size())))
                    return;
                out[static_cast<std::size_t>(count)] = event;
                inputsBefore[static_cast<std::size_t>(count)] = static_cast<std::uint16_t>(std::clamp(inputs, 0, 65535));
                ++count;
            }

            void note(EngineMidiEventType type, int note, float value, int offset, int inputs, float gain = 1.0f,
                      std::uint32_t hostNote = 0, bool audition = false) noexcept
            {
                EngineMidiEvent event;
                event.type = type;
                event.sampleOffset = offset;
                event.noteNumber = static_cast<std::uint8_t>(note);
                event.value = value;
                event.gain = gain; // a key's share in a velocity split reaches every note of its chord (D190)
                event.hostNote = hostNote; // and its host note (0.30.0)
                event.audition = audition; // and that it is a phrase's (D719)
                write(event, inputs);
            }
        };

        struct Key
        {
            std::array<std::uint8_t, maxChordNotes> notes {}; // in the order they are struck
            std::uint8_t count = 0;
            std::uint8_t started = 0; // one bit per note: sounding, counted in `sounding`
        };

        struct Pending
        {
            int due = 0; // host samples from the start of the chunk
            float velocity = 0.0f;
            std::uint8_t key = 0;
            std::uint8_t slot = 0;
            std::uint8_t note = 0;
            float gain = 1.0f;
            std::uint32_t hostNote = 0; // 0.30.0
            bool audition = false;      // D719
        };

        void keyDown(int k, float velocity, float gain, std::uint32_t hostNote, bool audition, int offset, int inputs,
                     const ChordSettings& settings, Writer& writer) noexcept
        {
            auto& key = keys[static_cast<std::size_t>(k)];

            if (learning)
            {
                if (! learnKeyDown[static_cast<std::size_t>(k)])
                {
                    learnKeyDown[static_cast<std::size_t>(k)] = true;
                    ++learnHeld;
                }
                if (! learnCollected[static_cast<std::size_t>(k)])
                {
                    learnCollected[static_cast<std::size_t>(k)] = true;
                    ++learnCount;
                }
            }

            std::array<std::uint8_t, maxChordNotes> notes {};
            const int count = notesOf(k, learning ? ChordShape {} : chordShape(settings), settings.strumMs < 0.0f, notes);

            // A key struck again without a release in between: it keeps the notes the new chord
            // shares with the old one and lets the others go.
            std::uint8_t kept = 0;
            if (key.count > 0)
            {
                cancelPending(k);
                for (int i = 0; i < key.count; ++i)
                {
                    if ((key.started & (1u << i)) == 0)
                        continue;
                    const auto old = key.notes[static_cast<std::size_t>(i)];
                    const auto found = std::find(notes.begin(), notes.begin() + count, old);
                    if (found != notes.begin() + count)
                        kept = static_cast<std::uint8_t>(kept | (1u << static_cast<unsigned>(found - notes.begin())));
                    else
                        release(old, 0.0f, offset, inputs, writer);
                }
            }

            key.notes = notes;
            key.count = static_cast<std::uint8_t>(count);
            key.started = kept;

            const double step = std::abs(static_cast<double>(settings.strumMs)) * rate / 1000.0;
            for (int m = 0; m < count; ++m)
            {
                const int delay = static_cast<int>(std::lround(step * m));
                const auto note = notes[static_cast<std::size_t>(m)];
                if (delay <= 0 || pendingCount >= maxPending)
                {
                    if ((key.started & (1u << m)) == 0)
                    {
                        key.started = static_cast<std::uint8_t>(key.started | (1u << m));
                        ++sounding[note];
                    }
                    writer.note(EngineMidiEventType::noteOn, note, velocity, offset, inputs, gain, hostNote, audition);
                }
                else
                {
                    pending[static_cast<std::size_t>(pendingCount++)] = { offset + delay, velocity, static_cast<std::uint8_t>(k),
                                                                         static_cast<std::uint8_t>(m), note, gain, hostNote, audition };
                }
            }
        }

        void keyUp(int k, float releaseVelocity, int offset, int inputs, Writer& writer) noexcept
        {
            if (learnKeyDown[static_cast<std::size_t>(k)])
            {
                learnKeyDown[static_cast<std::size_t>(k)] = false;
                if (--learnHeld <= 0)
                {
                    learnHeld = 0;
                    if (learning && learnCount > 0)
                        finishLearning();
                }
            }

            auto& key = keys[static_cast<std::size_t>(k)];
            if (key.count == 0)
            {
                // Not a key of ours (pressed before a panic, or never): pass it on unless a chord holds that note.
                if (sounding[static_cast<std::size_t>(k)] == 0)
                    writer.note(EngineMidiEventType::noteOff, k, releaseVelocity, offset, inputs);
                return;
            }
            cancelPending(k);
            for (int i = 0; i < key.count; ++i)
                if ((key.started & (1u << i)) != 0)
                    release(key.notes[static_cast<std::size_t>(i)], releaseVelocity, offset, inputs, writer);
            key = {};
        }

        void release(std::uint8_t note, float releaseVelocity, int offset, int inputs, Writer& writer) noexcept
        {
            if (sounding[note] > 0 && --sounding[note] == 0)
                writer.note(EngineMidiEventType::noteOff, note, releaseVelocity, offset, inputs);
        }

        /** Strikes the waiting notes due up to and including `limit`, earliest first. */
        void firePending(int limit, int inputs, Writer& writer) noexcept
        {
            for (;;)
            {
                int best = -1;
                for (int i = 0; i < pendingCount; ++i)
                    if (pending[static_cast<std::size_t>(i)].due <= limit
                        && (best < 0 || pending[static_cast<std::size_t>(i)].due < pending[static_cast<std::size_t>(best)].due))
                        best = i;
                if (best < 0)
                    return;

                const auto p = pending[static_cast<std::size_t>(best)];
                std::copy(pending.begin() + best + 1, pending.begin() + pendingCount, pending.begin() + best);
                --pendingCount;

                auto& key = keys[p.key];
                if ((key.started & (1u << p.slot)) == 0)
                {
                    key.started = static_cast<std::uint8_t>(key.started | (1u << p.slot));
                    ++sounding[p.note];
                }
                writer.note(EngineMidiEventType::noteOn, p.note, p.velocity, std::max(0, p.due), inputs, p.gain, p.hostNote, p.audition);
            }
        }

        void cancelPending(int k) noexcept
        {
            int kept = 0;
            for (int i = 0; i < pendingCount; ++i)
                if (pending[static_cast<std::size_t>(i)].key != k)
                    pending[static_cast<std::size_t>(kept++)] = pending[static_cast<std::size_t>(i)];
            pendingCount = kept;
        }

        void finishLearning() noexcept
        {
            int root = -1;
            std::array<int, learnedIntervalCount> intervals {};
            std::size_t used = 0;
            for (int note = 0; note < 128; ++note)
            {
                if (! learnCollected[static_cast<std::size_t>(note)])
                    continue;
                if (root < 0)
                    root = note;
                else if (note - root <= maxLearnedInterval && used < intervals.size())
                    intervals[used++] = note - root;
            }
            learnedResult = packLearnedChord(intervals);
            learnCollected.fill(false);
            learnCount = 0;
        }

        double rate = 48000.0;
        std::array<Key, 128> keys {};
        std::array<std::uint8_t, 128> sounding {}; // how many keys hold each note
        std::array<Pending, maxPending> pending {};
        int pendingCount = 0;

        bool learning = false;
        std::array<bool, 128> learnKeyDown {};
        std::array<bool, 128> learnCollected {};
        int learnHeld = 0, learnCount = 0;
        std::uint32_t learnedResult = 0;
    };
}
