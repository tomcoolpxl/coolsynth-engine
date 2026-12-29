#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

/*
    The live tap (CoolSynth's D375, interface package WP02): the one way values cross from the sound to the screen. A
    small record of what the engine just did, filled by the unit playing the sound being played and published once per
    block by the engine after its sum and soft clip (CoolSynth's D382), on the thread that called the engine's render;
    copied by a window without ever making that thread wait.

    The record is plain numbers only (floats, 32-bit integers and the traces' bytes, whole words), so it is stored word
    by word. The lock is a sequence
    lock for one writer, after crill's seqlock_object (https://github.com/crill-dev/crill): the writer raises a counter
    to odd, stores every word, raises it to even; a reader copies, then checks the counter was even and did not move.
    The words are relaxed atomics, so a reader copying during a store is defined behaviour.

    Owned by the app and handed to the engine (EngineV3::setLiveTap); null, the default, costs nothing. While no window
    wants it, the engine reads the flag once per block and does nothing else.
*/
namespace coolsynth::synth::v3
{
    /** What one module was given in the block's last sub-block: its 12 values in their units, level, pan, pitch and
        amount, after the matrix, the built-in connections and Brightness. A generator's level (0..1), pan (-1..1, its
        own: without the voice's place, unison spread or the layer's pan route) and pitch (octave, semitone and fine
        together, in semitones) are the values in use for its knobs (WP10). */
    struct LiveSlot
    {
        std::array<float, 12> value {};
        float level = 0.0f, pan = 0.0f, pitch = 0.0f, amount = 0.0f;
    };

    /**
        A block's output as a waveform for the panel's glass (CoolSynth's WP10, D389, D415): about two cycles of the lowest
        note sounding, from a rising zero crossing so a steady note stands still, every voice of the slot summed as heard
        (after the slot's level and the voices' amplifiers). 128 points: a block on the glass is at most about 150 design
        pixels wide, so a point a pixel; each point a signed byte of the trace's own peak, as the trace is 26 pixels high.
        All zero where the slot is empty or nothing was heard.
    */
    inline constexpr int liveTracePoints = 128;
    struct LiveTrace
    {
        float peak = 0.0f;                                  // the largest magnitude of the points, in the signal's units
        std::array<std::int8_t, liveTracePoints> points {}; // -127..127 of the peak, oldest first
    };
    /** A layer's traces: its generators, processors, the Amp (the layer's voices summed), its inserts. */
    inline constexpr int liveTraceAmp = 6;
    inline constexpr int liveLayerTraces = 13; // G1 G2 G3 P1 P2 P3 Amp I1 .. I6
    [[nodiscard]] inline constexpr int liveTraceInsert(int insert) noexcept { return 7 + insert; }

    struct LiveLayer
    {
        std::array<float, 30> sources {};          // ModSources of the newest sounding voice; the layer-wide ones when none sounds
        std::array<LiveSlot, 6> slots {};          // G1 G2 G3 P1 P2 P3: what each module was given in the block's last sub-block
        float pitchSemitones = 0.0f, loudness = 0.0f, pan = 0.0f; // the voice's own offsets
        std::array<float, 2> lfoRateOctaves {};
        std::array<float, 3> envelopeTimeOctaves {};
        std::array<float, 3> envelopeLevel {};
        std::array<std::int32_t, 3> envelopeStage {};
        std::array<float, 3> envelopeProgress {}; // how far through its stage, 0..1 (WP10, D397); 0 in sustain and idle
        // the note's peak, the level its attack climbs to (below 1 where Velocity scales it): a picture drawn to 1 reads
        // the level over it (CoolSynth 0.31.0, the Amp EG dot that stopped short of the peak under a soft key)
        std::array<float, 3> envelopePeak {};
        std::array<float, 2> lfoPhase {}, globalLfoPhase {};
        float globalEnvelope = 0.0f;
        std::int32_t globalEnvelopeStage = 0;  // Envelope::Stage, as envelopeStage (WP10, D397)
        float globalEnvelopeProgress = 0.0f;   // as envelopeProgress
        float globalEnvelopePeak = 0.0f;       // as envelopePeak
        std::int32_t stepPosition = 0;
        std::array<std::array<float, 12>, 6> inserts {}; // each insert's values as processed: after the effect routes and Space, last step of the block
        std::int32_t voices = 0;
        float peakLeft = 0.0f, peakRight = 0.0f;
        std::array<LiveTrace, liveLayerTraces> traces {}; // WP10: each block's waveform, see LiveTrace
        // The Amp's level (dB, -60..6) and pan (-1..1) in use (WP10): the layer's mix as the engine plays it, with the
        // newest voice's level and pan routes.
        float ampLevelDb = 0.0f, ampPan = 0.0f;
    };

    /**
        The level bars and meters (CoolSynth's WP32): linear peaks, absolute sample values, each the largest since the panel
        last took the record (LiveTap::read), so a one-block spike between two reads is not lost. Stages in the traces'
        order. A stage not playing, an empty slot and a slot that is not a compressor read 0.
    */
    struct LiveMeters
    {
        // Per layer, G1 G2 G3 P1 P2 P3 Amp I1 .. I6. G1 to P3: each voice on its own before its Amp, the loudest voice, in
        // the voice's units; Amp and the inserts: the layer's bus (1.0 is 0 dBFS), Amp after the voices' headroom.
        std::array<std::array<float, liveLayerTraces>, 2> layerStage {};
        std::array<std::array<float, 2>, 2> layerFader {}; // per layer, left and right after its level, pan and effects share, wet and dry
        std::array<float, 6> masterStage {};               // the master bus after F1 .. F6
        std::array<float, 2> effects {};                   // the master effects' bus after F6, before the dry part joins: left, right
        std::array<std::array<float, 6>, 2> compressorIn {}; // the compressor's largest input per insert slot
        std::array<float, 6> masterCompressorIn {};           // and per master slot
    };

    /** The scope's stage codes (LiveTap::askScope): a layer's G1 .. I6 at layer x 16 + 0 .. 12, the master's F1 .. F6 at
        32 + 0 .. 5, the main output at 48. */
    inline constexpr int liveScopeMaster = 32;
    inline constexpr int liveScopeOutput = 48;
    inline constexpr int liveScopeColumns = 192; // the scope box's inner width, a column a pixel

    /**
        The scope (CoolSynth's WP32): two cycles of one stage, synced to the newest voice's pitch, as 192 columns of the
        smallest and largest sample in each slice. New with the traces, 60 times a second; the previous picture is kept
        until two cycles of a new voice or stage are written.
    */
    struct LiveScope
    {
        std::int32_t stage = -1; // the stage code shown
        std::int32_t note = -1;  // the newest voice's key, -1 with none
        float hz = 0.0f;         // what the window is synced to; 0 free-running (the newest 10 ms)
        float peak = 0.0f;       // the window's largest magnitude, in the stage's units
        std::int32_t who = 0;    // 0 nothing playing, 1 the newest voice, 2 all voices (a bus)
        std::array<std::int8_t, 2 * liveScopeColumns> minMax {}; // per column its smallest, then its largest: -127..127 of max(peak, 0.001)
    };

    /**
        The arp as it plays (CoolSynth's WP30, D504), per layer: read from the arp's own count, nothing added to its work.
    */
    inline constexpr int liveArpNotes = 64;
    struct LiveArp
    {
        std::int32_t on = 0;          // the layer's arp is on
        std::int32_t steps = 0;       // steps played since the arp last started (the walk's count; the first step is 1)
        std::int32_t length = 0;      // the walk's cycle, in steps, over the notes held now; 0 with none
        std::int32_t euclidStep = -1; // the Euclidean rhythm's slot just played, -1 when the rhythm is straight
        std::int32_t noteCount = 0;
        std::array<std::int8_t, liveArpNotes> notes {}; // held or latched, in the order played
    };

    /** CoolSynth 0.33.0: the arp's step lanes as they play, per layer: the step just played (-1 none yet, or the arp
        off) and the note each step last played since the arp started (-1 none). */
    struct LiveArpSteps
    {
        std::int32_t slot = -1;
        std::array<std::int8_t, 16> notes {};
    };

    /** The arp's two Euclid loops as the arp builds them (Arpeggiator::loops, makeEuclideanCycle), per layer, for the
        screen's dots: on while Euclid is on; each loop's length (1 to 16) and its hits, a bit a slot, slot 1 the
        lowest; the note loop's slot just played, -1 none yet or Euclid off (LiveArp::euclidStep is the trigger loop's). */
    struct LiveArpLoops
    {
        std::int32_t on = 0;
        std::int32_t triggerLength = 0, noteLength = 0;
        std::uint32_t triggerHits = 0, noteHits = 0;
        std::int32_t noteStep = -1;
    };

    struct LiveFrame
    {
        std::array<LiveLayer, 2> layers {};
        std::array<std::array<float, 12>, 6> master {}; // each master effect's values as processed: after the effect routes and Space
        float peakLeft = 0.0f, peakRight = 0.0f; // the playing sound alone, as it goes into the engine's sum
        // The main output (CoolSynth's D382): every sounding unit summed, earlier sounds' tails included, after the
        // limiter and the soft clip; and 1 when the soft clip itself took more than 0.1 dB off a sample in the block
        // (what the limiter's 0.3 ms attack lets through, D696), else 0. The limiter's work is outputLimitDb, below.
        float outputPeakLeft = 0.0f, outputPeakRight = 0.0f;
        std::int32_t outputClipped = 0;
        std::array<LiveTrace, 6> masterTraces {}; // WP10: each master effect's waveform, both layers' lowest note
        // Appended (WP32, then D504): every field above keeps its place.
        LiveMeters meters {};
        LiveScope scope {};
        std::array<LiveArp, 2> arps {};
        // CoolSynth 0.27.0: each layer's envelope follower (ModSource::follower, 0..1) at the block's end, appended so
        // every field above keeps its place; LiveLayer::sources holds every source before it.
        std::array<float, 2> followers {};
        // CoolSynth 0.33.0: each layer's arp step lanes, appended so every field above keeps its place
        std::array<LiveArpSteps, 2> arpSteps {};
        // CoolSynth 0.35.0: per layer, where each generator slot's sample plays in the newest sounding voice, 0 to 1 of
        // its recording, -1 none (Part::fillLiveSamplePlaces); appended so every field above keeps its place
        std::array<std::array<float, 3>, 2> samplePlaces {};
        // Each layer's Euclid loops (the web screen's Arp window), appended so every field above keeps its place
        std::array<LiveArpLoops, 2> arpLoops {};
        // CoolSynth 0.43.0: the output limiter's deepest gain reduction in the block, in dB (0 while it rests, D696),
        // appended so every field above keeps its place
        float outputLimitDb = 0.0f;
    };

    static_assert(std::is_trivially_copyable_v<LiveFrame>, "the record is copied word by word");
    static_assert(sizeof(LiveFrame) % sizeof(std::uint32_t) == 0, "the record is whole words");
    // 2076 bytes before WP10; its envelopes' progress, the global envelope's stage, the Amp's level and pan and the 32
    // traces add 4280; WP32's meters 224 and scope 404, D504's two arps 2 x 84.
    static_assert(sizeof(LiveTrace) == 132 && sizeof(LiveMeters) == 224 && sizeof(LiveScope) == 404 && sizeof(LiveArp) == 84,
                  "the blocks' sizes, as the docs give them");
    // CoolSynth 0.31.0: each layer's envelope peaks (16 bytes) in LiveLayer, beside the envelopes they belong to; the
    // record is read in this process only, so the blocks after them moved by 32.
    static_assert(sizeof(LiveArpSteps) == 20, "the step lanes' block, as the docs give it");
    static_assert(sizeof(LiveArpLoops) == 24, "the loops' block");
    static_assert(sizeof(LiveFrame) == 7308, "the record's size, as the docs give it (0.27.0's two followers after 7152, 0.31.0's peaks, 0.33.0's step lanes, 0.35.0's sample places, the Euclid loops, 0.43.0's limiter)");
    // Every field before WP32 where it was (6388 bytes since 0.31.0's peaks, 6356 before), the new blocks after it.
    static_assert(offsetof(LiveFrame, layers) == 0 && offsetof(LiveFrame, master) == 2 * sizeof(LiveLayer)
                      && offsetof(LiveFrame, peakLeft) == 2 * sizeof(LiveLayer) + 288 && offsetof(LiveFrame, peakRight) == offsetof(LiveFrame, peakLeft) + 4
                      && offsetof(LiveFrame, outputPeakLeft) == offsetof(LiveFrame, peakLeft) + 8
                      && offsetof(LiveFrame, outputPeakRight) == offsetof(LiveFrame, peakLeft) + 12
                      && offsetof(LiveFrame, outputClipped) == offsetof(LiveFrame, peakLeft) + 16
                      && offsetof(LiveFrame, masterTraces) == offsetof(LiveFrame, peakLeft) + 20
                      && offsetof(LiveFrame, meters) == 6388 && offsetof(LiveFrame, scope) == 6612 && offsetof(LiveFrame, arps) == 7016,
                  "the old fields keep their offsets");

    class LiveTap final
    {
    public:
        /** The screen: raise while a window is showing. */
        void setWanted(bool on) noexcept { wantedFlag.store(on, std::memory_order_relaxed); }
        /** The engine, once per block: is anyone looking? One relaxed load. */
        [[nodiscard]] bool wanted() const noexcept { return wantedFlag.load(std::memory_order_relaxed); }

        /** The engine, at the end of a block, after its sum and soft clip, from the thread that called its render. Never
            waits, never allocates. The traces are new 60 times a second (WP10): without `withTraces` their words are
            left as the last record that carried them, so every record still carries the latest (CoolSynth's D423). */
        void publish(const LiveFrame& frame, bool withTraces = true) noexcept
        {
            const auto before = sequence.load(std::memory_order_relaxed);
            sequence.store(before + 1, std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_release);
            const auto* bytes = reinterpret_cast<const unsigned char*>(&frame);
            const auto store = [&](std::size_t from, std::size_t to)
            {
                for (std::size_t i = from; i < to; ++i)
                {
                    std::uint32_t word;
                    std::memcpy(&word, bytes + i * sizeof(word), sizeof(word));
                    words[i].store(word, std::memory_order_relaxed);
                }
            };
            if (withTraces)
                store(0, wordCount);
            else
            {
                // the scope is new with the traces (WP32), so it is left as they are
                store(0, layerTraces[0]);
                store(layerTraces[0] + layerTraceWords, layerTraces[1]);
                store(layerTraces[1] + layerTraceWords, masterTraceWord);
                store(masterTraceWord + masterTraceWords, scopeWord);
                store(scopeWord + scopeWords, wordCount);
            }
            sequence.store(before + 2, std::memory_order_release);
        }

        /** The screen: the stage to scope (WP32), a code of LiveScope's, or -1 for the newest voice after its Amp in
            `layerInView`; the layer in view (in bits 8 and up) is also the one a bus stage syncs to. The engine reads it
            once a block. */
        void askScope(int code, int layerInView = 0) noexcept
        {
            scopeAsk.store((code < 0 ? 0xFF : (code & 0xFF)) | ((layerInView & 1) << 8), std::memory_order_relaxed);
        }
        /** The engine: the layer in view, 0 or 1. */
        [[nodiscard]] int scopeLayer() const noexcept
        {
            return ((scopeAsk.load(std::memory_order_relaxed) >> 8) & 0xFF) == 1 ? 1 : 0;
        }
        /** The engine: nothing chosen, the default (-1): the newest voice after its Amp, then once that voice has ended
            the main output while the tail is heard (CoolSynth's D563). */
        [[nodiscard]] bool scopeIsDefault() const noexcept
        {
            return (scopeAsk.load(std::memory_order_relaxed) & 0xFF) == 0xFF;
        }
        /** The engine: the code asked, with -1 resolved to the layer in view's Amp. */
        [[nodiscard]] int scopeAsked() const noexcept
        {
            const auto asked = scopeAsk.load(std::memory_order_relaxed);
            const int code = asked & 0xFF;
            return code == 0xFF ? (((asked >> 8) & 0xFF) == 1 ? 16 : 0) + liveTraceAmp : code;
        }
        /** The engine, at a block's start: the panel has taken the last record, so the meters held for it start again
            (WP32). A lost race keeps a peak one read longer. */
        [[nodiscard]] bool taken() const noexcept
        {
            return takenSequence.load(std::memory_order_acquire) == sequence.load(std::memory_order_relaxed);
        }

        /** The screen: copies the newest record. False when nothing new was published since the last read, or after
            three tries; `into` is then left as it was. One reader at a time. */
        [[nodiscard]] bool read(LiveFrame& into) noexcept
        {
            for (int attempt = 0; attempt < 3; ++attempt)
            {
                const auto before = sequence.load(std::memory_order_acquire);
                if (before == lastRead)
                    return false;
                if ((before & 1u) != 0u)
                    continue;
                for (std::size_t i = 0; i < wordCount; ++i)
                    scratch[i] = words[i].load(std::memory_order_relaxed);
                std::atomic_thread_fence(std::memory_order_acquire);
                if (sequence.load(std::memory_order_relaxed) != before)
                    continue;
                std::memcpy(&into, scratch.data(), sizeof(LiveFrame));
                lastRead = before;
                takenSequence.store(before, std::memory_order_release);
                return true;
            }
            return false;
        }

        /** How many records have been published: the tests see that a block not wanted published none. */
        [[nodiscard]] std::uint64_t publishCount() const noexcept { return sequence.load(std::memory_order_relaxed) / 2; }

    private:
        static constexpr std::size_t wordCount = sizeof(LiveFrame) / sizeof(std::uint32_t);
        // Where the traces lie in the record, in words: each layer's, then the master's at the end.
        static constexpr std::size_t layerTraceWords = sizeof(LiveLayer::traces) / sizeof(std::uint32_t);
        static constexpr std::size_t masterTraceWords = sizeof(LiveFrame::masterTraces) / sizeof(std::uint32_t);
        static constexpr std::size_t layerTraces[2] {
            (offsetof(LiveFrame, layers) + offsetof(LiveLayer, traces)) / sizeof(std::uint32_t),
            (offsetof(LiveFrame, layers) + sizeof(LiveLayer) + offsetof(LiveLayer, traces)) / sizeof(std::uint32_t)
        };
        static constexpr std::size_t masterTraceWord = offsetof(LiveFrame, masterTraces) / sizeof(std::uint32_t);
        static constexpr std::size_t scopeWord = offsetof(LiveFrame, scope) / sizeof(std::uint32_t);
        static constexpr std::size_t scopeWords = sizeof(LiveScope) / sizeof(std::uint32_t);
        static_assert(layerTraces[0] + layerTraceWords <= layerTraces[1] && layerTraces[1] + layerTraceWords <= masterTraceWord
                      && masterTraceWord + masterTraceWords <= scopeWord && scopeWord + scopeWords <= wordCount
                      && offsetof(LiveLayer, traces) % sizeof(std::uint32_t) == 0 && offsetof(LiveFrame, scope) % sizeof(std::uint32_t) == 0,
                      "the traces and the scope in order, on whole words");
        static_assert(std::atomic<std::uint64_t>::is_always_lock_free && std::atomic<std::uint32_t>::is_always_lock_free
                      && std::atomic<std::int32_t>::is_always_lock_free);

        std::atomic<bool> wantedFlag { false };
        std::atomic<std::int32_t> scopeAsk { -1 };          // the panel's, see askScope
        std::atomic<std::uint64_t> takenSequence { 0 };     // the sequence of the last record read
        std::atomic<std::uint64_t> sequence { 0 };
        std::array<std::atomic<std::uint32_t>, wordCount> words {};
        // The reader's own: the last counter it took a record at, and the copy it checks before handing it over.
        std::uint64_t lastRead = 0;
        std::array<std::uint32_t, wordCount> scratch {};
    };
}
