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

    The record is plain numbers only (floats and 32-bit integers), so it is stored word by word. The lock is a sequence
    lock for one writer, after crill's seqlock_object (https://github.com/crill-dev/crill): the writer raises a counter
    to odd, stores every word, raises it to even; a reader copies, then checks the counter was even and did not move.
    The words are relaxed atomics, so a reader copying during a store is defined behaviour.

    Owned by the app and handed to the engine (EngineV3::setLiveTap); null, the default, costs nothing. While no window
    wants it, the engine reads the flag once per block and does nothing else.
*/
namespace coolsynth::synth::v3
{
    /** What one module was given in the block's last sub-block: its 12 values in their units, level, pan, pitch and
        amount, after the matrix, the built-in connections and Brightness. */
    struct LiveSlot
    {
        std::array<float, 12> value {};
        float level = 0.0f, pan = 0.0f, pitch = 0.0f, amount = 0.0f;
    };

    struct LiveLayer
    {
        std::array<float, 30> sources {};          // ModSources of the newest sounding voice; the layer-wide ones when none sounds
        std::array<LiveSlot, 6> slots {};          // G1 G2 G3 P1 P2 P3: what each module was given in the block's last sub-block
        float pitchSemitones = 0.0f, loudness = 0.0f, pan = 0.0f; // the voice's own offsets
        std::array<float, 2> lfoRateOctaves {};
        std::array<float, 3> envelopeTimeOctaves {};
        std::array<float, 3> envelopeLevel {};
        std::array<std::int32_t, 3> envelopeStage {};
        std::array<float, 2> lfoPhase {}, globalLfoPhase {};
        float globalEnvelope = 0.0f;
        std::int32_t stepPosition = 0;
        std::array<std::array<float, 12>, 6> inserts {}; // each insert's values as processed: after the effect routes and Space, last step of the block
        std::int32_t voices = 0;
        float peakLeft = 0.0f, peakRight = 0.0f;
    };

    struct LiveFrame
    {
        std::array<LiveLayer, 2> layers {};
        std::array<std::array<float, 12>, 6> master {}; // each master effect's values as processed: after the effect routes and Space
        float peakLeft = 0.0f, peakRight = 0.0f; // the playing sound alone, as it goes into the engine's sum
        // The main output (CoolSynth's D382): every sounding unit summed, earlier sounds' tails included, after the soft
        // clip; and 1 when the clip worked in the block (a sample above its threshold), else 0. A drum on its own output
        // (D343) is not in it.
        float outputPeakLeft = 0.0f, outputPeakRight = 0.0f;
        std::int32_t outputClipped = 0;
    };

    static_assert(std::is_trivially_copyable_v<LiveFrame>, "the record is copied word by word");
    static_assert(sizeof(LiveFrame) % sizeof(std::uint32_t) == 0, "the record is whole words");

    class LiveTap final
    {
    public:
        /** The screen: raise while a window is showing. */
        void setWanted(bool on) noexcept { wantedFlag.store(on, std::memory_order_relaxed); }
        /** The engine, once per block: is anyone looking? One relaxed load. */
        [[nodiscard]] bool wanted() const noexcept { return wantedFlag.load(std::memory_order_relaxed); }

        /** The engine, at the end of a block, after its sum and soft clip, from the thread that called its render. Never
            waits, never allocates. */
        void publish(const LiveFrame& frame) noexcept
        {
            const auto before = sequence.load(std::memory_order_relaxed);
            sequence.store(before + 1, std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_release);
            const auto* bytes = reinterpret_cast<const unsigned char*>(&frame);
            for (std::size_t i = 0; i < wordCount; ++i)
            {
                std::uint32_t word;
                std::memcpy(&word, bytes + i * sizeof(word), sizeof(word));
                words[i].store(word, std::memory_order_relaxed);
            }
            sequence.store(before + 2, std::memory_order_release);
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
                return true;
            }
            return false;
        }

        /** How many records have been published: the tests see that a block not wanted published none. */
        [[nodiscard]] std::uint64_t publishCount() const noexcept { return sequence.load(std::memory_order_relaxed) / 2; }

    private:
        static constexpr std::size_t wordCount = sizeof(LiveFrame) / sizeof(std::uint32_t);
        static_assert(std::atomic<std::uint64_t>::is_always_lock_free && std::atomic<std::uint32_t>::is_always_lock_free);

        std::atomic<bool> wantedFlag { false };
        std::atomic<std::uint64_t> sequence { 0 };
        std::array<std::atomic<std::uint32_t>, wordCount> words {};
        // The reader's own: the last counter it took a record at, and the copy it checks before handing it over.
        std::uint64_t lastRead = 0;
        std::array<std::uint32_t, wordCount> scratch {};
    };
}
