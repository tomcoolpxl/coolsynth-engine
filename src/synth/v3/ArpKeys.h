#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>

#include "synth/Arpeggiator.h"
#include "ChordMemory.h"

/*
    The keys the arp was given, as pressed (CoolSynth 0.43.0): chord memory runs before the arp, so the arp holds and
    latches the chords' notes and not the keys. This keeps the keys (each key's velocity, its host note and the order
    the arp got them) and the latched line's presses, so that when the chord's notes change (Chord Type, Chord on or
    off, a custom chord's notes) the arp's line is built again at once from the keys with the new chord, as if they had
    been played with it, and the walk goes on from its place (Arpeggiator::endRebuild). Without a change nothing here
    reaches the arp, so a sound plays as it always did.

    It follows the arp's own rules: the keys of a block go down before any goes up, a key ended and struck again in one
    block stays held; with Hold on a press with no key down starts a new line, and every press is a step of the line,
    a key pressed again too (CoolSynth's D373), but a note the keys down then already hold is not added again. A press
    remembers which keys were down with it for that. The line keeps the latest maxArpLatchedNotes presses. A note of an
    audition's phrase (EngineMidiEvent::audition, D719) is held as a key is and never pressed into the line.

    The line's presses can be handed out and taken in (Line): the only thing of a sound that crosses a sound change
    (EngineV3's carryArpLineSince), never a note, a gate or a unit.
    Real-time safe: fixed arrays only.
*/
namespace coolsynth::synth::v3
{
    class ArpKeys final
    {
    public:
        using Mask = std::array<std::uint64_t, 2>;
        static void set(Mask& mask, int k) noexcept { mask[static_cast<std::size_t>(k >> 6)] |= std::uint64_t { 1 } << (k & 63); }
        [[nodiscard]] static bool has(const Mask& mask, int k) noexcept { return ((mask[static_cast<std::size_t>(k >> 6)] >> (k & 63)) & 1u) != 0; }

        struct Press
        {
            std::uint8_t key = 0;
            float velocity = 0.0f;
            Mask with {}; // the keys the arp held when it was pressed
        };

        /** A latched line as its key presses, in the order pressed. */
        struct Line
        {
            std::array<Press, maxArpLatchedNotes> presses {};
            int count = 0;
            void add(const Press& press) noexcept
            {
                if (count < static_cast<int>(presses.size()))
                    presses[static_cast<std::size_t>(count++)] = press;
            }
            /** The presses of `other` whose keys this line has not. */
            void addMissing(const Line& other) noexcept
            {
                Mask in {};
                for (int i = 0; i < count; ++i)
                    set(in, presses[static_cast<std::size_t>(i)].key);
                for (int i = 0; i < other.count; ++i)
                    if (const auto& press = other.presses[static_cast<std::size_t>(i)]; ! has(in, press.key))
                        add(press);
            }
        };
        [[nodiscard]] Line line() const noexcept { return { presses, pressCount }; }
        [[nodiscard]] bool hasLine() const noexcept { return pressCount > 0; }
        /** `line` as this arp's latched line, with no key of it down: a later key starts a new line. */
        void takeLine(const Line& line) noexcept
        {
            presses = line.presses;
            pressCount = line.count;
            latchBefore = true;
        }

        void reset() noexcept
        {
            keys.fill({});
            pressCount = 0;
            nextOrder = 0;
            latchBefore = false;
        }

        /** The arp's Hold as set for this block: switched on, the keys the arp holds become the line; off, it empties. */
        void followLatch(bool latch) noexcept
        {
            if (latch == latchBefore)
                return;
            latchBefore = latch;
            pressCount = 0;
            if (! latch)
                return;
            Mask down {};
            const auto order = arpOrder();
            for (int i = 0; i < order.count; ++i)
            {
                const int k = order.keys[static_cast<std::size_t>(i)];
                if ((keys[static_cast<std::size_t>(k)].arp & player) == 0)
                    continue;
                append(k, keys[static_cast<std::size_t>(k)].velocity, down);
                set(down, k);
            }
        }

        /** The arp switched on (the keys down become its keys, in the order they went down) or off (it lets them go). */
        void arpSwitched(bool on) noexcept
        {
            for (auto& key : keys)
                key.arp = 0;
            if (! on)
                return;
            std::array<std::uint8_t, 128> down {};
            int count = 0;
            for (int k = 0; k < 128; ++k)
                if (keys[static_cast<std::size_t>(k)].down != 0)
                    down[static_cast<std::size_t>(count++)] = static_cast<std::uint8_t>(k);
            std::sort(down.begin(), down.begin() + count, [this](std::uint8_t a, std::uint8_t b)
                      { return keys[a].downOrder < keys[b].downOrder; });
            for (int i = 0; i < count; ++i)
                for (const auto by : { player, phrase })
                    if (const int k = down[static_cast<std::size_t>(i)]; (keys[static_cast<std::size_t>(k)].down & by) != 0)
                        arpPress(k, by);
        }

        /** One block's keys (before chord memory), the presses first and then the releases, as the arp takes them. */
        void follow(std::span<const EngineMidiEvent> events, bool arpOn) noexcept
        {
            for (const auto& event : events)
                if (event.type == EngineMidiEventType::noteOn)
                {
                    const int k = event.noteNumber & 127;
                    auto& key = keys[static_cast<std::size_t>(k)];
                    const auto by = event.audition ? phrase : player;
                    if (key.down == 0)
                        key.downOrder = ++nextOrder;
                    key.down = static_cast<std::uint8_t>(key.down | by);
                    key.velocity = std::clamp(event.value, 0.0f, 1.0f);
                    key.hostNote = event.hostNote;
                    if (arpOn)
                        arpPress(k, by);
                }
            for (std::size_t at = 0; at < events.size(); ++at)
            {
                const auto& event = events[at];
                if (event.type == EngineMidiEventType::noteOff)
                {
                    bool again = false;
                    for (std::size_t later = at + 1; later < events.size() && ! again; ++later)
                        again = events[later].type == EngineMidiEventType::noteOn && events[later].noteNumber == event.noteNumber;
                    if (again)
                        continue;
                    auto& key = keys[static_cast<std::size_t>(event.noteNumber & 127)];
                    key.down = key.arp = 0;
                }
                else if (event.type == EngineMidiEventType::allNotesOff || event.type == EngineMidiEventType::allSoundOff)
                {
                    for (auto& key : keys)
                        key.down = key.arp = 0; // the line stays, as the arp's latched notes do
                }
            }
        }

        /** The arp's held and latched notes built again from the keys with `shape` (struck downwards with `downwards`). */
        void rebuild(Arpeggiator& arp, const ChordShape& shape, bool downwards, bool latch) const noexcept
        {
            arp.beginRebuild();
            std::array<std::uint8_t, maxChordNotes> notes {};
            const auto order = arpOrder();
            for (int i = 0; i < order.count; ++i)
            {
                const int k = order.keys[static_cast<std::size_t>(i)];
                const int count = ChordMemory::notesOf(k, shape, downwards, notes);
                for (const auto by : { player, phrase })
                    if ((keys[static_cast<std::size_t>(k)].arp & by) != 0)
                        for (int n = 0; n < count; ++n)
                            arp.rebuildHeld(notes[static_cast<std::size_t>(n)], keys[static_cast<std::size_t>(k)].velocity, by == phrase);
            }
            if (latch)
                for (int p = 0; p < pressCount; ++p)
                {
                    const auto& press = presses[static_cast<std::size_t>(p)];
                    // the notes the keys down at the press already held
                    Mask held {};
                    for (int k = 0; k < 128; ++k)
                        if (has(press.with, k))
                        {
                            const int count = ChordMemory::notesOf(k, shape, downwards, notes);
                            for (int n = 0; n < count; ++n)
                                set(held, notes[static_cast<std::size_t>(n)]);
                        }
                    const int count = ChordMemory::notesOf(press.key, shape, downwards, notes);
                    for (int n = 0; n < count; ++n)
                        if (! has(held, notes[static_cast<std::size_t>(n)]))
                            arp.rebuildLatched(notes[static_cast<std::size_t>(n)], press.velocity);
                }
            arp.endRebuild();
        }

        /** Whether the arp holds a key or a line it could build again. */
        [[nodiscard]] bool anything() const noexcept
        {
            return pressCount > 0 || std::any_of(keys.begin(), keys.end(), [](const Key& key) { return key.arp != 0; });
        }

        /** The host note key `k` came with, while the arp holds it; 0 otherwise. */
        [[nodiscard]] std::uint32_t arpHostNote(int k) const noexcept
        {
            const auto& key = keys[static_cast<std::size_t>(k & 127)];
            return key.arp != 0 ? key.hostNote : 0u;
        }
        [[nodiscard]] bool arpHolds(int k) const noexcept { return keys[static_cast<std::size_t>(k & 127)].arp != 0; }
        [[nodiscard]] int pressCountForTesting() const noexcept { return pressCount; }

    private:
        // who holds a key, one bit each: the player, an audition's phrase (D719)
        static constexpr std::uint8_t player = 1, phrase = 2;

        struct Key
        {
            std::uint8_t down = 0; // the key is down, by whom
            std::uint8_t arp = 0;  // and the arp has it, by whom
            float velocity = 0.0f;
            std::uint32_t hostNote = 0;
            std::uint64_t downOrder = 0, arpOrder = 0;
        };

        struct Order
        {
            std::array<std::uint8_t, 128> keys {};
            int count = 0;
        };

        /** The keys the arp holds, in the order it got them. */
        [[nodiscard]] Order arpOrder() const noexcept
        {
            Order order;
            for (int k = 0; k < 128; ++k)
                if (keys[static_cast<std::size_t>(k)].arp != 0)
                    order.keys[static_cast<std::size_t>(order.count++)] = static_cast<std::uint8_t>(k);
            std::sort(order.keys.begin(), order.keys.begin() + order.count, [this](std::uint8_t a, std::uint8_t b)
                      { return keys[a].arpOrder < keys[b].arpOrder; });
            return order;
        }

        void arpPress(int k, std::uint8_t by) noexcept
        {
            Mask down {};
            bool any = false;
            for (int other = 0; other < 128; ++other)
                if ((keys[static_cast<std::size_t>(other)].arp & player) != 0)
                {
                    set(down, other);
                    any = true;
                }
            if (latchBefore && by == player && ! any)
                pressCount = 0; // a press with nothing held starts a new line
            auto& key = keys[static_cast<std::size_t>(k)];
            const bool newPress = by == player && (key.arp & player) == 0;
            key.arp = static_cast<std::uint8_t>(key.arp | by);
            key.arpOrder = ++nextOrder;
            if (latchBefore && newPress)
                append(k, key.velocity, down);
        }

        void append(int k, float velocity, const Mask& with) noexcept
        {
            if (pressCount >= static_cast<int>(presses.size()))
            {
                std::copy(presses.begin() + 1, presses.end(), presses.begin());
                --pressCount;
            }
            presses[static_cast<std::size_t>(pressCount++)] = { static_cast<std::uint8_t>(k), velocity, with };
        }

        std::array<Key, 128> keys {};
        std::array<Press, maxArpLatchedNotes> presses {};
        int pressCount = 0;
        std::uint64_t nextOrder = 0;
        bool latchBefore = false;
    };
}
