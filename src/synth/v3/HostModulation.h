#pragma once

#include <algorithm>
#include <array>
#include <cstdint>

#include "ModMatrix.h"

/*
    A host's modulation (CoolSynth 0.30.0, the CLAP's parameter modulation): offsets a host adds to a setting without
    moving the setting itself, summed into the Matrix's offsets as one more row would add them. By the Matrix's own
    destination numbers and in its units (1 sweeps a generic parameter over its whole range, pitch 48 semitones, a rate
    or an envelope's times four octaves).

    Here the polyphonic kind, for the voices one host note started (by the note's handle); the monophonic kind, one offset
    for a whole layer, the plugin adds to the setting's value it hands the engine. The plugin writes them on the audio
    thread before a render; the voices read them during it. With nothing written a voice reads nothing, and the sound is
    the same bit for bit.

    A handle names one of hostNoteCapacity places and a count of its uses, so a voice whose note's place was given to a
    later note reads nothing from it: handle = place + hostNoteCapacity * use, never 0.
*/
namespace coolsynth::synth::v3
{
    inline constexpr int hostNoteCapacity = 128;

    /** One layer's host offsets, by Matrix destination. */
    struct HostOffsets
    {
        std::array<float, modDestination::count> value {};
        std::array<std::uint8_t, modDestination::count> listed {};
        std::array<std::uint8_t, modDestination::count> list {}; // the destinations ever set since the last clear
        int count = 0;

        void set(int destination, float amount) noexcept
        {
            if (destination <= modDestination::none || destination >= modDestination::count)
                return;
            const auto d = static_cast<std::size_t>(destination);
            value[d] = amount;
            if (listed[d] == 0 && amount != 0.0f)
            {
                listed[d] = 1;
                list[static_cast<std::size_t>(count++)] = static_cast<std::uint8_t>(destination);
            }
        }

        void clear() noexcept
        {
            for (int i = 0; i < count; ++i)
            {
                const auto d = static_cast<std::size_t>(list[static_cast<std::size_t>(i)]);
                value[d] = 0.0f;
                listed[d] = 0;
            }
            count = 0;
        }

        [[nodiscard]] bool empty() const noexcept { return count == 0; }
    };

    struct HostNote
    {
        std::uint32_t handle = 0; // 0: the place is free
        std::array<HostOffsets, 2> layers {};
    };

    struct HostModulation
    {
        std::array<HostNote, hostNoteCapacity> notes {};

        [[nodiscard]] static constexpr int placeOf(std::uint32_t handle) noexcept
        {
            return static_cast<int>(handle % static_cast<std::uint32_t>(hostNoteCapacity));
        }

        /** The offsets of the note `handle` names on `layer`, or null when the handle is 0 or its place was reused. */
        [[nodiscard]] const HostOffsets* note(std::uint32_t handle, int layer) const noexcept
        {
            if (handle == 0)
                return nullptr;
            const auto& n = notes[static_cast<std::size_t>(placeOf(handle))];
            return n.handle == handle ? &n.layers[static_cast<std::size_t>(std::clamp(layer, 0, 1))] : nullptr;
        }
    };

    /**
        What one voice adds of the host's offsets: its own copy, moving to the host's values in a straight line at the
        speed SlotBase moves a setting (its whole range in 10 ms), so a host's steps between blocks do not click, and
        reaching them exactly, so the sound returns to itself when the host stops. A fresh note starts at them.
    */
    struct HostVoiceOffsets
    {
        static constexpr double rampSeconds = 0.010;

        std::array<float, modDestination::count> now {};
        std::array<std::uint8_t, modDestination::count> listed {};
        std::array<std::uint8_t, modDestination::count> list {};
        int count = 0;

        [[nodiscard]] bool idle() const noexcept { return count == 0; }

        void reset() noexcept
        {
            for (int i = 0; i < count; ++i)
            {
                const auto d = static_cast<std::size_t>(list[static_cast<std::size_t>(i)]);
                now[d] = 0.0f;
                listed[d] = 0;
            }
            count = 0;
        }

        /** Steps toward the note's offsets over `samples` at `sampleRate` (snap: at once); null, toward none. */
        void follow(const HostOffsets* note, int samples, double sampleRate, bool snap) noexcept
        {
            if (note != nullptr)
                for (int i = 0; i < note->count; ++i)
                {
                    const auto d = note->list[static_cast<std::size_t>(i)];
                    if (listed[d] == 0)
                    {
                        listed[d] = 1;
                        list[static_cast<std::size_t>(count++)] = d;
                    }
                }
            const float most = snap ? 2.0f : static_cast<float>(samples / (std::max(1.0, sampleRate) * rampSeconds));
            int kept = 0;
            for (int i = 0; i < count; ++i)
            {
                const auto d = list[static_cast<std::size_t>(i)];
                const float target = note != nullptr ? note->value[d] : 0.0f;
                float& v = now[d];
                // in the Matrix's units: 1 is a destination's whole span, a generic setting's range or 48 semitones
                const float remaining = target - v;
                if (snap || std::abs(remaining) <= most)
                    v = target;
                else
                    v += remaining > 0.0f ? most : -most;
                if (v == 0.0f && target == 0.0f)
                    listed[d] = 0;
                else
                    list[static_cast<std::size_t>(kept++)] = d;
            }
            count = kept;
        }

        /** Adds the offsets into a cell's Matrix offsets. */
        void addTo(MatrixOffsets& out) const noexcept
        {
            for (int i = 0; i < count; ++i)
            {
                const auto d = list[static_cast<std::size_t>(i)];
                if (now[d] != 0.0f)
                    addToDestination(static_cast<int>(d), now[d], out);
            }
        }

        [[nodiscard]] float at(int destination) const noexcept { return now[static_cast<std::size_t>(destination)]; }
    };
}
