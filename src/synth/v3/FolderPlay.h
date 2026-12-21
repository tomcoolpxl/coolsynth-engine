#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include "SampleLibrary.h"

/*
    How a Sample slot plays a folder of the player's files (D613, D614): the slot's Files setting ("pA.g1.files",
    "A Source 1 Files" in a host), one choice. The folder is the editor: which file plays where is done with folders and
    file names in the file manager.

        Kit       one file a key from First Key, in name order, each at its own speed, to its end (D207). As every
                  sound saved before this setting plays: its default.
        Keymap    each file on the key its name names (FileNoteNames.h), played across the keys around it from that
                  note: a keyboard of recordings without a screen. A key plays the named file nearest it, a tie the
                  higher one (pitched down); files of one note are takes, in turn. A file without a note name is left
                  out; a folder with none plays as Kit.
        Round Robin
                  every key plays the next file, one after another, from its note (its name's, else its sampler
                  chunk's, else C4), as one file would.
        Random    every key plays a file by chance; with three or more, never the one before it again.

    The place in the folder (FolderTurn) is the part's, one per generator slot, so every voice takes the next file;
    it starts again with the part's other random sources (Part::reseed, D224: the same notes play the same files).
    Unison voices of one note each take their own file. The pick runs on the audio thread: no allocation, no lock.
*/
namespace coolsynth::synth::v3
{
    namespace folderMode
    {
        inline constexpr int kit = 0, keymap = 1, roundRobin = 2, random = 3, count = 4;
        /** The choice's names, as the Files setting shows them. Saved by index: new ones only at the end. */
        inline constexpr const char* names = "Kit|Keymap|Round Robin|Random";
    }

    /** A slot's place in its folder's files. */
    struct FolderTurn
    {
        std::uint32_t next = 0;           // Round Robin's next file; Keymap's next take
        std::uint32_t seed = 0x2545F491u; // Random's draws (xorshift32), from the same start at every reset
        int last = -1;                    // the file played last

        [[nodiscard]] std::uint32_t draw() noexcept
        {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            return seed;
        }
    };

    namespace folderMode
    {
        /** True when any file of the folder names a note. */
        [[nodiscard]] inline bool hasNotes(const LoadedStyle& folder) noexcept
        {
            for (const int note : folder.fileNotes)
                if (note >= 0)
                    return true;
            return false;
        }

        /** True when the mode plays the folder one file a key from First Key (Kit, or Keymap without a note name). */
        [[nodiscard]] inline bool byKey(const LoadedStyle& folder, int mode) noexcept
        {
            return mode <= kit || mode >= count || (mode == keymap && ! hasNotes(folder));
        }

        /** The file (its zone) a note (MIDI, rounded) plays in Keymap, Round Robin or Random; -1 for none (and for Kit,
            which SampleGenerator places by key). */
        [[nodiscard]] inline int pick(const LoadedStyle& folder, int mode, int note, FolderTurn& turn) noexcept
        {
            const int files = static_cast<int>(folder.zones.size());
            if (files <= 0)
                return -1;
            if (mode == roundRobin)
            {
                const int file = static_cast<int>(turn.next % static_cast<std::uint32_t>(files));
                ++turn.next;
                turn.last = file;
                return file;
            }
            if (mode == random)
            {
                if (files == 1)
                    return turn.last = 0;
                // With three or more, the file before is left out of the draw: never the same twice running.
                const bool avoid = files > 2 && turn.last >= 0 && turn.last < files;
                int file = static_cast<int>(turn.draw() % static_cast<std::uint32_t>(avoid ? files - 1 : files));
                if (avoid && file >= turn.last)
                    ++file;
                turn.last = file;
                return file;
            }
            if (mode == keymap)
            {
                const std::size_t named = std::min(folder.fileNotes.size(), folder.zones.size());
                int root = -1, distance = 1 << 30;
                for (std::size_t i = 0; i < named; ++i)
                {
                    const int r = folder.fileNotes[i];
                    if (r < 0)
                        continue;
                    const int d = std::abs(note - r);
                    if (d < distance || (d == distance && r > root))
                    {
                        distance = d;
                        root = r;
                    }
                }
                if (root < 0)
                    return -1;
                std::uint32_t takes = 0;
                for (std::size_t i = 0; i < named; ++i)
                    if (folder.fileNotes[i] == root)
                        ++takes;
                std::uint32_t wanted = turn.next % takes;
                ++turn.next;
                for (std::size_t i = 0; i < named; ++i)
                    if (folder.fileNotes[i] == root && wanted-- == 0)
                    {
                        turn.last = static_cast<int>(i);
                        return turn.last;
                    }
            }
            return -1;
        }
    }
}
