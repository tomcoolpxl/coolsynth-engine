#pragma once

#include <cmath>

#include <juce_core/juce_core.h>

/*
    A note name in the name of a player's file (D613, D614): "Voice C3.wav", "Cello_F#2.flac", "pad-Bb4.wav". The folder
    is the editor: a file's name places it on a key, with no key-map screen.

    What counts as a note name, as samplers read them (Serum 2 reads the note at the end of the name, Alchemy and
    Kontakt anywhere in it; KVR and Native Instruments forum threads report false hits inside words and take numbers):

        a letter A to G, either case
        then at most one sharp or flat: '#' or the sign itself, 'b' or the sign itself
        then the octave: one digit 0 to 9, or "-1"
        with neither a letter nor a digit right before or right after it ('-', '_', ' ', '.', '(' and the like
        separate it; "-1" is the octave)

    So "BA2", "A2B", "E1k", "D50", "01A2", "Take 2" and "A 2" name no note. When a name holds several, the last one counts:
    names usually end in the note, and model names ("Hammond B3", "Juno D50") come before it. Middle C is C4, MIDI note
    60, as CoolSynth names its keys everywhere (First Key, the MCP server). Serum 2 and Logic call 60 "C3": which one a
    file name means is the owner's choice (SPEC-APP.md, open points); one number below changes it.
*/
namespace coolsynth::synth::v3::fileNames
{
    /** The octave number middle C (MIDI 60) carries in a file name: 4, as CoolSynth's own key names. */
    inline constexpr int middleCOctave = 4;

    /** The MIDI note the last note name in a file's name (without its extension) names, 0 to 127; -1 for none. */
    [[nodiscard]] inline int noteIn(const juce::String& name)
    {
        constexpr juce::juce_wchar sharpSign = 0x266F, flatSign = 0x266D;
        const int n = name.length();
        // A note name stands alone: no letter or digit, and no sign of its own, right before or after it.
        auto apart = [&name, n](int i)
        {
            if (i < 0 || i >= n)
                return true;
            const juce::juce_wchar c = name[i];
            return ! juce::CharacterFunctions::isLetterOrDigit(c) && c != '#' && c != sharpSign && c != flatSign;
        };

        int found = -1;
        for (int i = 0; i < n; ++i)
        {
            if (! apart(i - 1))
                continue;
            const juce::juce_wchar letter = juce::CharacterFunctions::toUpperCase(name[i]);
            if (letter < 'A' || letter > 'G')
                continue;
            static constexpr int pitchClass[] = { 9, 11, 0, 2, 4, 5, 7 }; // A B C D E F G
            int pitch = pitchClass[letter - 'A'];
            int j = i + 1;
            if (j < n && (name[j] == '#' || name[j] == sharpSign))
            {
                ++pitch;
                ++j;
            }
            else if (j < n && (name[j] == 'b' || name[j] == flatSign))
            {
                --pitch;
                ++j;
            }
            int octave = 0;
            if (j + 1 < n && name[j] == '-' && name[j + 1] == '1')
            {
                octave = -1;
                j += 2;
            }
            else if (j < n && juce::CharacterFunctions::isDigit(name[j]))
            {
                octave = static_cast<int>(name[j] - '0');
                ++j;
            }
            else
                continue;
            if (! apart(j))
                continue;
            const int note = (octave + 1 + (4 - middleCOctave)) * 12 + pitch; // Cb and B# cross the octave as they sound
            if (note >= 0 && note <= 127)
                found = note;
        }
        return found;
    }

    /** "C4", "F#2", "C-1": a key by name, middle C as C4 (First Key's list, SampleGenerator::keyNames). */
    [[nodiscard]] inline juce::String nameOf(int note)
    {
        static constexpr const char* letters[] = { "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B" };
        const int k = juce::jlimit(0, 127, note);
        return juce::String(letters[k % 12]) + juce::String(k / 12 - 1);
    }

    /** A fractional note in words, to the nearest cent: "A3", "A3 +12 cents", "A3 -8 cents". */
    [[nodiscard]] inline juce::String describe(double note)
    {
        const int key = static_cast<int>(std::lround(note));
        const int cents = static_cast<int>(std::lround(100.0 * (note - key)));
        return nameOf(key) + (cents == 0 ? juce::String() : (cents > 0 ? " +" : " ") + juce::String(cents) + " cents");
    }
}
