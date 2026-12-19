#pragma once

#include <cmath>

/*
    The pitch of one recorded note (D613: "find a pitch"): read once, when a Sample or Grain slot takes a file of the
    player's, on the levelling thread beside Normalize's measure (CoolSynth's UserFileLevel), never on the audio thread.
    The slot's Tune (Off or Auto) plays the file from what was found, so a sung or played note sounds in tune on every
    key; the found note is saved with the sound beside the file's levelling gain, so a sound plays the same everywhere.

    How (YIN, de Cheveigne and Kawahara 2002, JASA 111(4); its cumulative mean normalised difference and absolute
    threshold; the same core as pYIN and Essentia's PitchYin):

        frames       every 10 ms over the first 12 seconds after the first audible sample, each reading two periods of
                     the lowest pitch (30 Hz) by FFT; up to 2.5 kHz
        a frame      the first dip of the normalised difference under 0.15, followed down to its floor (the first dip,
                     not the deepest: YIN's guard against an octave too low), the period placed between samples by a
                     parabola through the plain difference; voiced when the dip is under 0.2 and the frame is within
                     30 dB of the loudest
        the note     the longest run of voiced frames that moves less than half a semitone from frame to frame (an
                     octave jump of one frame is passed over), without its first fifth (the attack, a singer's scoop)
                     and last tenth (the release); its notes' mean without the highest and lowest fifth (vibrato
                     averages out)
        a check      the stretch's harmonics 1 to 12 of the found pitch: when every odd one is missing the note is an
                     octave higher (an octave too low corrected); when the first three are all 40 dB under the
                     strongest, the "period" is a chord's common one (C4 and E4 read as C2): more than one note

    Nothing is found, and Tune changes nothing, when the file is silent (under -60 dBFS), shorter than a frame, has no
    steady note (speech, noise, a glide, a click, a phrase of several notes: the steady run must cover half the voiced
    frames and last 100 ms, its notes within two semitones), or holds more than one note. A fifth reads as its lower
    note an octave down (its common period), as most pitch detectors read it.

    pYIN (Mauch and Dixon 2014) adds many thresholds and an HMM to follow a melody from frame to frame; for one held
    note the steady run and its trimmed mean do that work. The McLeod method (MPM, 2005) is built for a tuner's few
    milliseconds; here the whole note is at hand.
*/
namespace coolsynth::synth::v3
{
    struct FoundPitch
    {
        enum class Why { found, silent, tooShort, noSteadyNote, moreThanOneNote };
        Why why = Why::silent;
        double note = -1.0;      // when found: the note the recording sounds, as a fractional MIDI note (69 = A4 = 440 Hz)
        float clarity = 0.0f;    // 1 less YIN's aperiodicity, the mean over the stretch read: 0.8 to 1 when found
        double fromSeconds = 0.0; // the stretch the note was read from
        double seconds = 0.0;

        [[nodiscard]] bool found() const noexcept { return why == Why::found; }
        [[nodiscard]] double hz() const noexcept { return found() ? 440.0 * std::exp2((note - 69.0) / 12.0) : 0.0; }
    };

    class PitchFinder final
    {
    public:
        static constexpr double lowestHz = 30.0;
        static constexpr double highestHz = 2500.0;
        static constexpr double hopSeconds = 0.010;
        static constexpr double longestSeconds = 12.0;       // read at most this much after the first audible sample
        static constexpr double shortestNoteSeconds = 0.100; // a steady run shorter than this is no note
        static constexpr float audibleLevel = 0.001f;        // -60 dBFS
        static constexpr float dipThreshold = 0.15f;         // YIN's absolute threshold
        static constexpr float voicedBelow = 0.20f;          // a frame's dip at most this: it has a pitch
        static constexpr double steadyStepSemitones = 0.5;   // frame to frame within a run
        static constexpr double widestSpreadSemitones = 2.0; // the run's notes, tenth to ninetieth percentile
        static constexpr int longestGapFrames = 3;           // unvoiced frames a run passes over

        /** The note one recording sounds, from mono audio at a rate. Any thread but the audio thread: it allocates. */
        [[nodiscard]] static FoundPitch find(const float* mono, int length, double rate);
    };
}
