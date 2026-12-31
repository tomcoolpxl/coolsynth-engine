#pragma once

#include <array>
#include <cstdint>

#include <juce_core/juce_core.h>

#include "SynthParameters.h"

namespace coolsynth::synth
{
    struct EngineTransportInfo
    {
        bool hostHasTempo = false;
        bool hostHasPpq = false;
        bool hostIsPlaying = false;
        double hostBpm = 120.0;
        double hostPpqAtBlockStart = 0.0;
        bool auditionPlays = false; // a phrase of audition notes plays in this block (EngineMidiEvent::audition, D719)
    };

    inline constexpr int maxArpHeldNotes = 16;
    // Under Latch every key press is a step, the same key again too (CoolSynth's D373): a line of up to 64, as
    // Arturia's KeyStep builds one with Hold. Only As Played plays the line as it is; the other patterns take its
    // notes once each, the 16 pressed last.
    inline constexpr int maxArpLatchedNotes = 64;
    inline constexpr int maxArpRingingNotes = 32;
    inline constexpr int maxArpEventsPerBlock = 64;

    class Arpeggiator final
    {
    public:
        Arpeggiator() noexcept;

        /** seed: the layer's own random numbers (D222: the same every play, no longer the clock's). */
        void prepare(double sampleRate, std::uint32_t seed = 0x4A2B9u) noexcept;
        /** Back to its first random numbers: a defined start (D222). */
        void reseed() noexcept;
        void panic() noexcept;
        void setSeedForTesting(uint64_t seed) noexcept;

        void setParameters(const ArpParametersV2& parameters) noexcept;
        void setTransportInfo(const EngineTransportInfo& transport) noexcept;

        /** A key, at `sampleOffset` in the block generateEventsForBlock makes next (CoolSynth's D416): no step plays it
            before that sample, and the first key on the arp's own clock (no host playing, nothing held, nothing latched
            playing) starts the clock there, so its first note sounds at once.
            audition (CoolSynth's D719): the note is a phrase's, not a key of the player's, and never latched. With Hold
            on the phrase plays in the line's place while the transport's auditionPlays says so, and the line then goes on
            from its first note; a key pressed under it takes over at once, and the rest of the phrase is not heard. */
        void onNoteOn(int noteNumber, float velocity, int sampleOffset = 0, bool audition = false) noexcept;
        void onNoteOff(int noteNumber) noexcept;
        void onAllNotesOff() noexcept;

        /** The line built again from the keys (CoolSynth 0.43.0, v3/ArpKeys.h): beginRebuild empties the held and
            latched notes and remembers where the walk is; rebuildHeld and rebuildLatched give them again, as a key
            and a latched press would, with no clock or walk restarted; endRebuild puts the walk at the same place
            of its cycle over the new notes (the step k of n is the step k * n' / n of n', whole cycles kept). The
            notes ringing end by their gates. */
        void beginRebuild() noexcept;
        void rebuildHeld(int noteNumber, float velocity, bool audition = false) noexcept;
        void rebuildLatched(int noteNumber, float velocity) noexcept;
        void endRebuild() noexcept;
        /** A latched line just given whole (a rebuild) starts as its first key would start it: the walk and, on the arp's
            own clock, the clock and the loops from their first step at the next block's start. With a host playing the
            steps stay on its beat. */
        void startLine() noexcept;

        [[nodiscard]] bool isEnabled() const noexcept { return currentParameters.enabled; }
        /** On, with Hold on and a latched line to play. */
        [[nodiscard]] bool holdsLine() const noexcept { return currentParameters.enabled && currentParameters.latch && latchedNoteCount > 0; }

        /** Hold on, and the steps play an audition's phrase in place of the line. */
        [[nodiscard]] bool playsPhrase() const noexcept { return currentParameters.latch && phraseLeads; }

        // Writes up to maxEvents events into outEvents (already sorted by sampleOffset)
        // and advances internal clock by blockSamples. Returns the number written.
        int generateEventsForBlock(int blockSamples,
                                   double currentSampleRate,
                                   EngineMidiEvent* outEvents,
                                   int maxEvents) noexcept;

        /** The arp as it plays, for the live record (CoolSynth's WP30, D504): read from its own state only, after a
            block. The steps picked since it last started (the walk's count), the walk's cycle in steps over the notes
            it plays now (0 with none), the Euclidean slot just played (-1 with a straight rhythm or none yet; with a host
            playing, the slot the block's end lies in), and its held or latched notes in the order played. */
        struct LiveView
        {
            int steps = 0;
            int cycle = 0;
            int euclidSlot = -1;
            int noteSlot = -1; // the note loop's slot of the same step, as euclidSlot is the trigger loop's
            int noteCount = 0;
            std::array<int, maxArpLatchedNotes> notes {};
            // the step lanes (CoolSynth 0.33.0): the step just played (-1 none yet) and the note each step last played
            // since the arp started (-1 none; a rest or a dropped step keeps the last); on a step with its own note
            // (0.35.0) the note the order gave it
            int stepSlot = -1;
            std::array<int, maxArpSteps> stepNotes = arpStepsAll(-1);
        };
        [[nodiscard]] LiveView liveView(int blockSamples, double sampleRate) const noexcept;

        /** The two loops as built from the settings last given (updateEuclideanCycle), for the screen: Euclid on or
            off, each loop's length and its hits. */
        struct Loops
        {
            bool on = false;
            int triggerLength = 1, noteLength = 1;
            std::array<bool, 16> trigger {}, note {};
        };
        [[nodiscard]] Loops loops() const noexcept { return { euclidOn(), triggerLength, noteLength, triggerCycle, noteCycle }; }

        // Test accessors
        [[nodiscard]] int getHeldNoteCountForTesting() const noexcept { return heldNoteCount; }
        [[nodiscard]] int getLatchedNoteCountForTesting() const noexcept { return latchedNoteCount; }
        [[nodiscard]] int getRingingNoteCountForTesting() const noexcept { return ringingNoteCount; }
        [[nodiscard]] int getWaitingHitCountForTesting() const noexcept { return waitingHitCount; }

        /** Hits a step chose that start in a later block (a swung step): up to 16 notes of a chord, for a few steps. */
        static constexpr int maxWaitingHits = maxArpHeldNotes * 4;

        /** The two loops at clock step k (CoolSynth 0.29.0): whether the trigger loop starts a note there and whether
            the note loop moves the walk on. Euclid off: both at every step. */
        [[nodiscard]] bool triggersAtStepForTesting(long long k) const noexcept { return triggersAt(k); }
        [[nodiscard]] bool movesAtStepForTesting(long long k) const noexcept { return movesAt(k); }

    private:
        struct HeldEntry
        {
            int noteNumber = -1;
            float velocity = 0.0f;
            uint64_t order = 0;
            int blockOffset = 0; // where in this block the key went down; 0 for a key from an earlier block (D416)
            bool player = true;    // a key of the player's
            bool audition = false; // a note of an audition's phrase (D719); both when the two hold the same note
        };

        struct RingingEntry
        {
            int noteNumber = -1;
            int samplesUntilGateOff = 0;
        };

        /** A hit that falls past the block it was chosen in (CoolSynth 0.10.2): it starts in the block it falls in, as a
            gate's end waits in ringingNotes, so the swing keeps time whatever the buffer size. */
        struct WaitingHit
        {
            int noteNumber = -1;
            float velocity = 0.0f;   // as the note-on carries it
            int samplesUntilOn = 0;  // from the next block's start
            int gateSamples = 0;     // from its note-on to its note-off
        };

        void addNoteToHeld(int noteNumber, float velocity, int blockOffset = 0, bool audition = false) noexcept;
        void removeNoteFromHeld(int noteNumber) noexcept;
        void addNoteToLatched(int noteNumber, float velocity, int blockOffset = 0) noexcept;
        /** After a block: every key's offset is from an earlier block now. */
        void clearBlockOffsets() noexcept;
        void clearHeld() noexcept;
        void clearLatched() noexcept;
        void copyHeldIntoLatched() noexcept;

        void emitNoteOffsForAllRinging(EngineMidiEvent* outEvents,
                                       int& outEventCount,
                                       int sampleOffset,
                                       int maxEvents) noexcept;
        void scheduleRingingNote(int noteNumber, int samplesUntilGateOff) noexcept;
        int popRingingForBlock(EngineMidiEvent* outEvents,
                               int& outEventCount,
                               int blockSamples,
                               int maxEvents) noexcept;
        /** The waiting hits due in this block: their note-ons, and their note-offs or their gates' ends waiting on. */
        void startWaitingHits(EngineMidiEvent* outEvents,
                              int& outEventCount,
                              int blockSamples,
                              int maxEvents) noexcept;

        /** The notes the steps play now, in no order: with Hold the phrase's while it leads, else the line; without Hold
            every note held. */
        int workingSet(std::array<HeldEntry, maxArpLatchedNotes>& notes) const noexcept;
        /** lowToHigh: each note once, low to high, whatever the pattern (a step's own note, 0.35.0). */
        int buildOrderedWorkingSet(std::array<HeldEntry, maxArpLatchedNotes>& ordered, bool lowToHigh = false) const noexcept;
        /** A step's own note (0.35.0): the held note `index` from the lowest (round again past the notes held), `octave`
            octaves up or down; -1 with nothing held or past 0..127. */
        int ownStepNote(int index, int octave, float& outVelocity, int& outKeyOffset) const noexcept;
        [[nodiscard]] bool isHeldByPlayer(int noteNumber) const noexcept;
        [[nodiscard]] bool playerHoldsAny() const noexcept;
        /** A key of the player's under an audition's phrase, with Hold on: the phrase's notes go. */
        void endPhrase() noexcept;
        void resetPatternWalkState() noexcept;
        /** The walk's cycle in steps over `notes` notes (liveView's cycle), 0 with none. */
        [[nodiscard]] int cycleOf(int notes) const noexcept;
        /** The note step `index` of the walk plays over `ordered`, for a pattern of a fixed order; -1 for the others. */
        [[nodiscard]] int noteAt(const std::array<HeldEntry, maxArpLatchedNotes>& ordered, int notes, int index) const noexcept;
        void updateEuclideanCycle() noexcept;
        [[nodiscard]] bool euclidOn() const noexcept;
        [[nodiscard]] bool triggersAt(long long k) const noexcept;
        [[nodiscard]] bool movesAt(long long k) const noexcept;
        bool emitStepNotes(const std::array<int, maxArpHeldNotes>& notes,
                           const std::array<float, maxArpHeldNotes>& velocities,
                           int noteCount,
                           int eventOffset,
                           int gateLengthSamples,
                           EngineMidiEvent* outEvents,
                           int& outEventCount,
                           int blockSamples,
                           int maxEvents) noexcept;

        // The note the walk is on, with its octave shift applied, or -1 if the working set is empty. It moves nothing
        // but the random draws a move left waiting (CoolSynth 0.29.0: the pitch is read at a trigger).
        int currentPatternNote(float& outVelocity, int& outKeyOffset) noexcept;
        // The note loop's pulse: the walk moves on one place in Pattern order (nothing held: it stays).
        void moveOn() noexcept;

        ArpParametersV2 currentParameters {};
        EngineTransportInfo currentTransport {};

        std::array<HeldEntry, maxArpHeldNotes> heldNotes {};
        int heldNoteCount = 0;
        uint64_t nextHeldOrder = 0;

        std::array<HeldEntry, maxArpLatchedNotes> latchedNotes {};
        int latchedNoteCount = 0;
        uint64_t nextLatchedOrder = 0;

        std::array<RingingEntry, maxArpRingingNotes> ringingNotes {};
        int ringingNoteCount = 0;

        std::array<WaitingHit, maxWaitingHits> waitingHits {};
        int waitingHitCount = 0;

        double preparedSampleRate = 48000.0;

        // Internal-rate clock state (samples until next step).
        float samplesUntilNextStep = 0.0f;
        bool internalClockArmed = false;

        // Host-sync state from previous block, used to detect transitions.
        bool previousHostIsPlaying = false;
        // The host stopped while the arp played: it stays quiet until a key is played (D211). With the host stopped
        // from the start, a key starts it at once, at the host's tempo.
        bool quietAfterHostStop = false;
        bool previousEnabled = false;
        // An audition's phrase plays (EngineTransportInfo::auditionPlays) and no key of the player's took over from it.
        bool phraseLeads = false;
        bool phraseOver = false; // one did: until the phrase ends

        // Pattern walker state.
        int randomWalkIndex = 0;
        int randomIndex = 0;      // Random: the note and octave last drawn
        int randomOctave = 0;
        int pendingDraws = 1;     // Random and Random Walk: the moves whose draws wait for the next trigger
        int melodicStepIndex = 0; // position within the melodic walk; restarts on a new chord
        // The walk as beginRebuild found it (0.43.0): its place, its draws and the line's size then.
        struct WalkKept
        {
            int melodicStepIndex = 0, randomWalkIndex = 0, randomIndex = 0, randomOctave = 0, pendingDraws = 1, notes = 0;
            int lastNote = -1; // the note of the step before, -1 with none or no fixed order
        } walkKept {};
        // The two loops (CoolSynth 0.29.0) and the clock's step: from the starting key on the arp's own clock, from the
        // song's start while a host plays.
        std::array<bool, 16> triggerCycle {};
        int triggerLength = 1;
        std::array<bool, 16> noteCycle {};
        int noteLength = 1;
        long long clockStep = 0;
        long long lastStep = -1;
        std::array<int, maxArpSteps> notesByStep = arpStepsAll(-1); // LiveView's stepNotes
        /** The step lanes' step at clock step k: k mod Steps. */
        [[nodiscard]] int stepSlotOf(long long k) const noexcept;
        juce::Random rng;
        std::int64_t seedValue = 0x4A2B9;
    };
}
