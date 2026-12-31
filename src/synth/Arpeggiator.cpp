#include "Arpeggiator.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

#include <juce_core/juce_core.h>

#include "EuclideanRhythm.h"

namespace coolsynth::synth
{
    namespace
    {
        constexpr float minGateFraction = 0.05f;
        constexpr float maxGateFraction = 0.95f;
        constexpr float maxSwingFraction = 0.75f;
        constexpr float ppqEpsilon = 1.0e-9f;

        int loopIndex(long long k, int offset, int length) noexcept
        {
            if (length <= 0)
                return 0;
            const long long index = (k - static_cast<long long>(offset)) % length;
            return static_cast<int>(index < 0 ? index + length : index);
        }

        bool usesDraws(coolsynth::parameters::ArpPatternChoice pattern) noexcept
        {
            return pattern == coolsynth::parameters::ArpPatternChoice::random
                || pattern == coolsynth::parameters::ArpPatternChoice::randomWalk;
        }

        bool usesPlayOrder(coolsynth::parameters::ArpPatternChoice pattern) noexcept
        {
            return pattern == coolsynth::parameters::ArpPatternChoice::asPlayed;
        }

        int convergeIndex(int stepIndex, int length) noexcept
        {
            if (length <= 1)
                return 0;

            const int pair = stepIndex / 2;
            const bool flip = (stepIndex & 1) != 0;
            return flip ? (length - 1 - pair) : pair;
        }

        int divergeIndex(int stepIndex, int length) noexcept
        {
            if (length <= 1)
                return 0;

            const int mid = length / 2;
            const int pair = stepIndex / 2;
            const bool flip = (stepIndex & 1) != 0;
            const int index = flip ? (mid - 1 - pair) : (mid + pair);
            return juce::jlimit(0, length - 1, index);
        }

        bool useHostSync(const EngineTransportInfo& info) noexcept
        {
            return info.hostHasTempo && info.hostHasPpq && info.hostBpm > 0.0;
        }

        void insertSortedEvent(EngineMidiEvent* outEvents,
                               int& outEventCount,
                               const EngineMidiEvent& event,
                               int maxEvents) noexcept
        {
            if (outEventCount >= maxEvents)
                return;

            int insertIndex = outEventCount;
            while (insertIndex > 0
                   && outEvents[insertIndex - 1].sampleOffset > event.sampleOffset)
            {
                outEvents[insertIndex] = outEvents[insertIndex - 1];
                --insertIndex;
            }
            outEvents[insertIndex] = event;
            ++outEventCount;
        }

        /** The place step `melodicStepIndex` of the walk is on (its octave and its note among `notesPerOctaveSweep`), for the
            patterns that walk in a fixed order: all but Random, Random Walk and Chord. */
        void walkPlace(coolsynth::parameters::ArpPatternChoice pattern, int melodicStepIndex, int notesPerOctaveSweep, int octaveRange,
                       int& octaveShift, int& linearIndex) noexcept
        {
            const int totalSweepLength = notesPerOctaveSweep * octaveRange;
            switch (pattern)
            {
                case coolsynth::parameters::ArpPatternChoice::up:
                {
                    const int stepIndex = melodicStepIndex % totalSweepLength;
                    octaveShift = stepIndex / notesPerOctaveSweep;
                    linearIndex = stepIndex % notesPerOctaveSweep;
                    break;
                }
                case coolsynth::parameters::ArpPatternChoice::down:
                {
                    const int stepIndex = melodicStepIndex % totalSweepLength;
                    octaveShift = (octaveRange - 1) - (stepIndex / notesPerOctaveSweep);
                    const int inOctaveIndex = stepIndex % notesPerOctaveSweep;
                    linearIndex = (notesPerOctaveSweep - 1) - inOctaveIndex;
                    break;
                }
                case coolsynth::parameters::ArpPatternChoice::upDown:
                {
                    // Length without endpoint repeats: 2 * total - 2 when total > 1,
                    // else 1.
                    const int reflectedLength = totalSweepLength > 1
                        ? (2 * totalSweepLength - 2)
                        : 1;
                    const int reflectIndex = melodicStepIndex % reflectedLength;
                    int sweepIndex = reflectIndex;
                    if (reflectIndex >= totalSweepLength)
                        sweepIndex = (2 * totalSweepLength - 2) - reflectIndex;

                    octaveShift = sweepIndex / notesPerOctaveSweep;
                    linearIndex = sweepIndex % notesPerOctaveSweep;
                    break;
                }
                case coolsynth::parameters::ArpPatternChoice::asPlayed:
                {
                    const int stepIndex = melodicStepIndex % totalSweepLength;
                    octaveShift = stepIndex / notesPerOctaveSweep;
                    linearIndex = stepIndex % notesPerOctaveSweep;
                    break;
                }
                case coolsynth::parameters::ArpPatternChoice::converge:
                {
                    const int stepIndex = melodicStepIndex % totalSweepLength;
                    const int sweepIndex = convergeIndex(stepIndex, totalSweepLength);
                    octaveShift = sweepIndex / notesPerOctaveSweep;
                    linearIndex = sweepIndex % notesPerOctaveSweep;
                    break;
                }
                case coolsynth::parameters::ArpPatternChoice::diverge:
                {
                    const int stepIndex = melodicStepIndex % totalSweepLength;
                    const int sweepIndex = divergeIndex(stepIndex, totalSweepLength);
                    octaveShift = sweepIndex / notesPerOctaveSweep;
                    linearIndex = sweepIndex % notesPerOctaveSweep;
                    break;
                }
                case coolsynth::parameters::ArpPatternChoice::inside:
                {
                    const int stepIndex = melodicStepIndex % totalSweepLength;
                    octaveShift = stepIndex / notesPerOctaveSweep;
                    linearIndex = convergeIndex(stepIndex % notesPerOctaveSweep,
                                                notesPerOctaveSweep);
                    break;
                }
                case coolsynth::parameters::ArpPatternChoice::outside:
                {
                    const int stepIndex = melodicStepIndex % totalSweepLength;
                    octaveShift = stepIndex / notesPerOctaveSweep;
                    linearIndex = (notesPerOctaveSweep - 1)
                        - convergeIndex(stepIndex % notesPerOctaveSweep,
                                        notesPerOctaveSweep);
                    break;
                }
                case coolsynth::parameters::ArpPatternChoice::downUp:
                case coolsynth::parameters::ArpPatternChoice::upThenDown:
                case coolsynth::parameters::ArpPatternChoice::downThenUp:
                case coolsynth::parameters::ArpPatternChoice::thumbUp:
                case coolsynth::parameters::ArpPatternChoice::thumbDown:
                case coolsynth::parameters::ArpPatternChoice::pinkyUp:
                case coolsynth::parameters::ArpPatternChoice::pinkyDown:
                case coolsynth::parameters::ArpPatternChoice::divergeUp:
                {
                    // CoolSynth 0.35.0 (D672): over the whole sweep, as Converge and Diverge
                    const int sweepIndex = coolsynth::parameters::arpOrderIndex(pattern, melodicStepIndex, totalSweepLength);
                    octaveShift = sweepIndex / notesPerOctaveSweep;
                    linearIndex = sweepIndex % notesPerOctaveSweep;
                    break;
                }
                default:
                    break;
            }
        }
    }

    Arpeggiator::Arpeggiator() noexcept = default;

    void Arpeggiator::prepare(double sampleRate, std::uint32_t seed) noexcept
    {
        preparedSampleRate = juce::jmax(1.0, sampleRate);
        seedValue = static_cast<int64_t>(seed);
        rng.setSeed(seedValue);
        panic();
    }

    void Arpeggiator::reseed() noexcept
    {
        // At a defined start the random choices begin again, so a song plays its arp the same each time (D222).
        rng.setSeed(seedValue);
        resetPatternWalkState();
    }

    void Arpeggiator::panic() noexcept
    {
        heldNoteCount = 0;
        nextHeldOrder = 0;
        latchedNoteCount = 0;
        nextLatchedOrder = 0;
        ringingNoteCount = 0;
        waitingHitCount = 0;
        samplesUntilNextStep = 0.0f;
        internalClockArmed = false;
        randomWalkIndex = 0;
        randomIndex = 0;
        randomOctave = 0;
        pendingDraws = 1;
        melodicStepIndex = 0;
        clockStep = 0;
        lastStep = -1;
        notesByStep = arpStepsAll(-1);
        updateEuclideanCycle();
        previousHostIsPlaying = false;
        quietAfterHostStop = false;
        previousEnabled = false;
        phraseLeads = phraseOver = false;
    }

    void Arpeggiator::setSeedForTesting(uint64_t seed) noexcept
    {
        rng.setSeed(static_cast<int64_t>(seed));
        resetPatternWalkState();
    }

    void Arpeggiator::setParameters(const ArpParametersV2& parameters) noexcept
    {
        const bool wasLatch = currentParameters.latch;
        const bool nowLatch = parameters.latch;
        const auto previousPattern = currentParameters.pattern;
        const bool loopsChange = currentParameters.euclideanPulses != parameters.euclideanPulses
            || currentParameters.euclideanSteps != parameters.euclideanSteps
            || currentParameters.notePulses != parameters.notePulses
            || currentParameters.noteSteps != parameters.noteSteps;

        if (! wasLatch && nowLatch)
            copyHeldIntoLatched();
        else if (wasLatch && ! nowLatch)
            clearLatched();

        currentParameters = parameters;

        if (previousPattern != currentParameters.pattern)
        {
            resetPatternWalkState();
            melodicStepIndex = 0;
        }

        if (loopsChange)
            updateEuclideanCycle();
    }

    void Arpeggiator::setTransportInfo(const EngineTransportInfo& transport) noexcept
    {
        currentTransport = transport;
        phraseOver = phraseOver && transport.auditionPlays;
        const bool led = std::exchange(phraseLeads, transport.auditionPlays && ! phraseOver);
        if (led && ! phraseLeads && currentParameters.latch)
        {
            // the phrase is over: the line goes on from its first note, on the clock as it runs
            melodicStepIndex = 0;
            resetPatternWalkState();
        }
    }

    void Arpeggiator::endPhrase() noexcept
    {
        phraseLeads = false;
        phraseOver = true;
        int kept = 0;
        for (int i = 0; i < heldNoteCount; ++i)
        {
            auto entry = heldNotes[static_cast<size_t>(i)];
            entry.audition = false;
            if (entry.player)
                heldNotes[static_cast<size_t>(kept++)] = entry;
        }
        heldNoteCount = kept;
    }

    void Arpeggiator::onNoteOn(int noteNumber, float velocity, int sampleOffset, bool audition) noexcept
    {
        const bool clampedNote = noteNumber >= 0 && noteNumber <= 127;
        if (! clampedNote)
            return;
        if (audition && currentParameters.latch && ! phraseLeads)
            return;
        if (! audition)
        {
            quietAfterHostStop = false; // a key played while the host is stopped runs the arp at the host's tempo
            if (currentParameters.latch && phraseLeads)
                endPhrase();
        }
        const int offset = juce::jmax(0, sampleOffset);

        // The first key on the arp's own clock starts the clock at its sample, as a hardware arp's key sync does
        // (CoolSynth's D416): nothing held and no latched line playing, no host playing. With a host playing the steps
        // stay on its beat; a latched line keeps its running clock.
        const bool hostPlays = useHostSync(currentTransport) && currentTransport.hostIsPlaying;
        const bool latchedPlaying = currentParameters.latch && latchedNoteCount > 0;
        if (! hostPlays && heldNoteCount == 0 && ! latchedPlaying)
        {
            samplesUntilNextStep = static_cast<float>(offset);
            internalClockArmed = true;
            // The loops start at their first step with the key (CoolSynth 0.23.0): their count ran on through the
            // silence before, so a phrase began wherever the count had got to.
            clockStep = 0;
            notesByStep = arpStepsAll(-1);
        }

        if (currentParameters.latch && ! audition && ! playerHoldsAny())
            clearLatched();

        // A key that is down cannot be pressed again: a second note-on for it is the same press, not a new step.
        const bool newPress = ! audition && ! isHeldByPlayer(noteNumber);
        addNoteToHeld(noteNumber, velocity, offset, audition);

        if (currentParameters.latch && newPress)
            addNoteToLatched(noteNumber, velocity, offset);
    }

    void Arpeggiator::clearBlockOffsets() noexcept
    {
        for (int i = 0; i < heldNoteCount; ++i)
            heldNotes[static_cast<size_t>(i)].blockOffset = 0;
        for (int i = 0; i < latchedNoteCount; ++i)
            latchedNotes[static_cast<size_t>(i)].blockOffset = 0;
    }

    bool Arpeggiator::isHeldByPlayer(int noteNumber) const noexcept
    {
        for (int i = 0; i < heldNoteCount; ++i)
            if (const auto& entry = heldNotes[static_cast<size_t>(i)]; entry.player && entry.noteNumber == noteNumber)
                return true;
        return false;
    }

    bool Arpeggiator::playerHoldsAny() const noexcept
    {
        for (int i = 0; i < heldNoteCount; ++i)
            if (heldNotes[static_cast<size_t>(i)].player)
                return true;
        return false;
    }

    void Arpeggiator::onNoteOff(int noteNumber) noexcept
    {
        removeNoteFromHeld(noteNumber);
    }

    void Arpeggiator::onAllNotesOff() noexcept
    {
        // Soft reset: release held set, but preserve latched memory. A hit still waiting to start does not start.
        clearHeld();
        waitingHitCount = 0;
    }

    int Arpeggiator::generateEventsForBlock(int blockSamples,
                                            double currentSampleRate,
                                            EngineMidiEvent* outEvents,
                                            int maxEvents) noexcept
    {
        if (outEvents == nullptr || maxEvents <= 0 || blockSamples <= 0)
            return 0;

        if (currentSampleRate > 0.0)
            preparedSampleRate = currentSampleRate;
        // The keys' offsets are this block's (D416): after it, every key is from an earlier block.
        struct OffsetsEndWithTheBlock
        {
            Arpeggiator& arp;
            ~OffsetsEndWithTheBlock() { arp.clearBlockOffsets(); }
        } const offsetsEnd { *this };

        int outEventCount = 0;

        const bool nowEnabled = currentParameters.enabled;
        const bool enabledTransitionedOn = ! previousEnabled && nowEnabled;
        const bool enabledTransitionedOff = previousEnabled && ! nowEnabled;

        if (enabledTransitionedOff)
        {
            emitNoteOffsForAllRinging(outEvents, outEventCount, 0, maxEvents);
            waitingHitCount = 0; // a hit not yet started never starts
            // Physical note-offs stop reaching the arp while it is disabled, so forget
            // the held keys now; otherwise they would replay as ghost notes on re-enable.
            clearHeld();
            samplesUntilNextStep = 0.0f;
            internalClockArmed = false;
        }
        else if (enabledTransitionedOn)
        {
            resetPatternWalkState();
            melodicStepIndex = 0;
            clockStep = 0;
            notesByStep = arpStepsAll(-1);
        }

        previousEnabled = nowEnabled;

        // Always advance pending gate-offs even if arp is now disabled, so
        // any straggler events get flushed in this block.
        if (! nowEnabled)
        {
            popRingingForBlock(outEvents, outEventCount, blockSamples, maxEvents);
            previousHostIsPlaying = false;
            return outEventCount;
        }

        // A host with a tempo and a position: while it plays the steps sit on its grid; while it is stopped the arp
        // runs from the keys at its tempo, as in the app (D211: a DAW that is not playing left arp sounds silent).
        const bool hostClock = useHostSync(currentTransport);
        const bool hostSync = hostClock && currentTransport.hostIsPlaying;
        const bool hostTransportTransitionedOff =
            hostClock && previousHostIsPlaying && ! currentTransport.hostIsPlaying;

        if (hostTransportTransitionedOff)
        {
            emitNoteOffsForAllRinging(outEvents, outEventCount, 0, maxEvents);
            waitingHitCount = 0;
            quietAfterHostStop = true; // the host's stop stops the arp; a key starts it again
            internalClockArmed = false;
        }
        if (hostSync)
            quietAfterHostStop = false;

        previousHostIsPlaying = hostClock ? currentTransport.hostIsPlaying : false;

        // Always drain pending gate-offs for the block first, then start the hits that waited for this block.
        popRingingForBlock(outEvents, outEventCount, blockSamples, maxEvents);
        startWaitingHits(outEvents, outEventCount, blockSamples, maxEvents);

        if (hostClock && ! hostSync && quietAfterHostStop && ! phraseLeads)
        {
            internalClockArmed = false; // also after a phrase that ran it: the key that ends the quiet starts it
            return outEventCount;
        }

        // A step of Div in beats, num / den (CoolSynth 0.29.0); a division of one beat's 1/den is today's x / den exactly.
        const auto beats = coolsynth::parameters::arpStepBeats(currentParameters.rate);

        const double bpm = hostClock ? currentTransport.hostBpm : juce::jlimit(20.0, 400.0, static_cast<double>(currentParameters.internalTempoBpm));
        if (bpm <= 0.0)
            return outEventCount;

        const float stepLengthSamples = static_cast<float>(
            preparedSampleRate * 60.0 / bpm * static_cast<double>(beats.num) / static_cast<double>(beats.den));

        if (stepLengthSamples < 1.0f)
            return outEventCount;

        const float gateFraction = juce::jlimit(minGateFraction,
                                                maxGateFraction,
                                                currentParameters.gateLength);
        const float swingAmount = juce::jlimit(0.0f,
                                               maxSwingFraction,
                                               currentParameters.swingAmount);
        const float chance = juce::jlimit(0.0f, 1.0f, currentParameters.chance);
        const int gateLengthSamples = juce::jmax(1, static_cast<int>(stepLengthSamples * gateFraction));

        // Compute when the first step fires inside this block.
        float firstStepOffset = 0.0f;
        long long hostStepIndex = 0;

        if (hostSync)
        {
            const double stepLengthPpq = static_cast<double>(beats.num) / static_cast<double>(beats.den);
            const double ppqAtStart = currentTransport.hostPpqAtBlockStart;
            const double rawIndex = ppqAtStart / stepLengthPpq;
            double nextStepIndex = std::floor(rawIndex);
            if (rawIndex - nextStepIndex > ppqEpsilon)
                nextStepIndex = std::floor(rawIndex) + 1.0;

            const double nextStepPpq = nextStepIndex * stepLengthPpq;
            const double samplesPerPpq = preparedSampleRate * 60.0 / bpm;
            const double offset = (nextStepPpq - ppqAtStart) * samplesPerPpq;
            firstStepOffset = static_cast<float>(juce::jmax(0.0, offset));
            // the loops count from the song's start while a host plays (CoolSynth 0.29.0; before, from each bar)
            hostStepIndex = std::max(0LL, static_cast<long long>(nextStepIndex));
            // Refresh internal clock so that if host sync drops out next block,
            // the internal clock continues smoothly.
            samplesUntilNextStep = firstStepOffset;
            internalClockArmed = true;
        }
        else
        {
            if (! internalClockArmed)
            {
                samplesUntilNextStep = 0.0f;
                internalClockArmed = true;
            }
            firstStepOffset = samplesUntilNextStep;
        }

        float stepOffset = firstStepOffset;

        while (stepOffset < static_cast<float>(blockSamples) && outEventCount < maxEvents)
        {
            // The clock's step k: from the song's start while a host plays, else from the key that started the arp.
            const long long k = hostSync ? hostStepIndex++ : clockStep++;
            lastStep = k;
            // the step lanes (CoolSynth 0.33.0): a step sounds only where the trigger loop and its mark both allow it
            const int slot = stepSlotOf(k);
            const bool triggers = triggersAt(k) && currentParameters.stepOn[static_cast<size_t>(slot)];
            const bool moves = movesAt(k);

            if (triggers)
            {
                // Swing delays every other clock step, the first after a start on time (CoolSynth 0.29.0; before, every
                // other note the walk picked, the same with Euclid off).
                const bool swingThisStep = (k & 1) != 0;
                const float swingDelaySamples = swingThisStep
                    ? (swingAmount * (stepLengthSamples * 0.5f))
                    : 0.0f;
                // A swung step can start past the block's end: it then waits for the block it falls in (emitStepNotes).
                const int eventOffset = juce::jmax(0, static_cast<int>(stepOffset + swingDelaySamples));

                std::array<int, maxArpHeldNotes> stepNotes {};
                std::array<float, maxArpHeldNotes> stepVelocities {};
                int noteCount = 0;
                int keyOffset = 0; // never before its key (D416); a chord sounds once its latest key is down

                if (currentParameters.pattern == coolsynth::parameters::ArpPatternChoice::chord)
                {
                    std::array<HeldEntry, maxArpLatchedNotes> ordered {};
                    const int workingSetSize = buildOrderedWorkingSet(ordered);
                    const int octaveRange = juce::jlimit(1, 3, currentParameters.octaveRange);
                    const int octaveShift = melodicStepIndex % octaveRange;
                    for (int index = 0; index < workingSetSize; ++index)
                    {
                        const auto& entry = ordered[static_cast<size_t>(index)];
                        const int shiftedNote = entry.noteNumber + (12 * octaveShift);
                        if (shiftedNote < 0 || shiftedNote > 127)
                            continue;
                        keyOffset = juce::jmax(keyOffset, entry.blockOffset);
                        stepNotes[static_cast<size_t>(noteCount)] = shiftedNote;
                        stepVelocities[static_cast<size_t>(noteCount)] = entry.velocity;
                        ++noteCount;
                    }
                }
                else
                {
                    float velocity = 0.0f;
                    const int note = currentPatternNote(velocity, keyOffset);
                    if (note >= 0)
                    {
                        stepNotes[0] = note;
                        stepVelocities[0] = velocity;
                        noteCount = 1;
                    }
                }

                // A step's own note (CoolSynth 0.35.0, D672) plays in place of the order's, alone; the order's note stays
                // the step lanes' record, so the lane can show it under the edit.
                const int orderNote = noteCount > 0 ? stepNotes[0] : -1;
                if (const int own = currentParameters.stepNote[static_cast<size_t>(slot)]; own >= 0)
                {
                    float velocity = 0.0f;
                    int ownOffset = 0;
                    const int note = ownStepNote(own, currentParameters.stepOctave[static_cast<size_t>(slot)], velocity, ownOffset);
                    noteCount = 0;
                    if (note >= 0)
                    {
                        stepNotes[0] = note;
                        stepVelocities[0] = velocity;
                        noteCount = 1;
                        keyOffset = ownOffset;
                    }
                }

                // The step's velocity scales the keys' (never to 0, a note-off's), its length the gate (CoolSynth 0.33.0).
                const float stepVelocity = juce::jlimit(1.0f / 127.0f, 1.0f, currentParameters.stepVelocity[static_cast<size_t>(slot)]);
                if (stepVelocity < 1.0f)
                    for (int n = 0; n < noteCount; ++n)
                        stepVelocities[static_cast<size_t>(n)] = juce::jmax(1.0f / 127.0f, stepVelocities[static_cast<size_t>(n)] * stepVelocity);
                const float stepLength = juce::jlimit(0.01f, 1.0f, currentParameters.stepLength[static_cast<size_t>(slot)]);
                const int stepGateSamples = stepLength >= 1.0f ? gateLengthSamples
                                                               : juce::jmax(1, static_cast<int>(stepLengthSamples * gateFraction * stepLength));
                // The note is read, then Chance is drawn: a step Chance drops still lets the note loop move on.
                if (noteCount > 0 && (chance >= 1.0f || rng.nextFloat() < chance))
                {
                    emitStepNotes(stepNotes, stepVelocities, noteCount, juce::jmax(eventOffset, keyOffset), stepGateSamples,
                                  outEvents, outEventCount, blockSamples, maxEvents);
                    notesByStep[static_cast<size_t>(slot)] = orderNote; // the order's: stepNotes[0] on a step left to the order
                }
            }

            // Then the note loop: play the current note, then move on.
            if (moves)
                moveOn();

            stepOffset += stepLengthSamples;
        }

        // Carry remaining step countdown into next block.
        samplesUntilNextStep = stepOffset - static_cast<float>(blockSamples);
        if (samplesUntilNextStep < 0.0f)
            samplesUntilNextStep = 0.0f;

        return outEventCount;
    }

    void Arpeggiator::addNoteToHeld(int noteNumber, float velocity, int blockOffset, bool audition) noexcept
    {
        for (int i = 0; i < heldNoteCount; ++i)
        {
            if (heldNotes[static_cast<size_t>(i)].noteNumber == noteNumber)
            {
                (audition ? heldNotes[static_cast<size_t>(i)].audition : heldNotes[static_cast<size_t>(i)].player) = true;
                heldNotes[static_cast<size_t>(i)].velocity = velocity;
                heldNotes[static_cast<size_t>(i)].order = ++nextHeldOrder;
                heldNotes[static_cast<size_t>(i)].blockOffset = blockOffset;
                resetPatternWalkState();
                return;
            }
        }

        if (heldNoteCount >= maxArpHeldNotes)
        {
            // Drop oldest entry to make room.
            for (int i = 0; i < heldNoteCount - 1; ++i)
                heldNotes[static_cast<size_t>(i)] = heldNotes[static_cast<size_t>(i + 1)];
            --heldNoteCount;
        }

        // A chord played from an empty held set restarts the melodic walk.
        if (heldNoteCount == 0)
            melodicStepIndex = 0;

        heldNotes[static_cast<size_t>(heldNoteCount)] =
            HeldEntry { noteNumber, velocity, ++nextHeldOrder, blockOffset, ! audition, audition };
        ++heldNoteCount;
        resetPatternWalkState();
    }

    void Arpeggiator::removeNoteFromHeld(int noteNumber) noexcept
    {
        int writeIndex = 0;
        for (int i = 0; i < heldNoteCount; ++i)
        {
            if (heldNotes[static_cast<size_t>(i)].noteNumber == noteNumber)
                continue;
            heldNotes[static_cast<size_t>(writeIndex++)] = heldNotes[static_cast<size_t>(i)];
        }
        if (writeIndex != heldNoteCount)
            resetPatternWalkState();
        heldNoteCount = writeIndex;
    }

    void Arpeggiator::addNoteToLatched(int noteNumber, float velocity, int blockOffset) noexcept
    {
        // Every press is a step of the line, a key pressed again too (CoolSynth's D373).
        if (latchedNoteCount >= maxArpLatchedNotes)
        {
            for (int i = 0; i < latchedNoteCount - 1; ++i)
                latchedNotes[static_cast<size_t>(i)] = latchedNotes[static_cast<size_t>(i + 1)];
            --latchedNoteCount;
        }

        latchedNotes[static_cast<size_t>(latchedNoteCount)] =
            HeldEntry { noteNumber, velocity, ++nextLatchedOrder, blockOffset };
        ++latchedNoteCount;
        resetPatternWalkState();
    }

    void Arpeggiator::clearHeld() noexcept
    {
        if (heldNoteCount > 0)
            resetPatternWalkState();
        heldNoteCount = 0;
        nextHeldOrder = 0;
    }

    void Arpeggiator::clearLatched() noexcept
    {
        if (latchedNoteCount > 0)
            resetPatternWalkState();
        latchedNoteCount = 0;
        nextLatchedOrder = 0;
    }

    void Arpeggiator::copyHeldIntoLatched() noexcept
    {
        clearLatched();
        for (int i = 0; i < heldNoteCount; ++i)
            if (const auto& entry = heldNotes[static_cast<size_t>(i)]; entry.player)
                addNoteToLatched(entry.noteNumber, entry.velocity, entry.blockOffset);
    }

    void Arpeggiator::emitNoteOffsForAllRinging(EngineMidiEvent* outEvents,
                                                int& outEventCount,
                                                int sampleOffset,
                                                int maxEvents) noexcept
    {
        int writeIndex = 0;
        for (int i = 0; i < ringingNoteCount; ++i)
        {
            if (outEventCount >= maxEvents)
            {
                // Cannot emit more events this block; save the rest for next time.
                ringingNotes[static_cast<size_t>(writeIndex++)] = ringingNotes[static_cast<size_t>(i)];
                continue;
            }

            EngineMidiEvent noteOff {};
            noteOff.type = EngineMidiEventType::noteOff;
            noteOff.sampleOffset = sampleOffset;
            noteOff.noteNumber = static_cast<uint8_t>(
                ringingNotes[static_cast<size_t>(i)].noteNumber);
            noteOff.fromArp = true;
            insertSortedEvent(outEvents, outEventCount, noteOff, maxEvents);
        }
        ringingNoteCount = writeIndex;
    }

    void Arpeggiator::scheduleRingingNote(int noteNumber, int samplesUntilGateOff) noexcept
    {
        if (ringingNoteCount >= maxArpRingingNotes)
        {
            // Drop oldest entry (FIFO).
            for (int i = 0; i < ringingNoteCount - 1; ++i)
                ringingNotes[static_cast<size_t>(i)] = ringingNotes[static_cast<size_t>(i + 1)];
            --ringingNoteCount;
        }

        ringingNotes[static_cast<size_t>(ringingNoteCount)] =
            RingingEntry { noteNumber, juce::jmax(0, samplesUntilGateOff) };
        ++ringingNoteCount;
    }

    int Arpeggiator::popRingingForBlock(EngineMidiEvent* outEvents,
                                        int& outEventCount,
                                        int blockSamples,
                                        int maxEvents) noexcept
    {
        int emittedCount = 0;
        int writeIndex = 0;
        for (int i = 0; i < ringingNoteCount; ++i)
        {
            auto& entry = ringingNotes[static_cast<size_t>(i)];
            if (entry.samplesUntilGateOff < blockSamples && outEventCount < maxEvents)
            {
                EngineMidiEvent noteOff {};
                noteOff.type = EngineMidiEventType::noteOff;
                noteOff.sampleOffset = juce::jmax(0, entry.samplesUntilGateOff);
                noteOff.noteNumber = static_cast<uint8_t>(entry.noteNumber);
                noteOff.fromArp = true;
                insertSortedEvent(outEvents, outEventCount, noteOff, maxEvents);
                ++emittedCount;
            }
            else
            {
                entry.samplesUntilGateOff = juce::jmax(0, entry.samplesUntilGateOff - blockSamples);
                ringingNotes[static_cast<size_t>(writeIndex++)] = entry;
            }
        }
        ringingNoteCount = writeIndex;
        return emittedCount;
    }

    void Arpeggiator::startWaitingHits(EngineMidiEvent* outEvents,
                                       int& outEventCount,
                                       int blockSamples,
                                       int maxEvents) noexcept
    {
        // In the order the steps chose them, each on its own sample; one that does not fit the block's events waits on,
        // at the block's start.
        int writeIndex = 0;
        for (int i = 0; i < waitingHitCount; ++i)
        {
            auto hit = waitingHits[static_cast<size_t>(i)];
            if (hit.samplesUntilOn < blockSamples && outEventCount + 2 <= maxEvents)
            {
                EngineMidiEvent noteOn {};
                noteOn.type = EngineMidiEventType::noteOn;
                noteOn.sampleOffset = hit.samplesUntilOn;
                noteOn.noteNumber = static_cast<uint8_t>(hit.noteNumber);
                noteOn.value = hit.velocity;
                noteOn.fromArp = true;
                insertSortedEvent(outEvents, outEventCount, noteOn, maxEvents);

                const int gateOff = hit.samplesUntilOn + hit.gateSamples;
                if (gateOff < blockSamples)
                {
                    EngineMidiEvent noteOff {};
                    noteOff.type = EngineMidiEventType::noteOff;
                    noteOff.sampleOffset = gateOff;
                    noteOff.noteNumber = static_cast<uint8_t>(hit.noteNumber);
                    noteOff.fromArp = true;
                    insertSortedEvent(outEvents, outEventCount, noteOff, maxEvents);
                }
                else
                    scheduleRingingNote(hit.noteNumber, gateOff - blockSamples);
                continue;
            }
            hit.samplesUntilOn = juce::jmax(0, hit.samplesUntilOn - blockSamples);
            waitingHits[static_cast<size_t>(writeIndex++)] = hit;
        }
        waitingHitCount = writeIndex;
    }

    int Arpeggiator::ownStepNote(int index, int octave, float& outVelocity, int& outKeyOffset) const noexcept
    {
        std::array<HeldEntry, maxArpLatchedNotes> ordered {};
        const int n = buildOrderedWorkingSet(ordered, true);
        if (n <= 0 || index < 0)
            return -1;
        const auto& entry = ordered[static_cast<size_t>(index % n)];
        const int note = entry.noteNumber + 12 * juce::jlimit(-2, 2, octave);
        if (note < 0 || note > 127)
            return -1;
        outVelocity = entry.velocity;
        outKeyOffset = entry.blockOffset;
        return note;
    }

    int Arpeggiator::workingSet(std::array<HeldEntry, maxArpLatchedNotes>& notes) const noexcept
    {
        const bool phrase = playsPhrase();
        if (currentParameters.latch && ! phrase && latchedNoteCount > 0)
        {
            std::copy_n(latchedNotes.begin(), latchedNoteCount, notes.begin());
            return latchedNoteCount;
        }
        int count = 0;
        for (int i = 0; i < heldNoteCount; ++i)
            if (const auto& entry = heldNotes[static_cast<size_t>(i)]; ! currentParameters.latch || (phrase ? entry.audition : entry.player))
                notes[static_cast<size_t>(count++)] = entry;
        return count;
    }

    int Arpeggiator::buildOrderedWorkingSet(std::array<HeldEntry, maxArpLatchedNotes>& ordered, bool lowToHigh) const noexcept
    {
        int workingSetSize = workingSet(ordered);
        if (workingSetSize <= 0)
            return 0;

        // The line as pressed, every press of it.
        std::sort(ordered.data(),
                  ordered.data() + workingSetSize,
                  [](const HeldEntry& a, const HeldEntry& b) noexcept
                  {
                      return a.order < b.order;
                  });

        if (lowToHigh || ! usesPlayOrder(currentParameters.pattern))
        {
            // The other patterns play each note once, with its last press's velocity: of a long latched line the 16
            // pressed last, which is what the step arrays and a chord hold.
            std::array<HeldEntry, maxArpHeldNotes> once {};
            int count = 0;
            for (int i = workingSetSize - 1; i >= 0 && count < maxArpHeldNotes; --i)
            {
                const auto& entry = ordered[static_cast<size_t>(i)];
                bool seen = false;
                for (int k = 0; k < count && ! seen; ++k)
                    seen = once[static_cast<size_t>(k)].noteNumber == entry.noteNumber;
                if (! seen)
                    once[static_cast<size_t>(count++)] = entry;
            }
            for (int k = 0; k < count; ++k)
                ordered[static_cast<size_t>(k)] = once[static_cast<size_t>(k)];
            workingSetSize = count;

            std::sort(ordered.data(),
                      ordered.data() + workingSetSize,
                      [](const HeldEntry& a, const HeldEntry& b) noexcept
                      {
                          return a.noteNumber < b.noteNumber;
                      });
        }

        return workingSetSize;
    }

    Arpeggiator::LiveView Arpeggiator::liveView(int blockSamples, double sampleRate) const noexcept
    {
        LiveView view;
        view.steps = melodicStepIndex;
        view.stepNotes = notesByStep;
        if (lastStep >= 0)
            view.stepSlot = stepSlotOf(lastStep);

        // The notes as played: the latched line while latch holds one, else the keys held.
        std::array<HeldEntry, maxArpLatchedNotes> asPlayed {};
        const int size = workingSet(asPlayed);
        std::sort(asPlayed.data(), asPlayed.data() + size, [](const HeldEntry& a, const HeldEntry& b) noexcept { return a.order < b.order; });
        view.noteCount = size;
        for (int i = 0; i < size; ++i)
            view.notes[static_cast<size_t>(i)] = asPlayed[static_cast<size_t>(i)].noteNumber;

        // The walk's cycle, as the pattern walks melodicStepIndex (pickNextPatternNote).
        std::array<HeldEntry, maxArpLatchedNotes> ordered {};
        view.cycle = cycleOf(buildOrderedWorkingSet(ordered));

        // Each loop's slot of the step just played.
        if (euclidOn())
        {
            long long step = lastStep;
            if (useHostSync(currentTransport) && currentTransport.hostIsPlaying)
            {
                const double beats = currentTransport.hostPpqAtBlockStart
                    + static_cast<double>(blockSamples) / juce::jmax(1.0, sampleRate) * currentTransport.hostBpm / 60.0;
                const auto stepBeats = coolsynth::parameters::arpStepBeats(currentParameters.rate);
                step = static_cast<long long>(std::floor(beats * stepBeats.den / stepBeats.num - 1.0e-9));
            }
            if (step >= 0 || (useHostSync(currentTransport) && currentTransport.hostIsPlaying))
            {
                const int offset = juce::jlimit(-8, 8, currentParameters.offset); // as the loops play (triggersAt, movesAt)
                view.euclidSlot = loopIndex(step, offset, triggerLength);
                view.noteSlot = loopIndex(step, offset, noteLength);
            }
        }
        return view;
    }

    int Arpeggiator::cycleOf(int notes) const noexcept
    {
        if (notes <= 0)
            return 0;
        const int octaves = juce::jlimit(1, 3, currentParameters.octaveRange);
        const int total = notes * octaves;
        using Pattern = coolsynth::parameters::ArpPatternChoice;
        switch (currentParameters.pattern)
        {
            case Pattern::upDown:     return total > 1 ? 2 * total - 2 : 1;
            case Pattern::chord:      return octaves;
            case Pattern::random:     return 1;
            case Pattern::randomWalk: return juce::jmax(1, total - 1);
            default:                  return coolsynth::parameters::isArpOrder0350(currentParameters.pattern)
                                                 ? coolsynth::parameters::arpOrderCycle(currentParameters.pattern, total) : total;
        }
    }

    int Arpeggiator::noteAt(const std::array<HeldEntry, maxArpLatchedNotes>& ordered, int notes, int index) const noexcept
    {
        using Pattern = coolsynth::parameters::ArpPatternChoice;
        const auto pattern = currentParameters.pattern;
        if (notes <= 0 || index < 0 || pattern == Pattern::random || pattern == Pattern::randomWalk || pattern == Pattern::chord)
            return -1;
        int octaveShift = 0, linearIndex = 0;
        walkPlace(pattern, index, notes, juce::jlimit(1, 3, currentParameters.octaveRange), octaveShift, linearIndex);
        return ordered[static_cast<size_t>(juce::jlimit(0, notes - 1, linearIndex))].noteNumber + 12 * octaveShift;
    }

    void Arpeggiator::beginRebuild() noexcept
    {
        std::array<HeldEntry, maxArpLatchedNotes> ordered {};
        const int notes = buildOrderedWorkingSet(ordered);
        walkKept = { melodicStepIndex, randomWalkIndex, randomIndex, randomOctave, pendingDraws, notes,
                     melodicStepIndex > 0 ? noteAt(ordered, notes, melodicStepIndex - 1) : -1 };
        heldNoteCount = 0;
        nextHeldOrder = 0;
        latchedNoteCount = 0;
        nextLatchedOrder = 0;
    }

    void Arpeggiator::rebuildHeld(int noteNumber, float velocity, bool audition) noexcept
    {
        if (audition && currentParameters.latch && ! phraseLeads)
            return; // as onNoteOn
        if (noteNumber >= 0 && noteNumber <= 127)
            addNoteToHeld(noteNumber, juce::jlimit(0.0f, 1.0f, velocity), 0, audition);
    }

    void Arpeggiator::rebuildLatched(int noteNumber, float velocity) noexcept
    {
        if (noteNumber >= 0 && noteNumber <= 127)
            addNoteToLatched(noteNumber, juce::jlimit(0.0f, 1.0f, velocity));
    }

    void Arpeggiator::endRebuild() noexcept
    {
        // The walk goes on from where it is (the adds above restarted nothing that stays). The step just played, k of a
        // cycle of n steps, is placed at the same share of the new cycle, k * n' / n rounded down; where the new notes
        // have that step's note, at its step nearest that place (Up after E goes on to G, Down after G to E, whatever
        // notes came or went), and the next step follows it. Whole cycles done are kept.
        std::array<HeldEntry, maxArpLatchedNotes> ordered {};
        const int notes = buildOrderedWorkingSet(ordered);
        melodicStepIndex = walkKept.melodicStepIndex;
        randomWalkIndex = walkKept.randomWalkIndex;
        randomIndex = walkKept.randomIndex;
        randomOctave = walkKept.randomOctave;
        pendingDraws = walkKept.pendingDraws;
        const int before = cycleOf(walkKept.notes), after = cycleOf(notes);
        if (before > 0 && after > 0 && melodicStepIndex > 0
            && currentParameters.pattern != coolsynth::parameters::ArpPatternChoice::chord)
        {
            const long long played = melodicStepIndex - 1;
            const int share = static_cast<int>(played % before * after / before);
            int place = share;
            if (walkKept.lastNote >= 0)
            {
                int nearest = after;
                for (int q = 0; q < after; ++q)
                    if (noteAt(ordered, notes, q) == walkKept.lastNote)
                        if (const int d = std::min(std::abs(q - share), after - std::abs(q - share)); d < nearest)
                        {
                            nearest = d;
                            place = q;
                        }
            }
            const long long moved = played / before * after + place + 1;
            melodicStepIndex = static_cast<int>(juce::jmin(moved, static_cast<long long>(std::numeric_limits<int>::max() / 2)));
        }
        const int octaves = juce::jlimit(1, 3, currentParameters.octaveRange);
        if (const int totalBefore = walkKept.notes * octaves, totalAfter = notes * octaves; totalBefore > 0 && totalAfter > 0)
            randomWalkIndex = juce::jlimit(0, totalAfter - 1, randomWalkIndex * totalAfter / totalBefore);
        // Random draws afresh over the new notes at the next step
        if (currentParameters.pattern == coolsynth::parameters::ArpPatternChoice::random && notes != walkKept.notes)
            pendingDraws = juce::jmax(pendingDraws, 1);
    }

    void Arpeggiator::startLine() noexcept
    {
        melodicStepIndex = 0;
        resetPatternWalkState();
        if (useHostSync(currentTransport) && currentTransport.hostIsPlaying)
            return;
        samplesUntilNextStep = 0.0f;
        internalClockArmed = true;
        clockStep = 0;
        notesByStep = arpStepsAll(-1);
    }

    int Arpeggiator::stepSlotOf(long long k) const noexcept
    {
        return loopIndex(k, 0, juce::jlimit(1, maxArpSteps, currentParameters.steps));
    }

    void Arpeggiator::resetPatternWalkState() noexcept
    {
        randomWalkIndex = 0;
        pendingDraws = juce::jmax(pendingDraws, 1); // the next trigger draws afresh
    }

    void Arpeggiator::updateEuclideanCycle() noexcept
    {
        triggerLength = juce::jlimit(1, maxEuclideanSteps, currentParameters.euclideanSteps);
        triggerCycle = makeEuclideanCycle(currentParameters.euclideanPulses, triggerLength, 0);
        noteLength = juce::jlimit(1, maxEuclideanSteps, currentParameters.noteSteps);
        noteCycle = makeEuclideanCycle(currentParameters.notePulses, noteLength, 0);
    }

    bool Arpeggiator::euclidOn() const noexcept
    {
        return currentParameters.rhythm == coolsynth::parameters::ArpRhythmChoice::euclidean;
    }

    // Offset shifts both loops by whole steps, positive later (the designer's note item 7): trigger(k) = T[(k - Offset)
    // mod Length]. Before 0.29.0 Rotation turned the one rhythm the other way, cycle[i] = base[(i + Rotation) mod Length].
    bool Arpeggiator::triggersAt(long long k) const noexcept
    {
        if (! euclidOn())
            return true;
        return triggerCycle[static_cast<size_t>(loopIndex(k, juce::jlimit(-8, 8, currentParameters.offset), triggerLength))];
    }

    bool Arpeggiator::movesAt(long long k) const noexcept
    {
        if (! euclidOn())
            return true;
        return noteCycle[static_cast<size_t>(loopIndex(k, juce::jlimit(-8, 8, currentParameters.offset), noteLength))];
    }

    bool Arpeggiator::emitStepNotes(const std::array<int, maxArpHeldNotes>& notes,
                                    const std::array<float, maxArpHeldNotes>& velocities,
                                    int noteCount,
                                    int eventOffset,
                                    int gateLengthSamples,
                                    EngineMidiEvent* outEvents,
                                    int& outEventCount,
                                    int blockSamples,
                                    int maxEvents) noexcept
    {
        if (noteCount <= 0)
            return false;

        const int absoluteGateOffSample = eventOffset + gateLengthSamples;
        const bool startsLater = eventOffset >= blockSamples;
        const bool gateFitsInBlock = absoluteGateOffSample < blockSamples;
        const int requiredEventCount = startsLater ? 0 : noteCount * (gateFitsInBlock ? 2 : 1);
        const int requiredRingingCount = (startsLater || gateFitsInBlock) ? 0 : noteCount;
        const int requiredWaitingCount = startsLater ? noteCount : 0;

        if ((outEventCount + requiredEventCount) > maxEvents
            || (ringingNoteCount + requiredRingingCount) > maxArpRingingNotes
            || (waitingHitCount + requiredWaitingCount) > maxWaitingHits)
        {
            return false;
        }

        // Past the block's end (a swung step): it waits and starts on its own sample in the block it falls in
        // (CoolSynth 0.10.2).
        if (startsLater)
        {
            for (int noteIndex = 0; noteIndex < noteCount; ++noteIndex)
                waitingHits[static_cast<size_t>(waitingHitCount++)]
                    = WaitingHit { notes[static_cast<size_t>(noteIndex)],
                                   juce::jlimit(0.0f, 1.0f, velocities[static_cast<size_t>(noteIndex)]),
                                   eventOffset - blockSamples, gateLengthSamples };
            return true;
        }

        for (int noteIndex = 0; noteIndex < noteCount; ++noteIndex)
        {
            EngineMidiEvent noteOn {};
            noteOn.type = EngineMidiEventType::noteOn;
            noteOn.sampleOffset = eventOffset;
            noteOn.noteNumber = static_cast<uint8_t>(notes[static_cast<size_t>(noteIndex)]);
            noteOn.value = juce::jlimit(0.0f, 1.0f, velocities[static_cast<size_t>(noteIndex)]);
            noteOn.fromArp = true;
            insertSortedEvent(outEvents, outEventCount, noteOn, maxEvents);
        }

        for (int noteIndex = 0; noteIndex < noteCount; ++noteIndex)
        {
            const int noteNumber = notes[static_cast<size_t>(noteIndex)];
            if (gateFitsInBlock)
            {
                EngineMidiEvent noteOff {};
                noteOff.type = EngineMidiEventType::noteOff;
                noteOff.sampleOffset = absoluteGateOffSample;
                noteOff.noteNumber = static_cast<uint8_t>(noteNumber);
                noteOff.fromArp = true;
                insertSortedEvent(outEvents, outEventCount, noteOff, maxEvents);
            }
            else
            {
                scheduleRingingNote(noteNumber, juce::jmax(0, absoluteGateOffSample - blockSamples));
            }
        }

        return true;
    }

    void Arpeggiator::moveOn() noexcept
    {
        std::array<HeldEntry, maxArpLatchedNotes> ordered {};
        if (buildOrderedWorkingSet(ordered) <= 0)
            return;
        ++melodicStepIndex;
        if (usesDraws(currentParameters.pattern))
            pendingDraws = juce::jmin(pendingDraws + 1, 64);
    }

    int Arpeggiator::currentPatternNote(float& outVelocity, int& outKeyOffset) noexcept
    {
        std::array<HeldEntry, maxArpLatchedNotes> ordered {};
        const int workingSetSize = buildOrderedWorkingSet(ordered);
        if (workingSetSize <= 0)
            return -1;

        const auto pattern = currentParameters.pattern;
        const int octaveRange = juce::jlimit(1, 3, currentParameters.octaveRange);

        const int notesPerOctaveSweep = workingSetSize;
        const int totalSweepLength = notesPerOctaveSweep * octaveRange;
        if (totalSweepLength <= 0)
            return -1;

        int linearIndex = 0;
        int octaveShift = 0;

        switch (pattern)
        {
            case coolsynth::parameters::ArpPatternChoice::random:
            {
                // One draw per move since the last trigger (the first trigger after a start draws once); with none,
                // the note drawn last plays again.
                for (; pendingDraws > 0; --pendingDraws)
                {
                    randomOctave = octaveRange > 1 ? rng.nextInt(octaveRange) : 0;
                    randomIndex = rng.nextInt(notesPerOctaveSweep);
                }
                octaveShift = juce::jlimit(0, octaveRange - 1, randomOctave);
                linearIndex = randomIndex;
                break;
            }
            case coolsynth::parameters::ArpPatternChoice::randomWalk:
            {
                for (; pendingDraws > 0; --pendingDraws)
                {
                    if (totalSweepLength <= 1)
                    {
                        randomWalkIndex = 0;
                        continue;
                    }
                    const float roll = rng.nextFloat();
                    int nextIndex = randomWalkIndex;

                    if (roll < 0.50f)
                        ++nextIndex;
                    else if (roll < 0.75f)
                        --nextIndex;

                    if (nextIndex < 0)
                        nextIndex = 1;
                    else if (nextIndex >= totalSweepLength)
                        nextIndex = totalSweepLength - 2;

                    randomWalkIndex = juce::jlimit(0, totalSweepLength - 1, nextIndex);
                }

                randomWalkIndex = juce::jlimit(0, totalSweepLength - 1, randomWalkIndex);
                octaveShift = randomWalkIndex / notesPerOctaveSweep;
                linearIndex = randomWalkIndex % notesPerOctaveSweep;
                break;
            }
            case coolsynth::parameters::ArpPatternChoice::chord:
                return -1;
            default:
                // the patterns that walk in a fixed order
                walkPlace(pattern, melodicStepIndex, notesPerOctaveSweep, octaveRange, octaveShift, linearIndex);
                break;
        }

        const auto& entry = ordered[static_cast<size_t>(juce::jlimit(0, notesPerOctaveSweep - 1, linearIndex))];
        const int shiftedNote = entry.noteNumber + 12 * octaveShift;
        if (shiftedNote < 0 || shiftedNote > 127)
            return -1;

        outVelocity = entry.velocity;
        outKeyOffset = entry.blockOffset;
        return shiftedNote;
    }
}
