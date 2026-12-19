#include "Arpeggiator.h"

#include <algorithm>
#include <cmath>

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
        constexpr int stepsPerBar = 4;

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
        // At a defined start the random choices begin again, so a song plays its arp the same each time, unless
        // the player asks for new patterns each play (D222).
        if (! currentParameters.newPatterns)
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
        emittedStepCounter = 0;
        randomWalkIndex = 0;
        melodicStepIndex = 0;
        euclideanPosition = 0;
        updateEuclideanCycle();
        previousHostIsPlaying = false;
        quietAfterHostStop = false;
        previousEnabled = false;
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
        const auto previousRhythm = currentParameters.rhythm;
        const auto previousEuclideanPulses = currentParameters.euclideanPulses;
        const auto previousEuclideanSteps = currentParameters.euclideanSteps;
        const auto previousEuclideanRotation = currentParameters.euclideanRotation;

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

        if (previousRhythm != currentParameters.rhythm
            || previousEuclideanPulses != currentParameters.euclideanPulses
            || previousEuclideanSteps != currentParameters.euclideanSteps
            || previousEuclideanRotation != currentParameters.euclideanRotation)
        {
            updateEuclideanCycle();
        }
    }

    void Arpeggiator::setTransportInfo(const EngineTransportInfo& transport) noexcept
    {
        currentTransport = transport;
    }

    void Arpeggiator::onNoteOn(int noteNumber, float velocity, int sampleOffset) noexcept
    {
        const bool clampedNote = noteNumber >= 0 && noteNumber <= 127;
        if (! clampedNote)
            return;
        quietAfterHostStop = false; // a key played while the host is stopped runs the arp at the host's tempo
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
            // The Euclidean rhythm starts at its first step with the key (CoolSynth 0.23.0): its position ran on through
            // the silence before, so a phrase began wherever the count had got to.
            euclideanPosition = 0;
        }

        if (currentParameters.latch && heldNoteCount == 0)
            clearLatched();

        // A key that is down cannot be pressed again: a second note-on for it is the same press, not a new step.
        const bool newPress = ! isHeld(noteNumber);
        addNoteToHeld(noteNumber, velocity, offset);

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

    bool Arpeggiator::isHeld(int noteNumber) const noexcept
    {
        for (int i = 0; i < heldNoteCount; ++i)
            if (heldNotes[static_cast<size_t>(i)].noteNumber == noteNumber)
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
            euclideanPosition = 0;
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

        if (hostClock && ! hostSync && quietAfterHostStop)
            return outEventCount;

        const int stepsPerBeat = computeStepsPerBeat();
        if (stepsPerBeat <= 0)
            return outEventCount;

        const double bpm = hostClock ? currentTransport.hostBpm : juce::jlimit(20.0, 400.0, static_cast<double>(currentParameters.internalTempoBpm));
        if (bpm <= 0.0)
            return outEventCount;

        const float stepLengthSamples = static_cast<float>(
            preparedSampleRate * 60.0 / bpm / static_cast<double>(stepsPerBeat));

        if (stepLengthSamples < 1.0f)
            return outEventCount;

        const float gateFraction = juce::jlimit(minGateFraction,
                                                maxGateFraction,
                                                currentParameters.gateLength);
        const float swingAmount = juce::jlimit(0.0f,
                                               maxSwingFraction,
                                               currentParameters.swingAmount);
        const float chance = juce::jlimit(0.0f, 1.0f, currentParameters.chance);
        const float ratchetChance = juce::jlimit(0.0f, 1.0f, currentParameters.ratchetChance);
        const float accentAmount = juce::jlimit(0.0f, 1.0f, currentParameters.accentAmount);
        const int gateLengthSamples = juce::jmax(1, static_cast<int>(stepLengthSamples * gateFraction));

        // Compute when the first step fires inside this block.
        float firstStepOffset = 0.0f;
        int hostStepIndex = 0;

        if (hostSync)
        {
            const double stepLengthPpq = 1.0 / static_cast<double>(stepsPerBeat);
            const double ppqAtStart = currentTransport.hostPpqAtBlockStart;
            const double rawIndex = ppqAtStart / stepLengthPpq;
            double nextStepIndex = std::floor(rawIndex);
            if (rawIndex - nextStepIndex > ppqEpsilon)
                nextStepIndex = std::floor(rawIndex) + 1.0;

            const double nextStepPpq = nextStepIndex * stepLengthPpq;
            const double samplesPerPpq = preparedSampleRate * 60.0 / bpm;
            const double offset = (nextStepPpq - ppqAtStart) * samplesPerPpq;
            firstStepOffset = static_cast<float>(juce::jmax(0.0, offset));
            hostStepIndex = juce::jmax(0, static_cast<int>(nextStepIndex));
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
            const bool emitsThisRhythmStep = shouldEmitEuclideanStep(hostStepIndex);
            if (hostSync)
                ++hostStepIndex;

            if (! emitsThisRhythmStep)
            {
                stepOffset += stepLengthSamples;
                continue;
            }

            // swing counts the walk's steps, its first on time: a chord after silence starts on the beat (D416), as the
            // pattern screen draws it (CoolSynth 0.10.4; the count of every step ever played kept an odd one late)
            const bool swingThisStep = (melodicStepIndex & 1) != 0;
            const float swingDelaySamples = swingThisStep
                ? (swingAmount * (stepLengthSamples * 0.5f))
                : 0.0f;
            // A swung step can start past the block's end: it then waits for the block it falls in (emitStepNotes).
            const int eventOffset = juce::jmax(0, static_cast<int>(stepOffset + swingDelaySamples));

            if (currentParameters.pattern == coolsynth::parameters::ArpPatternChoice::chord)
            {
                std::array<HeldEntry, maxArpLatchedNotes> ordered {};
                const int workingSetSize = buildOrderedWorkingSet(ordered);

                if (workingSetSize > 0)
                {
                    const int octaveRange = juce::jlimit(1, 3, currentParameters.octaveRange);
                    const int octaveShift = melodicStepIndex % octaveRange;
                    ++melodicStepIndex;

                    std::array<int, maxArpHeldNotes> chordNotes {};
                    std::array<float, maxArpHeldNotes> chordVelocities {};
                    int validNoteCount = 0;
                    int chordKeyOffset = 0; // the chord sounds once its latest key is down (D416)

                    for (int index = 0; index < workingSetSize; ++index)
                    {
                        const auto& entry = ordered[static_cast<size_t>(index)];
                        const int shiftedNote = entry.noteNumber + (12 * octaveShift);
                        if (shiftedNote < 0 || shiftedNote > 127)
                            continue;

                        chordKeyOffset = juce::jmax(chordKeyOffset, entry.blockOffset);
                        chordNotes[static_cast<size_t>(validNoteCount)] = shiftedNote;
                        chordVelocities[static_cast<size_t>(validNoteCount)] = entry.velocity;
                        ++validNoteCount;
                    }

                    if (validNoteCount > 0)
                    {
                        const bool stepPassedChance = chance >= 1.0f || rng.nextFloat() < chance;
                        if (! stepPassedChance)
                        {
                            stepOffset += stepLengthSamples;
                            continue;
                        }

                        const int ratchetCount = resolveRatchetCount();
                        const bool ratchetActive = ratchetCount > 1
                            && (ratchetChance >= 1.0f || rng.nextFloat() < ratchetChance);
                        const int stepRatchetCount = ratchetActive ? ratchetCount : 1;
                        const int accentEvery = resolveAccentEvery();
                        const bool accentThisStep = accentEvery > 0
                            && (emittedStepCounter % accentEvery) == 0;
                        const float velocityScale = accentThisStep
                            ? (1.0f + accentAmount)
                            : 1.0f;

                        if (emitStepNotes(chordNotes,
                                          chordVelocities,
                                          validNoteCount,
                                          juce::jmax(eventOffset, chordKeyOffset),
                                          gateLengthSamples,
                                          stepRatchetCount,
                                          velocityScale,
                                          outEvents,
                                          outEventCount,
                                          blockSamples,
                                          maxEvents))
                        {
                            ++emittedStepCounter;
                        }
                    }
                }
            }
            else
            {
                float velocity = 0.0f;
                int keyOffset = 0;
                const int note = pickNextPatternNote(velocity, keyOffset);

                if (note >= 0)
                {
                    const bool stepPassedChance = chance >= 1.0f || rng.nextFloat() < chance;
                    if (! stepPassedChance)
                    {
                        stepOffset += stepLengthSamples;
                        continue;
                    }

                    std::array<int, maxArpHeldNotes> stepNotes {};
                    std::array<float, maxArpHeldNotes> stepVelocities {};
                    stepNotes[0] = note;
                    stepVelocities[0] = velocity;

                    const int ratchetCount = resolveRatchetCount();
                    const bool ratchetActive = ratchetCount > 1
                        && (ratchetChance >= 1.0f || rng.nextFloat() < ratchetChance);
                    const int stepRatchetCount = ratchetActive ? ratchetCount : 1;
                    const int accentEvery = resolveAccentEvery();
                    const bool accentThisStep = accentEvery > 0
                        && (emittedStepCounter % accentEvery) == 0;
                    const float velocityScale = accentThisStep
                        ? (1.0f + accentAmount)
                        : 1.0f;

                    if (emitStepNotes(stepNotes,
                                      stepVelocities,
                                      1,
                                      juce::jmax(eventOffset, keyOffset), // never before its key (D416)
                                      gateLengthSamples,
                                      stepRatchetCount,
                                      velocityScale,
                                      outEvents,
                                      outEventCount,
                                      blockSamples,
                                      maxEvents))
                    {
                        ++emittedStepCounter;
                    }
                }
            }

            stepOffset += stepLengthSamples;
        }

        // Carry remaining step countdown into next block.
        samplesUntilNextStep = stepOffset - static_cast<float>(blockSamples);
        if (samplesUntilNextStep < 0.0f)
            samplesUntilNextStep = 0.0f;

        return outEventCount;
    }

    void Arpeggiator::addNoteToHeld(int noteNumber, float velocity, int blockOffset) noexcept
    {
        for (int i = 0; i < heldNoteCount; ++i)
        {
            if (heldNotes[static_cast<size_t>(i)].noteNumber == noteNumber)
            {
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
            HeldEntry { noteNumber, velocity, ++nextHeldOrder, blockOffset };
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
            addNoteToLatched(heldNotes[static_cast<size_t>(i)].noteNumber,
                             heldNotes[static_cast<size_t>(i)].velocity,
                             heldNotes[static_cast<size_t>(i)].blockOffset);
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

    int Arpeggiator::computeStepsPerBeat() const noexcept
    {
        switch (currentParameters.rate)
        {
            case coolsynth::parameters::ArpRateChoice::quarter:          return 1;
            case coolsynth::parameters::ArpRateChoice::eighth:           return 2;
            case coolsynth::parameters::ArpRateChoice::eighthTriplet:    return 3;
            case coolsynth::parameters::ArpRateChoice::sixteenth:        return 4;
            case coolsynth::parameters::ArpRateChoice::sixteenthTriplet: return 6;
            case coolsynth::parameters::ArpRateChoice::thirtySecond:     return 8;
        }
        return 4;
    }

    int Arpeggiator::buildOrderedWorkingSet(std::array<HeldEntry, maxArpLatchedNotes>& ordered) const noexcept
    {
        const HeldEntry* workingSet = nullptr;
        int workingSetSize = 0;

        if (currentParameters.latch && latchedNoteCount > 0)
        {
            workingSet = latchedNotes.data();
            workingSetSize = latchedNoteCount;
        }
        else if (heldNoteCount > 0)
        {
            workingSet = heldNotes.data();
            workingSetSize = heldNoteCount;
        }

        if (workingSet == nullptr || workingSetSize <= 0)
            return 0;

        for (int i = 0; i < workingSetSize; ++i)
            ordered[static_cast<size_t>(i)] = workingSet[static_cast<size_t>(i)];

        // The line as pressed, every press of it.
        std::sort(ordered.data(),
                  ordered.data() + workingSetSize,
                  [](const HeldEntry& a, const HeldEntry& b) noexcept
                  {
                      return a.order < b.order;
                  });

        if (! usesPlayOrder(currentParameters.pattern))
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

        // The notes as played: the latched line while latch holds one, else the keys held.
        const bool latched = currentParameters.latch && latchedNoteCount > 0;
        const HeldEntry* set = latched ? latchedNotes.data() : heldNotes.data();
        const int size = latched ? latchedNoteCount : heldNoteCount;
        std::array<HeldEntry, maxArpLatchedNotes> asPlayed {};
        for (int i = 0; i < size; ++i)
            asPlayed[static_cast<size_t>(i)] = set[static_cast<size_t>(i)];
        std::sort(asPlayed.data(), asPlayed.data() + size, [](const HeldEntry& a, const HeldEntry& b) noexcept { return a.order < b.order; });
        view.noteCount = size;
        for (int i = 0; i < size; ++i)
            view.notes[static_cast<size_t>(i)] = asPlayed[static_cast<size_t>(i)].noteNumber;

        // The walk's cycle, as the pattern walks melodicStepIndex (pickNextPatternNote).
        std::array<HeldEntry, maxArpLatchedNotes> ordered {};
        const int n = buildOrderedWorkingSet(ordered);
        const int octaves = juce::jlimit(1, 3, currentParameters.octaveRange);
        const int total = n * octaves;
        using Pattern = coolsynth::parameters::ArpPatternChoice;
        if (n > 0)
            switch (currentParameters.pattern)
            {
                case Pattern::upDown:     view.cycle = total > 1 ? 2 * total - 2 : 1; break;
                case Pattern::chord:      view.cycle = octaves; break;
                case Pattern::random:     view.cycle = 1; break;
                case Pattern::randomWalk: view.cycle = juce::jmax(1, total - 1); break;
                default:                  view.cycle = total; break;
            }

        if (currentParameters.rhythm == coolsynth::parameters::ArpRhythmChoice::euclidean && euclideanStepCount > 0)
        {
            if (useHostSync(currentTransport))
            {
                const double beats = currentTransport.hostPpqAtBlockStart
                    + static_cast<double>(blockSamples) / juce::jmax(1.0, sampleRate) * currentTransport.hostBpm / 60.0;
                const int stepsPerBeat = computeStepsPerBeat();
                const auto step = static_cast<long long>(std::floor(beats * stepsPerBeat - 1.0e-9));
                const int slotsPerBar = juce::jmax(1, stepsPerBeat * stepsPerBar);
                view.euclidSlot = static_cast<int>(((step % slotsPerBar) + slotsPerBar) % slotsPerBar) % euclideanStepCount;
            }
            else if (melodicStepIndex > 0 || euclideanPosition > 0)
                view.euclidSlot = (euclideanPosition + euclideanStepCount - 1) % euclideanStepCount;
        }
        return view;
    }

    void Arpeggiator::resetPatternWalkState() noexcept
    {
        emittedStepCounter = 0;
        randomWalkIndex = 0;
    }

    void Arpeggiator::updateEuclideanCycle() noexcept
    {
        euclideanStepCount = juce::jlimit(1, 16, currentParameters.euclideanSteps);
        euclideanCycle = makeEuclideanCycle(currentParameters.euclideanPulses,
                                            euclideanStepCount,
                                            currentParameters.euclideanRotation);
        euclideanPosition = detail::positiveModulo(euclideanPosition, euclideanStepCount);
    }

    bool Arpeggiator::shouldEmitEuclideanStep(int hostStepIndex) noexcept
    {
        if (currentParameters.rhythm != coolsynth::parameters::ArpRhythmChoice::euclidean)
            return true;

        if (euclideanStepCount <= 0)
            return false;

        int cycleIndex = 0;
        if (useHostSync(currentTransport))
        {
            const int slotsPerBar = juce::jmax(1, computeStepsPerBeat() * stepsPerBar);
            const int slotInBar = detail::positiveModulo(hostStepIndex, slotsPerBar);
            cycleIndex = slotInBar % euclideanStepCount;
        }
        else
        {
            cycleIndex = euclideanPosition;
            euclideanPosition = (euclideanPosition + 1) % euclideanStepCount;
        }

        return euclideanCycle[static_cast<size_t>(cycleIndex)];
    }

    int Arpeggiator::resolveRatchetCount() const noexcept
    {
        switch (currentParameters.ratchetCount)
        {
            case coolsynth::parameters::ArpRatchetChoice::x2: return 2;
            case coolsynth::parameters::ArpRatchetChoice::x3: return 3;
            case coolsynth::parameters::ArpRatchetChoice::x4: return 4;
            case coolsynth::parameters::ArpRatchetChoice::off:
            default: return 1;
        }
    }

    int Arpeggiator::resolveAccentEvery() const noexcept
    {
        switch (currentParameters.accentEvery)
        {
            case coolsynth::parameters::ArpAccentEveryChoice::every2: return 2;
            case coolsynth::parameters::ArpAccentEveryChoice::every3: return 3;
            case coolsynth::parameters::ArpAccentEveryChoice::every4: return 4;
            case coolsynth::parameters::ArpAccentEveryChoice::off:
            default: return 0;
        }
    }

    bool Arpeggiator::emitStepNotes(const std::array<int, maxArpHeldNotes>& notes,
                                    const std::array<float, maxArpHeldNotes>& velocities,
                                    int noteCount,
                                    int eventOffset,
                                    int gateLengthSamples,
                                    int ratchetCount,
                                    float velocityScale,
                                    EngineMidiEvent* outEvents,
                                    int& outEventCount,
                                    int blockSamples,
                                    int maxEvents) noexcept
    {
        if (noteCount <= 0 || ratchetCount <= 0)
            return false;

        const int clampedRatchetCount = juce::jmax(1, ratchetCount);
        const int subHitLengthSamples = juce::jmax(1, gateLengthSamples / clampedRatchetCount);

        int requiredEventCount = 0;
        int requiredRingingCount = 0;
        int requiredWaitingCount = 0;

        for (int hitIndex = 0; hitIndex < clampedRatchetCount; ++hitIndex)
        {
            const int subHitOffset = eventOffset
                + static_cast<int>((static_cast<int64_t>(hitIndex) * gateLengthSamples)
                                   / clampedRatchetCount);
            if (subHitOffset >= blockSamples)
            {
                requiredWaitingCount += noteCount; // starts in a later block, its note-off with it
                continue;
            }
            const int absoluteGateOffSample = subHitOffset + subHitLengthSamples;
            const bool gateFitsInBlock = absoluteGateOffSample < blockSamples;

            requiredEventCount += noteCount * (gateFitsInBlock ? 2 : 1);
            if (! gateFitsInBlock)
                requiredRingingCount += noteCount;
        }

        if ((outEventCount + requiredEventCount) > maxEvents
            || (ringingNoteCount + requiredRingingCount) > maxArpRingingNotes
            || (waitingHitCount + requiredWaitingCount) > maxWaitingHits)
        {
            return false;
        }

        for (int hitIndex = 0; hitIndex < clampedRatchetCount; ++hitIndex)
        {
            const int subHitOffset = eventOffset
                + static_cast<int>((static_cast<int64_t>(hitIndex) * gateLengthSamples)
                                   / clampedRatchetCount);
            const int absoluteGateOffSample = subHitOffset + subHitLengthSamples;

            // Past the block's end (a swung step, a ratchet's later hit): it waits and starts on its own sample in the
            // block it falls in (CoolSynth 0.10.2). Before, a swung step was moved to the block's last sample and a later
            // hit was written past the end, where the part never played it.
            if (subHitOffset >= blockSamples)
            {
                for (int noteIndex = 0; noteIndex < noteCount; ++noteIndex)
                    waitingHits[static_cast<size_t>(waitingHitCount++)]
                        = WaitingHit { notes[static_cast<size_t>(noteIndex)],
                                       juce::jlimit(0.0f, 1.0f, velocities[static_cast<size_t>(noteIndex)] * velocityScale),
                                       subHitOffset - blockSamples, subHitLengthSamples };
                continue;
            }

            for (int noteIndex = 0; noteIndex < noteCount; ++noteIndex)
            {
                EngineMidiEvent noteOn {};
                noteOn.type = EngineMidiEventType::noteOn;
                noteOn.sampleOffset = subHitOffset;
                noteOn.noteNumber = static_cast<uint8_t>(notes[static_cast<size_t>(noteIndex)]);
                noteOn.value = juce::jlimit(0.0f,
                                            1.0f,
                                            velocities[static_cast<size_t>(noteIndex)] * velocityScale);
                noteOn.fromArp = true;
                insertSortedEvent(outEvents, outEventCount, noteOn, maxEvents);
            }

            for (int noteIndex = 0; noteIndex < noteCount; ++noteIndex)
            {
                const int noteNumber = notes[static_cast<size_t>(noteIndex)];
                if (absoluteGateOffSample < blockSamples)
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
                    scheduleRingingNote(noteNumber,
                                        juce::jmax(0,
                                                   absoluteGateOffSample - blockSamples));
                }
            }
        }

        return true;
    }

    int Arpeggiator::pickNextPatternNote(float& outVelocity, int& outKeyOffset) noexcept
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
            case coolsynth::parameters::ArpPatternChoice::random:
            {
                octaveShift = octaveRange > 1 ? rng.nextInt(octaveRange) : 0;
                linearIndex = rng.nextInt(notesPerOctaveSweep);
                break;
            }
            case coolsynth::parameters::ArpPatternChoice::randomWalk:
            {
                if (totalSweepLength <= 1)
                {
                    randomWalkIndex = 0;
                }
                else
                {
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

                octaveShift = randomWalkIndex / notesPerOctaveSweep;
                linearIndex = randomWalkIndex % notesPerOctaveSweep;
                break;
            }
            case coolsynth::parameters::ArpPatternChoice::chord:
                return -1;
        }

        ++melodicStepIndex;

        const auto& entry = ordered[static_cast<size_t>(juce::jlimit(0, notesPerOctaveSweep - 1, linearIndex))];
        const int shiftedNote = entry.noteNumber + 12 * octaveShift;
        if (shiftedNote < 0 || shiftedNote > 127)
            return -1;

        outVelocity = entry.velocity;
        outKeyOffset = entry.blockOffset;
        return shiftedNote;
    }
}
