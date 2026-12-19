#include "GlobalFxRack.h"

#include <cmath>

namespace coolsynth::synth
{
    namespace
    {
        constexpr float maxDrivePreGain = 16.0f;
        constexpr double conservativeReverbTailSeconds = 12.0;
        constexpr double conservativeDelayFeedbackTailSeconds = 48.0;

        float clampUnit(float value) noexcept
        {
            return juce::jlimit(0.0f, 1.0f, value);
        }

        float computeDrivePreGain(float amount) noexcept
        {
            return 1.0f + (clampUnit(amount) * (maxDrivePreGain - 1.0f));
        }

        float applyDriveShape(float input, float preGain, float normalizer) noexcept
        {
            if (normalizer <= 0.0f)
                return input;
            return std::tanh(input * preGain) / normalizer;
        }

        bool hasAudibleDelayTail(const DelayParametersV2& parameters) noexcept
        {
            return parameters.enabled && parameters.mix > 0.0f;
        }

        bool hasAudibleReverbTail(const ReverbParametersV2& parameters) noexcept
        {
            return parameters.enabled && parameters.mix > 0.0f;
        }
    }

    void GlobalFxRack::prepare(double sampleRate, int samplesPerBlock, int outputChannelCount)
    {
        currentSampleRate = juce::jmax(1000.0, sampleRate);
        const auto channelCount = static_cast<size_t>(juce::jmax(1, outputChannelCount));
        driveUpsamplers.assign(channelCount, HalfBandUpsampler2x {});
        driveDecimators.assign(channelCount, HalfBandDecimator2x {});
        driveUpsamplers4.assign(driveFactor == 4.0 ? channelCount : 0, HalfBandUpsampler4x {});
        driveDecimators4.assign(driveFactor == 4.0 ? channelCount : 0, HalfBandDecimator4x {});
        driveToneStates.assign(channelCount, 0.0f);

        chorus.prepare(sampleRate);
        reverb.prepare(sampleRate);
        lofi.prepare(sampleRate, outputChannelCount);
        flanger.prepare(sampleRate, outputChannelCount);
        eq.prepare(sampleRate, outputChannelCount);
        pump.prepare(sampleRate);
        delay.prepare(sampleRate, samplesPerBlock, outputChannelCount);
        phaser.prepare(sampleRate, samplesPerBlock, outputChannelCount);
        compressor.prepare(sampleRate, samplesPerBlock, outputChannelCount);

        constexpr double kFxSmoothRampSeconds = 0.004;
        driveMixSmoothed.reset(sampleRate, kFxSmoothRampSeconds);
        driveAmountSmoothed.reset(sampleRate, kFxSmoothRampSeconds);
        chorusMixSmoothed.reset(sampleRate, kFxSmoothRampSeconds);
        reverbMixSmoothed.reset(sampleRate, kFxSmoothRampSeconds);

        dryBuffer.setSize(juce::jmax(1, outputChannelCount), samplesPerBlock, false, true, true);
        mixRampScratch.resize(static_cast<size_t>(samplesPerBlock));
        drivePreGainScratch.resize(static_cast<size_t>(samplesPerBlock));
        driveToneScratch.resize(static_cast<size_t>(samplesPerBlock));

        reset();
        prepared = true;
    }

    void GlobalFxRack::reset() noexcept
    {
        lofi.reset();
        flanger.reset();
        eq.reset();
        chorus.reset();
        delay.reset();
        reverb.reset();
        phaser.reset();
        compressor.reset();
        pump.reset();
        resetDrive();
        chorusWasAudible = false;
        delayWasAudible = false;
        delayFresh = true;
        chorusInputGain = 1.0f;
        chorusRestPrimed = false;
        reverbWasAudible = false;
    }

    void GlobalFxRack::resetDrive() noexcept
    {
        // The drive's 2x filters and its tone filter hold the last samples: kept, they played one more block after
        // Stop (D212, the user's test with Acid and Reese).
        for (auto& upsampler : driveUpsamplers)
            upsampler.reset();
        for (auto& decimator : driveDecimators)
            decimator.reset();
        for (auto& upsampler : driveUpsamplers4)
            upsampler.reset();
        for (auto& decimator : driveDecimators4)
            decimator.reset();
        std::fill(driveToneStates.begin(), driveToneStates.end(), 0.0f);
        driveAmountPrimed = false;
    }

    void GlobalFxRack::clear() noexcept
    {
        resetDrive();
        lofi.reset();
        flanger.reset();
        eq.reset();
        chorus.reset();
        delay.clear();
        reverb.reset();
        phaser.reset();
        compressor.reset();
        pump.reset();
        chorusWasAudible = false;
        delayWasAudible = false;
        delayFresh = true;
        chorusInputGain = 1.0f;
        chorusRestPrimed = false;
        reverbWasAudible = false;
        // The mixes as prepare leaves them, and the delay starting at its settings, not gliding from the time it was
        // left at: a cleared rack plays as a fresh one (D222).
        delay.rearm();
        driveMixSmoothed.setCurrentAndTargetValue(0.0f);
        chorusMixSmoothed.setCurrentAndTargetValue(0.0f);
        reverbMixSmoothed.setCurrentAndTargetValue(0.0f);
    }

    void GlobalFxRack::process(juce::AudioBuffer<float>& buffer,
                               const DriveParametersV2& driveParameters,
                               const PhaserParametersV2& phaserParameters,
                               const ChorusParametersV2& chorusParameters,
                               const DelayParametersV2& delayParameters,
                               const ReverbParametersV2& reverbParametersIn,
                               const CompressorParametersV2& compressorParameters,
                               const ExtraFxParameters& extra) noexcept
    {
        if (! prepared)
            return;

        // prepareToPlay's block size is only a hint: a host may deliver a larger block.
        // The per-sample scratch buffers are sized to that hint,
        // so split oversized blocks into chunks that fit instead of indexing past them.
        const int chunkCapacity = static_cast<int>(mixRampScratch.size());
        const int totalSamples = buffer.getNumSamples();

        if (chunkCapacity <= 0)
            return;

        if (totalSamples <= chunkCapacity)
        {
            processChunk(buffer, driveParameters, phaserParameters, chorusParameters,
                         delayParameters, reverbParametersIn, compressorParameters, extra);
            return;
        }

        for (int start = 0; start < totalSamples; start += chunkCapacity)
        {
            const int chunkSamples = juce::jmin(chunkCapacity, totalSamples - start);
            juce::AudioBuffer<float> chunk(buffer.getArrayOfWritePointers(),
                                           buffer.getNumChannels(),
                                           start,
                                           chunkSamples);
            // The pump's phase moves on with every chunk.
            ExtraFxParameters chunkExtra = extra;
            chunkExtra.pump.phaseAtStart = extra.pump.phaseAtStart + extra.pump.phasePerSample * start;
            processChunk(chunk, driveParameters, phaserParameters, chorusParameters,
                         delayParameters, reverbParametersIn, compressorParameters, chunkExtra);
        }
    }

    void GlobalFxRack::processChunk(juce::AudioBuffer<float>& buffer,
                                    const DriveParametersV2& driveParameters,
                                    const PhaserParametersV2& phaserParameters,
                                    const ChorusParametersV2& chorusParameters,
                                    const DelayParametersV2& delayParameters,
                                    const ReverbParametersV2& reverbParametersIn,
                                    const CompressorParametersV2& compressorParameters,
                                    const ExtraFxParameters& extra) noexcept
    {
        processDrive(buffer, driveParameters);
        lofi.process(buffer, extra.lofi); // tape after the drive, before the modulation and space effects
        phaser.process(buffer, phaserParameters);
        flanger.process(buffer, extra.flanger);
        processChorus(buffer, chorusParameters);
        processDelay(buffer, delayParameters);
        processReverb(buffer, reverbParametersIn);
        if (metering && compressorParameters.enabled)
            for (int ch = 0; ch < buffer.getNumChannels(); ++ch)
            {
                const auto range = juce::FloatVectorOperations::findMinAndMax(buffer.getReadPointer(ch), buffer.getNumSamples());
                compressorPeak = juce::jmax(compressorPeak, -range.getStart(), range.getEnd());
            }
        compressor.process(buffer, compressorParameters);
        eq.process(buffer, extra.eq);
        pump.process(buffer, extra.pump); // last: it ducks everything, tails included

        // Ultimate host-safety net: catch any stray NaNs or Infinities. One that came out of an effect sits in its
        // lines or filters and would come back every echo, or for good: the rack is cleared, its effects sounding
        // again from the next block (audit L12; the slot's own guard never sees what is zeroed here).
        bool broken = false;
        for (int ch = 0; ch < buffer.getNumChannels(); ++ch)
        {
            auto* data = buffer.getWritePointer(ch);
            for (int i = 0; i < buffer.getNumSamples(); ++i)
            {
                if (! std::isfinite(data[i]))
                {
                    data[i] = 0.0f;
                    broken = true;
                }
            }
        }
        if (broken)
            clear();
    }

    double GlobalFxRack::estimateTailLengthSeconds(const DelayParametersV2& delayParameters,
                                                   const ReverbParametersV2& reverbParametersIn) noexcept
    {
        double tailSeconds = 0.0;

        if (hasAudibleDelayTail(delayParameters))
        {
            const double delaySeconds = static_cast<double>(juce::jlimit(1.0f, 4000.0f, delayParameters.timeMs)) / 1000.0;
            const double feedback = static_cast<double>(juce::jlimit(0.0f, GlobalDelay::maxFeedback, delayParameters.feedback));

            if (feedback <= 0.0)
            {
                tailSeconds = juce::jlimit(0.0, 2.0, delaySeconds + 0.25);
            }
            else
            {
                // Repeats until the feedback path has decayed by 60 dB, plus the one-shot pad.
                // The constant is only the ceiling reached at the maximum feedback setting.
                const double repeatsToSilence = std::log(0.001) / std::log(feedback);
                tailSeconds = juce::jmin(conservativeDelayFeedbackTailSeconds,
                                         delaySeconds * repeatsToSilence + 0.25);
            }
        }

        if (hasAudibleReverbTail(reverbParametersIn))
            tailSeconds = juce::jmax(tailSeconds, conservativeReverbTailSeconds);

        return tailSeconds;
    }

    void GlobalFxRack::processDrive(juce::AudioBuffer<float>& buffer,
                                    const DriveParametersV2& parameters) noexcept
    {
        if (! parameters.enabled)
        {
            driveMixSmoothed.setCurrentAndTargetValue(0.0f);
            return;
        }

        // It runs at a mix of 0 too: dry and wet share the 2x filters, whose delay depends on the frequency, so
        // skipping them at 0 shifted the signal and restarted stale filters as the mix reached or left it (C12).
        driveMixSmoothed.setTargetValue(clampUnit(parameters.mix));
        const float amount = clampUnit(parameters.amount);
        if (! driveAmountPrimed)
        {
            // A fresh drive (prepared or cleared: a sound loaded) starts at its settings. Its mix ramping up from 0 over
            // the first 4 ms left a corner in the first note where the ramp ended (CoolSynth 0.26.0, Pure Sub's tick);
            // a slot switched to Drive while playing fades in by the slot's own crossfade.
            driveAmountSmoothed.setCurrentAndTargetValue(amount);
            driveMixSmoothed.setCurrentAndTargetValue(clampUnit(parameters.mix));
            driveAmountPrimed = true;
        }
        else
            driveAmountSmoothed.setTargetValue(amount);

        const auto numChannels = juce::jmin(buffer.getNumChannels(), static_cast<int>(driveUpsamplers.size()));
        const auto numSamples = buffer.getNumSamples();

        // Tone: the shaped signal runs through a one-pole low-pass that closes from 20 kHz
        // at zero drive to 8 kHz at full drive, so heavy settings stay thick rather than fizzy.
        const auto toneOf = [this](float a) noexcept
        {
            const float toneCutoffHz = 20000.0f - 12000.0f * a;
            return 1.0f - std::exp(-2.0f * juce::MathConstants<float>::pi * toneCutoffHz / static_cast<float>(currentSampleRate * driveFactor));
        };
        // The amount moves per sample while a route or a knob moves it (C15): held for a block it stepped the gain.
        const bool amountMoving = driveAmountSmoothed.isSmoothing();
        const float preGain = computeDrivePreGain(amount);
        const float normalizer = std::tanh(preGain);
        const float toneCoefficient = toneOf(amount);
        if (amountMoving)
            for (int i = 0; i < numSamples; ++i)
            {
                const float a = driveAmountSmoothed.getNextValue();
                drivePreGainScratch[static_cast<size_t>(i)] = computeDrivePreGain(a);
                driveToneScratch[static_cast<size_t>(i)] = toneOf(a);
            }

        // Build the per-sample mix ramp once; apply the same ramp to all channels
        for (int i = 0; i < numSamples; ++i)
            mixRampScratch[static_cast<size_t>(i)] = driveMixSmoothed.getNextValue();

        for (int channel = 0; channel < numChannels; ++channel)
        {
            auto* samples = buffer.getWritePointer(channel);
            auto& upsampler = driveUpsamplers[static_cast<size_t>(channel)];
            auto& decimator = driveDecimators[static_cast<size_t>(channel)];
            float& tone = driveToneStates[static_cast<size_t>(channel)];

            if (driveFactor == 4.0 && static_cast<size_t>(channel) < driveUpsamplers4.size())
            {
                // High quality (0.27.0): the same shape, tone and mix at 4x, through the two half-band stages.
                auto& up4 = driveUpsamplers4[static_cast<size_t>(channel)];
                auto& down4 = driveDecimators4[static_cast<size_t>(channel)];
                for (int sample = 0; sample < numSamples; ++sample)
                {
                    const float mix = mixRampScratch[static_cast<size_t>(sample)];
                    float four[4] {};
                    up4.process(samples[sample], four);
                    const float gainNow = amountMoving ? drivePreGainScratch[static_cast<size_t>(sample)] : preGain;
                    const float normalizerNow = amountMoving ? std::tanh(gainNow) : normalizer;
                    const float toneNow = amountMoving ? driveToneScratch[static_cast<size_t>(sample)] : toneCoefficient;
                    for (auto& x : four)
                    {
                        tone += (applyDriveShape(x, gainNow, normalizerNow) - tone) * toneNow;
                        x += (tone - x) * mix;
                    }
                    samples[sample] = down4.process(four);
                }
                continue;
            }

            for (int sample = 0; sample < numSamples; ++sample)
            {
                const float mix = mixRampScratch[static_cast<size_t>(sample)];

                // Shape at 2x and mix at 2x, so dry and wet share the decimator and no
                // comb filter appears at partial mix settings.
                float first = 0.0f;
                float second = 0.0f;
                upsampler.process(samples[sample], first, second);

                const float gainNow = amountMoving ? drivePreGainScratch[static_cast<size_t>(sample)] : preGain;
                const float normalizerNow = amountMoving ? std::tanh(gainNow) : normalizer;
                const float toneNow = amountMoving ? driveToneScratch[static_cast<size_t>(sample)] : toneCoefficient;
                tone += (applyDriveShape(first, gainNow, normalizerNow) - tone) * toneNow;
                const float mixedFirst = first + (tone - first) * mix;
                tone += (applyDriveShape(second, gainNow, normalizerNow) - tone) * toneNow;
                const float mixedSecond = second + (tone - second) * mix;

                samples[sample] = decimator.process(mixedFirst, mixedSecond);
            }
        }
    }

    void GlobalFxRack::processChorus(juce::AudioBuffer<float>& buffer,
                                     const ChorusParametersV2& parameters) noexcept
    {
        // When explicitly disabled, snap immediately (no ramp) so the tail clears in one block
        if (! parameters.enabled)
        {
            if (chorusWasAudible)
                chorus.reset();
            chorusWasAudible = false;
            chorusMixSmoothed.setCurrentAndTargetValue(0.0f);
            return;
        }

        // A depth of 0 is the dry sound, as it always was; cut at once, it stepped (C12). The chorus fades out to it over
        // 20 ms, a raised cosine, as its own depth glides to 0, and back in from it; it runs on underneath, so it comes
        // back with its line full of the sound as it is. A linear 4 ms fade of the 5 ms delay against the dry sound
        // was still heard.
        const float restTarget = parameters.depth > 0.0f ? 1.0f : 0.0f;
        if (! chorusRestPrimed)
        {
            chorusRest = restTarget;
            chorusRestPrimed = true;
        }
        chorusMixSmoothed.setTargetValue(clampUnit(parameters.mix));

        const bool audible = chorusMixSmoothed.getCurrentValue() > 0.0f || chorusMixSmoothed.isSmoothing();
        if (! audible)
        {
            // Faded to nothing: what it held goes, or it would play again when the mix comes back (D170).
            if (chorusWasAudible)
                chorus.reset();
            chorusWasAudible = false;
            chorusInputGain = 0.0f; // coming back, its empty line takes the input rising, or the sound's front steps in
            return;
        }

        chorus.setRateHz(parameters.rateHz);
        chorus.setDepth(clampUnit(parameters.depth));

        const auto numChannels = buffer.getNumChannels();
        const auto numSamples  = buffer.getNumSamples();

        // Save dry signal into pre-sized scratch buffer
        for (int ch = 0; ch < numChannels; ++ch)
            dryBuffer.copyFrom(ch, 0, buffer, ch, 0, numSamples);

        {
            auto* left = buffer.getWritePointer(0);
            auto* right = numChannels > 1 ? buffer.getWritePointer(1) : left;
            // Back from a rest, the input rises into the emptied line over 10 ms (C12).
            if (chorusInputGain < 1.0f)
            {
                const float step = static_cast<float>(1.0 / (0.01 * currentSampleRate));
                for (int i = 0; i < numSamples; ++i)
                {
                    chorusInputGain = std::min(1.0f, chorusInputGain + step);
                    left[i] *= chorusInputGain;
                    if (right != left)
                        right[i] *= chorusInputGain;
                }
            }
            chorus.process(left, right, numSamples);  // full wet; blended with the smoothed mix below
        }

        // Build per-sample mix ramp once, apply to all channels; the depth's rest fade with it.
        const bool resting = chorusRest <= 0.0f && restTarget <= 0.0f;
        const float restStep = static_cast<float>(1.0 / (0.02 * currentSampleRate));
        for (int i = 0; i < numSamples; ++i)
        {
            float mix = chorusMixSmoothed.getNextValue();
            if (chorusRest != restTarget)
                chorusRest = restTarget > chorusRest ? std::min(restTarget, chorusRest + restStep) : std::max(restTarget, chorusRest - restStep);
            if (chorusRest < 1.0f)
                mix *= 0.5f - 0.5f * std::cos(juce::MathConstants<float>::pi * chorusRest);
            mixRampScratch[static_cast<size_t>(i)] = mix;
        }

        for (int ch = 0; ch < numChannels; ++ch)
        {
            auto* wet = buffer.getWritePointer(ch);
            const auto* dry = dryBuffer.getReadPointer(ch);
            if (resting)
            {
                std::copy(dry, dry + numSamples, wet); // the dry sound, as it is
                continue;
            }
            for (int i = 0; i < numSamples; ++i)
                wet[i] = dry[i] + (wet[i] - dry[i]) * mixRampScratch[static_cast<size_t>(i)];
        }

        chorusWasAudible = true;
    }

    void GlobalFxRack::processDelay(juce::AudioBuffer<float>& buffer,
                                    const DelayParametersV2& parameters) noexcept
    {
        if (! parameters.enabled)
        {
            if (delayWasAudible)
                delay.clear();
            delayWasAudible = false;
            delayFresh = true;
            return;
        }

        // A mix taken to 0 runs until its smoothed mix rests there, then the lines are cleared; coming back, the mix
        // rises from 0. Cleared on the raw mix while the mix still sounded, and snapped back by rearm, it stepped in
        // every echo (C12). Only a fresh delay starts at its settings.
        if (parameters.mix <= 0.0f && (! delayWasAudible || delay.mixAtRest()))
        {
            if (delayWasAudible)
                delay.clear();
            delayWasAudible = false;
            delayFresh = false;
            return;
        }

        if (! delayWasAudible)
        {
            if (delayFresh)
                delay.rearm(); // switched on: start at the settings, not where the time was left
            else
                delay.rearmFromRest();
        }
        delay.process(buffer, parameters);
        delayWasAudible = true;
        delayFresh = false;
    }

    void GlobalFxRack::processReverb(juce::AudioBuffer<float>& buffer,
                                     const ReverbParametersV2& parameters) noexcept
    {
        // When explicitly disabled, snap immediately (no ramp) so the tail clears in one block
        if (! parameters.enabled)
        {
            if (reverbWasAudible)
                reverb.reset();
            reverbWasAudible = false;
            reverbMixSmoothed.setCurrentAndTargetValue(0.0f);
            return;
        }

        reverbMixSmoothed.setTargetValue(clampUnit(parameters.mix));

        const bool audible = reverbMixSmoothed.getCurrentValue() > 0.0f || reverbMixSmoothed.isSmoothing();
        if (! audible)
        {
            // Faded to nothing: its tank empties, or the old tail would play again when the mix comes back (D170).
            if (reverbWasAudible)
                reverb.reset();
            reverbWasAudible = false;
            return;
        }

        reverb.setSize(clampUnit(parameters.size));
        reverb.setDamping(clampUnit(parameters.damping));
        reverb.setPreDelay(parameters.preDelayMs);
        reverb.setLowCut(parameters.lowCutHz);
        reverb.setModulation(parameters.modulation);
        reverb.setShimmer(parameters.shimmer);

        const auto numChannels = buffer.getNumChannels();
        const auto numSamples  = buffer.getNumSamples();

        // Save the dry signal into the pre-sized scratch buffer. The reverb gets the signal as it is: a soft
        // clip here once guarded the tank, and put sum and difference tones at -40 dB under any chord of
        // pure tones that came in hot (decision D105). The plate is linear and cannot run away; its shimmer
        // path, which feeds back, has a limit of its own.
        for (int ch = 0; ch < numChannels; ++ch)
            dryBuffer.copyFrom(ch, 0, buffer, ch, 0, numSamples);

        {
            auto* left = buffer.getWritePointer(0);
            auto* right = numChannels > 1 ? buffer.getWritePointer(1) : left;
            reverb.process(left, right, numSamples);  // full wet; blended with the smoothed mix below
        }

        // Build per-sample mix ramp once, apply to all channels
        for (int i = 0; i < numSamples; ++i)
            mixRampScratch[static_cast<size_t>(i)] = reverbMixSmoothed.getNextValue();

        for (int ch = 0; ch < numChannels; ++ch)
        {
            auto* wet = buffer.getWritePointer(ch);
            const auto* dry = dryBuffer.getReadPointer(ch);
            for (int i = 0; i < numSamples; ++i)
                wet[i] = dry[i] + (wet[i] - dry[i]) * mixRampScratch[static_cast<size_t>(i)];
        }

        reverbWasAudible = true;
    }

}
