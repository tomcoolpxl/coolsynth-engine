#pragma once

#include <juce_audio_basics/juce_audio_basics.h>
#include <juce_dsp/juce_dsp.h>

#include "Compressor.h"
#include "GlobalDelay.h"
#include "HalfBand2x.h"
#include "LoFi.h"
#include "ModernFx.h"
#include "Phaser.h"
#include "PlateReverb.h"
#include "StereoChorus.h"
#include "SynthParameters.h"

namespace coolsynth::synth
{
    /** The stages added on the V3 engine, in one bundle so the rack's signature stays put. */
    struct ExtraFxParameters
    {
        LoFiParameters lofi {};
        FlangerParameters flanger {};
        EqParameters eq {};
        PumpParameters pump {};
    };

    /**
        Chain: drive, lo-fi, phaser, flanger, chorus, delay, reverb, compressor, EQ, pump.
    */
    class GlobalFxRack final
    {
    public:
        void prepare(double sampleRate, int samplesPerBlock, int outputChannelCount);
        /** CoolSynth 0.27.0's Quality, High: the drive shapes at 4x, not 2x. From the next prepare. */
        void setHighQuality(bool on) noexcept { driveFactor = on ? 4.0 : 2.0; }
        /** The slot's own random numbers for the effects that draw them (LoFi's noise, D221); before prepare. */
        void setSeed(std::uint32_t seed) noexcept { lofi.setSeed(seed); }
        /** Back to the first random numbers (D222). */
        void reseed() noexcept { lofi.reseed(); }
        void reset() noexcept;
        void clear() noexcept;
        void process(juce::AudioBuffer<float>& buffer,
                     const DriveParametersV2& drive,
                     const PhaserParametersV2& phaser,
                     const ChorusParametersV2& chorus,
                     const DelayParametersV2& delay,
                     const ReverbParametersV2& reverb,
                     const CompressorParametersV2& compressor,
                     const ExtraFxParameters& extra = ExtraFxParameters {}) noexcept;

        [[nodiscard]] static double estimateTailLengthSeconds(const DelayParametersV2& delay,
                                                              const ReverbParametersV2& reverb) noexcept;

        /** The compressor's input level for the live record (CoolSynth's WP32): while on, each chunk the compressor
            runs in keeps the largest sample it is given on either side, which is its detector's largest input (it reads
            each sample before writing it). A read beside the call only; off, nothing runs. */
        void setMetering(bool on) noexcept { metering = on; }
        /** The largest compressor input since the last take, linear; 0 where the compressor did not run. */
        [[nodiscard]] float takeCompressorPeak() noexcept
        {
            const float peak = compressorPeak;
            compressorPeak = 0.0f;
            return peak;
        }

    private:
        void processChunk(juce::AudioBuffer<float>& buffer,
                          const DriveParametersV2& drive,
                          const PhaserParametersV2& phaser,
                          const ChorusParametersV2& chorus,
                          const DelayParametersV2& delay,
                          const ReverbParametersV2& reverb,
                          const CompressorParametersV2& compressor,
                          const ExtraFxParameters& extra) noexcept;
        void processDrive(juce::AudioBuffer<float>& buffer, const DriveParametersV2& parameters) noexcept;
        /** The drive's filters back to silence (reset and clear). */
        void resetDrive() noexcept;
        void processChorus(juce::AudioBuffer<float>& buffer, const ChorusParametersV2& parameters) noexcept;
        void processDelay(juce::AudioBuffer<float>& buffer, const DelayParametersV2& parameters) noexcept;
        void processReverb(juce::AudioBuffer<float>& buffer, const ReverbParametersV2& parameters) noexcept;

        bool metering = false;
        float compressorPeak = 0.0f;

        GlobalDelay delay;
        Phaser phaser;
        Compressor compressor;
        StereoChorus chorus;
        PlateReverb reverb;
        LoFi lofi;
        Flanger flanger;
        MasterEq eq;
        Pump pump;
        std::vector<HalfBandUpsampler2x> driveUpsamplers;  // drive shapes at 2x so its harmonics do not alias
        std::vector<HalfBandDecimator2x> driveDecimators;
        std::vector<HalfBandUpsampler4x> driveUpsamplers4;  // High quality: the drive at 4x (0.27.0)
        std::vector<HalfBandDecimator4x> driveDecimators4;
        double driveFactor = 2.0;                           // 2, or 4 at High
        std::vector<float> driveToneStates;                // one-pole low-pass on the shaped signal
        double currentSampleRate = 48000.0;
        bool chorusWasAudible = false;
        float chorusInputGain = 1.0f; // under 1: the chorus's input rising into its emptied line
        float chorusRest = 1.0f;      // 0..1: the chorus faded out (0) at a depth of 0, or in (1)
        bool chorusRestPrimed = false;
        bool delayWasAudible = false;
        bool delayFresh = true;     // nothing played since the rack was cleared: the delay starts at its settings
        bool reverbWasAudible = false;
        bool driveAmountPrimed = false;
        bool prepared = false;

        // C5: per-sample FX mix smoothers — eliminates zipper noise under automation
        juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear> driveMixSmoothed;
        juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear> driveAmountSmoothed;
        juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear> chorusMixSmoothed;
        juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear> reverbMixSmoothed;
        juce::AudioBuffer<float> dryBuffer;   // pre-sized scratch for dry-signal preservation
        std::vector<float> mixRampScratch;    // pre-sized per-sample mix ramp (avoids per-channel smoother advance)
        std::vector<float> drivePreGainScratch, driveToneScratch; // the drive's amount moving: its values per sample
    };
}
