#include "GlobalDelay.h"

#include <algorithm>
#include <cmath>

namespace coolsynth::synth
{
    void GlobalDelay::prepare(double sampleRate, int /*samplesPerBlock*/, int outputChannelCount)
    {
        currentSampleRate = std::max(1000.0, sampleRate);

        // Longest delay plus room for the interpolation neighbours.
        bufferLength = static_cast<int>(std::ceil(currentSampleRate * (maxDelayTimeMs / 1000.0))) + 8;

        channels.assign(static_cast<size_t>(std::max(1, outputChannelCount)), Channel {});
        for (auto& channel : channels)
            channel.buffer.assign(static_cast<size_t>(bufferLength), 0.0f);

        timeSlewCoefficient = std::exp(-1.0f / static_cast<float>(currentSampleRate * timeSlewSeconds));
        lowPassCoefficient = 1.0f - std::exp(-2.0f * juce::MathConstants<float>::pi * feedbackLowPassHz
                                             / static_cast<float>(currentSampleRate));
        highPassCoefficient = std::exp(-2.0f * juce::MathConstants<float>::pi * feedbackHighPassHz
                                       / static_cast<float>(currentSampleRate));

        feedbackSmoother.reset(currentSampleRate, parameterSmoothingSeconds);
        mixSmoother.reset(currentSampleRate, parameterSmoothingSeconds);
        modeStep = static_cast<float>(1.0 / std::max(1.0, modeFadeSeconds * currentSampleRate));

        reset();
        prepared = true;
    }

    void GlobalDelay::reset() noexcept
    {
        clear();
        currentDelaySamples = delayMsToSamples(250.0f);
        targetDelaySamples = currentDelaySamples;
        feedbackSmoother.setCurrentAndTargetValue(0.25f);
        mixSmoother.setCurrentAndTargetValue(0.0f);
        primed = false;
        mixFromRest = false;
        modeFade = ModeFade::none;
        modeGain = 1.0f;
        inputGain = 1.0f;
    }

    void GlobalDelay::clear() noexcept
    {
        for (auto& channel : channels)
        {
            std::fill(channel.buffer.begin(), channel.buffer.end(), 0.0f);
            channel.writeIndex = 0;
            channel.lowPassState = 0.0f;
            channel.highPassState = 0.0f;
            channel.highPassPreviousInput = 0.0f;
        }
        modeFade = ModeFade::none;
        modeGain = 1.0f;
    }

    void GlobalDelay::process(juce::AudioBuffer<float>& buffer,
                              const DelayParametersV2& parameters) noexcept
    {
        if (! prepared || bufferLength < 8)
            return;

        updateTargets(parameters);
        const int numChannels = juce::jmin(buffer.getNumChannels(), static_cast<int>(channels.size()));
        const int numSamples = buffer.getNumSamples();
        const bool pingPong = parameters.pingPong && numChannels >= 2;

        if (! primed)
        {
            // The first block after a reset starts at the settings: gliding from the default time
            // would bend the first echoes of a freshly loaded patch, and ramping the mix would let
            // its dry signal through. Back from a rest at a mix of 0, the mix rises from there.
            currentDelaySamples = targetDelaySamples;
            feedbackSmoother.setCurrentAndTargetValue(feedbackSmoother.getTargetValue());
            const float mixTarget = mixSmoother.getTargetValue();
            mixSmoother.setCurrentAndTargetValue(mixFromRest ? 0.0f : mixTarget);
            mixSmoother.setTargetValue(mixTarget);
            mixFromRest = false;
            primed = true;
            if (pingPong != pingPongActive)
            {
                clear(); // nothing is echoing yet: the mode switches at once
                pingPongActive = pingPong;
            }
        }

        // The two modes leave very different echoes in the lines: the echoes fade out, the lines clear and the mode
        // switches, and the echoes fade back in.
        if (modeFade == ModeFade::none && pingPong != pingPongActive)
            modeFade = ModeFade::out;
        if (modeFade == ModeFade::out && modeGain <= 0.0f)
        {
            clear();
            pingPongActive = pingPong;
            modeFade = ModeFade::in;
            modeGain = 0.0f;
            inputGain = 0.0f;
        }
        const auto nextMix = [this]() noexcept
        {
            const float mix = mixSmoother.getNextValue();
            if (modeFade == ModeFade::none)
                return mix;
            modeGain = modeFade == ModeFade::out ? std::max(0.0f, modeGain - modeStep) : std::min(1.0f, modeGain + modeStep);
            if (modeFade == ModeFade::in && modeGain >= 1.0f)
                modeFade = ModeFade::none;
            return mix * raisedCosine(modeGain);
        };

        if (pingPongActive) // the mode playing: the old one until its echoes have faded
        {
            auto& left = channels[0];
            auto& right = channels[1];
            for (int sample = 0; sample < numSamples; ++sample)
            {
                currentDelaySamples += (targetDelaySamples - currentDelaySamples) * (1.0f - timeSlewCoefficient);
                const float feedback = feedbackSmoother.getNextValue();
                const float mix = nextMix();

                const float dryL = buffer.getSample(0, sample);
                const float dryR = buffer.getSample(1, sample);
                const float wetL = readHermite(left, currentDelaySamples);
                const float wetR = readHermite(right, currentDelaySamples);

                // Each line's echo, darkened, feeds the other line: left, right, left, ...
                const float toRight = std::tanh(feedbackFilter(left, wetL) * feedback);
                float toLeft = 0.5f * (dryL + dryR) * nextInputGain() + std::tanh(feedbackFilter(right, wetR) * feedback);
                if (std::abs(toLeft) < 1.0e-7f)
                    toLeft = 0.0f;

                left.buffer[static_cast<size_t>(left.writeIndex)] = toLeft;
                right.buffer[static_cast<size_t>(right.writeIndex)] = std::abs(toRight) < 1.0e-7f ? 0.0f : toRight;
                left.writeIndex = (left.writeIndex + 1) % bufferLength;
                right.writeIndex = (right.writeIndex + 1) % bufferLength;

                buffer.setSample(0, sample, dryL + (wetL - dryL) * mix);
                buffer.setSample(1, sample, dryR + (wetR - dryR) * mix);
            }
            return;
        }

        for (int sample = 0; sample < numSamples; ++sample)
        {
            // Slew the delay time so knob moves glide the repeats like a tape head moving.
            currentDelaySamples += (targetDelaySamples - currentDelaySamples) * (1.0f - timeSlewCoefficient);
            const float feedback = feedbackSmoother.getNextValue();
            const float mix = nextMix();
            const float inGain = nextInputGain();

            for (int ch = 0; ch < numChannels; ++ch)
            {
                auto& channel = channels[static_cast<size_t>(ch)];
                const float dry = buffer.getSample(ch, sample);
                const float wet = readHermite(channel, currentDelaySamples);

                // Feedback path: darken, thin out, then soft-clip so runaway settings stay musical.
                float feedbackInput = dry * inGain + std::tanh(feedbackFilter(channel, wet) * feedback);

                if (std::abs(feedbackInput) < 1.0e-7f)
                    feedbackInput = 0.0f;

                channel.buffer[static_cast<size_t>(channel.writeIndex)] = feedbackInput;
                channel.writeIndex = (channel.writeIndex + 1) % bufferLength;

                buffer.setSample(ch, sample, dry + (wet - dry) * mix);
            }
        }
    }

    float GlobalDelay::feedbackFilter(Channel& channel, float wet) const noexcept
    {
        channel.lowPassState += (wet - channel.lowPassState) * lowPassCoefficient;
        const float darkened = channel.lowPassState;
        channel.highPassState = highPassCoefficient * (channel.highPassState + darkened - channel.highPassPreviousInput);
        channel.highPassPreviousInput = darkened;
        return channel.highPassState;
    }

    float GlobalDelay::clampDelayMs(float timeMs) const noexcept
    {
        return juce::jlimit(minDelayTimeMs, maxDelayTimeMs, timeMs);
    }

    float GlobalDelay::delayMsToSamples(float timeMs) const noexcept
    {
        const float samples = clampDelayMs(timeMs) * static_cast<float>(currentSampleRate) / 1000.0f;
        return juce::jlimit(2.0f, static_cast<float>(bufferLength - 4), samples);
    }

    float GlobalDelay::readHermite(const Channel& channel, float delaySamples) const noexcept
    {
        const float clamped = juce::jlimit(2.0f, static_cast<float>(bufferLength - 4), delaySamples);
        const int whole = static_cast<int>(clamped);
        const float t = clamped - static_cast<float>(whole);

        const auto sampleAt = [&](int offsetBack) noexcept
        {
            int index = channel.writeIndex - offsetBack;
            while (index < 0)
                index += bufferLength;
            return channel.buffer[static_cast<size_t>(index % bufferLength)];
        };

        const float xm1 = sampleAt(whole - 1);
        const float x0 = sampleAt(whole);
        const float x1 = sampleAt(whole + 1);
        const float x2 = sampleAt(whole + 2);

        const float c1 = 0.5f * (x1 - xm1);
        const float c2 = xm1 - 2.5f * x0 + 2.0f * x1 - 0.5f * x2;
        const float c3 = 0.5f * (x2 - xm1) + 1.5f * (x0 - x1);
        return ((c3 * t + c2) * t + c1) * t + x0;
    }

    void GlobalDelay::updateTargets(const DelayParametersV2& parameters) noexcept
    {
        targetDelaySamples = delayMsToSamples(parameters.timeMs);
        feedbackSmoother.setTargetValue(juce::jlimit(0.0f, maxFeedback, parameters.feedback));
        mixSmoother.setTargetValue(juce::jlimit(0.0f, 1.0f, parameters.mix));
    }
}
