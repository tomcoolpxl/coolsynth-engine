#pragma once

#include <algorithm>

namespace coolsynth::synth
{
    /**
        A value an effect is given once a block moved across the block from the last block's, in a straight line
        (the click fixes' "Effect values without a ramp", audit C15, TODO 48): an effect route hands the rack its
        values once a 32-sample piece, and a value held for the piece stepped there. A fresh ramp starts at its value;
        one that did not move gives exactly its value at every sample.
    */
    struct BlockRamp
    {
        float from = 0.0f, step = 0.0f, last = 0.0f;
        bool primed = false;

        void begin(float now, int numSamples) noexcept
        {
            from = primed ? last : now;
            step = (now - from) / static_cast<float>(std::max(1, numSamples));
            last = now;
            primed = true;
        }

        [[nodiscard]] bool moving() const noexcept { return step != 0.0f; }
        [[nodiscard]] float at(int i) const noexcept { return moving() ? from + step * static_cast<float>(i + 1) : last; }
        void reset() noexcept { primed = false; }
    };
}
