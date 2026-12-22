#pragma once

/*
    The arpeggiator's choices, as the engine plays them. They keep the namespace they had in parameters/ParameterIDs.h,
    which includes this header, so every use reads as before; the engine needs no parameter ID to use them (D265).
*/
namespace coolsynth::parameters
{
    /** Div: thirteen divisions in the designer's order (CoolSynth 0.29.0): the straight ones, the triplets, the dotted
        ones. Before 0.29.0 there were six, in another order (quarter, eighth, eighth triplet, sixteenth, sixteenth
        triplet, thirty-second); a saved sound's old index is converted on load. */
    enum class ArpRateChoice : int
    {
        whole = 0,
        half = 1,
        quarter = 2,
        eighth = 3,
        sixteenth = 4,
        thirtySecond = 5,
        quarterTriplet = 6,
        eighthTriplet = 7,
        sixteenthTriplet = 8,
        thirtySecondTriplet = 9,
        quarterDotted = 10,
        eighthDotted = 11,
        sixteenthDotted = 12,
    };

    inline constexpr int arpRateChoiceCount = 13;

    /** One step of a division in beats, as num / den (CoolSynth 0.29.0). */
    struct ArpStepBeats
    {
        int num = 1;
        int den = 4;
    };

    [[nodiscard]] constexpr ArpStepBeats arpStepBeats(ArpRateChoice rate) noexcept
    {
        switch (rate)
        {
            case ArpRateChoice::whole:               return { 4, 1 };
            case ArpRateChoice::half:                return { 2, 1 };
            case ArpRateChoice::quarter:             return { 1, 1 };
            case ArpRateChoice::eighth:              return { 1, 2 };
            case ArpRateChoice::sixteenth:           return { 1, 4 };
            case ArpRateChoice::thirtySecond:        return { 1, 8 };
            case ArpRateChoice::quarterTriplet:      return { 2, 3 };
            case ArpRateChoice::eighthTriplet:       return { 1, 3 };
            case ArpRateChoice::sixteenthTriplet:    return { 1, 6 };
            case ArpRateChoice::thirtySecondTriplet: return { 1, 12 };
            case ArpRateChoice::quarterDotted:       return { 3, 2 };
            case ArpRateChoice::eighthDotted:        return { 3, 4 };
            case ArpRateChoice::sixteenthDotted:     return { 3, 8 };
        }
        return { 1, 4 };
    }

    /** A saved sound's Arp Rate index from before 0.29.0, as today's Div. */
    [[nodiscard]] constexpr ArpRateChoice arpRateFromBefore0290(int oldIndex) noexcept
    {
        switch (oldIndex)
        {
            case 0: return ArpRateChoice::quarter;
            case 1: return ArpRateChoice::eighth;
            case 2: return ArpRateChoice::eighthTriplet;
            case 4: return ArpRateChoice::sixteenthTriplet;
            case 5: return ArpRateChoice::thirtySecond;
            default: return ArpRateChoice::sixteenth;
        }
    }

    enum class ArpPatternChoice : int
    {
        up = 0,
        down = 1,
        upDown = 2,
        asPlayed = 3,
        converge = 4,
        diverge = 5,
        inside = 6,
        outside = 7,
        random = 8,
        randomWalk = 9,
        chord = 10,
        // CoolSynth 0.35.0 (D672): the orders matched to Bitwig's by name, after the eleven so a saved sound keeps its
        // index. Each walks the sweep (the held notes low to high, then again an octave up for each Oct more); see
        // arpOrderIndex.
        downUp = 11,
        upThenDown = 12,
        downThenUp = 13,
        thumbUp = 14,
        thumbDown = 15,
        pinkyUp = 16,
        pinkyDown = 17,
        divergeUp = 18,
    };

    inline constexpr int arpPatternChoiceCount = 19;

    /** Whether the order is one of 0.35.0's (arpOrderIndex walks it). */
    [[nodiscard]] constexpr bool isArpOrder0350(ArpPatternChoice pattern) noexcept
    {
        return static_cast<int>(pattern) >= static_cast<int>(ArpPatternChoice::downUp)
            && static_cast<int>(pattern) < arpPatternChoiceCount;
    }

    /** 0.35.0's orders: their cycle in steps over a sweep of `total` notes. */
    [[nodiscard]] constexpr int arpOrderCycle(ArpPatternChoice pattern, int total) noexcept
    {
        if (total <= 1)
            return 1;
        switch (pattern)
        {
            case ArpPatternChoice::downUp:     return 2 * total - 2;
            case ArpPatternChoice::upThenDown:
            case ArpPatternChoice::downThenUp: return 2 * total;
            case ArpPatternChoice::thumbUp:
            case ArpPatternChoice::thumbDown:
            case ArpPatternChoice::pinkyUp:
            case ArpPatternChoice::pinkyDown:  return 2 * (total - 1);
            default:                           return total;
        }
    }

    /** 0.35.0's orders: the sweep index (0 the lowest) the walk's step k plays, over a sweep of `total` notes.
        Down/Up: down then up without repeating the ends (Up/Down turned over). Up then Down and Down then Up: the
        ends played twice. Thumb Up and Down: the lowest between each of the others, upwards or downwards. Pinky Up and
        Down: the highest after each of the others, upwards or downwards. Diverge Up: from the middle out, the lower
        first (Diverge turned over). */
    [[nodiscard]] constexpr int arpOrderIndex(ArpPatternChoice pattern, long long k, int total) noexcept
    {
        if (total <= 1)
            return 0;
        const int cycle = arpOrderCycle(pattern, total);
        const int r = static_cast<int>(((k % cycle) + cycle) % cycle);
        switch (pattern)
        {
            case ArpPatternChoice::downUp:     return total - 1 - (r >= total ? 2 * total - 2 - r : r);
            case ArpPatternChoice::upThenDown: return r < total ? r : 2 * total - 1 - r;
            case ArpPatternChoice::downThenUp: return total - 1 - (r < total ? r : 2 * total - 1 - r);
            case ArpPatternChoice::thumbUp:    return (r & 1) == 0 ? 0 : 1 + r / 2;
            case ArpPatternChoice::thumbDown:  return (r & 1) == 0 ? 0 : total - 1 - r / 2;
            case ArpPatternChoice::pinkyUp:    return (r & 1) == 0 ? r / 2 : total - 1;
            case ArpPatternChoice::pinkyDown:  return (r & 1) == 0 ? total - 2 - r / 2 : total - 1;
            case ArpPatternChoice::divergeUp:
            {
                // Diverge's index (the engine's divergeIndex: the upper middle first), turned over
                const int mid = total / 2, pair = r / 2;
                int index = (r & 1) != 0 ? mid - 1 - pair : mid + pair;
                index = index < 0 ? 0 : (index > total - 1 ? total - 1 : index);
                return total - 1 - index;
            }
            default:                           return r;
        }
    }

    /** Euclid: off (a plain arp) or on (the two loops). */
    enum class ArpRhythmChoice : int
    {
        straight = 0,
        euclidean = 1,
    };
}
