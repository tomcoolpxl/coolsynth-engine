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
    };

    /** Euclid: off (a plain arp) or on (the two loops). */
    enum class ArpRhythmChoice : int
    {
        straight = 0,
        euclidean = 1,
    };
}
