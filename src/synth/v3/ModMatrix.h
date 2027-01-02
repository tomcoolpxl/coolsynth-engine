#pragma once

#include <algorithm>
#include <array>
#include <cmath>

#include "Modulation.h"

/*
    V3 modulation matrix (docs/design/DESIGN_V3.md section 5).

    24 slots per part. Each slot takes a source, bends it with a curve, scales it by its amount
    and, when a via source is set, by that source too, and adds the result into a destination's
    offset. Offsets are in the destination's normalised range (an amount of 1 sweeps a generic
    parameter over its whole range), except pitch, where 1 is 48 semitones, and the LFO rates,
    where 1 is four octaves faster, and the envelope times, where 1 is four octaves (16 times)
    longer. Envelope times are read once per note, when the note starts or retriggers, from the
    note's own sources and the part's current ones. The VCA destination scales the voice: its gain is 1 plus the
    offset, held between 0 and 1, so negative amounts duck and a unipolar LFO gates.

    Destination numbers are part of saved patches: add new ones only at the end.
*/
namespace coolsynth::synth::v3
{
    inline constexpr int matrixSlotCount = 24;
    inline constexpr float matrixPitchSemitones = 48.0f;
    inline constexpr float matrixRateOctaves = 4.0f;

    enum class ModCurve : int { linear = 0, unipolar, exponential, logarithmic, sCurve, quantized };
    inline constexpr int modCurveCount = 6;

    /**
        A source value bent by a curve. Unipolar turns -1..1 into 0..1; the others keep the sign.
        Quantized passes the source unchanged here: the slot's whole contribution is rounded at its
        destination instead, to whole semitones on pitch and to sixteenths of the range elsewhere.
    */
    [[nodiscard]] inline float applyCurve(ModCurve curve, float x) noexcept
    {
        const float a = std::min(1.0f, std::abs(x));
        switch (curve)
        {
            case ModCurve::linear:      return x;
            case ModCurve::unipolar:    return 0.5f * (x + 1.0f);
            case ModCurve::exponential: return std::copysign(a * a, x);
            case ModCurve::logarithmic: return std::copysign(std::sqrt(a), x);
            case ModCurve::sCurve:      return std::copysign(a * a * (3.0f - 2.0f * a), x);
            case ModCurve::quantized:   return x;
        }
        return x;
    }

    namespace modDestination
    {
        inline constexpr int none = 0;
        inline constexpr int pitch = 1;    // every key-tracked generator, semitones
        inline constexpr int vca = 2;
        inline constexpr int pan = 3;
        inline constexpr int lfo1Rate = 4;
        inline constexpr int lfo2Rate = 5;
        inline constexpr int generatorBase = 6;
        inline constexpr int firstSlotParameters = 8; // P1..P8 keep the numbers they had when a slot had eight values
        inline constexpr int extraSlotParameters = maxSlotParameters - firstSlotParameters; // P9 and up, added at the end
        inline constexpr int generatorFields = 4 + firstSlotParameters; // pitch, level, pan, amount, then P1..P8
        inline constexpr int generatorSlots = 3;
        inline constexpr int processorBase = generatorBase + generatorSlots * generatorFields;
        inline constexpr int processorSlots = 3;
        inline constexpr int envelopeTimeBase = processorBase + processorSlots * firstSlotParameters;
        inline constexpr int envelopeTimes = 3;
        inline constexpr int extraGeneratorBase = envelopeTimeBase + envelopeTimes;
        inline constexpr int extraProcessorBase = extraGeneratorBase + generatorSlots * extraSlotParameters;
        // CoolSynth 0.23.0: the layer's Accent amount (added to its 0..1) and its Slide time (added to the knob's 0..1
        // position, the time its square over Voice::slideMostSeconds)
        inline constexpr int accent = extraProcessorBase + processorSlots * extraSlotParameters;
        inline constexpr int slide = accent + 1;
        // CoolSynth 0.28.0: each source slot's End (a Sample's), added to its 0..1, after everything before
        inline constexpr int generatorEndBase = slide + 1;
        inline constexpr int count = generatorEndBase + generatorSlots;

        [[nodiscard]] constexpr int generatorEnd(int slot) noexcept { return generatorEndBase + slot; }
        [[nodiscard]] constexpr bool isGeneratorEnd(int destination) noexcept
        {
            return destination >= generatorEndBase && destination < generatorEndBase + generatorSlots;
        }

        [[nodiscard]] constexpr bool isEnvelopeTime(int destination) noexcept
        {
            return destination >= envelopeTimeBase && destination < envelopeTimeBase + envelopeTimes;
        }

        namespace generatorField
        {
            inline constexpr int pitch = 0;
            inline constexpr int level = 1;
            inline constexpr int pan = 2;
            inline constexpr int amount = 3;
            inline constexpr int firstParameter = 4;
        }

        [[nodiscard]] constexpr int generator(int slot, int field) noexcept { return generatorBase + slot * generatorFields + field; }
        [[nodiscard]] constexpr int generatorParameter(int slot, int index) noexcept
        {
            return index < firstSlotParameters ? generator(slot, generatorField::firstParameter + index)
                                               : extraGeneratorBase + slot * extraSlotParameters + (index - firstSlotParameters);
        }
        [[nodiscard]] constexpr int processorParameter(int slot, int index) noexcept
        {
            return index < firstSlotParameters ? processorBase + slot * firstSlotParameters + index
                                               : extraProcessorBase + slot * extraSlotParameters + (index - firstSlotParameters);
        }
    }

    /** Whether a destination is a pitch, in semitones: the whole layer's or a generator's. */
    [[nodiscard]] constexpr bool isPitchDestination(int destination) noexcept
    {
        namespace d = modDestination;
        return destination == d::pitch
               || (destination >= d::generatorBase && destination < d::processorBase
                   && (destination - d::generatorBase) % d::generatorFields == d::generatorField::pitch);
    }

    struct MatrixSlot
    {
        ModSource source = ModSource::none;
        int destination = modDestination::none;
        float amount = 0.0f;
        ModSource via = ModSource::none;
        ModCurve curve = ModCurve::linear;

        bool operator==(const MatrixSlot&) const = default;
    };

    /** The slots that do something, packed at the front. */
    struct MatrixSettings
    {
        std::array<MatrixSlot, matrixSlotCount> slots {};
        int count = 0;

        bool operator==(const MatrixSettings&) const = default;

        /** Keeps a slot only when it has a source, a destination and an amount. */
        void add(const MatrixSlot& slot) noexcept
        {
            if (count < matrixSlotCount && slot.source != ModSource::none && slot.destination > modDestination::none
                && slot.destination < modDestination::count && slot.amount != 0.0f)
                slots[static_cast<std::size_t>(count++)] = slot;
        }
    };

    /** Everything one evaluation adds, per destination. */
    struct MatrixOffsets
    {
        std::array<SlotOffsets, modDestination::generatorSlots> generators {};
        std::array<SlotOffsets, modDestination::processorSlots> processors {};
        float pitchSemitones = 0.0f;
        float vca = 0.0f;
        float pan = 0.0f;
        std::array<float, 2> lfoRateOctaves {};
        std::array<float, modDestination::envelopeTimes> envelopeTimeOctaves {};
        float accent = 0.0f; // on the Accent amount, 0..1 (0.23.0)
        float slide = 0.0f;  // on the Slide knob's position, 0..1 (0.23.0)

        void clear() noexcept
        {
            for (auto& g : generators)
                g.clear();
            for (auto& p : processors)
                p.clear();
            pitchSemitones = vca = pan = accent = slide = 0.0f;
            lfoRateOctaves = {};
            envelopeTimeOctaves = {};
        }
    };

    inline void addToDestination(int destination, float value, MatrixOffsets& out) noexcept
    {
        namespace d = modDestination;
        if (d::isEnvelopeTime(destination))
        {
            out.envelopeTimeOctaves[static_cast<std::size_t>(destination - d::envelopeTimeBase)] += value * matrixRateOctaves;
            return;
        }
        if (destination == d::accent)
        {
            out.accent += value;
            return;
        }
        if (destination == d::slide)
        {
            out.slide += value;
            return;
        }
        if (d::isGeneratorEnd(destination))
        {
            out.generators[static_cast<std::size_t>(destination - d::generatorEndBase)].end += value;
            return;
        }
        if (destination >= d::extraProcessorBase)
        {
            const int index = destination - d::extraProcessorBase;
            const int slot = index / d::extraSlotParameters;
            if (slot < d::processorSlots)
                out.processors[static_cast<std::size_t>(slot)].p[static_cast<std::size_t>(d::firstSlotParameters + index % d::extraSlotParameters)] += value;
            return;
        }
        if (destination >= d::extraGeneratorBase)
        {
            const int index = destination - d::extraGeneratorBase;
            out.generators[static_cast<std::size_t>(index / d::extraSlotParameters)]
                .p[static_cast<std::size_t>(d::firstSlotParameters + index % d::extraSlotParameters)] += value;
            return;
        }
        if (destination >= d::processorBase)
        {
            const int index = destination - d::processorBase;
            const int slot = index / d::firstSlotParameters;
            if (slot < d::processorSlots)
                out.processors[static_cast<std::size_t>(slot)].p[static_cast<std::size_t>(index % d::firstSlotParameters)] += value;
            return;
        }
        if (destination >= d::generatorBase)
        {
            const int index = destination - d::generatorBase;
            auto& g = out.generators[static_cast<std::size_t>(index / d::generatorFields)];
            const int field = index % d::generatorFields;
            switch (field)
            {
                case d::generatorField::pitch:  g.pitchSemitones += value * matrixPitchSemitones; break;
                case d::generatorField::level:  g.level += value; break;
                case d::generatorField::pan:    g.pan += value; break;
                case d::generatorField::amount: g.amount += value; break;
                default: g.p[static_cast<std::size_t>(field - d::generatorField::firstParameter)] += value; break;
            }
            return;
        }
        switch (destination)
        {
            case d::pitch:    out.pitchSemitones += value * matrixPitchSemitones; break;
            case d::vca:      out.vca += value; break;
            case d::pan:      out.pan += value; break;
            case d::lfo1Rate: out.lfoRateOctaves[0] += value * matrixRateOctaves; break;
            case d::lfo2Rate: out.lfoRateOctaves[1] += value * matrixRateOctaves; break;
            default: break;
        }
    }

    /** Whole semitones on a pitch destination, sixteenths of the range elsewhere. */
    [[nodiscard]] inline float quantizeContribution(int destination, float value) noexcept
    {
        const float steps = isPitchDestination(destination) ? matrixPitchSemitones : 16.0f;
        return std::round(value * steps) / steps;
    }

    /** What a slot adds to its destination now, in the amount's unit (a pitch's 1 is matrixPitchSemitones), from its
        source's and its via's values; the via's value is read only when the slot has one. */
    [[nodiscard]] inline float slotContribution(const MatrixSlot& slot, float source, float via) noexcept
    {
        float value = applyCurve(slot.curve, source) * slot.amount;
        if (slot.via != ModSource::none)
            value *= via;
        return slot.curve == ModCurve::quantized ? quantizeContribution(slot.destination, value) : value;
    }

    /** True when a row that does something goes to `destination`. */
    [[nodiscard]] inline bool matrixRoutes(const MatrixSettings& matrix, int destination) noexcept
    {
        for (int i = 0; i < matrix.count; ++i)
            if (matrix.slots[static_cast<std::size_t>(i)].destination == destination)
                return true;
        return false;
    }

    /** Clears `out` and adds every slot of `matrix` for the current source values. */
    inline void evaluateMatrix(const MatrixSettings& matrix, const ModSources& sources, MatrixOffsets& out) noexcept
    {
        out.clear();
        for (int i = 0; i < matrix.count; ++i)
        {
            const auto& slot = matrix.slots[static_cast<std::size_t>(i)];
            addToDestination(slot.destination, slotContribution(slot, sources.get(slot.source), sources.get(slot.via)), out);
        }
    }
}
