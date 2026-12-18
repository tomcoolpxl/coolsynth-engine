#pragma once

#include <algorithm>

#include "Module.h"

/* The "Off" type of every slot kind: costs nothing, a generator renders silence, a processor passes through. */
namespace coolsynth::synth::v3
{
    struct OffGenerator final
    {
        static const ModuleDescriptor& descriptor()
        {
            static const ModuleDescriptor d { "Off", 0, {}, 0 };
            return d;
        }
        static std::size_t memoryFloats(double, int) { return 0; }

        void prepare(double, int, SlotMemory&) noexcept {}
        void reset() noexcept {}
        void noteOn(const NoteContext&) noexcept {}
        void setLink(const GeneratorLink&) noexcept {}
        [[nodiscard]] GeneratorLink link() const noexcept { return {}; }
        /** Nothing to play, ever (TODO 10). */
        [[nodiscard]] bool silentUntilNextNote() const noexcept { return true; }

        void process(float* left, float* right, int numSamples, const SlotParams&) noexcept
        {
            std::fill_n(left, numSamples, 0.0f);
            std::fill_n(right, numSamples, 0.0f);
        }
    };

    struct OffProcessor final
    {
        static const ModuleDescriptor& descriptor()
        {
            static const ModuleDescriptor d { "Off", 0, {}, 0 };
            return d;
        }
        static std::size_t memoryFloats(double, int) { return 0; }

        void prepare(double, int, SlotMemory&) noexcept {}
        void reset() noexcept {}
        void noteOn(const NoteContext&) noexcept {}
        void process(float*, float*, int, const SlotParams&) noexcept {}
    };

    /** A generator type that left the synth (CoolSynth's D590, D593: the Kick, the TB-303 and the 808 kit's three). Its number stays taken for good
        and is never given to another type; a slot set to it plays as Off. One type per number, so the variant's
        alternatives stay distinct. */
    template <int TypeNumber>
    struct RetiredGenerator final
    {
        static const ModuleDescriptor& descriptor()
        {
            static const ModuleDescriptor d { "Off", 0, {}, 0 };
            return d;
        }
        static std::size_t memoryFloats(double, int) { return 0; }

        void prepare(double, int, SlotMemory&) noexcept {}
        void reset() noexcept {}
        void noteOn(const NoteContext&) noexcept {}
        void setLink(const GeneratorLink&) noexcept {}
        [[nodiscard]] GeneratorLink link() const noexcept { return {}; }
        [[nodiscard]] bool silentUntilNextNote() const noexcept { return true; }

        void process(float* left, float* right, int numSamples, const SlotParams&) noexcept
        {
            std::fill_n(left, numSamples, 0.0f);
            std::fill_n(right, numSamples, 0.0f);
        }
    };

    static_assert(Module<OffGenerator>);
    static_assert(Module<OffProcessor>);
    static_assert(Module<RetiredGenerator<0>>);
}
