#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <span>
#include <utility>
#include <variant>
#include <vector>

#include <juce_core/juce_core.h>

/*
    V3 module model (docs/design/DESIGN_V3.md section 3).

    A module type is a plain class with four operations and two static descriptors. A Slot holds
    one module of its kind at a time inside a std::variant and switches type with a short
    crossfade, without allocating on the audio thread. Module constructors and prepare() must
    not touch the heap: buffers come from the SlotMemory arena the Slot sized in its own prepare().
*/
namespace coolsynth::synth::v3
{
    /** How many values a slot type may use. There were eight; four were added for the FM operators'
        waves (DECISIONS_LOG.md D117). Saved patches and the matrix know the first eight by their old
        numbers: see firstSlotParameters in ModMatrix.h. */
    inline constexpr int maxSlotParameters = 12;

    /** Every generator's output runs this many samples late, so layered generators stay aligned;
        the voice holds its envelopes for as long at a note's start so the onset meets the sound. */
    inline constexpr int generatorLatencySamples = 2;

    enum class Skew { linear, logarithmic, squared };
    enum class Unit { generic, hertz, milliseconds, decibels, semitones, cents, percent, choice };

    struct ParameterDescriptor
    {
        const char* id = "";     // preset YAML key, e.g. "cutoff"
        const char* name = "";   // display name
        float min = 0.0f;
        float max = 1.0f;
        float def = 0.0f;
        Skew skew = Skew::linear;
        Unit unit = Unit::generic;
        bool modulatable = true;
        const char* options = nullptr; // '|'-separated names of the integer positions, or null
        // What the value means in seconds, where a player reads it as a time: a reverb's Size as the length of
        // its tail (CoolSynth's D373). Rising with the value. Null: shown by its unit.
        double (*seconds)(float units) = nullptr;
    };

    struct ModuleDescriptor
    {
        const char* name = "";
        int cost = 0;            // cost class, summed per voice to cap polyphony
        std::array<ParameterDescriptor, maxSlotParameters> params {};
        int usedParams = 0;
    };

    struct NoteContext
    {
        int noteNumber = 60;
        float velocity = 1.0f;
        int glideFromNote = -1;
        int unisonIndex = 0;
        int unisonCount = 1;
        bool fromArp = false;
    };

    /** How a generator combines with the previous generator slot. */
    // Live (decision D139): a Grain slot's grains come from the generator before it, as it plays. Other types treat it as Off.
    enum class Combine : int { off = 0, sync, ring, fm, am, live };

    class LiveBuffer; // LiveBuffer.h: a voice's recording of the generator before a live Grain slot
    class CircuitWatch; // CircuitWatch.h: the 808's instruments' levels, for a panel (CoolSynth's D313)

    /**
        What a generator hands the next one for its combine mode, in its own output time.
        The pointers cover the samples of its last process() call.
    */
    struct GeneratorLink
    {
        const float* signal = nullptr; // mono, unit level, after its own combine, before level and pan; null is silence
        const float* wraps = nullptr;  // per sample: tau in (0, 1] when its phase wrapped since the previous sample, else -1; null without a phase
    };

    /** Parameter values for one sub-block, in descriptor units with modulation applied. */
    struct SlotParams
    {
        std::array<float, maxSlotParameters> p {};
        float level = 1.0f;          // generators: applied by the voice, not by the module
        float pan = 0.0f;            // generators, -1..1
        float pitchSemitones = 0.0f; // generators: octave, semitone, fine and modulation
        float frequencyHz = 440.0f;  // set by the voice from the note, glide, bend and pitchSemitones
        Combine combine = Combine::off;
        float combineAmount = 0.0f;  // 0..1: FM depth, or the wet share of ring and AM
        const float* modulator = nullptr; // processors: generator 3's signal for this sub-block (unit level, before
                                          // its level and pan), for a filter shaken at audio rate; null is silence
        int userSound = -1;               // generators: a handle of the user's own sound (UserLibrary), or -1
        LiveBuffer* live = nullptr;       // a Grain slot with combine Live: the voice's recording to write and read
        std::uint32_t* takeTurn = nullptr; // a sampled instrument's takes come round in turn: the part's own count (D162 rule 3)
        CircuitWatch* watch = nullptr;     // the 808's generators: where their instruments' levels go; null, none (D313)
        // The 808's generators: the voice's taps, one per CircuitWatch light, for the drums on their own outputs
        // (CoolSynth's D343); a separated light's is written every sample, a null one (or null taps) is in the mix.
        float* const* taps = nullptr;
        // Set by the slot: what this module was given in its last sub-block (at its first, these values), so a module
        // can ramp a value across the sub-block instead of stepping it (the click fixes). Null (a module driven on its
        // own): no ramp.
        const SlotParams* previous = nullptr;
        // A voice's cell (TODO 50): the values hold for cellSamples voice samples, which the host's blocks may cut into
        // pieces; cellDone of them were played before this call. 0: the call is its own sub-block. The slot then hands
        // a piece the values the cell's ramps had reached (`previous`), and the ramps run to the cell's end.
        int cellSamples = 0;
        int cellDone = 0;
    };

    /** How many samples a value ramps over from this call's first: the rest of the voice's cell (TODO 50), or the call. */
    [[nodiscard]] inline int rampLength(const SlotParams& params, int numSamples) noexcept
    {
        return params.cellSamples > 0 ? std::max(numSamples, params.cellSamples - params.cellDone) : numSamples;
    }

    /** A value given once a sub-block, ramped across it from what the module was given the sub-block before: the value
        at sample s of n. Exactly `now` at every sample when it did not move. */
    struct SubBlockRamp
    {
        float from = 0.0f;
        float step = 0.0f;

        SubBlockRamp(float now, float before, int numSamples) noexcept
            : from(before), step((now - before) / static_cast<float>(std::max(1, numSamples))) {}

        [[nodiscard]] float at(int s) const noexcept { return from + step * static_cast<float>(s + 1); }
    };

    /** A generator's combine amount across the sub-block, from the last one's (audit L3). From where it is when the
        mode has just changed: the last amount belonged to another mode (Off's is the setting, unused). */
    [[nodiscard]] inline SubBlockRamp combineAmountRamp(const SlotParams& params, int numSamples) noexcept
    {
        const float now = std::clamp(params.combineAmount, 0.0f, 1.0f);
        const bool sameMode = params.previous != nullptr && params.previous->combine == params.combine;
        return SubBlockRamp(now, sameMode ? std::clamp(params.previous->combineAmount, 0.0f, 1.0f) : now, rampLength(params, numSamples));
    }

    /** One of a module's values ramped across the sub-block from what it was given the sub-block before (audit M1):
        held for the sub-block, a fast route stepped it at 3 kHz. Exactly the value at every sample when it did not
        move. */
    [[nodiscard]] inline SubBlockRamp valueRamp(const SlotParams& params, int index, int numSamples) noexcept
    {
        const float now = params.p[static_cast<std::size_t>(index)];
        return SubBlockRamp(now, params.previous != nullptr ? params.previous->p[static_cast<std::size_t>(index)] : now, rampLength(params, numSamples));
    }

    /** A generator's equal-power pan: the left and right gains of a pan of -1..1. */
    [[nodiscard]] inline std::pair<float, float> panGainsOf(float pan) noexcept
    {
        const float angle = (juce::jlimit(-1.0f, 1.0f, pan) + 1.0f) * 0.25f * juce::MathConstants<float>::pi;
        return { std::cos(angle), std::sin(angle) };
    }

    /** The pan's two gains ramped across the sub-block from the last one's pan (audit M1, TODO 48: a pan route stepped
        once a sub-block). Exactly the pan's gains at every sample when it did not move. */
    struct PanRamp
    {
        SubBlockRamp left, right;

        PanRamp(const SlotParams& params, int numSamples) noexcept
            : PanRamp(params.pan, params.previous != nullptr ? params.previous->pan : params.pan, rampLength(params, numSamples)) {}

        PanRamp(float now, float before, int numSamples) noexcept
            : PanRamp(panGainsOf(now), before == now ? panGainsOf(now) : panGainsOf(before), numSamples) {}

        [[nodiscard]] float leftAt(int s) const noexcept { return left.at(s); }
        [[nodiscard]] float rightAt(int s) const noexcept { return right.at(s); }

    private:
        PanRamp(std::pair<float, float> now, std::pair<float, float> before, int numSamples) noexcept
            : left(now.first, before.first, numSamples), right(now.second, before.second, numSamples) {}
    };

    /** Arena of floats, sized once off the audio thread; modules take spans from it in prepare(). */
    class SlotMemory final
    {
    public:
        void allocate(std::size_t floats)
        {
            storage.assign(floats, 0.0f);
            used = 0;
        }

        void rewind() noexcept { used = 0; }

        /** Returns a zeroed span, or an empty span (and asserts) when the arena is too small. */
        [[nodiscard]] std::span<float> take(std::size_t floats) noexcept
        {
            if (used + floats > storage.size())
            {
                jassertfalse; // memoryFloats() of the module type under-reported its need
                return {};
            }

            std::span<float> span(storage.data() + used, floats);
            used += floats;
            std::fill(span.begin(), span.end(), 0.0f);
            return span;
        }

        [[nodiscard]] std::size_t capacity() const noexcept { return storage.size(); }
        [[nodiscard]] std::size_t usedFloats() const noexcept { return used; }

        /** The slot's own random seed, from its voice and its place: a module that makes noise starts from it, so every
            voice and slot has its own sequence and the same one in every program (no global count, D162 rule 3). */
        void setSeed(std::uint32_t value) noexcept { seedValue = value; }
        [[nodiscard]] std::uint32_t seed() const noexcept { return seedValue; }

    private:
        std::vector<float> storage;
        std::size_t used = 0;
        std::uint32_t seedValue = 0;
    };

    template <typename T>
    concept Module = requires(T module,
                              double sampleRate,
                              int numSamples,
                              SlotMemory& memory,
                              const NoteContext& note,
                              float* samples,
                              const SlotParams& params)
    {
        { T::descriptor() } -> std::convertible_to<const ModuleDescriptor&>;
        { T::memoryFloats(sampleRate, numSamples) } -> std::convertible_to<std::size_t>;
        module.prepare(sampleRate, numSamples, memory);
        module.reset();
        module.noteOn(note);
        module.process(samples, samples, numSamples, params);
    };

    /** The module types a slot kind accepts, as the parameter layer sees them. */
    struct SlotTypeTable
    {
        int count = 0;
        const ModuleDescriptor& (*descriptor)(int typeIndex) = nullptr;
    };

    namespace detail
    {
        template <typename Variant>
        struct VariantTypes;

        template <typename... Ts>
        struct VariantTypes<std::variant<Ts...>>
        {
            static_assert((Module<Ts> && ...), "every slot type must satisfy the Module concept");

            static constexpr int count = static_cast<int>(sizeof...(Ts));

            static std::size_t maxMemoryFloats(double sampleRate, int maxSubBlock)
            {
                return std::max({ std::size_t { 0 }, Ts::memoryFloats(sampleRate, maxSubBlock)... });
            }

            static const ModuleDescriptor& descriptor(int index)
            {
                static const std::array<const ModuleDescriptor*, sizeof...(Ts)> table { &Ts::descriptor()... };
                return *table[static_cast<std::size_t>(index)];
            }

            static void emplace(std::variant<Ts...>& variant, int index) noexcept
            {
                emplaceImpl(variant, index, std::index_sequence_for<Ts...> {});
            }

            /** True when the type, with these knob values, starts every note from silence by itself (a circuit at
                rest), so the voice may open its amplifier at once (D251). Types that do not say do not. */
            static bool startsFromRest(int index, const float* params) noexcept
            {
                return startsFromRestImpl(index, params, std::index_sequence_for<Ts...> {});
            }

        private:
            template <typename T>
            static bool startsFromRestOf(const float* params) noexcept
            {
                if constexpr (requires { T::startsFromRest(params); })
                    return T::startsFromRest(params);
                else
                    return false;
            }

            template <std::size_t... I>
            static bool startsFromRestImpl(int index, const float* params, std::index_sequence<I...>) noexcept
            {
                bool result = false;
                ((static_cast<int>(I) == index ? static_cast<void>(result = startsFromRestOf<Ts>(params)) : void()), ...);
                return result;
            }

            template <std::size_t... I>
            static void emplaceImpl(std::variant<Ts...>& variant, int index, std::index_sequence<I...>) noexcept
            {
                ((static_cast<int>(I) == index ? static_cast<void>(variant.template emplace<I>()) : void()), ...);
            }
        };
    }

    /**
        One slot of a voice or an effect chain. Variant lists the module types of the slot's kind.

        Type changes are requested from any thread and applied at the start of the next process()
        call: the new module is constructed into the inactive instance, prepared from that
        instance's arena, given the last note, and crossfaded in over crossfadeSeconds while the
        old module keeps running on a copy of the input. A request that arrives during a fade
        waits for the fade to finish.

        Each instance keeps the values it was last given: the one fading out plays on with its own (a slot switched
        off fed the old module the Off type's values, every one at its minimum: audit C2), and while a generator slot
        fades, what it hands the next generator is both instances' links weighted by their fades (audit C3).
    */
    template <typename Variant>
    class Slot final
    {
        using Types = detail::VariantTypes<Variant>;

    public:
        static constexpr int typeCount = Types::count;
        static constexpr double crossfadeSeconds = 0.005;

        static const ModuleDescriptor& descriptorFor(int typeIndex) { return Types::descriptor(typeIndex); }
        static SlotTypeTable typeTable() noexcept { return { typeCount, &Types::descriptor }; }
        /** The type with these knob values starts every note from silence by itself (D251). */
        static bool startsFromRest(int typeIndex, const float* params) noexcept { return Types::startsFromRest(typeIndex, params); }

        /** Message thread. Sizes both arenas and the scratch, applies a pending type at once, prepares the active module. */
        void prepare(double newSampleRate, int newMaxSubBlock, std::uint32_t seed = 0)
        {
            sampleRate = newSampleRate;
            maxSubBlock = std::max(1, newMaxSubBlock);

            const auto floats = Types::maxMemoryFloats(sampleRate, maxSubBlock);
            for (auto& instance : instances)
            {
                instance.memory.allocate(floats);
                instance.memory.setSeed(seed);
            }

            scratchLeft.assign(static_cast<std::size_t>(maxSubBlock), 0.0f);
            scratchRight.assign(static_cast<std::size_t>(maxSubBlock), 0.0f);
            fadeGains.assign(static_cast<std::size_t>(maxSubBlock), 0.0f);
            linkSignal.assign(static_cast<std::size_t>(maxSubBlock), 0.0f);
            linkWraps.assign(static_cast<std::size_t>(maxSubBlock), -1.0f);
            for (auto& instance : instances)
                instance.hasLast = false;

            fadeTotal = std::max(1, static_cast<int>(std::lround(crossfadeSeconds * sampleRate)));
            fadeRemaining = 0;
            restartPending = false;
            blendedLink = false;

            if (const int pending = pendingType.exchange(-1); pending >= 0 && pending < typeCount)
                Types::emplace(instances[active].module, pending);

            prepareInstance(instances[active]);
            prepared = true;
        }

        void reset() noexcept
        {
            fadeRemaining = 0;
            restartPending = false;
            blendedLink = false;
            for (auto& instance : instances)
                instance.hasLast = false;
            std::visit([](auto& module) { module.reset(); }, instances[active].module);
        }

        /** Any thread. Takes effect at the next process() with a crossfade, or at prepare() without one. */
        void requestType(int typeIndex) noexcept
        {
            jassert(typeIndex >= 0 && typeIndex < typeCount);
            pendingType.store(typeIndex);
        }

        /** Audio thread: the same type again in a fresh instance, through the type crossfade, for a list or a mode whose
            change would step under a sounding note (the click fixes' "Lists and modes"): the old instance fades out
            with its old settings, the new one in with the new. Waits for a running fade. startNote false: the new
            instance is not given the note (a kick would be struck again), so it waits silent for the next. */
        void requestRestart(bool startNote = true) noexcept
        {
            restartPending = true;
            restartStartsNote = startNote;
        }

        /** Audio thread, before the sub-block's values are built: a waiting type or restart starts its crossfade now,
            so the incoming module's values are its own type's from its first sub-block (audit C2). */
        void beginSubBlock() noexcept { applyPendingType(); }

        /** Audio thread, for a silent voice about to start a note: applies a waiting type at once, without a crossfade. */
        void switchTypeNow() noexcept
        {
            const int pending = pendingType.exchange(-1);
            fadeRemaining = 0;
            restartPending = false;
            blendedLink = false;
            for (auto& instance : instances)
                instance.hasLast = false;
            if (pending < 0 || pending >= typeCount || pending == typeIndex())
                return;

            Types::emplace(instances[active].module, pending);
            prepareInstance(instances[active]);
            if (noteStarted)
                std::visit([&](auto& module) { module.noteOn(lastNote); }, instances[active].module);
        }

        /** Generator slots: the previous generator's link, handed to every module this slot runs. */
        void setLink(const GeneratorLink& link) noexcept { inputLink = link; }

        /** Generator slots: what the active module hands the next generator, valid until the next process(). */
        [[nodiscard]] GeneratorLink link() const noexcept
        {
            if (blendedLink)
                return blended;
            return linkOf(instances[active]);
        }

        [[nodiscard]] int typeIndex() const noexcept { return static_cast<int>(instances[active].module.index()); }
        [[nodiscard]] const ModuleDescriptor& descriptor() const { return Types::descriptor(typeIndex()); }
        [[nodiscard]] bool isCrossfading() const noexcept { return fadeRemaining > 0; }
        [[nodiscard]] int crossfadeSamples() const noexcept { return fadeTotal; }

        void noteOn(const NoteContext& note) noexcept
        {
            lastNote = note;
            noteStarted = true;
            std::visit([&](auto& module) { module.noteOn(note); }, instances[active].module);
        }

        /** Key up, for the module types that react to it (a string's damper); the others ignore it. */
        void noteOff() noexcept
        {
            std::visit([](auto& module)
            {
                if constexpr (requires { module.noteOff(); })
                    module.noteOff();
            }, instances[active].module);
        }

        /** The voice plays another key without a restart (a retrigger): for the types that pick by key (a slice, D207). */
        void noteChanged(int noteNumber) noexcept
        {
            lastNote.noteNumber = noteNumber;
            std::visit([noteNumber](auto& module)
            {
                if constexpr (requires { module.noteChanged(noteNumber); })
                    module.noteChanged(noteNumber);
            }, instances[active].module);
        }

        /** True while the module plays something that outlasts the key (a slice, D207): the voice releases after it. */
        [[nodiscard]] bool holdsRelease() const noexcept
        {
            return std::visit([](const auto& module)
            {
                if constexpr (requires { module.holdsRelease(); })
                    return module.holdsRelease();
                else
                    return false;
            }, instances[active].module);
        }

        /** The kit types (the 808 families): their quietest ringing instrument's level, -1 when none rings or the type
            is no kit. Asked by the overload's emergency (D222, D258). */
        [[nodiscard]] float quietestInstrumentLevel() const noexcept
        {
            return std::visit([](const auto& module)
            {
                if constexpr (requires { module.quietestInstrumentLevel(); })
                    return module.quietestInstrumentLevel();
                else
                    return -1.0f;
            }, instances[active].module);
        }

        /** The kit types: their quietest ringing instrument fades out over the steal fade, the others ring on (D258).
            False when none rings or the type is no kit. */
        bool shedQuietestInstrument() noexcept
        {
            return std::visit([](auto& module)
            {
                if constexpr (requires { module.shedQuietestInstrument(); })
                    return module.shedQuietestInstrument();
                else
                    return false;
            }, instances[active].module);
        }

        /** Generator slots: true when the module can make no sound until a new note (a one-shot recording that has
            ended, an empty slot) and no other type is on its way in. Types that do not say are never silent. */
        [[nodiscard]] bool silentUntilNextNote() const noexcept
        {
            if (fadeRemaining > 0 || pendingType.load(std::memory_order_relaxed) >= 0)
                return false;
            return std::visit([](const auto& module)
            {
                if constexpr (requires { module.silentUntilNextNote(); })
                    return module.silentUntilNextNote();
                else
                    return false;
            }, instances[active].module);
        }

        /** Every module the slot holds back to its first random numbers: a defined start (D222). */
        void reseed() noexcept
        {
            for (auto& instance : instances)
                std::visit([](auto& module)
                {
                    if constexpr (requires { module.reseed(); })
                        module.reseed();
                }, instance.module);
        }

        /** No other type is fading in or waiting to. */
        [[nodiscard]] bool typeSettled() const noexcept { return fadeRemaining <= 0 && pendingType.load(std::memory_order_relaxed) < 0; }

        /** The layer in legato: the voice slides to another key without a restart. The types that take it hear the key
            and its velocity (the TB-303's slide, which keeps its envelopes and takes the new note's accent, D242). */
        void legato(int noteNumber, float velocity) noexcept
        {
            lastNote.noteNumber = noteNumber;
            std::visit([noteNumber, velocity](auto& module)
            {
                if constexpr (requires { module.legato(noteNumber, velocity); })
                    module.legato(noteNumber, velocity);
            }, instances[active].module);
        }

        /** The same voice plays again without a restart, for the types that are struck (a string, a kick: those that
            take it hear the new note's velocity). */
        void strike(float velocity = 1.0f) noexcept
        {
            std::visit([velocity](auto& module)
            {
                if constexpr (requires { module.strike(velocity); })
                    module.strike(velocity);
                else if constexpr (requires { module.strike(); })
                    module.strike();
            }, instances[active].module);
        }

        void process(float* left, float* right, int numSamples, const SlotParams& params) noexcept
        {
            jassert(prepared && numSamples <= maxSubBlock);
            if (params.cellDone == 0) // a type waits for a cell's start: a piece's values are its cell's type's (TODO 50)
                applyPendingType();
            blendedLink = false;

            if (fadeRemaining <= 0)
            {
                run(instances[active], left, right, numSamples, params, false);
                return;
            }

            // The fading module sees the same input as the new one; generators simply overwrite it.
            std::copy_n(left, numSamples, scratchLeft.data());
            std::copy_n(right, numSamples, scratchRight.data());

            run(instances[active], left, right, numSamples, params, false);
            run(instances[1 - active], scratchLeft.data(), scratchRight.data(), numSamples, params, true);

            const float fadeScale = 1.0f / static_cast<float>(fadeTotal);
            float* const gainsIn = fadeGains.data();
            for (int i = 0; i < numSamples; ++i)
            {
                if (fadeRemaining > 0)
                    --fadeRemaining;

                // A raised cosine, flat where it starts and ends (the inserts' fade, D171): a new instance's own
                // start (a filter from rest) comes in without the linear fade's corner.
                const float done = 1.0f - static_cast<float>(fadeRemaining) * fadeScale;
                const float gainIn = 0.5f - 0.5f * std::cos(juce::MathConstants<float>::pi * done);
                const float gainOut = 1.0f - gainIn;
                gainsIn[i] = gainIn;
                left[i] = left[i] * gainIn + scratchLeft[static_cast<std::size_t>(i)] * gainOut;
                right[i] = right[i] * gainIn + scratchRight[static_cast<std::size_t>(i)] * gainOut;
            }

            // What the next generator combines with fades the same way: both links, each at its instance's gain; the
            // wrap track (sync), which cannot be faded, is the louder instance's.
            const GeneratorLink in = linkOf(instances[active]), out = linkOf(instances[1 - active]);
            if (in.signal != nullptr || out.signal != nullptr || in.wraps != nullptr || out.wraps != nullptr)
            {
                float* const signal = linkSignal.data();
                float* const wraps = linkWraps.data();
                for (int i = 0; i < numSamples; ++i)
                {
                    const float gainIn = gainsIn[i];
                    signal[i] = (in.signal != nullptr ? in.signal[i] * gainIn : 0.0f) + (out.signal != nullptr ? out.signal[i] * (1.0f - gainIn) : 0.0f);
                    const float* const louder = gainIn >= 0.5f ? in.wraps : out.wraps;
                    wraps[i] = louder != nullptr ? louder[i] : -1.0f;
                }
                blended = { in.signal != nullptr || out.signal != nullptr ? signal : nullptr,
                            in.wraps != nullptr || out.wraps != nullptr ? wraps : nullptr };
                blendedLink = true;
            }

            if (fadeRemaining == 0)
            {
                std::visit([](auto& module) { module.reset(); }, instances[1 - active].module);
                instances[1 - active].hasLast = false;
            }
        }

        /** Testing: the active module if it is of type T. */
        template <typename T>
        [[nodiscard]] const T* activeAs() const noexcept
        {
            return std::get_if<T>(&instances[active].module);
        }

        [[nodiscard]] std::size_t memoryCapacityForTesting() const noexcept { return instances[active].memory.capacity(); }
        [[nodiscard]] std::size_t memoryUsedForTesting() const noexcept { return instances[active].memory.usedFloats(); }

    private:
        struct Instance
        {
            Variant module;
            SlotMemory memory;
            SlotParams last {};   // what the module was given in its last sub-block
            SlotParams cellBefore {}; // what it was given before its current cell began (TODO 50)
            bool hasLast = false;
        };

        static GeneratorLink linkOf(const Instance& instance) noexcept
        {
            return std::visit([](const auto& module) -> GeneratorLink
            {
                if constexpr (requires { module.link(); })
                    return module.link();
                else
                    return {};
            }, instance.module);
        }

        void prepareInstance(Instance& instance) noexcept
        {
            instance.memory.rewind();
            instance.hasLast = false;
            std::visit([&](auto& module) { module.prepare(sampleRate, maxSubBlock, instance.memory); }, instance.module);
        }

        void applyPendingType() noexcept
        {
            int pending = pendingType.exchange(-1);
            if (pending == typeIndex())
                pending = -1;
            if (pending < 0 && ! restartPending)
                return;

            if (fadeRemaining > 0)
            {
                // Wait for the running fade; keep the request unless a newer one already replaced it. A restart waits too.
                if (pending >= 0)
                {
                    int expected = -1;
                    pendingType.compare_exchange_strong(expected, pending);
                }
                return;
            }

            restartPending = false;
            const bool startNote = pending >= 0 || restartStartsNote;
            const int next = 1 - active;
            auto& instance = instances[next];
            Types::emplace(instance.module, pending >= 0 ? pending : typeIndex());
            prepareInstance(instance);

            // A list or mode changed in a type that can take over a sounding instance (its phases, its lines, its
            // filters' state) goes on from where the old one is, so the two being crossfaded differ only in that
            // value; any other starts its note.
            bool continued = false;
            if (pending < 0 && restartStartsNote && noteStarted)
                std::visit([&](auto& incoming)
                {
                    using T = std::decay_t<decltype(incoming)>;
                    if constexpr (requires { incoming.continueFrom(incoming); })
                        if (const T* sounding = std::get_if<T>(&instances[active].module))
                        {
                            incoming.continueFrom(*sounding);
                            continued = true;
                        }
                }, instance.module);

            if (noteStarted && startNote && ! continued)
                std::visit([&](auto& module) { module.noteOn(lastNote); }, instance.module);

            active = next;
            fadeRemaining = fadeTotal;
        }

        /** replay: the instance fading out, played on with the values it was last given (audit C2); the rest of the
            sub-block's values (the pitch, the level, the links) as they are now. */
        void run(Instance& instance, float* left, float* right, int numSamples, const SlotParams& params, bool replay) noexcept
        {
            // A module only ever sees values inside its own descriptor ranges, also while it fades out.
            const auto& descriptor = Types::descriptor(static_cast<int>(instance.module.index()));
            SlotParams clamped = params;
            if (replay && instance.hasLast)
                clamped.p = instance.last.p;
            else
                for (int i = 0; i < descriptor.usedParams; ++i)
                {
                    const auto& range = descriptor.params[static_cast<std::size_t>(i)];
                    clamped.p[static_cast<std::size_t>(i)] = std::clamp(params.p[static_cast<std::size_t>(i)], range.min, range.max);
                }

            SlotParams previous = instance.hasLast ? instance.last : clamped;
            if (params.cellDone > 0 && params.cellSamples > 0 && instance.hasLast)
            {
                // A piece of a cell the host's block cut (TODO 50): its ramps go on from where they stood when the cell's
                // first piece ended, so the two pieces play as one sub-block would.
                const float t = static_cast<float>(params.cellDone) / static_cast<float>(params.cellSamples);
                const auto along = [t](float before, float now) { return before + (now - before) * t; };
                const SlotParams& before = instance.cellBefore;
                previous = clamped;
                for (std::size_t i = 0; i < previous.p.size(); ++i)
                    previous.p[i] = along(before.p[i], clamped.p[i]);
                previous.level = along(before.level, clamped.level);
                previous.pan = along(before.pan, clamped.pan);
                previous.combineAmount = before.combine == clamped.combine ? along(before.combineAmount, clamped.combineAmount) : clamped.combineAmount;
            }
            else
                instance.cellBefore = previous;
            clamped.previous = &previous;
            std::visit([&](auto& module)
            {
                if constexpr (requires { module.setLink(inputLink); })
                    module.setLink(inputLink);
                module.process(left, right, numSamples, clamped);
            }, instance.module);
            clamped.previous = nullptr;
            instance.last = clamped;
            instance.hasLast = true;
        }

        std::array<Instance, 2> instances {};
        int active = 0;
        std::atomic<int> pendingType { -1 };
        bool restartPending = false;
        bool restartStartsNote = true;
        std::vector<float> scratchLeft, scratchRight, fadeGains, linkSignal, linkWraps;
        GeneratorLink blended {};
        bool blendedLink = false;
        double sampleRate = 48000.0;
        int maxSubBlock = 0;
        int fadeTotal = 1;
        int fadeRemaining = 0;
        NoteContext lastNote {};
        GeneratorLink inputLink {};
        bool noteStarted = false;
        bool prepared = false;
    };
}
