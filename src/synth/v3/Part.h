#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <vector>

#include "synth/Arpeggiator.h"
#include "synth/HalfBand2x.h"
#include "ArpKeys.h"
#include "ChordMemory.h"
#include "EffectRoutes.h"
#include "GlobalModulators.h"
#include "LiveTrace.h"
#include "Voice.h"

/*
    V3 part (docs/design/DESIGN_V3.md sections 6 and 7): one patch playing on a pool of voices.

    The note layer runs in this order: chord memory (one key plays a chord, see ChordMemory.h),
    the arpeggiator (reused unchanged, with the rule that a note-on is absorbed before steps are
    generated and a note-off after, so a tap shorter than a block still fires), then the play
    mode, then the allocator. Voices render at twice the host
    rate into one bus with a fixed headroom, so a held note never changes level when others join;
    the bus is decimated once per part.

    Allocation in poly mode: a key that is still sounding takes its own voice again, so repeated
    notes never stack; otherwise the least recently used silent voice, then the quietest released
    voice, then the quietest voice held only by the pedal, then the oldest held voice. Voices
    above the polyphony limit finish what they play and are not used again. Mono and legato play
    one voice from a note stack with last, low or high priority and return to a held key on
    release; legato keeps the envelopes running across overlapping keys. Unison stacks 2 to 8
    voices on one note, spread in pitch and across the stereo field. Kit (D252) plays every note on
    one voice: each note strikes it again, note-offs are ignored and nothing is stolen, and the
    voice lets go once it has rung out. It was made for the 808 kit sources, which left in CoolSynth
    0.21.0 (D593); a sound saved in it still plays so. Glide can be limited to overlapping keys.

    The global LFOs, the step modulator, the chaos source and the smoothed macros run whether or
    not anything sounds, one value per voice sub-block; the LFOs and the step modulator restart
    at the first note after silence and, with Retrigger (or an LFO's One Shot) on, at the first key after every key was
    up for a sample at least, whatever still rings (a release, the pedal): notes end to end are one phrase, in
    whichever order a sample's note-off and note-on come. The global envelope's gate follows the keys as played,
    before chord memory and the arpeggiator: it opens with the first key of a phrase (or every key) and closes when
    the last key and the pedal are up and no latched arp notes remain. Synced, its times are
    written as at 120 BPM and scale with the tempo. Tempo is the host's when it reports one, otherwise
    the arpeggiator's internal tempo, so the arp and synced LFOs always agree.
*/
namespace coolsynth::synth::v3
{
    using coolsynth::synth::Arpeggiator;
    using coolsynth::synth::ArpParametersV2;
    using coolsynth::synth::EngineMidiEvent;
    using coolsynth::synth::EngineMidiEventType;
    using coolsynth::synth::EngineTransportInfo;

    enum class PlayMode : int { poly = 0, mono, legato, unison, kit }; // new modes only at the end
    enum class KeyPriority : int { last = 0, low, high };
    /** When the global envelope starts: at the first key of a phrase (none other held), or at every key. */
    enum class GenvTrigger : int { firstNote = 0, everyNote };
    /** The sound's macros (CoolSynth's D375, D380): one set of 8 for the whole sound. The app gives both parts the same
        8 values; each part smooths and reads its copy as before. */
    inline constexpr int macroCount = 8;
    /** The ModSource of macro `index` (0 to macroCount - 1): 1 to 4 sit after Step, 5 to 8 after Chaos. */
    [[nodiscard]] inline constexpr ModSource macroSource(int index) noexcept
    {
        return index < 4 ? static_cast<ModSource>(static_cast<int>(ModSource::macro1) + index)
                         : static_cast<ModSource>(static_cast<int>(ModSource::macro5) + index - 4);
    }

    /** How the two layers share the keys (D190): both on every key, by key (A low, B high, by each layer's key
        range), or by velocity (soft A, hard B, with a crossfade). A layer with every slot Off is left out. */
    enum class PartMode : int { stack = 0, split, velocity };

    struct PartSettings;
    /** True when every generator and processor slot of a layer is Off: it makes no sound and is left out (D190). */
    [[nodiscard]] bool layerEmpty(const PartSettings& settings) noexcept;

    /** A part's place in the patch: where it sits in the mix and which keys reach it (see EngineV3.h). */
    struct PartMix
    {
        float levelDb = 0.0f;
        float pan = 0.0f;                        // -1..1, a balance
        int transpose = 0;                       // semitones, on the keys the part is sent
        float fineCents = 0.0f;
        int keyLow = 0, keyHigh = 127;           // Split only
        int velocityLow = 1, velocityHigh = 127; // whenever both parts play
        float fx = 1.0f;                         // the share that passes through the effects; the rest joins after them

        bool operator==(const PartMix&) const = default;
    };

    struct PartSettings
    {
        VoiceSettings voice {};
        PlayMode playMode = PlayMode::poly;
        KeyPriority keyPriority = KeyPriority::last;
        int polyphony = 16;
        int unisonVoices = 4;
        float unisonDetuneCents = 15.0f; // outermost voice; the others are spread evenly inside
        float unisonSpread = 0.7f;       // pan of the outermost voices
        float voiceSpread = 0.0f;        // poly: how far each voice sits from the centre, at its own place (voicePlace)
        float bendRangeSemitones = 2.0f;
        bool glideLegatoOnly = false;
        std::array<LfoSettings, globalLfoCount> globalLfos {}; // GLFO1, GLFO2: one phase for every voice
        Envelope::Parameters globalEnvelope {};  // GENV; times in seconds, as at 120 BPM when synced
        bool globalEnvelopeSync = false;
        GenvTrigger globalEnvelopeTrigger = GenvTrigger::firstNote;
        StepSettings step {};
        std::array<float, macroCount> macros {};
        EffectRoutes effectRoutes {}; // the part's global sources on its own inserts and the master effects (D179)
        float chaosRateHz = 0.5f;
        FollowerSettings follower {}; // CoolSynth 0.27.0: the layer's envelope follower; its detector is the sound unit's
        float tuneSemitones = 0.0f; // the part's fine detune, on every voice
        ChordSettings chord {};
        ArpParametersV2 arp {};
        /** The count of the sound this layer plays: one count for both layers, up at every load, so a whole sound loaded
            gives both the new count and a sound loaded into one layer that layer alone. A new count is a sound change
            whether or not a setting differs (EngineV3::followSoundChange). */
        std::uint32_t soundGeneration = 0;

        bool operator==(const PartSettings&) const = default;
    };

    class Part final
    {
    public:
        static constexpr int maxVoices = 16;
        static constexpr int maxUnisonVoices = 8;
        /** The voices run near 96 kHz whatever the host's rate (D258): twice the host's up to 48 kHz, the host's own
            from 88.2 kHz, where twice would only double the work. */
        [[nodiscard]] static constexpr int oversampleFor(double hostSampleRate) noexcept { return hostSampleRate < 70000.0 ? 2 : 1; }
        /** CoolSynth 0.27.0's Quality, High: the voices near 192 kHz, twice Standard's rate: four times a host's rate under
            70 kHz, twice from 88.2 kHz, the host's own from 176.4 kHz. Standard is the line above, bit for bit. */
        [[nodiscard]] static constexpr int oversampleFor(double hostSampleRate, bool high) noexcept
        {
            return ! high ? oversampleFor(hostSampleRate) : hostSampleRate < 70000.0 ? 4 : hostSampleRate < 140000.0 ? 2 : 1;
        }
        // prepare's `oversample` false runs the voices at the host's own rate whatever it is (D339): cheaper, the
        // highs less exact.
        static constexpr float voiceHeadroom = 0.5f;

        /** Message thread. Allocates the voice bus for blocks up to maxBlockSize; longer blocks are split. `high`: the
            Quality High (oversampleFor's second form). */
        void prepare(double hostSampleRate, int maxBlockSize, std::uint32_t seed, bool oversample = true, bool high = false);
        /** The voices' rate over the host's (1, 2 or 4), as prepared. */
        [[nodiscard]] int oversampling() const noexcept { return oversampleFactor; }

        /** Panic: silence, empty note stack, controllers at rest. */
        void reset() noexcept;
        /** CoolSynth 0.30.0: the host's modulation its voices add (HostModulation.h), null for none, and the layer this part
            is in it (0 A, 1 B). Message thread, before playing; the table outlives the part's use of it. */
        void setHostModulation(const HostModulation* table, int layer) noexcept
        {
            hostModulation = table;
            hostLayer = layer;
            globals.host = table;
            globals.layer = layer;
        }
        /** The host notes its voices hold (Voice::hostNotes), each through `mark`. */
        template <typename Mark>
        void markHostNotes(Mark&& mark) const
        {
            for (const auto& v : voices)
            {
                std::uint32_t sounding = 0, waiting = 0;
                v.hostNotes(sounding, waiting);
                if (sounding != 0)
                    mark(sounding);
                if (waiting != 0)
                    mark(waiting);
            }
        }
        /** The layer's envelope follower now (0.27.0, ModSource::follower, 0..1): the sound unit's detector sets it before a
            render; every frame that begins in it takes it. */
        void setFollower(float value) noexcept { followerNow = value; }
        /** Every random number of the layer back to where prepare left it: a defined start (D222). */
        void reseed() noexcept;
        /** The arp's latched line from the sound before (EngineV3's carryArpLineSince), as this part's keys: the next
            render's arp plays it from its first step, as if the keys had been pressed and let go here. Only with the arp
            and Hold on and no key or line of the arp's own; else it is dropped. `gain`: the last key's share in a
            velocity split. */
        void startArpLine(const ArpKeys::Line& line, float gain) noexcept
        {
            arpLineToStart = line;
            arpLineGain = gain;
            arpLineStarts = true;
        }
        /** The arp plays a latched line: on, with Hold on, as of the last render. */
        [[nodiscard]] bool arpHoldsLine() const noexcept { return arpeggiator.holdsLine(); }
        /** The live emergency (D222): the quietest voice whose key is up and not held by the pedal, and its level;
            -1 if there is none. fadeOutVoice lets it go over the steal fade. */
        [[nodiscard]] int quietestReleased(float& level) const noexcept;
        void fadeOutVoice(int index) noexcept;

        /** Writes (not adds) the part's host-rate output. Event offsets are relative to this call. `live`: a window
            wants this block's live record, so the voices keep what each slot is given (LiveTap.h). */
        void render(float* left,
                    float* right,
                    int numSamples,
                    std::span<const EngineMidiEvent> events,
                    const PartSettings& settings,
                    const EngineTransportInfo& transport,
                    bool live = false) noexcept;

        /** The live tap (LiveTap.h), after a render: the newest sounding voice's sources, slots, offsets, envelopes and
            LFOs, or with none sounding the layer-wide sources and each slot's base values from `settings`; the global
            LFOs' phases, the global envelope, the step and the voices sounding. Not the inserts, the peaks or the traces. */
        void fillLive(LiveLayer& into, const PartSettings& settings) const noexcept;
        /** The traces of its generators, processors and Amp (WP10), into the first seven of a layer's; the inserts' are
            the unit's. */
        void snapshotTraces(std::array<LiveTrace, liveLayerTraces>& into, const PartSettings& settings) const noexcept;
        /** A live block in which the part did not render: its traces start again from its next one. */
        void traceGap() noexcept { tracesRunning = false; }
        /** The traces' span (two cycles of the lowest note sounding, or of the last one heard), in host samples. */
        [[nodiscard]] double traceSpan() const noexcept { return traceSpanSamples; }

        /** The meters and the scope (CoolSynth's WP32), set before a live render and read after it. `bus`: the scope's
            host-rate bus for the render call, that the newest voice (a unison stack summed) adds `stage` into (0 .. 5 a
            slot, 6 the Amp), as heard; null or -1 for none. */
        void setScope(float* bus, int stage) noexcept
        {
            scopeBus = bus;
            scopeStage = stage;
        }
        /** After a live render: the largest sample of each voice stage G1 .. P3 since the last take (WP32 fork 1 A: any
            one voice, before its Amp), max-merged into `into` and cleared. */
        void takeStagePeaks(float* into) noexcept
        {
            for (std::size_t k = 0; k < stagePeaks.size(); ++k)
            {
                into[k] = std::max(into[k], stagePeaks[k]);
                stagePeaks[k] = 0.0f;
            }
        }
        /** After a live render: where in it the newest voice last changed (the scope starts again there), else -1. */
        [[nodiscard]] int scopeRestart() const noexcept { return scopeRestartAt; }
        /** The newest voice now: its key (-1 with none) and what the scope syncs to on `stage` (Voice::scopeHz). */
        [[nodiscard]] int newestNote() const noexcept;
        [[nodiscard]] float newestHz(int stage, const PartSettings& settings) const noexcept;
        /** The arp as it plays (D504), after a render of `n` samples; with it its two Euclid loops as it built them,
            whether it plays or not, the note loop's slot while it plays. */
        void fillLiveArp(LiveArp& into, LiveArpLoops& loops, int n, const PartSettings& settings) const noexcept;
        /** CoolSynth 0.33.0: the arp's step lanes as they play. */
        void fillLiveArpSteps(LiveArpSteps& into, const PartSettings& settings) const noexcept;
        void fillLiveArpLoops(LiveArpLoops& into, int noteSlot) const noexcept;
        /** CoolSynth 0.35.0: where each generator slot's sample plays in the newest sounding voice, 0 to 1 of its
            recording; -1 for a slot that plays none, and all -1 while no voice sounds. */
        void fillLiveSamplePlaces(std::array<float, 3>& into) const noexcept;

        /** True once after an All Sound Off, so the engine clears its effect tails too. */
        [[nodiscard]] bool consumeSoundOff() noexcept
        {
            const bool requested = soundOffPending;
            soundOffPending = false;
            return requested;
        }

        /** True once after the first note after silence: where a free-running pump starts its bar. */
        [[nodiscard]] bool consumePhraseStart() noexcept
        {
            const bool started = phraseStartPending;
            phraseStartPending = false;
            return started;
        }

        /** True while any voice sounds, releases included. */
        [[nodiscard]] bool isSounding() const noexcept { return anyVoiceActive(); }

        /** The chord just learned, packed (see packLearnedChord), or 0. Audio thread; reading clears it. */
        [[nodiscard]] std::uint32_t consumeLearnedChord() noexcept { return chordMemory.consumeLearned(); }

        /** Host samples between a note event and its sound, to the nearest: generator delay plus the decimator's. */
        [[nodiscard]] int latencySamples() const noexcept { return latency; }

        [[nodiscard]] int activeVoiceCountForTesting() const noexcept;
        [[nodiscard]] const Voice& voiceForTesting(int index) const noexcept { return voices[static_cast<std::size_t>(index)]; }
        [[nodiscard]] int voiceNoteForTesting(int index) const noexcept { return state[static_cast<std::size_t>(index)].note; }
        [[nodiscard]] bool voiceKeyDownForTesting(int index) const noexcept { return state[static_cast<std::size_t>(index)].keyDown; }
        [[nodiscard]] float bendSemitonesForTesting() const noexcept { return globals.bendSemitones; }
        [[nodiscard]] int heldNoteCountForTesting() const noexcept { return heldCount; }
        [[nodiscard]] int lastPlayedNoteForTesting() const noexcept { return lastNote; }
        [[nodiscard]] const ChordMemory& chordMemoryForTesting() const noexcept { return chordMemory; }
        [[nodiscard]] int arpHeldNoteCountForTesting() const noexcept { return arpeggiator.getHeldNoteCountForTesting(); }
        [[nodiscard]] int arpLatchedNoteCountForTesting() const noexcept { return arpeggiator.getLatchedNoteCountForTesting(); }
        [[nodiscard]] int arpRingingNoteCountForTesting() const noexcept { return arpeggiator.getRingingNoteCountForTesting(); }
        [[nodiscard]] Arpeggiator::LiveView arpViewForTesting() const noexcept { return arpeggiator.liveView(0, hostRate); }
        [[nodiscard]] const Lfo& globalLfoForTesting(int index) const noexcept { return globalLfos[static_cast<std::size_t>(index)]; }
        [[nodiscard]] double tempoForTesting() const noexcept { return chunkClock.bpm; }
        [[nodiscard]] const Envelope& globalEnvelopeForTesting() const noexcept { return globalEnvelope; }
        [[nodiscard]] const StepModulator& stepForTesting() const noexcept { return stepModulator; }
        /** The part-wide sources as they stood at the end of the last render, for the effect routes (D179). */
        [[nodiscard]] const ModSources& effectSources() const noexcept { return effectSourceValues; }
        [[nodiscard]] const GlobalFrame& lastFrameForTesting() const noexcept { return frames[static_cast<std::size_t>(std::max(0, globals.frameCount - 1))]; }

    private:
        struct VoiceState
        {
            int note = -1;
            bool keyDown = false;
            bool sustained = false;  // key up, held by the pedal
            std::uint64_t order = 0; // when it last started a note
        };

        struct HeldNote
        {
            int note = -1;
            float velocity = 0.0f;
            std::uint64_t order = 0;
            float gain = 1.0f; // its share in a velocity split (D190), for when it sounds again
            bool audition = false; // an audition's (EngineMidiEvent::audition), for an arp switched on over it (D719)
        };

        static constexpr int maxHeldNotes = 32;

        void renderChunk(float* left, float* right, int n, std::span<const EngineMidiEvent> events, int offsetBase,
                         const PartSettings& settings, const EngineTransportInfo& transport) noexcept;
        void renderSpan(int start, int count, const PartSettings& settings) noexcept;
        void handleEvent(const EngineMidiEvent& event, const PartSettings& settings) noexcept;
        void updateGlobals(const PartSettings& settings) noexcept;
        [[nodiscard]] bool anyVoiceActive() const noexcept;
        void trackKeys(const EngineMidiEvent& event, const PartSettings& settings) noexcept;
        /** One sample's events, all at once: sets firstKeyPending where a key goes down after a sample with none down. A
            key up and a key down on one sample are tied, in either order. */
        void followPhrase(std::span<const EngineMidiEvent> together, const PartSettings& settings) noexcept;
        void closeGlobalEnvelopeIfUnheld(const PartSettings& settings) noexcept;

        void polyNoteOn(int note, float velocity, bool fromArp, const PartSettings& settings) noexcept;
        void polyNoteOff(int note, float releaseVelocity) noexcept;
        void monoNoteOn(int note, float velocity, bool fromArp, const PartSettings& settings) noexcept;
        void monoNoteOff(int note, float releaseVelocity, const PartSettings& settings) noexcept;
        void playMono(int note, float velocity, float gain, bool overlapping, bool fromArp, const PartSettings& settings) noexcept;
        void kitNoteOn(int note, float velocity, bool fromArp, const PartSettings& settings) noexcept;
        [[nodiscard]] int pickVoice(int limit) const noexcept;
        /** The host note a voice for `note` belongs to (0.30.0): its key's while held; an arp step's from the held key it
            plays, an octave or more under it when the arp moved it up; 0 for none. */
        [[nodiscard]] std::uint32_t hostNoteFor(int note, bool fromArp) const noexcept;

    public:
        /**
            Where a voice sits between the speakers at full Voice Spread, -1 (left) to 1 (right): the voices
            alternate sides at four distances, like eight pan pots set across the field on the polysynths
            that had one per voice. With voices taken in turn, a note struck again comes from somewhere else.
        */
        [[nodiscard]] static constexpr float voicePlace(int voiceIndex) noexcept
        {
            constexpr float distance[4] = { 1.0f, 0.4f, 0.7f, 0.15f };
            const float side = ((voiceIndex + voiceIndex / 8) & 1) == 0 ? -1.0f : 1.0f; // the second eight mirror the first
            return side * distance[(voiceIndex / 2) & 3];
        }

    private:
        [[nodiscard]] int glideSource(const PartSettings& settings, bool overlapping) const noexcept;

        void addHeld(int note, float velocity) noexcept;
        void removeHeld(int note) noexcept;
        [[nodiscard]] int priorityNote(KeyPriority priority) const noexcept;
        [[nodiscard]] float heldVelocity(int note) const noexcept;
        [[nodiscard]] float heldGain(int note) const noexcept;

        void releaseVoice(int index, float releaseVelocity) noexcept;
        void releaseAll() noexcept;
        void releaseSustained() noexcept;

        std::array<Voice, maxVoices> voices;
        std::array<VoiceState, maxVoices> state {};
        std::array<HeldNote, maxHeldNotes> held {};
        int heldCount = 0;

        std::vector<float> busLeft, busRight;
        HalfBandDecimator2x decimatorLeft, decimatorRight;
        HalfBandDecimator4x decimator4Left, decimator4Right; // High quality's 4x (CoolSynth 0.27.0)
        // The glass's traces (WP10), while the live tap is wanted: a bus per generator and processor slot at the voice
        // rate, each voice adding into it, and a ring per slot and the Amp at the host's rate.
        std::vector<float> traceBus;
        std::array<TraceRing, voiceTraceBuses + 1> traceRings; // G1 G2 G3 P1 P2 P3 Amp
        bool tracesRunning = false;
        double traceSpanSamples = 0.0;
        // The meters and the scope (WP32), while live: the voice stages' peaks, and the scope's bus, stage and newest voice.
        std::array<float, voiceTraceBuses> stagePeaks {};
        float* scopeBus = nullptr;
        int scopeStage = -1;
        std::uint64_t scopeOrder = 0; // the newest voice's order at the last span, 0 with none
        int scopeRestartAt = -1;
        int chunkBase = 0;            // where the chunk being rendered starts in the render call
        ChordMemory chordMemory;
        std::vector<EngineMidiEvent> chordEvents;     // one chunk's events after chord memory
        std::vector<std::uint16_t> chordInputsBefore; // per chord event: the played events read by then
        Arpeggiator arpeggiator;
        // The keys the arp was given and the chord it last built from them (0.43.0): a changed chord rebuilds its line.
        ArpKeys arpKeys;
        ArpKeys::Line arpLineToStart; // startArpLine's, for the next render
        float arpLineGain = 1.0f;
        bool arpLineStarts = false;
        ChordShape arpShape {};
        bool arpShapeKnown = false;
        bool chordLearnBefore = false;
        VoiceGlobals globals;
        const HostModulation* hostModulation = nullptr; // 0.30.0
        int hostLayer = 0;
        std::array<std::uint32_t, 128> keyHostNote {}; // per key held: the host note it came with, 0 none (0.30.0)
        std::uint32_t takeTurn = 0; // the takes of a sampled instrument come round in turn, counted per part (D162 rule 3)
        std::array<FolderTurn, generatorSlotCount> folderTurns {}; // each slot's place in its folder of files, per part
        std::array<Lfo, globalLfoCount> globalLfos;
        std::vector<GlobalFrame> frames;
        GlobalFrame currentFrame {}; // the grid's frame now playing (TODO 50): its sources as worked out at its start
        int frameDone = Voice::maxSubBlock; // voice samples of it played; a whole frame means the next span begins one
        LfoClock chunkClock {};
        double ppqPerHostSample = 0.0;
        Envelope globalEnvelope;
        Envelope::Parameters appliedGlobalEnvelope {};
        StepModulator stepModulator;
        ChaosSource chaos;
        float followerNow = 0.0f; // setFollower
        std::array<float, macroCount> macroValues {};
        float brightnessValue = 0.0f; // knob 7, smoothed as the macros (D261)
        std::array<float, 3> playedValues {}; // the wheel, channel pressure and the pedal for the effects, smoothed as the macros
        bool macrosPrimed = false;
        float startGain = 1.0f; // the note-on being started: its share in a velocity split (D190)
        bool startAudition = false; // and whether it is an audition's
        float arpGain = 1.0f;   // the share of the last key given to the arp, for its steps
        float arpPhraseGain = 1.0f; // an audition's under Hold, for the steps that play it
        ModSources effectSourceValues {}; // the part-wide sources at the end of the last render (D179)
        std::array<bool, 128> keyIsDown {};
        int keysDown = 0;
        std::array<int, 128> keyPresses {}; // the keys as followPhrase counts them, apart from the envelope's keyIsDown
        int pressedKeys = 0;
        bool firstKeyPending = false; // a key went down with every other up: its first note restarts what has Retrigger on

        std::uint64_t counter = 0;
        int lastNote = -1;
        int monoNote = -1;
        // Accent's build-up (D588): the charge left by the accents before, one per accent, falling by e every
        // accentChargeSeconds; an accent opens 1 + accentBuildPerCharge x the charge (at most accentChargeMost) times
        // as far. The TB-303's accent sweep: a 1 uF capacitor that does not empty between close accents (Whittle).
        static constexpr float accentChargeSeconds = 0.25f;
        static constexpr float accentBuildPerCharge = 0.25f;
        static constexpr float accentChargeMost = 2.0f;
        float accentCharge = 0.0f;
        /** A note's accent and its build-up, from the layer's Accent and threshold; an accent adds to the charge. */
        void markAccent(NoteStart& start, const PartSettings& settings) noexcept;
        int monoVoiceCount = 0;
        PlayMode currentMode = PlayMode::poly;
        bool sustainDown = false;
        bool soundOffPending = false;
        bool phraseStartPending = false;
        bool previousArpEnabled = false;
        bool prepared = false;
        float bendNormalised = 0.0f;
        float wheel = 0.0f;
        float channelPressure = 0.0f; // the whole keyboard's pressure, 0..1
        float expressionPedal = 0.0f; // the expression pedal, 0..1 (0 until it moves)
        double hostRate = 48000.0;
        int maxBlock = 512;
        int oversampleFactor = 2; // oversampleFor(hostRate), set in prepare
        int latency = 2; // see prepare
    };
}
