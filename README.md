# CoolSynth engine

The sound engine of CoolSynth: the V3 synthesizer, its arpeggiator and effects, the beat sync, and the flight
recorder they log to. C++20 on JUCE 9.

It moved here from CoolSynth's repository on 2026-11-23, with its history (CoolSynth's decision D265).

It is CoolSynth's engine and nothing else (CoolSynth's D593). The circuit models of the TR-808, TR-909 and TB-303,
the 808 kit's play, its circuit watch and step sequencer left it in December 2026: each machine app carries its own
copy in its own repository. The tag `machines-last` marks the last commit that holds them.

## Using it

An app takes it in as a git submodule and adds the folder after JUCE and CTest:

```cmake
include(external/coolsynth-engine/cmake/CoolSynthFlags.cmake)
add_subdirectory(external/JUCE)
include(CTest)
add_subdirectory(external/coolsynth-engine)
target_link_libraries(MyApp PRIVATE coolsynth_engine)
```

- `coolsynth_engine` hands its sources to each program that links it, so JUCE's modules are built once per program.
- `cmake/CoolSynthFlags.cmake` holds the settings every CoolSynth program shares: the C++ runtime, and a Debug
  build compiled optimised so it plays in real time.
- `COOLSYNTH_ENGINE_TESTS` (on by default) builds the engine's own test program, `CoolSynthEngineTests`.
- `EngineV3` holds the whole engine by default, about 640 MB at 48 kHz. An `EngineShape` with the other sounds,
  layer B and the effects left out holds about 35 MB (CoolSynth's D270).

## Building and testing it on its own

```powershell
git clone --recursive https://github.com/tomcoolpxl/coolsynth-engine.git
cmake -S coolsynth-engine -B coolsynth-engine/build
cmake --build coolsynth-engine/build --config Debug --parallel
ctest --test-dir coolsynth-engine/build -C Debug --output-on-failure
```

- `COOLSYNTH_TEST_ONLY=<part of a test's name>` runs only the tests whose names contain it.
- The beat sync's network tests ("Beat sync network ...") open real sockets on the loopback interface;
  `COOLSYNTH_SKIP_NETWORK_TESTS=1` skips them where multicast is unavailable.
- The tests that need presets or the plugin, among them the bit-for-bit determinism test over every preset, are in
  CoolSynth's repository: run them there before taking an engine change into a release.

## Where things are

- `src/synth/v3`: the engine, its generators, processors and effects; `src/synth`: the arpeggiator and the global
  effects; `src/diagnostics`: the flight recorder and the audio-thread allocation alarm.
- A source type's number is saved in every sound: fixed for good. Types 11 to 15, the machine sources that left,
  keep their places as silent stand-ins (`RetiredGenerator`), and new types come only at the end.
- `src/synth/v3/LiveTap.h`: the live tap, a record of what the playing sound just did (sources, what each slot was
  given, envelopes, effect values, peaks), published once per block for a window to read (CoolSynth's D375, WP02);
  since D382 the engine publishes it after its sum and soft clip, with the main output's peak and a clip flag, and the
  effects' values after Space.
  - Since CoolSynth's WP10 it also carries each block's waveform for the glass (`LiveTrace.h`: two cycles of the lowest
    note from a rising zero crossing, every voice summed, 128 points, 60 snapshots a second), how far each envelope is
    through its stage, the global envelope's stage, and the Amp's level and pan in use.
  - Since CoolSynth's WP32, at its end: every stage's peak held until the panel takes the record (the voices' stages
    before the Amp, the buses after each effect, the layer faders, the effects bus, the compressors' input), the scope
    (`ScopeRing` in `LiveTrace.h`: two cycles of the newest voice or a bus, period-locked, 192 min/max columns, the stage
    asked through `LiveTap::askScope`), and each layer's arp as it plays (D504); since CoolSynth 0.33.0 each layer's arp step lanes, the step playing and the
    note each step last played. 7232 bytes a record.
- A slot's switch (`on` in `GeneratorSettings`, `ProcessorSettings`, `InsertSettings`): off, the slot plays as the
  Off type through its type crossfade, so a source is silent and a filter or effect is passed by, without a click.
- The arpeggiator takes each key's sample in its block: no step plays a key before it, and on its own clock the
  first key after silence starts the clock (CoolSynth's D416).
- `src/sync`: the beat sync (CoolSynth's D361), our own code that keeps one tempo, beat grid and play state with
  other programs on the local network, wire-compatible with the protocol DAWs speak. Its own target,
  `coolsynth_sync`, which the engine links; an app uses `BeatSync` on the message thread and `BeatSyncAudio` on the
  audio thread. The design is CoolSynth's `docs/research/beat-sync-protocol.md`.
- `tools/beatsync-probe`: a console peer that joins the session and logs every datagram, the timeline and the clock
  offset (`BeatSyncProbe`, built when the engine is built on its own; `--loopback`, `--seconds N`, `--no-pings`).
- The design and research notes the code cites (`docs/design/DESIGN_V3.md`, `docs/research/...`) stay in
  CoolSynth's repository: https://github.com/tomcoolpxl/CoolSynth/tree/main/docs
