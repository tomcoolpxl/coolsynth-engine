#include <juce_audio_formats/juce_audio_formats.h>
#include <juce_core/juce_core.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <span>
#include <unordered_map>
#include <vector>

#include "synth/v3/FileNoteNames.h"
#include "synth/v3/FolderPlay.h"
#include "synth/v3/Part.h"
#include "synth/v3/PitchFinder.h"
#include "synth/v3/SampleGenerator.h"
#include "synth/v3/UserLibrary.h"

/*
    A recording of the player's own (D613, D614): the pitch found in one held note, the note a file's name names, and
    a folder played one file a key, in turn, at random or as a keymap of named files.
*/
namespace
{
    using namespace coolsynth::synth::v3;
    using Type = coolsynth::synth::EngineMidiEventType;

    constexpr double kRate = 48000.0;
    constexpr double kPi = 3.14159265358979323846;

    double hzOf(double note) { return 440.0 * std::exp2((note - 69.0) / 12.0); }

    std::vector<float> silence(double seconds, double rate = kRate)
    {
        return std::vector<float>(static_cast<std::size_t>(std::lround(seconds * rate)), 0.0f);
    }

    /** Harmonics of a steady pitch: amplitude k at harmonic k + 1, each its own phase; peak 0.8. */
    std::vector<float> harmonics(double hz, double seconds, const std::vector<double>& amplitudes, double rate = kRate)
    {
        auto x = silence(seconds, rate);
        for (std::size_t k = 0; k < amplitudes.size(); ++k)
        {
            const double f = hz * static_cast<double>(k + 1);
            if (f >= 0.45 * rate || amplitudes[k] == 0.0)
                continue;
            const double phase = 0.7 * static_cast<double>((k + 1) * (k + 1));
            for (std::size_t i = 0; i < x.size(); ++i)
                x[i] += static_cast<float>(amplitudes[k] * std::sin(2.0 * kPi * f * static_cast<double>(i) / rate + phase));
        }
        float peak = 0.0f;
        for (const float v : x)
            peak = std::max(peak, std::abs(v));
        if (peak > 0.0f)
            for (auto& v : x)
                v *= 0.8f / peak;
        return x;
    }

    std::vector<float> sine(double hz, double seconds, double rate = kRate) { return harmonics(hz, seconds, { 1.0 }, rate); }

    /** A band-limited sawtooth: every harmonic at 1/k. */
    std::vector<float> saw(double hz, double seconds, double rate = kRate)
    {
        std::vector<double> a;
        for (int k = 1; k * hz < 0.45 * rate; ++k)
            a.push_back(1.0 / k);
        return harmonics(hz, seconds, a, rate);
    }

    /** A vowel-like tone: harmonics under two formants (700 Hz and 1.2 kHz), the fundamental 20 dB under the strongest. */
    std::vector<float> voiceLike(double hz, double seconds, double fundamentalDb = -20.0)
    {
        std::vector<double> a;
        double strongest = 0.0;
        for (int k = 1; k * hz < 0.45 * kRate; ++k)
        {
            const double f = k * hz;
            const double level = std::exp(-std::pow((f - 700.0) / 150.0, 2.0)) + 0.7 * std::exp(-std::pow((f - 1200.0) / 200.0, 2.0)) + 0.05;
            a.push_back(level);
            strongest = std::max(strongest, level);
        }
        a[0] = fundamentalDb <= -200.0 ? 0.0 : strongest * std::pow(10.0, fundamentalDb / 20.0);
        return harmonics(hz, seconds, a);
    }

    /** Three harmonics of a pitch with vibrato: `cents` either way at `rateHz`. */
    std::vector<float> withVibrato(double hz, double seconds, double cents, double rateHz)
    {
        auto x = silence(seconds);
        double phase = 0.0;
        for (std::size_t i = 0; i < x.size(); ++i)
        {
            const double t = static_cast<double>(i) / kRate;
            phase += 2.0 * kPi * hz * std::exp2(cents / 1200.0 * std::sin(2.0 * kPi * rateHz * t)) / kRate;
            x[i] = static_cast<float>(0.4 * (std::sin(phase) + 0.5 * std::sin(2.0 * phase) + 0.33 * std::sin(3.0 * phase)));
        }
        return x;
    }

    std::vector<float> noise(double seconds, float amplitude, int seed)
    {
        juce::Random random(seed);
        auto x = silence(seconds);
        for (auto& v : x)
            v = amplitude * (2.0f * random.nextFloat() - 1.0f);
        return x;
    }

    std::vector<float> joined(std::vector<float> a, const std::vector<float>& b)
    {
        a.insert(a.end(), b.begin(), b.end());
        return a;
    }

    std::vector<float> mixed(const std::vector<float>& a, const std::vector<float>& b)
    {
        std::vector<float> x(std::max(a.size(), b.size()), 0.0f);
        for (std::size_t i = 0; i < x.size(); ++i)
            x[i] = 0.5f * ((i < a.size() ? a[i] : 0.0f) + (i < b.size() ? b[i] : 0.0f));
        return x;
    }

    FoundPitch find(const std::vector<float>& x, double rate = kRate)
    {
        return PitchFinder::find(x.data(), static_cast<int>(x.size()), rate);
    }

    /** Writes mono float audio as a 24-bit WAV (as tests/V3UserSoundTests.cpp does). */
    void writeWav(const juce::File& file, const std::vector<float>& mono, double rate = kRate)
    {
        file.deleteFile();
        juce::WavAudioFormat wav;
        std::unordered_map<juce::String, juce::String> values;
        std::unique_ptr<juce::OutputStream> stream = std::make_unique<juce::FileOutputStream>(file);
        auto writer = wav.createWriterFor(stream, juce::AudioFormatWriterOptions {}.withSampleRate(rate).withNumChannels(1)
                                                                                    .withBitsPerSample(24).withMetadataValues(values));
        juce::AudioBuffer<float> buffer(1, static_cast<int>(mono.size()));
        std::copy(mono.begin(), mono.end(), buffer.getWritePointer(0));
        writer->writeFromAudioSampleBuffer(buffer, 0, buffer.getNumSamples());
    }

    /** The frequency of a stretch from its upward zero crossings, placed between samples. */
    double frequency(const std::vector<float>& x, std::size_t from, std::size_t to)
    {
        double first = -1.0, last = -1.0;
        int crossings = 0;
        for (std::size_t i = from + 1; i < std::min(to, x.size()); ++i)
            if (x[i - 1] < 0.0f && x[i] >= 0.0f)
            {
                const double at = static_cast<double>(i - 1) + x[i - 1] / (x[i - 1] - x[i]);
                if (first < 0.0)
                    first = at;
                last = at;
                ++crossings;
            }
        return crossings > 1 ? (crossings - 1) * kRate / (last - first) : 0.0;
    }

    /** A part playing one Sample slot with the player's sound `handle`. */
    struct Player
    {
        std::unique_ptr<Part> part = std::make_unique<Part>();
        PartSettings settings;

        Player(int handle, int filesMode, float rootNote)
        {
            part->prepare(kRate, 512, 1);
            auto& g = settings.voice.generators[0];
            g.type = generatorType::sample;
            const auto& d = SampleGenerator::descriptor();
            for (int i = 0; i < d.usedParams; ++i)
                g.p[static_cast<std::size_t>(i)] = unitsToNormalised(d.params[static_cast<std::size_t>(i)], d.params[static_cast<std::size_t>(i)].def);
            g.level = 1.0f;
            g.userSound = handle;
            g.userRootNote = rootNote;
            g.filesMode = filesMode;
            settings.voice.processors[0].type = processorType::off;
            Envelope::Parameters held;
            held.attack = 0.002f;
            held.decay = 0.1f;
            held.sustain = 1.0f;
            held.release = 0.01f;
            settings.voice.envelopes = { held, held, held };
        }

        /** Plays a key for 250 ms, lets it go for 100 ms, and gives the frequency heard from 30 to 220 ms. */
        double play(int key)
        {
            constexpr int block = 256;
            const int onSamples = static_cast<int>(0.25 * kRate), offSamples = static_cast<int>(0.1 * kRate);
            std::vector<float> left(static_cast<std::size_t>(onSamples + offSamples)), right(left.size());
            coolsynth::synth::EngineMidiEvent on;
            on.type = Type::noteOn;
            on.noteNumber = static_cast<std::uint8_t>(key);
            on.value = 1.0f;
            coolsynth::synth::EngineMidiEvent off = on;
            off.type = Type::noteOff;
            off.value = 0.0f;
            const std::vector<coolsynth::synth::EngineMidiEvent> onEvents { on }, offEvents { off };
            for (int start = 0; start < static_cast<int>(left.size()); start += block)
            {
                const int n = std::min(block, static_cast<int>(left.size()) - start);
                std::span<const coolsynth::synth::EngineMidiEvent> events;
                if (start == 0)
                    events = onEvents;
                else if (start == onSamples - onSamples % block)
                    events = offEvents;
                part->render(left.data() + start, right.data() + start, n, events, settings, {});
            }
            return frequency(left, static_cast<std::size_t>(0.03 * kRate), static_cast<std::size_t>(0.22 * kRate));
        }
    };

    bool closeTo(double hz, double wanted) { return wanted > 0.0 && std::abs(hz / wanted - 1.0) < 0.005; } // within 9 cents
}

class V3OwnRecordingTests final : public juce::UnitTest
{
public:
    V3OwnRecordingTests() : juce::UnitTest("V3 own recordings", "CoolSynth") {}

    void runTest() override
    {
        beginTest("a held note's pitch is found within a few cents, without octave errors");
        {
            struct Case
            {
                const char* what;
                std::vector<float> audio;
                double note;
                double rate;
            };
            const std::vector<Case> cases {
                { "sine A3", sine(220.0, 1.0), 57.0, kRate },
                { "sine A4 at 44.1 kHz", sine(440.0, 1.0, 44100.0), 69.0, 44100.0 },
                { "sine B5 at 96 kHz", sine(hzOf(83.0), 1.0, 96000.0), 83.0, 96000.0 },
                { "sawtooth E2", saw(hzOf(40.0), 1.0), 40.0, kRate },
                { "sawtooth A2 +30 cents", saw(hzOf(45.3), 1.0), 45.3, kRate },
                { "voice-like C3, fundamental 20 dB down", voiceLike(hzOf(48.0), 1.2), 48.0, kRate },
                { "voice-like G2, fundamental 30 dB down", voiceLike(hzOf(43.0), 1.2, -30.0), 43.0, kRate },
                { "harmonics 2 to 8 of G3, no fundamental at all", harmonics(hzOf(55.0), 1.0, { 0.0, 1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2 }), 55.0, kRate },
                { "odd harmonics only (a clarinet-like D4)", harmonics(hzOf(62.0), 1.0, { 1.0, 0.0, 0.5, 0.0, 0.3, 0.0, 0.2 }), 62.0, kRate },
                { "G3 with vibrato, 40 cents at 5.5 Hz", withVibrato(hzOf(55.0), 1.5, 40.0, 5.5), 55.0, kRate },
                { "E4 after 80 ms of noise", joined(noise(0.08, 0.8f, 1234), sine(hzOf(64.0), 1.0)), 64.0, kRate },
                { "C4 after half a second of silence", joined(silence(0.5), sine(hzOf(60.0), 0.8)), 60.0, kRate },
            };
            for (const auto& c : cases)
            {
                const auto found = find(c.audio, c.rate);
                expect(found.found(), juce::String(c.what) + ": no pitch found");
                expect(std::abs(found.note - c.note) < 0.05,
                       juce::String(c.what) + ": " + juce::String(found.note, 3) + " for " + juce::String(c.note, 3));
                expect(found.clarity > 0.75f, juce::String(c.what) + ": clarity " + juce::String(found.clarity, 2));
            }
        }

        beginTest("noise, a click, a burst, silence, chords, a glide, a phrase and a short sound have no pitch");
        {
            auto click = silence(1.0);
            click[static_cast<std::size_t>(0.3 * kRate)] = 0.9f;
            const auto burst = joined(joined(silence(0.3), sine(2000.0, 0.005)), silence(0.7));
            auto glide = silence(1.0);
            {
                double phase = 0.0;
                for (std::size_t i = 0; i < glide.size(); ++i)
                {
                    phase += 2.0 * kPi * 200.0 * std::exp2(static_cast<double>(i) / static_cast<double>(glide.size())) / kRate;
                    glide[i] = static_cast<float>(0.5 * std::sin(phase));
                }
            }
            const auto phrase = joined(joined(sine(hzOf(60.0), 0.3), sine(hzOf(64.0), 0.3)), sine(hzOf(67.0), 0.3));

            struct Case
            {
                const char* what;
                std::vector<float> audio;
            };
            const std::vector<Case> cases {
                { "white noise", noise(1.0, 0.5f, 99) },
                { "a click", click },
                { "a 5 ms burst", burst },
                { "silence", silence(1.0) },
                { "a whisper under -60 dBFS", [] { auto x = sine(220.0, 1.0); for (auto& v : x) v *= 0.0005f; return x; }() },
                { "C4 and E4 together (sines)", mixed(sine(hzOf(60.0), 1.0), sine(hzOf(64.0), 1.0)) },
                { "C3 and E3 together (sawtooths)", mixed(saw(hzOf(48.0), 1.0), saw(hzOf(52.0), 1.0)) },
                { "a glide over an octave", glide },
                { "three notes one after another", phrase },
                { "30 ms of a note", sine(440.0, 0.03) },
            };
            for (const auto& c : cases)
            {
                const auto found = find(c.audio);
                expect(! found.found(), juce::String(c.what) + ": found " + juce::String(found.note, 2));
            }
            expect(find(silence(1.0)).why == FoundPitch::Why::silent);
            expect(find(sine(440.0, 0.03)).why == FoundPitch::Why::tooShort);
            expect(find(mixed(sine(hzOf(60.0), 1.0), sine(hzOf(64.0), 1.0))).why == FoundPitch::Why::moreThanOneNote);
        }

        beginTest("a note name in a file's name");
        {
            struct Case
            {
                const char* name;
                int note;
            };
            const Case cases[] {
                { "Voice C3", 48 }, { "Piano_F#2", 42 }, { "Bb4 pad", 70 }, { "pad-A#3", 58 }, { "Cello (Eb2)", 39 },
                { "low C-1", 0 }, { "G9", 127 }, { "pad c3", 48 }, { "pad bb3", 58 }, { "Hammond B3 C4", 60 },
                { "Kick_C1_v2", 24 }, { "Egtr E1k Mid A2", 45 }, { "Cb4", 59 }, { "B#3", 60 }, { "take.D5.01", 74 },
                { "Take 2", -1 }, { "BA2 loop", -1 }, { "A2B", -1 }, { "Kick 01", -1 }, { "D50 pad", -1 },
                { "guitar take3", -1 }, { "Cello", -1 }, { "a", -1 }, { "", -1 }, { "G#10", -1 }, { "Snare A 2", -1 },
                { "01A2", -1 }, { "A-2", -1 }, { "E1k", -1 }, { "My voice", -1 },
            };
            for (const auto& c : cases)
                expectEquals(fileNames::noteIn(c.name), c.note, juce::String("'") + c.name + "'");
            expectEquals(fileNames::noteIn(juce::String(juce::CharPointer_UTF8("F\xe2\x99\xaf" "2"))), 42, "a sharp sign");
            expectEquals(fileNames::noteIn(juce::String(juce::CharPointer_UTF8("B\xe2\x99\xad" "3"))), 58, "a flat sign");
            expectEquals(fileNames::nameOf(60), juce::String("C4"));
            expectEquals(fileNames::describe(57.12), juce::String("A3 +12 cents"));
            expectEquals(fileNames::describe(56.92), juce::String("A3 -8 cents"));
            expectEquals(fileNames::describe(69.001), juce::String("A4"));
        }

        beginTest("a folder in round robin, at random without a repeat, and as a keymap");
        {
            LoadedStyle folder;
            folder.kit = true;
            folder.zones.resize(3);
            folder.fileNotes = { -1, -1, -1 };

            FolderTurn turn;
            for (int i = 0; i < 7; ++i)
                expectEquals(folderMode::pick(folder, folderMode::roundRobin, 60, turn), i % 3, "round robin, note " + juce::String(i));

            for (const int files : { 3, 5 })
            {
                folder.zones.assign(static_cast<std::size_t>(files), SampleZone {});
                folder.fileNotes.assign(static_cast<std::size_t>(files), -1);
                FolderTurn draws, again;
                std::vector<int> played(static_cast<std::size_t>(files), 0);
                int last = -1;
                bool repeated = false, same = true;
                for (int i = 0; i < 2000; ++i)
                {
                    const int f = folderMode::pick(folder, folderMode::random, 60, draws);
                    expect(f >= 0 && f < files);
                    if (f < 0 || f >= files)
                        break;
                    repeated = repeated || f == last;
                    same = same && f == folderMode::pick(folder, folderMode::random, 60, again);
                    ++played[static_cast<std::size_t>(f)];
                    last = f;
                }
                expect(! repeated, juce::String(files) + " files: a file twice running");
                expect(same, "the same draws from the same start");
                for (const int count : played)
                    expect(count > 2000 / files / 2, juce::String(files) + " files: one played only " + juce::String(count) + " times");
            }

            folder.zones.assign(2, SampleZone {});
            folder.fileNotes.assign(2, -1);
            FolderTurn two;
            for (int i = 0; i < 20; ++i)
            {
                const int f = folderMode::pick(folder, folderMode::random, 60, two);
                expect(f == 0 || f == 1);
            }

            // Keymap: C5, C4, no name, C4 again (a second take).
            folder.zones.assign(4, SampleZone {});
            folder.fileNotes = { 72, 60, -1, 60 };
            FolderTurn keys;
            expect(! folderMode::byKey(folder, folderMode::keymap));
            expect(folderMode::byKey(folder, folderMode::kit));
            expectEquals(folderMode::pick(folder, folderMode::keymap, 62, keys), 1, "D4: the first C4 take");
            expectEquals(folderMode::pick(folder, folderMode::keymap, 61, keys), 3, "C#4: the second C4 take");
            expectEquals(folderMode::pick(folder, folderMode::keymap, 60, keys), 1, "C4: the first take again");
            expectEquals(folderMode::pick(folder, folderMode::keymap, 66, keys), 0, "F#4, half way: the higher, C5");
            expectEquals(folderMode::pick(folder, folderMode::keymap, 90, keys), 0, "far above: C5");
            // the sixth Keymap note: the take count stands at 5, so the second C4 take
            expectEquals(folderMode::pick(folder, folderMode::keymap, 10, keys), 3, "far below: a C4 take, in turn");
            folder.fileNotes = { -1, -1, -1, -1 };
            expect(folderMode::byKey(folder, folderMode::keymap), "a keymap without names plays as a kit");
            expectEquals(folderMode::pick(folder, folderMode::kit, 60, keys), -1, "Kit is placed by key, not picked");
        }

        // The player's files through the Sample generator.
        const auto root = juce::File::getSpecialLocation(juce::File::tempDirectory)
                              .getChildFile("CoolSynthOwnRecordingTests_" + juce::String::toHexString(juce::Random::getSystemRandom().nextInt()));
        root.createDirectory();
        auto& library = UserLibrary::instance();
        library.setFolder(root);

        beginTest("Tune Auto plays a file from the note found; Off plays it as before");
        {
            writeWav(root.getChildFile("voice.wav"), sine(220.0, 1.0)); // A3, no sampler chunk: C4 when not tuned
            const int handle = library.acquire("voice.wav");
            expect(library.waitUntilLoaded(handle, 20000));
            {
                Player off(handle, folderMode::kit, -1.0f);
                expect(closeTo(off.play(60), 220.0), "Off: C4 plays the file as recorded");
            }
            {
                Player tuned(handle, folderMode::kit, 57.0f);
                expect(closeTo(tuned.play(57), 220.0), "Auto: A3 plays the file as recorded");
                expect(closeTo(tuned.play(69), 440.0), "Auto: A4 an octave up");
                expect(closeTo(tuned.play(60), hzOf(60.0)), "Auto: C4 in tune");
            }
            library.release(handle);
        }

        beginTest("a folder: Kit as before, Round Robin, Keymap");
        {
            const auto turns = root.getChildFile("turns");
            turns.createDirectory();
            writeWav(turns.getChildFile("1.wav"), sine(200.0, 1.0));
            writeWav(turns.getChildFile("2.wav"), sine(300.0, 1.0));
            writeWav(turns.getChildFile("3.wav"), sine(400.0, 1.0));
            const auto named = root.getChildFile("named");
            named.createDirectory();
            writeWav(named.getChildFile("high C5.wav"), sine(hzOf(72.0), 1.0));
            writeWav(named.getChildFile("low C4.wav"), sine(hzOf(60.0), 1.0));

            const int turnsHandle = library.acquire("turns");
            const int namedHandle = library.acquire("named");
            expect(library.waitUntilLoaded(turnsHandle, 20000) && library.waitUntilLoaded(namedHandle, 20000));

            {
                Player inTurn(turnsHandle, folderMode::roundRobin, -1.0f);
                for (const double wanted : { 200.0, 300.0, 400.0, 200.0 })
                {
                    const double heard = inTurn.play(60);
                    expect(closeTo(heard, wanted), "Round Robin: " + juce::String(heard, 1) + " Hz for " + juce::String(wanted, 1));
                }
            }
            {
                // Kit, as every folder played before Files existed, even with note names: name order, own speed.
                // (a part each: a kit's file plays to its end after the key is let go)
                Player first(namedHandle, folderMode::kit, -1.0f), second(namedHandle, folderMode::kit, -1.0f);
                expect(closeTo(first.play(48), hzOf(72.0)), "Kit: First Key plays the first file by name at its own speed");
                expect(closeTo(second.play(49), hzOf(60.0)), "Kit: the next key the next file");
            }
            {
                Player keymap(namedHandle, folderMode::keymap, -1.0f);
                expect(closeTo(keymap.play(62), hzOf(62.0)), "Keymap: D4 from the C4 file");
                expect(closeTo(keymap.play(71), hzOf(71.0)), "Keymap: B4 from the C5 file");
                expect(closeTo(keymap.play(84), hzOf(84.0)), "Keymap: C6 from the C5 file");
            }
            {
                // Tune Auto's note is for one file: a folder plays its files from their own notes.
                Player folderTuned(turnsHandle, folderMode::roundRobin, 57.0f);
                expect(closeTo(folderTuned.play(60), 200.0), "a folder ignores Tune's note");
            }
            library.release(turnsHandle);
            library.release(namedHandle);
        }

        library.setFolder(juce::File());
        root.deleteRecursively();
    }
};

static V3OwnRecordingTests v3OwnRecordingTests;
