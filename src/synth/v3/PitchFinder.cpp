#include "PitchFinder.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <vector>

#include <juce_core/juce_core.h>
#include <juce_dsp/juce_dsp.h>

namespace coolsynth::synth::v3
{
    namespace
    {
        constexpr double kPi = 3.14159265358979323846;
        constexpr int harmonicsChecked = 12;

        double noteOf(double hz) noexcept { return 69.0 + 12.0 * std::log2(hz / 440.0); }

        struct Frame
        {
            bool voiced = false;
            double note = 0.0;
            float aperiodicity = 1.0f;
            float rms = 0.0f;
        };

        /** YIN on one frame at a time: the difference function by FFT (the cross term as a correlation, the two
            energies as running sums), its cumulative mean normalised form, the first dip and its parabola. */
        class FrameReader final
        {
        public:
            explicit FrameReader(double sampleRate)
                : rate(sampleRate),
                  lagMax(std::max(8, static_cast<int>(std::ceil(sampleRate / PitchFinder::lowestHz)))),
                  lagMin(std::max(2, static_cast<int>(std::floor(sampleRate / PitchFinder::highestHz)))),
                  width(lagMax)
            {
                int order = 4;
                while ((1 << order) < width + lagMax + 1)
                    ++order;
                size = 1 << order;
                fft = std::make_unique<juce::dsp::FFT>(order);
                first.assign(static_cast<std::size_t>(2 * size), 0.0f);
                whole.assign(static_cast<std::size_t>(2 * size), 0.0f);
                difference.assign(static_cast<std::size_t>(lagMax + 2), 0.0);
                normalised.assign(static_cast<std::size_t>(lagMax + 2), 1.0);
                energy.assign(static_cast<std::size_t>(span() + 1), 0.0);
            }

            /** The samples one frame reads from where it starts. */
            [[nodiscard]] int span() const noexcept { return width + lagMax + 1; }

            /** One frame from x[0 .. span()). */
            Frame read(const float* x)
            {
                Frame frame;
                const int n = span();
                energy[0] = 0.0;
                for (int i = 0; i < n; ++i)
                    energy[static_cast<std::size_t>(i + 1)] = energy[static_cast<std::size_t>(i)] + static_cast<double>(x[i]) * x[i];
                const double e0 = energy[static_cast<std::size_t>(width)];
                frame.rms = static_cast<float>(std::sqrt(e0 / width));
                if (e0 <= 1.0e-12)
                    return frame;

                // The cross term sum x[j] x[j + tau], j < width, as the correlation of the frame's first `width` samples
                // with all of it: conj(A) B. Every product lies inside `size`, so the circular correlation is the plain one.
                std::fill(first.begin(), first.end(), 0.0f);
                std::fill(whole.begin(), whole.end(), 0.0f);
                std::copy(x, x + width, first.begin());
                std::copy(x, x + n, whole.begin());
                fft->performRealOnlyForwardTransform(first.data(), true);
                fft->performRealOnlyForwardTransform(whole.data(), true);
                for (int k = 0; k <= size / 2; ++k)
                {
                    const auto re = static_cast<std::size_t>(2 * k), im = re + 1;
                    const float ar = first[re], ai = first[im], br = whole[re], bi = whole[im];
                    first[re] = ar * br + ai * bi;
                    first[im] = ar * bi - ai * br;
                }
                std::fill(first.begin() + size + 2, first.end(), 0.0f);
                fft->performRealOnlyInverseTransform(first.data());
                // The correlation at lag 0 is e0 itself: that sets its scale, whatever the FFT's own.
                if (! (first[0] > 0.0f))
                    return frame;
                const double scale = e0 / static_cast<double>(first[0]);

                difference[0] = 0.0;
                normalised[0] = 1.0;
                double running = 0.0;
                for (int tau = 1; tau <= lagMax; ++tau)
                {
                    const auto t = static_cast<std::size_t>(tau);
                    const double eTau = energy[t + static_cast<std::size_t>(width)] - energy[t];
                    difference[t] = std::max(0.0, e0 + eTau - 2.0 * scale * static_cast<double>(first[t]));
                    running += difference[t];
                    normalised[t] = running > 0.0 ? difference[t] * tau / running : 1.0;
                }

                // The first dip under the threshold, followed down to its floor; else the deepest.
                int best = -1;
                for (int tau = lagMin; tau < lagMax; ++tau)
                    if (normalised[static_cast<std::size_t>(tau)] < PitchFinder::dipThreshold)
                    {
                        while (tau + 1 < lagMax && normalised[static_cast<std::size_t>(tau + 1)] < normalised[static_cast<std::size_t>(tau)])
                            ++tau;
                        best = tau;
                        break;
                    }
                if (best < 0)
                {
                    best = lagMin;
                    for (int tau = lagMin + 1; tau < lagMax; ++tau)
                        if (normalised[static_cast<std::size_t>(tau)] < normalised[static_cast<std::size_t>(best)])
                            best = tau;
                }
                frame.aperiodicity = static_cast<float>(normalised[static_cast<std::size_t>(best)]);
                if (frame.aperiodicity > PitchFinder::voicedBelow || best <= lagMin)
                    return frame; // no period, or one at the edge of the range (above the highest pitch)

                // Between samples: a parabola through the plain difference around the dip.
                const double y0 = difference[static_cast<std::size_t>(best - 1)];
                const double y1 = difference[static_cast<std::size_t>(best)];
                const double y2 = difference[static_cast<std::size_t>(best + 1)];
                const double bend = y0 - 2.0 * y1 + y2;
                const double shift = bend > 0.0 ? std::clamp(0.5 * (y0 - y2) / bend, -1.0, 1.0) : 0.0;
                frame.voiced = true;
                frame.note = noteOf(rate / (best + shift));
                return frame;
            }

        private:
            double rate;
            int lagMax, lagMin, width;
            int size = 16;
            std::unique_ptr<juce::dsp::FFT> fft;
            std::vector<float> first, whole;
            std::vector<double> difference, normalised, energy;
        };

        /** The power of harmonics 1 to 12 of `hz` over a stretch: the mean of up to four Hann windows about eight periods
            long (the harmonics eight bins apart), each harmonic the strongest bin within 3 % and a bin and a half. */
        std::array<double, harmonicsChecked + 1> harmonicPowers(const float* x, int length, double rate, double hz)
        {
            std::array<double, harmonicsChecked + 1> power {};
            const int windowLength = std::min(length, std::max(1024, static_cast<int>(std::lround(8.0 * rate / hz))));
            if (windowLength < 64)
                return power;
            int order = 6;
            while ((1 << order) < 2 * windowLength)
                ++order;
            const int size = 1 << order;
            juce::dsp::FFT fft(order);
            std::vector<float> buffer(static_cast<std::size_t>(2 * size));
            const int windows = std::max(1, std::min(4, length / windowLength));
            const double binHz = rate / size;
            for (int w = 0; w < windows; ++w)
            {
                const int at = windows == 1 ? 0 : static_cast<int>(static_cast<long long>(length - windowLength) * w / (windows - 1));
                std::fill(buffer.begin(), buffer.end(), 0.0f);
                for (int i = 0; i < windowLength; ++i)
                    buffer[static_cast<std::size_t>(i)] = x[at + i] * static_cast<float>(0.5 - 0.5 * std::cos(2.0 * kPi * (i + 0.5) / windowLength));
                fft.performRealOnlyForwardTransform(buffer.data(), true);
                for (int k = 1; k <= harmonicsChecked; ++k)
                {
                    if (k * hz > 0.45 * rate)
                        break;
                    const double centre = k * hz / binHz;
                    const double reach = 0.03 * centre + 1.5;
                    const int lo = std::max(1, static_cast<int>(std::floor(centre - reach)));
                    const int hi = std::min(size / 2, static_cast<int>(std::ceil(centre + reach)));
                    double strongest = 0.0;
                    for (int b = lo; b <= hi; ++b)
                    {
                        const double re = buffer[static_cast<std::size_t>(2 * b)], im = buffer[static_cast<std::size_t>(2 * b + 1)];
                        strongest = std::max(strongest, re * re + im * im);
                    }
                    power[static_cast<std::size_t>(k)] += strongest / windows;
                }
            }
            return power;
        }
    }

    FoundPitch PitchFinder::find(const float* mono, int length, double rate)
    {
        FoundPitch result;
        if (mono == nullptr || length <= 0 || rate <= 0.0)
        {
            result.why = FoundPitch::Why::tooShort;
            return result;
        }

        // From the first audible sample, at most longestSeconds.
        int start = 0;
        while (start < length && std::abs(mono[start]) < audibleLevel)
            ++start;
        if (start >= length)
        {
            result.why = FoundPitch::Why::silent;
            return result;
        }
        const int end = static_cast<int>(std::min<long long>(length, start + static_cast<long long>(std::llround(longestSeconds * rate))));

        FrameReader reader(rate);
        const int hop = std::max(1, static_cast<int>(std::lround(hopSeconds * rate)));
        const int span = reader.span();
        if (end - start < span)
        {
            result.why = FoundPitch::Why::tooShort;
            return result;
        }
        std::vector<Frame> frames;
        frames.reserve(static_cast<std::size_t>((end - start - span) / hop + 1));
        for (int at = start; at + span <= end; at += hop)
            frames.push_back(reader.read(mono + at));

        float loudest = 0.0f;
        for (const auto& f : frames)
            loudest = std::max(loudest, f.rms);
        if (loudest < audibleLevel)
        {
            result.why = FoundPitch::Why::silent;
            return result;
        }
        const float gate = loudest * 0.0316f; // 30 dB under the loudest frame
        for (auto& f : frames)
            if (f.rms < gate)
                f.voiced = false;

        // The longest steady run of voiced frames.
        std::vector<int> run, best;
        int totalVoiced = 0, lastVoiced = -1000;
        double lastNote = 0.0;
        for (int i = 0; i < static_cast<int>(frames.size()); ++i)
        {
            const auto& f = frames[static_cast<std::size_t>(i)];
            if (! f.voiced)
                continue;
            ++totalVoiced;
            const bool joins = i - lastVoiced <= 1 + longestGapFrames; // ("near" is a macro under windows.h)
            const double step = f.note - lastNote;
            if (! run.empty() && joins && std::abs(step) <= steadyStepSemitones)
                run.push_back(i);
            else if (! run.empty() && joins && std::abs(std::abs(step) - 12.0) <= steadyStepSemitones)
                continue; // one frame an octave off: passed over, the run goes on from the note before it
            else
            {
                if (run.size() > best.size())
                    best = run;
                run.assign(1, i);
            }
            lastNote = f.note;
            lastVoiced = i;
        }
        if (run.size() > best.size())
            best = run;

        if (totalVoiced == 0 || static_cast<double>(best.size()) * hop < shortestNoteSeconds * rate || best.size() * 2 < static_cast<std::size_t>(totalVoiced))
        {
            result.why = FoundPitch::Why::noSteadyNote;
            return result;
        }

        // The run without its attack and release; its notes' mean without the highest and lowest fifth.
        const std::size_t from = best.size() * 2 / 10, to = best.size() - best.size() / 10;
        std::vector<double> notes;
        notes.reserve(to - from);
        double clarity = 0.0;
        for (std::size_t k = from; k < to; ++k)
        {
            const auto& f = frames[static_cast<std::size_t>(best[k])];
            notes.push_back(f.note);
            clarity += 1.0 - f.aperiodicity;
        }
        if (notes.empty())
        {
            result.why = FoundPitch::Why::noSteadyNote;
            return result;
        }
        std::sort(notes.begin(), notes.end());
        const std::size_t cut = notes.size() / 5;
        double sum = 0.0;
        for (std::size_t k = cut; k < notes.size() - cut; ++k)
            sum += notes[k];
        double note = sum / static_cast<double>(notes.size() - 2 * cut);
        const double spread = notes[std::min(notes.size() - 1, notes.size() * 9 / 10)] - notes[notes.size() / 10];
        if (spread > widestSpreadSemitones)
        {
            result.why = FoundPitch::Why::noSteadyNote;
            return result;
        }

        // The stretch in the recording, for the harmonics.
        const int stretchFrom = start + best[from] * hop;
        const int stretchTo = std::min(end, start + best[to - 1] * hop + span);
        for (int octavesUp = 0;; ++octavesUp)
        {
            const double hz = 440.0 * std::exp2((note - 69.0) / 12.0);
            const auto power = harmonicPowers(mono + stretchFrom, stretchTo - stretchFrom, rate, hz);
            double odd = 0.0, even = 0.0, strongest = 0.0;
            for (int k = 1; k <= harmonicsChecked; ++k)
            {
                (k % 2 != 0 ? odd : even) += power[static_cast<std::size_t>(k)];
                strongest = std::max(strongest, power[static_cast<std::size_t>(k)]);
            }
            if (octavesUp < 2 && even > 0.0 && odd < even * 1.0e-3 && hz * 2.0 <= highestHz)
            {
                note += 12.0; // every odd harmonic missing: the period read was two of the note's
                continue;
            }
            const double lowest = std::max({ power[1], power[2], power[3] });
            if (strongest <= 0.0 || lowest < strongest * 1.0e-4)
            {
                result.why = FoundPitch::Why::moreThanOneNote;
                return result;
            }
            break;
        }

        result.why = FoundPitch::Why::found;
        result.note = note;
        result.clarity = static_cast<float>(clarity / static_cast<double>(to - from));
        result.fromSeconds = stretchFrom / rate;
        result.seconds = (stretchTo - stretchFrom) / rate;
        return result;
    }
}
