#include "AudioWorkers.h"

#include <algorithm>
#include <set>

#include <juce_audio_basics/juce_audio_basics.h>

#include "diagnostics/AudioThreadAlarm.h"
#include "diagnostics/FlightRecorder.h"

#if JUCE_WINDOWS
 #ifndef WIN32_LEAN_AND_MEAN
  #define WIN32_LEAN_AND_MEAN
 #endif
 #ifndef NOMINMAX
  #define NOMINMAX
 #endif
 #include <windows.h>
 #include <avrt.h>
 #include <intrin.h>
 #pragma comment(lib, "avrt.lib")
 #pragma comment(lib, "Synchronization.lib")
#elif JUCE_LINUX
 #include <climits>
 #include <ctime>
 #if JUCE_INTEL
  #include <immintrin.h>
 #endif
 #include <linux/futex.h>
 #include <sys/syscall.h>
 #include <unistd.h>
#endif

namespace coolsynth::synth::v3
{
#if JUCE_LINUX
    namespace
    {
        // Linux's WaitOnAddress and WakeByAddressAll (D408): a futex on the generation word, private to the program.
        static_assert(sizeof(std::atomic<std::uint32_t>) == sizeof(std::uint32_t) && std::atomic<std::uint32_t>::is_always_lock_free);

        void waitWhileUnchanged(std::atomic<std::uint32_t>& word, std::uint32_t seen, long milliseconds) noexcept
        {
            const timespec timeout { 0, milliseconds * 1000000L };
            syscall(SYS_futex, reinterpret_cast<std::uint32_t*>(&word), FUTEX_WAIT_PRIVATE, seen, &timeout, nullptr, 0);
        }

        void wakeAll(std::atomic<std::uint32_t>& word) noexcept
        {
            syscall(SYS_futex, reinterpret_cast<std::uint32_t*>(&word), FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
        }
    }
#endif

    juce::String CpuLayout::describe() const
    {
        return juce::String(physical) + " cores, " + juce::String(logical) + " threads, " + juce::String(cacheGroups)
               + (cacheGroups == 1 ? " cache group" : " cache groups") + (efficiencyClasses > 1 ? ", performance and efficiency cores" : "");
    }

    CpuLayout CpuLayout::detect()
    {
        CpuLayout layout;
        layout.logical = std::max(1, juce::SystemStats::getNumCpus());
        layout.physical = std::max(1, juce::SystemStats::getNumPhysicalCpus());
#if JUCE_WINDOWS
        DWORD bytes = 0;
        GetLogicalProcessorInformationEx(RelationAll, nullptr, &bytes);
        if (bytes > 0)
        {
            juce::HeapBlock<std::uint8_t> buffer(bytes);
            if (GetLogicalProcessorInformationEx(RelationAll, reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.get()), &bytes))
            {
                int cores = 0, caches = 0;
                std::set<int> classes;
                for (DWORD at = 0; at < bytes;)
                {
                    const auto* info = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buffer.get() + at);
                    if (info->Relationship == RelationProcessorCore)
                    {
                        ++cores;
                        classes.insert(info->Processor.EfficiencyClass);
                    }
                    else if (info->Relationship == RelationCache && info->Cache.Level == 3)
                        ++caches;
                    at += info->Size;
                }
                layout.physical = std::max(1, cores);
                layout.cacheGroups = std::max(1, caches);
                layout.efficiencyClasses = std::max(1, static_cast<int>(classes.size()));
            }
        }
#endif
        return layout;
    }

    // ---- A worker -------------------------------------------------------------------------------------------

    class AudioWorkers::Worker final : public juce::Thread
    {
    public:
        Worker(AudioWorkers& o, int threadIndex)
            : juce::Thread("CoolSynth audio worker " + juce::String(threadIndex)), owner(o), index(threadIndex) {}

        void run() override
        {
#if JUCE_WINDOWS
            DWORD taskIndex = 0;
            const HANDLE mmcss = AvSetMmThreadCharacteristicsW(L"Pro Audio", &taskIndex); // like the audio thread itself
            if (mmcss == nullptr)
                diag::record(diag::Event::message, static_cast<int>(GetLastError()), 0, 0.0f, 0.0f, "audio worker not registered with MMCSS");
#endif
            const juce::ScopedNoDenormals noDenormals; // flush-to-zero belongs to each thread
            std::uint32_t seen = owner.generation.load(std::memory_order_acquire);
            while (! owner.stopping.load(std::memory_order_acquire) && ! threadShouldExit())
            {
                const auto now = owner.generation.load(std::memory_order_acquire);
                if (now == seen)
                {
#if JUCE_WINDOWS
                    WaitOnAddress(&owner.generation, &seen, sizeof(seen), 200);
#elif JUCE_LINUX
                    waitWhileUnchanged(owner.generation, seen, 200);
#else
                    juce::Thread::sleep(1);
#endif
                    continue;
                }
                seen = now;
                // How late this helper woke for the block (D172): the flight recorder's "late workers".
                const auto woke = juce::Time::getHighResolutionTicks() - owner.blockStartTicks.load(std::memory_order_acquire);
                auto& mine = owner.counters[static_cast<std::size_t>(index)];
                if (woke > mine.worstWakeTicks.load(std::memory_order_relaxed))
                    mine.worstWakeTicks.store(woke, std::memory_order_relaxed);
                if (static_cast<double>(woke) > lateTicks)
                    mine.lateWakes.fetch_add(1, std::memory_order_relaxed);
                owner.work(index);
            }
#if JUCE_WINDOWS
            if (mmcss != nullptr)
                AvRevertMmThreadCharacteristics(mmcss);
#endif
        }

    private:
        AudioWorkers& owner;
        const int index; // 1.. : thread 0 is the audio thread
        const double lateTicks = AudioWorkers::lateWakeMs * 0.001 * static_cast<double>(juce::Time::getHighResolutionTicksPerSecond());
    };

    // ---- The pool ----------------------------------------------------------------------------------------------

    AudioWorkers& AudioWorkers::instance()
    {
        static AudioWorkers pool;
        return pool;
    }

    AudioWorkers::AudioWorkers() : layout(CpuLayout::detect()) {}

    AudioWorkers::~AudioWorkers()
    {
        stopWorkers();
    }

    void AudioWorkers::stopWorkers()
    {
        stopping.store(true, std::memory_order_release);
        generation.fetch_add(1, std::memory_order_acq_rel);
#if JUCE_WINDOWS
        WakeByAddressAll(&generation);
#elif JUCE_LINUX
        wakeAll(generation);
#endif
        for (auto& worker : workers)
            worker->stopThread(2000);
    }

    void AudioWorkers::shutDown()
    {
        const juce::ScopedLock lock(prepareLock);
        if (! prepared)
            return;
        stopWorkers();
        workers.clear();
        prepared = false;
        stopping.store(false, std::memory_order_release);
    }

    void AudioWorkers::prepare()
    {
        const juce::ScopedLock lock(prepareLock);
        if (prepared)
            return;
        prepared = true;
#if JUCE_WINDOWS || JUCE_LINUX
        // Three helpers render the earlier sounds and the one fading next to the sound played (D158); never more
        // than the physical cores less two, so the system and the sample loaders keep theirs.
        const int count = std::clamp(layout.physical - 2, 0, 3);
        for (int i = 0; i < count; ++i)
        {
            workers.push_back(std::make_unique<Worker>(*this, i + 1));
           #if JUCE_LINUX
            // Real-time where the user may (the audio or realtime group, or rtkit): JUCE's 2 of 10 is SCHED_RR 20,
            // PipeWire's own level and rtkit's ceiling, never above a host's audio thread (D408). Otherwise an
            // ordinary thread, which still renders, only waking later under load.
            if (! workers.back()->startRealtimeThread(juce::Thread::RealtimeOptions {}.withPriority(2)))
            {
                diag::record(diag::Event::message, i + 1, 0, 0.0f, 0.0f, "audio worker not real-time (no rtprio allowed)");
                workers.back()->startThread(juce::Thread::Priority::highest);
            }
           #else
            workers.back()->startThread(juce::Thread::Priority::highest);
           #endif
        }
#endif
        diag::record(diag::Event::message, layout.physical, layout.logical, static_cast<float>(workerCount()), 0.0f,
                     ("CPU: " + layout.describe() + "; audio workers (cores, threads)").toRawUTF8());
    }

    void AudioWorkers::work(int thread) noexcept
    {
        auto& mine = counters[static_cast<std::size_t>(thread)];
        for (;;)
        {
            // The claim holds the block and the next task together: a worker late from an earlier block cannot take
            // a task of a later one with that block's details.
            auto claimed = claim.load(std::memory_order_acquire);
            const int count = taskCount.load(std::memory_order_acquire);
            const auto index = static_cast<int>(claimed & 0xFFFFFFFFu);
            if (index >= count)
                return;
            if (! claim.compare_exchange_weak(claimed, claimed + 1, std::memory_order_acq_rel))
                continue;
            const Task task = currentTask.load(std::memory_order_acquire);
            void* context = currentContext.load(std::memory_order_acquire);
            const auto started = juce::Time::getHighResolutionTicks();
            {
                const diag::AudioBlockScope block; // the allocation alarm watches workers too (D161)
                task(context, index);
            }
            mine.taskTicks.fetch_add(juce::Time::getHighResolutionTicks() - started, std::memory_order_relaxed);
            pending.fetch_sub(1, std::memory_order_acq_rel);
        }
    }

    void AudioWorkers::run(Task task, void* context, int count) noexcept
    {
        if (count <= 0)
            return;
        // Another CoolSynth in the same program is using the helpers this block: this one renders on its own thread.
        if (workers.empty() || count == 1 || busy.exchange(true, std::memory_order_acq_rel))
        {
            for (int i = 0; i < count; ++i)
                task(context, i);
            return;
        }
        currentTask.store(task, std::memory_order_release);
        currentContext.store(context, std::memory_order_release);
        taskCount.store(std::min(count, maxTasks), std::memory_order_release);
        pending.store(std::min(count, maxTasks), std::memory_order_release);
        const auto block = ++blockNumber;
        claim.store(static_cast<std::uint64_t>(block) << 32, std::memory_order_release);
        blockStartTicks.store(juce::Time::getHighResolutionTicks(), std::memory_order_release);
        generation.store(block, std::memory_order_release);
#if JUCE_WINDOWS
        WakeByAddressAll(&generation);
#elif JUCE_LINUX
        wakeAll(generation);
#endif
        work(0); // the audio thread takes tasks too
        const auto waitStarted = juce::Time::getHighResolutionTicks();
        while (pending.load(std::memory_order_acquire) != 0)
        {
#if JUCE_WINDOWS || (JUCE_LINUX && JUCE_INTEL)
            _mm_pause(); // only for a task a worker has begun
#endif
        }
        if (const auto waited = juce::Time::getHighResolutionTicks() - waitStarted; waited > worstWaitTicks.load(std::memory_order_relaxed))
            worstWaitTicks.store(waited, std::memory_order_relaxed);
        sharedBlocks.fetch_add(1, std::memory_order_relaxed);
        busy.store(false, std::memory_order_release);
    }

    AudioWorkers::Activity AudioWorkers::takeActivity() noexcept
    {
        Activity a;
        a.threads = std::min(maxThreads, 1 + workerCount());
        const double msPerTick = 1000.0 / static_cast<double>(juce::Time::getHighResolutionTicksPerSecond());
        for (int i = 0; i < a.threads; ++i)
        {
            const auto n = static_cast<std::size_t>(i);
            auto& c = counters[n];
            a.taskMs[n] = static_cast<double>(c.taskTicks.exchange(0, std::memory_order_relaxed)) * msPerTick;
            a.worstWakeMs[n] = static_cast<double>(c.worstWakeTicks.exchange(0, std::memory_order_relaxed)) * msPerTick;
            a.lateWakes[n] = c.lateWakes.exchange(0, std::memory_order_relaxed);
        }
        a.worstWaitMs = static_cast<double>(worstWaitTicks.exchange(0, std::memory_order_relaxed)) * msPerTick;
        a.sharedBlocks = sharedBlocks.exchange(0, std::memory_order_relaxed);
        return a;
    }
}
