// The test program's operator new (D161): every allocation on a thread inside an audio block is counted
// (diagnostics/AudioThreadAlarm.h). Also built into the render tool.

#include <cstdlib>
#include <new>

#include "diagnostics/AudioThreadAlarm.h"

namespace
{
    void* allocate(std::size_t size)
    {
        coolsynth::diag::noteAllocation(size);
        if (void* p = std::malloc(size == 0 ? 1 : size))
            return p;
        throw std::bad_alloc();
    }

    void* allocateNoThrow(std::size_t size) noexcept
    {
        coolsynth::diag::noteAllocation(size);
        return std::malloc(size == 0 ? 1 : size);
    }
}

void* operator new(std::size_t size) { return allocate(size); }
void* operator new[](std::size_t size) { return allocate(size); }
void* operator new(std::size_t size, const std::nothrow_t&) noexcept { return allocateNoThrow(size); }
void* operator new[](std::size_t size, const std::nothrow_t&) noexcept { return allocateNoThrow(size); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { std::free(p); }

// The wider watch (D222): the C heap through the debug runtime's allocation hook; locks, waits, sleeps and files by
// pointing the import tables of the program and of Microsoft's C and C++ runtimes at counting stand-ins, each of which
// calls the real function. Clang's RealtimeSanitizer and Tracktion's rtcheck do this by interposition from a library
// they bring. Calls through GetProcAddress, or from Windows' own libraries, are not seen. The Mac's and Linux's are below.
#if defined(_WIN32)
 #ifndef NOMINMAX
  #define NOMINMAX
 #endif
 #include <windows.h>
 #include <crtdbg.h>
 #include <dbghelp.h>
 #include <algorithm>
 #include <cstring>
 #include <string>
 #pragma comment(lib, "dbghelp.lib")

namespace
{
    namespace diag = coolsynth::diag;

    template <typename Function>
    struct Original
    {
        Function call = nullptr;
    };

    // Where the first few counted calls came from, named by firstBlockingCallers once the blocks are done.
    constexpr int keptStacks = 4, keptFrames = 12;
    void* stacks[keptStacks][keptFrames] {};

    void note(diag::BlockingCall kind) noexcept
    {
        const int index = diag::noteBlockingCall(kind);
        if (index >= 0 && index < keptStacks)
            RtlCaptureStackBackTrace(1, keptFrames, stacks[index], nullptr);
    }

    Original<decltype(&EnterCriticalSection)> enterCriticalSection;
    Original<decltype(&AcquireSRWLockExclusive)> acquireSrwExclusive;
    Original<decltype(&AcquireSRWLockShared)> acquireSrwShared;
    Original<decltype(&SleepConditionVariableSRW)> sleepConditionSrw;
    Original<decltype(&SleepConditionVariableCS)> sleepConditionCs;
    Original<decltype(&WaitForSingleObject)> waitSingle;
    Original<decltype(&WaitForSingleObjectEx)> waitSingleEx;
    Original<decltype(&WaitForMultipleObjects)> waitMultiple;
    Original<decltype(&WaitForMultipleObjectsEx)> waitMultipleEx;
    Original<decltype(&Sleep)> sleepPlain;
    Original<decltype(&SleepEx)> sleepEx;
    Original<decltype(&CreateFileW)> createFileW;
    Original<decltype(&CreateFileA)> createFileA;
    Original<decltype(&ReadFile)> readFile;
    Original<decltype(&WriteFile)> writeFile;
    Original<decltype(&GetFileAttributesW)> fileAttributes;
    Original<decltype(&GetFileAttributesExW)> fileAttributesEx;
    Original<decltype(&FindFirstFileW)> findFirstFile;
    Original<decltype(&::free)> heapFree;
    Original<decltype(&::malloc)> heapMalloc;
    Original<decltype(&::calloc)> heapCalloc;
    Original<decltype(&::realloc)> heapRealloc;

    // free(nullptr) does nothing, as the C standard says; the debug runtime takes its heap lock for it all the same,
    // which the release runtime does not, so every buffer view's empty heap block looked like a lock (D222).
    void __cdecl countedFree(void* block)
    {
        if (block == nullptr)
            return;
        note(diag::BlockingCall::heap);
        heapFree.call(block);
    }
    void* __cdecl countedMalloc(size_t size) { note(diag::BlockingCall::heap); return heapMalloc.call(size); }
    void* __cdecl countedCalloc(size_t count, size_t size) { note(diag::BlockingCall::heap); return heapCalloc.call(count, size); }
    void* __cdecl countedRealloc(void* block, size_t size) { note(diag::BlockingCall::heap); return heapRealloc.call(block, size); }

    // A release build carries the C runtime inside it (/MT): its malloc is no import to point elsewhere, and there is
    // no debug allocation hook. Its heap is watched where that runtime asks Windows for memory (the 0.4.0 release
    // run, D228).
    Original<decltype(&HeapAlloc)> heapAlloc;
    Original<decltype(&HeapReAlloc)> heapReAlloc;
    Original<decltype(&HeapFree)> heapFreeBlock;
    LPVOID WINAPI countedHeapAlloc(HANDLE heap, DWORD flags, SIZE_T size) { note(diag::BlockingCall::heap); return heapAlloc.call(heap, flags, size); }
    LPVOID WINAPI countedHeapReAlloc(HANDLE heap, DWORD flags, LPVOID block, SIZE_T size)
    {
        note(diag::BlockingCall::heap);
        return heapReAlloc.call(heap, flags, block, size);
    }
    BOOL WINAPI countedHeapFree(HANDLE heap, DWORD flags, LPVOID block)
    {
        if (block != nullptr)
            note(diag::BlockingCall::heap);
        return heapFreeBlock.call(heap, flags, block);
    }

    void WINAPI countedEnterCriticalSection(LPCRITICAL_SECTION cs) { note(diag::BlockingCall::lock); enterCriticalSection.call(cs); }
    void WINAPI countedAcquireSrwExclusive(PSRWLOCK lock) { note(diag::BlockingCall::lock); acquireSrwExclusive.call(lock); }
    void WINAPI countedAcquireSrwShared(PSRWLOCK lock) { note(diag::BlockingCall::lock); acquireSrwShared.call(lock); }
    BOOL WINAPI countedSleepConditionSrw(PCONDITION_VARIABLE c, PSRWLOCK l, DWORD ms, ULONG flags)
    {
        note(diag::BlockingCall::wait);
        return sleepConditionSrw.call(c, l, ms, flags);
    }
    BOOL WINAPI countedSleepConditionCs(PCONDITION_VARIABLE c, PCRITICAL_SECTION cs, DWORD ms)
    {
        note(diag::BlockingCall::wait);
        return sleepConditionCs.call(c, cs, ms);
    }
    DWORD WINAPI countedWaitSingle(HANDLE h, DWORD ms) { note(diag::BlockingCall::wait); return waitSingle.call(h, ms); }
    DWORD WINAPI countedWaitSingleEx(HANDLE h, DWORD ms, BOOL alertable)
    {
        note(diag::BlockingCall::wait);
        return waitSingleEx.call(h, ms, alertable);
    }
    DWORD WINAPI countedWaitMultiple(DWORD n, const HANDLE* h, BOOL all, DWORD ms)
    {
        note(diag::BlockingCall::wait);
        return waitMultiple.call(n, h, all, ms);
    }
    DWORD WINAPI countedWaitMultipleEx(DWORD n, const HANDLE* h, BOOL all, DWORD ms, BOOL alertable)
    {
        note(diag::BlockingCall::wait);
        return waitMultipleEx.call(n, h, all, ms, alertable);
    }
    void WINAPI countedSleep(DWORD ms) { note(diag::BlockingCall::sleep); sleepPlain.call(ms); }
    DWORD WINAPI countedSleepEx(DWORD ms, BOOL alertable) { note(diag::BlockingCall::sleep); return sleepEx.call(ms, alertable); }
    HANDLE WINAPI countedCreateFileW(LPCWSTR name, DWORD access, DWORD share, LPSECURITY_ATTRIBUTES sa, DWORD disposition, DWORD flags, HANDLE templ)
    {
        note(diag::BlockingCall::file);
        return createFileW.call(name, access, share, sa, disposition, flags, templ);
    }
    HANDLE WINAPI countedCreateFileA(LPCSTR name, DWORD access, DWORD share, LPSECURITY_ATTRIBUTES sa, DWORD disposition, DWORD flags, HANDLE templ)
    {
        note(diag::BlockingCall::file);
        return createFileA.call(name, access, share, sa, disposition, flags, templ);
    }
    BOOL WINAPI countedReadFile(HANDLE h, LPVOID data, DWORD size, LPDWORD read, LPOVERLAPPED o)
    {
        note(diag::BlockingCall::file);
        return readFile.call(h, data, size, read, o);
    }
    BOOL WINAPI countedWriteFile(HANDLE h, LPCVOID data, DWORD size, LPDWORD written, LPOVERLAPPED o)
    {
        note(diag::BlockingCall::file);
        return writeFile.call(h, data, size, written, o);
    }
    DWORD WINAPI countedFileAttributes(LPCWSTR name) { note(diag::BlockingCall::file); return fileAttributes.call(name); }
    BOOL WINAPI countedFileAttributesEx(LPCWSTR name, GET_FILEEX_INFO_LEVELS level, LPVOID info)
    {
        note(diag::BlockingCall::file);
        return fileAttributesEx.call(name, level, info);
    }
    HANDLE WINAPI countedFindFirstFile(LPCWSTR name, LPWIN32_FIND_DATAW data)
    {
        note(diag::BlockingCall::file);
        return findFirstFile.call(name, data);
    }

    struct Hook
    {
        const char* name;
        void** original;
        void* counted;
    };

    template <typename Function>
    Hook hook(const char* name, Original<Function>& original, Function counted)
    {
        return { name, reinterpret_cast<void**>(&original.call), reinterpret_cast<void*>(counted) };
    }

    /** Points every import of a watched function in this module at its counting stand-in. */
    void patchImports(HMODULE module, Hook* hooks, std::size_t hookCount)
    {
        if (module == nullptr)
            return;
        auto* base = reinterpret_cast<BYTE*>(module);
        const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
        const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS*>(base + dos->e_lfanew);
        const auto& directory = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
        if (directory.VirtualAddress == 0)
            return;
        for (auto* library = reinterpret_cast<IMAGE_IMPORT_DESCRIPTOR*>(base + directory.VirtualAddress); library->Name != 0; ++library)
        {
            if (library->OriginalFirstThunk == 0)
                continue;
            auto* names = reinterpret_cast<IMAGE_THUNK_DATA*>(base + library->OriginalFirstThunk);
            auto* slots = reinterpret_cast<IMAGE_THUNK_DATA*>(base + library->FirstThunk);
            for (; names->u1.AddressOfData != 0; ++names, ++slots)
            {
                if (IMAGE_SNAP_BY_ORDINAL(names->u1.Ordinal))
                    continue;
                const auto* byName = reinterpret_cast<const IMAGE_IMPORT_BY_NAME*>(base + names->u1.AddressOfData);
                const auto* name = reinterpret_cast<const char*>(byName->Name);
                for (std::size_t h = 0; h < hookCount; ++h)
                {
                    if (std::strcmp(name, hooks[h].name) != 0)
                        continue;
                    auto* slot = reinterpret_cast<void**>(&slots->u1.Function);
                    if (*slot == hooks[h].counted)
                        break;
                    if (*hooks[h].original == nullptr)
                        *hooks[h].original = *slot;
                    DWORD protection = 0;
                    if (VirtualProtect(slot, sizeof(void*), PAGE_READWRITE, &protection))
                    {
                        *slot = hooks[h].counted;
                        VirtualProtect(slot, sizeof(void*), protection, &protection);
                    }
                    break;
                }
            }
        }
    }

    int countHeap(int, void*, size_t, int, long, const unsigned char*, int)
    {
        note(diag::BlockingCall::heap);
        return TRUE;
    }
}

const char* coolsynth::diag::firstBlockingCallers()
{
    static std::string text;
    text.clear();
    const HANDLE process = GetCurrentProcess();
    static const bool symbols = [process]
    {
        SymSetOptions(SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS);
        return SymInitialize(process, nullptr, TRUE) != FALSE;
    }();
    const int count = std::min(keptStacks, audioBlockingCalls.count.load());
    for (int i = 0; i < count; ++i)
    {
        text += std::string("\n  [") + blockingCallName(audioBlockingCalls.firstKinds[static_cast<std::size_t>(i)].load()) + "] ";
        for (int f = 0; f < keptFrames && stacks[i][f] != nullptr; ++f)
        {
            alignas(SYMBOL_INFO) char buffer[sizeof(SYMBOL_INFO) + 256] {};
            auto* info = reinterpret_cast<SYMBOL_INFO*>(buffer);
            info->SizeOfStruct = sizeof(SYMBOL_INFO);
            info->MaxNameLen = 255;
            DWORD64 displacement = 0;
            text += symbols && SymFromAddr(process, reinterpret_cast<DWORD64>(stacks[i][f]), &displacement, info) ? info->Name : "?";
            text += " < ";
        }
    }
    return text.c_str();
}

bool coolsynth::diag::watchBlockingCalls()
{
    static const bool watching = []
    {
        Hook hooks[] {
            hook("EnterCriticalSection", enterCriticalSection, &countedEnterCriticalSection),
            hook("AcquireSRWLockExclusive", acquireSrwExclusive, &countedAcquireSrwExclusive),
            hook("AcquireSRWLockShared", acquireSrwShared, &countedAcquireSrwShared),
            hook("SleepConditionVariableSRW", sleepConditionSrw, &countedSleepConditionSrw),
            hook("SleepConditionVariableCS", sleepConditionCs, &countedSleepConditionCs),
            hook("WaitForSingleObject", waitSingle, &countedWaitSingle),
            hook("WaitForSingleObjectEx", waitSingleEx, &countedWaitSingleEx),
            hook("WaitForMultipleObjects", waitMultiple, &countedWaitMultiple),
            hook("WaitForMultipleObjectsEx", waitMultipleEx, &countedWaitMultipleEx),
            hook("Sleep", sleepPlain, &countedSleep),
            hook("SleepEx", sleepEx, &countedSleepEx),
            hook("CreateFileW", createFileW, &countedCreateFileW),
            hook("CreateFileA", createFileA, &countedCreateFileA),
            hook("ReadFile", readFile, &countedReadFile),
            hook("WriteFile", writeFile, &countedWriteFile),
            hook("GetFileAttributesW", fileAttributes, &countedFileAttributes),
            hook("GetFileAttributesExW", fileAttributesEx, &countedFileAttributesEx),
            hook("FindFirstFileW", findFirstFile, &countedFindFirstFile),
            hook("free", heapFree, &countedFree),
            hook("malloc", heapMalloc, &countedMalloc),
            hook("calloc", heapCalloc, &countedCalloc),
            hook("realloc", heapRealloc, &countedRealloc),
        };
        // The program itself (JUCE is linked into it) and the runtimes it calls through, whose own locks (std::mutex,
        // the C library's file and heap locks) would otherwise be out of sight.
        for (const auto* module : { static_cast<const wchar_t*>(nullptr), L"msvcp140d_atomic_wait.dll",
                                    L"ucrtbased.dll", L"vcruntime140d.dll", L"vcruntime140_1d.dll",
                                    L"msvcp140_atomic_wait.dll", L"ucrtbase.dll", L"vcruntime140.dll" })
            patchImports(GetModuleHandleW(module), hooks, std::size(hooks));
        // The C++ library all but its critical sections: those are the debug build's iterator checks (std::_Lockit,
        // every vector iterator), gone from a release build; its mutexes are slim reader/writer locks, still watched.
        for (const auto* module : { L"msvcp140d.dll", L"msvcp140.dll" })
            patchImports(GetModuleHandleW(module), hooks + 1, std::size(hooks) - 1);
       #if defined(_DEBUG)
        _CrtSetAllocHook(&countHeap);
       #else
        Hook windowsHeap[] {
            hook("HeapAlloc", heapAlloc, &countedHeapAlloc),
            hook("HeapReAlloc", heapReAlloc, &countedHeapReAlloc),
            hook("HeapFree", heapFreeBlock, &countedHeapFree),
        };
        patchImports(GetModuleHandleW(nullptr), windowsHeap, std::size(windowsHeap));
       #endif
        return enterCriticalSection.call != nullptr && sleepPlain.call != nullptr;
    }();
    return watching;
}
#elif defined(__APPLE__)
 #include <algorithm>
 #include <atomic>
 #include <chrono>
 #include <condition_variable>
 #include <cstdarg>
 #include <cstdio>
 #include <cxxabi.h>
 #include <dirent.h>
 #include <dlfcn.h>
 #include <execinfo.h>
 #include <fcntl.h>
 #include <iterator>
 #include <mutex>
 #include <pthread.h>
 #include <sched.h>
 #include <string>
 #include <sys/mount.h>
 #include <sys/stat.h>
 #include <unistd.h>
 #include <mach-o/dyld.h>

 #include "fishhook/fishhook.h"

// The Mac's watch (CoolSynth's D272): the same calls, rebound in this program's own image with fishhook (Facebook, BSD
// licence, tests/fishhook), as the Windows watch points import tables. Apple's libraries are reached only where this
// program calls them: libc++'s mutex taking its pthread lock, or fopen opening its file, happen inside them and are not
// seen, so libc++'s entry points that wait are rebound by their own names. JUCE is compiled into the program, so all of
// its calls are seen. Interposing does not work from a program's own image since macOS 12, only from a library.
namespace
{
    namespace diag = coolsynth::diag;

    constexpr int keptStacks = 4, keptFrames = 12;
    void* stacks[keptStacks][keptFrames] {};

    void note(diag::BlockingCall kind) noexcept
    {
        const int index = diag::noteBlockingCall(kind);
        if (index >= 0 && index < keptStacks)
            backtrace(stacks[index], keptFrames);
    }

    template <typename Function>
    struct Original
    {
        Function call = nullptr;
    };

    using NanosecondTime = std::chrono::time_point<std::chrono::system_clock, std::chrono::nanoseconds>;

    Original<void* (*)(size_t)> heapMalloc;
    Original<void* (*)(size_t, size_t)> heapCalloc;
    Original<void* (*)(void*, size_t)> heapRealloc;
    Original<void (*)(void*)> heapFree;
    Original<int (*)(pthread_mutex_t*)> mutexLock;
    Original<void (*)(std::mutex*)> stdMutexLock;
    Original<void (*)(std::recursive_mutex*)> stdRecursiveMutexLock;
    Original<void (*)(std::condition_variable*, std::unique_lock<std::mutex>*)> conditionWait;
    Original<void (*)(std::condition_variable*, std::unique_lock<std::mutex>*, NanosecondTime)> conditionTimedWait;
    Original<void (*)(const std::chrono::nanoseconds*)> sleepFor;
    Original<int (*)(useconds_t)> sleepMicroseconds;
    Original<int (*)(const timespec*, timespec*)> sleepNanoseconds;
    Original<int (*)()> yield;
    Original<int (*)(const char*, int, ...)> fileOpen;
    Original<ssize_t (*)(int, void*, size_t)> fileRead;
    Original<ssize_t (*)(int, const void*, size_t)> fileWrite;
    Original<FILE* (*)(const char*, const char*)> fileOpenStream;
    Original<int (*)(const char*, struct stat*)> fileStat;
    Original<int (*)(int, struct stat*)> fileStatOpen;
    Original<int (*)(const char*, int)> fileAccess;
    Original<DIR* (*)(const char*)> folderOpen;
    Original<int (*)(const char*, struct statfs*)> volumeStat;

    // free(nullptr) does nothing, as on Windows (D222).
    void countedFree(void* block)
    {
        if (block == nullptr)
            return;
        note(diag::BlockingCall::heap);
        heapFree.call(block);
    }
    void* countedMalloc(size_t size) { note(diag::BlockingCall::heap); return heapMalloc.call(size); }
    void* countedCalloc(size_t count, size_t size) { note(diag::BlockingCall::heap); return heapCalloc.call(count, size); }
    void* countedRealloc(void* block, size_t size) { note(diag::BlockingCall::heap); return heapRealloc.call(block, size); }

    // libc++'s members take their object first, as these do on arm64.
    int countedMutexLock(pthread_mutex_t* m) { note(diag::BlockingCall::lock); return mutexLock.call(m); }
    void countedStdMutexLock(std::mutex* m) { note(diag::BlockingCall::lock); stdMutexLock.call(m); }
    void countedStdRecursiveMutexLock(std::recursive_mutex* m) { note(diag::BlockingCall::lock); stdRecursiveMutexLock.call(m); }
    void countedConditionWait(std::condition_variable* c, std::unique_lock<std::mutex>* l)
    {
        note(diag::BlockingCall::wait);
        conditionWait.call(c, l);
    }
    void countedConditionTimedWait(std::condition_variable* c, std::unique_lock<std::mutex>* l, NanosecondTime until)
    {
        note(diag::BlockingCall::wait);
        conditionTimedWait.call(c, l, until);
    }

    // JUCE's Thread::sleep is std::this_thread::sleep_for; its yield is sched_yield, which Windows counts as Sleep(0).
    void countedSleepFor(const std::chrono::nanoseconds* d) { note(diag::BlockingCall::sleep); sleepFor.call(d); }
    int countedSleepMicroseconds(useconds_t us) { note(diag::BlockingCall::sleep); return sleepMicroseconds.call(us); }
    int countedSleepNanoseconds(const timespec* t, timespec* left) { note(diag::BlockingCall::sleep); return sleepNanoseconds.call(t, left); }
    int countedYield() { note(diag::BlockingCall::sleep); return yield.call(); }

    // open is variadic: its mode comes only with O_CREAT, and is passed on as it came.
    int countedOpen(const char* path, int flags, ...)
    {
        note(diag::BlockingCall::file);
        int mode = 0;
        if ((flags & O_CREAT) != 0)
        {
            va_list rest;
            va_start(rest, flags);
            mode = va_arg(rest, int);
            va_end(rest);
        }
        return fileOpen.call(path, flags, mode);
    }
    ssize_t countedRead(int f, void* data, size_t size) { note(diag::BlockingCall::file); return fileRead.call(f, data, size); }
    ssize_t countedWrite(int f, const void* data, size_t size) { note(diag::BlockingCall::file); return fileWrite.call(f, data, size); }
    FILE* countedOpenStream(const char* path, const char* mode) { note(diag::BlockingCall::file); return fileOpenStream.call(path, mode); }
    int countedStat(const char* path, struct stat* s) { note(diag::BlockingCall::file); return fileStat.call(path, s); }
    int countedStatOpen(int f, struct stat* s) { note(diag::BlockingCall::file); return fileStatOpen.call(f, s); }
    int countedAccess(const char* path, int mode) { note(diag::BlockingCall::file); return fileAccess.call(path, mode); }
    DIR* countedOpenFolder(const char* path) { note(diag::BlockingCall::file); return folderOpen.call(path); }
    int countedVolumeStat(const char* path, struct statfs* s) { note(diag::BlockingCall::file); return volumeStat.call(path, s); }

    struct Hook
    {
        const char* name; // as the linker knows it, without its leading underscore
        void** original;
        void* counted;
    };

    template <typename Function>
    Hook hook(const char* name, Original<Function>& original, Function counted)
    {
        return { name, reinterpret_cast<void**>(&original.call), reinterpret_cast<void*>(counted) };
    }
}

const char* coolsynth::diag::firstBlockingCallers()
{
    static std::string text;
    text.clear();
    const int count = std::min(keptStacks, audioBlockingCalls.count.load());
    for (int i = 0; i < count; ++i)
    {
        text += std::string("\n  [") + blockingCallName(audioBlockingCalls.firstKinds[static_cast<std::size_t>(i)].load()) + "] ";
        for (int f = 1; f < keptFrames && stacks[i][f] != nullptr; ++f) // frame 0 is note itself
        {
            Dl_info info {};
            if (dladdr(stacks[i][f], &info) != 0 && info.dli_sname != nullptr)
            {
                int status = 0;
                char* plain = abi::__cxa_demangle(info.dli_sname, nullptr, nullptr, &status);
                text += status == 0 && plain != nullptr ? plain : info.dli_sname;
                std::free(plain);
            }
            else
                text += "?";
            text += " < ";
        }
    }
    return text.c_str();
}

bool coolsynth::diag::watchBlockingCalls()
{
    static const bool watching = []
    {
        Hook hooks[] {
            hook("malloc", heapMalloc, &countedMalloc),
            hook("calloc", heapCalloc, &countedCalloc),
            hook("realloc", heapRealloc, &countedRealloc),
            hook("free", heapFree, &countedFree),
            hook("pthread_mutex_lock", mutexLock, &countedMutexLock),
            hook("_ZNSt3__15mutex4lockEv", stdMutexLock, &countedStdMutexLock),
            hook("_ZNSt3__115recursive_mutex4lockEv", stdRecursiveMutexLock, &countedStdRecursiveMutexLock),
            hook("_ZNSt3__118condition_variable4waitERNS_11unique_lockINS_5mutexEEE", conditionWait, &countedConditionWait),
            hook("_ZNSt3__118condition_variable15__do_timed_waitERNS_11unique_lockINS_5mutexEEENS_6chrono10time_pointINS5_"
                 "12system_clockENS5_8durationIxNS_5ratioILl1ELl1000000000EEEEEEE", conditionTimedWait, &countedConditionTimedWait),
            hook("_ZNSt3__111this_thread9sleep_forERKNS_6chrono8durationIxNS_5ratioILl1ELl1000000000EEEEE", sleepFor, &countedSleepFor),
            hook("usleep", sleepMicroseconds, &countedSleepMicroseconds),
            hook("nanosleep", sleepNanoseconds, &countedSleepNanoseconds),
            hook("sched_yield", yield, &countedYield),
            hook("open", fileOpen, &countedOpen),
            hook("read", fileRead, &countedRead),
            hook("write", fileWrite, &countedWrite),
            hook("fopen", fileOpenStream, &countedOpenStream),
            hook("stat", fileStat, &countedStat),
            hook("fstat", fileStatOpen, &countedStatOpen),
            hook("access", fileAccess, &countedAccess),
            hook("opendir", folderOpen, &countedOpenFolder),
            hook("statfs", volumeStat, &countedVolumeStat),
        };

        // Each real function first, from the libraries, so a stand-in other threads reach while the rebinding runs never
        // calls a null pointer (fishhook writes its own copy only just before it points the slot elsewhere).
        // One a library does not have is left alone.
        rebinding rebindings[std::size(hooks)] {};
        std::size_t rebound = 0;
        for (const auto& h : hooks)
            if ((*h.original = dlsym(RTLD_DEFAULT, h.name)) != nullptr)
                rebindings[rebound++] = { h.name, h.counted, nullptr };
        std::atomic_thread_fence(std::memory_order_seq_cst);

        // This program's own image: the one holding this function.
        Dl_info self {};
        if (dladdr(reinterpret_cast<const void*>(&coolsynth::diag::watchBlockingCalls), &self) == 0)
            return false;
        for (uint32_t i = 0; i < _dyld_image_count(); ++i)
            if (_dyld_get_image_header(i) == self.dli_fbase)
            {
                rebind_symbols_image(const_cast<void*>(self.dli_fbase), _dyld_get_image_vmaddr_slide(i), rebindings, rebound);
                break;
            }

        // fishhook leaves a slot it could not make writable as it was, and says nothing: the program's own address of
        // pthread_mutex_lock comes from the same slot its calls go through, so it must now be the counting one.
        void* volatile seen = reinterpret_cast<void*>(&::pthread_mutex_lock);
        return seen == reinterpret_cast<void*>(&countedMutexLock);
    }();
    return watching;
}
#elif defined(__linux__) && defined(__x86_64__)
 #include <algorithm>
 #include <atomic>
 #include <cstdarg>
 #include <cstdint>
 #include <cstdio>
 #include <cstring>
 #include <cxxabi.h>
 #include <condition_variable>
 #include <dirent.h>
 #include <dlfcn.h>
 #include <elf.h>
 #include <execinfo.h>
 #include <fcntl.h>
 #include <iterator>
 #include <link.h>
 #include <mutex>
 #include <pthread.h>
 #include <sched.h>
 #include <string>
 #include <sys/mman.h>
 #include <sys/stat.h>
 #include <sys/statfs.h>
 #include <time.h>
 #include <unistd.h>

// Linux's watch (D408): the same calls, rebound in this program's own relocation slots, as the Mac's fishhook does
// (plthook does the same for ELF; the slots are walked here in a few lines). JUCE is compiled into the program, and
// libstdc++'s mutexes and sleeps are inline, so their pthread_mutex_lock and nanosleep are this program's own calls.
// Inside glibc and libstdc++ nothing is seen: libstdc++'s condition_variable::wait is rebound by its own name.
namespace
{
    namespace diag = coolsynth::diag;

    constexpr int keptStacks = 4, keptFrames = 12;
    void* stacks[keptStacks][keptFrames] {};

    void note(diag::BlockingCall kind) noexcept
    {
        const int index = diag::noteBlockingCall(kind);
        if (index >= 0 && index < keptStacks)
            backtrace(stacks[index], keptFrames);
    }

    template <typename Function>
    struct Original
    {
        Function call = nullptr;
    };

    Original<void* (*)(size_t)> heapMalloc;
    Original<void* (*)(size_t, size_t)> heapCalloc;
    Original<void* (*)(void*, size_t)> heapRealloc;
    Original<void (*)(void*)> heapFree;
    Original<int (*)(pthread_mutex_t*)> mutexLock;
    Original<int (*)(pthread_rwlock_t*)> readLock;
    Original<int (*)(pthread_rwlock_t*)> writeLock;
    Original<int (*)(pthread_cond_t*, pthread_mutex_t*)> conditionWait;
    Original<int (*)(pthread_cond_t*, pthread_mutex_t*, const timespec*)> conditionTimedWait;
    Original<int (*)(pthread_cond_t*, pthread_mutex_t*, clockid_t, const timespec*)> conditionClockWait;
    Original<void (*)(std::condition_variable*, std::unique_lock<std::mutex>*)> stdConditionWait;
    Original<int (*)(useconds_t)> sleepMicroseconds;
    Original<int (*)(const timespec*, timespec*)> sleepNanoseconds;
    Original<int (*)(clockid_t, int, const timespec*, timespec*)> sleepOnClock;
    Original<int (*)()> yield;
    Original<int (*)(const char*, int, ...)> fileOpen;
    Original<int (*)(const char*, int, ...)> fileOpen64;
    Original<ssize_t (*)(int, void*, size_t)> fileRead;
    Original<ssize_t (*)(int, const void*, size_t)> fileWrite;
    Original<FILE* (*)(const char*, const char*)> fileOpenStream;
    Original<FILE* (*)(const char*, const char*)> fileOpenStream64;
    Original<int (*)(const char*, struct stat*)> fileStat;
    Original<int (*)(const char*, struct stat64*)> fileStat64;
    Original<int (*)(int, struct stat*)> fileStatOpen;
    Original<int (*)(int, struct stat64*)> fileStatOpen64;
    Original<int (*)(const char*, int)> fileAccess;
    Original<DIR* (*)(const char*)> folderOpen;
    Original<int (*)(const char*, struct statfs*)> volumeStat;
    Original<int (*)(const char*, struct statfs64*)> volumeStat64;

    // free(nullptr) does nothing, as on Windows (D222).
    void countedFree(void* block)
    {
        if (block == nullptr)
            return;
        note(diag::BlockingCall::heap);
        heapFree.call(block);
    }
    void* countedMalloc(size_t size) { note(diag::BlockingCall::heap); return heapMalloc.call(size); }
    void* countedCalloc(size_t count, size_t size) { note(diag::BlockingCall::heap); return heapCalloc.call(count, size); }
    void* countedRealloc(void* block, size_t size) { note(diag::BlockingCall::heap); return heapRealloc.call(block, size); }

    int countedMutexLock(pthread_mutex_t* m) { note(diag::BlockingCall::lock); return mutexLock.call(m); }
    int countedReadLock(pthread_rwlock_t* l) { note(diag::BlockingCall::lock); return readLock.call(l); }
    int countedWriteLock(pthread_rwlock_t* l) { note(diag::BlockingCall::lock); return writeLock.call(l); }
    int countedConditionWait(pthread_cond_t* c, pthread_mutex_t* m) { note(diag::BlockingCall::wait); return conditionWait.call(c, m); }
    int countedConditionTimedWait(pthread_cond_t* c, pthread_mutex_t* m, const timespec* until)
    {
        note(diag::BlockingCall::wait);
        return conditionTimedWait.call(c, m, until);
    }
    int countedConditionClockWait(pthread_cond_t* c, pthread_mutex_t* m, clockid_t clock, const timespec* until)
    {
        note(diag::BlockingCall::wait);
        return conditionClockWait.call(c, m, clock, until);
    }
    void countedStdConditionWait(std::condition_variable* c, std::unique_lock<std::mutex>* l)
    {
        note(diag::BlockingCall::wait);
        stdConditionWait.call(c, l);
    }

    // JUCE's Thread::sleep is std::this_thread::sleep_for, which libstdc++ writes as nanosleep; its yield is sched_yield.
    int countedSleepMicroseconds(useconds_t us) { note(diag::BlockingCall::sleep); return sleepMicroseconds.call(us); }
    int countedSleepNanoseconds(const timespec* t, timespec* left) { note(diag::BlockingCall::sleep); return sleepNanoseconds.call(t, left); }
    int countedSleepOnClock(clockid_t clock, int flags, const timespec* t, timespec* left)
    {
        note(diag::BlockingCall::sleep);
        return sleepOnClock.call(clock, flags, t, left);
    }
    int countedYield() { note(diag::BlockingCall::sleep); return yield.call(); }

    // open is variadic: its mode comes only with O_CREAT (or O_TMPFILE), and is passed on as it came.
    int modeOf(int flags, va_list rest) { return (flags & (O_CREAT | O_TMPFILE)) != 0 ? va_arg(rest, int) : 0; }
    int countedOpen(const char* path, int flags, ...)
    {
        note(diag::BlockingCall::file);
        va_list rest;
        va_start(rest, flags);
        const int mode = modeOf(flags, rest);
        va_end(rest);
        return fileOpen.call(path, flags, mode);
    }
    int countedOpen64(const char* path, int flags, ...)
    {
        note(diag::BlockingCall::file);
        va_list rest;
        va_start(rest, flags);
        const int mode = modeOf(flags, rest);
        va_end(rest);
        return fileOpen64.call(path, flags, mode);
    }
    ssize_t countedRead(int f, void* data, size_t size) { note(diag::BlockingCall::file); return fileRead.call(f, data, size); }
    ssize_t countedWrite(int f, const void* data, size_t size) { note(diag::BlockingCall::file); return fileWrite.call(f, data, size); }
    FILE* countedOpenStream(const char* path, const char* mode) { note(diag::BlockingCall::file); return fileOpenStream.call(path, mode); }
    FILE* countedOpenStream64(const char* path, const char* mode) { note(diag::BlockingCall::file); return fileOpenStream64.call(path, mode); }
    int countedStat(const char* path, struct stat* s) { note(diag::BlockingCall::file); return fileStat.call(path, s); }
    int countedStat64(const char* path, struct stat64* s) { note(diag::BlockingCall::file); return fileStat64.call(path, s); }
    int countedStatOpen(int f, struct stat* s) { note(diag::BlockingCall::file); return fileStatOpen.call(f, s); }
    int countedStatOpen64(int f, struct stat64* s) { note(diag::BlockingCall::file); return fileStatOpen64.call(f, s); }
    int countedAccess(const char* path, int mode) { note(diag::BlockingCall::file); return fileAccess.call(path, mode); }
    DIR* countedOpenFolder(const char* path) { note(diag::BlockingCall::file); return folderOpen.call(path); }
    int countedVolumeStat(const char* path, struct statfs* s) { note(diag::BlockingCall::file); return volumeStat.call(path, s); }
    int countedVolumeStat64(const char* path, struct statfs64* s) { note(diag::BlockingCall::file); return volumeStat64.call(path, s); }

    struct Hook
    {
        const char* name;
        void** original;
        void* counted;
    };

    template <typename Function>
    Hook hook(const char* name, Original<Function>& original, Function counted)
    {
        return { name, reinterpret_cast<void**>(&original.call), reinterpret_cast<void*>(counted) };
    }

    /** Points this program's relocation slots (its PLT's and its GOT's) whose symbol is a hooked name at the stand-in.
        False when the program's own dynamic section cannot be read. */
    bool rebindOwnImage(const Hook* hooks, std::size_t count)
    {
        void* self = dlopen(nullptr, RTLD_NOW | RTLD_NOLOAD);
        link_map* map = nullptr;
        if (self == nullptr || dlinfo(self, RTLD_DI_LINKMAP, &map) != 0 || map == nullptr || map->l_ld == nullptr)
            return false;
        const auto base = static_cast<ElfW(Addr)>(map->l_addr);
        const auto at = [base](ElfW(Addr) p) { return p < base ? p + base : p; }; // glibc stores most of them relocated

        const ElfW(Sym)* symbols = nullptr;
        const char* names = nullptr;
        const ElfW(Rela)* plt = nullptr;
        const ElfW(Rela)* data = nullptr;
        std::size_t pltBytes = 0, dataBytes = 0;
        for (const ElfW(Dyn)* d = map->l_ld; d->d_tag != DT_NULL; ++d)
            switch (d->d_tag)
            {
                case DT_SYMTAB:   symbols = reinterpret_cast<const ElfW(Sym)*>(at(d->d_un.d_ptr)); break;
                case DT_STRTAB:   names = reinterpret_cast<const char*>(at(d->d_un.d_ptr)); break;
                case DT_JMPREL:   plt = reinterpret_cast<const ElfW(Rela)*>(at(d->d_un.d_ptr)); break;
                case DT_PLTRELSZ: pltBytes = d->d_un.d_val; break;
                case DT_RELA:     data = reinterpret_cast<const ElfW(Rela)*>(at(d->d_un.d_ptr)); break;
                case DT_RELASZ:   dataBytes = d->d_un.d_val; break;
                default: break;
            }
        if (symbols == nullptr || names == nullptr)
            return false;

        const auto page = static_cast<std::uintptr_t>(sysconf(_SC_PAGESIZE));
        const auto rebind = [&](const ElfW(Rela)* table, std::size_t bytes)
        {
            for (std::size_t i = 0; table != nullptr && i < bytes / sizeof(ElfW(Rela)); ++i)
            {
                const auto type = ELF64_R_TYPE(table[i].r_info);
                if (type != R_X86_64_JUMP_SLOT && type != R_X86_64_GLOB_DAT)
                    continue;
                const char* name = names + symbols[ELF64_R_SYM(table[i].r_info)].st_name;
                for (std::size_t h = 0; h < count; ++h)
                    if (*hooks[h].original != nullptr && std::strcmp(name, hooks[h].name) == 0)
                    {
                        // Full RELRO leaves the slots read-only after loading; the test program keeps them writable.
                        auto** slot = reinterpret_cast<void**>(base + table[i].r_offset);
                        const auto start = reinterpret_cast<std::uintptr_t>(slot) & ~(page - 1);
                        if (mprotect(reinterpret_cast<void*>(start), page, PROT_READ | PROT_WRITE) == 0)
                            __atomic_store_n(slot, hooks[h].counted, __ATOMIC_SEQ_CST);
                        break;
                    }
            }
        };
        rebind(plt, pltBytes);
        rebind(data, dataBytes);
        return true;
    }
}

const char* coolsynth::diag::firstBlockingCallers()
{
    static std::string text;
    text.clear();
    const int count = std::min(keptStacks, audioBlockingCalls.count.load());
    for (int i = 0; i < count; ++i)
    {
        text += std::string("\n  [") + blockingCallName(audioBlockingCalls.firstKinds[static_cast<std::size_t>(i)].load()) + "] ";
        for (int f = 1; f < keptFrames && stacks[i][f] != nullptr; ++f) // frame 0 is note itself
        {
            Dl_info info {};
            if (dladdr(stacks[i][f], &info) != 0 && info.dli_sname != nullptr)
            {
                int status = 0;
                char* plain = abi::__cxa_demangle(info.dli_sname, nullptr, nullptr, &status);
                text += status == 0 && plain != nullptr ? plain : info.dli_sname;
                std::free(plain);
            }
            else
                text += "?";
            text += " < ";
        }
    }
    return text.c_str();
}

bool coolsynth::diag::watchBlockingCalls()
{
    static const bool watching = []
    {
        // glibc's backtrace loads libgcc on its first call, which allocates: done once here, before the heap is watched,
        // so a stand-in's backtrace never calls back into itself.
        void* warm[2] {};
        backtrace(warm, 2);

        Hook hooks[] {
            hook("malloc", heapMalloc, &countedMalloc),
            hook("calloc", heapCalloc, &countedCalloc),
            hook("realloc", heapRealloc, &countedRealloc),
            hook("free", heapFree, &countedFree),
            hook("pthread_mutex_lock", mutexLock, &countedMutexLock),
            hook("pthread_rwlock_rdlock", readLock, &countedReadLock),
            hook("pthread_rwlock_wrlock", writeLock, &countedWriteLock),
            hook("pthread_cond_wait", conditionWait, &countedConditionWait),
            hook("pthread_cond_timedwait", conditionTimedWait, &countedConditionTimedWait),
            hook("pthread_cond_clockwait", conditionClockWait, &countedConditionClockWait),
            hook("_ZNSt18condition_variable4waitERSt11unique_lockISt5mutexE", stdConditionWait, &countedStdConditionWait),
            hook("usleep", sleepMicroseconds, &countedSleepMicroseconds),
            hook("nanosleep", sleepNanoseconds, &countedSleepNanoseconds),
            hook("clock_nanosleep", sleepOnClock, &countedSleepOnClock),
            hook("sched_yield", yield, &countedYield),
            hook("open", fileOpen, &countedOpen),
            hook("open64", fileOpen64, &countedOpen64),
            hook("read", fileRead, &countedRead),
            hook("write", fileWrite, &countedWrite),
            hook("fopen", fileOpenStream, &countedOpenStream),
            hook("fopen64", fileOpenStream64, &countedOpenStream64),
            hook("stat", fileStat, &countedStat),
            hook("stat64", fileStat64, &countedStat64),
            hook("fstat", fileStatOpen, &countedStatOpen),
            hook("fstat64", fileStatOpen64, &countedStatOpen64),
            hook("access", fileAccess, &countedAccess),
            hook("opendir", folderOpen, &countedOpenFolder),
            hook("statfs", volumeStat, &countedVolumeStat),
            hook("statfs64", volumeStat64, &countedVolumeStat64),
        };

        // Each real function first, from the libraries, so a stand-in other threads reach while the slots change never
        // calls a null pointer. One the libraries do not have is left alone.
        for (const auto& h : hooks)
            *h.original = dlsym(RTLD_DEFAULT, h.name);
        std::atomic_thread_fence(std::memory_order_seq_cst);

        if (! rebindOwnImage(hooks, std::size(hooks)))
            return false;

        // The program's own address of pthread_mutex_lock comes from the same slot its calls go through, so it must now
        // be the counting one.
        void* volatile seen = reinterpret_cast<void*>(&::pthread_mutex_lock);
        return seen == reinterpret_cast<void*>(&countedMutexLock);
    }();
    return watching;
}
#else
bool coolsynth::diag::watchBlockingCalls() { return false; }
const char* coolsynth::diag::firstBlockingCallers() { return ""; }
#endif
