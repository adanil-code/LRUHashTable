/*
* Apache LRU Hash Table
* Copyright 2026 Alexander Danileiko
*
* Licensed under the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
* You may obtain a copy of the License at:
*
*     http://www.apache.org/licenses/LICENSE-2.0
*
* This software is provided on an "AS IS" basis, WITHOUT WARRANTIES OR CONDITIONS
* OF ANY KIND, either express or implied.
*/

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <thread>
#include <mutex>
#include <vector>
#include <atomic>
#include <utility>
#include <type_traits>
#include <algorithm>

#if defined(__linux__)
#include <time.h>
#endif

// ----------------------------------------------------------------------------
// SAL Annotation Fallbacks for Cross-Platform Compilation
// ----------------------------------------------------------------------------
#ifndef _In_
#define _In_
#endif
#ifndef _Out_
#define _Out_
#endif
#ifndef _Inout_
#define _Inout_
#endif
#ifndef _In_opt_
#define _In_opt_
#endif
#ifndef _Out_opt_ 
#define _Out_opt_
#endif

// ----------------------------------------------------------------------------
// Cross-Platform NUMA & Memory Management Helpers
// ----------------------------------------------------------------------------
#if defined(_WIN32)
// Suppress legacy min/max macros from <windows.h> to prevent polluting caller TUs
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <unistd.h>
    // NOTE: On Linux, you must link with -lnuma (e.g., g++ ... -lnuma)
#include <numa.h>
#include <numaif.h>
#elif defined(__APPLE__) || defined(__unix__)
#include <unistd.h>
#else
#include <stdlib.h>
#endif

// ----------------------------------------------------------------------------
// Intrinsic Headers
// ----------------------------------------------------------------------------
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__GNUC__) || defined(__clang__)
#if defined(__i386__) || defined(__x86_64__)
#include <x86intrin.h> 
#endif
#endif

// ----------------------------------------------------------------------------
// Cache Line Constants
//
// We explicitly avoid std::hardware_destructive_interference_size due to ABI 
// instability warnings ([-Winterference-size]) across different compiler flags.
// 
// Apply 128-byte alignment strictly for Apple Silicon to prevent false sharing,
// while preserving optimal 64-byte density for x86_64 and standard Linux ARM64.
// ----------------------------------------------------------------------------
#if defined(__APPLE__) && defined(__aarch64__)
constexpr size_t CACHE_LINE_SIZE = 128;
#else        
constexpr size_t CACHE_LINE_SIZE = 64;
#endif

constexpr size_t CACHE_LINE_MASK = CACHE_LINE_SIZE - 1;

// ----------------------------------------------------------------------------
// Cross-Platform Hardware Pause Macro
// ----------------------------------------------------------------------------
// Why we pause:
// In a tight spin loop, a thread repeatedly polls a shared variable,
// consuming execution resources and potentially causing contention
// (especially on SMT/Hyper-Threaded cores).
//
// The CPU pause/yield instruction is a hint that the thread is in a
// spin-wait loop. It:
// - Inserts a short delay
// - Reduces power usage and contention
// - Improves performance of sibling threads on the same core
//
// It does NOT yield the thread's timeslice to the OS and does NOT act
// as a memory barrier.
// ----------------------------------------------------------------------------
#if defined(_MSC_VER)
#if defined(_M_ARM64)
#define CPU_PAUSE() __isb(_ARM64_BARRIER_SY)
#else
#define CPU_PAUSE() _mm_pause()
#endif
#elif defined(__GNUC__) || defined(__clang__)
#if defined(__i386__) || defined(__x86_64__)
#define CPU_PAUSE() __builtin_ia32_pause()
#elif defined(__aarch64__)
#define CPU_PAUSE() asm volatile("isb" ::: "memory")
#else
#define CPU_PAUSE() ((void)0)
#endif
#else
#define CPU_PAUSE() ((void)0)
#endif

#if defined(_WIN32)
inline void OsYield() noexcept
{
    SwitchToThread();
}
#elif defined(__linux__) || defined(__APPLE__)
#include <sched.h>
inline void OsYield() noexcept
{
    sched_yield();
}
#else
inline void OsYield() noexcept
{
    std::this_thread::yield();
}
#endif

// ============================================================================
// SPIN WAIT POLICIES
// These policies are injected at compile-time via C++ templates. 
// This guarantees zero runtime overhead (no virtual function calls or branch 
// prediction penalties) inside the critical nanosecond spin-loops.
// ============================================================================

// ----------------------------------------------------------------------------
// Adaptive Spin Policy
// ----------------------------------------------------------------------------
// Architecture:
// A hybrid spin policy combining pure user-space spinning with OS-assisted backoff.
//
// The thread initially spins using CPU pause instructions to efficiently handle
// short lock hold times without incurring scheduler overhead.
//
// If the spin limit is exceeded, the policy assumes that continued spinning is
// no longer productive (e.g., due to contention or possible lock-holder preemption),
// and temporarily yields or sleeps to allow other threads to make progress.
//
// On Linux, nanosleep is used instead of sched_yield(), which may not provide
// effective backoff under the CFS scheduler. This also helps reduce excessive
// spin-wait overhead in virtualized environments.
//
// Best For:
// General-purpose server workloads, thread pools, and virtualized environments
// where a balance between low-latency spinning and starvation avoidance is needed.
// ----------------------------------------------------------------------------
struct AdaptiveSpinPolicy
{
    // Calibrated for modern x86_64 (where PAUSE is ~44-140 cycles / ~15-45ns)
    // and ARM64 ISB latency: 512 pauses (~7-15 microseconds) absorbs brief
    // multi-thread contention bursts without premature OS yields, while yielding
    // ~8x sooner than 4000 pauses if a lock holder is preempted by the scheduler.
    static constexpr uint32_t PURE_SPIN_LIMIT = 512;

    static inline void SpinWait(_Inout_ uint64_t& SpinPhase) noexcept
    {
        if (SpinPhase < PURE_SPIN_LIMIT)
        {
            // FAST PATH: Pure hardware pause. 
            CPU_PAUSE();
            SpinPhase++;
        }
        else
        {
            // SLOW PATH: Lock is severely contented.
#if defined(__linux__)
            // Linux hypervisor mitigation:
            // sched_yield() is largely ignored by the Linux CFS scheduler. 
            // In a virtualized environment, this causes Pause Loop Exiting (PLE) VM-Exit storms.
            // We force a hard deschedule via nanosleep to guarantee the hypervisor 
            // switches to the preempted vCPU that holds the lock.
            struct timespec ts = { 0, 500 }; // Minimum sleep request (note: kernel timer_slack_ns may extend this)
            nanosleep(&ts, nullptr);
#else
            // Windows SwitchToThread() strictly relinquishes the time slice.
            OsYield();
#endif
            // Reset the phase to resume pure spinning when we wake up.
            SpinPhase = 0;
        }
    }
};

// ----------------------------------------------------------------------------
// Exponential Backoff Spin Policy
// ----------------------------------------------------------------------------
// Architecture:
// An adaptive spin policy using exponential backoff to reduce contention.
// Instead of polling at a constant rate, threads progressively increase
// the number of pause instructions between retries (1, 2, 4, ... up to a cap),
// reducing synchronized contention and cache-coherency traffic.
//
// This improves throughput under high contention by desynchronizing threads,
// at the cost of slightly increased tail latency.
//
// Fallback / Starvation Protection:
// Tracks the total number of pause instructions executed. Once a threshold
// is exceeded, the policy assumes continued spinning is unproductive and
// temporarily deschedules the thread (e.g., nanosleep on Linux). This helps
// avoid wasted CPU time and improves forward progress, particularly in
// oversubscribed or virtualized environments.
//
// Best For:
// High-contention workloads such as servers and concurrent data structures,
// where throughput is preferred over strict fairness.
// ----------------------------------------------------------------------------
struct ExponentialBackoffPolicy
{
    // Cap the maximum consecutive pauses to a much lower threshold. 
    // This prevents the thread from being "blind" to a lock release for too long.    
    static constexpr uint32_t MAX_BACKOFF_PAUSES = 8;

    // Track TOTAL PAUSES rather than total iterations. Matches the 512-pause
    // threshold of AdaptiveSpinPolicy (~7-15 microseconds on modern x86_64),
    // absorbing short contention bursts while yielding promptly under preemption.
    static constexpr uint32_t YIELD_THRESHOLD_PAUSES = 512;

    static inline void SpinWait(_Inout_ uint64_t& SpinState) noexcept
    {
        // Unpack state
        // High 32 bits: Total pauses executed so far.
        // Low 32 bits: Current pause batch size.
        uint32_t totalPauses   = static_cast<uint32_t>(SpinState >> 32);
        uint32_t currentPauses = static_cast<uint32_t>(SpinState & 0xFFFFFFFF);

        if (totalPauses == 0)
        {
            currentPauses = 1;
        }

        if (totalPauses < YIELD_THRESHOLD_PAUSES)
        {
            // HARDWARE BACKOFF: Execute the current batch
            for (uint32_t i = 0; i < currentPauses; ++i)
            {
                CPU_PAUSE();
            }

            // Update our total pause counter
            totalPauses += currentPauses;

            // EXPONENTIAL GROWTH: Double for the next iteration, up to the cap
            uint32_t nextPauses = currentPauses << 1;
            if (nextPauses > MAX_BACKOFF_PAUSES)
            {
                nextPauses = MAX_BACKOFF_PAUSES;
            }

            // REPACK STATE
            SpinState = (static_cast<uint64_t>(totalPauses) << 32) | nextPauses;
        }
        else
        {
            // SLOW PATH: Lock is severely contended. Yield to the OS scheduler.
#if defined(__linux__)
            // Consider switching to user futex
            struct timespec ts = { 0, 500 };
            nanosleep(&ts, nullptr);
#else
            OsYield();
#endif
            // Reset state upon waking up
            SpinState = 0;
        }
    }
};

// ------------------------------------------------------------------------
// SpinLock
// Ultra-low latency, exclusive Test-and-Test-and-Set (TTAS) spinlock.
//
// Architecture:
// Designed specifically for microscopic critical sections. It implements 
// the TTAS pattern—even on initial entry—to mitigate MESI protocol bus
// floods ("Cache Line Bouncing") on multi-socket / multi-core systems 
// while the lock is held.
// 
// Checking with a relaxed load before executing exchange() guarantees that
// arriving threads never steal ownership (RFO invalidation) of an already-held
// lock line away from the lock holder, keeping the line in Shared state in L1
// until unlock(). Note: While this drastically reduces continuous interconnect
// traffic, releasing the lock may still trigger a burst of Read-For-Ownership 
// requests from waiting threads.
// 
// The hardware back-off strategy (e.g., yielding to the OS vs. executing 
// CPU pause instructions) is decoupled via the TSpinPolicy template.
// ------------------------------------------------------------------------
template <typename TSpinPolicy>
class SpinLock
{
private:
    std::atomic<bool> m_IsLocked{ false };

public:
    inline void lock() noexcept
    {
        // FAST PATH (Strict TTAS): Check with a relaxed read before exchange()
        // so arriving threads never issue an RFO (LOCK XCHG) on an already-held
        // lock line and stall the current lock holder's upcoming unlock().
        if (!m_IsLocked.load(std::memory_order_relaxed) &&
            !m_IsLocked.exchange(true, std::memory_order_acquire)) [[likely]]
        {
            return;
        }

        // SLOW PATH: Contended lock acquisition
        uint64_t spinPhase = 0;

        while (true)
        {
            // Spin on relaxed read (L1 cache, Shared state)
            while (m_IsLocked.load(std::memory_order_relaxed))
            {
                TSpinPolicy::SpinWait(spinPhase);
            }

            // exchange() is extremely fast on x86/ARM for bools
            if (!m_IsLocked.exchange(true, std::memory_order_acquire)) [[likely]]
            {
                return;
            }

            // Lost the acquisition race to another waking thread: advance the
            // backoff policy so exponential backoff and yield limits engage
            // even under rapid lock handoff collisions.
            TSpinPolicy::SpinWait(spinPhase);
        }
    }

    inline void unlock() noexcept
    {
        m_IsLocked.store(false, std::memory_order_release);
    }
};

// ----------------------------------------------------------------------------
// Default NUMA Allocator Policy
// Serves as the default memory provider for the LruHashTable. 
// Can be replaced by any class implementing this static interface.
// ----------------------------------------------------------------------------
struct DefaultNumaAllocator
{
private:
#if defined(__linux__)
    // Cache NUMA availability once in a thread-safe static variable.
    // In libnuma, numa_available() is not cached internally and executes a 
    // raw get_mempolicy() syscall on every invocation. Caching this avoids 
    // thousands of redundant syscalls during shard initialization/cleanup, 
    // verifies that libnuma's constructor has initialized numa_all_nodes_ptr,
    // and guarantees Allocate() and Free() never disagree if process privileges 
    // or seccomp filters change after initialization.
    static inline bool IsNumaAvailable() noexcept
    {
        static const bool isAvailable = (numa_available() >= 0) &&
                                        (numa_all_nodes_ptr != nullptr);
        return isAvailable;
    }
#endif

public:
    // Returns a const reference to avoid all heap allocations and copies
    static const std::vector<uint32_t>& GetValidNodes() noexcept
    {
        // Use static variable to be initialized exactly ONCE in a thread-safe manner
        static const std::vector<uint32_t> validNodes = []() noexcept -> std::vector<uint32_t>
            {
                std::vector<uint32_t> nodes;

                try
                {
#if defined(_WIN32)
                    ULONG highestNode = 0;
                    if (GetNumaHighestNodeNumber(&highestNode))
                    {
                        const ULONG maxNode = (highestNode < 0xFFFFUL) ? highestNode : 0xFFFFUL;
                        for (ULONG i = 0; i <= maxNode; ++i)
                        {
                            ULONGLONG availableMemory = 0;
                            if (GetNumaAvailableMemoryNodeEx(static_cast<USHORT>(i), &availableMemory) &&
                                availableMemory > 0)
                            {
                                nodes.push_back(static_cast<uint32_t>(i));
                            }
                        }
                    }
#elif defined(__linux__)
                    if (IsNumaAvailable())
                    {
                        int highestNode = numa_max_node();
                        for (int i = 0; i <= highestNode; ++i)
                        {
                            if (numa_bitmask_isbitset(numa_all_nodes_ptr, static_cast<unsigned int>(i)))
                            {
                                nodes.push_back(static_cast<uint32_t>(i));
                            }
                        }
                    }
#endif
                    // Absolute fallback
                    if (nodes.empty())
                    {
                        nodes.push_back(0);
                    }

                    // Shrink to fit to minimize memory footprint of the cached vector.
                    // If shrink_to_fit() throws std::bad_alloc under memory pressure,
                    // the catch block below preserves all nodes already discovered in 'nodes'.
                    nodes.shrink_to_fit();
                    return nodes;
                }
                catch (const std::bad_alloc&)
                {
                    // If 'nodes' already captured at least one valid node before a subsequent
                    // vector growth or shrink_to_fit() failed, return the already-populated 
                    // vector without performing any further heap allocations.
                    if (!nodes.empty())
                    {
                        return nodes;
                    }

                    // Absolute fallback if the very first vector heap allocation fails.
                    // We return a vector with just Node 0 constructed directly in the return 
                    // slot via copy elision to avoid a duplicate static copy allocation.
                    // Note: Returning {0} technically requires a small allocation, 
                    // but if the system cannot fulfill a 4-byte allocation at this 
                    // stage, process termination due to out of memory is imminent anyway.
                    return std::vector<uint32_t>{ 0 };
                }
            }();

        return validNodes;
    }

    static inline void* Allocate(_In_ size_t   size,
                                 _In_ uint32_t node) noexcept
    {
        if (size == 0) [[unlikely]]
        {
            return nullptr;
        }

#if defined(_WIN32)
        void* ptr = VirtualAllocExNuma(GetCurrentProcess(),
                                       NULL,
                                       size,
                                       MEM_RESERVE | MEM_COMMIT,
                                       PAGE_READWRITE,
                                       node);
        if (!ptr)
        {
            // Fallback to standard VirtualAlloc
            ptr = VirtualAlloc(NULL,
                               size,
                               MEM_RESERVE | MEM_COMMIT,
                               PAGE_READWRITE);
        }

        return ptr;
#elif defined(__linux__)
        if (IsNumaAvailable())
        {
            void* ptr = numa_alloc_onnode(size, static_cast<int>(node));
            if (!ptr)
            {
                // Fallback to local NUMA node allocation if target node allocation fails.
                // Note: libnuma uses lazy mmap() + mbind(), so physical page allocation 
                // occurs when the caller faults the pages in.
                ptr = numa_alloc_local(size);
            }

            return ptr;
        }

        // If NUMA is completely unavailable, use standard aligned allocation
        return ::operator new[](size, std::align_val_t{ CACHE_LINE_SIZE }, std::nothrow);
#else
        // macOS / Unsupported platforms
        (void)node;
        return ::operator new[](size, std::align_val_t{ CACHE_LINE_SIZE }, std::nothrow);
#endif
    }

    static inline void Free(_In_ void*  ptr,
                            _In_ size_t size) noexcept
    {
        if (!ptr || size == 0) [[unlikely]]
        {
            return;
        }

#if defined(_WIN32)
        (void)size;

        // Size must be 0 when using MEM_RELEASE
        VirtualFree(ptr, 0, MEM_RELEASE);
#elif defined(__linux__)
        if (IsNumaAvailable())
        {
            // Since we only used numa_alloc_* in the Allocate block, 
            // and IsNumaAvailable() is cached for the lifetime of the process,
            // this is 100% safe.
            numa_free(ptr, size);
        }
        else
        {
            ::operator delete[](ptr, std::align_val_t{ CACHE_LINE_SIZE });
        }
#else
        (void)size;
        ::operator delete[](ptr, std::align_val_t{ CACHE_LINE_SIZE });
#endif
    }
};

// ----------------------------------------------------------------------------
// Cross-Platform Hardware Prefetch Macro (x86/x64 & ARM64)
// Automatically translates to PREFETCHT0 on Intel/AMD and PRFM on ARM.
// ----------------------------------------------------------------------------
#if defined(_MSC_VER)
#if defined(_M_ARM64)
#include <intrin.h>
#define CACHE_PREFETCH(ptr) __prefetch(ptr)
#else
#include <xmmintrin.h>
#define CACHE_PREFETCH(ptr) _mm_prefetch(reinterpret_cast<const char*>(ptr), _MM_HINT_T0)
#endif
#elif defined(__GNUC__) || defined(__clang__)
    // Universal builtin for Linux (GCC) and macOS (Apple Clang)
#define CACHE_PREFETCH(ptr) __builtin_prefetch(ptr, 0, 3)
#else
#define CACHE_PREFETCH(ptr) ((void)0)
#endif

// ----------------------------------------------------------------------------
// Collision Resolution Policy
// ----------------------------------------------------------------------------
enum class AddAction
{
    KeepIfExists,    // Default: Get-Or-Add (addresses TOCTOU races)
    ReplaceIfExists  // Upsert (Explicit overwrite)
};

// ----------------------------------------------------------------------------
// High-Performance Array-Backed LRU Hash Table
//
// Architecture:
// - Sharded Partitioning: The table is divided into multiple independent shards 
//   based on logical processor count to minimize global lock contention.
// 
// - Flat Arrays (Per-NUMA-Node Mega-Blocks): Nodes and Buckets are pre-allocated
//   in one contiguous Mega-Block per active NUMA node and sliced per shard.
//   This eliminates VMA/VAD explosion and OS page-rounding waste while enabling
//   Transparent Huge Pages. Linked lists (LRU and Hash Collision chains) utilize
//   32-bit array indices instead of 64-bit pointers. This halves the per-node 
//   memory footprint, drastically reduces heap/pool fragmentation, and 
//   maximizes L1/L2/TLB cache locality.
// 
// - Reference Counting: TValue MUST be a pointer to an object implementing 
//   AddRef() and Release().
// 
// - Out-of-Lock Destruction: To prevent deadlocks, objects are always released 
//   and destructed after the shard lock has been completely dropped.
// 
// - Yielding Trim: Background eviction gracefully drops the lock after every 
//   single object release to maintain foreground I/O responsiveness.
// 
// - Lazy LRU Promotion: Uses a Generation counter to probabilistically age 
//   items, skipping redundant LRU pointer mutations and cache-line dirtying 
//   for recently promoted "hot" cache hits.
// 
// - Watermark Eviction: Trim uses ActiveCount to bypass healthy shards in O(1).
// 
// - NUMA Awareness: Shard memory is explicitly bound to specific NUMA nodes 
//   to evenly distribute memory controller load and maximize bus bandwidth.
// 
// Requirement:
// - TValue must implement thread-safe noexcept AddRef()/Release() semantics
//   (e.g., atomic reference counting).
// - TKey copy construction, destruction, equality comparison, and
//   THasher::ComputeHash() must be noexcept.
// ----------------------------------------------------------------------------
template <typename TKey,
          typename TValue,
          typename THasher,
          typename TAllocator      = DefaultNumaAllocator,
          typename TSpinWaitPolicy = AdaptiveSpinPolicy>
class LruHashTable
{
    // Enforce that TKey copy construction and destruction are strictly noexcept
    static_assert(std::is_nothrow_copy_constructible<TKey>::value,
        "TKey must be completely noexcept copy constructible to prevent node leaks during Add()");

    static_assert(std::is_nothrow_destructible<TKey>::value,
        "TKey must be completely noexcept destructible to prevent node leaks during Add()");

    // Enforce that hashing and key equality are strictly noexcept to prevent
    // reserved-node leaks in Add() and unexpected std::terminate() in Lookup()
    static_assert(noexcept(THasher::ComputeHash(std::declval<const TKey&>())),
        "THasher::ComputeHash() MUST be declared noexcept to guarantee exception safety in Lookup(), Add(), and Remove()");

    static_assert(noexcept(std::declval<const TKey&>() == std::declval<const TKey&>()),
        "TKey::operator== MUST be declared noexcept to prevent node leaks during Add() and termination in Lookup()");

    // Enforce that AddRef is strictly noexcept
    static_assert(noexcept(std::declval<TValue*>()->AddRef()),
        "TValue::AddRef() MUST be declared noexcept to prevent state corruption during cache overwrites");

    // Enforce that Release is strictly noexcept
    static_assert(noexcept(std::declval<TValue*>()->Release()),
        "TValue::Release() MUST be declared noexcept to prevent permanent capacity leaks during node eviction");

    // Enforce that TAllocator::Free is strictly noexcept for Cleanup() safety
    static_assert(noexcept(TAllocator::Free(std::declval<void*>(), std::declval<size_t>())),
        "TAllocator::Free() MUST be declared noexcept to prevent termination during Cleanup()");

private:
    // ------------------------------------------------------------------------
    // LruNodeLayout (Compile-Time Size/Alignment Probe)
    // Mirrors the exact member types and order of LruNode without over-alignment
    // so NODE_ALIGN can be computed at compile time:
    // - Nodes <= 64 bytes (and alignof(TKey) <= 64) align to 64 bytes to prevent
    //   split cache-line loads on x86_64 while packing 2 nodes per 128-byte line
    //   on Apple Silicon.
    // - Larger or over-aligned nodes fall back to natural alignment to avoid
    //   wasting padding on multi-line nodes.
    // ------------------------------------------------------------------------
    struct LruNodeLayout
    {
        uint64_t                Hash;                     // Cached key hash
        uint32_t                HashNext;                 // Hash chain or free-list next index
        uint32_t                LruPrev;                  // Previous (more recent) LRU index
        alignas(TKey) std::byte KeyStorage[sizeof(TKey)]; // Raw aligned storage for TKey
        TValue*                 Value;                    // Intrusive ref-counted value pointer
        uint64_t                LastPromoted;             // Generation stamp at last MRU promotion
        uint32_t                LruNext;                  // Next (less recent) LRU index
    };

    static constexpr size_t NODE_ALIGN =
        (sizeof(LruNodeLayout) <= 64 && alignof(TKey) <= 64) ? 64 : alignof(LruNodeLayout);

public:
    static constexpr uint32_t INVALID_INDEX = 0xFFFFFFFF;

    // ------------------------------------------------------------------------
    // Intrusive Hash/LRU Node
    // Contains both the collision chain pointers and the doubly-linked 
    // LRU list pointers using 32-bit array indices inside the Mega-Block.
    //
    // TKey is stored in raw aligned byte storage and accessed via std::launder
    // so LruNode remains trivially constructible/destructible and strictly
    // compliant with C++20 object-lifetime rules across repeated in-place
    // key destruction and placement-new reconstruction (even for TKey types
    // containing const or reference members).
    // ------------------------------------------------------------------------
    struct alignas(NODE_ALIGN) LruNode
    {
        // --------------------------------------------------------------------
        // 1. HOT PATH: Hash Traversal
        // Grouped exactly at Offset 0. The CPU fetches these together in one 
        // read. If the hash fails, it immediately uses HashNext to jump.
        // --------------------------------------------------------------------
        uint64_t Hash;         // Cached hash to avoid re-computation
        uint32_t HashNext;     // Index-based hash collision chain
        uint32_t LruPrev;      // Pulled up to eliminate the 4-byte padding hole

        // --------------------------------------------------------------------
        // 2. MATCH PATH: Key Verification
        // Kept as high as possible so it remains in the same dynamic cache 
        // line as the hash variables above.
        // --------------------------------------------------------------------
        alignas(TKey) std::byte KeyStorage[sizeof(TKey)]; // Raw aligned storage for TKey (Starts at 16-byte boundary for alignof(TKey) <= 16)

        // --------------------------------------------------------------------
        // 3. COLDER PATH: Payload & Eviction Meta
        // Accessed only upon a definitive hash/key match or during eviction.
        // --------------------------------------------------------------------
        TValue* Value;         // Raw pointer to intrusive ref-counted object. 
                               // Design decision: Raw pointer is used instead of 
                               // std::shared_ptr to minimize footprint and improve 
                               // cache locality.
        uint64_t LastPromoted; // Tracks the "age" relative to Shard::Generation
        uint32_t LruNext;      // Index-based linked list (Less Recently Used)

        [[nodiscard]] inline TKey& GetKey() noexcept
        {
            return *std::launder(reinterpret_cast<TKey*>(KeyStorage));
        }

        [[nodiscard]] inline const TKey& GetKey() const noexcept
        {
            return *std::launder(reinterpret_cast<const TKey*>(KeyStorage));
        }
    };

    // ------------------------------------------------------------------------
    // Cache Shard
    // Aligned to dynamic cache line size to prevent false sharing across CPU 
    // cache lines. If two shards share a CPU cache line, a lock acquisition 
    // on Shard A would inadvertently invalidate the cache line for a CPU 
    // accessing Shard B. Each shard independently manages its own capacity, 
    // locks, and LRU queue.
    // ------------------------------------------------------------------------    
    struct alignas(CACHE_LINE_SIZE) Shard
    {
        // CACHE LINE 0: The Lock. 
        // Spinning threads will blast this line, but it won't interfere 
        // with the lock-holder's data access.
        alignas(CACHE_LINE_SIZE) SpinLock<TSpinWaitPolicy> Lock;    // Lock for synchronizing shard access

        // Cache Line 1: Read-Heavy Hash Data
        // Exclusively owned by the thread that successfully acquires the lock
        alignas(CACHE_LINE_SIZE) LruNode* Nodes;                    // Flat array segment of pre-allocated nodes
        uint32_t*                         Buckets;                  // Array segment of hash bucket heads

        void*                             RawMemoryBlock;           // Base pointer for allocator deallocation (owned by first shard per NUMA node)
        size_t                            AllocationSize;           // Exact size allocated on the node (non-zero only on node-owner shard)

        uint32_t                          BucketMask;               // Bitwise mask used to route a hash to a specific bucket index efficiently
        uint32_t                          Capacity;                 // Maximum number of active LruNodes this specific shard can hold
        void*                             RawShardsBlock;           // Stored in Shard[0] padding to preserve 16-byte LruHashTable footprint

        // CACHE LINE 2: Write-Heavy LRU State
        // Mutated on every Add/Overwrite MRU promotion
        alignas(CACHE_LINE_SIZE) uint32_t LruHead;                  // MRU pointer
        uint32_t                          LruTail;                  // LRU (Eviction Target)
        uint32_t                          FreeHead;                 // Unused node stack

        uint64_t                          Generation;               // Incremented on every MRU push
        uint64_t                          ThresholdAge;             // Precomputed promotion age limit

        // CACHE LINE 3: Active Count & Telemetry/Maintenance Atomics
        // Mutated independently, lock-free statistical reads.
        // TrimCursor is stored in Shard[0]'s unused padding here to keep
        // LruHashTable at 16 bytes and avoid false sharing with m_Shards/m_ShardCount.
        alignas(CACHE_LINE_SIZE) std::atomic<uint32_t> ActiveCount{ 0 }; // Tracks live items to enable O(1) capacity checks
        std::atomic<uint32_t>                          TrimCursor{ 0 };  // Rotating shard cursor used by bounded Trim() on Shard[0]
    };

private:
    Shard*   m_Shards;              // Dynamically allocated array representing the sharded cache architecture
    uint32_t m_ShardCount;          // Total number of initialized shards. Guaranteed to be a power of 2
    uint32_t m_PromotionThreshold;  // Percentage threshold (0-100) determining how aggressively nodes are promoted to MRU

    // ----------------------------------------------------------------------------
    // GetSystemLogicalCoreCount
    // Truly portable hardware concurrency resolution
    // ----------------------------------------------------------------------------
    inline uint32_t GetSystemLogicalCoreCount() noexcept
    {
#if defined(_WIN32)
        // Windows: Use the >64 core aware API
        uint32_t ulCount = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
        if (ulCount > 0)
        {
            return ulCount;
        }
#elif defined(__linux__) || defined(__APPLE__) || defined(__unix__)
        // POSIX (Linux, macOS, FreeBSD): Query the online processor count
        long lCount = sysconf(_SC_NPROCESSORS_ONLN);
        if (lCount > 0)
        {
            return static_cast<uint32_t>(std::min<long>(lCount, UINT32_MAX));
        }
#endif

        // Absolute Fallback Path
        // If the OS APIs fail or we are on an unknown platform, try the standard 
        // library. If the standard library returns 0, assume 1 core to prevent 
        // divide-by-zero crashes in sizing algorithms.
        uint32_t ulFallback = std::thread::hardware_concurrency();
        return (ulFallback > 0) ? ulFallback : 1;
    }

    // ------------------------------------------------------------------------
    // MixHash (128-bit Multiply-and-Fold / wyhash-style MUM mixer)
    // Applies a single-step 128-bit multiplication and fold to the input hash:
    // computes a 64x64 -> 128-bit product against a 64-bit prime constant
    // (0x8bb84b93962eacc9ULL) and XOR-folds the upper and lower 64-bit halves.
    //
    // Replaces the previous version's sequential SplitMix64 shift-multiply-shift 
    // chain with native 128-bit multiplier instructions (_umul128 on x64, 
    // __umulh on ARM64, or unsigned __int128 on GCC/Clang), collapsing the 
    // dependency pipeline down to 2-3 instructions.
    //
    // Forces high-order entropy thoroughly across all bits—especially the lower
    // bits critical for power-of-2 bucket and shard indexing—preventing linear 
    // probing clustering on sequential IDs or weak keys while shaving ~3-4 CPU 
    // cycles and cutting worst-case tail latency.
    // ------------------------------------------------------------------------
    [[nodiscard]] inline constexpr uint64_t MixHash(uint64_t hash) noexcept
    {
        constexpr uint64_t kPrime = 0x8bb84b93962eacc9ULL;

    #if defined(__SIZEOF_INT128__) 
        // GCC/Clang: Natively handles 128-bit math effortlessly at both compile-time and runtime.
        unsigned __int128 p = static_cast<unsigned __int128>(hash) * kPrime;
        return static_cast<uint64_t>(p) ^ static_cast<uint64_t>(p >> 64);
    #else
        // MSVC Compiler
        if (std::is_constant_evaluated()) 
        {
            // Compile-time: Use 64-bit arithmetic to avoid MSVC's lack of constexpr support for 128-bit math.
            uint32_t al = static_cast<uint32_t>(hash);
            uint32_t ah = static_cast<uint32_t>(hash >> 32);
            uint32_t bl = static_cast<uint32_t>(kPrime);
            uint32_t bh = static_cast<uint32_t>(kPrime >> 32);

            uint64_t ll = static_cast<uint64_t>(al) * bl;
            uint64_t hl = static_cast<uint64_t>(ah) * bl;
            uint64_t lh = static_cast<uint64_t>(al) * bh;
            uint64_t hh = static_cast<uint64_t>(ah) * bh;

            // Mask hl and lh to their low 32 bits before summing cross so their
            // upper halves are not double-counted in upper and cross cannot overflow.
            uint64_t cross = (ll >> 32) + static_cast<uint32_t>(hl) + static_cast<uint32_t>(lh);
            uint64_t upper = (hl >> 32) + (lh >> 32) + (cross >> 32) + hh;
            uint64_t lower = (cross << 32) | static_cast<uint32_t>(ll);

            return lower ^ upper;
        } 
        else 
        {
            // Runtime: Use compiler intrinsics for optimal performance on supported architectures.
            #if defined(_M_X64) || defined(_M_AMD64)
                uint64_t high;
                uint64_t low = _umul128(hash, kPrime, &high);
                return low ^ high;
            #elif defined(_M_ARM64)
                uint64_t high = __umulh(hash, kPrime);
                uint64_t low = hash * kPrime;
                return low ^ high;
            #else
                // x86/x86-32 fallback: Use 32-bit multiplication to emulate 64-bit multiplication.
                uint32_t al = static_cast<uint32_t>(hash);
                uint32_t ah = static_cast<uint32_t>(hash >> 32);
                uint32_t bl = static_cast<uint32_t>(kPrime);
                uint32_t bh = static_cast<uint32_t>(kPrime >> 32);

                uint64_t ll = __emulu(al, bl);
                uint64_t hl = __emulu(ah, bl);
                uint64_t lh = __emulu(al, bh);
                uint64_t hh = __emulu(ah, bh);

                uint64_t cross = (ll >> 32) + static_cast<uint32_t>(hl) + static_cast<uint32_t>(lh);
                uint64_t upper = (hl >> 32) + (lh >> 32) + (cross >> 32) + hh;
                uint64_t lower = (cross << 32) | static_cast<uint32_t>(ll);

                return lower ^ upper;
            #endif
        }
    #endif
    }

    // ------------------------------------------------------------------------
    // UnlinkLru (Internal)
    // Severs a node from the doubly-linked LRU list using 32-bit indices.
    // Caller must hold the shard lock exclusively.
    // ------------------------------------------------------------------------
    inline void UnlinkLru(_In_ Shard*   ShardPtr,
                          _In_ uint32_t Index) noexcept
    {
        uint32_t prev = ShardPtr->Nodes[Index].LruPrev;
        uint32_t next = ShardPtr->Nodes[Index].LruNext;

        if (prev != INVALID_INDEX)
        {
            ShardPtr->Nodes[prev].LruNext = next;
        }
        else
        {
            ShardPtr->LruHead = next;
        }

        if (next != INVALID_INDEX)
        {
            ShardPtr->Nodes[next].LruPrev = prev;
        }
        else
        {
            ShardPtr->LruTail = prev;
        }
    }

    // ------------------------------------------------------------------------
    // PushMru (Internal)
    // Inserts a node at the absolute front (Head) of the LRU list, marking 
    // it as the Most Recently Used item, and updates its Generation stamp.
    // Caller must hold the shard lock exclusively.
    // ------------------------------------------------------------------------
    inline void PushMru(_In_ Shard*   ShardPtr,
                        _In_ uint32_t Index) noexcept
    {
        ShardPtr->Generation++;
        ShardPtr->Nodes[Index].LastPromoted = ShardPtr->Generation;

        ShardPtr->Nodes[Index].LruPrev = INVALID_INDEX;
        ShardPtr->Nodes[Index].LruNext = ShardPtr->LruHead;

        if (ShardPtr->LruHead != INVALID_INDEX)
        {
            ShardPtr->Nodes[ShardPtr->LruHead].LruPrev = Index;
        }

        ShardPtr->LruHead = Index;

        // If the list was empty, this node is both the Head and the Tail
        if (ShardPtr->LruTail == INVALID_INDEX)
        {
            ShardPtr->LruTail = Index;
        }
    }

    // ------------------------------------------------------------------------
    // RemoveFromHashChain (Internal)
    // Removes a node from the singly-linked hash collision chain.
    // Caller must hold the shard lock exclusively.
    // ------------------------------------------------------------------------
    void RemoveFromHashChain(_In_ Shard*   ShardPtr,
                             _In_ uint32_t Index) noexcept
    {
        uint32_t bucketIdx = static_cast<uint32_t>(ShardPtr->Nodes[Index].Hash & ShardPtr->BucketMask);

        uint32_t curr = ShardPtr->Buckets[bucketIdx];
        uint32_t prev = INVALID_INDEX;

        while (curr != INVALID_INDEX)
        {
            if (curr == Index) [[likely]]
            {
                if (prev == INVALID_INDEX)
                {
                    ShardPtr->Buckets[bucketIdx] = ShardPtr->Nodes[curr].HashNext;
                }
                else
                {
                    ShardPtr->Nodes[prev].HashNext = ShardPtr->Nodes[curr].HashNext;
                }

                break;
            }

            prev = curr;
            curr = ShardPtr->Nodes[curr].HashNext;
        }
    }

public:
    LruHashTable() noexcept : m_Shards(nullptr),
                              m_ShardCount(0),
                              m_PromotionThreshold(0)
    {}

    // Disable copying to prevent shallow-pointer double-free bugs
    LruHashTable(const LruHashTable&)            = delete;
    LruHashTable& operator=(const LruHashTable&) = delete;

    // Enable safe move semantics
    LruHashTable(LruHashTable&& Other) noexcept : m_Shards(Other.m_Shards),
                                                  m_ShardCount(Other.m_ShardCount),
                                                  m_PromotionThreshold(Other.m_PromotionThreshold)
    {
        Other.m_Shards             = nullptr;
        Other.m_ShardCount         = 0;
        Other.m_PromotionThreshold = 0;
    }

    LruHashTable& operator=(LruHashTable&& Other) noexcept
    {
        if (this != &Other)
        {
            Cleanup();

            m_Shards             = Other.m_Shards;
            m_ShardCount         = Other.m_ShardCount;
            m_PromotionThreshold = Other.m_PromotionThreshold;

            Other.m_Shards             = nullptr;
            Other.m_ShardCount         = 0;
            Other.m_PromotionThreshold = 0;
        }
        return *this;
    }

    ~LruHashTable() noexcept
    {
        Cleanup();
    }

    // ------------------------------------------------------------------------
    // Initialize
    // Calculates power-of-2 shard counts based on logical processors to 
    // prevent lock contention. Allocates one contiguous Mega-Block per active
    // NUMA node via the custom allocator (eliminating VMA/VAD explosion and
    // page-rounding waste while preserving high shard dispersion), slices
    // aligned bucket/node segments per shard, and initializes the free lists.
    // Ensures absolute alignment for both CACHE_LINE_SIZE and alignof(LruNode),
    // and precomputes promotion thresholds.
    // ------------------------------------------------------------------------
    [[nodiscard]]
    bool Initialize(_In_ const size_t TotalEntries,
                    _In_ uint32_t     PromotionThreshold = 0) noexcept
    {
        Cleanup();

        // Prevent arithmetic overflow on massive capacity requests
        if (TotalEntries > (SIZE_MAX / sizeof(LruNode)))
        {
            return false;
        }

        // Clamp threshold to a valid 0-100 percentage range
        if (PromotionThreshold > 100)
        {
            PromotionThreshold = 100;
        }

        m_PromotionThreshold = PromotionThreshold;

        uint32_t numProcs = GetSystemLogicalCoreCount();
        if (numProcs == 0) [[unlikely]]
        {
            numProcs = 4;
        }

        // Aggressive dispersion for massive core counts and skewed/Zipfian traffic.
        // Because all shards on a NUMA node share a single contiguous Mega-Block,
        // high shard counts incur zero extra OS VMAs/VADs or page-rounding waste.
        constexpr uint32_t MAX_SHARDS = 4096;
        uint32_t targetShards = (numProcs > (MAX_SHARDS / 32)) ? MAX_SHARDS : (numProcs * 32);

        // To prevent premature evictions due to imperfect hash distribution 
        // (hash clustering), a shard needs enough capacity to absorb variance.
        // 64 items is the minimum safe floor to absorb statistical clustering.
        constexpr uint32_t minItemsPerShard = 64;

        // Calculate the maximum number of shards we can support
        size_t   rawMaxShards         = TotalEntries / minItemsPerShard;
        uint32_t maxShardsForCapacity = (rawMaxShards > MAX_SHARDS) ? MAX_SHARDS : static_cast<uint32_t>(rawMaxShards);

        // Absolute fallback for tiny tables (e.g., TotalEntries < 64)
        // This forces tiny tables into a single shard, completely preventing 
        // hash-clustering evictions and allowing tests to pass
        if (maxShardsForCapacity == 0)
        {
            maxShardsForCapacity = 1;
        }

        // Clamp our hardware target to our capacity reality
        if (targetShards > maxShardsForCapacity)
        {
            targetShards = maxShardsForCapacity;
        }

        m_ShardCount = 1;

        // We round DOWN to the nearest power of 2 here (targetShards <= MAX_SHARDS)
        while ((m_ShardCount << 1) <= targetShards)
        {
            m_ShardCount <<= 1;
        }

        // Any exception thrown by TAllocator (including GetValidNodes() or Allocate(),
        // e.g., std::bad_alloc) will be caught, memory will be cleanly rolled back,
        // and the function will return false without crashing the process.
        try
        {
            // Get the valid NUMA nodes (guarded against an empty vector from custom allocators)
            const std::vector<uint32_t>& validNumaNodes = TAllocator::GetValidNodes();
            static constexpr uint32_t    kFallbackNode  = 0;
            const uint32_t*              nodeList       = validNumaNodes.empty() ? &kFallbackNode : validNumaNodes.data();
            const uint32_t               numValidNodes  = validNumaNodes.empty() ? 1u : static_cast<uint32_t>(validNumaNodes.size());
            const uint32_t               primaryNode    = nodeList[0];

            // Allocate the Shards block on a first NUMA node.
            // Check if the allocator already returned CACHE_LINE_SIZE-aligned memory;
            // only oversize and reallocate if a custom allocator returned an unaligned pointer.
            size_t shardsAllocSize = sizeof(Shard) * static_cast<size_t>(m_ShardCount);
            void* rawShardsBlock = TAllocator::Allocate(shardsAllocSize, primaryNode);
            if (!rawShardsBlock) [[unlikely]]
            {
                m_ShardCount = 0;
                return false;
            }

            if ((reinterpret_cast<uintptr_t>(rawShardsBlock) & CACHE_LINE_MASK) == 0) [[likely]]
            {
                m_Shards = static_cast<Shard*>(rawShardsBlock);
            }
            else
            {
                TAllocator::Free(rawShardsBlock, shardsAllocSize);
                rawShardsBlock = nullptr;

                shardsAllocSize += CACHE_LINE_SIZE;
                rawShardsBlock = TAllocator::Allocate(shardsAllocSize, primaryNode);
                if (!rawShardsBlock) [[unlikely]]
                {
                    m_ShardCount = 0;
                    return false;
                }

                uintptr_t uShardPtr = reinterpret_cast<uintptr_t>(rawShardsBlock);
                uShardPtr = (uShardPtr + CACHE_LINE_SIZE) & ~(uintptr_t)CACHE_LINE_MASK;
                m_Shards  = reinterpret_cast<Shard*>(uShardPtr);
            }

            // Explicitly construct the Shards via placement new and initialize all
            // ownership pointers and list heads immediately to make Cleanup() safe
            // in the event of a partial allocation failure.
            for (uint32_t i = 0; i < m_ShardCount; ++i)
            {
                new (&m_Shards[i]) Shard();
                m_Shards[i].Nodes          = nullptr;
                m_Shards[i].Buckets        = nullptr;
                m_Shards[i].RawMemoryBlock = nullptr;
                m_Shards[i].AllocationSize = 0;
                m_Shards[i].RawShardsBlock = nullptr;
                m_Shards[i].LruHead        = INVALID_INDEX;
                m_Shards[i].LruTail        = INVALID_INDEX;
                m_Shards[i].FreeHead       = INVALID_INDEX;
            }

            m_Shards[0].RawShardsBlock = rawShardsBlock;

            // Use ceiling division to prevent capacity loss from truncation
            size_t rawCapacityPerShard = (TotalEntries + m_ShardCount - 1) / m_ShardCount;
            if (rawCapacityPerShard >= INVALID_INDEX) [[unlikely]]
            {
                Cleanup();
                return false; // Cannot support the requested item density per shard
            }

            uint32_t capacityPerShard = static_cast<uint32_t>(rawCapacityPerShard);

            // Absolute floor to prevent zero-capacity configuration bugs on microscopic tables
            if (capacityPerShard < 8)
            {
                capacityPerShard = 8;
            }

            uint32_t bucketCountPerShard = 1;

            // Prevent infinite loop on edge-case massive capacities
            while (bucketCountPerShard < capacityPerShard && bucketCountPerShard != 0x80000000)
            {
                bucketCountPerShard <<= 1;
            }

            // Enforce the stricter of CACHE_LINE_SIZE and alignof(LruNode) so both
            // cache-line alignment and over-aligned TKey requirements are satisfied.
            constexpr size_t blockAlign     = (alignof(LruNode) > CACHE_LINE_SIZE) ? alignof(LruNode) : CACHE_LINE_SIZE;
            constexpr size_t blockAlignMask = blockAlign - 1;

            // Guard against 32-bit size_t multiplication and addition overflows
            if (bucketCountPerShard > (SIZE_MAX - blockAlign) / sizeof(uint32_t)) [[unlikely]]
            {
                Cleanup();
                return false;
            }

            // Calculate bucket size and pad it to blockAlign for relative alignment of Nodes
            size_t bucketBytesPerShard = sizeof(uint32_t) * static_cast<size_t>(bucketCountPerShard);
            bucketBytesPerShard = (bucketBytesPerShard + blockAlignMask) & ~blockAlignMask;

            if (capacityPerShard > (SIZE_MAX - bucketBytesPerShard - blockAlign) / sizeof(LruNode)) [[unlikely]]
            {
                Cleanup();
                return false;
            }

            size_t nodeBytesPerShard = sizeof(LruNode) * static_cast<size_t>(capacityPerShard);

            // Pad per-shard stride to blockAlign so every shard slice inside a NUMA
            // Mega-Block starts on a guaranteed blockAlign boundary.
            if (bucketBytesPerShard > SIZE_MAX - nodeBytesPerShard - blockAlign) [[unlikely]]
            {
                Cleanup();
                return false;
            }
            size_t shardStride = (bucketBytesPerShard + nodeBytesPerShard + blockAlignMask) & ~blockAlignMask;

            // To eliminate "if (threshold == 0)" branches from the Lookup hot-path, 
            // we map the percentage to an absolute generation delta
            uint64_t precomputedThresholdAge;
            if (m_PromotionThreshold == 0)
            {
                // 0% Safe Zone (Strict LRU): Any age >= 0 will trigger promotion
                precomputedThresholdAge = 0;
            }
            else if (m_PromotionThreshold == 100)
            {
                // 100% Safe Zone (FIFO): Age will never be >= UINT64_MAX, so no promotion
                precomputedThresholdAge = UINT64_MAX;
            }
            else
            {
                // Standard Threshold: Calculate relative distance in the LRU queue
                precomputedThresholdAge = (static_cast<uint64_t>(capacityPerShard) * m_PromotionThreshold) / 100;
            }

            // Allocate ONE contiguous Mega-Block per active NUMA node instead of one
            // OS mapping per shard. This prevents VMA/VAD exhaustion, eliminates page
            // rounding waste, enables Transparent Huge Pages, and slashes init/cleanup syscalls.
            const uint32_t activeNodeCount = std::min<uint32_t>(m_ShardCount, numValidNodes);

            for (uint32_t nodeSlot = 0; nodeSlot < activeNodeCount; ++nodeSlot)
            {
                const uint32_t shardsOnNode = ((m_ShardCount - 1 - nodeSlot) / numValidNodes) + 1;

                if (shardsOnNode > (SIZE_MAX - blockAlign) / shardStride) [[unlikely]]
                {
                    Cleanup();
                    return false;
                }

                const size_t nodeAllocSize = (shardStride * static_cast<size_t>(shardsOnNode)) + blockAlign;
                void* nodeRawBlock = TAllocator::Allocate(nodeAllocSize, nodeList[nodeSlot]);
                if (!nodeRawBlock) [[unlikely]]
                {
                    Cleanup();
                    return false;
                }

                // Record Mega-Block ownership on the first shard assigned to this NUMA node.
                // Sub-sliced shards retain RawMemoryBlock == nullptr and AllocationSize == 0
                // so GetTotalMemoryUsage() accounts accurately and Cleanup() frees each block once.
                m_Shards[nodeSlot].RawMemoryBlock = nodeRawBlock;
                m_Shards[nodeSlot].AllocationSize = nodeAllocSize;

                // Shift the raw pointer to the next absolute blockAlign boundary
                uintptr_t slicePtr = reinterpret_cast<uintptr_t>(nodeRawBlock);
                slicePtr = (slicePtr + blockAlignMask) & ~static_cast<uintptr_t>(blockAlignMask);

                for (uint32_t i = nodeSlot; i < m_ShardCount; i += numValidNodes)
                {
                    m_Shards[i].Buckets = reinterpret_cast<uint32_t*>(slicePtr);
                    m_Shards[i].Nodes   = reinterpret_cast<LruNode*>(slicePtr + bucketBytesPerShard);

                    // Initialize all buckets to INVALID_INDEX (empty)
                    std::memset(m_Shards[i].Buckets, 0xFF, bucketBytesPerShard);

                    m_Shards[i].Capacity   = capacityPerShard;
                    m_Shards[i].BucketMask = bucketCountPerShard - 1;
                    m_Shards[i].ActiveCount.store(0, std::memory_order_relaxed);
                    m_Shards[i].LruHead    = INVALID_INDEX;
                    m_Shards[i].LruTail    = INVALID_INDEX;
                    m_Shards[i].FreeHead   = 0;
                    m_Shards[i].Generation = 0;

                    // Store the precomputed age limit for branchless promotion logic.
                    m_Shards[i].ThresholdAge = precomputedThresholdAge;

                    // Chain all newly allocated nodes into the Free List
                    for (uint32_t n = 0; n < capacityPerShard - 1; ++n)
                    {
                        m_Shards[i].Nodes[n].HashNext = n + 1;
                    }

                    m_Shards[i].Nodes[capacityPerShard - 1].HashNext = INVALID_INDEX;

                    slicePtr += shardStride;
                }
            }
        }
        catch (...)
        {
            // Clean up any partially initialized shards to prevent memory leaks.
            Cleanup();
            return false;
        }

        return true;
    }

    // ------------------------------------------------------------------------
    // GetTotalMemoryUsage
    // Calculates the total heap memory currently allocated by the hash 
    // table and its internal structures. This method does not acquire any 
    // locks. Its goal is to provide approximate/statistical information for 
    // telemetry, prioritizing zero-contention over strict synchronization.
    // ------------------------------------------------------------------------
    [[nodiscard]]
    size_t GetTotalMemoryUsage() const noexcept
    {
        if (!m_Shards) [[unlikely]]
        {
            return 0;
        }

        size_t totalBytes = sizeof(Shard) * static_cast<size_t>(m_ShardCount);
        if (m_Shards[0].RawShardsBlock != m_Shards) [[unlikely]]
        {
            totalBytes += CACHE_LINE_SIZE;
        }

        for (uint32_t i = 0; i < m_ShardCount; ++i)
        {
            totalBytes += m_Shards[i].AllocationSize;
        }

        return totalBytes;
    }

    // ------------------------------------------------------------------------
    // GetTotalItemCount
    // Provides an approximate, statistical snapshot of the global item count.
    // This method does not acquire any locks; it aggregates relaxed atomic 
    // reads across all shards. Its goal is to provide fast, lock-free 
    // telemetry without interrupting concurrent foreground I/O operations.
    // ------------------------------------------------------------------------
    [[nodiscard]]
    size_t GetTotalItemCount() const noexcept
    {
        if (!m_Shards) [[unlikely]]
        {
            return 0;
        }

        size_t totalItems = 0;

        for (uint32_t i = 0; i < m_ShardCount; ++i)
        {
            // Lock-free statistical read. 32-bit reads are natively atomic on modern processors.
            totalItems += m_Shards[i].ActiveCount.load(std::memory_order_relaxed);
        }

        return totalItems;
    }

    // ------------------------------------------------------------------------
    // Cleanup
    // Traverses all valid nodes, calls explicit destructors for keys, and 
    // safely releases all TValue references before routing memory destruction
    // back through TAllocator::Free.
    //
    // Executes in two passes because multiple shards share each NUMA node's
    // contiguous Mega-Block: Pass 1 destroys all active objects across every
    // shard while all Mega-Blocks remain mapped; Pass 2 frees each Mega-Block
    // exactly once and destructs the Shard objects.
    // 
    // WARNING: This method performs NO synchronization. Calling Cleanup() or 
    // destructing the table while ANY threads are actively executing Add, 
    // Lookup, Remove, or Trim will result in Undefined Behavior (typically an 
    // Access Violation or Segmentation Fault). The caller is strictly responsible 
    // for quiescing all concurrent access prior to destruction.
    // ------------------------------------------------------------------------
    void Cleanup() noexcept
    {
        if (m_Shards)
        {
            void* rawShardsBlock = m_Shards[0].RawShardsBlock;
            size_t shardsAllocSize = sizeof(Shard) * static_cast<size_t>(m_ShardCount);
            if (rawShardsBlock != m_Shards) [[unlikely]]
            {
                shardsAllocSize += CACHE_LINE_SIZE;
            }

            // Pass 1: Destroy all active Keys and release Values across every shard
            // before unmapping any shared per-NUMA-node Mega-Block.
            for (uint32_t i = 0; i < m_ShardCount; ++i)
            {
                if (m_Shards[i].Nodes)
                {
                    uint32_t curr = m_Shards[i].LruHead;

                    // Traverse the active LRU chain to destroy lingering objects
                    while (curr != INVALID_INDEX)
                    {
                        uint32_t next = m_Shards[i].Nodes[curr].LruNext;

                        // Issue software prefetch for the next node in the random LRU chain
                        if (next != INVALID_INDEX) [[likely]]
                        {
                            CACHE_PREFETCH(&m_Shards[i].Nodes[next]);
                        }

                        // Destructor Order Rule: Destroy Key BEFORE dropping the Value.
                        // If the Key struct relies on the Value for its own cleanup logic,
                        // this guarantees the Value payload is still alive.
                        m_Shards[i].Nodes[curr].GetKey().~TKey();

                        if (m_Shards[i].Nodes[curr].Value)
                        {
                            // This expensive call hides the prefetch memory latency
                            m_Shards[i].Nodes[curr].Value->Release();
                        }

                        curr = next;
                    }
                }
            }

            // Pass 2: Free each NUMA node's Mega-Block once and destruct Shards
            for (uint32_t i = 0; i < m_ShardCount; ++i)
            {
                if (m_Shards[i].RawMemoryBlock)
                {
                    TAllocator::Free(m_Shards[i].RawMemoryBlock, m_Shards[i].AllocationSize);
                }

                // Explicitly destruct the Shard to clean up SpinLock and std::atomic
                m_Shards[i].~Shard();
            }

            TAllocator::Free(rawShardsBlock, shardsAllocSize);
            m_Shards = nullptr;
        }

        m_ShardCount = 0;
    }

    // ------------------------------------------------------------------------
    // Add    
    // Provides O(1) expected insertion time. If the target shard is at capacity, 
    // it enforces limits by evicting the current Least Recently Used (LRU) tail. 
    // To maintain maximum foreground responsiveness and prevent deadlocks, all 
    // expensive operations (non-trivial Key construction/destruction and Value
    // Release) occur strictly OUTSIDE the critical section lock. For small,
    // trivially copy-constructible/destructible keys, both free-list insertions
    // and full-table evictions complete in a single lock acquisition while still
    // invoking evictedValue->Release() strictly outside the lock.
    //
    // Collision & Overwrite Semantics:
    // - KeepIfExists: Acts as a thread-safe "Get-Or-Add". If the key already 
    // exists, the table is untouched, and the function returns false.
    // - ReplaceIfExists: Acts as an "Upsert". If the key exists, its Value is 
    //   overwritten and the original Value is released outside the lock.
    //
    // The OutExistingValue Parameter:
    // An optional pointer to capture the state of the table upon a collision.
    // - If Action == KeepIfExists: Captures the pre-existing Value that blocked 
    // the insertion.
    // - If Action == ReplaceIfExists: Captures the old Value that was successfully 
    // overwritten.
    // In both scenarios, the returned Value has its AddRef() automatically 
    // incremented under the lock (or ownership transferred on replace). The
    // caller assumes ownership and MUST call Release().
    // ------------------------------------------------------------------------    
    [[nodiscard]]
    bool Add(_In_      const TKey& Key,
             _In_      TValue*     InValue,
             _Out_opt_ TValue**    OutExistingValue = nullptr,
             _In_      AddAction   Action = AddAction::KeepIfExists) noexcept
    {
        if (!m_Shards || InValue == nullptr) [[unlikely]]
        {
            if (OutExistingValue != nullptr) [[unlikely]]
            {
                *OutExistingValue = nullptr;
            }
            return false;
        }

        uint64_t hash  = THasher::ComputeHash(Key);
        uint64_t mixed = MixHash(hash);

        uint32_t shardIdx = static_cast<uint32_t>(mixed & (m_ShardCount - 1));
        Shard* shard = &m_Shards[shardIdx];

        uint32_t bucketIdx = static_cast<uint32_t>(hash & shard->BucketMask);

        // Track a node cleaned in a previous iteration to prevent livelock.
        uint32_t reservedIdx = INVALID_INDEX;
        uint64_t inflightWaitPhase = 0;

        while (true)
        {
            // Overlap bucket head DRAM/L3 fetch with the atomic lock acquisition
            CACHE_PREFETCH(&shard->Buckets[bucketIdx]);

            std::unique_lock<decltype(shard->Lock)> lockGuard(shard->Lock);

            uint32_t curr = shard->Buckets[bucketIdx];

            // 1. Check for existing Key (Overwrite/Collision path)
            while (curr != INVALID_INDEX)
            {
                if (shard->Nodes[curr].Hash == hash && std::as_const(shard->Nodes[curr].GetKey()) == Key) [[unlikely]]
                {
                    TValue* valueToRelease = nullptr;

                    // If Key already exists. Either return the existing value or replace it based on the Action
                    if (Action == AddAction::KeepIfExists)
                    {
                        valueToRelease = nullptr;

                        // Populate the out parameter if requested by the caller
                        if (OutExistingValue != nullptr)
                        {
                            if (shard->Nodes[curr].Value) [[likely]]
                            {
                                shard->Nodes[curr].Value->AddRef();
                            }

                            *OutExistingValue = shard->Nodes[curr].Value;
                        }
                    }
                    else
                    {
                        valueToRelease = shard->Nodes[curr].Value;
                        shard->Nodes[curr].Value = InValue;

                        if (InValue) [[likely]]
                        {
                            InValue->AddRef();
                        }

                        // If the caller wants the old replaced value, 
                        // transfer ownership instead of releasing it internally
                        if (OutExistingValue != nullptr)
                        {
                            *OutExistingValue = valueToRelease;
                            valueToRelease = nullptr;
                        }
                    }

                    // Promote to MRU regardless of ThresholdAge for explicit Adds/Updates
                    if (curr != shard->LruHead)
                    {
                        UnlinkLru(shard, curr);
                        PushMru(shard, curr);
                    }

                    // If TKey is trivially destructible, reclaim the unused pre-allocated
                    // node while still holding the lock to eliminate an extra lock/unlock cycle.
                    if constexpr (std::is_trivially_destructible_v<TKey>)
                    {
                        if (reservedIdx != INVALID_INDEX)
                        {
                            shard->Nodes[reservedIdx].HashNext = shard->FreeHead;
                            shard->FreeHead = reservedIdx;
                            reservedIdx = INVALID_INDEX;
                        }
                    }

                    // Release the lock immediately before executing arbitrary destructors or releases
                    lockGuard.unlock();

                    if (valueToRelease)
                    {
                        valueToRelease->Release();
                    }

                    // Handle the unused, pre-allocated node completely outside the critical section
                    if constexpr (!std::is_trivially_destructible_v<TKey>)
                    {
                        if (reservedIdx != INVALID_INDEX)
                        {
                            // Destruct the pre-constructed key out-of-lock
                            shard->Nodes[reservedIdx].GetKey().~TKey();

                            // Relock safely to return the clean node to the free list
                            lockGuard.lock();

                            shard->Nodes[reservedIdx].HashNext = shard->FreeHead;
                            shard->FreeHead = reservedIdx;
                        }
                    }

                    return (Action == AddAction::ReplaceIfExists);
                }

                curr = shard->Nodes[curr].HashNext;
            }

            // 2. Procure a Node for Insertion
            uint32_t targetIdx = INVALID_INDEX;

            if (reservedIdx != INVALID_INDEX)
            {
                // Fast Path A: We brought our own clean node from a previous loop iteration!
                targetIdx = reservedIdx;
                reservedIdx = INVALID_INDEX;

                uint32_t c = shard->ActiveCount.load(std::memory_order_relaxed);
                shard->ActiveCount.store(c + 1, std::memory_order_relaxed);
            }
            else if (shard->FreeHead != INVALID_INDEX) [[likely]]
            {
                // Fast Path B: Cache has unused capacity. Pop from the Free List.
                targetIdx = shard->FreeHead;
                shard->FreeHead = shard->Nodes[targetIdx].HashNext;

                if constexpr (std::is_trivially_copy_constructible_v<TKey> && sizeof(TKey) <= 64)
                {
                    // Small trivial copy is a microscopic register/vector move: construct
                    // in-place under the existing lock to avoid a second lock acquisition
                    // and redundant hash bucket re-scan.
                    new (shard->Nodes[targetIdx].KeyStorage) TKey(Key);

                    uint32_t c = shard->ActiveCount.load(std::memory_order_relaxed);
                    shard->ActiveCount.store(c + 1, std::memory_order_relaxed);
                }
                else
                {
                    // Drop the lock completely before executing a non-trivial or large TKey copy
                    lockGuard.unlock();

                    new (shard->Nodes[targetIdx].KeyStorage) TKey(Key);
                    reservedIdx = targetIdx;

                    continue;
                }
            }
            else [[unlikely]]
            {
                // Slow Path: Cache is full. Evict the LRU Tail.
                targetIdx = shard->LruTail;

                if (targetIdx == INVALID_INDEX) [[unlikely]]
                {
                    // All nodes are currently "in-flight" being destructed by other 
                    // threads. Back off via the spin policy (avoids Linux CFS sched_yield storms)
                    // to let them finish and return to the FreeList.
                    lockGuard.unlock();
                    TSpinWaitPolicy::SpinWait(inflightWaitPhase);

                    continue;
                }

                RemoveFromHashChain(shard, targetIdx);
                UnlinkLru(shard, targetIdx);

                TValue* evictedValue = shard->Nodes[targetIdx].Value;

                if constexpr (std::is_trivially_destructible_v<TKey> &&
                              std::is_trivially_copy_constructible_v<TKey> &&
                              sizeof(TKey) <= 64)
                {
                    // Fast Single-Lock Eviction Path for small trivial keys:
                    // Old key destruction is a no-op and new key copy is a tiny bitwise
                    // move. Repurpose the evicted slot in-place under the existing lock
                    // (ActiveCount net delta is -1 + 1 == 0, avoiding Cache Line 3 writes),
                    // then release the lock strictly BEFORE calling evictedValue->Release().
                    // Halves lock acquisitions and bucket scans under eviction thrashing
                    // and eliminates in-flight eviction windows entirely.
                    new (shard->Nodes[targetIdx].KeyStorage) TKey(Key);

                    shard->Nodes[targetIdx].Hash  = hash;
                    shard->Nodes[targetIdx].Value = InValue;

                    if (InValue) [[likely]]
                    {
                        InValue->AddRef();
                    }

                    shard->Nodes[targetIdx].HashNext = shard->Buckets[bucketIdx];
                    shard->Buckets[bucketIdx] = targetIdx;

                    PushMru(shard, targetIdx);

                    // Drop lock strictly before releasing the evicted payload
                    lockGuard.unlock();

                    if (evictedValue) [[likely]]
                    {
                        evictedValue->Release();
                    }

                    if (OutExistingValue != nullptr) [[unlikely]]
                    {
                        *OutExistingValue = nullptr;
                    }

                    return true;
                }
                else
                {
                    // Clear Value first to hide this node from concurrent Lookups
                    shard->Nodes[targetIdx].Value = nullptr;

                    uint32_t c = shard->ActiveCount.load(std::memory_order_relaxed);
                    shard->ActiveCount.store(c - 1, std::memory_order_relaxed);

                    lockGuard.unlock();

                    // Destruct Key and Release Value outside the lock
                    shard->Nodes[targetIdx].GetKey().~TKey();

                    if (evictedValue)
                    {
                        evictedValue->Release();
                    }

                    // Construct the new key outside the lock to minimize critical section
                    new (shard->Nodes[targetIdx].KeyStorage) TKey(Key);

                    reservedIdx = targetIdx;

                    continue;
                }
            }

            // 3. Set metadata FIRST and only link the node LAST         
            shard->Nodes[targetIdx].Hash = hash;

            // Value is assigned AFTER the Key is fully constructed
            shard->Nodes[targetIdx].Value = InValue;

            if (InValue) [[likely]]
            {
                InValue->AddRef();
            }

            // Link into the hash chain and LRU MRU list ONLY after the node 
            // is completely ready for a Lookup() thread to find
            shard->Nodes[targetIdx].HashNext = shard->Buckets[bucketIdx];
            shard->Buckets[bucketIdx] = targetIdx;

            PushMru(shard, targetIdx);

            if (OutExistingValue != nullptr) [[unlikely]]
            {
                *OutExistingValue = nullptr;
            }

            return true;
        }
    }

    // ------------------------------------------------------------------------
    // Lookup
    // Fast-path lookup using an exclusive lock. 
    // 
    // ARCHITECTURAL NOTE ON EXCLUSIVE LOCKING:
    // Counter-intuitively, this method acquires an EXCLUSIVE lock immediately 
    // rather than a SHARED lock, even for highly read-skewed workloads. 
    // Since the critical section is microscopic (a few array index lookups and 
    // integer comparisons), the overhead of a shared-to-exclusive lock upgrade 
    // is a massive net negative.
    // 
    // To promote an LRU node using a shared lock, a thread must:
    // 1. Drop the shared lock.
    // 2. Acquire the exclusive lock.
    // 3. Perform a full ABA hazard mitigation loop (re-traversing the hash chain 
    //    to ensure the node wasn't deleted or recycled during the unlocked gap).
    // 
    // This state-machine and ABA mitigation loop executes significantly more CPU 
    // instructions and generates more NUMA interconnect traffic (cache line 
    // bouncing from atomic reader-count updates) than simply locking the code 
    // exclusively from the start. An exclusive lock guarantees immediate, 
    // branchless, in-place promotion without the hazard overhead.
    // ------------------------------------------------------------------------
    [[nodiscard]]
    bool Lookup(_In_  const TKey& Key,
                _Out_ TValue*&    OutValue) noexcept
    {
        if (!m_Shards) [[unlikely]]
        {
            OutValue = nullptr;
            return false;
        }

        uint64_t hash  = THasher::ComputeHash(Key);
        uint64_t mixed = MixHash(hash);

        uint32_t shardIdx = static_cast<uint32_t>(mixed & (m_ShardCount - 1));
        Shard*   shard    = &m_Shards[shardIdx];

        uint32_t bucketIdx = static_cast<uint32_t>(hash & shard->BucketMask);

        // Overlap bucket head DRAM/L3 fetch with the atomic lock acquisition
        CACHE_PREFETCH(&shard->Buckets[bucketIdx]);

        // Exclusive lock acquisition
        std::unique_lock<decltype(shard->Lock)> lockGuard(shard->Lock);

        uint32_t curr = shard->Buckets[bucketIdx];

        while (curr != INVALID_INDEX)
        {
            // Prefetch the next link in the collision chain to hide memory latency 
            // while the CPU performs the Key comparison (chain length > 1 is uncommon
            // at load factor <= 1.0, so mark unlikely to keep the fast path straight-line)
            uint32_t next = shard->Nodes[curr].HashNext;
            if (next != INVALID_INDEX) [[unlikely]]
            {
                CACHE_PREFETCH(&shard->Nodes[next]);
            }

            if (shard->Nodes[curr].Hash == hash && std::as_const(shard->Nodes[curr].GetKey()) == Key) [[likely]]
            {
                TValue* val = shard->Nodes[curr].Value;

                // Secure the payload while still under the shard lock
                val->AddRef();
                OutValue = val;

                // Optimized Threshold & Promotion Logic
                // In any populated shard, most hits target a node other than the single LruHead
                if (curr != shard->LruHead) [[likely]]
                {
                    // Check if node age exceeds precomputed shard threshold.
                    // Subtraction is safe against 64-bit wrap-around.
                    if ((shard->Generation - shard->Nodes[curr].LastPromoted) >= shard->ThresholdAge)
                    {
                        UnlinkLru(shard, curr);
                        PushMru(shard, curr);
                    }
                }

                return true;
            }

            curr = next;
        }

        OutValue = nullptr;
        return false;
    }

    // ------------------------------------------------------------------------
    // Remove
    // Manually purges a key from the cache. The node is completely detached,
    // destructed outside the lock to prevent deadlocks, and then pushed 
    // to the FreeHead stack. For trivially destructible keys, the node is
    // returned to FreeHead prior to unlocking to eliminate a second lock
    // acquisition while still releasing TValue strictly out-of-lock.
    // ------------------------------------------------------------------------    
    bool Remove(_In_ const TKey& Key) noexcept
    {
        if (!m_Shards) [[unlikely]]
        {
            return false;
        }

        uint64_t hash  = THasher::ComputeHash(Key);
        uint64_t mixed = MixHash(hash);

        uint32_t shardIdx = static_cast<uint32_t>(mixed & (m_ShardCount - 1));
        Shard*    shard   = &m_Shards[shardIdx];

        uint32_t bucketIdx = static_cast<uint32_t>(hash & shard->BucketMask);

        // Overlap bucket head DRAM/L3 fetch with the atomic lock acquisition
        CACHE_PREFETCH(&shard->Buckets[bucketIdx]);

        // Acquire lock using RAII
        std::unique_lock<decltype(shard->Lock)> lockGuard(shard->Lock);

        uint32_t curr = shard->Buckets[bucketIdx];
        uint32_t prev = INVALID_INDEX;

        while (curr != INVALID_INDEX)
        {
            if (shard->Nodes[curr].Hash == hash && std::as_const(shard->Nodes[curr].GetKey()) == Key) [[likely]]
            {
                if (prev == INVALID_INDEX)
                {
                    shard->Buckets[bucketIdx] = shard->Nodes[curr].HashNext;
                }
                else
                {
                    shard->Nodes[prev].HashNext = shard->Nodes[curr].HashNext;
                }

                UnlinkLru(shard, curr);

                TValue* valueToRelease = shard->Nodes[curr].Value;
                shard->Nodes[curr].Value = nullptr;

                uint32_t c = shard->ActiveCount.load(std::memory_order_relaxed);
                shard->ActiveCount.store(c - 1, std::memory_order_relaxed);

                if constexpr (std::is_trivially_destructible_v<TKey>)
                {
                    // Key destruction is a no-op and valueToRelease is already captured
                    // locally; return node to FreeList before unlocking (1 lock total).
                    shard->Nodes[curr].HashNext = shard->FreeHead;
                    shard->FreeHead = curr;

                    lockGuard.unlock();

                    if (valueToRelease) [[likely]]
                    {
                        valueToRelease->Release();
                    }
                }
                else
                {
                    // Explicit unlock before non-trivial Key destruction and Value release
                    lockGuard.unlock();

                    // Destruct actual key and payload outside lock
                    shard->Nodes[curr].GetKey().~TKey();

                    if (valueToRelease) [[likely]]
                    {
                        valueToRelease->Release();
                    }

                    // Relock to safely push the clean node to the FreeList
                    lockGuard.lock();

                    shard->Nodes[curr].HashNext = shard->FreeHead;
                    shard->FreeHead = curr;
                }

                // lockGuard destructor safely releases the lock (if held) as we return
                return true;
            }

            prev = curr;
            curr = shard->Nodes[curr].HashNext;
        }

        // lockGuard destructor safely releases the lock as we return
        return false;
    }

    // ------------------------------------------------------------------------
    // Yielding Batch Trim
    // Evicts LRU items to maintain healthy shard capacities. 
    //
    // - Watermark Mode (Count = 0, Force = false): Uses lock-free atomic reads
    //   to bypass healthy shards in O(1). Only triggers if a shard exceeds 90%
    //   capacity, trimming it down to 85% to prevent eviction thrashing.
    // 
    // - Full Flush Mode (Count = 0, Force = true): Bypasses watermarks and
    //   evicts all currently active items across all shards.
    //
    // - Bounded Fair Eviction (Count > 0): Distributes eviction evenly across
    //   all shards using a rotating shard cursor and floor-divided per-shard
    //   quotas so repeated bounded trims never disproportionately drain Shard 0.
    // 
    // - Yielding Execution: To prevent starving foreground I/O threads, the 
    //   critical section is scope-locked for *each individual node* evicted. 
    //   All Key destruction and Value Release() calls occur entirely outside 
    //   the lock. For trivial keys, nodes return to FreeHead before unlocking
    //   (1 lock/item); for non-trivial keys, returning the previous freed node
    //   is batched with detaching the next victim (K+1 locks instead of 2K).
    // ------------------------------------------------------------------------
    size_t Trim(_In_ const size_t Count = 0,
                _In_ const bool   Force = false) noexcept
    {
        if (!m_Shards) [[unlikely]]
        {
            return 0;
        }

        // If Count is 0, we enter "Watermark Mode" (or full flush if Force == true)
        // where the cache cleans all shards in a single sweep. Otherwise, we trim
        // up to a specific global Count fairly distributed across shards.
        const bool trimToWatermark = (Count == 0);
        size_t     totalTrimmed    = 0;

        // Rotate starting shard across bounded Trim() calls by Count so successive
        // (and concurrent) bounded trims target disjoint, evenly rotated shard ranges.
        const uint32_t startShard = trimToWatermark ? 0 : (m_Shards[0].TrimCursor.fetch_add(static_cast<uint32_t>(Count), std::memory_order_relaxed) & (m_ShardCount - 1));

        while (true)
        {
            const size_t trimmedBeforePass = totalTrimmed;
            const size_t remaining         = trimToWatermark ? 0 : (Count - totalTrimmed);

            // Floor-divided quota ensures eviction stays balanced within <= 1 item
            // across all shards before a second pass picks up any remainder.
            const size_t boundedShardQuota = trimToWatermark ? 0 : std::max<size_t>(1, remaining / m_ShardCount);

            for (uint32_t offset = 0; offset < m_ShardCount; ++offset)
            {
                Shard* shard = &m_Shards[(startShard + offset) & (m_ShardCount - 1)];

                // Cap per-shard work to shard->Capacity in watermark/flush mode so continuous
                // concurrent Add() traffic on one hot shard cannot livelock Trim() indefinitely.
                const size_t shardQuota = trimToWatermark ? static_cast<size_t>(shard->Capacity) : boundedShardQuota;

                // Define proportional watermarks based on the specific shard's capacity.
                // High Watermark (90%): The threshold where background trimming activates.
                // Low Watermark (85%): The target threshold we trim down to.
                // This 5% gap prevents "trim thrashing" (constantly trimming 1 item at 90%).
                const size_t highWatermark = (static_cast<uint64_t>(shard->Capacity) * 90) / 100;
                size_t       lowWatermark  = (static_cast<uint64_t>(shard->Capacity) * 85) / 100;

                // Preserve at least a 1-item hysteresis band for small shard capacities
                // (e.g., Capacities 11..13 where integer division yields high == low).
                if (lowWatermark >= highWatermark && highWatermark > 0)
                {
                    lowWatermark = highWatermark - 1;
                }

                if (!Force)
                {
                    if (shard->ActiveCount.load(std::memory_order_relaxed) < highWatermark)
                    {
                        continue;
                    }
                }

                size_t   trimmedInShard = 0;
                uint32_t pendingFreeIdx = INVALID_INDEX; // Deferred FreeList return for non-trivial TKey

                while (trimmedInShard < shardQuota &&
                       (trimToWatermark || totalTrimmed < Count))
                {
                    const uint32_t active = shard->ActiveCount.load(std::memory_order_relaxed);
                    if (active == 0 || (!Force && active <= lowWatermark))
                    {
                        break;
                    }

                    // Acquire RAII lock for this specific iteration
                    std::unique_lock<decltype(shard->Lock)> lockGuard(shard->Lock);

                    // For non-trivial TKey, return the previous iteration's cleaned node
                    // inside the same lock acquisition used to detach the next victim,
                    // halving lock traffic from 2K to K+1 while still yielding per item.
                    if constexpr (!std::is_trivially_destructible_v<TKey>)
                    {
                        if (pendingFreeIdx != INVALID_INDEX)
                        {
                            shard->Nodes[pendingFreeIdx].HashNext = shard->FreeHead;
                            shard->FreeHead = pendingFreeIdx;
                            pendingFreeIdx  = INVALID_INDEX;
                        }
                    }

                    // Double-check state under lock
                    const uint32_t lockedActive = shard->ActiveCount.load(std::memory_order_relaxed);
                    if (lockedActive > 0 && (Force || lockedActive > lowWatermark))
                    {
                        uint32_t targetIdx = shard->LruTail;

                        if (targetIdx != INVALID_INDEX) [[likely]]
                        {
                            uint32_t nextTail = shard->Nodes[targetIdx].LruPrev;

                            // Issue a software prefetch to the CPU. While we are busy 
                            // doing the math to detach the current tail
                            if (nextTail != INVALID_INDEX) [[likely]]
                            {
                                CACHE_PREFETCH(&shard->Nodes[nextTail]);
                            }

                            RemoveFromHashChain(shard, targetIdx);
                            UnlinkLru(shard, targetIdx);

                            TValue* valueToRelease = shard->Nodes[targetIdx].Value;
                            shard->Nodes[targetIdx].Value = nullptr;

                            shard->ActiveCount.store(lockedActive - 1, std::memory_order_relaxed);

                            if constexpr (std::is_trivially_destructible_v<TKey>)
                            {
                                // Key destruction is a no-op; return node to FreeList
                                // before unlocking to avoid a second lock acquisition.
                                shard->Nodes[targetIdx].HashNext = shard->FreeHead;
                                shard->FreeHead = targetIdx;

                                lockGuard.unlock();

                                if (valueToRelease) [[likely]]
                                {
                                    valueToRelease->Release();
                                }
                            }
                            else
                            {
                                // Explicit unlock before non-trivial Key destruction and Value release
                                lockGuard.unlock();

                                // Deferred destruction logic outside lock
                                shard->Nodes[targetIdx].GetKey().~TKey();

                                if (valueToRelease) [[likely]]
                                {
                                    valueToRelease->Release();
                                }

                                // Defer returning targetIdx to FreeList until the next
                                // iteration's lock acquisition (or post-loop cleanup).
                                pendingFreeIdx = targetIdx;
                            }

                            trimmedInShard++;
                            totalTrimmed++;

                            // lockGuard automatically unlocks (if held) at the end of the loop scope
                            continue;
                        }
                    }

                    // If we reach here, the condition failed after locking, or targetIdx was invalid.
                    // lockGuard automatically unlocks as we break.
                    break;
                }

                // Return the final cleaned node to FreeList for non-trivial TKey
                if constexpr (!std::is_trivially_destructible_v<TKey>)
                {
                    if (pendingFreeIdx != INVALID_INDEX)
                    {
                        std::unique_lock<decltype(shard->Lock)> lockGuard(shard->Lock);
                        shard->Nodes[pendingFreeIdx].HashNext = shard->FreeHead;
                        shard->FreeHead = pendingFreeIdx;
                    }
                }

                if (!trimToWatermark && totalTrimmed >= Count)
                {
                    return totalTrimmed;
                }
            }

            // Watermark/full-flush mode runs one pass; bounded mode stops once Count is
            // met or a full sweep across all shards evicted zero items.
            if (trimToWatermark || totalTrimmed >= Count || totalTrimmed == trimmedBeforePass)
            {
                break;
            }
        }

        return totalTrimmed;
    }

    // ------------------------------------------------------------------------
    // Enumerate
    // Safely iterates over all active items in the table, from Most Recently 
    // Used (MRU) to Least Recently Used (LRU) across all shards.
    //     
    // Issues a CACHE_PREFETCH software hint for the next node in the LRU chain 
    // BEFORE invoking the user callback. This helps mitigate DRAM latency by 
    // requesting the hardware to load the next node asynchronously while the 
    // current callback executes.
    // 
    // WARNING: The callback is invoked while holding an EXCLUSIVE, non-recursive
    // SpinLock on the current shard:
    // - The callback MUST NOT invoke ANY method on this LruHashTable (Lookup,
    //   Add, Remove, Trim, or nested Enumerate) to prevent immediate self-deadlock.
    // - Keep the callback fast and avoid acquiring external locks (prevents
    //   foreground spin-wait stalls and ABBA deadlocks).
    // - The TValue* passed to Callback is a borrowed pointer valid only while
    //   the callback executes; call Value->AddRef() if storing it past return.
    // ------------------------------------------------------------------------    
    template <typename TCallback>
    void Enumerate(_In_ const TCallback& Callback) const
    {
        if (!m_Shards) [[unlikely]]
        {
            return;
        }

        for (uint32_t i = 0; i < m_ShardCount; ++i)
        {
            Shard* shard = &m_Shards[i];

            // RAII Exclusive Lock
            std::unique_lock<decltype(shard->Lock)> lockGuard(shard->Lock);

            uint32_t curr = shard->LruHead;

            while (curr != INVALID_INDEX)
            {
                // Fetch the index of the next chronological node and hint the 
                // CPU to load it while we process the user callback.
                uint32_t next = shard->Nodes[curr].LruNext;

                if (next != INVALID_INDEX) [[likely]]
                {
                    CACHE_PREFETCH(&shard->Nodes[next]);
                }

                // The callback should return false to abort the enumeration early
                if (!Callback(std::as_const(shard->Nodes[curr].GetKey()), shard->Nodes[curr].Value))
                {
                    // lockGuard automatically unlocks as we return
                    return;
                }

                curr = next;
            }

            // lockGuard automatically unlocks at the end of the loop scope
        }
    }
};