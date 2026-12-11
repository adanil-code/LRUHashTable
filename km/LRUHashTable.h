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

#if defined(_M_AMD64) || defined(_M_IX86)
#include <xmmintrin.h>
#define CACHE_PREFETCH(ptr) _mm_prefetch(reinterpret_cast<const char*>(ptr), _MM_HINT_T0)
#elif defined(_M_ARM64)
#include <intrin.h>
#define CACHE_PREFETCH(ptr) __prefetch(ptr)
#else
#define CACHE_PREFETCH(ptr) ((void)0)
#endif

#ifdef _KERNEL_MODE
#include <ntddk.h>

// ----------------------------------------------------------------------------
// Placement New Overloads
// Standard kernel-mode placement new override. 
// Allows us to construct C++ objects directly into our pre-allocated array memory 
// without triggering pool allocations on the hot path.
// ----------------------------------------------------------------------------
#ifndef KM_PLACEMENT_NEW
#define KM_PLACEMENT_NEW
inline void* __cdecl operator new(SIZE_T Size,
                                  void*  Object) noexcept
{
    UNREFERENCED_PARAMETER(Size);
    return Object;
}

inline void __cdecl operator delete(void* Object,
                                    void* Memory) noexcept
{
    UNREFERENCED_PARAMETER(Object);
    UNREFERENCED_PARAMETER(Memory);
}
#endif // KM_PLACEMENT_NEW

#ifndef YieldProcessor
#if defined(_M_ARM64)
#define YieldProcessor() __yield()
#else
#define YieldProcessor() _mm_pause()
#endif
#endif // YieldProcessor

#else
// Pull in standard placement new for user-mode tests
#include <new>
#endif // _KERNEL_MODE

#include <limits.h>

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
//   in one contiguous NonPaged Mega-Block per active NUMA node and sliced per
//   shard. This eliminates per-shard segment rounding waste and PTE scatter.
//   Linked lists (LRU and Hash Collision chains) utilize 32-bit array indices
//   instead of 64-bit pointers. This halves the per-node memory footprint,
//   drastically reduces heap/pool fragmentation, and maximizes L1/L2/TLB
//   cache locality.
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
//   items, skipping redundant LRU pointer writes on "hot" cache hits.
// 
// - Watermark Eviction: Trim uses ActiveCount to bypass healthy shards in O(1).
// 
// - NUMA Awareness: Shard memory is explicitly bound to specific NUMA nodes 
//   with MM_ANY_NODE_OK fallback to distribute memory controller load without
//   failing on memoryless or temporarily pressured nodes.
// 
// Requirement:
// - TValue must implement thread-safe AddRef()/Release() semantics (e.g., 
//   atomic reference counting).
// ----------------------------------------------------------------------------
template <typename TKey, typename TValue, typename THasher>
class CLruHashTable
{
    // Enforce that TKey copy constructor and destructor are noexcept
    static_assert(__is_nothrow_constructible(TKey, const TKey&),
        "TKey must be completely noexcept copy constructible to prevent node leaks during Add()");

    static_assert(__is_nothrow_destructible(TKey),
        "TKey must be completely noexcept destructible to prevent node leaks during Add()");

    // Enforce that AddRef is strictly noexcept
    static_assert(noexcept(static_cast<TValue*>(nullptr)->AddRef()),
        "TValue::AddRef() MUST be declared noexcept to prevent state corruption during cache overwrites");

    // Enforce that Release is strictly noexcept
    static_assert(noexcept(static_cast<TValue*>(nullptr)->Release()),
        "TValue::Release() MUST be declared noexcept to prevent permanent capacity leaks during node eviction");

private:
    static constexpr bool kTrivialKeyCopy = __is_trivially_constructible(TKey, const TKey&) && (sizeof(TKey) <= 64);
    static constexpr bool kTrivialKeyDtor = __is_trivially_destructible(TKey);

    // Compile-time layout probe mirroring LruNode so NODE_ALIGN can align <= 64B
    // nodes to a single cache line while falling back to natural alignment for
    // larger/over-aligned keys (saving 19%-44% pinned NonPagedPool on >24B keys).
    struct LruNodeLayout
    {
        UINT64  ullHash;                                // Cached key hash
        UINT32  ulHashNext;                             // Hash chain or free-list next index
        UINT32  ulLruPrev;                              // Previous (more recent) LRU index
        alignas(TKey) UCHAR KeyStorage[sizeof(TKey)];   // Raw aligned storage for TKey
        TValue* pValue;                                 // Intrusive ref-counted value pointer
        UINT64  ullLastPromoted;                        // Generation stamp at last MRU promotion
        UINT32  ulLruNext;                              // Next (less recent) LRU index
    };

    static constexpr SIZE_T NODE_ALIGN =
        (sizeof(LruNodeLayout) <= 64 && alignof(TKey) <= 64) ? 64 : alignof(LruNodeLayout);

public:
    static const ULONG  POOL_TAG      = 'LruR';
    static const UINT32 INVALID_INDEX = 0xFFFFFFFF;

    // ------------------------------------------------------------------------
    // Intrusive Hash/LRU Node
    // Contains both the collision chain pointers and the doubly-linked 
    // LRU list pointers using 32-bit array indices inside the Mega-Block.
    // TKey lives in raw aligned storage accessed via __builtin_launder so
    // repeated in-place reuse remains strictly valid even for const/ref keys.
    // ------------------------------------------------------------------------
    struct alignas(NODE_ALIGN) LruNode
    {
        // --------------------------------------------------------------------
        // 1. HOT PATH: Hash Traversal
        // Grouped exactly at Offset 0. The CPU fetches these together in one 
        // read. If the hash fails, it immediately uses ulHashNext to jump.
        // --------------------------------------------------------------------
        UINT64  ullHash;        // Offset 0: Stored to avoid re-hashing during eviction checks
        UINT32  ulHashNext;     // Offset 8: Index of the next node in this hash bucket's chain
        UINT32  ulLruPrev;      // Offset 12: Pulled up to eliminate 4-byte padding hole

        // --------------------------------------------------------------------
        // 2. MATCH PATH: Key Verification
        // Kept as high as possible so it remains in the same 64-byte L1 cache 
        // line as the hash variables above.
        // --------------------------------------------------------------------
        alignas(TKey) UCHAR KeyStorage[sizeof(TKey)]; // Offset 16: Raw aligned storage for TKey

        // --------------------------------------------------------------------
        // 3. COLDER PATH: Payload & Eviction Meta
        // Accessed only upon a definitive hash/key match or during eviction.
        // --------------------------------------------------------------------
        TValue* pValue;           // Raw pointer to intrusive ref-counted object
        UINT64  ullLastPromoted;  // Tracks the "age" relative to Shard::ullGeneration
        UINT32  ulLruNext;        // Placed at the tail.

        [[nodiscard]] __forceinline TKey& GetKey() noexcept
        {
            return *__builtin_launder(reinterpret_cast<TKey*>(KeyStorage));
        }

        [[nodiscard]] __forceinline const TKey& GetKey() const noexcept
        {
            return *__builtin_launder(reinterpret_cast<const TKey*>(KeyStorage));
        }
    };

    // ------------------------------------------------------------------------
    // Cache Shard
    // Aligned to 64 bytes to prevent false sharing across CPU cache lines.
    // If two shards share a CPU cache line, a lock acquisition on Shard A 
    // would inadvertently invalidate the cache line for a CPU accessing Shard B.
    // Each shard independently manages its own capacity, locks, and LRU queue.
    // ------------------------------------------------------------------------    
    struct alignas(64) Shard
    {
        // CACHE LINE 0: The Lock. 
        // Spinning threads will blast this line, but it won't interfere 
        // with the lock-holder's data access
        alignas(64) EX_PUSH_LOCK lockPush;         // Pointer-sized reader/writer lock (<= APC_LEVEL) for synchronizing shard access

        // Cache Line 1: Read-Heavy Hash Data
        // Exclusively owned by the thread that successfully acquires the lock
        alignas(64) LruNode* pNodes;               // Pointer to the segment of the unified flat node block for this shard
        UINT32*              pulBuckets;           // Pointer to the segment of the unified flat bucket block for this shard

        PVOID                pRawMemoryBlock;      // Base pointer for NUMA deallocation (owned by first shard per NUMA node)
        SIZE_T               szAllocationSize;     // Exact size allocated on the NUMA node (non-zero only on node-owner shard)

        UINT32               ulBucketMask;         // Bitwise mask used to route a hash to a specific bucket index efficiently
        UINT32               ulCapacity;           // Maximum number of active LruNodes this specific shard can hold        
        PVOID                pRawShardsBlock;      // Stored in Shard[0] padding to preserve 16-byte CLruHashTable footprint

        // CACHE LINE 2: Write-Heavy LRU State
        // Mutated on every Add/Overwrite MRU promotion
        alignas(64) UINT32   ulLruHead;            // Index of the Most Recently Used (MRU) node. Top of the active LRU chain
        UINT32               ulLruTail;            // Index of the Least Recently Used (LRU) node. Primary target for eviction
        UINT32               ulFreeHead;           // Index of the first unused node in the pre-allocated array chain

        UINT64               ullGeneration;        // Incremented on every MRU push. Used for probabilistic lazy promotion
        UINT64               ullThresholdAge;      // Precomputed promotion age limit

        // CACHE LINE 3: Active Count & Maintenance Atomics
        // Mutated independently, lock-free statistical reads
        alignas(64) volatile UINT32 ulActiveCount; // Tracks live items. Volatile prevents register-caching UB on lock-free reads
        volatile LONG               lTrimCursor;   // Rotating shard cursor used by bounded Trim() on Shard[0]
    };

private:
    Shard* m_pShards;               // 64-byte aligned array representing the sharded cache architecture
    ULONG  m_ulShardCount;          // Total number of initialized shards. Guaranteed to be a power of 2
    UINT32 m_ulPromotionThreshold;  // Percentage threshold (0-100) determining how aggressively nodes are promoted to MRU

    // ------------------------------------------------------------------------
    // MixHash (128-bit Multiply-and-Fold / wyhash-style MUM mixer)
    // Applies a single-step 128-bit multiplication and fold to the input state:
    // computes a 64x64 -> 128-bit product against a 64-bit prime constant
    // (0x8bb84b93962eacc9ULL) and XOR-folds the upper and lower 64-bit halves.
    //
    // Replaces previous version's sequential SplitMix64 shift-multiply-shift
    // chain with native hardware multiplier intrinsics (_umul128 on x64, 
    // __umulh on ARM64), collapsing the dependency chain to just 2-3 instructions.
    //
    // Forces high-order entropy thoroughly into the lower bits to prevent
    // clustering across power-of-2 bucket and shard masks when handling sequential
    // IDs or weak keys. Pure register math with zero memory access makes it
    // safe to invoke at any IRQL (PASSIVE_LEVEL through HIGH_LEVEL).
    // ------------------------------------------------------------------------
    [[nodiscard]] __forceinline UINT64 MixHash(_In_ UINT64 State) noexcept
    {
        constexpr UINT64 kPrime = 0x8bb84b93962eacc9ULL;

    #if defined(_M_X64) || defined(_M_AMD64)
        UINT64 High;
        UINT64 Low = _umul128(State, kPrime, &High);
        return Low ^ High;

    #elif defined(_M_ARM64)
        UINT64 High = __umulh(State, kPrime);
        UINT64 Low = State * kPrime;
        return Low ^ High;

    #else
        #error "MixHash requires a 64-bit architecture (x64 or ARM64)."
    #endif
    }

// ------------------------------------------------------------------------
    // ComputeAlignOverhead (Internal)
    // Computes the minimum padding required to guarantee uAlign alignment for
    // an allocation of uPayloadBytes. ExAllocatePool2 and ExAllocatePool3
    // guarantee PAGE_SIZE alignment for requests >= PAGE_SIZE and
    // MEMORY_ALLOCATION_ALIGNMENT below PAGE_SIZE, eliminating wasted
    // trailing pages on page-multiple allocations.
    // ------------------------------------------------------------------------
    [[nodiscard]] static constexpr SIZE_T ComputeAlignOverhead(_In_ SIZE_T uPayloadBytes,
                                                               _In_ SIZE_T uAlign) noexcept
    {
        const SIZE_T uGuaranteedAlign = (uPayloadBytes >= PAGE_SIZE)
                                        ? PAGE_SIZE
                                        : MEMORY_ALLOCATION_ALIGNMENT;
        return (uAlign > uGuaranteedAlign) ? (uAlign - uGuaranteedAlign) : 0;
    }

    // ------------------------------------------------------------------------
    // AllocatePoolForNode (Internal)
    // Allocates NonPaged pool memory on the requested NUMA node with
    // MM_ANY_NODE_OK fallback, or fast-paths directly to ExAllocatePool2 when
    // explicit multi-node affinity is not required.
    // ------------------------------------------------------------------------
    [[nodiscard]] static PVOID AllocatePoolForNode(_In_ ULONG64 ulPoolFlags,
                                                   _In_ SIZE_T  uBytes,
                                                   _In_ USHORT  usTargetNode,
                                                   _In_ BOOLEAN bUseNumaAffinity) noexcept
    {
        PAGED_CODE();

        if (!bUseNumaAffinity)
        {
            return ExAllocatePool2(ulPoolFlags,
                                   uBytes,
                                   POOL_TAG);
        }

        POOL_EXTENDED_PARAMETER extendedParams = {};

        extendedParams.Type          = PoolExtendedParameterNumaNode;
        extendedParams.Optional      = 1;
        extendedParams.PreferredNode = static_cast<ULONG>(usTargetNode) | static_cast<ULONG>(MM_ANY_NODE_OK);

        return ExAllocatePool3(ulPoolFlags,
                               uBytes,
                               POOL_TAG,
                               &extendedParams,
                               1);
    }

    // ------------------------------------------------------------------------
    // NodeHasLocalNonPagedMemory (Internal)
    // Performs a strict single-page probe (without MM_ANY_NODE_OK) to verify
    // that usNode has local physical NonPaged RAM rather than being a
    // memoryless CPU-only node. Prevents memoryless nodes from silently
    // spilling their slabs onto Node 0 and skewing memory controller balance.
    // ------------------------------------------------------------------------
    [[nodiscard]] static BOOLEAN NodeHasLocalNonPagedMemory(_In_ USHORT usNode) noexcept
    {
        PAGED_CODE();

        POOL_EXTENDED_PARAMETER probeParams = {};

        probeParams.Type          = PoolExtendedParameterNumaNode;
        probeParams.Optional      = 0;
        probeParams.PreferredNode = static_cast<ULONG>(usNode);

        PVOID pProbe = ExAllocatePool3(POOL_FLAG_NON_PAGED | POOL_FLAG_UNINITIALIZED,
                                       PAGE_SIZE,
                                       POOL_TAG,
                                       &probeParams,
                                       1);
        if (pProbe) [[likely]]
        {
            ExFreePoolWithTag(pProbe, POOL_TAG);
            return TRUE;
        }

        return FALSE;
    }

    // ------------------------------------------------------------------------
    // UnlinkLru (Internal)
    // Severs a node from the doubly-linked LRU list using 32-bit indices.
    // Caller must hold the shard lock exclusively.
    // ------------------------------------------------------------------------
    __forceinline void UnlinkLru(_In_ Shard* __restrict pShardPtr,
                                 _In_ UINT32             ulIndex) noexcept
    {
        PAGED_CODE();

        UINT32 ulPrev = pShardPtr->pNodes[ulIndex].ulLruPrev;
        UINT32 ulNext = pShardPtr->pNodes[ulIndex].ulLruNext;

        if (ulPrev != INVALID_INDEX)
        {
            pShardPtr->pNodes[ulPrev].ulLruNext = ulNext;
        }
        else
        {
            pShardPtr->ulLruHead = ulNext;
        }

        if (ulNext != INVALID_INDEX)
        {
            pShardPtr->pNodes[ulNext].ulLruPrev = ulPrev;
        }
        else
        {
            pShardPtr->ulLruTail = ulPrev;
        }
    }

    // ------------------------------------------------------------------------
    // PushMru (Internal)
    // Inserts a node at the absolute front (Head) of the LRU list, marking 
    // it as the Most Recently Used item, and updates its Generation stamp.
    // Caller must hold the shard lock exclusively.
    // ------------------------------------------------------------------------
    __forceinline void PushMru(_In_ Shard* __restrict pShardPtr,
                               _In_ UINT32            ulIndex) noexcept
    {
        PAGED_CODE();

        pShardPtr->ullGeneration++;
        pShardPtr->pNodes[ulIndex].ullLastPromoted = pShardPtr->ullGeneration;

        pShardPtr->pNodes[ulIndex].ulLruPrev = INVALID_INDEX;
        pShardPtr->pNodes[ulIndex].ulLruNext = pShardPtr->ulLruHead;

        if (pShardPtr->ulLruHead != INVALID_INDEX) [[likely]]
        {
            pShardPtr->pNodes[pShardPtr->ulLruHead].ulLruPrev = ulIndex;
        }

        pShardPtr->ulLruHead = ulIndex;

        // If the list was empty, this node is both the Head and the Tail
        if (pShardPtr->ulLruTail == INVALID_INDEX) [[unlikely]]
        {
            pShardPtr->ulLruTail = ulIndex;
        }
    }

    // ------------------------------------------------------------------------
    // RemoveFromHashChain (Internal)
    // Removes a node from the singly-linked hash collision chain.
    // Caller must hold the shard lock exclusively.
    // ------------------------------------------------------------------------
    void RemoveFromHashChain(_In_ Shard* __restrict pShardPtr,
                             _In_ UINT32            ulIndex) noexcept
    {
        PAGED_CODE();
        
        UINT32 ulBucketIdx = static_cast<UINT32>(pShardPtr->pNodes[ulIndex].ullHash & pShardPtr->ulBucketMask);

        UINT32 ulCurr = pShardPtr->pulBuckets[ulBucketIdx];
        UINT32 ulPrev = INVALID_INDEX;

        while (ulCurr != INVALID_INDEX)
        {
            if (ulCurr == ulIndex) [[likely]]
            {
                if (ulPrev == INVALID_INDEX)
                {
                    pShardPtr->pulBuckets[ulBucketIdx] = pShardPtr->pNodes[ulCurr].ulHashNext;
                }
                else
                {
                    pShardPtr->pNodes[ulPrev].ulHashNext = pShardPtr->pNodes[ulCurr].ulHashNext;
                }
                break;
            }

            ulPrev = ulCurr;
            ulCurr = pShardPtr->pNodes[ulCurr].ulHashNext;
        }
    }

public:
    CLruHashTable() noexcept : m_pShards(NULL),
                               m_ulShardCount(0),
                               m_ulPromotionThreshold(0)
    {
        PAGED_CODE();
    }

    // Disable copying to prevent shallow-pointer double-free BugChecks
    CLruHashTable(const CLruHashTable&)            = delete;
    CLruHashTable& operator=(const CLruHashTable&) = delete;

    // Enable safe move semantics
    CLruHashTable(CLruHashTable&& Other) noexcept : m_pShards(Other.m_pShards),
                                                    m_ulShardCount(Other.m_ulShardCount),
                                                    m_ulPromotionThreshold(Other.m_ulPromotionThreshold)
    {
        PAGED_CODE();

        Other.m_pShards              = NULL;
        Other.m_ulShardCount         = 0;
        Other.m_ulPromotionThreshold = 0;
    }

    CLruHashTable& operator=(CLruHashTable&& Other) noexcept
    {
        PAGED_CODE();

        if (this != &Other)
        {
            Cleanup();

            m_pShards              = Other.m_pShards;
            m_ulShardCount         = Other.m_ulShardCount;
            m_ulPromotionThreshold = Other.m_ulPromotionThreshold;

            Other.m_pShards              = NULL;
            Other.m_ulShardCount         = 0;
            Other.m_ulPromotionThreshold = 0;
        }

        return *this;
    }

    ~CLruHashTable() noexcept
    {
        PAGED_CODE();
        Cleanup();
    }

    // ------------------------------------------------------------------------
    // Initialize
    // Allocates non-paged pool memory for the hash table array. Dynamically 
    // calculates shard count based on active processor cores to avoid 
    // cache-line ping-pong under heavy loads. Discovers active, memory-backed
    // NUMA nodes (filtering out memoryless CPU-only nodes), partitions shards
    // into contiguous per-node ranges for optimal Trim/Enumerate DTLB locality,
    // and allocates bounded NonPaged Mega-Blocks (up to 16 MB per slab, with
    // adaptive halving fallback down to 1 shard under pool fragmentation)
    // bound to each node with MM_ANY_NODE_OK fallback. Ensures strict
    // max(64, alignof(LruNode)) alignment without wasting trailing pages on
    // page-multiple allocations, and precomputes age thresholds.
    // 
    // The shard metadata array AND the mega-blocks are exclusively allocated
    // from non-paged pool memory. This guarantees the cache remains memory-resident,
    // avoiding expensive disk I/O page faults while locks are held.
    // ------------------------------------------------------------------------
    NTSTATUS Initialize(_In_ SIZE_T uTotalEntries,
                        _In_ UINT32 ulPromotionThreshold = 0) noexcept
    {
        PAGED_CODE();

        Cleanup();

        // Prevent absolute arithmetic overflow on massive capacity requests
        if (uTotalEntries > (~(SIZE_T)0 / sizeof(LruNode))) [[unlikely]]
        {
            return STATUS_INVALID_PARAMETER;
        }

        // Clamp threshold to a valid 0-100 percentage range
        if (ulPromotionThreshold > 100) [[unlikely]]
        {
            ulPromotionThreshold = 100;
        }

        m_ulPromotionThreshold = ulPromotionThreshold;

        ULONG ulNumProcs = KeQueryActiveProcessorCountEx(ALL_PROCESSOR_GROUPS);
        if (ulNumProcs == 0) [[unlikely]]
        {
            ulNumProcs = 1;
        }

        // Aggressive dispersion for massive core counts (clamped to 4096 before shift loop)
        constexpr ULONG ulMaxShards        = 4096;
        constexpr ULONG ulMinItemsPerShard = 64;

        ULONG  ulTargetShards         = (ulNumProcs > (ulMaxShards / 32)) ? ulMaxShards : (ulNumProcs * 32);
        SIZE_T uRawMaxShards          = uTotalEntries / ulMinItemsPerShard;
        ULONG  ulMaxShardsForCapacity = (uRawMaxShards > ulMaxShards) ? ulMaxShards : static_cast<ULONG>(uRawMaxShards);

        // Absolute fallback for legitimately tiny tables (e.g., uTotalEntries < 64).
        // This forces tiny tables into a single shard, completely preventing 
        // hash-clustering evictions.
        if (ulMaxShardsForCapacity == 0) [[unlikely]]
        {
            ulMaxShardsForCapacity = 1;
        }

        // Clamp our hardware target to our capacity reality
        if (ulTargetShards > ulMaxShardsForCapacity)
        {
            ulTargetShards = ulMaxShardsForCapacity;
        }

        m_ulShardCount = 1;

        // We round DOWN to the nearest power of 2 here
        while ((m_ulShardCount << 1) <= ulTargetShards)
        {
            m_ulShardCount <<= 1;
        }

        // Prevent unrealistic capacity requests
        if ((uTotalEntries / m_ulShardCount) >= (INVALID_INDEX - 1)) [[unlikely]]
        {
            m_ulShardCount = 0;
            return STATUS_INVALID_PARAMETER;
        }

        // Non-Paged Pool Allocation.
        // Zero-initialized (no POOL_FLAG_UNINITIALIZED) so partial-init Cleanup() sees NULL pointers.
        // ExAllocatePool2 natively prefers the calling processor's local NUMA node with closest-node
        // fallback and guarantees PAGE_SIZE alignment for >= PAGE_SIZE requests (zero padding waste).
        const SIZE_T uShardsPayload   = sizeof(Shard) * static_cast<SIZE_T>(m_ulShardCount);
        const SIZE_T uShardsAlignPad  = ComputeAlignOverhead(uShardsPayload, alignof(Shard));
        const SIZE_T uShardsAllocSize = uShardsPayload + uShardsAlignPad;

        PVOID pRawShardsBlock = ExAllocatePool2(POOL_FLAG_NON_PAGED,
                                                uShardsAllocSize,
                                                POOL_TAG);
        if (!pRawShardsBlock) [[unlikely]]
        {
            m_ulShardCount = 0;
            return STATUS_INSUFFICIENT_RESOURCES;
        }

        // Shift the raw Shard array pointer to the next absolute 64-byte boundary
        constexpr UINT_PTR uShardAlignMask = alignof(Shard) - 1;
        UINT_PTR uShardPtr = reinterpret_cast<UINT_PTR>(pRawShardsBlock);
        uShardPtr = (uShardPtr + uShardAlignMask) & ~uShardAlignMask;
        m_pShards = reinterpret_cast<Shard*>(uShardPtr);

        m_pShards[0].pRawShardsBlock = pRawShardsBlock;

        SIZE_T uRawCapacityPerShard = (uTotalEntries + m_ulShardCount - 1) / m_ulShardCount;

        // Must be strictly less than INVALID_INDEX (0xFFFFFFFF) because 
        // INVALID_INDEX is used as the linked-list termination marker.
        if (uRawCapacityPerShard >= INVALID_INDEX) [[unlikely]]
        {
            Cleanup();
            return STATUS_INVALID_PARAMETER;
        }

        UINT32 ulCapacityPerShard = static_cast<UINT32>(uRawCapacityPerShard);

        // Absolute floor to prevent zero-capacity configuration bugs on microscopic tables
        if (ulCapacityPerShard < 8) [[unlikely]]
        {
            ulCapacityPerShard = 8;
        }

        UINT32 ulBucketCountPerShard = 1;

        while (ulBucketCountPerShard < ulCapacityPerShard && ulBucketCountPerShard != 0x80000000)
        {
            ulBucketCountPerShard <<= 1;
        }

        // Enforce the stricter of 64 bytes and alignof(LruNode) so over-aligned TKey is never misaligned
        constexpr SIZE_T uBlockAlign     = (alignof(LruNode) > 64) ? alignof(LruNode) : 64;
        constexpr SIZE_T uBlockAlignMask = uBlockAlign - 1;

        if (ulBucketCountPerShard > (~(SIZE_T)0 - uBlockAlign) / sizeof(UINT32)) [[unlikely]]
        {
            Cleanup();
            return STATUS_INVALID_PARAMETER;
        }

        // Calculate bucket size and pad it to uBlockAlign for relative alignment of pNodes
        SIZE_T uBucketBytesPerShard = sizeof(UINT32) * static_cast<SIZE_T>(ulBucketCountPerShard);
        uBucketBytesPerShard = (uBucketBytesPerShard + uBlockAlignMask) & ~uBlockAlignMask;

        if (ulCapacityPerShard > (~(SIZE_T)0 - uBucketBytesPerShard - uBlockAlign) / sizeof(LruNode)) [[unlikely]]
        {
            Cleanup();
            return STATUS_INVALID_PARAMETER;
        }

        SIZE_T uNodeBytesPerShard = sizeof(LruNode) * static_cast<SIZE_T>(ulCapacityPerShard);
        SIZE_T uShardStride       = (uBucketBytesPerShard + uNodeBytesPerShard + uBlockAlignMask) & ~uBlockAlignMask;

        // To avoid "if (threshold == 0)" branches from the Lookup hot-path, 
        // we map the percentage to an absolute generation delta 
        UINT64 ullPrecomputedThresholdAge;

        if (m_ulPromotionThreshold == 0)
        {
            // 0% Safe Zone (Strict LRU): Age is always >= 0. Triggers immediate promotion
            ullPrecomputedThresholdAge = 0;
        }
        else if (m_ulPromotionThreshold == 100)
        {
            // 100% Safe Zone (FIFO): ullAge will never exceed _UI64_MAX. Completely halts promotion
            ullPrecomputedThresholdAge = _UI64_MAX;
        }
        else
        {
            // Standard Threshold: Calculate relative distance in the LRU queue
            ullPrecomputedThresholdAge = ((UINT64)ulCapacityPerShard * m_ulPromotionThreshold) / 100;
        }

        // Map Active NUMA Topology.
        // Skip topology probing on single-node (non-NUMA) systems or single-shard tables,
        // letting ExAllocatePool2 allocate directly from the calling processor's local node.
        const USHORT usHighestNode    = KeQueryHighestNodeNumber();
        const ULONG  ulMaxNodes       = static_cast<ULONG>(usHighestNode) + 1;
        BOOLEAN      bUseNumaAffinity = (usHighestNode > 0) && (m_ulShardCount > 1);

        // Stack-backed buffers avoid temporary heap allocations on <= 64-node systems
        // (covers all standard Windows pool topologies; falls back to paged pool if > 64).
        constexpr ULONG kStackNodeLimit = 64;
        USHORT          StackActiveNodes[kStackNodeLimit];
        USHORT          StackMemoryNodes[kStackNodeLimit];
        USHORT*         pusHeapNodes      = NULL;
        USHORT*         pusTargetNodes    = NULL;
        ULONG           ulTargetNodeCount = 1;

        if (bUseNumaAffinity)
        {
            USHORT* pusActiveNodes = StackActiveNodes;
            USHORT* pusMemoryNodes = StackMemoryNodes;

            if (ulMaxNodes > kStackNodeLimit) [[unlikely]]
            {
                pusHeapNodes = static_cast<USHORT*>(ExAllocatePool2(POOL_FLAG_PAGED | POOL_FLAG_UNINITIALIZED,
                                                                    ulMaxNodes * 2 * sizeof(USHORT),
                                                                    POOL_TAG));
                if (pusHeapNodes)
                {
                    pusActiveNodes = pusHeapNodes;
                    pusMemoryNodes = pusHeapNodes + ulMaxNodes;
                }
                else
                {
                    pusActiveNodes = NULL;
                    pusMemoryNodes = NULL;
                }
            }

            if (pusActiveNodes) [[likely]]
            {
                ULONG ulActiveNodeCount = 0;
                ULONG ulMemoryNodeCount = 0;

                for (ULONG ulNode = 0; ulNode < ulMaxNodes; ++ulNode)
                {
                    GROUP_AFFINITY Affinity = {};
                    KeQueryNodeActiveAffinity(static_cast<USHORT>(ulNode), &Affinity, NULL);

                    // Verify the node actually has active processors assigned to it
                    if (Affinity.Mask != 0)
                    {
                        const USHORT usNode = static_cast<USHORT>(ulNode);
                        pusActiveNodes[ulActiveNodeCount++] = usNode;

                        // Filter out memoryless CPU-only nodes so they don't skew Node 0
                        if (NodeHasLocalNonPagedMemory(usNode))
                        {
                            pusMemoryNodes[ulMemoryNodeCount++] = usNode;
                        }
                    }
                }

                if (ulMemoryNodeCount > 0) [[likely]]
                {
                    pusTargetNodes    = pusMemoryNodes;
                    ulTargetNodeCount = ulMemoryNodeCount;
                }
                else if (ulActiveNodeCount > 0)
                {
                    // Fallback to all CPU-active nodes if strict memory probes failed
                    // (e.g., transient memory pressure or Driver Verifier Special Pool)
                    pusTargetNodes    = pusActiveNodes;
                    ulTargetNodeCount = ulActiveNodeCount;
                }
                else
                {
                    // If OS returned 0 active nodes, fall back to identity node indices
                    ulTargetNodeCount = ulMaxNodes;
                }
            }
            else
            {
                // If paged topology buffer allocation failed, fall back to identity node indices
                ulTargetNodeCount = ulMaxNodes;
            }

            // If only a single RAM-backed node exists and matches the current processor's node,
            // fast-path directly to ExAllocatePool2
            if (ulTargetNodeCount == 1 && pusTargetNodes &&
                pusTargetNodes[0] == KeGetCurrentNodeNumber())
            {
                bUseNumaAffinity = FALSE;
            }
        }

        // Allocate bounded contiguous NonPaged Mega-Blocks per target NUMA node and slice
        // shards out of them (reduces segment page rounding waste and improves DTLB locality).
        // Capping slabs at 16 MB preserves 2 MB large-page density while preventing big-pool /
        // system-PTE fragmentation and allowing graceful per-chunk spillover under pressure.
        constexpr SIZE_T kMaxChunkBytes      = 16ULL * 1024ULL * 1024ULL;
        const ULONG      ulMaxShardsPerChunk =
            (uShardStride >= kMaxChunkBytes) ? 1UL : static_cast<ULONG>(kMaxChunkBytes / uShardStride);

        // Assign contiguous shard ranges per NUMA node: preserves identical uniform load under
        // MixHash() on Lookup/Add/Remove while giving Trim/Enumerate/Cleanup linear DTLB locality.
        const ULONG ulActiveMegaBlocks  = (m_ulShardCount < ulTargetNodeCount) ? m_ulShardCount : ulTargetNodeCount;
        const ULONG ulBaseShardsPerNode = m_ulShardCount / ulActiveMegaBlocks;
        const ULONG ulRemainderShards   = m_ulShardCount % ulActiveMegaBlocks;

        ULONG ulShardCursor = 0;

        for (ULONG ulNodeSlot = 0; ulNodeSlot < ulActiveMegaBlocks; ++ulNodeSlot)
        {
            const USHORT usTargetNode   = pusTargetNodes ? pusTargetNodes[ulNodeSlot] : static_cast<USHORT>(ulNodeSlot);
            const ULONG  ulShardsOnNode = ulBaseShardsPerNode + ((ulNodeSlot < ulRemainderShards) ? 1UL : 0UL);

            ULONG ulShardsRemaining = ulShardsOnNode;
            ULONG ulDesiredChunk    = (ulShardsRemaining < ulMaxShardsPerChunk) ? ulShardsRemaining : ulMaxShardsPerChunk;

            while (ulShardsRemaining > 0)
            {
                ULONG    ulChunkShards   = (ulShardsRemaining < ulDesiredChunk) ? ulShardsRemaining : ulDesiredChunk;
                PVOID    pRawBlock       = NULL;
                SIZE_T   uChunkAllocSize = 0;
                NTSTATUS ntFailStatus    = STATUS_INSUFFICIENT_RESOURCES;

                // Adaptive halving fallback: if a large contiguous slab fails due to pool/PTE
                // fragmentation, shrink the chunk size down toward 1 shard before giving up.
                for (;;)
                {
                    const SIZE_T uChunkPayload = uShardStride * static_cast<SIZE_T>(ulChunkShards);
                    const SIZE_T uChunkAlign   = ComputeAlignOverhead(uChunkPayload, uBlockAlign);

                    if (uChunkPayload > (~(SIZE_T)0 - uChunkAlign)) [[unlikely]]
                    {
                        if (ulChunkShards > 1)
                        {
                            ulChunkShards >>= 1;
                            continue;
                        }

                        ntFailStatus = STATUS_INVALID_PARAMETER;
                        break;
                    }

                    uChunkAllocSize = uChunkPayload + uChunkAlign;
                    pRawBlock       = AllocatePoolForNode(POOL_FLAG_NON_PAGED | POOL_FLAG_UNINITIALIZED,
                                                          uChunkAllocSize,
                                                          usTargetNode,
                                                          bUseNumaAffinity);
                    if (pRawBlock || ulChunkShards == 1) [[likely]]
                    {
                        break;
                    }

                    ulChunkShards >>= 1;
                }

                if (!pRawBlock) [[unlikely]]
                {
                    if (pusHeapNodes)
                    {
                        ExFreePoolWithTag(pusHeapNodes, POOL_TAG);
                    }

                    Cleanup();
                    return ntFailStatus;
                }

                // Reuse the smaller working chunk size for subsequent slabs on this node
                if (ulChunkShards < ulDesiredChunk) [[unlikely]]
                {
                    ulDesiredChunk = ulChunkShards;
                }

                // Record Mega-Block chunk ownership on the first shard mapped to this slab
                m_pShards[ulShardCursor].pRawMemoryBlock  = pRawBlock;
                m_pShards[ulShardCursor].szAllocationSize = uChunkAllocSize;

                // Shift the raw pointer to the next absolute uBlockAlign boundary
                UINT_PTR uSlicePtr = reinterpret_cast<UINT_PTR>(pRawBlock);
                uSlicePtr = (uSlicePtr + uBlockAlignMask) & ~static_cast<UINT_PTR>(uBlockAlignMask);

                for (ULONG ulOffset = 0; ulOffset < ulChunkShards; ++ulOffset)
                {
                    const ULONG ulIdx = ulShardCursor + ulOffset;

                    m_pShards[ulIdx].pulBuckets = reinterpret_cast<UINT32*>(uSlicePtr);
                    m_pShards[ulIdx].pNodes     = reinterpret_cast<LruNode*>(uSlicePtr + uBucketBytesPerShard);

                    // Initialize all buckets to INVALID_INDEX (empty)
                    RtlFillMemory(m_pShards[ulIdx].pulBuckets,
                                  uBucketBytesPerShard,
                                  0xFF);

                    ExInitializePushLock(&m_pShards[ulIdx].lockPush);

                    m_pShards[ulIdx].ulCapacity      = ulCapacityPerShard;
                    m_pShards[ulIdx].ulBucketMask    = ulBucketCountPerShard - 1;
                    m_pShards[ulIdx].ulActiveCount   = 0;
                    m_pShards[ulIdx].ulLruHead       = INVALID_INDEX;
                    m_pShards[ulIdx].ulLruTail       = INVALID_INDEX;
                    m_pShards[ulIdx].ulFreeHead      = 0;
                    m_pShards[ulIdx].ullGeneration   = 0;
                    m_pShards[ulIdx].ullThresholdAge = ullPrecomputedThresholdAge;

                    for (UINT32 ulNodeIdx = 0; ulNodeIdx < ulCapacityPerShard - 1; ++ulNodeIdx)
                    {
                        m_pShards[ulIdx].pNodes[ulNodeIdx].ulHashNext = ulNodeIdx + 1;
                    }

                    m_pShards[ulIdx].pNodes[ulCapacityPerShard - 1].ulHashNext = INVALID_INDEX;

                    uSlicePtr += uShardStride;
                }

                ulShardCursor     += ulChunkShards;
                ulShardsRemaining -= ulChunkShards;
            }
        }

        // Clean up the temporary active node map array
        if (pusHeapNodes) [[unlikely]]
        {
            ExFreePoolWithTag(pusHeapNodes, POOL_TAG);
        }

        return STATUS_SUCCESS;
    }

    // ------------------------------------------------------------------------
    // GetTotalMemoryUsage
    // Calculates the total heap memory currently allocated by the hash 
    // table and its internal structures. This method does not acquire any 
    // locks. Its goal is to provide approximate/statistical information for 
    // telemetry, prioritizing zero-contention over strict synchronization.
    // ------------------------------------------------------------------------
    [[nodiscard]]
    SIZE_T GetTotalMemoryUsage() const noexcept
    {
        PAGED_CODE();

        if (!m_pShards) [[unlikely]]
        {
            return 0;
        }

        const SIZE_T uShardsPayload = sizeof(Shard) * static_cast<SIZE_T>(m_ulShardCount);
        SIZE_T       uTotalBytes = uShardsPayload + ComputeAlignOverhead(uShardsPayload, alignof(Shard));        

        for (ULONG ulIdx = 0; ulIdx < m_ulShardCount; ++ulIdx)
        {
            uTotalBytes += m_pShards[ulIdx].szAllocationSize;
        }

        return uTotalBytes;
    }

    // ------------------------------------------------------------------------
    // GetTotalItemCount
    // Provides an approximate, statistical snapshot of the global item count.
    // This method does not acquire any locks; it aggregates relaxed atomic 
    // reads across all shards. Its goal is to provide fast, lock-free 
    // telemetry without interrupting concurrent foreground I/O operations.
    // ------------------------------------------------------------------------
    [[nodiscard]]
    SIZE_T GetTotalItemCount() const noexcept
    {
        PAGED_CODE();

        if (!m_pShards) [[unlikely]]
        {
            return 0;
        }

        SIZE_T uTotalItems = 0;

        for (ULONG ulIdx = 0; ulIdx < m_ulShardCount; ++ulIdx)
        {
            // Lock-free statistical read. 32-bit reads are natively atomic on modern processors.
            uTotalItems += m_pShards[ulIdx].ulActiveCount;
        }

        return uTotalItems;
    }

    // ------------------------------------------------------------------------
    // Cleanup
    // Traverses all valid nodes, calls explicit destructors for keys, and 
    // safely releases all TValue references before freeing the mega-blocks.
    // Runs in two passes so all shards sharing a NUMA Mega-Block are destroyed
    // before any Mega-Block is unmapped.
    // 
    // WARNING: This method performs NO synchronization. Calling Cleanup() or 
    // destructing the table while ANY threads are actively executing Add, 
    // Lookup, Remove, or Trim will result in a fatal system Bug Check 
    // (e.g., invalid pool access or use-after-free). The caller is strictly 
    // responsible for quiescing all concurrent access prior to destruction. 
    // ------------------------------------------------------------------------
    void Cleanup() noexcept
    {
        PAGED_CODE();

        if (m_pShards) [[likely]]
        {
            PVOID pRawShardsBlock = m_pShards[0].pRawShardsBlock;

            // Pass 1: Destroy all active keys and release values while all Mega-Blocks remain mapped
            for (ULONG ulIdx = 0; ulIdx < m_ulShardCount; ++ulIdx)
            {
                if (m_pShards[ulIdx].pNodes) [[likely]]
                {
                    UINT32 ulCurr = m_pShards[ulIdx].ulLruHead;

                    // Traverse the active LRU chain to destroy lingering objects.
                    // Locks are not required here because teardown assumes exclusive access.
                    while (ulCurr != INVALID_INDEX)
                    {
                        UINT32 ulNext = m_pShards[ulIdx].pNodes[ulCurr].ulLruNext;

                        if (ulNext != INVALID_INDEX) [[likely]]
                        {
                            CACHE_PREFETCH(&m_pShards[ulIdx].pNodes[ulNext]);
                        }

                        m_pShards[ulIdx].pNodes[ulCurr].GetKey().~TKey();

                        if (m_pShards[ulIdx].pNodes[ulCurr].pValue) [[likely]]
                        {
                            m_pShards[ulIdx].pNodes[ulCurr].pValue->Release();
                            m_pShards[ulIdx].pNodes[ulCurr].pValue = NULL;
                        }

                        ulCurr = ulNext;
                    }
                }
            }

            // Pass 2: Free each per-NUMA-node Mega-Block once
            for (ULONG ulIdx = 0; ulIdx < m_ulShardCount; ++ulIdx)
            {
                if (m_pShards[ulIdx].pRawMemoryBlock)
                {
                    ExFreePoolWithTag(m_pShards[ulIdx].pRawMemoryBlock,
                                      POOL_TAG);
                }
            }

            if (pRawShardsBlock) [[likely]]
            {
                ExFreePoolWithTag(pRawShardsBlock,
                                  POOL_TAG);
            }

            m_pShards = NULL;
        }

        m_ulShardCount = 0;
    }

    // ------------------------------------------------------------------------
    // Add    
    // Provides O(1) expected insertion time. If the target shard is at capacity, 
    // it enforces limits by evicting the current Least Recently Used (LRU) tail. 
    // To maintain maximum foreground responsiveness and prevent deadlocks, all 
    // expensive operations (non-trivial Key destruction/copy and Value Release)
    // occur strictly OUTSIDE the critical section lock. Small trivial keys
    // complete free-list inserts and full-table evictions in one push-lock.
    //
    // Collision & Overwrite Semantics:
    // - KeepIfExists: Acts as a thread-safe "Get-Or-Add". If the key already exists, 
    //   the table is untouched, and the function returns false.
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
    BOOLEAN Add(_In_      const TKey& __restrict tKey,
                _In_      TValue*     __restrict pInValue,
                _Out_opt_ TValue**    __restrict ppOutExistingValue = NULL,
                _In_      AddAction   Action                        = AddAction::KeepIfExists) noexcept
    {
        PAGED_CODE();

        if (pInValue == NULL || !m_pShards) [[unlikely]]
        {
            if (ppOutExistingValue != NULL) [[unlikely]]
            {
                *ppOutExistingValue = NULL;
            }
            return FALSE;
        }

        UINT64 ullHash  = THasher::ComputeHash(tKey);
        UINT64 ullMixed = MixHash(ullHash);
        
        ULONG  ulShardIdx = (ULONG)(ullMixed & (m_ulShardCount - 1));                
        Shard* pShard     = &m_pShards[ulShardIdx];

        UINT32 ulBucketIdx = (UINT32)(ullHash & pShard->ulBucketMask);

        // Track the node we cleaned across loop iterations to prevent steal/livelock
        UINT32 ulReservedIdx = INVALID_INDEX;

        while (TRUE)
        {
            // Overlap bucket head DRAM/L3 fetch with the out-of-line push-lock acquire
            CACHE_PREFETCH(&pShard->pulBuckets[ulBucketIdx]);

            KeEnterCriticalRegion();
            ExAcquirePushLockExclusive(&pShard->lockPush);

            UINT32 ulCurr = pShard->pulBuckets[ulBucketIdx];

            // 1. Check if the key already exists (Collision path)
            while (ulCurr != INVALID_INDEX)
            {
                if (pShard->pNodes[ulCurr].ullHash == ullHash &&
                    static_cast<const TKey&>(pShard->pNodes[ulCurr].GetKey()) == tKey) [[unlikely]]
                {
                    TValue* pValueToRelease = NULL;

                    // If Key already exists. 
                    // Either return the existing value or replace it based on the Action.
                    if (Action == AddAction::KeepIfExists)
                    {
                        if (ppOutExistingValue != NULL) [[unlikely]]
                        {
                            if (pShard->pNodes[ulCurr].pValue) [[likely]]
                            {
                                pShard->pNodes[ulCurr].pValue->AddRef();
                            }

                            *ppOutExistingValue = pShard->pNodes[ulCurr].pValue;
                        }
                    }
                    else
                    {
                        pValueToRelease = pShard->pNodes[ulCurr].pValue;
                        pShard->pNodes[ulCurr].pValue = pInValue;
                        pInValue->AddRef();

                        // If caller wants the evicted value, transfer ownership
                        if (ppOutExistingValue != NULL) [[unlikely]]
                        {
                            *ppOutExistingValue = pValueToRelease;
                            pValueToRelease = NULL; // Caller is now responsible for calling Release()
                        }
                    }

                    if (ulCurr != pShard->ulLruHead) [[likely]]
                    {
                        UnlinkLru(pShard, ulCurr);
                        PushMru(pShard, ulCurr);
                    }

                    // Reclaim unused reserved node under the existing lock if TKey dtor is trivial
                    if constexpr (kTrivialKeyDtor)
                    {
                        if (ulReservedIdx != INVALID_INDEX)
                        {
                            pShard->pNodes[ulReservedIdx].ulHashNext = pShard->ulFreeHead;
                            pShard->ulFreeHead = ulReservedIdx;
                            ulReservedIdx = INVALID_INDEX;
                        }
                    }

                    // Drop the pushlock immediately before executing arbitrary destructors or releases
                    ExReleasePushLockExclusive(&pShard->lockPush);
                    KeLeaveCriticalRegion();

                    if (pValueToRelease)
                    {
                        pValueToRelease->Release();
                    }

                    // Handle the unused, pre-allocated node completely outside the critical section
                    if constexpr (!kTrivialKeyDtor)
                    {
                        if (ulReservedIdx != INVALID_INDEX)
                        {
                            // Destruct the out-of-lock duplicate key because we didn't end up using it
                            pShard->pNodes[ulReservedIdx].GetKey().~TKey();

                            // Relock briefly to return the clean node to the FreeList
                            KeEnterCriticalRegion();
                            ExAcquirePushLockExclusive(&pShard->lockPush);

                            pShard->pNodes[ulReservedIdx].ulHashNext = pShard->ulFreeHead;
                            pShard->ulFreeHead = ulReservedIdx;

                            ExReleasePushLockExclusive(&pShard->lockPush);
                            KeLeaveCriticalRegion();
                        }
                    }

                    return (Action == AddAction::ReplaceIfExists) ? TRUE : FALSE;
                }

                ulCurr = pShard->pNodes[ulCurr].ulHashNext;
            }

            // 2. Cache Miss - Procure a new node
            UINT32  ulTargetIdx   = INVALID_INDEX;
            TValue* pEvictedValue = NULL;

            if (ulReservedIdx != INVALID_INDEX)
            {
                // Fast Path A: We brought our own clean node from a previous loop iteration!
                ulTargetIdx   = ulReservedIdx;
                ulReservedIdx = INVALID_INDEX;
                
                pShard->ulActiveCount = pShard->ulActiveCount + 1;
            }
            else if (pShard->ulFreeHead != INVALID_INDEX) [[likely]]
            {
                // Fast Path B: Cache has unused capacity. Pop from the Free List.
                ulTargetIdx        = pShard->ulFreeHead;
                pShard->ulFreeHead = pShard->pNodes[ulTargetIdx].ulHashNext;

                if constexpr (kTrivialKeyCopy)
                {
                    // Small trivial copy executes in-place under the existing lock (1 lock, 1 scan)
                    new (pShard->pNodes[ulTargetIdx].KeyStorage) TKey(tKey);
                    pShard->ulActiveCount = pShard->ulActiveCount + 1;
                }
                else
                {
                    // Drop the pushlock completely before executing a non-trivial or large TKey copy
                    ExReleasePushLockExclusive(&pShard->lockPush);
                    KeLeaveCriticalRegion();

                    new (pShard->pNodes[ulTargetIdx].KeyStorage) TKey(tKey);
                    ulReservedIdx = ulTargetIdx;

                    continue;
                }
            }
            else [[unlikely]]
            {
                // Slow Path: Cache is full. Evict the LRU Tail.
                ulTargetIdx = pShard->ulLruTail;

                if (ulTargetIdx == INVALID_INDEX) [[unlikely]]
                {
                    // Extreme Contention Edge Case: All nodes are currently "in-flight" 
                    // being destructed by other threads. Drop the lock and yield the CPU.
                    ExReleasePushLockExclusive(&pShard->lockPush);
                    KeLeaveCriticalRegion();

                    if (KeGetCurrentIrql() == PASSIVE_LEVEL)
                    {
                        // Yield timeslice immediately without waiting for a 15.6ms timer tick
                        LARGE_INTEGER yieldTimeout;
                        yieldTimeout.QuadPart = 0;
                        KeDelayExecutionThread(KernelMode, FALSE, &yieldTimeout);
                    }
                    else
                    {
                        YieldProcessor();
                    }

                    continue;
                }

                RemoveFromHashChain(pShard, ulTargetIdx);
                UnlinkLru(pShard, ulTargetIdx);

                pEvictedValue = pShard->pNodes[ulTargetIdx].pValue;

                if constexpr (kTrivialKeyDtor && kTrivialKeyCopy)
                {
                    // Repurpose slot in-place under the existing lock (ulActiveCount net delta is 0);
                    // Step 3 links the new entry and drops the lock before calling pEvictedValue->Release().
                    new (pShard->pNodes[ulTargetIdx].KeyStorage) TKey(tKey);
                }
                else
                {
                    // Clear Value first to hide this node from concurrent Lookups
                    pShard->pNodes[ulTargetIdx].pValue = NULL;                
                    pShard->ulActiveCount = pShard->ulActiveCount - 1;

                    ExReleasePushLockExclusive(&pShard->lockPush);
                    KeLeaveCriticalRegion();

                    // Destruct Key and Value OUTSIDE the lock to prevent deadlocks
                    pShard->pNodes[ulTargetIdx].GetKey().~TKey();

                    if (pEvictedValue) [[likely]]
                    {
                        pEvictedValue->Release();
                    }

                    // Construct and initialize key copy completely outside of the pushlock constraint
                    new (pShard->pNodes[ulTargetIdx].KeyStorage) TKey(tKey);
                    ulReservedIdx = ulTargetIdx;

                    continue;
                }
            }

            // 3. Set metadata FIRST and only link the node LAST to prevent 
            // Lookup() from seeing an inconsistent or half-constructed node.
            pShard->pNodes[ulTargetIdx].ullHash = ullHash;
            pShard->pNodes[ulTargetIdx].pValue  = pInValue;
            pInValue->AddRef();

            // Link into the hash chain and LRU MRU list ONLY after the node 
            // is completely ready for a Lookup() thread to find.
            pShard->pNodes[ulTargetIdx].ulHashNext = pShard->pulBuckets[ulBucketIdx];
            pShard->pulBuckets[ulBucketIdx]        = ulTargetIdx;

            PushMru(pShard, ulTargetIdx);

            ExReleasePushLockExclusive(&pShard->lockPush);
            KeLeaveCriticalRegion();

            // Release evicted payload strictly outside the pushlock (single-lock eviction path)
            if (pEvictedValue) [[unlikely]]
            {
                pEvictedValue->Release();
            }

            if (ppOutExistingValue != NULL) [[unlikely]]
            {
                *ppOutExistingValue = NULL;
            }

            return TRUE;
        }
    }

    // ------------------------------------------------------------------------
    // Lookup
    // Fast-path lookup using an exclusive lock. 
    // 
    // ARCHITECTURAL NOTE ON EXCLUSIVE LOCKING:
    // Counter-intuitively, this method acquires an EXCLUSIVE push lock immediately 
    // rather than a SHARED lock, even for highly read-skewed workloads. 
    // Because the critical section is microscopic (a few array index lookups and 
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
    // instructions and generates more NUMA interconnect traffic (cache line bouncing 
    // from atomic reader-count updates) than simply locking the code exclusively 
    // from the start. An exclusive lock guarantees immediate, branchless, in-place 
    // promotion without the hazard overhead.
    // ------------------------------------------------------------------------
    [[nodiscard]]
    BOOLEAN Lookup(_In_  const TKey& __restrict tKey,
                   _Out_ TValue*&    __restrict pOutValue) noexcept
    {
        PAGED_CODE();

        if (!m_pShards) [[unlikely]]
        {
            pOutValue = NULL;
            return FALSE;
        }

        UINT64 ullHash  = THasher::ComputeHash(tKey);
        UINT64 ullMixed = MixHash(ullHash);

        ULONG  ulShardIdx = (ULONG)(ullMixed & (m_ulShardCount - 1));
        Shard* pShard     = &m_pShards[ulShardIdx];

        UINT32 ulBucketIdx = (UINT32)(ullHash & pShard->ulBucketMask);

        // Overlap bucket head DRAM/L3 fetch with the out-of-line push-lock acquire
        CACHE_PREFETCH(&pShard->pulBuckets[ulBucketIdx]);

        // Exclusive lock acquisition
        KeEnterCriticalRegion();
        ExAcquirePushLockExclusive(&pShard->lockPush);

        UINT32 ulCurr = pShard->pulBuckets[ulBucketIdx];

        while (ulCurr != INVALID_INDEX)
        {
            // Prefetch the next link in the collision chain to hide memory 
            // latency while the CPU performs the Key comparison.
            UINT32 ulNext = pShard->pNodes[ulCurr].ulHashNext;

            if (ulNext != INVALID_INDEX) [[unlikely]]
            {
                CACHE_PREFETCH(&pShard->pNodes[ulNext]);
            }

            if (pShard->pNodes[ulCurr].ullHash == ullHash &&
                static_cast<const TKey&>(pShard->pNodes[ulCurr].GetKey()) == tKey) [[likely]]
            {
                TValue* pVal = pShard->pNodes[ulCurr].pValue;
                pVal->AddRef();
                pOutValue = pVal;

                // Optimized Threshold & Promotion Logic
                if (ulCurr != pShard->ulLruHead) [[likely]]
                {
                    // Check if node age exceeds precomputed shard threshold.
                    // Subtraction is safe against 64-bit wrap-around.
                    if ((pShard->ullGeneration - pShard->pNodes[ulCurr].ullLastPromoted) >= pShard->ullThresholdAge)
                    {
                        UnlinkLru(pShard, ulCurr);
                        PushMru(pShard, ulCurr);
                    }
                }

                ExReleasePushLockExclusive(&pShard->lockPush);
                KeLeaveCriticalRegion();

                return TRUE;
            }

            ulCurr = ulNext;
        }

        ExReleasePushLockExclusive(&pShard->lockPush);
        KeLeaveCriticalRegion();

        pOutValue = NULL;
        return FALSE;
    }

    // ------------------------------------------------------------------------
    // Remove
    // Manually purges a key from the cache. The node is completely detached,
    // destructed outside the lock, and then pushed to the FreeHead stack.
    // For trivially destructible keys, the node returns to FreeHead before
    // unlocking to eliminate a second push-lock acquisition.
    // ------------------------------------------------------------------------    
    BOOLEAN Remove(_In_ const TKey& __restrict tKey) noexcept
    {
        PAGED_CODE();

        if (!m_pShards) [[unlikely]]
        {
            return FALSE;
        }

        UINT64 ullHash  = THasher::ComputeHash(tKey);
        UINT64 ullMixed = MixHash(ullHash);

        ULONG  ulShardIdx = (ULONG)(ullMixed & (m_ulShardCount - 1));
        Shard* pShard     = &m_pShards[ulShardIdx];

        UINT32 ulBucketIdx = (UINT32)(ullHash & pShard->ulBucketMask);

        // Overlap bucket head DRAM/L3 fetch with the out-of-line push-lock acquire
        CACHE_PREFETCH(&pShard->pulBuckets[ulBucketIdx]);

        KeEnterCriticalRegion();
        ExAcquirePushLockExclusive(&pShard->lockPush);

        UINT32 ulCurr = pShard->pulBuckets[ulBucketIdx];
        UINT32 ulPrev = INVALID_INDEX;

        while (ulCurr != INVALID_INDEX)
        {
            if (pShard->pNodes[ulCurr].ullHash == ullHash &&
                static_cast<const TKey&>(pShard->pNodes[ulCurr].GetKey()) == tKey) [[likely]]
            {
                if (ulPrev == INVALID_INDEX)
                {
                    pShard->pulBuckets[ulBucketIdx] = pShard->pNodes[ulCurr].ulHashNext;
                }
                else
                {
                    pShard->pNodes[ulPrev].ulHashNext = pShard->pNodes[ulCurr].ulHashNext;
                }

                UnlinkLru(pShard, ulCurr);

                TValue* pValueToRelease = pShard->pNodes[ulCurr].pValue;

                pShard->pNodes[ulCurr].pValue = NULL;
                pShard->ulActiveCount = pShard->ulActiveCount - 1;

                if constexpr (kTrivialKeyDtor)
                {
                    // Return node to FreeList before unlocking (1 push-lock total)
                    pShard->pNodes[ulCurr].ulHashNext = pShard->ulFreeHead;
                    pShard->ulFreeHead = ulCurr;

                    ExReleasePushLockExclusive(&pShard->lockPush);
                    KeLeaveCriticalRegion();

                    if (pValueToRelease) [[likely]]
                    {
                        pValueToRelease->Release();
                    }
                }
                else
                {
                    ExReleasePushLockExclusive(&pShard->lockPush);
                    KeLeaveCriticalRegion();

                    // Destruct actual key and payload OUTSIDE lock
                    pShard->pNodes[ulCurr].GetKey().~TKey();

                    if (pValueToRelease) [[likely]]
                    {
                        pValueToRelease->Release();
                    }

                    // Relock to push the clean node to the FreeList
                    KeEnterCriticalRegion();
                    ExAcquirePushLockExclusive(&pShard->lockPush);

                    pShard->pNodes[ulCurr].ulHashNext = pShard->ulFreeHead;
                    pShard->ulFreeHead = ulCurr;

                    ExReleasePushLockExclusive(&pShard->lockPush);
                    KeLeaveCriticalRegion();
                }

                return TRUE;
            }

            ulPrev = ulCurr;
            ulCurr = pShard->pNodes[ulCurr].ulHashNext;
        }

        ExReleasePushLockExclusive(&pShard->lockPush);
        KeLeaveCriticalRegion();

        return FALSE;
    }

    // ------------------------------------------------------------------------
    // Yielding Batch Trim
    // Evicts LRU items to maintain healthy shard capacities. 
    //
    // - Watermark Mode (Count = 0, Force = FALSE): Uses lock-free reads to
    //   bypass healthy shards in O(1). Only triggers if a shard exceeds 90%
    //   capacity, trimming it down to 85% (capped at ulCapacity per shard to
    //   prevent livelock under heavy concurrent Add() traffic).
    // 
    // - Full Flush Mode (Count = 0, Force = TRUE): Evicts up to ulCapacity
    //   active items per shard across all shards.
    //
    // - Bounded Fair Eviction (Count > 0): Uses a rotating shard cursor and
    //   floor-divided quotas to spread eviction evenly across all shards.
    // 
    // - Yielding Execution: Drops the push-lock before every Key destruction
    //   and Value Release(). Trivial keys use 1 lock/item; non-trivial keys
    //   batch returning the previous node with detaching the next (K+1 locks).
    // ------------------------------------------------------------------------
    SIZE_T Trim(_In_ SIZE_T  szCount = 0,
                _In_ BOOLEAN bForce  = FALSE) noexcept
    {
        PAGED_CODE();

        if (!m_pShards) [[unlikely]]
        {
            return 0;
        }

        const BOOLEAN bTrimToWatermark = (szCount == 0);
        SIZE_T        uTotalTrimmed    = 0;

        // Rotate starting shard on bounded Trim() calls so repeated calls never bias Shard 0
        const ULONG ulStartShard = 
            bTrimToWatermark ? 0 : (static_cast<ULONG>(InterlockedExchangeAdd(&m_pShards[0].lTrimCursor,
                                                                              static_cast<LONG>(szCount & (m_ulShardCount - 1)))) &
                                                                              (m_ulShardCount - 1));

        while (TRUE)
        {
            const SIZE_T uTrimmedBeforePass = uTotalTrimmed;
            const SIZE_T uRemaining         = bTrimToWatermark ? 0 : (szCount - uTotalTrimmed);
            const SIZE_T uQuotient          = uRemaining / m_ulShardCount;
            const SIZE_T uBoundedShardQuota = (uQuotient > 1) ? uQuotient : 1;

            for (ULONG ulOffset = 0; ulOffset < m_ulShardCount; ++ulOffset)
            {
                Shard* pShard = &m_pShards[(ulStartShard + ulOffset) & (m_ulShardCount - 1)];

                // Cap per-shard work to ulCapacity in watermark/flush mode to prevent
                // livelock if concurrent Add() keeps a hot shard continuously full.
                const SIZE_T uShardQuota = bTrimToWatermark ? static_cast<SIZE_T>(pShard->ulCapacity) : uBoundedShardQuota;

                // Define proportional watermarks based on the specific shard's capacity.
                // High Watermark (90%): The threshold where background trimming activates.
                // Low Watermark (85%): The target threshold we trim down to.
                const SIZE_T uHighWatermark = (static_cast<UINT64>(pShard->ulCapacity) * 90) / 100;
                SIZE_T       uLowWatermark  = (static_cast<UINT64>(pShard->ulCapacity) * 85) / 100;

                // Preserve at least a 1-item hysteresis band for capacities 11..13
                if (uLowWatermark >= uHighWatermark && uHighWatermark > 0)
                {
                    uLowWatermark = uHighWatermark - 1;
                }

                if (!bForce && pShard->ulActiveCount < uHighWatermark) [[likely]]
                {
                    continue;
                }

                SIZE_T uTrimmedInShard = 0;
                UINT32 ulPendingFree   = INVALID_INDEX; // Deferred FreeList return for non-trivial TKey

                while (uTrimmedInShard < uShardQuota &&
                       (bTrimToWatermark || uTotalTrimmed < szCount))
                {
                    const UINT32 ulActive = pShard->ulActiveCount;
                    if (ulActive == 0 || (!bForce && ulActive <= uLowWatermark))
                    {
                        break;
                    }

                    KeEnterCriticalRegion();
                    ExAcquirePushLockExclusive(&pShard->lockPush);

                    // For non-trivial TKey, return previous cleaned node inside this lock (K+1 vs 2K locks)
                    if constexpr (!kTrivialKeyDtor)
                    {
                        if (ulPendingFree != INVALID_INDEX)
                        {
                            pShard->pNodes[ulPendingFree].ulHashNext = pShard->ulFreeHead;
                            pShard->ulFreeHead = ulPendingFree;
                            ulPendingFree      = INVALID_INDEX;
                        }
                    }

                    const UINT32 ulLockedActive = pShard->ulActiveCount;
                    if (ulLockedActive > 0 && (bForce || ulLockedActive > uLowWatermark)) [[likely]]
                    {
                        UINT32 ulTargetIdx = pShard->ulLruTail;

                        if (ulTargetIdx != INVALID_INDEX) [[likely]]
                        {
                            // Prefetch the node that will become the NEW tail on the next loop
                            UINT32 ulNextTail = pShard->pNodes[ulTargetIdx].ulLruPrev;
                            if (ulNextTail != INVALID_INDEX) [[likely]]
                            {
                                CACHE_PREFETCH(&pShard->pNodes[ulNextTail]);
                            }

                            RemoveFromHashChain(pShard, ulTargetIdx);
                            UnlinkLru(pShard, ulTargetIdx);

                            TValue* pValueToRelease = pShard->pNodes[ulTargetIdx].pValue;

                            pShard->pNodes[ulTargetIdx].pValue = NULL;                        
                            pShard->ulActiveCount = ulLockedActive - 1;

                            if constexpr (kTrivialKeyDtor)
                            {
                                // Return node to FreeList before unlocking (1 lock per item)
                                pShard->pNodes[ulTargetIdx].ulHashNext = pShard->ulFreeHead;
                                pShard->ulFreeHead = ulTargetIdx;

                                ExReleasePushLockExclusive(&pShard->lockPush);
                                KeLeaveCriticalRegion();

                                if (pValueToRelease) [[likely]]
                                {
                                    pValueToRelease->Release();
                                }
                            }
                            else
                            {
                                ExReleasePushLockExclusive(&pShard->lockPush);
                                KeLeaveCriticalRegion();

                                pShard->pNodes[ulTargetIdx].GetKey().~TKey();

                                if (pValueToRelease) [[likely]]
                                {
                                    pValueToRelease->Release();
                                }

                                ulPendingFree = ulTargetIdx;
                            }

                            uTrimmedInShard++;
                            uTotalTrimmed++;
                            continue;
                        }
                    }

                    ExReleasePushLockExclusive(&pShard->lockPush);
                    KeLeaveCriticalRegion();

                    break;
                }

                // Return the final pending node for non-trivial TKey
                if constexpr (!kTrivialKeyDtor)
                {
                    if (ulPendingFree != INVALID_INDEX)
                    {
                        KeEnterCriticalRegion();
                        ExAcquirePushLockExclusive(&pShard->lockPush);

                        pShard->pNodes[ulPendingFree].ulHashNext = pShard->ulFreeHead;
                        pShard->ulFreeHead = ulPendingFree;

                        ExReleasePushLockExclusive(&pShard->lockPush);
                        KeLeaveCriticalRegion();
                    }
                }

                if (!bTrimToWatermark && uTotalTrimmed >= szCount)
                {
                    return uTotalTrimmed;
                }
            }

            if (bTrimToWatermark || uTotalTrimmed >= szCount || uTotalTrimmed == uTrimmedBeforePass)
            {
                break;
            }
        }

        return uTotalTrimmed;
    }

    // ------------------------------------------------------------------------
    // Enumerate
    // Safely iterates over all active items in the table, from Most Recently 
    // Used (MRU) to Least Recently Used (LRU) across all shards.
    // 
    // ARCHITECTURAL NOTE ON EXCLUSIVE LOCKING:
    // Just like Lookup(), we acquire an EXCLUSIVE push lock here. This avoids 
    // the atomic overhead and NUMA interconnect traffic associated with 
    // managing a shared reader count. 
    // 
    // WARNING: The callback is invoked at <= APC_LEVEL inside a Critical Region
    // (normal kernel APCs disabled) while holding a non-recursive EXCLUSIVE
    // push lock on the current shard:
    // - The callback MUST NOT invoke ANY method on this CLruHashTable (Lookup,
    //   Add, Remove, Trim, or nested Enumerate) to prevent immediate self-deadlock.
    // - Do NOT issue synchronous file I/O (FltCreateFile, FltWriteFile,
    //   ZwWriteFile) directly inside the callback—even during quiesced teardown—
    //   because disabled normal kernel APCs can deadlock on IoRaiseHardError or
    //   APC-dependent filesystem operations. Instead, AddRef() items inside the
    //   callback and perform I/O after Enumerate() returns.
    // - The TValue* passed to Callback is borrowed and valid only while the
    //   callback runs; call pValue->AddRef() if retaining it past return.
    // ------------------------------------------------------------------------    
    template <typename TCallback>
    VOID Enumerate(_In_ const TCallback& __restrict Callback) const noexcept
    {
        PAGED_CODE();

        if (!m_pShards) [[unlikely]]
        {
            return;
        }

        for (ULONG ulIdx = 0; ulIdx < m_ulShardCount; ++ulIdx)
        {
            Shard* pShard = &m_pShards[ulIdx];

            KeEnterCriticalRegion();
            ExAcquirePushLockExclusive(&pShard->lockPush);

            UINT32 ulCurr = pShard->ulLruHead;

            while (ulCurr != INVALID_INDEX)
            {
                // Fetch the index of the next chronological node and hint the 
                // CPU to load it while we process the user callback
                UINT32 ulNext = pShard->pNodes[ulCurr].ulLruNext;

                if (ulNext != INVALID_INDEX) [[likely]]
                {
                    CACHE_PREFETCH(&pShard->pNodes[ulNext]);
                }

                // The callback should return FALSE to abort the enumeration early
                if (!Callback(static_cast<const TKey&>(pShard->pNodes[ulCurr].GetKey()), pShard->pNodes[ulCurr].pValue)) [[unlikely]]
                {
                    ExReleasePushLockExclusive(&pShard->lockPush);
                    KeLeaveCriticalRegion();

                    return;
                }

                ulCurr = ulNext;
            }

            ExReleasePushLockExclusive(&pShard->lockPush);
            KeLeaveCriticalRegion();
        }
    }
};