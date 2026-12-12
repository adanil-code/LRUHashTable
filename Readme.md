# High-Performance Array-Backed LRU Hash Table

![Platform: Windows | Linux | macOS](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux%20%7C%20macOS-blue)
![Language: C++20](https://img.shields.io/badge/Language-C%2B%2B20-orange)
![Environment: User & Kernel Mode](https://img.shields.io/badge/Environment-User%20%7C%20Kernel%20Mode-success)


Concurrent LRU Hash Table optimized for:
* multi-core scalability
* predictable tail latency
* NUMA architectures
* zero runtime allocations


## Table of Contents
1. [The Problem: The Standard Library Bottleneck](#the-problem-the-standard-library-bottleneck)
2. [Quick Start & API Reference](#quick-start--api-reference)
3. [The Solution: Core Architecture & Algorithms](#the-solution-core-architecture--algorithms)
4. [Benchmarks & Scaling Performance](#benchmarks--scaling-performance)
   * [User-Mode Performance (Windows & Linux)](#user-mode-performance-windows--linux)
   * [Windows Kernel-Mode Performance (Driver VM on i7-8086K)](#windows-kernel-mode-performance-driver-vm-on-i7-8086k)
5. [When This Table May Not Be the Best Fit](#when-this-table-may-not-be-the-best-fit)
6. [Project Structure](#project-structure)
7. [Building test code](#building-test-code)
8. [Conclusion & Future Hardware Extrapolation](#conclusion--future-hardware-extrapolation)
9. [License](#license)


A high-performance concurrent LRU hash table designed for demanding systems programming workloads such as caching layers, network infrastructure, and kernel components. By leveraging 
shard-based parallelism and cache-friendly memory layouts, the implementation delivers high throughput in environments where standard library containers degrade under contention.

### Key Architectural Highlights
* **Zero Runtime Allocations (Per-NUMA-Node Mega-Blocks):** All bucket and node arrays are pre-allocated in one contiguous Mega-Block per active NUMA node (`1 + activeNodeCount` OS mappings total instead of one per shard), eliminating runtime heap fragmentation, OS-level lock stalls, and VMA/VAD explosion.
* **Custom Strict-TTAS Spinlocks:** Replaces `std::shared_mutex` (used in standard library concurrent LRU baselines) to eliminate OS context switches and reader-to-writer lock upgrade hazards, achieving **12x–23x** throughput on Windows (**47x–61x** on Linux VMs), sub-microsecond median latency, and low-microsecond P99.9 tail latencies. 
(Note: User-mode uses a custom TTAS Spinlock for raw speed, while Kernel-mode relies on `EX_PUSH_LOCK`).
* **Sharded Architecture:** Eliminates global lock convoys, scaling positively with physical CPU core counts.
* **NUMA-Aware Memory:** Consolidates and distributes shard memory evenly across physical CPU sockets (`VirtualAllocExNuma` / `libnuma` in UM; `ExAllocatePool3` with `MM_ANY_NODE_OK` fallback in KM) to maximize memory controller bandwidth and DTLB locality.
* **Out-of-Lock Destruction & Single-Lock Fast Paths:** Payloads are always released outside the synchronization boundary to preserve flat tail latencies, while small trivial keys (`<= 64 B`) complete free-list inserts, full-table evictions, removals, and trims in a **single lock acquisition**.
* **Lazy LRU Promotion:** A tunable "Safe Zone" skips redundant LRU list mutations and neighbor cache-line dirtying on hot reads, yielding a **+16% to +25%** throughput boost on skewed/Zipfian workloads.
* **Custom Allocators (User-Mode):** Supports template-injected allocators for domain-specific memory management with automatic alignment for both cache lines and over-aligned key types.
* **Dual Environment Ready:** Full cross-platform user-mode support (x86_64 and ARM64) alongside a dedicated Windows 10+ Kernel implementation (`IRQL < DISPATCH_LEVEL`).

The implementation prioritizes **mechanical sympathy, cache locality, lock scalability, and predictable memory behavior**, making it suitable for demanding environments such as:
* High-Frequency Trading (HFT) infrastructure
* Storage subsystem caches
* Real-time network routing
* Kernel / driver components
* High-throughput web servers

The implementation provides **O(1) average-time operations** for insertion, lookup, and removal while maintaining a strict or probabilistic **Least Recently Used (LRU)** eviction policy.

---

## The Problem: The Standard Library Bottleneck
Typical concurrent LRU implementations (such as the `std_lru_hash_table.h` baseline in the test suite, which combines `std::unordered_map` + `std::list` protected by `std::shared_mutex`) suffer from severe architectural flaws on 
modern high-core-count CPUs:

1. **Global Lock Contention & Upgrade Hazards:** A single `std::shared_mutex` creates a catastrophic "lock convoy," and promoting an item to MRU on a read requires dropping the shared read lock, acquiring an exclusive write lock, and re-verifying state against ABA hazards—where adding threads actually *decreases* total throughput.
2. **Pointer Chasing:** Node traversal across the heap destroys L1/L2 cache locality.
3. **Allocator Overhead:** Every insertion/eviction triggers heap allocation/deallocation (`new`/`delete`), resulting in memory fragmentation and OS-level lock stalls.
4. **False Sharing:** Unaligned memory structures cause adjacent CPU cores to invalidate each other's L1 cache lines, silently destroying performance.

---

## Quick Start & API Reference

### Quick Start (User Mode)

```cpp
#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>
#include "lru_hash_table.h"

struct MyHasher
{
    // Unless keys are already uniformly distributed, use a real hash function
    // rather than returning `key` directly (or std::hash<uint64_t>, which is
    // a no-op on GCC/Clang) to avoid hash collisions on aligned or strided keys.
    // SplitMix64 below works well for 64-bit integers/pointers; for strings or
    // byte buffers, see um/lru_string_key.h or use WyHash / xxHash3.
    static uint64_t ComputeHash(uint64_t key) noexcept
    {
        key ^= key >> 30;
        key *= 0xbf58476d1ce4e5b9ULL;
        key ^= key >> 27;
        key *= 0x94d049bb133111ebULL;
        key ^= key >> 31;
        return key;
    }
};

struct RefCountedPayload
{
    uint64_t              Data;
    std::atomic<uint32_t> RefCount{ 1 }; // Creator owns 1 initial reference

    explicit RefCountedPayload(uint64_t data) noexcept : Data(data) {}

    void AddRef() noexcept
    {
        RefCount.fetch_add(1, std::memory_order_relaxed);
    }

    void Release() noexcept
    {
        if (RefCount.fetch_sub(1, std::memory_order_release) == 1)
        {
            std::atomic_thread_fence(std::memory_order_acquire);
            delete this;
        }
    }
};

int main()
{
    // 1. Initialization (capacity 1M, 25% LRU Promotion Safe-Zone)
    using CustomTable = LruHashTable<uint64_t, RefCountedPayload, MyHasher>;
    CustomTable table;

    if (!table.Initialize(1'000'000, 25))
    {
        return 1; // handle allocation failure
    }

    // 2. Optional background trimming (keeps foreground inserts hitting free nodes)
    std::atomic<bool> stopTrim{ false };
    std::thread trimThread([&table, &stopTrim]()
    {
        while (!stopTrim.load(std::memory_order_acquire))
        {
            // Fairly evicts up to 5000 LRU items across shards (using rotating TrimCursor),
            // targeting ONLY shards exceeding the 90% high-watermark down to 85%.
            (void)table.Trim(5000);
            std::this_thread::sleep_for(std::chrono::milliseconds(350));
        }
    });

    const uint64_t key = 0xDEADBEEFULL;

    // 3. Insertion (KeepIfExists by default; use AddAction::ReplaceIfExists to upsert)
    RefCountedPayload* payload  = new RefCountedPayload(42ULL);
    RefCountedPayload* existing = nullptr;

    if (!table.Add(key, payload, &existing, AddAction::KeepIfExists) && existing != nullptr)
    {
        // Key already existed; caller owns the returned reference and MUST release it
        existing->Release();
    }

    payload->Release(); // Drop creator's local reference (table now owns the entry)

    // 4. Lookup
    RefCountedPayload* out = nullptr;
    if (table.Lookup(key, out))
    {
        (void)out->Data; // Use the payload...
        out->Release();  // MUST release when done
    }

    // 5. Removal
    (void)table.Remove(key);

    // Quiesce background workers BEFORE table destruction / Cleanup()
    stopTrim.store(true, std::memory_order_release);
    trimThread.join();

    return 0;
}
```

### API Reference

**Class Templates:**
* User Mode (`um/lru_hash_table.h`): `template <typename TKey, typename TValue, typename THasher, typename TAllocator = DefaultNumaAllocator, typename TSpinWaitPolicy = AdaptiveSpinPolicy> class LruHashTable`
* Kernel Mode (`km/LRUHashTable.h`): `template <typename TKey, typename TValue, typename THasher> class CLruHashTable`
* **Ownership & Lifecycle:** Copy construction/assignment is deleted (`= delete`); move construction/assignment is supported (`noexcept`).

**Type Contracts (Enforced via `static_assert`):**
* **`TKey`:** `noexcept` copy-constructible and `noexcept` destructible (plus `noexcept` `operator==` in UM). Small trivial keys (`<= 64 B`) automatically use single-lock fast paths.
* **`TValue`:** Passed as non-null `TValue*`; must implement thread-safe `noexcept` `AddRef()` and `Release()` (with acquire/release atomic barriers in `Release()`).
* **`THasher`:** Must provide `static uint64_t ComputeHash(const TKey&) noexcept` (`UINT64` in KM).
* **`TAllocator` / `TSpinWaitPolicy` (UM Optional):** Custom NUMA allocator (`GetValidNodes`, `Allocate`, `noexcept Free`) and spinlock backoff policy (`AdaptiveSpinPolicy` default, or `ExponentialBackoffPolicy`).

**Enum:**
* `AddAction`:
  * `KeepIfExists` *(default)* — Thread-safe *Get-Or-Add*; leaves an existing entry untouched and returns `false` (`FALSE`).
  * `ReplaceIfExists` — *Upsert*; overwrites the existing `TValue*` (releasing the old value out-of-lock unless transferred via `OutExistingValue`) and returns `true` (`TRUE`).

**Methods:**

| Method | Constraints / Notes | Description |
| :--- | :--- | :--- |
| `Initialize(TotalEntries, PromotionThreshold = 0)` | Single-threaded; `[[nodiscard]]`; KM `<= APC_LEVEL` | Pre-allocates contiguous per-NUMA-node Mega-Blocks and shards. `PromotionThreshold` (`0–100`) sets the lazy LRU Safe Zone (`0` = strict LRU, `100` = FIFO). Returns `bool` (UM) / `NTSTATUS` (KM). |
| `Cleanup()` | Caller must quiesce all threads; KM `<= APC_LEVEL` | Destroys all active keys, releases all `TValue` references, and frees all Mega-Blocks in two passes. Invoked automatically by destructor. |
| `Add(Key, InValue, OutExistingValue = nullptr, Action = AddAction::KeepIfExists)` | Hot path; `[[nodiscard]]`; KM `<= APC_LEVEL` | O(1) insert/upsert with inline LRU eviction when full. Calls `InValue->AddRef()` on store; releases evicted/replaced values out-of-lock. On collision, non-null `OutExistingValue` receives an owning ref (**caller must `Release()`**); set to `nullptr` on fresh insert or failure. |
| `Lookup(Key, OutValue)` | Hot path; `[[nodiscard]]`; KM `<= APC_LEVEL` | O(1) lookup with lazy MRU promotion when age `>= ThresholdAge`. On hit, increments `OutValue->AddRef()` under the lock (**caller must `Release()`**). Sets `OutValue = nullptr` on miss. Returns `bool` (UM) / `BOOLEAN` (KM). |
| `Remove(Key)` | Hot path; KM `<= APC_LEVEL` | Detaches and removes `Key`, destroying `TKey` and calling `TValue->Release()` out-of-lock. Returns `true`/`TRUE` if removed, `false`/`FALSE` if not found. |
| `Trim(Count = 0, Force = false)` | Background / idle path; KM `<= APC_LEVEL` | Yielding LRU eviction (drops lock before every `Release()`). `Count == 0, Force == false`: trims shards `>= 90%` down to `85%`. `Count == 0, Force == true`: flushes active items across shards. `Count > 0`: fairly evicts up to `Count` items via rotating `TrimCursor`. Returns items evicted. |
| `Enumerate(Callback) const` | Exclusive non-recursive shard lock; KM `<= APC_LEVEL` | Iterates MRU → LRU across shards, invoking `Callback(const TKey&, TValue*)` (return `false`/`FALSE` to stop early). `TValue*` is borrowed (`AddRef()` to retain). **Do not call any table method inside `Callback` (self-deadlock); in KM, do not issue synchronous file I/O inside `Callback` (Critical Region active).** |
| `GetTotalItemCount() const` | Lock-free telemetry; `[[nodiscard]]` | Returns an approximate snapshot of active items via relaxed atomic reads across all shards (`0` if uninitialized). |
| `GetTotalMemoryUsage() const` | Lock-free telemetry; `[[nodiscard]]` | Returns total allocated bytes across all NUMA Mega-Blocks and shard metadata (`0` if uninitialized). |

---

## The Solution: Core Architecture & Algorithms
This project solves the standard library bottlenecks through a combination of sharding, per-NUMA-node flat-array Mega-Blocks, single-lock fast paths, and out-of-lock destruction techniques.

This diagram illustrates the architecture of an LRU hash table that eliminates global lock contention by partitioning data into independent, cache-aligned shards. 
Each shard operates autonomously with its own exclusive TTAS spinlock (or push lock in KM), metadata counters, and aligned bucket/node array slices carved from its NUMA node's contiguous "Mega-Block." Within these 
arrays, both the hash collision chains and the doubly-linked LRU queues are constructed using 32-bit array indices rather than standard 64-bit pointers, which halves the structural 
memory overhead and improves L1/L2/TLB cache locality during hot-path operations.

At a high level, the table is partitioned into independent shards, each managing its own hash table and LRU chain:

```text
=============================================================================
                      [ Master Hash Table Object ] (16 bytes)           
=============================================================================
      |
      +---> [ Shard Array ] (Contiguous aligned block, scaled to ~ CPU Cores * 32)
              |
              +--- [ Shard 0 ] (64/128-byte aligned to prevent false sharing)
              |      |
              |      +-- Synchronization : Exclusive TTAS Spinlock (UM) / EX_PUSH_LOCK (KM)
              |      |
              |      +-- Meta Counters   : ActiveCount, Capacity, Generation, ThresholdAge,
              |      |                     TrimCursor (Shard[0] CL3 rotating trim cursor)
              |      |
              |      +-- Chain Pointers  : LruHead, LruTail, FreeHead (32-bit indices)
              |      |
              |      |                     (Hash Collision Chain via HashNext)
              |      +-- Buckets Slice   : [ Head_Idx ] [ INVALID ] [ Head_Idx ] ...
              |      |                           |                        |
              |      |                           v                        v
              |      +-- Nodes Slice     : [ Node 0 ]                 [ Node 4 ]
              |          (Carved from      [ Node 1 ] <--- FreeHead       |
              |           NUMA Node        [ Node 2 ] <--- LruHead        v
              |           Mega-Block)      [ Node 3 ]                 [ Node 5 ]
              |                            ...
              |                            [ Node N ] <--- LruTail (Next Eviction)
              |
              |     (Inside LruNode) --> +------------------------------------------+
              |                          | HOT PATH: Hash, HashNext, LruPrev        |
              |                          | MATCH:    KeyStorage[sizeof(TKey)]       |
              |                          |           (accessed via std::launder)    |
              |                          | COLD:     TValue*, LastPromoted, LruNext |
              |                          +------------------------------------------+
              |
              +--- [ Shard 1 ] (Isolated locks & capacity bounds; sliced from NUMA Node)
              |      |
              |      +-- Synchronization : ...
              |      +-- Buckets Slice   : [ ... ]
              |      +-- Nodes Slice     : [ ... ]
              |
              +--- [ Shard 2 ] 
              |
             ...
              |
              +--- [ Shard N ]
```

#### Node Memory Layout (Mechanical Sympathy)
To maximize L1/L2 cache hit rates, the internal node structure explicitly separates data based on access frequency during traversal:

The Hot Path (First Cache Line): Variables critical for navigating collision chains and verifying matches (`Hash`, `HashNext`, `LruPrev`, and `KeyStorage`) are tightly packed into the 
start of the node. This ensures that the CPU can scan hash buckets in a single memory fetch without triggering expensive main-memory stalls.

The Cold Path: Variables required only after a successful key match or during an eviction (`Value*`, `LastPromoted`, `LruNext`) are pushed off to secondary fields. This guarantees 
that the memory controller never wastes bandwidth fetching payload pointers or age metrics for nodes that are merely being passed over during a lookup scan.

```text
-------------------------------------------------
| Hash | HashNext | LruPrev | KeyStorage |      |
-------------------------------------------------
| Value* | LastPromoted | LruNext |             |
-------------------------------------------------
HOT PATH (first cache line)   COLD PATH
```

### 1. Sharded Parallelism
The table is split into **independent, isolated shards**. Each shard contains its own hash buckets, LRU list, spinlock, and capacity limits. 
* Shard count is dynamically scaled based on processor topology (`shards ≈ CPU cores × 32`, capped at `4096`).
* Shards are routed using a hardware-accelerated 128-bit multiply-and-fold mixer (`MixHash`, wyhash-style MUM) with a 64-bit prime constant (`0x8bb84b93962eacc9ULL`). By leveraging native 64-bit multiplier instructions (`_umul128` on x64, `__umulh` on ARM64, and `unsigned __int128` on GCC/Clang), it collapses the mixing dependency chain down to just 2–3 instructions (multiply + XOR).
* Shard selection uses the mixed hash (`shard = MixHash(hash) & (ShardCount - 1)`), while intra-shard bucket selection directly indexes the caller's hash (`bucket = hash & BucketMask`). Since the shard bitmask is derived from the mixed hash independently of the raw hash bits, shard and bucket routing remain decorrelated while avoiding extra shift/bit-extraction overhead on the hot path.
* This spreads sequential or weak keys evenly across shards, saves ~3–4 CPU cycles per lookup, and eliminates global lock contention by design.

### 2. Per-NUMA-Node Array-Backed Mega-Blocks & 32-bit Indices
Instead of allocating individual nodes on the heap—or issuing one OS allocation per shard—all bucket and node arrays belonging to a given NUMA node are consolidated into **one contiguous Mega-Block per active NUMA node** (`1 + activeNodeCount` OS allocations total, e.g., **2 blocks** on a single-socket desktop instead of 257, and **3 blocks** on a 2-socket 128-core server instead of 4,097).
* **Zero Runtime Allocations:** Once initialized, the table never calls `new` or `delete` to allocate heap or pool memory.
* **Reduced OS Overhead & Stronger TLB Locality:** Consolidating per-shard mappings eliminates per-shard 4 KiB page-rounding / 64 KiB VA reservation waste (saving **1.4%–45%** actual OS physical RAM and up to **93%** Windows VA reservation space), enables Transparent Huge Pages / contiguous PTEs for higher DTLB hit rates, and avoids thousands of teardown syscalls/shootdowns. Teardown executes a **2-pass `Cleanup()`** (Pass 1 destroys all active keys and releases values across every shard while all Mega-Blocks remain mapped; Pass 2 frees each NUMA node's Mega-Block once).
* **Relative 32-bit Indices:** Linked lists (LRU chains and Hash collisions) are implemented using 32-bit array indices instead of 64-bit pointers. This cuts structural memory overhead in half and increases the number of nodes that fit inside L1/L2/L3 caches.
* **NUMA Awareness:** The user-mode table utilizes `VirtualAllocExNuma` (Windows) or `libnuma` (Linux) and the kernel-mode table utilizes `ExAllocatePool3` with `MM_ANY_NODE_OK` (gracefully falling back across nodes on memoryless CPU nodes or temporary per-node NonPagedPool pressure) to distribute Mega-Blocks evenly across physical CPU sockets.

### 3. Mechanical Sympathy & Cache Management
Memory layout is strictly controlled to respect hardware-specific cache alignment while avoiding unnecessary padding bloat. The User-Mode (UM) implementation adapts `Shard` alignment to the target platform (`64` bytes on x86_64/Linux ARM64, `128` bytes on Apple Silicon), while the Kernel-Mode (KM) implementation targets `64`-byte alignment for Windows x64 and ARM64.

**False Sharing Prevention (`Shard`):**
```cpp
struct alignas(CACHE_LINE_SIZE) Shard { ... }; // 64 or 128 bytes in UM, strictly 64 in KM
```
Shards are explicitly padded to hardware cache-line boundaries. A thread locking Shard A will never invalidate the cache line for a thread accessing Shard B.

**Adaptive `LruNode` Alignment & C++20 Lifetime Safety:**
All `LruNode`s inside a shard are accessed exclusively under `Shard::Lock`, so sibling nodes cannot false-share. A compile-time probe struct (`LruNodeLayout`) computes `NODE_ALIGN`:
* **Small nodes (`<= 64 B` and `alignof(TKey) <= 64`):** Aligned to **64 bytes**. This prevents 50% cache-line split loads on x86_64 while packing **2 nodes cleanly per 128-byte cache line on Apple Silicon** (cutting Apple Silicon memory footprint by **~48%** compared to unconditional 128-byte alignment).
* **Larger or over-aligned keys (`> 24 B` keys or `alignof(TKey) > 64`):** Falls back to natural alignment (`alignof(LruNodeLayout)`), saving **19%–44%** RAM / pinned NonPagedPool (e.g., 32-byte SHA-256 keys drop from `128 B` to `72 B` per node). Every Mega-Block slice aligns `Buckets` and `Nodes` to `blockAlign = max(CACHE_LINE_SIZE, alignof(LruNode))` so over-aligned keys are never misaligned.

```cpp
struct alignas(NODE_ALIGN) LruNode
{
    // --- HOT PATH (First Cache Line) ---
    uint64_t Hash;                                    // Cached to avoid rehashing
    uint32_t HashNext;                                // Hash collision chain / free-list index
    uint32_t LruPrev;                                 // LRU chain index
    alignas(TKey) std::byte KeyStorage[sizeof(TKey)]; // Raw aligned storage (UCHAR in KM)

    // --- COLD PATH ---
    TValue*  Value;                                   // Accessed only on exact match
    uint64_t LastPromoted;                            // Age tracking
    uint32_t LruNext;                                 // LRU chain index

    [[nodiscard]] inline TKey& GetKey() noexcept
    {
        return *std::launder(reinterpret_cast<TKey*>(KeyStorage)); // __builtin_launder in KM
    }
};
```

Storing `TKey` in raw aligned byte storage and accessing it via `std::launder` (`__builtin_launder` in KM) keeps `LruNode` trivially constructible/destructible and strictly compliant with C++20 object-lifetime rules across repeated in-place destroy/reconstruct cycles—even for `TKey` types containing `const` or reference members. On the hot path, `Lookup()`, `Add()`, and `Remove()` issue software prefetch hints (`CACHE_PREFETCH`) for `&shard->Buckets[bucketIdx]` **prior to lock acquisition**, overlapping DRAM/L3 bucket fetch latency with the atomic lock acquire.

### 4. Advanced Concurrency Controls
* **Out-of-Lock Destruction & Single-Lock Fast Paths:** Deadlocks and latency spikes are avoided by guaranteeing that `TValue::Release()` and non-trivial `TKey` copy/destruction code always execute outside the synchronization boundary. For small, trivially copy-constructible/destructible keys (`sizeof(TKey) <= 64`, checked via `std::is_trivially_copy_constructible_v` / `std::is_trivially_destructible_v` in UM and `__is_trivially_constructible` / `__is_trivially_destructible` in KM):
  * `Add()` free-list insertions construct `Key` in-place under **one** lock acquisition (no redundant bucket re-scan).
  * `Add()` full-table evictions repurpose the evicted `LruTail` slot in-place under **one** lock acquisition (with zero `ActiveCount` writes since `-1 + 1 == 0`, and zero in-flight node windows), dropping the lock strictly **before** calling `evictedValue->Release()`.
  * `Remove()`, `Trim()`, and `Add()` collision reclamation return freed nodes to `FreeHead` prior to unlocking (**1 lock total**), then call `Release()` out-of-lock.
  * Non-trivial or large (`> 64 B`) keys automatically fall back to out-of-lock key construction and destruction.

* **Synchronous Enumeration Warning:** While destructors run out-of-lock, `Enumerate() const` executes user callbacks synchronously while holding a **non-recursive exclusive lock** on the active shard (passing `const TKey&` to protect hash invariants and a borrowed `TValue*` valid only during the callback—call `Value->AddRef()` if retaining it past return).
  * User callbacks **MUST NOT invoke any method on the same table** (`Lookup`, `Add`, `Remove`, `Trim`, or nested `Enumerate`), as all acquire the same non-recursive exclusive shard lock and will immediately self-deadlock.
  * In **Kernel Mode**, `Enumerate()` also holds `KeEnterCriticalRegion()` (normal kernel APCs disabled). Do **not** issue synchronous file I/O (`FltCreateFile`, `FltWriteFile`, `ZwWriteFile`) directly inside the callback—even during quiesced teardown—because disabled normal kernel APCs can deadlock on `IoRaiseHardError` or APC-dependent filesystem paths. Instead, `AddRef()` items inside the callback and perform I/O after `Enumerate()` returns.

* **Lazy LRU Promotion (Generation Counter):** Traditional concurrent LRUs based on `std::shared_mutex` promote items to the MRU head on every read, requiring an expensive shared-to-exclusive lock upgrade and ABA re-verification loop. Instead, this implementation acquires a microscopic exclusive shard lock and uses a probabilistic `Generation` counter. If a read hits a "hot" item whose age delta (`Generation - LastPromoted`) is within `ThresholdAge`, the promotion is skipped—avoiding reader-writer upgrade hazards and avoiding dirtying the LRU list and neighbor node cache lines—allowing the thread to complete the read instantly.

* **Optional Proactive Trimming (Fair, Yielding, Livelock-Free):** The table is fully autonomous; when a shard reaches capacity, `Add()` automatically performs inline LRU eviction to make room. However, to keep foreground insertions hitting free nodes, you can optionally invoke `Trim()` during idle cycles or from a low-priority background worker:
  * **Watermark Mode (`Trim(0, false)`):** Bypasses healthy shards in O(1) via relaxed atomic reads, trimming shards above the 90% high-watermark down to the 85% low-watermark (preserving at least a 1-item hysteresis band for tiny capacities `11..13`).
  * **Full Flush Mode (`Trim(0, true)`):** Bypasses watermarks to evict active items across all shards.
  * **Livelock Protection:** Both `Trim(0, false)` and `Trim(0, true)` cap per-shard work to `shard->Capacity` per sweep so heavy concurrent `Add()` floods on one hot shard cannot livelock `Trim()` or starve other shards.
  * **Fair Bounded Eviction (`Trim(Count > 0)`):** Rotates starting shards using an atomic `TrimCursor` (stored in `Shard[0]`'s unused Cache Line 3 padding to preserve the 16-byte table footprint) and floor-divided per-shard quotas (`max(1, remaining / ShardCount)`), spreading evictions evenly across all shards rather than draining Shard 0.
  * **Yielding Execution:** Drops the shard lock before every `Release()` (and non-trivial `~TKey()`). Trivial keys use **1 lock per evicted item**; non-trivial keys pipeline returning the previous cleaned node into the next iteration's lock acquisition (**`K + 1` locks** instead of `2K`).

### 5. Policy-Driven Spinlock (User Mode)
The Array-backed table replaces `std::shared_mutex` with a custom `SpinLock` designed specifically for microscopic critical sections. It strictly implements the **Test-and-Test-and-Set (TTAS)** pattern even on initial entry (`!m_IsLocked.load(relaxed) && !m_IsLocked.exchange(true, acquire)`), preventing arriving threads from issuing RFO invalidations (`LOCK XCHG`) on an already-held lock line and stalling the current lock holder's `unlock()`. When multiple waking threads collide on `exchange()`, losing threads invoke `TSpinPolicy::SpinWait()` so backoff and yield thresholds advance cleanly. On ARM64, where `yield` executes as a 1-cycle NOP on single-threaded cores, `CPU_PAUSE()` uses an Instruction Synchronization Barrier (`isb`) to pause the pipeline for ~15–30 cycles without bus traffic.

**Supported Spin Policies:**
To accommodate different execution environments, the lock behavior is injected at compile-time:

* **AdaptiveSpinPolicy (Default):** Spins for up to **`512` hardware pauses** (~7–15 µs on modern x86_64—absorbing short contention bursts while yielding ~8× sooner than 4,000 pauses under preemption), falling back to an OS deschedule (`SwitchToThread` on Windows, `sched_yield` on macOS, or a 500 ns `nanosleep` request on Linux) to prevent LHP stalls during severe contention.
* **ExponentialBackoffPolicy (Opt-in):** Implements a dynamic backoff strategy for high-contention environments. Waiting threads double their hardware pause batches (`1, 2, 4, 8` up to `MAX_BACKOFF_PAUSES`) across retries up to **`512` total pauses** before yielding to the OS scheduler.

### 6. Adaptive Shard Scaling (Small Tables)
To avoid synchronization overhead on small data sets, the implementation automatically scales down active shards for smaller capacities. While the shard calculation algorithm targets ~64 items per shard to safely absorb statistical hash clustering, the table enforces an absolute physical minimum of 8 items per shard.

This ensures that small tables do not suffer unnecessary lock or memory fragmentation costs while still preserving the same API and behavior.

---

## Benchmarks & Scaling Performance

### User-Mode Performance (Windows & Linux)
To prove the architecture, the Custom Array Table was benchmarked against the standard library baseline implementation (`test_common/std_lru_hash_table.h`, which uses `std::unordered_map` + `std::list` protected by `std::shared_mutex`) across four distinct environments:

* **Intel Core i7-1165G7** (Windows, 4 Cores / 8 Threads, Mobile)
* **Intel Core i7-8086K** (Windows, 6 Cores / 12 Threads, Desktop)
* **Intel Core i7-12700H** (Windows, 14 Cores / 20 Threads, Hybrid Big.LITTLE)
* **Ubuntu 26.04.1 LTS VM on i7-8086K** (Linux, 8 vCPUs, `g++`)

*Workloads: 1,000,000 capacity for single-threaded, scaling sweep, and tail latency; 250,000 capacity for 15-second multi-threaded contention tests; 0% Safe Zone unless noted.*

#### 1. Multi-Threaded Scaling (The "Lock Convoy" Collapse)
The Array-Backed table scales positively across all hardware and virtualized environments, whereas the standard library implementation exhibits severe negative scaling under concurrent load.

| Implementation | i7-1165G7 (Win, 8T) | i7-8086K (Win, 12T) | i7-12700H (Win, 20T) | Ubuntu 26.04.1 VM (8 vCPUs) |
| :------------------- | :------------------ | :------------------ | :------------------- | :-------------------------- |
| **Std: Map+List** | 0.56x (Negative) | 0.68x (Negative) | 0.41x (Negative) | 0.28x (Negative) |
| **Array-Table** | **3.49x** (16.8M/s) | **6.87x** (33.6M/s) | **5.06x** (30.4M/s) | **5.37x** (25.3M/s) |
| **Scaling Advantage** | **6.20x Better** | **10.09x Better** | **12.36x Better** | **18.86x Better** |

*(Note: Single-threaded baseline throughput jumped to **4.89M Ops/sec** on the i7-8086K and **6.00M Ops/sec** on the i7-12700H thanks to Mega-Blocks and single-lock fast paths; at maximum threads, 6 physical cores on the 8086K and sustained laptop power/thermal limits on the 12700H saturate L3/DRAM bandwidth at ~30–34M Ops/sec.)*

#### Thread Scaling Sweep (Windows Bare-Metal — Intel Core i7-8086K)
<img src="assets/thread_scaling_sweep.png" alt="Thread Scaling Sweep — Intel Core i7-8086K" width="1000">

#### 2. Predictable Tail Latency (P99.9, P99.99)
At extreme percentiles, the Array-Backed table maintains low-microsecond algorithmic latency, bypassing the millisecond-scale stalls characteristic of `std::shared_mutex`.

At the 99.9th percentile, we measure worst-case algorithmic contention (hash collisions, evictions, and lock upgrades in the `std::shared_mutex` baseline):

| Metric (P99.9 Latency) | i7-1165G7 (Win, 8T) | i7-8086K (Win, 12T) | i7-12700H (Win, 20T) | Ubuntu 26.04.1 VM (8 vCPUs) |
| :---------------------- | :------------------ | :------------------ | :------------------- | :-------------------------- |
| **Std: Map+List** | 752,300 ns | 571,000 ns | 1,203,400 ns | 1,151,896 ns |
| **Array-Table** | **4,800 ns** | **1,700 ns** | **6,300 ns** | **10,865 ns** |
| **Stability Advantage** | **157x More Stable** | **336x More Stable** | **191x More Stable** | **106x More Stable** |

At the 99.99th percentile (P99.99), we observe OS scheduler, Thread Director, and hypervisor preemption jitter:

| Metric (P99.99 Latency) | i7-1165G7 (Win, 8T) | i7-8086K (Win, 12T) | i7-12700H (Win, 20T) | Ubuntu 26.04.1 VM (8 vCPUs) |
| :---------------------- | :------------------ | :------------------ | :------------------- | :-------------------------- |
| **Std: Map+List** | 1,420,400 ns | 947,500 ns | 2,331,600 ns | 1,829,666 ns |
| **Array-Table** | **9,600 ns** | **8,900 ns** | **74,400 ns** | **86,741 ns** |
| **Stability Advantage** | **148x More Stable** | **106x More Stable** | **31x More Stable** | **21x More Stable** |

*(Note: On the Ubuntu 26.04.1 VM, median/P90/P99 latencies stay razor-flat at **303 ns / 490 ns / 775 ns** versus **515 ns / 1,235 ns / 480,739 ns** for `std::shared_mutex`; the 86.7 µs P99.99 reflects hypervisor vCPU preemption and Linux `nanosleep` timer slack. On the hybrid i7-12700H, 74.4 µs P99.99 reflects P-Core/E-Core Thread Director migration and laptop thermal throttling across 20 concurrent threads.)*

<img src="assets/tail_latency_log.png" alt="Tail Latency Distribution (Log Scale) — Windows Bare-Metal & 8-vCPU VMs" width="1000">

#### 3. Total Throughput Speedup Across Workloads
Under both single-threaded cache-miss workloads and heavy multi-threaded contention, the Array-Backed table outperforms the standard baseline across every category:

| System Profile | Mixed Contention (Ops/s) | Oversubscribed 3x (Ops/s) | Full-Table Evictions (Ops/s) | Zipfian 100% Safe (Ops/s) |
| :--------------------------------- | :------------------------- | :------------------------- | :--------------------------- | :------------------------ |
| **i7-1165G7 (Win, 8T)** | 30.4M vs 2.5M (**12.1x**) | 31.5M vs 2.3M (**13.5x**) | 17.3M vs 2.9M (**6.0x**) | 48.5M vs 5.7M (**8.5x**) |
| **i7-8086K (Win, 12T)** | 56.7M vs 3.1M (**18.4x**) | 59.2M vs 3.0M (**19.7x**) | 19.5M vs 1.4M (**13.9x**) | **104.2M** vs 9.2M (**11.3x**) |
| **i7-12700H (Win, 20T)** | 49.3M vs 2.1M (**23.3x**) | 49.5M vs 2.3M (**21.3x**) | 14.1M vs 1.4M (**10.3x**) | 93.6M vs 4.4M (**21.1x**) |
| **Ubuntu 26.04.1 VM (8 vCPUs)** | 41.3M vs 0.87M (**47.8x**) | 22.0M vs 0.68M (**32.1x**) | 16.7M vs 1.7M (**9.6x**) | 68.2M vs 1.85M (**36.8x**) |

Even on **purely single-threaded** heavily populated tables (`Cap = 1,000,000`), contiguous Mega-Blocks, pre-lock prefetching, and single-lock fast paths yield **1.18x–1.51x** faster Add/Lookup/Remove on Windows and **2.64x / 3.45x / 2.96x** faster Add/Lookup/Remove on Linux (`g++`).

<img src="assets/workload_throughput.png" alt="Multi-Threaded Workload Throughput — Windows Bare-Metal & Ubuntu 26.04.1 VM" width="1000">

#### 4. The Impact of Lazy Promotion (Delayed LRU Updates)
Strict LRU caches based on reader-writer locks (`std::shared_mutex`) suffer under heavy read contention because every read requires an exclusive lock upgrade to update the LRU head, while even in exclusive-lock designs every promotion dirties multiple cache lines (`LruHead`, `LruTail`, and adjacent nodes' `LruPrev`/`LruNext` indices).

By utilizing a `Generation` counter, the cache probabilistically "ages" items. If an item is accessed before aging past `ThresholdAge`, the promotion is skipped, allowing the thread to complete the read instantly without dirtying the node or LRU state cache lines.

Workload: 95% Read / 5% Write (Cap: 250,000):

| Promotion Threshold | Behavior | i7-8086K (Win, 12T) | Win Lift | Ubuntu 26.04.1 VM (8 vCPUs) | Linux Lift |
| :------------------- | :------------------------ | :------------------ | :--------- | :-------------------------- | :--------- |
| **0% (Strict LRU)** | Promotes on every read | 70.4 Million/s | **Baseline** | 44.3 Million/s | **Baseline** |
| **25% (Safe Zone)** | Promotes only older items | 76.5 Million/s | **+8.7%** | 49.2 Million/s | **+11.2%** |
| **50% (Safe Zone)** | Promotes only stale items | 78.7 Million/s | **+11.9%** | 50.5 Million/s | **+14.1%** |
| **75% (Safe Zone)** | Promotes only cold items | 79.5 Million/s | **+13.0%** | 51.2 Million/s | **+15.6%** |
| **100% (FIFO)** | Never promotes on read | 81.6 Million/s | **+15.9%** | 52.3 Million/s | **+18.2%** |

Under extreme **Zipfian skew (90% traffic on 1% keys)**, skipping promotions delivers an even larger lift: **83.6M → 104.2M Ops/sec (+24.6%)** on the Windows i7-8086K, **66.5M → 93.6M Ops/sec (+40.7%)** on the i7-12700H, and **56.5M → 68.2M Ops/sec (+20.6%)** on the Ubuntu 26.04.1 VM.

#### 5. Cloud & Virtualized Environments: Overcoming Lock Holder Preemption (LHP)
On Linux guests in virtualized environments (VMware, AWS, Azure), spinning vCPUs can trigger VM-Exit storms if the lock-holder is preempted by the hypervisor (LHP). Standard library locks (`std::shared_mutex` in `std_lru_hash_table.h`) collapse severely under Linux virtualization—dropping to `0.28x` negative scaling and `480 µs` P99 / `1.15 ms` P99.9 latency on an 8-vCPU Ubuntu 26.04.1 LTS guest.

To combat this, the custom spinlocks fall back to a `nanosleep({0, 500})` request on Linux after **`512` hardware pauses**, forcing the scheduler/hypervisor to yield to the preempted lock-holding vCPU:

**Benchmark: Ubuntu 26.04.1 LTS VM on i7-8086K (8 vCPUs, `g++`, `AdaptiveSpinPolicy`)**

| Workload (8 vCPUs) | Custom Array | Std::Map+List | Advantage |
| :------------------------------ | :------------ | :------------- | :----------------- |
| **Sequential 1T (Add / Lookup / Remove)** | 5.09M / 15.57M / 12.95M | 1.92M / 4.51M / 4.37M | **2.64x / 3.45x / 2.96x** |
| **Mixed Contention (8T)** | **41.31M Ops/s** | 0.87M Ops/s | **47.75x Faster** |
| **Read-Heavy Skewed (0% – 100%)** | **44.26M – 52.30M Ops/s** | 0.85M Ops/s | **52.0x – 61.5x Faster** |
| **Zipfian Hot-Key (0% – 100%)** | **56.53M – 68.20M Ops/s** | 1.85M Ops/s | **30.5x – 36.8x Faster** |
| **Watermark `Trim(0)`** | **25.48M Ops/s** (39.3 ns/item) | — | — |
| **P50 / P99 / P99.9 Latency** | **303 ns / 775 ns / 10.9 µs** | 515 ns / 480.7 µs / 1,151.9 µs | **106x More Stable (P99.9)** |

<img src="assets/thread_scaling_vm.png" alt="Virtualized 8-vCPU Thread Scaling Sweep — Ubuntu 26.04.1 (UM) & Windows Driver (KM)" width="1000">

**Recommendation for Cloud Deployments:**
Since hypervisor configurations and Linux CPU schedulers (CFS / EEVDF) react differently to constant-rate spinning versus exponential backoff across distributions, **profile both policies on your specific target OS and hypervisor**. By default, the build uses `AdaptiveSpinPolicy`; you can opt into `ExponentialBackoffPolicy` at build time:

```bash
# Enable ExponentialBackoffPolicy via CMake
cmake .. -DUSE_EXPONENTIAL_BACKOFF=ON
```

---

### Windows Kernel-Mode Performance (Driver VM on i7-8086K)
The native Windows kernel implementation (`km/LRUHashTable.h`, using `EX_PUSH_LOCK` and NonPagedPool Mega-Blocks via `ExAllocatePool3`) was validated and benchmarked inside a live Windows driver (`test_drv/TestLruDrv.cpp`) running in an **8-vCPU Windows VM on an Intel Core i7-8086K host**. All correctness, tiny-table, collision, exhaustion, and multi-threaded stress suites passed with zero leaks or BugChecks.

#### Key Kernel Throughput Metrics (8-vCPU Windows VM)

| Workload | Capacity | Throughput (Ops/sec) | Avg Latency |
| :------------------------------------------- | :-------- | :------------------- | :---------- |
| **Lightly Populated 1T (Add / Lookup / Remove)** | 10,000 | **13.67M / 38.89M / 38.81M** | 73 / 25 / 25 ns |
| **Heavily Populated 1T (Add / Lookup / Remove)** | 1,000,000 | **4.35M / 8.80M / 8.00M** | 230 / 113 / 124 ns |
| **Contention: No Evictions (8T)** | 10,000,000 | **20.12M** | 49 ns |
| **Contention: Full-Table Thrashing (8T)** | 1,000 | **10.92M** | 91 ns |
| **Mixed Workload (1 Trimmer, 7 Workers)** | 250,000 | **16.89M** | 59 ns |
| **Read-Heavy Skewed 95% (0% – 100% Safe, 8T)** | 250,000 | **27.56M – 27.77M** | 36 ns |
| **Zipfian 90/1% (0% → 100% Safe, 8T)** | 250,000 | **28.31M → 29.06M** | 35 → 34 ns |
| **Watermark `Trim(0)` (16,008 items)** | 120,000 | **8.24M** | 121 ns |

#### Kernel Thread Scaling Sweep & Tail Latency (Cap: 1,000,000, 8 vCPUs)

| Threads | Ops/Second | Scaling | | Tail Percentile (400k samples, 8T) | Latency |
| :------ | :--------- | :------ | :-: | :--------------------------------- | :---------- |
| **1** | 3,915,025 | 1.00x | | **P50 (Median)** | **300 ns** |
| **2** | 6,970,599 | 1.78x | | **P90** | **600 ns** |
| **4** | 11,741,598 | 2.99x | | **P99** | **1,100 ns** |
| **8** | **15,583,667** | **3.98x** | | **P99.9** | **7,000 ns** |
| | | | | **P99.99** *(VM vCPU preemption)* | **88,000 ns** |

*(Note: Compared to User-Mode spinlocks, every Kernel-Mode operation incurs out-of-line `ntoskrnl.exe` `ExAcquirePushLockExclusive` / `ExReleasePushLockExclusive` calls, `KeEnter/LeaveCriticalRegion`, and NonPagedPool payload allocations inside a virtualized guest—yet still sustains **29M Ops/sec** under Zipfian skew, **3.98x** scaling across 8 vCPUs, and **300 ns median / 1.1 µs P99** latency.)*

---

### Reproducing Benchmarks
* **Windows User-Mode:** Run `test_um` compiled with Microsoft Visual Studio 2026 (`AdaptiveSpinPolicy`).
* **Linux User-Mode:** Run `test_um` on Ubuntu 26.04.1 LTS (8 vCPUs on i7-8086K) compiled with `g++ -O3 -std=c++20` (`AdaptiveSpinPolicy`).
* **Windows Kernel-Mode:** Deploy and run `test_drv/TestLruDrv.cpp` built with Visual Studio 2026 + WDK 11 on a target Windows system or VM, capturing `[LRU]` output via DebugView / WinDbg.

---

## When This Table May Not Be the Best Fit
While this architecture excels under heavy concurrent workloads, it is not a silver bullet. In some scenarios, a standard library composition (such as `std::unordered_map` + `std::list`) may be the more appropriate choice:

* **Massive Datasets (>= 4 Billion Items per Shard):** To maximize cache locality, the table utilizes 32-bit array indices instead of 64-bit pointers for its linked lists, reserving `0xFFFFFFFF` (`INVALID_INDEX`) as the list-termination sentinel. Consequently, a single shard cannot physically address more than `UINT32_MAX - 1` items. If your dataset exceeds this capacity per shard, initialization will safely abort.
* **Extremely Small Tables (< ~100 items):** While the table internally reduces shard counts when capacity is small (enforcing at least 64 items per shard and collapsing to a single shard below **128 entries**), the baseline overhead of hardware hash mixing (`MixHash`), atomic reference counting, and shard routing can dominate on microscopic datasets. In these cases, a simple STL-based LRU protected by a `std::mutex` is often simpler and faster.
* **Strictly Single-Threaded, Non-Refcounted Workloads:** Although this table beats the synchronized `std::shared_mutex` baseline by 1.2x–3.5x even on a single thread, an *unsynchronized* single-threaded STL or flat-hash LRU with no locks, atomics, or intrusive refcounting avoids fixed atomic/barrier costs altogether when thread safety is unnecessary.
* **Highly Memory-Constrained Environments:** To achieve zero OS-heap allocations and prevent lock stalls, this table pre-allocates flat "Mega-Blocks" for its entire maximum capacity upfront. (Note: Runtime placement `new` is still executed within these blocks to construct keys). If your environment cannot afford to pre-allocate the maximum potential memory footprint, you must use a traditional node-based container that allocates memory on demand.

---

## Project Structure
The repository is organized into distinct layers to separate the core hash table logic from the environment-specific wrappers and test suites:

* **`km/`**: Contains the **Kernel-Mode** LRU Hash table implementation.
    * `LRUHashTable.h`: The primary header for use in Windows Driver environments (x64 and ARM64).
	
* **`um/`**: Contains the **User-Mode** LRU Hash table implementation.
    * `lru_hash_table.h`: The cross-platform header for Linux, macOS, and Windows applications (x86_64 and ARM64).
    * `lru_string_key.h`: High-performance string-based key implementation.
	
* **`test_common/`**: Shared test logic used by both kernel and user-mode performance tests.
    * `std_lru_hash_table.h`: A standard library wrapper (`std::unordered_map` + `std::list` + `std::shared_mutex`) used as the baseline for benchmark comparisons.
    * `test_lru_hash_common.h`: Shared performance tests and validation logic.
	
* **`test_km/`**: Test code for verifying kernel-mode logic within a user-mode performance test harness.
    * `TestLRUHashKm.cpp`: The driver-logic test harness, strictly requiring MSVC 2026 on Windows.
	
* **`test_um/`**: Cross-platform user-mode performance test suite.
    * `test_lru_hash.cpp`: The primary benchmark and validation tool used on Linux, macOS, and Windows.
	
* **`test_drv/`**: Actual Windows Kernel driver performance test code for deployment on target systems.
    * `TestLruDrv.cpp`: Windows Kernel driver performance test code.

* **`sample_um/`** : User-mode sample code.
    * `sample_lru_hash.cpp`: User-mode C++ sample showing how to use efficient string-based key with LRU Hash table.

---

## Building test code
### Linux / macOS
Requires a C++20 compliant compiler (GCC or Clang).

*Linux Dependencies:*
The Linux user-mode implementation utilizes `libnuma` to bind per-node Mega-Blocks to physical CPU sockets, mimicking the memory controller routing of
the Windows kernel implementation. You must install the NUMA development headers before building:

```bash
# Ubuntu / Debian
sudo apt-get update
sudo apt-get install libnuma-dev numactl

# RHEL / Fedora / CentOS
sudo dnf install numactl-devel
```

*Using the Build Script (Recommended)*

`./build.sh [--clean | -c] [--hybrid] [--type Release | Debug] [--compiler g++ | clang++]`

```text
Defaults:
 - Build type: Release
 - Compiler: g++
 - Hybrid mode: OFF
 - Reuses existing build/

Options:
-c, --clean → Remove build/ before building
--hybrid    → Enables LRU_USE_EXPONENTIAL_BACKOFF to better mitigate Lock Holder Preemption (LHP) on virtualized hardware. If building on Linux, this will also link jemalloc if installed.
-t, --type  → Set build type (Release or Debug)
--compiler  → Choose compiler (g++ or clang++)
-h, --help  → Show help and exit
```
```bash
# Set permissions (once):
chmod +x ./build.sh

# Standard Release build using default C++ compiler
./build.sh

# Clean Release build using clang++ (Optimized for macOS or specific Linux tests)
./build.sh --clean --type Release --compiler clang++

# Debug build for troubleshooting
./build.sh --clean --type Debug
```

*Using CMake*
The included `CMakeLists.txt` automatically detects your platform, handles `libnuma` linking on Linux, and configures optimized build flags.

```bash
mkdir build && cd build
# Use -DUSE_EXPONENTIAL_BACKOFF=ON for virtualized environments if preferred after profiling
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . -j $(nproc)
```

*Manual Compilation*
If you prefer building without CMake, ensure you include the `-pthread` and `-lnuma` (Linux only) flags for proper linking.

```bash
# GCC (Linux)
g++ -std=c++20 -O3 -march=native -flto=auto -funroll-loops -fomit-frame-pointer -fno-rtti -fexceptions -pthread \
    -I./um -I./test_um -I./test_common test_um/test_lru_hash.cpp -o bin/test_lru_hash -lnuma
	
# Clang (Linux/macOS - omit -lnuma on Mac)
clang++ -std=c++20 -O3 -march=native -flto -funroll-loops -fomit-frame-pointer -fno-rtti -fexceptions -pthread \
    -I./um -I./test_um -I./test_common test_um/test_lru_hash.cpp -o bin/test_lru_hash -lnuma

# Add -DLRU_USE_EXPONENTIAL_BACKOFF to opt into ExponentialBackoffPolicy
```

**Optimizing for Linux Guest VMs:**
Cross-platform thread scaling inside virtual machines often hits bottlenecks due to guest OS scheduler behavior and standard library allocator contention. This implementation
addresses these bottlenecks and improves multi-threaded scaling through two specific mitigations:

* **Hard vCPU Yielding:** Standard `sched_yield()` (via `std::this_thread::yield()`) is frequently treated as a no-op by the Linux CFS/EEVDF scheduler when no other threads are waiting on that 
specific vCPU. This causes "busy-spins" that trigger VM-Exit storms. The spinlock policies mitigate this on Linux by forcing a hard deschedule via `nanosleep({0, 500})` 
once the **`512`-pause threshold** is met, while `ExponentialBackoffPolicy` additionally batches hardware pauses (`1, 2, 4, 8`) to desynchronize polling threads.

* **Allocator Contention (`jemalloc`):** The default `glibc` `malloc` heavily throttles concurrent payload allocations in the benchmark suite. To prevent allocator bottlenecks on Linux, it is highly recommended to link 
against `jemalloc`. This replaces the contention-heavy system heap with a sharded, lock-free allocation strategy that complements the table's internal sharding.
```bash
# Install jemalloc (Ubuntu / Debian)
sudo apt-get install libjemalloc-dev

# Install jemalloc on RHEL / Fedora / CentOS
sudo dnf install jemalloc-devel
```

**Recommended Step:** Running the Benchmark on Linux
To ensure the test suite can accurately benchmark tail latencies, apply NUMA node affinity, and manage thread priorities without requiring full root privileges, it is highly recommended 
to grant the `test_lru_hash` executable the `CAP_SYS_NICE` capability before execution.
```bash
# Ubuntu / Debian
sudo apt install libcap2-bin 

# RHEL / Fedora / CentOS
sudo dnf install libcap          

sudo setcap cap_sys_nice+ep ./build/bin/test_lru_hash
```
### Windows (User-Mode & Kernel-Mode)
Native Visual Studio Solution (`.slnx`) and Project (`.vcxproj`) files are included in the repository.

**User-Mode:** Build using Visual Studio 2026 (or Visual Studio 2022 with the `v143` Platform Toolset).
* Requires C++20 (supports x64 and ARM64).
* NUMA support is handled natively via `VirtualAllocExNuma` (one contiguous Mega-Block per active NUMA node).

**Kernel-Mode:** Build using Visual Studio 2026 and the Windows Driver Kit (WDK 11).
* Requires C++20 (supports x64 and ARM64).
* The implementation utilizes `EX_PUSH_LOCK` and performs cache-line aligned, NUMA-aware Non-Paged Pool Mega-Block allocations via `ExAllocatePool3` with `MM_ANY_NODE_OK` cross-node fallback.
* **IRQL Restriction:** Since the synchronization boundary uses push locks (which operate at `<= APC_LEVEL`), the current kernel implementation **can only be used at `IRQL < DISPATCH_LEVEL`** (i.e., `PASSIVE_LEVEL` or `APC_LEVEL`). For non-trivial keys under extreme contention when all shard nodes are simultaneously in-flight, backoff automatically adapts to the current IRQL (an immediate `0`-interval `KeDelayExecutionThread` timeslice yield at `PASSIVE_LEVEL`, `YieldProcessor()` at `APC_LEVEL`; small trivial keys never leave nodes in-flight). It is not safe for use inside DPC routines or hardware interrupt handlers.

---

## Conclusion & Future Hardware Extrapolation
Per Amdahl's Law, standard global-lock LRU implementations (such as `std::unordered_map` + `std::list` + `std::shared_mutex`) are heavily limited by their sequential synchronization overhead, inevitably leading to lock convoys under heavy contention. By 
utilizing a sharded architecture to isolate synchronization, the Array-Backed table minimizes that sequential fraction, allowing throughput to scale positively with parallel load.

Based on this mechanical sympathy, the performance advantage of this architecture will become even more pronounced on modern hardware topologies:

* **Massive L3 Caches (e.g., AMD 3D V-Cache / Server CPUs):** Utilizing 32-bit array indices and adaptive `LruNode` alignment minimizes the structural memory footprint. This allows significantly larger working sets to reside 
within L3 SRAM, deferring main-memory latency penalties.

* **High Parallelism & NUMA (Threadripper / EPYC / Xeon / Graviton):** Fast 128-bit multiply-and-fold shard mixing (`MixHash`) and contiguous per-NUMA-node Mega-Block allocation evenly disperse workloads across physical sockets while minimizing VMA/TLB overhead. This sustains strong multi-core scaling well past the threshold where standard implementations degrade.

* **Symmetric Core Scaling & Cache Coherency (Ryzen / Threadripper / ARM64):** At extreme core counts, the "Lazy Promotion" optimization bypasses the exclusive lock upgrades required by reader-writer lock designs (`std::shared_mutex`) and skips LRU linked-list mutations on hot reads. This keeps targeted 
`Buckets` and `LruNode` cache lines clean in the Shared (S) state within the MESI protocol, allowing multiple cores across different chiplets to cache the same nodes locally without triggering cross-die write-invalidation traffic.

---

## License 
This project is licensed under the Apache License, Version 2.0. 

You may not use this file except in compliance with the License. You may obtain a copy of the License at:
[http://www.apache.org/licenses/LICENSE-2.0](http://www.apache.org/licenses/LICENSE-2.0)

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, 
either express or implied. See the `LICENSE` file for the specific language governing permissions and limitations.