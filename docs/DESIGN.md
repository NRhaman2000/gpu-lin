# GPU-Lin design

Status: Baselined · Last updated: 2026-12-22 · Implements: [REQUIREMENTS.md](REQUIREMENTS.md)

## 1. Overview

GPU-Lin has two halves joined by a history file. The **GPU side** (CUDA) runs a randomized workload against a target data structure and records one event per operation. The **CPU side** (portable C++17) checks the recorded history for linearizability, minimizes any failure and renders it as a timeline. Only the GPU side requires an NVIDIA GPU; the CPU side builds and runs on any platform, including macOS.

```mermaid
flowchart LR
  subgraph GPU["GPU (CUDA)"]
    W[Workload kernel] -->|calls| A[Adapter] -->|runs ops| T[Target structure]
    W -->|start/end times| R[Recorder]
  end
  subgraph CPU["CPU (C++17)"]
    H[History file] --> C[Checker] -->|FAIL| M[Minimizer] --> V[HTML timeline]
    H -->|JSON| P[Porcupine reference]
    P -. verdicts must agree .-> C
  end
  R -->|event buffer| H
```

## 2. Repository layout

```
gpu-lin/
├── CMakeLists.txt             # GPULIN_ENABLE_CUDA=OFF builds the CPU side only
├── include/gpulin/            # Public headers (host and device)
│   ├── event.h                # Event record shared by both sides
│   ├── history_io.h           # Binary and JSON history I/O
│   ├── model.h                # Sequential specifications
│   └── checker.h              # Checker and minimizer API
├── src/
│   ├── core/                  # CPU: checker, models, I/O, minimizer, visualizer
│   ├── cli/                   # gpulin command-line tool
│   └── cuda/                  # GPU: recorder, workload kernels, adapters
│       ├── adapters/          # One header per target (toy, SlabHash, cuco, stdgpu)
│       └── targets/           # One translation unit per library (ADR 0007)
├── tools/porcupine/           # Go reference checker harness (planned, T1)
├── repro/                    # Standalone reproducers for library findings (public API only)
├── tests/                     # GoogleTest unit tests (CPU) and GPU smoke tests
├── docs/                      # REQUIREMENTS, DESIGN, TEST_PLAN, adr/
└── spikes/                    # Throwaway experiments (timer characterization)
```

## 3. Components

### 3.1 Event record (`include/gpulin/event.h`)

One fixed-size, 48-byte, trivially copyable record per completed operation, identical on host and device.

| Field | Type | Meaning |
| --- | --- | --- |
| `start_ns` | `uint64_t` | `%globaltimer` immediately before the operation is invoked |
| `end_ns` | `uint64_t` | `%globaltimer` after the operation returns and a `__threadfence()` |
| `key` | `uint64_t` | Map key; unused for queues |
| `arg` | `uint64_t` | Input value (`insert`, `enqueue`) |
| `ret_value` | `uint64_t` | Output value (`find`, `dequeue`) when `ret_ok` is set |
| `thread_id` | `uint32_t` | Global thread index |
| `op` | `uint8_t` | `OpType` |
| `ret_ok` | `uint8_t` | Boolean result (inserted, found, erased, enqueued, dequeued) |
| `reserved` | `uint16_t` | Zero |

All operations complete before the kernel returns, so histories contain no pending operations. A kernel that hangs or faults produces no history and is reported as an error, not a verdict.

### 3.2 Recorder (`src/cuda/recorder.cuh`)

Each thread owns the slot range `[tid * ops_per_thread, (tid + 1) * ops_per_thread)` of a preallocated device buffer and writes its events there with plain stores. The recorder uses no atomics, so it adds no contention beyond the target's own. The timer is read with `asm volatile("mov.u64 %0, %%globaltimer;" ::: "memory")`. See [ADR 0002](adr/0002-per-thread-recording-slots.md) and [ADR 0003](adr/0003-globaltimer-history-clock.md).

### 3.3 Workload kernel (`src/cuda/workload.cuh`)

A kernel templated on the adapter type. Thread `tid` seeds a SplitMix64 generator with `mix(seed, tid)` and draws, per operation, an op type from the configured mix, a key uniform in `[0, key_range)` and, if enabled, a `__nanosleep` delay in `[0, max_delay_ns]`.

| Parameter | Default | Purpose |
| --- | --- | --- |
| `threads` | 65,536 | Concurrency level |
| `ops_per_thread` | 16 | History length = threads × ops_per_thread |
| `key_range` | 8,192 | Small ranges raise contention per key; see the scaling table in 3.8 |
| `mix` | 40% insert / 40% find / 20% erase | Operation mix (maps) |
| `max_delay_ns` | 0 | Random delay between operations to vary interleavings |
| `seed` | 1 | Determines every thread's operation sequence |

**Reproducibility.** The seed fixes each thread's sequence of operations and arguments. It does not fix the hardware interleaving, so two runs with the same seed can produce different histories. Every history whose verdict is FAIL is therefore saved, and its verdict is reproducible offline with `gpulin check`.

### 3.4 Adapter interface (`src/cuda/adapters/`)

An adapter is one header that wraps a target. A map adapter provides:

```cpp
struct ExampleMapAdapter {
  static constexpr const char* kName = "example";
  struct DeviceView;                                   // Trivially copyable handle
  static ExampleMapAdapter Create(size_t capacity);    // Host
  DeviceView View();                                   // Host
  void Destroy();                                      // Host
};
struct ExampleMapAdapter::DeviceView {
  __device__ bool Insert(uint32_t key, uint32_t value);   // true if inserted
  __device__ bool Find(uint32_t key, uint32_t* value);    // true if found
  __device__ bool Erase(uint32_t key);                    // true if erased
};
```

Queue adapters provide `Enqueue(uint32_t) -> bool` and `Dequeue(uint32_t*) -> bool` instead. Each adapter documents the target's exact semantics; the checker's model must match them.

**Execution model.** An adapter declares `static constexpr bool kWarpCooperative`. Per-thread adapters (`false`) are called by each thread independently. Warp-cooperative adapters (`true`) require all 32 lanes of a warp to enter every call. For those, the workload kernel runs in rounds: in each round every lane draws one operation, and the warp calls `Insert`, `Erase` and `Find` in that fixed order, each with a per-lane `active` flag. Each lane records `start_ns` immediately before the call that carries its own operation and `end_ns` immediately after it, so the recorded interval still contains the operation's execution.

```cpp
// Warp-cooperative variant. The DeviceView makes one Worker per thread, which
// holds per-warp library state (SlabHash's allocator) for the whole kernel.
// All 32 lanes call each function; `active` selects the lanes with work.
__device__ Worker DeviceView::MakeWorker() const;
__device__ bool Worker::Insert(bool active, uint32_t key, uint32_t value);
__device__ bool Worker::Erase(bool active, uint32_t key);
__device__ bool Worker::Find(bool active, uint32_t key, uint32_t* value);
```

The round-based kernel is `MapWarpWorkloadKernel` in `src/cuda/warp_workload.cuh`. A call is skipped when no lane of the warp needs it (`__any_sync`). Threads past `threads` in the last warp take part as inactive lanes and record nothing, so `--threads 1` runs one real lane with 31 inactive ones. `RunAdapter` (`run_adapter.cuh`) picks the kernel from `kWarpCooperative`; both kernels use 256-thread blocks, a whole number of warps.

**Adapter choices.** Each choice below shapes what a run exercises and is part of what a result means.

| Target | Table size | Notes |
| --- | --- | --- |
| `slabhash` | `ceil(keys / 24)` buckets of 15-pair slabs | Most buckets need a second slab, so chained slabs and the allocator are always exercised. The adapter builds the device context itself (`initParameters`) because `GpuSlabHash` keeps it private and exits on CUDA errors; table layout, hash and allocator are the library's. Hash seed fixed at 1. |
| `cuco-static-map` | `4 × keys` slots, rounded up by cuco | Empty key `0xFFFFFFFF`, erased key `0xFFFFFFFE`, empty value `0xFFFFFFFF`. Find reads the value through the returned iterator. |
| `stdgpu-unordered-map` | `4 × keys` entries | Find reads the value through the returned iterator. A refused insert on a full table would show as a FAIL, so capacity is kept far above the key count. |

**Target semantics.** Verified against each library's source at the pinned commit.

| Target | Pinned commit | Device API used | `Insert` on existing key | `Erase` | Concurrent mixed ops | Execution | Reserved values |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Toy (correct, buggy) | n/a | Section 3.5 | No overwrite; returns false | Yes (tombstone); returns true if erased | Yes | Per-thread | Keys `0xFFFFFFFE`, `0xFFFFFFFF` |
| [SlabHash](https://github.com/owensgroup/SlabHash) | `eec7135` (2020-04-06) | `GpuSlabHashContext<…, ConcurrentMap>`: `insertPairUnique`, `searchKey`, `deleteKey` | No overwrite; returns false ([insert.cuh](https://github.com/owensgroup/SlabHash/blob/eec7135a3e5d40ba7fb9a7e88f7bd6d49abc4dee/src/concurrent_map/warp/insert.cuh)). `insertPair` allows duplicate keys and is not used. | Yes; deletes the first instance; returns true if the removed pair held the key ([delete.cuh](https://github.com/owensgroup/SlabHash/blob/eec7135a3e5d40ba7fb9a7e88f7bd6d49abc4dee/src/concurrent_map/warp/delete.cuh)) | Yes; the library's own [concurrent kernel](https://github.com/owensgroup/SlabHash/blob/eec7135a3e5d40ba7fb9a7e88f7bd6d49abc4dee/src/concurrent_map/device/concurrent_kernel.cuh) mixes insert, delete and search in one kernel | Warp-cooperative (`__ballot_sync(0xFFFFFFFF, …)`); requires the SlabAlloc allocator, initialized per warp | Key and value `0xFFFFFFFF` (`EMPTY_KEY`, `SEARCH_NOT_FOUND`) |
| [cuCollections](https://github.com/NVIDIA/cuCollections) `static_map` | `d3f8e61` (2026-12-11) | `static_map_ref` with `cuco::insert`, `cuco::find`, `cuco::erase`; `linear_probing<1, …>` | No overwrite; returns false ([static_map_ref.inl](https://github.com/NVIDIA/cuCollections/blob/d3f8e6129b2c56267ac6c419baf4bcd9395d7663/include/cuco/detail/static_map/static_map_ref.inl)); `insert_or_assign` overwrites and is not used | Yes; requires an erased-key sentinel distinct from the empty sentinel; returns true if erased | Yes: "Concurrent modify and lookup will be supported if both kinds of operators are specified during the ref construction" ([static_map.cuh](https://github.com/NVIDIA/cuCollections/blob/d3f8e6129b2c56267ac6c419baf4bcd9395d7663/include/cuco/static_map.cuh)) | Per-thread with probing CG size 1 (library default is 4) | Empty key, erased key and empty value sentinels, chosen by the adapter |
| [stdgpu](https://github.com/stotko/stdgpu) `unordered_map` | `503c63a` (2026-09-12) | `insert`, `find`, `erase` (device) | No overwrite; `insert` returns `{end(), false}` when the key exists ([unordered_map.cuh](https://github.com/stotko/stdgpu/blob/503c63af2dcdfac4dfeb36c261a5dd37466a5f55/src/stdgpu/unordered_map.cuh)) | Yes; returns 1 if erased, 0 otherwise | Yes; per-bucket locks with `try_lock` and retry on `failed_collision` ([unordered_base_detail.cuh](https://github.com/stotko/stdgpu/blob/503c63af2dcdfac4dfeb36c261a5dd37466a5f55/src/stdgpu/impl/unordered_base_detail.cuh)). Not stated in the documentation. | Per-thread | None; `insert` also fails when the table or excess list is full, so capacity is sized above the insert count |

**Hypotheses from source review.** The review found code paths that could violate the register model. They are recorded as hypotheses to test, not as confirmed bugs.

| ID | Target | Observation | Possible violation | Sequential or concurrent |
| --- | --- | --- | --- | --- |
| H1 | SlabHash | `insertPairUnique` checks for an existing key only within the slab it is inspecting before claiming an empty slot there; `deleteKey` returns slots to empty | After a delete frees a slot in an earlier slab, a second insert of a live key succeeds (duplicate key) | Possibly sequential |
| H2 | SlabHash | `deleteKey` locates the key with a plain load, then removes the slot with an unconditional `atomicExch` | If the slot changed in between, another key's pair is removed while the call returns false (lost key) | Concurrent |
| H3 | SlabHash | `searchKey` reads the key and value words with separate 32-bit loads by different lanes | A concurrent delete and insert between the two loads returns a value never stored with that key (torn read) | Concurrent |
| H4 | cuCollections | Insert probing stops at the first empty or erased slot in the probe window and claims it, without checking later windows for the key | After an erase earlier in a key's probe sequence, inserting a live key succeeds (duplicate key) | Possibly sequential |
| H5 | stdgpu | `try_insert` locks the home bucket when it is empty but the end of the overflow list when it is occupied; `try_erase` can empty the home bucket in between | Two inserts of the same key, one into the emptied bucket and one into the list, both succeed (duplicate key) | Concurrent |

### 3.5 Toy tables (`src/cuda/adapters/toy_map.cuh`)

Open addressing with linear probing over 64-bit slots. The high 32 bits hold the key word and the low 32 bits the value, so a key and its value change together in one `atomicCAS`. The key word is the key, `0xFFFFFFFF` (empty), or the key with bit 31 set (erased). Keys must be below 2^31.

An erased slot keeps its key and is revived by the next insert of that key, so a key occupies at most one slot for the table's lifetime. Probe sequences stay short however often a key is inserted and erased, and the capacity only needs to exceed the key range (the runner uses four slots per key).

- **Insert:** probe from `hash(key)`. Return false at a live slot holding `key`. At an empty slot or the erased slot of `key`, `atomicCAS(seen → packed)`; on failure, re-read the same slot.
- **Find:** probe until an empty slot or a slot holding `key`; return its value if live.
- **Erase:** probe likewise; `atomicCAS(live → erased)` on the live slot of `key`, keeping the value.

A key is never claimed in two slots: an insert claims an empty slot only after passing every earlier slot of the probe sequence, and slots never become empty again.

Planted variants (TEST_PLAN P1 to P3) each replace one atomic step:

| Target | Change |
| --- | --- |
| `toy-p1` | Insert claims an empty or erased slot with a plain store |
| `toy-p2` | Insert revives an erased slot by CAS on the key word alone, then writes the value with a separate store |
| `toy-p3` | Erase marks the slot erased with a plain store |

### 3.6 History file (`include/gpulin/history_io.h`)

Little-endian binary file: a 128-byte header followed by `num_events` `Event` records.

| Offset | Field | Type | Notes |
| --- | --- | --- | --- |
| 0 | `magic` | `char[8]` | `"GPULIN\0\1"` |
| 8 | `version` | `uint32_t` | 1 |
| 12 | `event_size` | `uint32_t` | 48; rejects mismatched builds |
| 16 | `num_events` | `uint64_t` | |
| 24 | `kind` | `uint32_t` | 0 = map, 1 = queue |
| 28 | reserved | `uint32_t` | Zero |
| 32 | `seed`, `threads`, `ops_per_thread`, `key_range`, `max_delay_ns` | `uint64_t` × 5 | Run configuration |
| 72 | `target` | `char[28]` | Adapter name, NUL-padded |
| 100 | `gpu` | `char[28]` | Device name, NUL-padded |

`gpulin export --json` writes the Porcupine format: one object per event with `ClientId`, `Input`, `Call`, `Output` and `Return`.

### 3.7 Sequential models (`include/gpulin/model.h`)

- **Register map (per key):** state = absent or a value. `insert` succeeds only when absent; `find` returns the value if present; `erase` succeeds only when present.
- **FIFO queue:** state = sequence of values. `dequeue` on an empty queue returns `ret_ok = false`.

### 3.8 Checker (`src/core/checker.cc`)

The Wing-Gong algorithm with Lowe's memoization:

1. **Partition.** Map histories are split by key ([ADR 0004](adr/0004-per-key-partitioning.md)); each partition is checked independently and in parallel on CPU threads. Queue histories are checked whole.
2. **Order.** Operation X precedes Y iff `X.end_ns < Y.start_ns` (strict). Equal timestamps are treated as concurrent.
3. **Search.** Maintain a doubly linked list of call and return entries sorted by time. Repeatedly take the earliest call entry whose operation is minimal, apply it to the model, and continue if the model's result matches the recorded result; otherwise try the next candidate, backtracking on dead ends.
4. **Memoize.** Cache each visited `(bitset of linearized ops, model state)` pair and prune revisits.
5. **Result.** PASS, or FAIL with the failing partition and the longest linearizable prefix found.
6. **Budget.** The search stops with TIMEOUT when it exceeds `max_states` or when its cache exceeds its share of `max_memory_bytes` (default 2 GiB over all workers). `max_seconds` adds a wall-clock limit for the whole check.
7. **Early stop.** With `stop_at_first_failure`, the first failing partition ends the check. The verdict is still exact (FAIL); partitions not yet decided are counted in `CheckResult::unchecked`, never reported as PASS. Proving FAIL can take far longer than finding PASS, because every alternative must be exhausted; on a T4 P3 history at 64 threads per key, a full check took minutes per run while the first failing key was found in well under a second on CPU-simulated equivalents.

**Map partitions** use the specialized search of [ADR 0005](adr/0005-specialized-map-search.md) (`Algorithm::kMap`, the default). The steps above describe the general search (`Algorithm::kGeneric`), which queues always use.

**Scaling (measured 2026-12-17 and 2026-12-19, synthetic histories of 1,048,576 operations, 4 cores).** Cost grows with the number of operations on one key that overlap in time.

| Overlapping operations per key | General search | Map search |
| --- | --- | --- |
| about 8 | 1.9 s | 0.3 s |
| about 16 | Budget reached | Not measured separately |
| about 64 | Budget reached | 2.4 s |
| about 1,000 | Budget reached | Budget reached |

On a T4, real overlap is higher than in the synthetic histories: the general search reached its budget at 65,536 threads and 8,192 keys (TEST_REPORT).

### 3.9 Minimizer (`src/core/minimize.cc`, `include/gpulin/minimize.h`)

Shrinks the events of a failing partition to a witness whose failure implies the original's ([ADR 0006](adr/0006-sound-minimization.md)), by repeating three reductions until none applies:

1. Delta debugging restricted to state-preserving operations (finds and failed operations).
2. Keeping the shortest failing prefix that ends at a quiescent point (binary search).
3. For maps, dropping the longest prefix that ends at a quiescent point where the key must be absent, if the rest still fails (at most 64 cut points are tried).

Witnesses start from the empty state. The first version (unrestricted ddmin) was found unsound on 2026-12-17: it reduced a planted-bug history to one erase whose insert it had removed.

### 3.10 Visualizer (`src/core/visualize.cc`, `include/gpulin/visualize.h`)

`WriteTimelineHtml` writes one self-contained HTML file with inline SVG and no external dependencies: one row per thread, one bar per operation from `start_ns` to `end_ns`, labelled with the call and result (also as a hover title), followed by a table of the events in start order. It is meant for witnesses and rejects histories above 5,000 events.

### 3.11 Command-line interface (`src/cli/`)

One tool, `gpulin`, with four commands. The commands live in the library `gpulin_cli` (`src/cli/cli.h`) and `main.cc` only forwards its arguments, so the unit tests (U10) run them in-process. `run` is compiled in only when the GPU side is built (`GPULIN_HAVE_CUDA`); the other three work on saved files and build on any platform.

```
gpulin run    --target NAME [--threads N] [--ops N] [--keys N] [--mix I/F/E]
              [--delay NS] [--seed N] [--runs N] [--fixed-seed] [--out DIR]
              [--check-seconds S]
gpulin check  HISTORY.bin [--jobs N] [--seconds S] [--first] [--witness PREFIX]
gpulin view   HISTORY.bin --html OUT.html [--key K]
gpulin export HISTORY.bin --json OUT.json
```

- `run` runs the workload `--runs` times, adding one to the seed for each run unless `--fixed-seed` is given. It stops with an error if any recorded event differs from the planned operation, checks with `stop_at_first_failure` and a wall-clock limit of `--check-seconds` (default 300), and for each failing run saves the history, a witness (`-min.bin`) and its timeline (`-min.html`) in `--out` (default `histories`). Without `--target` it lists the targets of the build: `toy`, `toy-p1` to `toy-p3`, `toy-warp`, and `slabhash`, `cuco-static-map` and `stdgpu-unordered-map` when their build options are on. No queue target exists yet.
- `check` checks every partition of a saved history, or stops at the first failing one with `--first`. It lists up to 10 failing partitions and prints the minimized witness of the first; `--witness PREFIX` also saves it as `PREFIX.bin` and `PREFIX.html`.
- `view` writes the timeline of the whole history, or of one key with `--key`. The timeline holds at most 5,000 events, so a full-size history needs `--key` or a witness.
- `export` writes the JSON read by the Porcupine reference checker (T1).

Exit status: 0 = PASS, 1 = error, 2 = at least one FAIL, 3 = TIMEOUT with no FAIL.

## 4. Build

CMake 3.24+, C++17. Option `GPULIN_ENABLE_CUDA` (default ON when a CUDA compiler is found) adds `src/cuda/` and the GPU commands. With it OFF, the core library, CLI (`check`, `export`, `view`) and unit tests build with any C++17 compiler. CUDA architectures default to `75;80;86;89;90`.

Library targets are off by default and enabled one by one (ADR 0007):

| Option | Downloads (pinned) |
| --- | --- |
| `GPULIN_WITH_SLABHASH` | SlabHash `eec7135a`, with its SlabAlloc submodule `d6550289` |
| `GPULIN_WITH_CUCO` | cuCollections `d3f8e612` and CCCL `v3.6.1` (`51ff67e0`, checked at configure time) |
| `GPULIN_WITH_STDGPU` | stdgpu `503c63af`, built with its tests, examples and benchmarks off |

## 5. Decision records

| ADR | Decision |
| --- | --- |
| [0001](adr/0001-cpu-checker-first.md) | The checker runs on the CPU |
| [0002](adr/0002-per-thread-recording-slots.md) | Events are recorded into per-thread slots without atomics |
| [0003](adr/0003-globaltimer-history-clock.md) | `%globaltimer` is the history clock, with strict ordering |
| [0004](adr/0004-per-key-partitioning.md) | Map histories are checked per key |
| [0005](adr/0005-specialized-map-search.md) | Map partitions use a search specialized for the register model |
| [0006](adr/0006-sound-minimization.md) | The minimizer applies only reductions that preserve failure |
| [0007](adr/0007-library-per-translation-unit.md) | Each third-party library is compiled in its own translation unit |

## 6. Traceability

| Requirement | Design element |
| --- | --- |
| FR1 | 3.1, 3.2, 3.3 |
| FR2 | 3.7, 3.8 |
| FR3 | 3.9, 3.10 |
| FR4 | 3.4 |
| FR5 | 3.3, 3.11 |
| NFR1 | 3.8 step 2, ADR 0003 |
| NFR2 | 3.8 steps 1 and 4, ADR 0004 |
| NFR3 | 3.2, TEST_PLAN T6 |
| NFR4 | 4 |

## 7. Change log

| Date | Change |
| --- | --- |
| 2026-12-16 | Initial design |
| 2026-12-16 | 3.4: target semantics verified against source; warp-cooperative execution model added for SlabHash; hypotheses H1 to H4 recorded |
| 2026-12-16 | 3.6: header offsets specified; `target` and `gpu` reduced to 28 bytes each so the header totals 128 bytes (found during implementation) |
| 2026-12-17 | 3.5: erased slots keep their key, so tombstones no longer grow probe sequences; planted variants specified; reserved key `0xFFFFFFFE` replaced by bit 31 |
| 2026-12-17 | 3.8: memory budget added; measured scaling limit recorded; 3.3: default `key_range` raised from 64 to 8,192 to stay within it |
| 2026-12-17 | 3.9: deletion-based ddmin found unsound for state-changing operations; minimizer marked for redesign |
| 2026-12-17 | 3.11: target names `toy-p1` to `toy-p3` replace `toy-buggy`; interim `gpulin_run` driver documented |
| 2026-12-19 | 3.8: map partitions use the specialized search of ADR 0005; scaling table updated |
| 2026-12-19 | 3.8: early stop and wall-clock limit; 3.9: minimizer redesigned (ADR 0006); 3.10: visualizer specified as built; 3.11: driver saves witness and timeline |
| 2026-12-19 | 3.4: round-based kernel built (`warp_workload.cuh`) with the `Worker` interface; adapters for SlabHash, cuCollections and stdgpu with their sizing choices; hypothesis H5 (stdgpu) added from source review; 3.11 and 4: library targets and build options (ADR 0007) |
| 2026-12-19 | 3.10: timeline page sets a white background, so it stays readable in dark-mode viewers |
| 2026-12-19 | 3.4: SlabHash adapter keeps the library context in device memory and uses it by pointer (the device-side copy called a host-only operator, the suspected cause of the malformed SlabHash histories in TEST_REPORT run 4); target `toy-warp` tests the round-based kernel alone |
| 2026-12-20 | 2: `repro/` added for standalone reproducers of findings |
| 2026-12-22 | 3.11: the `gpulin` tool replaces the interim `gpulin_run` driver, with `check`, `view` and `export`; exit status 3 added for TIMEOUT without FAIL; 2: Porcupine harness marked as planned |
