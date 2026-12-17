Here’s the complete file. Replace everything in docs/REQUIREMENTS.md with it. It’s also attached as REQUIREMENTS.md if you’d rather download it.

It includes the three changes from Step 1: the Baselined status and date, the fixed FR5 row, and the change log. I also made one small fix to the test-targets table. It called the correct toy table “lock per bucket”, but the design uses lock-free open addressing, so I updated that row and logged the change.

# GPU-Lin requirements

Status: Baselined · Last updated: 2026-12-10

## 1. Purpose

GPU-Lin tests concurrent data structures that run on NVIDIA GPUs (hash maps and queues) for **linearizability**. It runs many GPU threads against the structure, records every operation with GPU timestamps, and checks whether some one-at-a-time order explains all the results. When none does, it reports a minimal failing example.

## 2. Users

- Developers of GPU data structure libraries who want to find concurrency bugs
- Researchers comparing GPU data structures for correctness as well as speed

## 3. Functional requirements

| ID | Requirement | Verification |
| --- | --- | --- |
| FR1 | Record histories of `insert`, `find` and `erase` on GPU hash maps, and `enqueue` and `dequeue` on GPU queues, from at least 10,000 concurrent threads | Run with 65,536 threads; history file contains every operation |
| FR2 | Check a history against a sequential model and output PASS or FAIL | Agreement with Porcupine on 1,000 histories |
| FR3 | On FAIL, output a minimal failing sub-history and an HTML timeline of it | Planted-bug runs produce a timeline of 10 operations or fewer |
| FR4 | Adding a new data structure needs only one adapter file | Count the lines in each adapter |
| FR5 | Configurable thread count, key range, operation mix and random delays; the seed fixes every thread's operation sequence, and every failing history is saved so its verdict can be reproduced | Same seed gives identical per-thread operation sequences; a saved FAIL history re-checks as FAIL |

## 4. Non-functional requirements

| ID | Requirement | Target |
| --- | --- | --- |
| NFR1 | No false alarms: every reported violation is real | 0 false FAILs on the correct toy table across all verification runs |
| NFR2 | Checking speed for a hash-map history of 1,000,000 operations | Under 60 s on a laptop-class CPU (provisional; revisit after design) |
| NFR3 | Recording overhead is measured and reported | Throughput with and without the recorder, in TEST_REPORT.md |
| NFR4 | Runs on NVIDIA GPUs with compute capability 7.0 or newer | Tested on at least one GPU (T4, compute capability 7.5) |

## 5. Timer characterization (`spikes/timer_test.cu`)

| Measurement | Run 1 | Run 2 | Run 3 |
| --- | --- | --- | --- |
| GPU and compute capability | Tesla T4, 7.5 (40 SMs) | Tesla T4, 7.5 (40 SMs) | Tesla T4, 7.5 (40 SMs) |
| Atomic counter matches (yes/no) | Yes (327,680) | Yes (327,680) | Yes (327,680) |
| End before start (count) | 0 | 0 | 0 |
| Zero-length operations (%) | 96 (0.0%) | 128 (0.0%) | 288 (0.1%) |
| Effective tick, median gap (ns) | 32 | 32 | 32 |
| Median operation duration (ns) | 12,288 | 14,336 | 15,488 |
| Cross-SM causality violations (count) | 0 | 0 | 0 |
| Pairs on different SMs | 61 / 64 | 61 / 64 | 61 / 64 |

**Conclusion:** On a Tesla T4 (driver 580.82, CUDA 13.0), `%globaltimer` is monotonic and causally consistent across SMs, with a stable 32 ns effective tick and at most 0.1% zero-length operations. It is suitable as the GPU-Lin history clock.

## 6. Test targets

| Target | Kind | Why it's included | Pinned version |
| --- | --- | --- | --- |
| Toy table (correct) | Hash map, lock-free open addressing | Control: must always PASS (validates NFR1) | n/a |
| Toy table (buggy) | Hash map, check-then-insert with no CAS | Control: must FAIL (validates detection) | n/a |
| SlabHash | Hash map | Known insert race reported by WarpSpeed (2025) | |
| cuCollections `static_map` | Hash map | NVIDIA reference library | |
| stdgpu `unordered_map` | Hash map | Popular STL-style GPU library | |
| Simple GPU queue | Queue | Covers non-splittable histories | |

## 7. Out of scope

- AMD (HIP) and Intel GPUs.
- Proofs of correctness. GPU-Lin is a testing tool and cannot establish the absence of bugs.
- GPU memory-model litmus testing (covered by GPUHarbor and GPUMC).
- GPU-accelerated checking (possible future work).

## 8. Glossary

- **History:** the list of every recorded operation with its start time, end time and result
- **Linearizable:** some one-at-a-time order of the operations respects real-time order and matches every result
- **Adapter:** a small wrapper that connects GPU-Lin to one data structure library

## 9. Change log

| Date | Change |
| --- | --- |
| 2026-12-10 | Baselined |
| 2026-12-10 | FR5: reproducibility covers operation sequences and saved failing histories; GPU interleavings are not reproducible (found during design) |
| 2026-12-10 | Test targets: correct toy table described as lock-free open addressing, matching DESIGN.md 3.5 |