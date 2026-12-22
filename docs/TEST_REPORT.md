# GPU-Lin test report

Results for the tests in [TEST_PLAN.md](TEST_PLAN.md). Each entry gives the build, hardware and exact command.

## Environment

| Item | Value |
| --- | --- |
| Date | 2026-12-18 |
| GPU | Tesla T4 (sm_75), driver 580.82.07, Google Colab |
| Commit | `7ef174f` |
| Build | `-DGPULIN_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75`; 39/39 unit tests passed |

All runs used `gpulin_run` (now `gpulin run`, with the same flags) with the default operation mix (40% insert, 40% find, 20% erase).

## Results

| Test | Command (abbreviated) | Result | Status |
| --- | --- | --- | --- |
| T4 | `--target toy --threads 65536 --ops 16 --keys 8192 --runs 1` | 1,048,576 events, 0 malformed; verdict TIMEOUT (144 s) | Recording: pass. Verdict: see limitation below |
| T4 | `--target toy --threads 65536 --ops 16 --keys 65536 --runs 1` | 1,048,576 events, 0 malformed, PASS in 0.78 s | Pass |
| T5 | `--target toy --threads 65536 --ops 16 --keys 8192 --seed 42 --runs 2 --fixed-seed` | Both runs 0 malformed, so both issued the identical planned per-thread sequences | Pass |
| T5 | `--target toy-p1 --threads 64 --ops 64 --keys 8 --runs 20` | Every saved FAIL history re-read from disk re-checked as FAIL | Pass |
| T2 | `--target toy --threads 64 --ops 64 --keys 8 --runs 100` | 0 FAIL, 0 TIMEOUT | Pass |
| T2 | `--target toy --threads 65536 --ops 16 --keys 8192 --runs 100` | Stopped: each run reached TIMEOUT | Not run; see limitation |
| T3 | `--target toy-p1 --threads 64 --ops 64 --keys 8 --runs 100` | 100 FAIL (100%) | Pass |
| T3 | `--target toy-p2 ...` same settings | 97 FAIL (97%) | Pass |
| T3 | `--target toy-p3 ...` same settings | 100 FAIL (100%) | Pass |
| T3 | Minimized timeline ≤ 10 operations | Not measured; minimizer redesign pending (DESIGN 3.9) | Open |

Additional measurement: `--target toy --threads 8192 --ops 16 --keys 8192 --runs 1` gave 131,072 events, 0 malformed, PASS in 0.07 s.

## Limitation: checker capacity on full-size runs

At 65,536 threads and 8,192 keys (about 8 threads per key), the general search exceeded its budget on every run. On the T4 the operations on one key overlap more than in the CPU simulation used to set that default (DESIGN 3.8). At 65,536 keys (about 1 thread per key) and at 8,192 threads with 8,192 keys, the same check finished in under a second. Full-size runs with real contention therefore need a faster checker for maps. Until one exists, high-contention testing uses small thread counts, where the checker detected all three planted bugs at 97 to 100 percent.

## Run 2: specialized map search (ADR 0005)

| Item | Value |
| --- | --- |
| Date | 2026-12-18 |
| GPU | Tesla T4, Google Colab (same environment as above) |
| Commit | `afe5217` |
| Build | 42/42 unit tests passed |

| Test | Command (abbreviated) | Result | Status |
| --- | --- | --- | --- |
| T2 | `--target toy --threads 65536 --ops 16 --keys 8192 --runs 20` | 0 FAIL, 0 TIMEOUT | Pass (run 1: every run reached TIMEOUT) |
| T3 | `--target toy-p1 --threads 65536 --ops 16 --keys 1024 --runs 5` | 5 FAIL (100%) | Pass |
| T3 | `--target toy-p2 ...` same settings | 5 FAIL (100%) | Pass |
| T3 | `--target toy-p3 ...` same settings | 5 FAIL (100%) | Pass; slow (the three targets together took 14 minutes, almost all of it P3) |

Contention ladder, correct table, 65,536 threads × 16 operations, one run each:

| Keys | Threads per key | Verdict | Check time |
| --- | --- | --- | --- |
| 4,096 | 16 | PASS | 0.39 s |
| 1,024 | 64 | PASS | 0.39 s |
| 256 | 256 | PASS | 2.07 s |
| 64 | 1,024 | TIMEOUT | 40.98 s |

Findings:

- The map search checks full-size runs with up to 256 threads per key in about 2 seconds on Colab's CPU. The general search reached its budget at 8.
- Proving FAIL for P3 (a double erase) at 64 threads per key takes minutes per run: the search tries many insert orders before it exhausts them. A faster proof for this case is open work.

## Run 3: early stop, sound minimizer, timelines (ADR 0006)

| Item | Value |
| --- | --- |
| Date | 2026-12-18 |
| GPU | Tesla T4, Google Colab |
| Commit | `f86b4b2` |
| Build | 52/52 unit tests passed |

| Test | Command (abbreviated) | Result | Status |
| --- | --- | --- | --- |
| T4 | `--target toy --threads 65536 --ops 16 --keys 8192 --runs 1` | 1,048,576 events, 0 malformed, PASS in 0.43 s | Pass (run 1: TIMEOUT) |
| T5 | Same seed twice, then saved P1 failures re-read | Both runs 0 malformed and PASS; saved histories re-check as FAIL; witness and timeline saved | Pass |
| T2 | `--target toy --threads 64 --ops 64 --keys 8 --runs 100` | 0 FAIL, 0 TIMEOUT | Pass |
| T2 | `--target toy --threads 65536 --ops 16 --keys 8192 --runs 20` | 0 FAIL, 0 TIMEOUT | Pass |
| T3 | P1, P2, P3 at `--threads 64 --ops 64 --keys 8 --runs 100` | 100%, 96%, 100% detected | Pass |
| T3 | P1, P2, P3 at `--threads 65536 --ops 16 --keys 1024 --runs 5` | 5/5 each; all 15 runs took 11 s in total (run 2: 14 minutes) | Pass |

Contention ladder, correct table, one run each: 4,096 keys PASS 0.38 s; 1,024 keys PASS 0.37 s; 256 keys PASS 0.82 s; 64 keys TIMEOUT 81.86 s.

Witness sizes for the 296 failing T3 runs at 64 threads and 8 keys (from `t3.log`; 287 lines counted in the 10 most frequent sizes shown):

| Events in witness | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 10 | 12 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Runs | 9 | 54 | 54 | 48 | 53 | 27 | 22 | 10 | 5 | 5 |

282 of the 287 counted witnesses have 10 events or fewer; 5 have 12. The T3 timeline criterion (≤ 10 operations) is met by the large majority of runs but not by every run. Example (P3, seed 1, 6 events): two concurrent successful inserts and one erase, then three overlapping erases that all report success, which no single map can produce.

## Run 4: library targets (kit 5)

| Item | Value |
| --- | --- |
| Date | 2026-12-19 |
| GPU | Tesla T4, Google Colab |
| Commit | `e4a61d7` |
| Build | 52/52 unit tests passed; all three library targets built |

| Test | Target | Result | Status |
| --- | --- | --- | --- |
| Smoke (65,536 threads × 16 ops, 8,192 keys) | `slabhash` | 1,048,576 of 1,048,576 events malformed | **Invalid**: recording fault, see below |
| Smoke | `cuco-static-map` | 0 malformed, FAIL | Finding F1 |
| Smoke | `stdgpu-unordered-map` | 0 malformed, PASS in 0.75 s | Pass |
| T10 (1 thread, 2,048 ops, 64 keys, 10 runs) | `slabhash` | All events malformed | Invalid |
| T10 | `cuco-static-map` | 10 of 10 FAIL; every witness is 2 events | Finding F1 (sequential) |
| T10 | `stdgpu-unordered-map` | 0 of 10 FAIL | Pass |
| T9 (100 runs each at 8, 64, 1,024 keys) | `slabhash` | No result (malformed) | Invalid |
| T9 | `cuco-static-map` | 100%, 100%, 100% FAIL, 0 TIMEOUT | Finding F1 |
| T9 | `stdgpu-unordered-map` | 0 FAIL, 0 TIMEOUT in all 300 runs (1 s, 2 s, 42 s) | Pass; not observed |
| T11 H1, H2, H3 | `slabhash` | All events malformed | Not tested |
| T11 H4 (1 thread, 4,096 ops, mix 40/20/40, 10 runs) | `cuco-static-map` | 10 of 10 FAIL, 2-event witnesses | Consistent with H4; see F1 |
| T11 H5 (256 threads, 8 keys, mix 50/0/50, 100 runs) | `stdgpu-unordered-map` | 0 FAIL | Not observed in 100 runs |

**SlabHash recording fault.** Every event differed from the plan and the history had a single key, which means the kernel's event buffer was never written, although the launch reported no CUDA error. The SlabHash adapter copied the library's device context inside the kernel; that copy constructor calls the allocator context's assignment operator, which is host-only, so the device code relied on undefined behaviour. This is the most likely cause, not yet a confirmed one. Kit 5.1 keeps one copy of the context in device memory and uses it by pointer, adds target `toy-warp` (the correct toy table driven by the round-based kernel) to test the kernel apart from any library, and prints the first malformed event. The SlabHash results above are void and must be rerun.

**Finding F1: `cuco-static-map` reports two successful inserts of a key with no successful erase between them.** Example witness (H4, seed 1, key 3, one thread): `insert(3, 1097) -> ok` at 0–416 ns, then `insert(3, 1132) -> ok` at 50,752–51,584 ns. The map started without key 3, and the minimizer only removes operations that cannot change state, so no successful erase of key 3 lies between the two. A correct map returns false for the second insert. The failure occurs with a single thread, so it is sequential, not a race. It matches hypothesis H4 from the source review: insert claims the first empty or erased slot in the probe sequence and returns before reaching a later slot that already holds the key. cuCollections' own erase test (`tests/static_map/erase_test.cu` at `d3f8e61`) erases and re-inserts whole key sets and does not cover re-inserting a key that is still present after another key was erased.

Status of F1: observed on the T4 in 321 of 321 saved witnesses. Before it is reported upstream: (1) confirm the adapter against the documented semantics of `insert` with an erased-key sentinel; (2) write a deterministic reproducer with a few hand-picked keys that share a probe sequence; (3) search the cuCollections issue tracker for an existing report.

Witness sizes, all targets (10 most frequent sizes; every saved witness is from `cuco-static-map`):

| Events in witness | 2 | 3 | 4 | 5 | 8 | 18 | 98 | 117 | 118 | 130 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Runs | 25 | 9 | 8 | 7 | 8 | 4 | 4 | 6 | 5 | 4 |

The large witnesses (98 to 130 events) are most likely from the full-size T9 runs, which have no quiescent point near the failure ; this is the limit already noted for ADR 0006.

## Run 5: library targets after the SlabHash adapter fix (kit 5.1)

| Item | Value |
| --- | --- |
| Date | 2026-12-20 |
| GPU | Tesla T4, Google Colab (CUDA 13.0, driver 580.82.07) |
| Commit | `0cbbde9` |
| Build | 52/52 unit tests passed; all library targets built |

| Test | Target | Result |
| --- | --- | --- |
| Smoke (65,536 threads × 16 ops, 8,192 keys) | `toy-warp` | 0 malformed, PASS in 0.58 s: the round-based kernel records correctly |
| Smoke | `slabhash` | 0 malformed, FAIL |
| Smoke | `cuco-static-map` | 0 malformed, FAIL |
| Smoke | `stdgpu-unordered-map` | 0 malformed, PASS |
| T10 (1 thread, 2,048 ops, 64 keys, 10 runs) | `slabhash` | 10 of 10 FAIL, every witness 2 events |
| T10 | `cuco-static-map` | 10 of 10 FAIL, every witness 2 events (same as run 4) |
| T10 | `stdgpu-unordered-map` | 0 of 10 FAIL |

T9, 100 runs per cell, 0 TIMEOUT anywhere:

| Target | 8 keys (256 threads) | 64 keys (2,048 threads) | 1,024 keys (65,536 threads) |
| --- | --- | --- | --- |
| `slabhash` | 19 FAIL | 100 FAIL | 100 FAIL |
| `cuco-static-map` | 100 FAIL | 100 FAIL | 100 FAIL |
| `stdgpu-unordered-map` | 0 FAIL | 0 FAIL | 0 FAIL |

T11:

| Hypothesis | Workload | Result | Status |
| --- | --- | --- | --- |
| H1 (SlabHash, sequential duplicate) | 1 thread, 4,096 ops, 64 keys, mix 40/20/40, 10 runs | 10 of 10 FAIL, 2-event witnesses | Consistent with H1 (finding F2) |
| H2, H3 (SlabHash, lost key, torn read) | 256 threads, 8 keys, mix 30/40/30, 100 runs | FAILs; every witness printed shows duplicate successful inserts, none a lost key or a torn value | H2, H3 not observed; new finding F3 |
| H4 (cuco, sequential duplicate) | 1 thread, 4,096 ops, 64 keys, mix 40/20/40, 10 runs | 10 of 10 FAIL, 2-event witnesses | Consistent with H4 (finding F1) |
| H5 (stdgpu, concurrent duplicate) | 256 threads, 8 keys, mix 50/0/50, 100 runs | 0 FAIL | Not observed |

The SlabHash recording fault of run 4 is resolved: `toy-warp` and `slabhash` both record 0 malformed events, so the cause was the adapter's device-side copy of the library context, as suspected.

**Finding F2: SlabHash inserts a key twice with one thread.** Example (H1, seed 1, key 3): `insert(3, 2713) -> ok`, then `insert(3, 2790) -> ok` with no successful erase of key 3 between. At 64 keys the adapter uses 3 buckets, so buckets chain a second slab. This matches H1: `insertPairUnique` checks for the key only within the slab it is reading and claims an empty slot there, so a slot freed by a delete in the first slab takes a key that already lives in the second.

**Finding F3: SlabHash inserts a key twice under concurrency, without chained slabs.** At 8 keys the adapter uses a single bucket, whose base slab holds all 8 keys, so H1 cannot occur; yet 19 of 100 T9 runs and the H2/H3 runs fail. Example witness (5 events): `insert(672)` and `insert(16)` overlap and both return ok, a find returns 16, then two erases both return ok. One map cannot hold one key twice, so the two inserts must have stored the key in two slots, and the two erases removed one copy each. Likely mechanism: the warp checks a snapshot of the slab for the key and then claims the first empty slot with a CAS on that slot only; two warps whose snapshots differ (one taken after a delete freed an earlier slot) claim different slots for the same key. This is a hypothesis about the mechanism; the witness proves only the symptom.

**F1 (cuCollections)** reproduces unchanged from run 4.

**stdgpu**: no failure in any test in runs 4 and 5 (about 820 runs, including 200 targeted at H5). This is "not observed", not a proof of correctness.

Next steps before any report upstream: deterministic reproducers for F1 and F2 (a handful of hand-chosen keys, one thread), a re-read of each library's documentation for the insert-after-erase case, and a search of each issue tracker for existing reports.

## Run 6: deterministic reproducers (T12)

| Item | Value |
| --- | --- |
| Date | 2026-12-21 |
| GPU | Tesla T4, Google Colab (CUDA 13.0, driver 580.82.07) |
| Commit | `29d8ca6` |
| Build | nvcc 13.0.88; both reproducers built against the pinned library sources |

| Reproducer | Result, 3 of 3 runs identical | Status |
| --- | --- | --- |
| `repro/slabhash_f2.cu` | After keys 0..14 fill the base slab, 15 goes to a second slab, and 0 is deleted, re-inserting 15 leaves `count(15) = 2` (expected 1) | Pass: F2 reproduced |
| `repro/cuco_f1.cu`, `linear_probing<1>` | K = 3: second insert returns 1 (expected 0); `size() = 2` (expected 1); after `erase(K)`, `contains(K) = 1` (expected 0) | Pass: F1 reproduced |
| `repro/cuco_f1.cu`, `linear_probing<4>` (library default) | K = 8: same three results | Pass: F1 reproduced with the default probing scheme |

F1 and F2 are now shown without GPU-Lin, with one thread, through each library's public host API. For cuCollections, step 6 contradicts the documented postcondition of `erase` (`contains(k) == false`). F3 (SlabHash, concurrent duplicate insert without chained slabs) has no standalone reproducer yet. None of the findings has been reported upstream; the issue trackers have not yet been searched for existing reports.

### F1 is a known, open issue

F1 is [cuCollections issue #606](https://github.com/NVIDIA/cuCollections/issues/606), "repeated keys in static_map after a sequence of insertions and deletions", opened 2024-10-02 and still open, labelled `P1: Should have`. The maintainers confirmed the mechanism (insert reclaims a tombstone without checking for the key further along) and the consequence seen in step 6 (after erase, a lookup still finds the key). Fix [PR #659](https://github.com/NVIDIA/cuCollections/pull/659) is open and unmerged; the issue also links later erase work in CCCL ([cccl#13067](https://github.com/NVIDIA/cccl/pull/13067)). GPU-Lin found it independently, with no knowledge of the issue, from a random workload and its sequential model alone. The issue has no reproduction program; `repro/cuco_f1.cu` would add one, plus confirmation at `d3f8e61` with the default probing scheme.

### F2 and F3 are known, open issues

- **F2** is [SlabHash issue #17](https://github.com/owensgroup/SlabHash/issues/17), "insertPairUnique after deletion", opened 2020-03-10 by a maintainer and labelled `bug`; still open, no fix and no reproducer. `repro/slabhash_f2.cu` reproduces it at `eec7135`.
- **F3** is [SlabHash issue #27](https://github.com/owensgroup/SlabHash/issues/27), "Race condition on InsertPairUnique can result in duplicates of the same key", opened 2024-05-31; still open, no replies. It describes the mechanism proposed above for F3 (an interleaved delete makes two inserting warps choose different empty slots). The issue reasons from the code and reports no observation on hardware; GPU-Lin observed the symptom on a Tesla T4 in 19 of 100 runs at 8 keys (256 threads), where no slab chain exists.
- [SlabHash issue #23](https://github.com/owensgroup/SlabHash/issues/23) (weak loads racing with `atomicCAS`) concerns the memory model, not a visible wrong result; no GPU-Lin witness corresponds to it.

**Summary of findings.** All three findings are previously reported bugs that remain open: cuCollections #606, SlabHash #17 and SlabHash #27. GPU-Lin found each of them from random workloads and a sequential map specification, without knowledge of the reports. stdgpu showed no failure in about 820 runs.

## Run 7: hardware reproducer for SlabHash #27 (F3)

| Item | Value |
| --- | --- |
| Date | 2026-12-22 |
| GPU | Tesla T4, Google Colab (CUDA 13.0, driver 580.82.07) |
| Commit | `799b5b9` |
| Program | `repro/slabhash_f3.cu`, 20 rounds × 4,096 buckets per run |

| Run | Races with both inserts of B returning true | Confirmed by `count(B) == 2` |
| --- | --- | --- |
| 1 | 418 of 81,920 (0.510%) | 418 |
| 2 | 203 of 81,920 (0.248%) | 203 |
| 3 | 202 of 81,920 (0.247%) | 202 |
| Total | 823 of 245,760 (0.335%) | 823 |

Every run reproduced the scenario of SlabHash #27 on hardware, and every counted race left key B stored twice. The rate varies between runs, as expected for a timing-dependent race. `slabhash_f2.cu` and `cuco_f1.cu` reproduced again, unchanged, on the same session.
