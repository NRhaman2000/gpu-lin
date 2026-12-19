# GPU-Lin test report

Results for the tests in [TEST_PLAN.md](TEST_PLAN.md). Each entry gives the build, hardware and exact command.

## Environment

| Item | Value |
| --- | --- |
| Date | 2026-12-18 |
| GPU | Tesla T4 (sm_75), driver 580.82.07, Google Colab |
| Commit | `7ef174f` |
| Build | `-DGPULIN_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75`; 39/39 unit tests passed |

All runs used `gpulin_run` with the default operation mix (40% insert, 40% find, 20% erase).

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
