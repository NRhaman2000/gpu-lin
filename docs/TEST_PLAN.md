# GPU-Lin test plan

Status: Draft · Last updated: 2026-12-16 · Covers: [REQUIREMENTS.md](REQUIREMENTS.md), [DESIGN.md](DESIGN.md)

Results are recorded in `TEST_REPORT.md`. Every test lists the requirement it verifies and an objective pass criterion.

## Unit tests (CPU, run in CI)

| ID | Component | Cases | Pass criterion |
| --- | --- | --- | --- |
| U1 | Register map model | Insert, find, erase on absent and present keys | Matches the specification in DESIGN 3.7 |
| U2 | FIFO queue model | Enqueue, dequeue, dequeue on empty | Matches DESIGN 3.7 |
| U3 | Checker | Hand-written histories: sequential, overlapping, textbook linearizable and non-linearizable cases, equal timestamps | Expected verdict on every case |
| U4 | Partitioning | Multi-key histories with one bad key | FAIL attributed to the correct key |
| U5 | History I/O | Round trip; bad magic; wrong `event_size`; truncated file | Identical events after round trip; clear errors otherwise |
| U6 | Minimizer (ADR 0006) | Planted double insert, double erase and stale read inside long valid histories; 300 random failing histories; a passing history | Witness fails, is a subset of the input, and has the expected size (2, 3 and 1 events); passing input is returned unchanged |
| U7 | Map search (ADR 0005) | 20,000 random single-key histories with heavy overlap, two thirds with one corrupted result; repeated and unique insert values | Same verdict as the general search on every history |
| U8 | Visualizer | Two-event timeline; title with HTML characters; 5,001 events; unwritable path | Bars, labels and table present and escaped; oversized input and bad path rejected with an error |
| U9 | Check options | One failing key among 50 with early stop; wall-clock limit of 1 ns | 49 partitions unchecked and FAIL attributed to the right key; TIMEOUT |
| U10 | Command-line tool (DESIGN 3.11) | `check` on a passing and a failing history with `--witness`; `view` of a whole history and of one key; `export`; missing file, bad and unknown flags, unknown command; `run` in a build without CUDA | Exit status 0, 2 or 1 as specified; the saved witness holds only the 2 events of the failing key; files written; errors reported |

## System tests (GPU)

| ID | Requirement | Procedure | Pass criterion |
| --- | --- | --- | --- |
| T1 | FR2, NFR1 | Generate 1,000 random histories (linearizable and mutated) and check each with GPU-Lin and Porcupine | 1,000 / 1,000 verdicts agree |
| T2 | NFR1 | 100 runs of the correct toy table at default settings and at `--threads 64 --ops 64 --keys 8` | 0 FAIL verdicts |
| T3 | FR2, FR3 | Planted bugs P1 to P3 (below), 100 runs each at `--threads 64 --ops 64 --keys 8` | Each detected in at least one run; detection rate reported; witness timeline ≤ 10 operations |
| T4 | FR1 | One run at 65,536 threads × 16 operations | Event count = 1,048,576; every event well-formed and matching the planned operation |
| T5 | FR5 | Same seed twice | Identical per-thread operation sequences; a saved FAIL history re-checks as FAIL |
| T6 | NFR3 | Toy table throughput with and without recording, 10 runs each | Overhead reported as a percentage with spread |
| T7 | NFR2 | Check a 1,000,000-operation history on a laptop-class CPU | Under the NFR2 target |
| T8 | FR4 | Count lines in each adapter | Reported per adapter |
| T9 | Campaign | SlabHash, cuCollections and stdgpu: 100 runs each at key ranges 8, 64 and 1,024 (256, 2,048 and 65,536 threads, 16 operations each, so 512 to 1,024 operations per key) | Histories, operations and verdicts reported; any FAIL minimized and saved |
| T10 | Triage | Each library target with `--threads 1`, 10 runs | Any FAIL is a sequential bug, reported separately from concurrency bugs |
| T11 | Hypotheses H1 to H5 (DESIGN 3.4) | Targeted workloads for each hypothesis, including a single-threaded scenario for H1 and H4 | Each hypothesis confirmed with a minimized history, or not observed with the run count |
| T12 | Reproducers | `repro/*.cu` built against the pinned libraries, each run three times (`colab/run_repro.ipynb`) | Sequential reproducers: same RESULT and printed values on every run, public host API only. Race reproducer (`slabhash_f3.cu`): rate reported over 3 runs of 81,920 races |

## Planted bugs

| ID | Variant of the toy table | Expected violation |
| --- | --- | --- |
| P1 | Insert claims a slot with a plain store instead of `atomicCAS` | Two successful inserts of one key |
| P2 | Insert revives an erased slot by claiming the key, then writing the value separately | `find` returns the value of a pair that was already erased |
| P3 | Erase clears a slot with a plain store instead of `atomicCAS` | Two successful erases of one insert |

## Change log

| Date | Change |
| --- | --- |
| 2026-12-16 | Baselined |
| 2026-12-17 | T2, T3: small-thread settings, to stay within the checker's scaling limit (DESIGN 3.8); T3 timeline criterion waits for the minimizer redesign (DESIGN 3.9); T4 also checks events against the plan; P2 restated for the toy table's slot layout (DESIGN 3.5) |
| 2026-12-19 | U7 added for the specialized map search |
| 2026-12-19 | U6 rewritten for the sound minimizer; U8 and U9 added; T3 timeline criterion restored |
| 2026-12-19 | T9 configurations fixed; T11 covers H5; "rejected" reworded to "not observed", since a test that finds nothing does not disprove a hypothesis. Library runs use `colab/run_libraries.ipynb`, with a full-size smoke run per library first |
| 2026-12-19 | Smoke step runs `toy-warp` first, so a fault in the round-based kernel is separated from a fault in a library adapter |
| 2026-12-20 | T12 added: deterministic reproducers for findings F1 and F2 |
| 2026-12-21 | T12 covers the race reproducer for F3, judged by rate |
| 2026-12-22 | U10 added for the `gpulin` command-line tool |
