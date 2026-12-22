# GPU-Lin

[![CI](https://github.com/NRhaman2000/gpu-lin/actions/workflows/ci.yml/badge.svg)](https://github.com/NRhaman2000/gpu-lin/actions/workflows/ci.yml)

GPU-Lin tests concurrent hash maps that run on NVIDIA GPUs for **linearizability**: whether every result the map returned under heavy concurrency could also have come from some one-at-a-time order of the same operations. It runs tens of thousands of GPU threads against a map, records every operation with GPU timestamps, checks the history on the CPU, and when the check fails, shrinks the history to a minimal failing example and draws it as a timeline.

Run blind against three open-source GPU hash maps, it found a correctness bug in two of them. All three bugs turned out to be already reported upstream, and GPU-Lin rediscovered each one without being told where to look. For one of them, it produced the first evidence from real hardware.

## Results

Tested on a Tesla T4 (Google Colab, CUDA 13.0) at pinned library commits. Details and exact commands are in [docs/TEST_REPORT.md](docs/TEST_REPORT.md).

| Library | Finding | Upstream | Reproducer |
| --- | --- | --- | --- |
| [cuCollections](https://github.com/NVIDIA/cuCollections) `static_map` | F1: after an erase, inserting a key can store it a second time, so the map holds the key twice. Happens with one thread. | [#606](https://github.com/NVIDIA/cuCollections/issues/606), open | [repro/cuco_f1.cu](repro/cuco_f1.cu), deterministic |
| [SlabHash](https://github.com/owensgroup/SlabHash) | F2: the same duplicate insert after a delete, when a bucket chains a second slab. Happens with one thread. | [#17](https://github.com/owensgroup/SlabHash/issues/17), open | [repro/slabhash_f2.cu](repro/slabhash_f2.cu), deterministic |
| SlabHash | F3: two overlapping unique inserts of one key both succeed, even in a bucket with one slab. | [#27](https://github.com/owensgroup/SlabHash/issues/27), open | [repro/slabhash_f3.cu](repro/slabhash_f3.cu): 823 of 245,760 races (0.34%) over three runs |
| [stdgpu](https://github.com/stotko/stdgpu) `unordered_map` | None observed in about 820 runs, including 200 aimed at its most likely race. | | |

How often a randomized run caught each library (100 runs per cell, 16 operations per thread):

| Target | 8 keys, 256 threads | 64 keys, 2,048 threads | 1,024 keys, 65,536 threads |
| --- | --- | --- | --- |
| SlabHash | 19 FAIL | 100 FAIL | 100 FAIL |
| cuCollections | 100 FAIL | 100 FAIL | 100 FAIL |
| stdgpu | 0 FAIL | 0 FAIL | 0 FAIL |

In small runs, failures typically shrank to a witness of 2 to 5 operations. The reproducers in [repro/](repro/) use only each library's public API, so they confirm the findings without depending on GPU-Lin.

## How it works

```mermaid
flowchart LR
  subgraph GPU["GPU (CUDA)"]
    K[Workload kernel] --> A[Adapter] --> M[Hash map under test]
    K --> R[Recorder]
  end
  R -->|history file| C
  subgraph CPU["CPU (portable C++17)"]
    C[Checker] -->|FAIL| Z[Minimizer] --> V[HTML timeline]
  end
```

1. **Workload and recorder.** Each GPU thread runs a seeded random sequence of insert, find and erase on a small key range, so that threads collide. Before and after each call, the thread reads the GPU's nanosecond clock (`%globaltimer`) and writes one 48-byte event to its own slots, with no atomics, so recording adds no contention of its own. A warp-cooperative kernel drives maps such as SlabHash whose operations need all 32 lanes of a warp.
2. **Checker.** The history is split by key, since operations on different keys of a map never constrain each other, and the keys are checked in parallel. Each key is checked with the Wing-Gong search with Lowe's memoization, specialized for a map register. On Colab's CPU it checks a million-operation run with 256 threads per key in about 2 seconds.
3. **Minimizer.** A failing key's history is shrunk to a smallest sub-history that still fails. The shrinking keeps only removals that cannot invent a failure, so every witness it prints is a real one.
4. **Timeline.** The witness is drawn as a self-contained HTML page, one row per thread and one bar per operation.

The design, its trade-offs and seven decision records are in [docs/DESIGN.md](docs/DESIGN.md) and [docs/adr/](docs/adr/).

## Quick start

### On a Mac or Linux machine (no GPU)

The checker, the command-line tool and the unit tests build with any C++17 compiler and CMake 3.24 or later.

```sh
git clone https://github.com/NRhaman2000/gpu-lin.git
cd gpu-lin
cmake -S . -B build -DGPULIN_ENABLE_CUDA=OFF
cmake --build build --parallel
ctest --test-dir build
```

This builds `build/gpulin`, which can check, view and export history files recorded on a GPU.

### On a GPU (Google Colab)

Open a notebook from [colab/](colab/) in Colab with a T4 runtime and run the cells in order:

| Notebook | What it runs |
| --- | --- |
| [run_toy_tables.ipynb](colab/run_toy_tables.ipynb) | The built-in toy hash table, correct and with three planted bugs |
| [run_libraries.ipynb](colab/run_libraries.ipynb) | SlabHash, cuCollections and stdgpu |
| [run_repro.ipynb](colab/run_repro.ipynb) | The three standalone reproducers |
| [run_cli.ipynb](colab/run_cli.ipynb) | Every `gpulin` command once, on toy targets (about 5 minutes) |

To build by hand on a machine with `nvcc`:

```sh
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DGPULIN_WITH_SLABHASH=ON -DGPULIN_WITH_CUCO=ON -DGPULIN_WITH_STDGPU=ON
cmake --build build --parallel
```

Each library option downloads that library at a pinned commit. All three are off by default.

## Usage

```
gpulin run    --target NAME [--threads N] [--ops N] [--keys N] [--mix I/F/E]
              [--delay NS] [--seed N] [--runs N] [--fixed-seed] [--out DIR]
              [--check-seconds S]
gpulin check  HISTORY.bin [--jobs N] [--seconds S] [--first] [--witness PREFIX]
gpulin view   HISTORY.bin --html OUT.html [--key K]
gpulin export HISTORY.bin --json OUT.json
```

For example, 100 runs of 256 threads on 8 keys against SlabHash:

```sh
./build/gpulin run --target slabhash --threads 256 --ops 16 --keys 8 --runs 100
```

Each failing run saves its history, a minimized witness and the witness's timeline in `histories/`. `gpulin check` re-checks a saved history on any machine, and `gpulin view` draws it. The exit status is 0 for PASS, 2 for FAIL, 3 for a check that ran out of time without finding a failure, and 1 for an error. `gpulin run` with no options lists the targets in the build.

## Adding a hash map

A target is an adapter header in [src/cuda/adapters/](src/cuda/adapters/) that exposes the map's insert, find and erase to the workload kernel, plus one line in the target registry. Third-party libraries are each compiled in their own file under [src/cuda/targets/](src/cuda/targets/) behind a CMake option ([ADR 0007](docs/adr/0007-library-per-translation-unit.md)). The existing adapters are 100 to 200 lines each; [DESIGN.md section 3.4](docs/DESIGN.md) describes the interface.

## Limitations

- Hash maps only. The checker and its queue model are written and unit-tested, but no GPU queue is wired up as a target yet.
- All results come from one GPU model (Tesla T4, Turing). Other architectures may interleave differently.
- Under very high contention, with thousands of operations on one key, a check can hit its time or memory budget and report TIMEOUT rather than a verdict.
- In full-size runs, a failure can occur where no moment of the history is quiet, and the minimizer then leaves a witness of around 100 operations instead of a handful.
- A run that finds nothing shows only that no failure was observed in that many runs. It does not prove the map correct.
- The planned cross-check of the checker against the Porcupine reference checker (TEST_PLAN T1) has not been run yet. The checker is tested against its own general search on 20,000 random histories and against hand-written cases.

## Documentation

| Document | Contents |
| --- | --- |
| [REQUIREMENTS.md](docs/REQUIREMENTS.md) | What GPU-Lin must do, and how each requirement is verified |
| [DESIGN.md](docs/DESIGN.md) | Components, file formats, algorithms and build options |
| [docs/adr/](docs/adr/) | Seven decision records, from "check on the CPU" to "one library per translation unit" |
| [TEST_PLAN.md](docs/TEST_PLAN.md) | Unit, system and reproducer tests with pass criteria |
| [TEST_REPORT.md](docs/TEST_REPORT.md) | Every GPU run so far, with commits and commands |
| [repro/README.md](repro/README.md) | The standalone reproducers and their upstream status |

## License

[MIT](LICENSE)
