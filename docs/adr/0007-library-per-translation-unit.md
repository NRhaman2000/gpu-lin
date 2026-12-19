# ADR 0007: Each third-party library is compiled in its own translation unit

Status: Accepted · Date: 2026-12-19

## Context

The three library targets disagree about their build environment. cuCollections at `d3f8e61` refuses to compile against CCCL older than 3.6.0, while the CUDA toolkits on Colab ship older CCCL releases and stdgpu builds against the toolkit's Thrust. SlabHash is header-only but its headers trigger warnings and include host code the tool does not use. cuCollections also needs `--expt-extended-lambda`. Putting all adapters in `runner.cu` would force one CCCL version and one set of flags on all of them.

## Decision

- Each library target has one translation unit, `src/cuda/targets/<library>_target.cu`, that includes only that library and exposes one plain function (`RunSlabHash`, `RunCuco`, `RunStdgpu`) declared in `targets/library_targets.h`. That header has no library or CUDA includes.
- Include paths and flags are set per source file. The cuCollections unit gets CCCL 3.6.1 headers ahead of the toolkit's and the lambda flags; no other unit sees them.
- Each library is fetched by CMake at a pinned commit and enabled by its own option (`GPULIN_WITH_SLABHASH`, `GPULIN_WITH_CUCO`, `GPULIN_WITH_STDGPU`, default off). `runner.cu` lists a target only if its option is on.
- The shared host code (validation, allocation, launch, copy-back) is the template `RunAdapter<Adapter>` in `run_adapter.cuh`, so every target runs the same recorder and kernels.

## Consequences

- A library that fails to build can be switched off without losing the others or the toy targets.
- The default build (all options off) downloads nothing and is what CI builds.
- Two CCCL versions end up in one binary. CUB and Thrust put their symbols in version-tagged namespaces, so their kernels do not collide; libcu++ inline functions could in principle be merged across versions by the linker. The library units share no CCCL types across their boundary, and the T4 smoke run (`malformed 0` for every target) is the check that this holds in practice.
