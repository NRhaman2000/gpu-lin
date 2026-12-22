# ADR 0001: The checker runs on the CPU

Status: Accepted · Date: 2026-12-16

## Context

Linearizability checking is a backtracking search with irregular control flow and a large memoization table. Those properties map poorly to SIMT execution. A correct reference implementation is also needed before any accelerated version can be validated.

## Decision

The checker is portable C++17 running on the CPU. Independent partitions are checked in parallel with a thread pool.

## Consequences

- The checker, its tests and the Porcupine comparison run on any development machine, without a GPU.
- Checking throughput is bounded by host cores; per-key partitioning (ADR 0004) keeps it within NFR2.
- A GPU checker remains possible future work and would be validated against this implementation.
