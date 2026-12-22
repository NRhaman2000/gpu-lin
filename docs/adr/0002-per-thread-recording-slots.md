# ADR 0002: Events are recorded into per-thread slots without atomics

Status: Accepted · Date: 2026-12-16

## Context

The recorder runs inside the system under test. Any synchronization it adds changes the interleavings being observed and can hide races. A shared append cursor (`atomicAdd` on a global index) would serialize every recorded operation.

## Decision

The event buffer is preallocated with `threads × ops_per_thread` records. Thread `tid` writes event `i` to index `tid × ops_per_thread + i` with plain stores.

## Consequences

- Recording adds no shared-memory contention; its only cost is one 48-byte store per operation.
- Buffer size is fixed per run (about 50 MB at the default 65,536 × 16 operations).
- Every thread must complete exactly `ops_per_thread` operations; this holds because adapters return a result for every call.
