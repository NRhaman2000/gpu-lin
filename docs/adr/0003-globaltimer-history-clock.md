# ADR 0003: `%globaltimer` is the history clock, with strict ordering

Status: Accepted · Date: 2026-12-16

## Context

The checker needs real-time order between operations executed on different SMs. `clock64()` is per-SM and cannot be compared across SMs. The Phase 1 characterization (REQUIREMENTS.md section 5) measured `%globaltimer` on a Tesla T4 over three runs: monotonic, zero cross-SM causality violations in 192 writer/reader pairs, and a 32 ns effective tick.

## Decision

Operations are timestamped with `%globaltimer`: `start_ns` before invocation, `end_ns` after the operation returns and a `__threadfence()`. Operation X precedes Y only if `X.end_ns < Y.start_ns`; equal timestamps are concurrent.

## Consequences

- Recorded intervals contain the true execution intervals, so every real-time constraint the checker applies is genuine. Reported violations are therefore real (NFR1).
- Coarser ticks only widen intervals and can hide violations, never create them. Detection rates are measured in verification.
- The tick depends on the driver; the recorder logs the device name, and the characterization spike is rerun on each new GPU.
