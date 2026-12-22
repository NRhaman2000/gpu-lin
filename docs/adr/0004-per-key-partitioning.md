# ADR 0004: Map histories are checked per key

Status: Accepted · Date: 2026-12-16

## Context

Search cost grows exponentially with the number of concurrent operations in a history. A run of 1,000,000 map operations cannot be checked as one history. Operations on distinct keys of a map do not interact, and linearizability is compositional: a history is linearizable if and only if its per-object sub-histories are (Herlihy and Wing, 1990).

## Decision

Map histories are partitioned by key, and each partition is checked independently against the single-key register model. Queue histories are not partitioned.

## Consequences

- With `key_range` K, each partition holds about N / K operations; partitions are checked in parallel.
- The design relies on targets behaving as independent per-key objects. Operations whose results depend on other keys (for example, a failed insert because the table is full) are excluded by sizing capacity above the insert count.
- Queue workloads are kept small (thousands of operations) because they cannot be partitioned.
