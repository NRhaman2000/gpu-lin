# ADR 0005: Map partitions use a search specialized for the register model

Status: Accepted · Date: 2026-12-19

## Context

The general Wing-Gong-Lowe search (DESIGN 3.8) tries orderings of every set of operations that overlap in time. On a Tesla T4, a run of 65,536 threads × 16 operations over 8,192 keys reached the search budget on every run (TEST_REPORT, 2026-12-18), even though the target was the correct toy table. Real GPU targets need that level of contention to expose bugs, so the general search cannot be the checker for map histories.

The single-key register model has structure the general search does not use. Most operations (finds, failed inserts, failed erases) never change the state, all successful erases have the same effect, and insert values are unique in GPU-Lin workloads, so a find identifies the insert it observed.

## Decision

Map partitions are checked by `MapSearch`, which explores the same linearizations as the general search but applies three rules, each justified by an exchange argument (moving an operation within a valid linearization keeps it valid):

1. A minimal state-preserving operation that is legal in the current state is linearized immediately, without a backtrack point.
2. When the key is present, the successful erase with the earliest end time is linearized, without a backtrack point.
3. When the key is absent, the search branches over minimal successful inserts. Inserts whose value no find returns are interchangeable, so only the earliest-ending one is a candidate. Candidates are tried in order of their cluster deadline: the earliest end among the insert and the finds that return its value.

Backtrack points and memoization occur only at rule 3 with two or more candidates. The cache stores a 128-bit fingerprint of the linearized set instead of the full bitset, which bounds each entry at a few dozen bytes. A quick check rejects histories in which a find returns a value that no successful insert stored, or returns it before that insert started.

The general search remains available as `Algorithm::kGeneric` and is still used for queues.

## Consequences

- Measured on synthetic histories of 1,048,576 operations on 4 cores: about 8 overlapping operations per key checks in 0.3 s and about 64 per key in 2.4 s, PASS and FAIL alike. The general search reached its budget at about 16 per key.
- At about 1,000 overlapping operations per key the search still reaches its budget. TIMEOUT is reported honestly, never converted into PASS or FAIL.
- Correctness rests on the three rules. The unit test U7 compares the two searches on 20,000 random single-key histories, half with an injected wrong result, and requires identical verdicts. An offline check of 3,000 larger histories (20 to 80 operations) also agreed on every verdict.
- A fingerprint collision could prune a branch wrongly. The probability is about 2^-128 per pair of cache entries, and it is accepted.
