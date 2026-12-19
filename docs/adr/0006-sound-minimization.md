# ADR 0006: The minimizer applies only reductions that preserve failure

Status: Accepted · Date: 2026-12-19

## Context

Delta debugging over the events of a failing history (DESIGN 3.9, first version) removes any events while the result still fails. On planted-bug histories it returned a single successful erase. That history fails only because the minimizer removed the insert the erase needed, so it says nothing about the bug that made the original fail. A witness is useful only if its failure implies the failure of the history it came from.

## Decision

`Minimize` applies only three reductions, each of which has that property, until none makes progress:

1. **Remove state-preserving operations** (finds, failed operations), by delta debugging restricted to them. Deleting an operation that changes no state from a valid linearization leaves a valid linearization of the rest.
2. **Remove the suffix after a quiescent point**, keeping the shortest prefix that still fails. At a quiescent point every earlier operation ends before every later one starts, so the earlier ones form a prefix of every linearization. Failure of these prefixes is monotone, so a binary search finds the shortest.
3. **Remove the prefix before a quiescent point at which the key must be absent** (maps only), if the rest still fails. The key must be absent if the prefix followed by a probe operation requiring presence (a failed insert) is not linearizable. Every witness therefore starts from the empty state, which is the checker's initial state.

## Consequences

- Witness failure implies original failure, so the timeline shows a real bug, not an artefact of minimization.
- Witnesses are 1-minimal only among state-preserving operations. Successful inserts and erases are removed only by the time cuts of rules 2 and 3.
- On histories with quiescent points (low and moderate contention) witnesses are small: 2 events for P1 and P2 and 5 for P3 in CPU-simulated runs at 64 threads and 8 keys. On fully overlapping histories with no quiescent points, witnesses keep every successful insert and erase in the failing region (258 of 1,033 events in a synthetic full-size run).
- A TIMEOUT in any intermediate check counts as "does not fail", so the minimizer keeps the larger history rather than risk an unsound step.
