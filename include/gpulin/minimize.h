// SPDX-License-Identifier: MIT
//
// minimize.h - Shrinking a failing history to a small witness.

#ifndef GPULIN_MINIMIZE_H_
#define GPULIN_MINIMIZE_H_

#include <vector>

#include "gpulin/event.h"
#include "gpulin/history_io.h"

namespace gpulin {

/// Returns a subset of `events` that is still not linearizable and whose
/// failure implies the failure of `events` (a witness).
///
/// Only reductions that preserve this implication are applied
/// (docs/DESIGN.md section 3.9):
///   - removing operations that never change state;
///   - removing every operation after a quiescent point, if the operations
///     before it already fail;
///   - for maps, removing every operation before a quiescent point at which
///     the key must be absent, if the operations after it still fail.
///
/// The witness always starts from the empty initial state. `events` must be
/// a single partition (one key for maps) that fails a check against `kind`;
/// otherwise it is returned unchanged.
std::vector<Event> Minimize(const std::vector<Event>& events, ObjectKind kind);

}  // namespace gpulin

#endif  // GPULIN_MINIMIZE_H_
