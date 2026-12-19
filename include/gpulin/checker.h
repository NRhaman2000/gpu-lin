// SPDX-License-Identifier: MIT
//
// checker.h - Linearizability checking and failure minimization.

#ifndef GPULIN_CHECKER_H_
#define GPULIN_CHECKER_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "gpulin/event.h"
#include "gpulin/history_io.h"

namespace gpulin {

enum class Verdict {
  kPass,
  kFail,
  kTimeout,  ///< Search exceeded its state or memory budget.
};

/// Search used for map partitions. Queue histories always use the generic
/// search.
enum class Algorithm {
  kMap,      ///< Search specialized for the map register model (ADR 0005).
  kGeneric,  ///< Wing-Gong-Lowe search, for any model.
};

struct CheckOptions {
  unsigned jobs = 0;  ///< Worker threads; 0 = hardware concurrency.
  uint64_t max_states = 1u << 26;  ///< Per-partition search budget.
  /// Memory budget for the search caches of all workers together.
  uint64_t max_memory_bytes = uint64_t{2} << 30;
  Algorithm algorithm = Algorithm::kMap;
  /// Stop as soon as any partition fails. The verdict is still exact (FAIL);
  /// partitions not yet decided are reported as unchecked, not as PASS.
  bool stop_at_first_failure = false;
  /// Wall-clock limit for the whole check in seconds; 0 means no limit.
  /// Partitions undecided at the limit are reported as TIMEOUT.
  double max_seconds = 0.0;
};

/// Outcome for one checked partition.
struct PartitionResult {
  std::optional<uint64_t> key;  ///< Partition key; empty for queues.
  Verdict verdict = Verdict::kPass;
  std::vector<Event> events;  ///< Events of this partition.
  uint64_t states_explored = 0;
  bool checked = true;  ///< False if skipped after another partition failed.
};

struct CheckResult {
  Verdict verdict = Verdict::kPass;       ///< Worst verdict over partitions.
  std::vector<PartitionResult> failures;  ///< Failing or timed-out partitions.
  size_t partitions = 0;
  size_t unchecked = 0;  ///< Partitions skipped by stop_at_first_failure.
  double seconds = 0.0;
};

/// Checks `history` for linearizability.
///
/// Map histories are partitioned by key (docs/adr/0004-per-key-partitioning.md)
/// and checked in parallel; queue histories are checked whole. Implements the
/// Wing-Gong search with Lowe's memoization (docs/DESIGN.md section 3.8).
CheckResult Check(const History& history, const CheckOptions& options = {});

}  // namespace gpulin

#endif  // GPULIN_CHECKER_H_
