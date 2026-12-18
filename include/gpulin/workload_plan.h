// SPDX-License-Identifier: MIT
//
// workload_plan.h - Deterministic operation plan for the GPU workload kernel.
//
// The plan depends only on (seed, thread, operation index), never on the
// results of earlier operations, so the same seed always issues the same
// per-thread operation sequences (FR5). The functions are usable from both
// host and device code; the host uses them to verify reproducibility.
//
// See docs/DESIGN.md section 3.3.

#ifndef GPULIN_WORKLOAD_PLAN_H_
#define GPULIN_WORKLOAD_PLAN_H_

#include <cstdint>

#include "gpulin/event.h"

#if defined(__CUDACC__)
#define GPULIN_HOST_DEVICE __host__ __device__
#else
#define GPULIN_HOST_DEVICE
#endif

namespace gpulin {

/// Percentages of each map operation. The three values must sum to 100.
struct OpMix {
  uint32_t insert_pct = 40;
  uint32_t find_pct = 40;
  uint32_t erase_pct = 20;
};

/// Parameters shared by every thread of one workload launch.
struct WorkloadParams {
  uint64_t seed = 1;
  uint64_t threads = 65536;
  uint64_t ops_per_thread = 16;
  uint64_t key_range = 8192;
  uint64_t max_delay_ns = 0;
  OpMix mix;
};

/// One planned operation, before it is executed.
struct PlannedOp {
  OpType op;
  uint32_t key;
  uint32_t value;     ///< Argument for kInsert; unique within a launch.
  uint32_t delay_ns;  ///< Sleep before the operation; 0 if delays are off.
};

/// SplitMix64 increment (golden-ratio constant).
inline constexpr uint64_t kSplitMixGamma = 0x9e3779b97f4a7c15ULL;

/// SplitMix64 output function.
GPULIN_HOST_DEVICE inline constexpr uint64_t SplitMixFinalize(uint64_t z) {
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

/// Returns draw number `n` of the SplitMix64 stream seeded with `state`.
///
/// SplitMix64 advances its state by a constant, so any draw can be computed
/// directly; this is identical to calling a sequential generator n + 1 times.
GPULIN_HOST_DEVICE inline constexpr uint64_t SplitMixDraw(uint64_t state,
                                                          uint64_t n) {
  return SplitMixFinalize(state + (n + 1) * kSplitMixGamma);
}

/// Number of random draws consumed by each operation.
inline constexpr uint64_t kDrawsPerOp = 3;

/// Returns operation `index` of thread `thread`.
///
/// Thread `thread` owns the SplitMix64 stream seeded with
/// SplitMixFinalize(seed ^ thread * gamma). Operation i uses draws 3i (type),
/// 3i + 1 (key) and 3i + 2 (delay). Insert values are
/// thread * ops_per_thread + index + 1, so every insert in a launch carries a
/// distinct non-zero value and a stale or torn read is detectable.
GPULIN_HOST_DEVICE inline PlannedOp PlanOperation(const WorkloadParams& p,
                                                  uint64_t thread,
                                                  uint64_t index) {
  const uint64_t stream = SplitMixFinalize(p.seed ^ (thread * kSplitMixGamma));
  const uint64_t base = index * kDrawsPerOp;

  PlannedOp planned{};
  const uint32_t roll = static_cast<uint32_t>(SplitMixDraw(stream, base) % 100);
  if (roll < p.mix.insert_pct) {
    planned.op = OpType::kInsert;
  } else if (roll < p.mix.insert_pct + p.mix.find_pct) {
    planned.op = OpType::kFind;
  } else {
    planned.op = OpType::kErase;
  }
  planned.key =
      static_cast<uint32_t>(SplitMixDraw(stream, base + 1) % p.key_range);
  planned.value = static_cast<uint32_t>(thread * p.ops_per_thread + index + 1);
  planned.delay_ns =
      p.max_delay_ns == 0
          ? 0
          : static_cast<uint32_t>(SplitMixDraw(stream, base + 2) %
                                  (p.max_delay_ns + 1));
  return planned;
}

}  // namespace gpulin

#endif  // GPULIN_WORKLOAD_PLAN_H_
