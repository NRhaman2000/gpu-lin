// SPDX-License-Identifier: MIT
//
// workload.cuh - Randomized map workload kernel.
//
// Every thread issues `ops_per_thread` operations drawn from the
// deterministic plan in gpulin/workload_plan.h, calls the target through its
// adapter, and records one Event per operation. See docs/DESIGN.md
// section 3.3.

#ifndef GPULIN_CUDA_WORKLOAD_CUH_
#define GPULIN_CUDA_WORKLOAD_CUH_

#include <cstdint>

#include "gpulin/event.h"
#include "gpulin/workload_plan.h"
#include "recorder.cuh"

namespace gpulin {
namespace cuda {

/// Runs the map workload against a per-thread adapter.
///
/// Timestamp placement defines the recorded interval: start_ns is read
/// immediately before the call, and end_ns after the call returns and a
/// __threadfence() has made its effects visible device-wide. The interval
/// therefore contains the operation's linearization point.
template <typename Adapter>
__global__ void MapWorkloadKernel(typename Adapter::DeviceView map,
                                  WorkloadParams params, Event* events) {
  static_assert(!Adapter::kWarpCooperative,
                "Warp-cooperative adapters need the round-based kernel");
  const uint64_t thread =
      static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (thread >= params.threads) return;

  EventSlots slots(events, thread, params.ops_per_thread);
  for (uint64_t i = 0; i < params.ops_per_thread; ++i) {
    const PlannedOp planned = PlanOperation(params, thread, i);
    if (planned.delay_ns != 0) __nanosleep(planned.delay_ns);

    Event e{};
    e.thread_id = static_cast<uint32_t>(thread);
    e.op = planned.op;
    e.key = planned.key;

    bool ok = false;
    uint32_t found = 0;
    e.start_ns = GlobalTimerNs();
    switch (planned.op) {
      case OpType::kInsert:
        ok = map.Insert(planned.key, planned.value);
        break;
      case OpType::kFind:
        ok = map.Find(planned.key, &found);
        break;
      default:
        ok = map.Erase(planned.key);
        break;
    }
    __threadfence();
    e.end_ns = GlobalTimerNs();

    e.ret_ok = ok ? 1 : 0;
    if (planned.op == OpType::kInsert) e.arg = planned.value;
    if (planned.op == OpType::kFind && ok) e.ret_value = found;
    slots.Record(i, e);
  }
}

}  // namespace cuda
}  // namespace gpulin

#endif  // GPULIN_CUDA_WORKLOAD_CUH_
