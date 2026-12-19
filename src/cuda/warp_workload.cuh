// SPDX-License-Identifier: MIT
//
// warp_workload.cuh - Round-based map workload kernel for warp-cooperative
// targets.
//
// Libraries such as SlabHash implement each operation as a warp-wide
// collaboration: all 32 lanes must call the function together, each lane
// says whether it has work, and the warp serves the lanes' requests one at a
// time. The per-thread kernel in workload.cuh cannot drive such an API, so
// this kernel runs the same plan in rounds. See docs/DESIGN.md section 3.4.

#ifndef GPULIN_CUDA_WARP_WORKLOAD_CUH_
#define GPULIN_CUDA_WARP_WORKLOAD_CUH_

#include <cstdint>

#include "gpulin/event.h"
#include "gpulin/workload_plan.h"
#include "recorder.cuh"

namespace gpulin {
namespace cuda {

/// Number of lanes in a warp. The kernel must be launched with a block size
/// that is a multiple of this, so that every warp is complete.
constexpr unsigned kWarpSize = 32;

/// Runs the map workload against a warp-cooperative adapter.
///
/// The adapter's DeviceView must provide
///
///   __device__ Worker MakeWorker() const;
///
/// and Worker must provide, with every lane of the warp calling together:
///
///   __device__ bool Insert(bool active, uint32_t key, uint32_t value);
///   __device__ bool Erase(bool active, uint32_t key);
///   __device__ bool Find(bool active, uint32_t key, uint32_t* value);
///
/// Lanes with `active == false` take part in the collaboration but issue no
/// operation; their return value is ignored.
///
/// Round i: every lane draws operation i of its own plan. The warp then
/// calls Insert, Erase and Find in that fixed order (the order of SlabHash's
/// own concurrent benchmark kernel), skipping a call when no
/// lane needs it. A lane reads start_ns just before the call that carries its
/// operation and end_ns after that call returns and a __threadfence(). The
/// recorded interval therefore contains the operation's linearization point,
/// even though the warp also serves other lanes inside the same call.
///
/// Threads at or beyond params.threads (padding up to a whole warp) take
/// part in every call as inactive lanes and record nothing.
template <typename Adapter>
__global__ void MapWarpWorkloadKernel(typename Adapter::DeviceView map,
                                      WorkloadParams params, Event* events) {
  static_assert(Adapter::kWarpCooperative,
                "Per-thread adapters use MapWorkloadKernel");
  constexpr unsigned kFullMask = 0xFFFFFFFFu;
  const uint64_t thread =
      static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const bool real = thread < params.threads;

  // The library may keep per-warp state (for example an allocator), so the
  // worker is created once per thread and reused for every round.
  auto worker = map.MakeWorker();
  EventSlots slots(events, real ? thread : 0, params.ops_per_thread);

  for (uint64_t i = 0; i < params.ops_per_thread; ++i) {
    PlannedOp planned{};
    if (real) {
      planned = PlanOperation(params, thread, i);
      if (planned.delay_ns != 0) __nanosleep(planned.delay_ns);
    }
    // Delays make lanes diverge; the library calls below need the whole warp.
    __syncwarp(kFullMask);

    Event e{};
    e.thread_id = static_cast<uint32_t>(thread);
    e.op = planned.op;
    e.key = planned.key;
    bool ok = false;
    uint32_t found = 0;

    // Insert phase.
    bool mine = real && planned.op == OpType::kInsert;
    if (__any_sync(kFullMask, mine)) {
      if (mine) e.start_ns = GlobalTimerNs();
      const bool r = worker.Insert(mine, planned.key, planned.value);
      __threadfence();
      if (mine) {
        e.end_ns = GlobalTimerNs();
        ok = r;
      }
    }

    // Erase phase.
    mine = real && planned.op == OpType::kErase;
    if (__any_sync(kFullMask, mine)) {
      if (mine) e.start_ns = GlobalTimerNs();
      const bool r = worker.Erase(mine, planned.key);
      __threadfence();
      if (mine) {
        e.end_ns = GlobalTimerNs();
        ok = r;
      }
    }

    // Find phase.
    mine = real && planned.op == OpType::kFind;
    if (__any_sync(kFullMask, mine)) {
      if (mine) e.start_ns = GlobalTimerNs();
      uint32_t value = 0;
      const bool r = worker.Find(mine, planned.key, &value);
      __threadfence();
      if (mine) {
        e.end_ns = GlobalTimerNs();
        ok = r;
        found = value;
      }
    }

    if (real) {
      e.ret_ok = ok ? 1 : 0;
      if (planned.op == OpType::kInsert) e.arg = planned.value;
      if (planned.op == OpType::kFind && ok) e.ret_value = found;
      slots.Record(i, e);
    }
  }
}

}  // namespace cuda
}  // namespace gpulin

#endif  // GPULIN_CUDA_WARP_WORKLOAD_CUH_
