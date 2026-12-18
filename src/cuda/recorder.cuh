// SPDX-License-Identifier: MIT
//
// recorder.cuh - Device-side history recording.
//
// Each thread owns a contiguous range of event slots and writes its events
// there with plain stores, so recording adds no atomics and no contention
// beyond the target's own (ADR 0002). Timestamps come from the global
// nanosecond timer (ADR 0003).

#ifndef GPULIN_CUDA_RECORDER_CUH_
#define GPULIN_CUDA_RECORDER_CUH_

#include <cstdint>

#include "gpulin/event.h"

namespace gpulin {
namespace cuda {

/// Reads the GPU's global nanosecond timer.
///
/// The "memory" clobber stops the compiler from moving memory accesses across
/// the read, so a timestamp taken before an operation cannot be scheduled
/// after it.
__device__ __forceinline__ uint64_t GlobalTimerNs() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)::"memory");
  return t;
}

/// Per-thread view of the device event buffer.
class EventSlots {
 public:
  /// `events` holds `ops_per_thread` slots for every thread of the launch.
  __device__ EventSlots(Event* events, uint64_t thread, uint64_t ops_per_thread)
      : slots_(events + thread * ops_per_thread) {}

  /// Stores the event for this thread's operation `index`.
  __device__ void Record(uint64_t index, const Event& event) {
    slots_[index] = event;
  }

 private:
  Event* slots_;
};

}  // namespace cuda
}  // namespace gpulin

#endif  // GPULIN_CUDA_RECORDER_CUH_
