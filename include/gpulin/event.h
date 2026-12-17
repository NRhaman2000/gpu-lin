// SPDX-License-Identifier: MIT
//
// event.h - Operation record shared by the GPU recorder and the CPU checker.

#ifndef GPULIN_EVENT_H_
#define GPULIN_EVENT_H_

#include <cstdint>
#include <type_traits>

namespace gpulin {

/// Operation kinds. Values are part of the history file format.
enum class OpType : uint8_t {
  kInsert = 0,
  kFind = 1,
  kErase = 2,
  kEnqueue = 3,
  kDequeue = 4,
};

/// One completed operation.
///
/// The interval [start_ns, end_ns] contains the operation's execution: start_ns
/// is read before invocation and end_ns after the operation returns and its
/// effects are fenced. Fields are ordered to avoid padding; the layout is part
/// of the history file format.
struct Event {
  uint64_t start_ns;   ///< %globaltimer before the call.
  uint64_t end_ns;     ///< %globaltimer after the call and __threadfence().
  uint64_t key;        ///< Map key. Unused for queue operations.
  uint64_t arg;        ///< Input value for kInsert and kEnqueue.
  uint64_t ret_value;  ///< Output value for kFind and kDequeue when ret_ok.
  uint32_t thread_id;  ///< Global index of the issuing thread.
  OpType op;           ///< Operation kind.
  uint8_t ret_ok;      ///< 1 if inserted, found, erased, enqueued or dequeued.
  uint16_t reserved;   ///< Must be zero.
};

static_assert(sizeof(Event) == 48, "Event layout is part of the file format");
static_assert(std::is_trivially_copyable<Event>::value,
              "Event is copied between device and host with memcpy");

/// Returns true if `a` must be linearized before `b`.
///
/// Uses strict comparison: operations with equal timestamps are concurrent.
/// See docs/adr/0003-globaltimer-history-clock.md.
#if defined(__CUDACC__)
__host__ __device__
#endif
    inline constexpr bool
    Precedes(const Event& a, const Event& b) {
  return a.end_ns < b.start_ns;
}

}  // namespace gpulin

#endif  // GPULIN_EVENT_H_
