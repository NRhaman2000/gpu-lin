// SPDX-License-Identifier: MIT
//
// test_util.h - Helpers for building histories in tests.

#ifndef GPULIN_TESTS_TEST_UTIL_H_
#define GPULIN_TESTS_TEST_UTIL_H_

#include <cstdint>
#include <vector>

#include "gpulin/event.h"
#include "gpulin/history_io.h"

namespace gpulin::testing {

inline Event Op(OpType op, uint64_t start, uint64_t end, uint64_t key = 0,
                uint64_t arg = 0, bool ok = true, uint64_t ret_value = 0,
                uint32_t thread = 0) {
  Event e{};
  e.start_ns = start;
  e.end_ns = end;
  e.key = key;
  e.arg = arg;
  e.ret_value = ret_value;
  e.thread_id = thread;
  e.op = op;
  e.ret_ok = ok ? 1 : 0;
  return e;
}

inline Event Insert(uint64_t start, uint64_t end, uint64_t key, uint64_t value,
                    bool ok) {
  return Op(OpType::kInsert, start, end, key, value, ok);
}
inline Event Find(uint64_t start, uint64_t end, uint64_t key, bool found,
                  uint64_t value = 0) {
  return Op(OpType::kFind, start, end, key, 0, found, value);
}
inline Event Erase(uint64_t start, uint64_t end, uint64_t key, bool ok) {
  return Op(OpType::kErase, start, end, key, 0, ok);
}
inline Event Enqueue(uint64_t start, uint64_t end, uint64_t value) {
  return Op(OpType::kEnqueue, start, end, 0, value, true);
}
inline Event Dequeue(uint64_t start, uint64_t end, bool ok,
                     uint64_t value = 0) {
  return Op(OpType::kDequeue, start, end, 0, 0, ok, value);
}

inline History MakeHistory(ObjectKind kind, std::vector<Event> events) {
  History h;
  h.config.kind = kind;
  h.events = std::move(events);
  return h;
}

}  // namespace gpulin::testing

#endif  // GPULIN_TESTS_TEST_UTIL_H_
