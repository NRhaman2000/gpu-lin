// SPDX-License-Identifier: MIT
//
// model.h - Sequential specifications used by the linearizability checker.

#ifndef GPULIN_MODEL_H_
#define GPULIN_MODEL_H_

#include <cstdint>
#include <deque>
#include <functional>
#include <optional>

#include "gpulin/event.h"

namespace gpulin {

/// Sequential specification of a single map key.
///
/// State is either absent or a value. Insert never overwrites an existing
/// value. Models are value types: the checker copies them to backtrack.
class RegisterModel {
 public:
  /// Applies `e` to the state. Returns true if the model's result equals the
  /// recorded result (`e.ret_ok`, and `e.ret_value` for a successful find).
  /// On false the state is left unchanged.
  bool Apply(const Event& e);

  /// Hash of the current state, for the checker's memoization cache.
  size_t Hash() const;

  bool operator==(const RegisterModel& other) const {
    return value_ == other.value_;
  }

 private:
  std::optional<uint64_t> value_;
};

/// Sequential specification of a FIFO queue. Dequeue on an empty queue
/// returns ret_ok == 0.
class QueueModel {
 public:
  bool Apply(const Event& e);
  size_t Hash() const;

  bool operator==(const QueueModel& other) const {
    return items_ == other.items_;
  }

 private:
  std::deque<uint64_t> items_;
};

}  // namespace gpulin

#endif  // GPULIN_MODEL_H_
