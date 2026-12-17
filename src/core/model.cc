// SPDX-License-Identifier: MIT
//
// model.cc - Sequential specifications used by the linearizability checker.

#include "gpulin/model.h"

#include <cstddef>
#include <cstdint>

namespace gpulin {
namespace {

// Mixes a 64-bit value into a well-distributed hash (SplitMix64 finalizer).
size_t Mix(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return static_cast<size_t>(x ^ (x >> 31));
}

}  // namespace

bool RegisterModel::Apply(const Event& e) {
  const bool present = value_.has_value();
  switch (e.op) {
    case OpType::kInsert:
      if (present) return e.ret_ok == 0;
      if (e.ret_ok == 0) return false;
      value_ = e.arg;
      return true;
    case OpType::kFind:
      if (!present) return e.ret_ok == 0;
      return e.ret_ok == 1 && e.ret_value == *value_;
    case OpType::kErase:
      if (!present) return e.ret_ok == 0;
      if (e.ret_ok == 0) return false;
      value_.reset();
      return true;
    default:
      return false;
  }
}

size_t RegisterModel::Hash() const {
  return value_.has_value() ? Mix(*value_) : 0;
}

bool QueueModel::Apply(const Event& e) {
  switch (e.op) {
    case OpType::kEnqueue:
      // A failed enqueue (for example, a full bounded queue) has no effect.
      if (e.ret_ok != 0) items_.push_back(e.arg);
      return true;
    case OpType::kDequeue:
      if (items_.empty()) return e.ret_ok == 0;
      if (e.ret_ok == 0 || e.ret_value != items_.front()) return false;
      items_.pop_front();
      return true;
    default:
      return false;
  }
}

size_t QueueModel::Hash() const {
  size_t h = Mix(items_.size());
  for (const uint64_t item : items_) h = Mix(h ^ item);
  return h;
}

}  // namespace gpulin
