// SPDX-License-Identifier: MIT
//
// checker.cc - Linearizability checking (Wing-Gong search with Lowe's
// memoization) and delta-debugging minimization.
//
// See docs/DESIGN.md sections 3.8 and 3.9.

#include "gpulin/checker.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#include "gpulin/model.h"

namespace gpulin {
namespace {

/// Fixed-size bitset over operation indices, hashable for the cache.
class Bitset {
 public:
  explicit Bitset(size_t bits) : words_((bits + 63) / 64, 0) {}

  void Set(size_t i) { words_[i / 64] |= uint64_t{1} << (i % 64); }
  void Reset(size_t i) { words_[i / 64] &= ~(uint64_t{1} << (i % 64)); }

  size_t Hash() const {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (const uint64_t w : words_) h = (h ^ w) * 0x100000001b3ULL;
    return static_cast<size_t>(h);
  }

  bool operator==(const Bitset& other) const { return words_ == other.words_; }

 private:
  std::vector<uint64_t> words_;
};

/// Node of the time-ordered doubly linked list of call and return entries.
struct Entry {
  bool is_call = false;
  size_t op = 0;
  Entry* prev = nullptr;
  Entry* next = nullptr;
  Entry* match = nullptr;  ///< Call's return entry, or return's call entry.
};

/// Removes a call entry and its matching return entry from the list.
void Lift(Entry* call) {
  call->prev->next = call->next;
  call->next->prev = call->prev;
  Entry* ret = call->match;
  ret->prev->next = ret->next;
  if (ret->next != nullptr) ret->next->prev = ret->prev;
}

/// Restores entries removed by Lift(call), in reverse order.
void Unlift(Entry* call) {
  Entry* ret = call->match;
  ret->prev->next = ret;
  if (ret->next != nullptr) ret->next->prev = ret;
  call->prev->next = call;
  call->next->prev = call;
}

template <typename Model>
struct CacheKey {
  Bitset linearized;
  Model state;
  bool operator==(const CacheKey& other) const {
    return state == other.state && linearized == other.linearized;
  }
};

template <typename Model>
struct CacheKeyHash {
  size_t operator()(const CacheKey<Model>& k) const {
    return k.linearized.Hash() ^ (k.state.Hash() * 0x9e3779b97f4a7c15ULL);
  }
};

/// Decides whether `events` is linearizable with respect to `Model`.
template <typename Model>
Verdict Search(const std::vector<Event>& events, uint64_t max_states,
               uint64_t max_cache_entries, uint64_t* states_explored) {
  const size_t n = events.size();
  *states_explored = 0;
  if (n == 0) return Verdict::kPass;

  // Two entries per operation, sorted by time. At equal timestamps, calls sort
  // before returns, so an operation ending at t is concurrent with one
  // starting at t (strict precedence, ADR 0003).
  std::vector<Entry> entries(2 * n);
  std::vector<std::pair<uint64_t, size_t>> order;  // (time, entry index)
  order.reserve(2 * n);
  for (size_t i = 0; i < n; ++i) {
    entries[2 * i] = Entry{true, i, nullptr, nullptr, &entries[2 * i + 1]};
    entries[2 * i + 1] = Entry{false, i, nullptr, nullptr, &entries[2 * i]};
    order.emplace_back(events[i].start_ns, 2 * i);
    order.emplace_back(events[i].end_ns, 2 * i + 1);
  }
  std::sort(order.begin(), order.end(), [&](const auto& a, const auto& b) {
    if (a.first != b.first) return a.first < b.first;
    return entries[a.second].is_call && !entries[b.second].is_call;
  });

  Entry head;
  Entry* tail = &head;
  for (const auto& item : order) {
    Entry* e = &entries[item.second];
    e->prev = tail;
    tail->next = e;
    tail = e;
  }

  Bitset linearized(n);
  Model state;
  std::unordered_set<CacheKey<Model>, CacheKeyHash<Model>> cache;
  std::vector<std::pair<Entry*, Model>> stack;

  Entry* entry = head.next;
  while (head.next != nullptr) {
    if (++*states_explored > max_states) return Verdict::kTimeout;

    if (entry->is_call) {
      Model next_state = state;
      if (next_state.Apply(events[entry->op])) {
        linearized.Set(entry->op);
        if (cache.insert(CacheKey<Model>{linearized, next_state}).second) {
          if (cache.size() > max_cache_entries) return Verdict::kTimeout;
          stack.emplace_back(entry, state);
          state = std::move(next_state);
          Lift(entry);
          entry = head.next;
          continue;
        }
        linearized.Reset(entry->op);
      }
      entry = entry->next;
    } else {
      // A return entry is reached: its operation must already have been
      // linearized. Backtrack to the most recent choice.
      if (stack.empty()) return Verdict::kFail;
      Entry* call = stack.back().first;
      state = std::move(stack.back().second);
      stack.pop_back();
      linearized.Reset(call->op);
      Unlift(call);
      entry = call->next;
    }
  }
  return Verdict::kPass;
}

/// Approximate heap bytes per cache entry beyond the bitset: model state,
/// hash-node and vector overheads.
constexpr uint64_t kCacheEntryOverhead = 128;

Verdict SearchFor(ObjectKind kind, const std::vector<Event>& events,
                  uint64_t max_states, uint64_t memory_bytes,
                  uint64_t* states) {
  const uint64_t entry_bytes =
      (events.size() + 63) / 64 * sizeof(uint64_t) + kCacheEntryOverhead;
  const uint64_t max_entries = memory_bytes / entry_bytes;
  return kind == ObjectKind::kQueue
             ? Search<QueueModel>(events, max_states, max_entries, states)
             : Search<RegisterModel>(events, max_states, max_entries, states);
}

/// Splits a history into independently checkable partitions (ADR 0004).
std::vector<PartitionResult> Partition(const History& history) {
  std::vector<PartitionResult> parts;
  if (history.config.kind == ObjectKind::kQueue) {
    parts.emplace_back();
    parts.back().events = history.events;
    return parts;
  }
  std::map<uint64_t, std::vector<Event>> by_key;
  for (const Event& e : history.events) by_key[e.key].push_back(e);
  parts.reserve(by_key.size());
  for (auto& [key, events] : by_key) {
    PartitionResult p;
    p.key = key;
    p.events = std::move(events);
    parts.push_back(std::move(p));
  }
  return parts;
}

}  // namespace

CheckResult Check(const History& history, const CheckOptions& options) {
  const auto start = std::chrono::steady_clock::now();
  std::vector<PartitionResult> parts = Partition(history);

  unsigned jobs = options.jobs != 0
                      ? options.jobs
                      : std::max(1u, std::thread::hardware_concurrency());
  jobs = static_cast<unsigned>(std::min<size_t>(jobs, parts.size()));

  // Each worker runs one search at a time, so the budget is split evenly.
  const uint64_t memory_per_job = options.max_memory_bytes / std::max(1u, jobs);

  std::atomic<size_t> next{0};
  auto worker = [&]() {
    for (size_t i = next++; i < parts.size(); i = next++) {
      parts[i].verdict =
          SearchFor(history.config.kind, parts[i].events, options.max_states,
                    memory_per_job, &parts[i].states_explored);
    }
  };
  std::vector<std::thread> pool;
  for (unsigned j = 1; j < jobs; ++j) pool.emplace_back(worker);
  worker();
  for (std::thread& t : pool) t.join();

  CheckResult result;
  result.partitions = parts.size();
  for (PartitionResult& p : parts) {
    if (p.verdict == Verdict::kPass) continue;
    if (p.verdict == Verdict::kFail) {
      result.verdict = Verdict::kFail;
    } else if (result.verdict == Verdict::kPass) {
      result.verdict = Verdict::kTimeout;
    }
    result.failures.push_back(std::move(p));
  }
  result.seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  return result;
}

std::vector<Event> Minimize(const std::vector<Event>& events, ObjectKind kind) {
  auto fails = [kind](const std::vector<Event>& candidate) {
    History h;
    h.config.kind = kind;
    h.events = candidate;
    CheckOptions options;
    options.jobs = 1;
    return Check(h, options).verdict == Verdict::kFail;
  };

  // ddmin (Zeller and Hildebrandt, 2002), complement-only variant: the result
  // is 1-minimal because the final pass tries removing every single event.
  std::vector<Event> current = events;
  size_t granularity = 2;
  while (current.size() >= 2) {
    const size_t chunk = (current.size() + granularity - 1) / granularity;
    bool reduced = false;
    for (size_t begin = 0; begin < current.size(); begin += chunk) {
      const size_t end = std::min(begin + chunk, current.size());
      std::vector<Event> complement;
      complement.reserve(current.size() - (end - begin));
      complement.insert(complement.end(), current.begin(),
                        current.begin() + static_cast<std::ptrdiff_t>(begin));
      complement.insert(complement.end(),
                        current.begin() + static_cast<std::ptrdiff_t>(end),
                        current.end());
      if (fails(complement)) {
        current = std::move(complement);
        granularity = std::max<size_t>(granularity - 1, 2);
        reduced = true;
        break;
      }
    }
    if (!reduced) {
      if (granularity >= current.size()) break;
      granularity = std::min(current.size(), granularity * 2);
    }
  }
  return current;
}

}  // namespace gpulin
