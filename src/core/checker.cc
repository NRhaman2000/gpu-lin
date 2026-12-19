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
#include <unordered_map>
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

/// Builds the time-ordered list of call and return entries for `events`.
///
/// Two entries per operation, sorted by time. At equal timestamps, calls sort
/// before returns, so an operation ending at t is concurrent with one
/// starting at t (strict precedence, ADR 0003). `head` is a sentinel before
/// the first entry; the list ends with nullptr.
void BuildEntryList(const std::vector<Event>& events,
                    std::vector<Entry>* entries_out, Entry* head) {
  const size_t n = events.size();
  std::vector<Entry>& entries = *entries_out;
  entries.assign(2 * n, Entry{});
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
  Entry* tail = head;
  head->next = nullptr;
  for (const auto& item : order) {
    Entry* e = &entries[item.second];
    e->prev = tail;
    tail->next = e;
    tail = e;
  }
}

/// Shared stop request for all workers of one Check call: set when a
/// partition fails (with stop_at_first_failure) or when the wall-clock limit
/// passes. Searches poll it and give up when it is set.
class StopSignal {
 public:
  explicit StopSignal(double max_seconds)
      : has_deadline_(max_seconds > 0),
        deadline_(
            std::chrono::steady_clock::now() +
            std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                std::chrono::duration<double>(max_seconds))) {}

  void RequestStop() { stop_.store(true, std::memory_order_relaxed); }

  /// Returns true if the search should stop. Reads the clock only every
  /// 4,096 steps, so polling costs almost nothing.
  bool ShouldStop(uint64_t step) {
    if (stop_.load(std::memory_order_relaxed)) return true;
    if (has_deadline_ && (step & 4095) == 0 &&
        std::chrono::steady_clock::now() > deadline_) {
      deadline_passed_.store(true, std::memory_order_relaxed);
      stop_.store(true, std::memory_order_relaxed);
      return true;
    }
    return false;
  }

  bool stopped() const { return stop_.load(std::memory_order_relaxed); }
  bool deadline_passed() const {
    return deadline_passed_.load(std::memory_order_relaxed);
  }

 private:
  const bool has_deadline_;
  const std::chrono::steady_clock::time_point deadline_;
  std::atomic<bool> stop_{false};
  std::atomic<bool> deadline_passed_{false};
};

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
               uint64_t max_cache_entries, StopSignal* stop,
               uint64_t* states_explored) {
  const size_t n = events.size();
  *states_explored = 0;
  if (n == 0) return Verdict::kPass;

  std::vector<Entry> entries;
  Entry head;
  BuildEntryList(events, &entries, &head);

  Bitset linearized(n);
  Model state;
  std::unordered_set<CacheKey<Model>, CacheKeyHash<Model>> cache;
  std::vector<std::pair<Entry*, Model>> stack;

  Entry* entry = head.next;
  while (head.next != nullptr) {
    if (++*states_explored > max_states || stop->ShouldStop(*states_explored)) {
      return Verdict::kTimeout;
    }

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

// --- Map search (ADR 0005) ---------------------------------------------------
//
// A search specialized for the register model of one map key. It explores the
// same linearizations as Search<RegisterModel>, but replaces most of its
// choices with moves that are provably safe:
//
//  1. State-preserving operations (every find, failed insert and failed
//     erase) are linearized as soon as they are minimal and consistent with
//     the current state. Moving such an operation to the front of any valid
//     linearization keeps it valid: it changes no state, and every operation
//     that must precede it has already been linearized.
//  2. When the key is present, the only state-changing move is a successful
//     erase. All successful erases have the same effect, so the one with the
//     earliest end time is taken (an exchange argument: it can replace any
//     other in a valid linearization without breaking real-time order).
//  3. When the key is absent, the move is a successful insert. Inserts whose
//     value no find ever returns are interchangeable, so only the earliest-
//     ending of them is tried; inserts with observed values are each tried.
//
// Only rule 3 creates choices, so the search backtracks only there and
// memoizes only there.

/// Register state with the values of unobserved inserts merged, so that
/// interchangeable states share cache entries.
struct MapState {
  bool present = false;
  bool observed = false;  ///< Value is returned by some find.
  uint64_t value = 0;     ///< Meaningful only if present && observed.

  bool operator==(const MapState& o) const {
    return present == o.present && observed == o.observed && value == o.value;
  }
};

/// Cache key: a 128-bit fingerprint of the set of linearized operations
/// (XOR of per-operation random values, updated in O(1) per lift) and the
/// state. Storing a fingerprint instead of the full bitset keeps each entry
/// at 32 bytes however long the partition is. Two different sets collide with
/// probability 2^-128 per pair, far below the chance of a hardware error.
struct MapCacheKey {
  uint64_t lo = 0;
  uint64_t hi = 0;
  MapState state;
  bool operator==(const MapCacheKey& o) const {
    return lo == o.lo && hi == o.hi && state == o.state;
  }
};

struct MapCacheKeyHash {
  size_t operator()(const MapCacheKey& k) const {
    return static_cast<size_t>(k.lo ^ (k.state.value * 0x9e3779b97f4a7c15ULL) ^
                               (uint64_t{k.state.present} << 1) ^
                               uint64_t{k.state.observed});
  }
};

/// True if `e` leaves the register state unchanged whenever it is legal.
bool PreservesState(const Event& e) {
  return !(e.ret_ok == 1 &&
           (e.op == OpType::kInsert || e.op == OpType::kErase));
}

/// True if the state-preserving operation `e` is legal in state `s`.
bool PreservingOpLegal(const Event& e, const MapState& s) {
  switch (e.op) {
    case OpType::kInsert:  // Failed insert: key must be present.
      return s.present;
    case OpType::kErase:  // Failed erase: key must be absent.
      return !s.present;
    case OpType::kFind:
      if (e.ret_ok == 0) return !s.present;
      return s.present && s.observed && s.value == e.ret_value;
    default:  // Queue operations are never legal on a map.
      return false;
  }
}

Verdict MapSearch(const std::vector<Event>& events, uint64_t max_states,
                  uint64_t max_cache_entries, StopSignal* stop,
                  uint64_t* states_explored) {
  const size_t n = events.size();
  *states_explored = 0;
  if (n == 0) return Verdict::kPass;

  std::unordered_set<uint64_t> observed_values;
  for (const Event& e : events) {
    if (e.op == OpType::kFind && e.ret_ok == 1) {
      observed_values.insert(e.ret_value);
    }
  }

  // Quick reject: a find can only return a value that some successful insert
  // stored, and that insert must start before the find ends.
  std::unordered_map<uint64_t, uint64_t> earliest_insert_start;
  for (const Event& e : events) {
    if (e.op != OpType::kInsert || e.ret_ok != 1) continue;
    auto [it, inserted] = earliest_insert_start.emplace(e.arg, e.start_ns);
    if (!inserted) it->second = std::min(it->second, e.start_ns);
  }
  for (const Event& e : events) {
    if (e.op != OpType::kFind || e.ret_ok != 1) continue;
    auto it = earliest_insert_start.find(e.ret_value);
    if (it == earliest_insert_start.end() || e.end_ns < it->second) {
      return Verdict::kFail;
    }
  }

  std::vector<Entry> entries;
  Entry head;
  BuildEntryList(events, &entries, &head);

  // Per-operation fingerprint values (SplitMix64 stream, fixed seed).
  std::vector<std::pair<uint64_t, uint64_t>> zobrist(n);
  uint64_t z = 0x243f6a8885a308d3ULL;
  auto next_random = [&z]() {
    z += 0x9e3779b97f4a7c15ULL;
    uint64_t x = z;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
  };
  for (auto& [lo, hi] : zobrist) {
    lo = next_random();
    hi = next_random();
  }

  // Deadline of each observed value's cluster: the earliest end among its
  // inserts and the finds that return it. The insert must be linearized
  // before that time, so clusters are tried earliest deadline first.
  std::unordered_map<uint64_t, uint64_t> cluster_deadline;
  for (const Event& e : events) {
    uint64_t v;
    if (e.op == OpType::kFind && e.ret_ok == 1) {
      v = e.ret_value;
    } else if (e.op == OpType::kInsert && e.ret_ok == 1 &&
               observed_values.count(e.arg) != 0) {
      v = e.arg;
    } else {
      continue;
    }
    auto [it, inserted] = cluster_deadline.emplace(v, e.end_ns);
    if (!inserted) it->second = std::min(it->second, e.end_ns);
  }

  MapCacheKey fingerprint;  // Fingerprint of the linearized set.
  MapState state;
  std::vector<Entry*> trail;  // Lifted calls, in linearization order.

  struct Choice {
    size_t trail_size;            // Trail length before the choice.
    MapState state;               // State before the choice.
    std::vector<Entry*> options;  // Successful inserts to try, in order.
    size_t next = 0;              // Index of the option being tried.
  };
  std::vector<Choice> choices;
  std::unordered_set<MapCacheKey, MapCacheKeyHash> cache;

  auto toggle = [&](size_t op) {
    fingerprint.lo ^= zobrist[op].first;
    fingerprint.hi ^= zobrist[op].second;
  };
  auto lift = [&](Entry* call) {
    Lift(call);
    toggle(call->op);
    trail.push_back(call);
  };
  auto apply_insert = [&](Entry* call) {
    const Event& e = events[call->op];
    state.present = true;
    state.observed = observed_values.count(e.arg) != 0;
    state.value = state.observed ? e.arg : 0;
    lift(call);
  };

  for (;;) {
    // Deterministic moves: rules 1 and 2.
    bool moved = true;
    while (moved && head.next != nullptr) {
      moved = false;
      Entry* earliest_erase = nullptr;
      for (Entry* e = head.next; e != nullptr && e->is_call;) {
        Entry* next = e->next;
        const Event& ev = events[e->op];
        if (PreservesState(ev)) {
          if (PreservingOpLegal(ev, state)) {
            lift(e);
            moved = true;
          }
        } else if (ev.op == OpType::kErase && state.present &&
                   (earliest_erase == nullptr ||
                    ev.end_ns < events[earliest_erase->op].end_ns)) {
          earliest_erase = e;
        }
        e = next;
      }
      if (!moved && earliest_erase != nullptr) {
        state = MapState{};
        lift(earliest_erase);
        moved = true;
      }
      *states_explored += 1;
      if (*states_explored > max_states || stop->ShouldStop(*states_explored)) {
        return Verdict::kTimeout;
      }
    }
    if (head.next == nullptr) return Verdict::kPass;

    // Rule 3: branch over successful inserts, if the key is absent.
    std::vector<Entry*> options;
    if (!state.present) {
      Entry* earliest_unobserved = nullptr;
      for (Entry* e = head.next; e != nullptr && e->is_call; e = e->next) {
        const Event& ev = events[e->op];
        if (ev.op != OpType::kInsert || ev.ret_ok != 1) continue;
        if (observed_values.count(ev.arg) != 0) {
          options.push_back(e);
        } else if (earliest_unobserved == nullptr ||
                   ev.end_ns < events[earliest_unobserved->op].end_ns) {
          earliest_unobserved = e;
        }
      }
      if (earliest_unobserved != nullptr)
        options.push_back(earliest_unobserved);
      auto deadline = [&](Entry* e) {
        const Event& ev = events[e->op];
        auto it = cluster_deadline.find(ev.arg);
        return it == cluster_deadline.end() ? ev.end_ns : it->second;
      };
      std::sort(options.begin(), options.end(),
                [&](Entry* a, Entry* b) { return deadline(a) < deadline(b); });
    }

    bool advanced = false;
    if (options.size() == 1) {
      apply_insert(options[0]);  // No alternative: not a choice.
      advanced = true;
    } else if (!options.empty()) {
      MapCacheKey key = fingerprint;
      key.state = state;
      if (cache.insert(key).second) {
        if (cache.size() > max_cache_entries) return Verdict::kTimeout;
        choices.push_back(Choice{trail.size(), state, std::move(options), 0});
        apply_insert(choices.back().options[0]);
        advanced = true;
      }
    }

    // Dead end: undo to the most recent choice with an untried option.
    while (!advanced) {
      if (choices.empty()) return Verdict::kFail;
      Choice& c = choices.back();
      while (trail.size() > c.trail_size) {
        Entry* call = trail.back();
        trail.pop_back();
        toggle(call->op);
        Unlift(call);
      }
      state = c.state;
      if (++c.next < c.options.size()) {
        apply_insert(c.options[c.next]);
        advanced = true;
      } else {
        choices.pop_back();
      }
    }
  }
}

/// Approximate heap bytes per cache entry beyond the bitset: model state,
/// hash-node and vector overheads.
constexpr uint64_t kCacheEntryOverhead = 128;

Verdict SearchFor(ObjectKind kind, Algorithm algorithm,
                  const std::vector<Event>& events, uint64_t max_states,
                  uint64_t memory_bytes, StopSignal* stop, uint64_t* states) {
  const uint64_t entry_bytes =
      (events.size() + 63) / 64 * sizeof(uint64_t) + kCacheEntryOverhead;
  const uint64_t max_entries = memory_bytes / entry_bytes;
  if (kind == ObjectKind::kQueue) {
    return Search<QueueModel>(events, max_states, max_entries, stop, states);
  }
  if (algorithm == Algorithm::kGeneric) {
    return Search<RegisterModel>(events, max_states, max_entries, stop, states);
  }
  const uint64_t map_entries =
      memory_bytes / (sizeof(MapCacheKey) + kCacheEntryOverhead);
  return MapSearch(events, max_states, map_entries, stop, states);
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

  StopSignal stop(options.max_seconds);
  std::atomic<size_t> next{0};
  auto worker = [&]() {
    for (size_t i = next++; i < parts.size(); i = next++) {
      PartitionResult& part = parts[i];
      if (stop.stopped() && !stop.deadline_passed()) {
        part.checked = false;  // Another partition already failed.
        continue;
      }
      part.verdict = SearchFor(history.config.kind, options.algorithm,
                               part.events, options.max_states, memory_per_job,
                               &stop, &part.states_explored);
      if (part.verdict == Verdict::kFail && options.stop_at_first_failure) {
        stop.RequestStop();
      } else if (part.verdict == Verdict::kTimeout && stop.stopped() &&
                 !stop.deadline_passed()) {
        part.checked = false;  // Interrupted because another one failed.
      }
    }
  };
  std::vector<std::thread> pool;
  for (unsigned j = 1; j < jobs; ++j) pool.emplace_back(worker);
  worker();
  for (std::thread& t : pool) t.join();

  CheckResult result;
  result.partitions = parts.size();
  for (PartitionResult& p : parts) {
    if (!p.checked) {
      ++result.unchecked;
      continue;
    }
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

}  // namespace gpulin
