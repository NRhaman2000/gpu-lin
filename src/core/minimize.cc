// SPDX-License-Identifier: MIT
//
// minimize.cc - Sound minimization of failing histories.
//
// Removing an arbitrary operation can turn a history that fails for one
// reason into a smaller one that fails for an unrelated reason (for example,
// removing an insert makes its erase impossible). Every reduction here is
// instead one where "the smaller history fails" implies "the original fails":
//
//  1. Removing a state-preserving operation. If the original had a valid
//     linearization, deleting an operation that changes no state from it
//     leaves a valid linearization of the smaller history.
//  2. Removing a suffix after a quiescent point (every kept operation ends
//     before every removed one starts). The kept operations precede the
//     removed ones in every linearization, so they form its prefix.
//  3. For maps, removing a prefix before a quiescent point at which the key
//     must be absent. The removed operations precede the kept ones and leave
//     the empty state, from which the kept ones then had to be valid.
//
// See docs/DESIGN.md section 3.9.

#include "gpulin/minimize.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "gpulin/checker.h"

namespace gpulin {
namespace {

bool Fails(const std::vector<Event>& events, ObjectKind kind) {
  History h;
  h.config.kind = kind;
  h.events = events;
  CheckOptions options;
  options.jobs = 1;
  return Check(h, options).verdict == Verdict::kFail;
}

/// True if `e` leaves the object's state unchanged whenever it is legal.
bool PreservesState(const Event& e, ObjectKind kind) {
  if (e.ret_ok == 0) return true;  // Failed operations change nothing.
  if (kind == ObjectKind::kMap) return e.op == OpType::kFind;
  return false;  // Successful enqueues and dequeues change the queue.
}

/// Sorts by start time and returns the quiescent points: indices i such that
/// every event before i ends before every event from i on starts.
std::vector<size_t> QuiescentPoints(std::vector<Event>* events) {
  std::sort(events->begin(), events->end(), [](const Event& a, const Event& b) {
    return a.start_ns < b.start_ns;
  });
  std::vector<size_t> points;
  uint64_t max_end = 0;
  for (size_t i = 0; i < events->size(); ++i) {
    if (i > 0 && max_end < (*events)[i].start_ns) points.push_back(i);
    max_end = std::max(max_end, (*events)[i].end_ns);
  }
  return points;
}

/// Rule 2: keeps the shortest failing prefix that ends at a quiescent point.
/// Failure of such prefixes is monotone, so a binary search finds it.
bool TruncateSuffix(std::vector<Event>* events, ObjectKind kind) {
  const std::vector<size_t> points = QuiescentPoints(events);
  size_t lo = 0;
  size_t hi = points.size();  // points[hi] is "keep everything".
  while (lo < hi) {
    const size_t mid = (lo + hi) / 2;
    const std::vector<Event> prefix(events->begin(),
                                    events->begin() + points[mid]);
    if (Fails(prefix, kind)) {
      hi = mid;
    } else {
      lo = mid + 1;
    }
  }
  if (lo == points.size()) return false;
  events->resize(points[lo]);
  return true;
}

/// Rule 3 (maps): drops the longest prefix that ends at a quiescent point
/// where the key must be absent, if the rest still fails.
bool TruncatePrefix(std::vector<Event>* events) {
  const std::vector<size_t> points = QuiescentPoints(events);
  constexpr size_t kMaxAttempts = 64;
  size_t attempts = 0;
  for (auto it = points.rbegin(); it != points.rend(); ++it) {
    if (++attempts > kMaxAttempts) break;
    const size_t cut = *it;
    const std::vector<Event> suffix(events->begin() + cut, events->end());
    if (!Fails(suffix, ObjectKind::kMap)) continue;

    // The key must be absent at the cut iff the prefix cannot be followed by
    // an operation that requires presence (a failed insert).
    std::vector<Event> probe(events->begin(), events->begin() + cut);
    uint64_t max_end = 0;
    for (const Event& e : probe) max_end = std::max(max_end, e.end_ns);
    Event requires_present{};
    requires_present.op = OpType::kInsert;
    requires_present.key = probe.front().key;
    requires_present.start_ns = max_end + 1;
    requires_present.end_ns = max_end + 1;
    probe.push_back(requires_present);
    if (!Fails(probe, ObjectKind::kMap)) continue;

    events->erase(events->begin(), events->begin() + cut);
    return true;
  }
  return false;
}

/// Rule 1: delta debugging (complement removal) restricted to state-
/// preserving events, then single-event removal for 1-minimality among them.
bool RemovePreserving(std::vector<Event>* events, ObjectKind kind) {
  std::vector<Event> fixed;
  std::vector<Event> removable;
  for (const Event& e : *events) {
    (PreservesState(e, kind) ? removable : fixed).push_back(e);
  }
  if (removable.empty()) return false;
  const size_t before = removable.size();

  auto fails_with = [&](const std::vector<Event>& subset) {
    std::vector<Event> candidate = fixed;
    candidate.insert(candidate.end(), subset.begin(), subset.end());
    return Fails(candidate, kind);
  };

  size_t granularity = 2;
  while (!removable.empty()) {
    const size_t chunk = (removable.size() + granularity - 1) / granularity;
    bool reduced = false;
    for (size_t begin = 0; begin < removable.size(); begin += chunk) {
      const size_t end = std::min(begin + chunk, removable.size());
      std::vector<Event> complement(removable.begin(),
                                    removable.begin() + begin);
      complement.insert(complement.end(), removable.begin() + end,
                        removable.end());
      if (fails_with(complement)) {
        removable = std::move(complement);
        granularity = std::max<size_t>(granularity - 1, 2);
        reduced = true;
        break;
      }
    }
    if (!reduced) {
      if (granularity >= removable.size()) break;
      granularity = std::min(removable.size(), granularity * 2);
    }
  }
  if (removable.size() == before) return false;
  fixed.insert(fixed.end(), removable.begin(), removable.end());
  *events = std::move(fixed);
  return true;
}

}  // namespace

std::vector<Event> Minimize(const std::vector<Event>& events, ObjectKind kind) {
  std::vector<Event> current = events;
  if (current.empty() || !Fails(current, kind)) return current;

  // Each rule can expose new opportunities for the others (removing events
  // creates quiescent points), so apply them until none makes progress.
  bool progress = true;
  while (progress) {
    progress = false;
    progress |= TruncateSuffix(&current, kind);
    if (kind == ObjectKind::kMap) progress |= TruncatePrefix(&current);
    progress |= RemovePreserving(&current, kind);
  }
  std::sort(current.begin(), current.end(), [](const Event& a, const Event& b) {
    return a.start_ns < b.start_ns;
  });
  return current;
}

}  // namespace gpulin
