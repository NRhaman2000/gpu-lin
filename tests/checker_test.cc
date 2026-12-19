// SPDX-License-Identifier: MIT
//
// Unit tests U3, U4 and U6 (docs/TEST_PLAN.md): checker, partitioning and
// minimizer.

#include "gpulin/checker.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <optional>
#include <random>
#include <vector>

#include "gpulin/minimize.h"
#include "gpulin/model.h"
#include "test_util.h"

namespace gpulin {
namespace {

using testing::Dequeue;
using testing::Enqueue;
using testing::Erase;
using testing::Find;
using testing::Insert;
using testing::MakeHistory;

Verdict CheckMap(std::vector<Event> events) {
  return Check(MakeHistory(ObjectKind::kMap, std::move(events))).verdict;
}

Verdict CheckQueue(std::vector<Event> events) {
  return Check(MakeHistory(ObjectKind::kQueue, std::move(events))).verdict;
}

// --- U3: verdicts on hand-written histories ---------------------------------

TEST(CheckerTest, EmptyHistoryPasses) {
  EXPECT_EQ(CheckMap({}), Verdict::kPass);
}

TEST(CheckerTest, SequentialCorrectHistoryPasses) {
  EXPECT_EQ(CheckMap({Insert(0, 10, 1, 5, true), Find(20, 30, 1, true, 5),
                      Erase(40, 50, 1, true), Find(60, 70, 1, false)}),
            Verdict::kPass);
}

TEST(CheckerTest, SequentialStaleReadFails) {
  // The find starts after the insert finished, so it must see the value.
  EXPECT_EQ(CheckMap({Insert(0, 10, 1, 5, true), Find(20, 30, 1, false)}),
            Verdict::kFail);
}

TEST(CheckerTest, OverlappingFindMayMissInsert) {
  EXPECT_EQ(CheckMap({Insert(0, 30, 1, 5, true), Find(10, 20, 1, false)}),
            Verdict::kPass);
}

TEST(CheckerTest, OverlappingFindMaySeeInsert) {
  EXPECT_EQ(CheckMap({Insert(0, 30, 1, 5, true), Find(10, 20, 1, true, 5)}),
            Verdict::kPass);
}

TEST(CheckerTest, TwoSuccessfulInsertsOfOneKeyFail) {
  // The duplicate-insert race: no sequential order lets both succeed.
  EXPECT_EQ(CheckMap({Insert(0, 30, 1, 5, true), Insert(10, 40, 1, 6, true)}),
            Verdict::kFail);
}

TEST(CheckerTest, ConcurrentInsertsWithOneWinnerPass) {
  EXPECT_EQ(CheckMap({Insert(0, 30, 1, 5, true), Insert(10, 40, 1, 6, false),
                      Find(50, 60, 1, true, 5)}),
            Verdict::kPass);
}

TEST(CheckerTest, WinnerMustMatchLaterRead) {
  EXPECT_EQ(CheckMap({Insert(0, 30, 1, 5, true), Insert(10, 40, 1, 6, false),
                      Find(50, 60, 1, true, 6)}),
            Verdict::kFail);
}

TEST(CheckerTest, EqualTimestampsAreConcurrent) {
  // Insert ends at 10 and find starts at 10: the operations overlap, so the
  // find may be ordered first (ADR 0003).
  EXPECT_EQ(CheckMap({Insert(0, 10, 1, 5, true), Find(10, 20, 1, false)}),
            Verdict::kPass);
  EXPECT_EQ(CheckMap({Insert(0, 10, 1, 5, true), Find(11, 20, 1, false)}),
            Verdict::kFail);
}

TEST(CheckerTest, RequiresBacktracking) {
  // The checker must try linearizing the second insert's failure before the
  // first insert succeeds, then undo choices that lead to a dead end.
  EXPECT_EQ(CheckMap({Insert(0, 100, 1, 5, true), Erase(10, 90, 1, true),
                      Insert(20, 80, 1, 6, true), Find(110, 120, 1, true, 6)}),
            Verdict::kPass);
}

TEST(CheckerTest, QueueFifoViolationFails) {
  EXPECT_EQ(CheckQueue({Enqueue(0, 10, 1), Enqueue(20, 30, 2),
                        Dequeue(40, 50, true, 2)}),
            Verdict::kFail);
}

TEST(CheckerTest, QueueConcurrentEnqueuesMayReorder) {
  EXPECT_EQ(CheckQueue({Enqueue(0, 30, 1), Enqueue(10, 40, 2),
                        Dequeue(50, 60, true, 2), Dequeue(70, 80, true, 1)}),
            Verdict::kPass);
}

TEST(CheckerTest, SearchBudgetProducesTimeout) {
  std::vector<Event> events;
  for (uint64_t i = 0; i < 40; ++i) {
    events.push_back(Insert(i, 1000 + i, 1, i, i == 0));
  }
  events.push_back(Find(2000, 2001, 1, true, 999));  // Unsatisfiable.
  History h = MakeHistory(ObjectKind::kMap, events);
  CheckOptions options;
  options.algorithm = Algorithm::kGeneric;
  options.max_states = 10;
  EXPECT_EQ(Check(h, options).verdict, Verdict::kTimeout);
}

TEST(CheckerTest, MemoryBudgetProducesTimeout) {
  std::vector<Event> events;
  for (uint64_t i = 0; i < 40; ++i) {
    events.push_back(Insert(i, 1000 + i, 1, i, i == 0));
  }
  events.push_back(Find(2000, 2001, 1, true, 999));  // Unsatisfiable.
  History h = MakeHistory(ObjectKind::kMap, events);
  CheckOptions options;
  options.algorithm = Algorithm::kGeneric;
  options.jobs = 1;
  options.max_memory_bytes = 4096;  // Room for about 30 cache entries.
  EXPECT_EQ(Check(h, options).verdict, Verdict::kTimeout);
}

TEST(CheckerTest, StopAtFirstFailureSkipsRemainingKeys) {
  std::vector<Event> events = {Find(0, 1, 0, true, 42)};  // Key 0 fails.
  for (uint64_t key = 1; key <= 49; ++key) {
    events.push_back(Insert(0, 1, key, key, true));
  }
  CheckOptions options;
  options.jobs = 1;  // Keys are checked in order: 0 first.
  options.stop_at_first_failure = true;
  const CheckResult result =
      Check(MakeHistory(ObjectKind::kMap, events), options);
  EXPECT_EQ(result.verdict, Verdict::kFail);
  EXPECT_EQ(result.partitions, 50u);
  EXPECT_EQ(result.unchecked, 49u);
  ASSERT_EQ(result.failures.size(), 1u);
  EXPECT_EQ(result.failures[0].key, 0u);
}

TEST(CheckerTest, WallClockLimitProducesTimeout) {
  std::vector<Event> events;
  for (uint64_t i = 0; i < 40; ++i) {
    events.push_back(Insert(i, 1000 + i, 1, i, i == 0));
  }
  events.push_back(Find(2000, 2001, 1, true, 999));  // Unsatisfiable.
  CheckOptions options;
  options.algorithm = Algorithm::kGeneric;
  options.max_seconds = 1e-9;
  const CheckResult result =
      Check(MakeHistory(ObjectKind::kMap, events), options);
  EXPECT_EQ(result.verdict, Verdict::kTimeout);
  EXPECT_EQ(result.unchecked, 0u);
}

// --- U4: partitioning --------------------------------------------------------

TEST(CheckerTest, FailureIsAttributedToItsKey) {
  const CheckResult result = Check(MakeHistory(
      ObjectKind::kMap, {Insert(0, 10, 1, 5, true), Find(20, 30, 1, true, 5),
                         Insert(0, 10, 2, 5, true), Find(20, 30, 2, false),
                         Insert(0, 10, 3, 7, true)}));
  EXPECT_EQ(result.verdict, Verdict::kFail);
  EXPECT_EQ(result.partitions, 3u);
  ASSERT_EQ(result.failures.size(), 1u);
  ASSERT_TRUE(result.failures[0].key.has_value());
  EXPECT_EQ(*result.failures[0].key, 2u);
  EXPECT_EQ(result.failures[0].events.size(), 2u);
}

// --- Property test: histories generated from a sequential execution ---------

// Builds a linearizable history: operations are executed one at a time on a
// reference model at increasing linearization points, and each recorded
// interval is widened randomly around its point.
std::vector<Event> RandomLinearizableMapHistory(std::mt19937_64& rng,
                                                size_t num_ops,
                                                uint64_t num_keys,
                                                uint64_t max_width) {
  std::vector<RegisterModel> models(num_keys);
  std::vector<Event> events;
  std::uniform_int_distribution<uint64_t> key_dist(0, num_keys - 1);
  std::uniform_int_distribution<int> op_dist(0, 2);
  std::uniform_int_distribution<uint64_t> width(0, max_width);
  uint64_t t = max_width + 1;
  for (size_t i = 0; i < num_ops; ++i) {
    t += 1 + width(rng) / 4;
    const uint64_t key = key_dist(rng);
    const OpType op = static_cast<OpType>(op_dist(rng));
    // Try both possible results; exactly the consistent one is applied.
    for (const bool ok : {true, false}) {
      Event e = testing::Op(op, t - width(rng), t + width(rng), key, i, ok,
                            /*ret_value=*/0, static_cast<uint32_t>(i));
      RegisterModel probe = models[key];
      if (op == OpType::kFind && ok) {
        // A successful find must report the stored value; recover it by
        // checking which value the model accepts.
        bool matched = false;
        for (const Event& prior : events) {
          if (prior.key != key || prior.op != OpType::kInsert) continue;
          e.ret_value = prior.arg;
          RegisterModel trial = models[key];
          if (trial.Apply(e)) {
            matched = true;
            break;
          }
        }
        if (!matched) continue;
        probe = models[key];
      }
      if (probe.Apply(e)) {
        models[key] = probe;
        events.push_back(e);
        break;
      }
    }
  }
  std::shuffle(events.begin(), events.end(), rng);
  return events;
}

TEST(CheckerPropertyTest, GeneratedLinearizableHistoriesPass) {
  std::mt19937_64 rng(12345);
  for (int trial = 0; trial < 200; ++trial) {
    const auto events = RandomLinearizableMapHistory(rng, 200, 4, 50);
    ASSERT_EQ(CheckMap(events), Verdict::kPass) << "trial " << trial;
  }
}

TEST(CheckerPropertyTest, LargeHistoryWithinBudget) {
  std::mt19937_64 rng(99);
  const auto events = RandomLinearizableMapHistory(rng, 100000, 1024, 200);
  const CheckResult result = Check(MakeHistory(ObjectKind::kMap, events));
  EXPECT_EQ(result.verdict, Verdict::kPass);
  EXPECT_LT(result.seconds, 60.0);
}

// --- U7: map search agrees with the generic search (ADR 0005) ----------------

/// Builds a single-key history from random intervals and linearization
/// points, then optionally corrupts one result. With `unique_values` false,
/// insert values repeat, which exercises the unobserved-insert rule.
std::vector<Event> RandomOverlappingHistory(std::mt19937_64& rng, size_t n,
                                            bool unique_values, bool corrupt) {
  std::uniform_int_distribution<uint64_t> start(0, 40);
  std::uniform_int_distribution<uint64_t> width(0, 30);
  std::uniform_int_distribution<int> op_dist(0, 2);
  std::uniform_int_distribution<uint64_t> small_value(1, 3);
  std::vector<Event> events(n);
  std::vector<std::pair<uint64_t, size_t>> points;
  for (size_t i = 0; i < n; ++i) {
    Event& e = events[i];
    e.op = static_cast<OpType>(op_dist(rng));
    e.thread_id = static_cast<uint32_t>(i);
    e.key = 1;
    e.start_ns = start(rng);
    e.end_ns = e.start_ns + width(rng);
    if (e.op == OpType::kInsert)
      e.arg = unique_values ? i + 1 : small_value(rng);
    std::uniform_int_distribution<uint64_t> lp(e.start_ns, e.end_ns);
    points.emplace_back(lp(rng), i);
  }
  std::sort(points.begin(), points.end());
  std::optional<uint64_t> value;
  for (const auto& [unused, i] : points) {
    Event& e = events[i];
    e.ret_ok = 0;
    e.ret_value = 0;
    if (e.op == OpType::kInsert && !value) {
      e.ret_ok = 1;
      value = e.arg;
    } else if (e.op == OpType::kFind && value) {
      e.ret_ok = 1;
      e.ret_value = *value;
    } else if (e.op == OpType::kErase && value) {
      e.ret_ok = 1;
      value.reset();
    }
  }
  if (corrupt && n > 0) {
    Event& e = events[std::uniform_int_distribution<size_t>(0, n - 1)(rng)];
    if (e.op == OpType::kFind && e.ret_ok == 1 && rng() % 2 == 0) {
      e.ret_value = small_value(rng);
    } else {
      e.ret_ok ^= 1;
      if (e.op == OpType::kFind && e.ret_ok == 1)
        e.ret_value = small_value(rng);
    }
  }
  return events;
}

Verdict CheckWith(const std::vector<Event>& events, Algorithm algorithm) {
  CheckOptions options;
  options.jobs = 1;
  options.algorithm = algorithm;
  return Check(MakeHistory(ObjectKind::kMap, events), options).verdict;
}

TEST(MapSearchTest, AgreesWithGenericSearchOnRandomHistories) {
  std::mt19937_64 rng(2026);
  int fails = 0;
  for (int trial = 0; trial < 20000; ++trial) {
    const size_t n = 1 + rng() % 14;
    const auto events =
        RandomOverlappingHistory(rng, n, trial % 2 == 0, trial % 3 != 0);
    const Verdict generic = CheckWith(events, Algorithm::kGeneric);
    ASSERT_EQ(CheckWith(events, Algorithm::kMap), generic) << "trial " << trial;
    if (generic == Verdict::kFail) ++fails;
  }
  // Both outcomes must be well represented for the comparison to mean much.
  EXPECT_GT(fails, 4000);
  EXPECT_LT(fails, 16000);
}

TEST(MapSearchTest, HandlesHeavyOverlap) {
  // 2,000 operations on one key, all overlapping: hopeless for the generic
  // search, routine for the map search.
  std::mt19937_64 rng(5);
  std::vector<Event> events;
  std::optional<uint64_t> value;
  for (uint64_t i = 0; i < 2000; ++i) {
    // Linearization point i * 10; every interval covers [0, 20000].
    Event e = testing::Op(static_cast<OpType>(rng() % 3), 0, 20000, 1, i + 1,
                          false, 0, static_cast<uint32_t>(i));
    if (e.op == OpType::kInsert && !value) {
      e.ret_ok = 1;
      value = e.arg;
    } else if (e.op == OpType::kFind && value) {
      e.ret_ok = 1;
      e.ret_value = *value;
    } else if (e.op == OpType::kErase && value) {
      e.ret_ok = 1;
      value.reset();
    }
    events.push_back(e);
  }
  EXPECT_EQ(CheckWith(events, Algorithm::kMap), Verdict::kPass);
  // A find of a value no insert stored fails at once (quick reject).
  events.push_back(Find(30000, 30001, 1, true, 999999));
  EXPECT_EQ(CheckWith(events, Algorithm::kMap), Verdict::kFail);
}

TEST(MapSearchTest, StateBudgetProducesTimeout) {
  CheckOptions options;
  options.max_states = 0;
  EXPECT_EQ(
      Check(MakeHistory(ObjectKind::kMap, {Insert(0, 1, 1, 5, true)}), options)
          .verdict,
      Verdict::kTimeout);
}

// --- U6: minimizer -----------------------------------------------------------

/// Appends a valid, sequential insert-find-erase cycle on `key` starting at
/// `*t`, with gaps so that every cycle boundary is a quiescent point.
void AppendValidCycle(std::vector<Event>* events, uint64_t* t, uint64_t key,
                      uint64_t value) {
  events->push_back(Insert(*t, *t + 5, key, value, true));
  events->push_back(Find(*t + 10, *t + 15, key, true, value));
  events->push_back(Erase(*t + 20, *t + 25, key, true));
  events->push_back(Find(*t + 30, *t + 35, key, false));
  *t += 50;
}

bool IsSubset(const std::vector<Event>& small, const std::vector<Event>& big) {
  for (const Event& s : small) {
    bool found = false;
    for (const Event& b : big) {
      if (std::memcmp(&s, &b, sizeof(Event)) == 0) found = true;
    }
    if (!found) return false;
  }
  return true;
}

TEST(MinimizerTest, ReducesToTheConflictingPair) {
  std::vector<Event> events;
  for (uint64_t i = 0; i < 20; ++i) {
    events.push_back(Find(i * 10, i * 10 + 5, 1, false));
  }
  events.push_back(Insert(300, 330, 1, 5, true));
  events.push_back(Insert(310, 340, 1, 6, true));
  for (uint64_t i = 0; i < 10; ++i) {
    events.push_back(Find(400 + i * 50, 420 + i * 50, 1, true, 5));
  }
  ASSERT_EQ(CheckMap(events), Verdict::kFail);

  const std::vector<Event> minimal = Minimize(events, ObjectKind::kMap);
  EXPECT_EQ(CheckMap(minimal), Verdict::kFail);
  EXPECT_TRUE(IsSubset(minimal, events));
  ASSERT_EQ(minimal.size(), 2u);
  EXPECT_EQ(minimal[0].op, OpType::kInsert);
  EXPECT_EQ(minimal[1].op, OpType::kInsert);
}

TEST(MinimizerTest, DoubleInsertInsideLongHistory) {
  std::vector<Event> events;
  uint64_t t = 0;
  for (uint64_t i = 0; i < 30; ++i) AppendValidCycle(&events, &t, 1, i + 1);
  events.push_back(Insert(t, t + 10, 1, 100, true));      // Planted bug:
  events.push_back(Insert(t + 2, t + 12, 1, 101, true));  // both succeed.
  events.push_back(Erase(t + 20, t + 25, 1, true));
  t += 50;
  for (uint64_t i = 0; i < 30; ++i) AppendValidCycle(&events, &t, 1, i + 200);
  ASSERT_EQ(CheckMap(events), Verdict::kFail);

  const std::vector<Event> minimal = Minimize(events, ObjectKind::kMap);
  EXPECT_EQ(CheckMap(minimal), Verdict::kFail);
  EXPECT_TRUE(IsSubset(minimal, events));
  ASSERT_EQ(minimal.size(), 2u);
  EXPECT_EQ(minimal[0].arg, 100u);
  EXPECT_EQ(minimal[1].arg, 101u);
}

TEST(MinimizerTest, DoubleEraseKeepsItsInsert) {
  // The witness must keep the insert: two erases alone would fail for a
  // different reason (nothing to erase), which is exactly the misleading
  // output the old minimizer produced.
  std::vector<Event> events;
  uint64_t t = 0;
  for (uint64_t i = 0; i < 20; ++i) AppendValidCycle(&events, &t, 1, i + 1);
  events.push_back(Insert(t, t + 5, 1, 100, true));
  events.push_back(Erase(t + 10, t + 20, 1, true));  // Planted bug:
  events.push_back(Erase(t + 12, t + 22, 1, true));  // both succeed.
  t += 50;
  for (uint64_t i = 0; i < 20; ++i) AppendValidCycle(&events, &t, 1, i + 200);
  ASSERT_EQ(CheckMap(events), Verdict::kFail);

  const std::vector<Event> minimal = Minimize(events, ObjectKind::kMap);
  EXPECT_EQ(CheckMap(minimal), Verdict::kFail);
  ASSERT_EQ(minimal.size(), 3u);
  EXPECT_EQ(minimal[0].op, OpType::kInsert);
  EXPECT_EQ(minimal[1].op, OpType::kErase);
  EXPECT_EQ(minimal[2].op, OpType::kErase);
}

TEST(MinimizerTest, StaleFindReducesToTheFind) {
  // The key is provably absent before the stale find (the erase completed
  // and nothing was inserted since), so everything before it can go: the
  // witness is the find alone, starting from the empty state.
  std::vector<Event> events;
  uint64_t t = 0;
  for (uint64_t i = 0; i < 20; ++i) AppendValidCycle(&events, &t, 1, i + 1);
  events.push_back(Insert(t, t + 5, 1, 100, true));
  events.push_back(Erase(t + 10, t + 15, 1, true));
  events.push_back(Find(t + 20, t + 25, 1, true, 100));  // Stale read.
  t += 50;
  for (uint64_t i = 0; i < 20; ++i) AppendValidCycle(&events, &t, 1, i + 200);

  const std::vector<Event> minimal = Minimize(events, ObjectKind::kMap);
  EXPECT_EQ(CheckMap(minimal), Verdict::kFail);
  ASSERT_EQ(minimal.size(), 1u);
  EXPECT_EQ(minimal[0].op, OpType::kFind);
  EXPECT_EQ(minimal[0].ret_value, 100u);
}

TEST(MinimizerTest, WitnessesOfRandomFailuresFailAndAreSubsets) {
  std::mt19937_64 rng(31);
  int minimized = 0;
  for (int trial = 0; trial < 300; ++trial) {
    const auto events = RandomOverlappingHistory(rng, 6 + rng() % 30,
                                                 /*unique_values=*/true,
                                                 /*corrupt=*/true);
    if (CheckMap(events) != Verdict::kFail) continue;
    const std::vector<Event> minimal = Minimize(events, ObjectKind::kMap);
    ASSERT_EQ(CheckMap(minimal), Verdict::kFail) << "trial " << trial;
    ASSERT_TRUE(IsSubset(minimal, events)) << "trial " << trial;
    ASSERT_LE(minimal.size(), events.size());
    ++minimized;
  }
  EXPECT_GT(minimized, 100);
}

TEST(MinimizerTest, PassingHistoryIsReturnedUnchanged) {
  std::vector<Event> events;
  uint64_t t = 0;
  AppendValidCycle(&events, &t, 1, 7);
  EXPECT_EQ(Minimize(events, ObjectKind::kMap).size(), events.size());
}

}  // namespace
}  // namespace gpulin
