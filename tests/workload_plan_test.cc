// SPDX-License-Identifier: MIT
//
// Unit tests for the deterministic workload plan (DESIGN 3.3, TEST_PLAN T5).

#include "gpulin/workload_plan.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <set>

namespace gpulin {
namespace {

TEST(WorkloadPlanTest, DirectDrawMatchesSequentialSplitMix) {
  const uint64_t seed = 12345;
  uint64_t state = seed;
  for (uint64_t n = 0; n < 1000; ++n) {
    state += kSplitMixGamma;
    EXPECT_EQ(SplitMixDraw(seed, n), SplitMixFinalize(state)) << "draw " << n;
  }
}

TEST(WorkloadPlanTest, SameSeedGivesSamePlan) {
  WorkloadParams p;
  p.max_delay_ns = 500;
  for (uint64_t t = 0; t < 64; ++t) {
    for (uint64_t i = 0; i < 16; ++i) {
      const PlannedOp a = PlanOperation(p, t, i);
      const PlannedOp b = PlanOperation(p, t, i);
      EXPECT_EQ(a.op, b.op);
      EXPECT_EQ(a.key, b.key);
      EXPECT_EQ(a.value, b.value);
      EXPECT_EQ(a.delay_ns, b.delay_ns);
    }
  }
}

TEST(WorkloadPlanTest, DifferentSeedsGiveDifferentPlans) {
  WorkloadParams a;
  WorkloadParams b;
  b.seed = a.seed + 1;
  int differences = 0;
  for (uint64_t t = 0; t < 64; ++t) {
    if (PlanOperation(a, t, 0).key != PlanOperation(b, t, 0).key) {
      ++differences;
    }
  }
  EXPECT_GT(differences, 32);
}

TEST(WorkloadPlanTest, ValuesAreUniqueAndKeysInRange) {
  WorkloadParams p;
  p.threads = 256;
  p.ops_per_thread = 32;
  p.key_range = 10;
  std::set<uint32_t> values;
  for (uint64_t t = 0; t < p.threads; ++t) {
    for (uint64_t i = 0; i < p.ops_per_thread; ++i) {
      const PlannedOp op = PlanOperation(p, t, i);
      EXPECT_LT(op.key, p.key_range);
      EXPECT_NE(op.value, 0u);
      EXPECT_TRUE(values.insert(op.value).second);
    }
  }
}

TEST(WorkloadPlanTest, MixAndDelaysFollowParameters) {
  WorkloadParams p;
  p.mix = OpMix{50, 30, 20};
  p.max_delay_ns = 100;
  int counts[3] = {0, 0, 0};
  const int n = 100000;
  for (int i = 0; i < n; ++i) {
    const PlannedOp op = PlanOperation(p, static_cast<uint64_t>(i) % 1000,
                                       static_cast<uint64_t>(i) / 1000);
    ++counts[static_cast<int>(op.op)];
    EXPECT_LE(op.delay_ns, p.max_delay_ns);
  }
  EXPECT_NEAR(counts[0], n * 0.50, n * 0.01);
  EXPECT_NEAR(counts[1], n * 0.30, n * 0.01);
  EXPECT_NEAR(counts[2], n * 0.20, n * 0.01);

  p.max_delay_ns = 0;
  EXPECT_EQ(PlanOperation(p, 3, 4).delay_ns, 0u);
}

}  // namespace
}  // namespace gpulin
