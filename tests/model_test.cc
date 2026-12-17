// SPDX-License-Identifier: MIT
//
// Unit tests U1 and U2 (docs/TEST_PLAN.md): sequential models.

#include "gpulin/model.h"

#include <gtest/gtest.h>

#include "test_util.h"

namespace gpulin {
namespace {

using testing::Dequeue;
using testing::Enqueue;
using testing::Erase;
using testing::Find;
using testing::Insert;

TEST(RegisterModelTest, InsertIntoAbsentKeySucceeds) {
  RegisterModel m;
  EXPECT_TRUE(m.Apply(Insert(0, 1, 7, 42, true)));
  EXPECT_TRUE(m.Apply(Find(2, 3, 7, true, 42)));
}

TEST(RegisterModelTest, InsertIntoPresentKeyMustFail) {
  RegisterModel m;
  ASSERT_TRUE(m.Apply(Insert(0, 1, 7, 42, true)));
  EXPECT_FALSE(m.Apply(Insert(2, 3, 7, 99, true)));
  EXPECT_TRUE(m.Apply(Insert(2, 3, 7, 99, false)));
  EXPECT_TRUE(m.Apply(Find(4, 5, 7, true, 42))) << "insert must not overwrite";
}

TEST(RegisterModelTest, FindReportsAbsenceAndValue) {
  RegisterModel m;
  EXPECT_TRUE(m.Apply(Find(0, 1, 7, false)));
  EXPECT_FALSE(m.Apply(Find(0, 1, 7, true, 0)));
  ASSERT_TRUE(m.Apply(Insert(2, 3, 7, 42, true)));
  EXPECT_FALSE(m.Apply(Find(4, 5, 7, true, 41)));
  EXPECT_FALSE(m.Apply(Find(4, 5, 7, false)));
}

TEST(RegisterModelTest, EraseRemovesOnlyPresentKey) {
  RegisterModel m;
  EXPECT_FALSE(m.Apply(Erase(0, 1, 7, true)));
  EXPECT_TRUE(m.Apply(Erase(0, 1, 7, false)));
  ASSERT_TRUE(m.Apply(Insert(2, 3, 7, 42, true)));
  EXPECT_FALSE(m.Apply(Erase(4, 5, 7, false)));
  EXPECT_TRUE(m.Apply(Erase(4, 5, 7, true)));
  EXPECT_TRUE(m.Apply(Find(6, 7, 7, false)));
}

TEST(RegisterModelTest, FailedApplyLeavesStateUnchanged) {
  RegisterModel m;
  ASSERT_TRUE(m.Apply(Insert(0, 1, 7, 42, true)));
  const RegisterModel before = m;
  EXPECT_FALSE(m.Apply(Erase(2, 3, 7, false)));
  EXPECT_EQ(m, before);
  EXPECT_EQ(m.Hash(), before.Hash());
}

TEST(RegisterModelTest, RejectsQueueOperations) {
  RegisterModel m;
  EXPECT_FALSE(m.Apply(Enqueue(0, 1, 5)));
}

TEST(QueueModelTest, DequeuesInFifoOrder) {
  QueueModel q;
  ASSERT_TRUE(q.Apply(Enqueue(0, 1, 1)));
  ASSERT_TRUE(q.Apply(Enqueue(2, 3, 2)));
  EXPECT_FALSE(q.Apply(Dequeue(4, 5, true, 2)));
  EXPECT_TRUE(q.Apply(Dequeue(4, 5, true, 1)));
  EXPECT_TRUE(q.Apply(Dequeue(6, 7, true, 2)));
}

TEST(QueueModelTest, DequeueOnEmptyMustReportEmpty) {
  QueueModel q;
  EXPECT_TRUE(q.Apply(Dequeue(0, 1, false)));
  EXPECT_FALSE(q.Apply(Dequeue(0, 1, true, 0)));
  ASSERT_TRUE(q.Apply(Enqueue(2, 3, 9)));
  EXPECT_FALSE(q.Apply(Dequeue(4, 5, false)));
}

TEST(QueueModelTest, FailedEnqueueHasNoEffect) {
  QueueModel q;
  Event full = Enqueue(0, 1, 9);
  full.ret_ok = 0;
  ASSERT_TRUE(q.Apply(full));
  EXPECT_TRUE(q.Apply(Dequeue(2, 3, false)));
}

}  // namespace
}  // namespace gpulin
