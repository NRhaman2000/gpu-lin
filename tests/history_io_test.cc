// SPDX-License-Identifier: MIT
//
// Unit test U5 (docs/TEST_PLAN.md): history file I/O.

#include "gpulin/history_io.h"

#include <gtest/gtest.h>

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>

#include "test_util.h"

namespace gpulin {
namespace {

class HistoryIoTest : public ::testing::Test {
 protected:
  void SetUp() override {
    path_ =
        (std::filesystem::temp_directory_path() /
         ("gpulin_io_test_" +
          std::to_string(::testing::UnitTest::GetInstance()->random_seed()) +
          ".bin"))
            .string();
  }
  void TearDown() override { std::remove(path_.c_str()); }

  History Sample() const {
    History h = testing::MakeHistory(ObjectKind::kMap,
                                     {testing::Insert(100, 200, 3, 42, true),
                                      testing::Find(150, 250, 3, true, 42)});
    h.events[1].thread_id = 7;
    h.config.seed = 1234;
    h.config.threads = 2;
    h.config.ops_per_thread = 1;
    h.config.key_range = 8;
    h.config.max_delay_ns = 50;
    h.config.target = "toy";
    h.config.gpu = "Tesla T4";
    return h;
  }

  void Corrupt(size_t offset, const void* bytes, size_t size) {
    std::fstream f(path_, std::ios::in | std::ios::out | std::ios::binary);
    f.seekp(static_cast<std::streamoff>(offset));
    f.write(static_cast<const char*>(bytes),
            static_cast<std::streamsize>(size));
  }

  std::string path_;
};

TEST_F(HistoryIoTest, RoundTripPreservesEverything) {
  const History original = Sample();
  std::string error;
  ASSERT_TRUE(WriteHistory(path_, original, &error)) << error;

  History loaded;
  ASSERT_TRUE(ReadHistory(path_, &loaded, &error)) << error;
  EXPECT_EQ(loaded.config.seed, 1234u);
  EXPECT_EQ(loaded.config.threads, 2u);
  EXPECT_EQ(loaded.config.key_range, 8u);
  EXPECT_EQ(loaded.config.max_delay_ns, 50u);
  EXPECT_EQ(loaded.config.kind, ObjectKind::kMap);
  EXPECT_EQ(loaded.config.target, "toy");
  EXPECT_EQ(loaded.config.gpu, "Tesla T4");
  ASSERT_EQ(loaded.events.size(), original.events.size());
  EXPECT_EQ(std::memcmp(loaded.events.data(), original.events.data(),
                        original.events.size() * sizeof(Event)),
            0);
  EXPECT_EQ(std::filesystem::file_size(path_),
            kHistoryHeaderSize + 2 * sizeof(Event));
}

TEST_F(HistoryIoTest, LongNamesAreTruncated) {
  History h = Sample();
  h.config.gpu = std::string(100, 'x');
  std::string error;
  ASSERT_TRUE(WriteHistory(path_, h, &error)) << error;
  History loaded;
  ASSERT_TRUE(ReadHistory(path_, &loaded, &error)) << error;
  EXPECT_EQ(loaded.config.gpu, std::string(27, 'x'));
}

TEST_F(HistoryIoTest, RejectsBadMagic) {
  std::string error;
  ASSERT_TRUE(WriteHistory(path_, Sample(), &error));
  Corrupt(0, "NOTGPULN", 8);
  History loaded;
  EXPECT_FALSE(ReadHistory(path_, &loaded, &error));
  EXPECT_NE(error.find("not a GPU-Lin history"), std::string::npos) << error;
}

TEST_F(HistoryIoTest, RejectsWrongEventSize) {
  std::string error;
  ASSERT_TRUE(WriteHistory(path_, Sample(), &error));
  const uint32_t bad = 40;
  Corrupt(12, &bad, sizeof(bad));
  History loaded;
  EXPECT_FALSE(ReadHistory(path_, &loaded, &error));
  EXPECT_NE(error.find("event size"), std::string::npos) << error;
}

TEST_F(HistoryIoTest, RejectsTruncatedEvents) {
  std::string error;
  ASSERT_TRUE(WriteHistory(path_, Sample(), &error));
  std::filesystem::resize_file(path_, kHistoryHeaderSize + sizeof(Event) + 10);
  History loaded;
  EXPECT_FALSE(ReadHistory(path_, &loaded, &error));
  EXPECT_NE(error.find("truncated events"), std::string::npos) << error;
}

TEST_F(HistoryIoTest, RejectsMissingFile) {
  History loaded;
  std::string error;
  EXPECT_FALSE(ReadHistory(path_ + ".missing", &loaded, &error));
  EXPECT_FALSE(error.empty());
}

TEST_F(HistoryIoTest, ExportsPorcupineJson) {
  std::string error;
  ASSERT_TRUE(ExportPorcupineJson(path_, Sample(), &error)) << error;
  std::ifstream in(path_);
  const std::string json((std::istreambuf_iterator<char>(in)),
                         std::istreambuf_iterator<char>());
  EXPECT_NE(json.find("\"ClientId\": 7"), std::string::npos);
  EXPECT_NE(json.find("\"op\": \"find\""), std::string::npos);
  EXPECT_NE(json.find("\"Call\": 100"), std::string::npos);
  EXPECT_NE(json.find("\"Return\": 250"), std::string::npos);
}

}  // namespace
}  // namespace gpulin
