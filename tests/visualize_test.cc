// SPDX-License-Identifier: MIT
//
// Unit tests for the HTML timeline (DESIGN 3.10).

#include "gpulin/visualize.h"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "test_util.h"

namespace gpulin {
namespace {

using testing::Find;
using testing::Insert;

std::string ReadFile(const std::string& path) {
  std::ifstream in(path);
  std::stringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

std::string TempPath(const std::string& name) {
  return (std::filesystem::temp_directory_path() / name).string();
}

TEST(VisualizeTest, WritesBarsLabelsAndTable) {
  const std::string path = TempPath("gpulin_timeline_test.html");
  std::string error;
  ASSERT_TRUE(WriteTimelineHtml(
      path, {Insert(100, 200, 3, 17, true), Find(150, 300, 3, true, 17)},
      "toy-p1 <seed 1>", &error))
      << error;
  const std::string html = ReadFile(path);
  EXPECT_NE(html.find("<svg"), std::string::npos);
  EXPECT_NE(html.find("insert(k=3, v=17) -&gt; ok"), std::string::npos);
  EXPECT_NE(html.find("find(k=3) -&gt; 17"), std::string::npos);
  EXPECT_NE(html.find("toy-p1 &lt;seed 1&gt;"), std::string::npos);  // Escaped.
  EXPECT_EQ(html.find("<seed"), std::string::npos);
  EXPECT_NE(html.find("<table>"), std::string::npos);
  std::filesystem::remove(path);
}

TEST(VisualizeTest, RejectsHugeHistories) {
  std::vector<Event> events(5001, Insert(0, 1, 1, 1, true));
  std::string error;
  EXPECT_FALSE(
      WriteTimelineHtml(TempPath("gpulin_huge.html"), events, "x", &error));
  EXPECT_FALSE(error.empty());
}

TEST(VisualizeTest, ReportsUnwritablePath) {
  std::string error;
  EXPECT_FALSE(WriteTimelineHtml("/nonexistent-dir/x.html",
                                 {Insert(0, 1, 1, 1, true)}, "x", &error));
  EXPECT_FALSE(error.empty());
}

}  // namespace
}  // namespace gpulin
