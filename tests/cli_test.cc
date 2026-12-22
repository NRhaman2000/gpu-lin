// SPDX-License-Identifier: MIT
//
// Unit tests for the gpulin command-line tool (DESIGN 3.11). The commands run
// in-process through gpulin::cli::Main on small history files.

#include "cli.h"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "gpulin/history_io.h"
#include "test_util.h"
#include "util.h"

namespace gpulin {
namespace {

using cli::kExitError;
using cli::kExitFail;
using cli::kExitPass;
using testing::Find;
using testing::Insert;
using testing::MakeHistory;

std::string TempPath(const std::string& name) {
  return (std::filesystem::temp_directory_path() / name).string();
}

std::string ReadFile(const std::string& path) {
  std::ifstream in(path);
  std::stringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

/// Writes `history` to a temporary file and returns its path.
std::string Save(const std::string& name, const History& history) {
  const std::string path = TempPath(name);
  std::string error;
  EXPECT_TRUE(WriteHistory(path, history, &error)) << error;
  return path;
}

/// Key 1 is linearizable. Key 2 is not: a find that starts after an insert
/// returned does not see the value. Key 3 adds noise that the minimizer must
/// drop.
History MixedHistory() {
  return MakeHistory(ObjectKind::kMap,
                     {Insert(0, 10, 1, 7, true), Find(20, 30, 1, true, 7),
                      Insert(0, 10, 2, 5, true), Find(20, 30, 2, false),
                      Insert(5, 15, 3, 9, true), Find(40, 50, 3, true, 9)});
}

TEST(CliTest, NoArgumentsOrUnknownCommandIsAnError) {
  EXPECT_EQ(cli::Main({}), kExitError);
  EXPECT_EQ(cli::Main({"frobnicate"}), kExitError);
  EXPECT_EQ(cli::Main({"help"}), kExitPass);
}

TEST(CliTest, CheckPassesALinearizableHistory) {
  const std::string path =
      Save("gpulin_cli_pass.bin",
           MakeHistory(ObjectKind::kMap,
                       {Insert(0, 10, 1, 7, true), Find(20, 30, 1, true, 7)}));
  EXPECT_EQ(cli::Main({"check", path}), kExitPass);
}

TEST(CliTest, CheckFailsAndSavesAMinimalWitness) {
  const std::string path = Save("gpulin_cli_fail.bin", MixedHistory());
  const std::string prefix = TempPath("gpulin_cli_witness");
  EXPECT_EQ(cli::Main({"check", path, "--jobs", "2", "--witness", prefix}),
            kExitFail);

  History witness;
  std::string error;
  ASSERT_TRUE(ReadHistory(prefix + ".bin", &witness, &error)) << error;
  ASSERT_EQ(witness.events.size(), 2u);  // The insert and the find of key 2.
  for (const Event& e : witness.events) EXPECT_EQ(e.key, 2u);
  EXPECT_NE(ReadFile(prefix + ".html").find("<svg"), std::string::npos);
}

TEST(CliTest, CheckRejectsBadInput) {
  EXPECT_EQ(cli::Main({"check"}), kExitError);
  EXPECT_EQ(cli::Main({"check", TempPath("gpulin_cli_missing.bin")}),
            kExitError);
  const std::string path = Save("gpulin_cli_flags.bin", MixedHistory());
  EXPECT_EQ(cli::Main({"check", path, "--jobs", "two"}), kExitError);
  EXPECT_EQ(cli::Main({"check", path, "--colour", "red"}), kExitError);
  EXPECT_EQ(cli::Main({"check", path, "--jobs"}), kExitError);
}

TEST(CliTest, ViewWritesOneKeyOrTheWholeHistory) {
  const std::string path = Save("gpulin_cli_view.bin", MixedHistory());
  const std::string all = TempPath("gpulin_cli_view_all.html");
  const std::string one = TempPath("gpulin_cli_view_key.html");
  ASSERT_EQ(cli::Main({"view", path, "--html", all}), kExitPass);
  ASSERT_EQ(cli::Main({"view", path, "--html", one, "--key", "2"}), kExitPass);
  EXPECT_GT(ReadFile(all).size(), ReadFile(one).size());
  EXPECT_EQ(cli::Main({"view", path, "--html", one, "--key", "99"}),
            kExitError);
  EXPECT_EQ(cli::Main({"view", path}), kExitError);
}

TEST(CliTest, ExportWritesPorcupineJson) {
  const std::string path = Save("gpulin_cli_export.bin", MixedHistory());
  const std::string json = TempPath("gpulin_cli_export.json");
  ASSERT_EQ(cli::Main({"export", path, "--json", json}), kExitPass);
  EXPECT_EQ(ReadFile(json).rfind("[", 0), 0u);
  EXPECT_EQ(cli::Main({"export", path}), kExitError);
}

#ifndef GPULIN_HAVE_CUDA
TEST(CliTest, RunNeedsACudaBuild) {
  EXPECT_EQ(cli::Main({"run", "--target", "toy"}), kExitError);
}
#endif

}  // namespace
}  // namespace gpulin
