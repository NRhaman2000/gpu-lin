// SPDX-License-Identifier: MIT
//
// cli.cc - Command dispatch and usage text of the gpulin tool.

#include "cli.h"

#include <cstdio>
#include <string>
#include <vector>

#include "util.h"

#ifndef GPULIN_VERSION
#define GPULIN_VERSION "unknown"
#endif

namespace gpulin {
namespace cli {
namespace {

constexpr char kUsage[] =
    "usage: gpulin <command> [options]\n"
    "\n"
    "commands:\n"
    "  run     --target NAME [--threads N] [--ops N] [--keys N] [--mix I/F/E]\n"
    "          [--delay NS] [--seed N] [--runs N] [--fixed-seed] [--out DIR]\n"
    "          [--check-seconds S]\n"
    "          Run a GPU workload, check every history and save failures.\n"
    "          `gpulin run` alone lists the targets. CUDA builds only.\n"
    "  check   HISTORY.bin [--jobs N] [--seconds S] [--first]\n"
    "          [--witness PREFIX]\n"
    "          Check a saved history and print a minimal failing example.\n"
    "  view    HISTORY.bin --html OUT.html [--key K]\n"
    "          Write the timeline of a history or of one key.\n"
    "  export  HISTORY.bin --json OUT.json\n"
    "          Write the history as JSON for the Porcupine checker.\n"
    "\n"
    "exit status: 0 PASS, 1 error, 2 FAIL, 3 TIMEOUT without FAIL\n";

#ifndef GPULIN_HAVE_CUDA
int RunUnavailable() {
  std::fprintf(stderr,
               "error: `run` needs a build with CUDA "
               "(cmake -DGPULIN_ENABLE_CUDA=ON on a machine with nvcc)\n");
  return kExitError;
}
#endif

}  // namespace

int Main(const std::vector<std::string>& args) {
  if (args.empty()) {
    std::fputs(kUsage, stderr);
    return kExitError;
  }
  const std::string& command = args[0];
  const std::vector<std::string> rest(args.begin() + 1, args.end());
  if (command == "check") return CheckCommand(rest);
  if (command == "view") return ViewCommand(rest);
  if (command == "export") return ExportCommand(rest);
  if (command == "run") {
#ifdef GPULIN_HAVE_CUDA
    return RunCommand(rest);
#else
    return RunUnavailable();
#endif
  }
  if (command == "help" || command == "--help" || command == "-h") {
    std::fputs(kUsage, stdout);
    return kExitPass;
  }
  if (command == "--version") {
    std::printf("gpulin %s\n", GPULIN_VERSION);
    return kExitPass;
  }
  std::fprintf(stderr, "error: unknown command '%s'\n\n%s", command.c_str(),
               kUsage);
  return kExitError;
}

}  // namespace cli
}  // namespace gpulin
