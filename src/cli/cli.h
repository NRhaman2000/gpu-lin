// SPDX-License-Identifier: MIT
//
// cli.h - Entry points of the gpulin command-line tool (docs/DESIGN.md
// section 3.11).
//
// The commands live in a library rather than in main() so that the unit tests
// can run them in-process.

#ifndef GPULIN_CLI_CLI_H_
#define GPULIN_CLI_CLI_H_

#include <string>
#include <vector>

namespace gpulin {
namespace cli {

/// Runs the tool. `args` are the command-line arguments without the program
/// name, for example {"check", "run.bin"}. Returns the exit status
/// (util.h, ExitStatus).
int Main(const std::vector<std::string>& args);

/// `gpulin check HISTORY.bin [--jobs N] [--seconds S] [--first]
///  [--witness PREFIX]`: checks a saved history and prints the verdict, the
/// failing keys and a minimal witness for the first failing key.
int CheckCommand(const std::vector<std::string>& args);

/// `gpulin view HISTORY.bin --html OUT.html [--key K]`: writes the timeline
/// of a history, or of one key of a map history.
int ViewCommand(const std::vector<std::string>& args);

/// `gpulin export HISTORY.bin --json OUT.json`: writes the history in the
/// JSON format read by the Porcupine reference checker.
int ExportCommand(const std::vector<std::string>& args);

/// `gpulin run --target NAME ...`: runs GPU workloads and checks every
/// history. Present only in CUDA builds (GPULIN_HAVE_CUDA).
int RunCommand(const std::vector<std::string>& args);

}  // namespace cli
}  // namespace gpulin

#endif  // GPULIN_CLI_CLI_H_
