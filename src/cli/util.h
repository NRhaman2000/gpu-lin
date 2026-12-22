// SPDX-License-Identifier: MIT
//
// util.h - Helpers shared by the gpulin subcommands: argument parsing, and
// printing and saving of verdicts, events and witnesses.

#ifndef GPULIN_CLI_UTIL_H_
#define GPULIN_CLI_UTIL_H_

#include <cstdint>
#include <string>
#include <vector>

#include "gpulin/checker.h"
#include "gpulin/event.h"
#include "gpulin/history_io.h"

namespace gpulin {
namespace cli {

/// Exit status of every subcommand (docs/DESIGN.md section 3.11).
enum ExitStatus : int {
  kExitPass = 0,     ///< Every checked history is linearizable.
  kExitError = 1,    ///< Bad arguments, unreadable file or GPU error.
  kExitFail = 2,     ///< At least one history is not linearizable.
  kExitTimeout = 3,  ///< No failure, but some key was left undecided.
};

/// Parses a decimal unsigned integer. Returns false if `text` is empty or has
/// any character that is not a digit.
bool ParseUint(const std::string& text, uint64_t* value);

/// Returns "insert", "find", "erase", "enqueue" or "dequeue".
const char* OpName(OpType op);

/// Returns "PASS", "FAIL" or "TIMEOUT".
const char* VerdictName(Verdict verdict);

/// Maps a verdict to the exit status of a command.
int ExitStatusFor(Verdict verdict);

/// Prints one line per event, with times relative to the earliest call.
void PrintEvents(const std::vector<Event>& events);

/// Writes a witness as `prefix`.bin (a history file with the configuration of
/// `history`) and `prefix`.html (its timeline). Returns false and sets `error`
/// on failure.
bool WriteWitness(const std::string& prefix, const History& history,
                  const std::vector<Event>& witness, const std::string& title,
                  std::string* error);

}  // namespace cli
}  // namespace gpulin

#endif  // GPULIN_CLI_UTIL_H_
