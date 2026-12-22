// SPDX-License-Identifier: MIT
//
// offline_commands.cc - The commands that work on saved history files:
// check, view and export. They need no GPU and build everywhere.

#include <cinttypes>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include "cli.h"
#include "gpulin/checker.h"
#include "gpulin/history_io.h"
#include "gpulin/minimize.h"
#include "gpulin/visualize.h"
#include "util.h"

namespace gpulin {
namespace cli {
namespace {

/// Largest history the HTML timeline accepts (src/core/visualize.cc).
constexpr size_t kTimelineLimit = 5000;

/// Failing keys listed by `check` before it summarizes the rest.
constexpr size_t kMaxListedFailures = 10;

/// Witnesses up to this size are printed in full.
constexpr size_t kMaxPrintedWitness = 20;

/// Arguments shared by the commands: one history path and flags that each
/// take a value, except those listed in `switches`.
struct ParsedArgs {
  std::string path;
  std::vector<std::pair<std::string, std::string>> flags;
  std::vector<std::string> switches;
};

/// Splits `args` into the single positional path, flags with values and
/// switches without. `known_switches` names the flags that take no value.
/// Prints a message and returns false on a malformed command line.
bool SplitArgs(const std::vector<std::string>& args,
               const std::vector<std::string>& known_switches,
               ParsedArgs* out) {
  for (size_t i = 0; i < args.size(); ++i) {
    const std::string& arg = args[i];
    if (arg.rfind("--", 0) != 0) {
      if (!out->path.empty()) {
        std::fprintf(stderr, "error: unexpected argument '%s'\n", arg.c_str());
        return false;
      }
      out->path = arg;
      continue;
    }
    bool is_switch = false;
    for (const std::string& s : known_switches) is_switch |= (s == arg);
    if (is_switch) {
      out->switches.push_back(arg);
      continue;
    }
    if (i + 1 >= args.size()) {
      std::fprintf(stderr, "error: %s needs a value\n", arg.c_str());
      return false;
    }
    out->flags.emplace_back(arg, args[++i]);
  }
  if (out->path.empty()) {
    std::fprintf(stderr, "error: missing HISTORY.bin (see gpulin help)\n");
    return false;
  }
  return true;
}

bool Load(const std::string& path, History* history) {
  std::string error;
  if (!ReadHistory(path, history, &error)) {
    std::fprintf(stderr, "error: %s\n", error.c_str());
    return false;
  }
  return true;
}

std::string Describe(const History& history) {
  const RunConfig& c = history.config;
  const std::string target = c.target.empty() ? "unknown target" : c.target;
  const std::string gpu = c.gpu.empty() ? "unknown GPU" : c.gpu;
  return target + " on " + gpu + ", seed " + std::to_string(c.seed) + ", " +
         std::to_string(history.events.size()) + " events";
}

std::string PartitionName(const PartitionResult& part) {
  return part.key ? "key " + std::to_string(*part.key) : "queue";
}

int BadFlag(const std::string& flag) {
  std::fprintf(stderr, "error: unknown or invalid option %s\n", flag.c_str());
  return kExitError;
}

}  // namespace

int CheckCommand(const std::vector<std::string>& args) {
  ParsedArgs parsed;
  if (!SplitArgs(args, {"--first"}, &parsed)) return kExitError;
  CheckOptions options;
  std::string witness_prefix;
  for (const auto& [flag, value] : parsed.flags) {
    uint64_t n = 0;
    if (flag == "--jobs" && ParseUint(value, &n)) {
      options.jobs = static_cast<unsigned>(n);
    } else if (flag == "--seconds" && ParseUint(value, &n)) {
      options.max_seconds = static_cast<double>(n);
    } else if (flag == "--witness") {
      witness_prefix = value;
    } else {
      return BadFlag(flag);
    }
  }
  options.stop_at_first_failure = !parsed.switches.empty();

  History history;
  if (!Load(parsed.path, &history)) return kExitError;
  std::printf("history: %s\n", parsed.path.c_str());
  std::printf("  %s\n", Describe(history).c_str());

  const CheckResult result = Check(history, options);
  size_t failing = 0;
  size_t timed_out = 0;
  for (const PartitionResult& part : result.failures) {
    (part.verdict == Verdict::kFail ? failing : timed_out)++;
  }
  std::printf("result: %s (%zu partitions, %zu failing, %zu timed out",
              VerdictName(result.verdict), result.partitions, failing,
              timed_out);
  if (result.unchecked != 0) std::printf(", %zu unchecked", result.unchecked);
  std::printf(", %.2fs)\n", result.seconds);

  for (size_t i = 0; i < result.failures.size() && i < kMaxListedFailures;
       ++i) {
    const PartitionResult& part = result.failures[i];
    std::printf("  %s: %s, %zu events\n", PartitionName(part).c_str(),
                VerdictName(part.verdict), part.events.size());
  }
  if (result.failures.size() > kMaxListedFailures) {
    std::printf("  ... and %zu more\n",
                result.failures.size() - kMaxListedFailures);
  }

  // A witness for the first failing partition: the smallest sub-history that
  // still fails, which is what a person needs to understand the bug.
  for (const PartitionResult& part : result.failures) {
    if (part.verdict != Verdict::kFail) continue;
    const std::vector<Event> witness =
        Minimize(part.events, history.config.kind);
    std::printf("witness for %s: %zu events\n", PartitionName(part).c_str(),
                witness.size());
    if (witness.size() <= kMaxPrintedWitness) PrintEvents(witness);
    if (!witness_prefix.empty()) {
      std::string error;
      const std::string title =
          Describe(history) + ": witness for " + PartitionName(part);
      if (!WriteWitness(witness_prefix, history, witness, title, &error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return kExitError;
      }
      std::printf("saved %s.bin and %s.html\n", witness_prefix.c_str(),
                  witness_prefix.c_str());
    }
    break;
  }
  return ExitStatusFor(result.verdict);
}

int ViewCommand(const std::vector<std::string>& args) {
  ParsedArgs parsed;
  if (!SplitArgs(args, {}, &parsed)) return kExitError;
  std::string html_path;
  bool has_key = false;
  uint64_t key = 0;
  for (const auto& [flag, value] : parsed.flags) {
    if (flag == "--html") {
      html_path = value;
    } else if (flag == "--key" && ParseUint(value, &key)) {
      has_key = true;
    } else {
      return BadFlag(flag);
    }
  }
  if (html_path.empty()) {
    std::fprintf(stderr, "error: view needs --html OUT.html\n");
    return kExitError;
  }

  History history;
  if (!Load(parsed.path, &history)) return kExitError;
  std::vector<Event> events;
  if (has_key) {
    if (history.config.kind != ObjectKind::kMap) {
      std::fprintf(stderr, "error: --key applies to map histories only\n");
      return kExitError;
    }
    for (const Event& e : history.events) {
      if (e.key == key) events.push_back(e);
    }
    if (events.empty()) {
      std::fprintf(stderr, "error: no events for key %" PRIu64 "\n", key);
      return kExitError;
    }
  } else {
    events = history.events;
  }
  if (events.size() > kTimelineLimit) {
    std::fprintf(stderr,
                 "error: %zu events; the timeline shows at most %zu. Pick one "
                 "key with --key K, or view a witness from gpulin check "
                 "--witness PREFIX\n",
                 events.size(), kTimelineLimit);
    return kExitError;
  }

  std::string title = Describe(history);
  if (has_key) title += ", key " + std::to_string(key);
  std::string error;
  if (!WriteTimelineHtml(html_path, events, title, &error)) {
    std::fprintf(stderr, "error: %s\n", error.c_str());
    return kExitError;
  }
  std::printf("wrote %s (%zu events)\n", html_path.c_str(), events.size());
  return kExitPass;
}

int ExportCommand(const std::vector<std::string>& args) {
  ParsedArgs parsed;
  if (!SplitArgs(args, {}, &parsed)) return kExitError;
  std::string json_path;
  for (const auto& [flag, value] : parsed.flags) {
    if (flag != "--json") return BadFlag(flag);
    json_path = value;
  }
  if (json_path.empty()) {
    std::fprintf(stderr, "error: export needs --json OUT.json\n");
    return kExitError;
  }
  History history;
  if (!Load(parsed.path, &history)) return kExitError;
  std::string error;
  if (!ExportPorcupineJson(json_path, history, &error)) {
    std::fprintf(stderr, "error: %s\n", error.c_str());
    return kExitError;
  }
  std::printf("wrote %s (%zu events)\n", json_path.c_str(),
              history.events.size());
  return kExitPass;
}

}  // namespace cli
}  // namespace gpulin
