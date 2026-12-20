// SPDX-License-Identifier: MIT
//
// run_main.cc - gpulin_run: runs a GPU map workload, checks every history and
// saves the failing ones.
//
// Usage:
//   gpulin_run --target NAME [--threads N] [--ops N] [--keys N]
//              [--mix I/F/E] [--delay NS] [--seed N] [--runs N]
//              [--fixed-seed] [--out DIR] [--check-seconds S]
//
// Exit status: 0 if every run passed, 2 if any run failed, 1 on error.

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "gpulin/checker.h"
#include "gpulin/event.h"
#include "gpulin/history_io.h"
#include "gpulin/minimize.h"
#include "gpulin/visualize.h"
#include "gpulin/workload_plan.h"
#include "runner.h"

namespace {

using gpulin::CheckResult;
using gpulin::Event;
using gpulin::History;
using gpulin::OpType;
using gpulin::Verdict;
using gpulin::WorkloadParams;

struct Options {
  std::string target;
  WorkloadParams params;
  uint64_t runs = 1;
  bool fixed_seed = false;
  std::string out_dir = "histories";
  uint64_t check_seconds = 300;
};

void PrintUsage() {
  std::fprintf(
      stderr,
      "usage: gpulin_run --target NAME [--threads N] [--ops N] "
      "[--keys N]\n"
      "                  [--mix I/F/E] [--delay NS] [--seed N] "
      "[--runs N]\n"
      "                  [--fixed-seed] [--out DIR] [--check-seconds S]\n"
      "targets:");
  for (const std::string& t : gpulin::cuda::MapTargets()) {
    std::fprintf(stderr, " %s", t.c_str());
  }
  std::fprintf(stderr, "\n");
}

bool ParseUint(const char* text, uint64_t* value) {
  char* end = nullptr;
  const unsigned long long v = std::strtoull(text, &end, 10);
  if (end == text || *end != '\0') return false;
  *value = v;
  return true;
}

bool ParseMix(const char* text, gpulin::OpMix* mix) {
  unsigned i = 0, f = 0, e = 0;
  if (std::sscanf(text, "%u/%u/%u", &i, &f, &e) != 3) return false;
  mix->insert_pct = i;
  mix->find_pct = f;
  mix->erase_pct = e;
  return true;
}

bool ParseArgs(int argc, char** argv, Options* opt) {
  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    if (flag == "--fixed-seed") {
      opt->fixed_seed = true;
      continue;
    }
    if (i + 1 >= argc) return false;
    const char* value = argv[++i];
    bool ok = true;
    if (flag == "--target") {
      opt->target = value;
    } else if (flag == "--threads") {
      ok = ParseUint(value, &opt->params.threads);
    } else if (flag == "--ops") {
      ok = ParseUint(value, &opt->params.ops_per_thread);
    } else if (flag == "--keys") {
      ok = ParseUint(value, &opt->params.key_range);
    } else if (flag == "--delay") {
      ok = ParseUint(value, &opt->params.max_delay_ns);
    } else if (flag == "--seed") {
      ok = ParseUint(value, &opt->params.seed);
    } else if (flag == "--runs") {
      ok = ParseUint(value, &opt->runs);
    } else if (flag == "--mix") {
      ok = ParseMix(value, &opt->params.mix);
    } else if (flag == "--check-seconds") {
      ok = ParseUint(value, &opt->check_seconds);
    } else if (flag == "--out") {
      opt->out_dir = value;
    } else {
      ok = false;
    }
    if (!ok) return false;
  }
  return !opt->target.empty() && opt->runs > 0;
}

/// Counts events that are not exactly what the plan says the thread issued,
/// or whose interval is reversed. A correct recorder yields zero (TEST_PLAN
/// T4); a match with the plan also proves the seed fixed every per-thread
/// operation sequence (T5).
uint64_t CountMalformed(const History& history, const WorkloadParams& params) {
  uint64_t bad = 0;
  for (uint64_t thread = 0; thread < params.threads; ++thread) {
    for (uint64_t i = 0; i < params.ops_per_thread; ++i) {
      const Event& e = history.events[thread * params.ops_per_thread + i];
      const gpulin::PlannedOp p = gpulin::PlanOperation(params, thread, i);
      const bool arg_ok =
          p.op == OpType::kInsert ? e.arg == p.value : e.arg == 0;
      if (e.end_ns < e.start_ns || e.thread_id != thread || e.op != p.op ||
          e.key != p.key || !arg_ok || e.reserved != 0 || e.ret_ok > 1) {
        // Show the first one: whether it is all zeros (never written) or
        // close to the plan narrows down where the recording went wrong.
        if (bad == 0) {
          std::fprintf(
              stderr,
              "first malformed: thread %" PRIu64 " op %" PRIu64
              ": recorded thread %u op %u key %" PRIu64 " arg %" PRIu64
              " [%" PRIu64 ", %" PRIu64 "] ok %u; planned op %u key %" PRIu64
              "\n",
              thread, i, e.thread_id, static_cast<unsigned>(e.op),
              static_cast<uint64_t>(e.key), static_cast<uint64_t>(e.arg),
              static_cast<uint64_t>(e.start_ns),
              static_cast<uint64_t>(e.end_ns), static_cast<unsigned>(e.ret_ok),
              static_cast<unsigned>(p.op), static_cast<uint64_t>(p.key));
        }
        ++bad;
      }
    }
  }
  return bad;
}

/// Check settings for runs: the verdict only needs one failing key, so the
/// check stops at the first one; a wall-clock limit bounds the rest.
gpulin::CheckOptions RunCheckOptions(const Options& opt) {
  gpulin::CheckOptions options;
  options.stop_at_first_failure = true;
  options.max_seconds = static_cast<double>(opt.check_seconds);
  return options;
}

const char* OpName(OpType op) {
  switch (op) {
    case OpType::kInsert:
      return "insert";
    case OpType::kFind:
      return "find";
    case OpType::kErase:
      return "erase";
    case OpType::kEnqueue:
      return "enqueue";
    default:
      return "dequeue";
  }
}

/// Prints events with times relative to the earliest call.
void PrintEvents(const std::vector<Event>& events) {
  uint64_t t0 = UINT64_MAX;
  for (const Event& e : events) t0 = e.start_ns < t0 ? e.start_ns : t0;
  for (const Event& e : events) {
    std::printf("    thread %-6u [%7" PRIu64 ", %7" PRIu64 "] ns  %-6s",
                e.thread_id, e.start_ns - t0, e.end_ns - t0, OpName(e.op));
    if (e.op == OpType::kInsert) std::printf(" value %-8" PRIu64, e.arg);
    std::printf(" -> %s", e.ret_ok ? "ok" : "no");
    if (e.op == OpType::kFind && e.ret_ok) {
      std::printf(" (value %" PRIu64 ")", e.ret_value);
    }
    std::printf("\n");
  }
}

const char* VerdictName(Verdict v) {
  switch (v) {
    case Verdict::kPass:
      return "PASS";
    case Verdict::kFail:
      return "FAIL";
    default:
      return "TIMEOUT";
  }
}

/// Saves a failing history, re-reads it and confirms the verdict offline
/// (TEST_PLAN T5).
bool SaveFailure(const Options& opt, const History& history,
                 const CheckResult& result) {
  std::error_code ec;
  std::filesystem::create_directories(opt.out_dir, ec);
  const std::string stem = opt.out_dir + "/" + opt.target + "-seed" +
                           std::to_string(history.config.seed);
  std::string error;
  if (!gpulin::WriteHistory(stem + ".bin", history, &error)) {
    std::fprintf(stderr, "error: %s\n", error.c_str());
    return false;
  }
  History reread;
  if (!gpulin::ReadHistory(stem + ".bin", &reread, &error)) {
    std::fprintf(stderr, "error: %s\n", error.c_str());
    return false;
  }
  std::printf("  saved %s.bin (re-check: %s)\n", stem.c_str(),
              VerdictName(gpulin::Check(reread, RunCheckOptions(opt)).verdict));

  for (const gpulin::PartitionResult& part : result.failures) {
    if (part.verdict != Verdict::kFail) continue;
    std::printf("  failing key %" PRIu64 ": %zu events\n", part.key.value_or(0),
                part.events.size());
    History witness = history;
    witness.events = gpulin::Minimize(part.events, history.config.kind);
    std::printf("  witness: %zu events (starts with the key absent)\n",
                witness.events.size());
    if (witness.events.size() <= 12) PrintEvents(witness.events);
    if (!gpulin::WriteHistory(stem + "-min.bin", witness, &error) ||
        !gpulin::WriteTimelineHtml(
            stem + "-min.html", witness.events,
            opt.target + " seed " + std::to_string(history.config.seed) +
                ": failing key " + std::to_string(part.key.value_or(0)),
            &error)) {
      std::fprintf(stderr, "error: %s\n", error.c_str());
      return false;
    }
    std::printf("  saved %s-min.bin and %s-min.html\n", stem.c_str(),
                stem.c_str());
    break;  // One witness per run is enough to triage.
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  Options opt;
  if (!ParseArgs(argc, argv, &opt)) {
    PrintUsage();
    return 1;
  }

  uint64_t failures = 0;
  uint64_t timeouts = 0;
  for (uint64_t run = 0; run < opt.runs; ++run) {
    WorkloadParams params = opt.params;
    if (!opt.fixed_seed) params.seed += run;

    History history;
    std::string error;
    if (!gpulin::cuda::RunMapWorkload(opt.target, params, &history, &error)) {
      std::fprintf(stderr, "error: %s\n", error.c_str());
      return 1;
    }
    const uint64_t malformed = CountMalformed(history, params);
    const CheckResult result = gpulin::Check(history, RunCheckOptions(opt));
    std::printf("run %3" PRIu64 "  seed %-6" PRIu64
                " events %-8zu "
                "malformed %-3" PRIu64 " keys %-5zu %-7s %.2fs\n",
                run, params.seed, history.events.size(), malformed,
                result.partitions, VerdictName(result.verdict), result.seconds);
    if (malformed != 0) {
      std::fprintf(stderr, "error: %" PRIu64 " malformed events\n", malformed);
      return 1;
    }
    if (result.verdict == Verdict::kTimeout) ++timeouts;
    if (result.verdict == Verdict::kFail) {
      ++failures;
      if (!SaveFailure(opt, history, result)) return 1;
    }
  }

  std::printf(
      "summary: target %s, %" PRIu64 " runs, %" PRIu64
      " FAIL (%.0f%%), %" PRIu64 " TIMEOUT\n",
      opt.target.c_str(), opt.runs, failures,
      100.0 * static_cast<double>(failures) / static_cast<double>(opt.runs),
      timeouts);
  return failures != 0 ? 2 : 0;
}
