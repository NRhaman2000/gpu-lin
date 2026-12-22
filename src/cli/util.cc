// SPDX-License-Identifier: MIT
//
// util.cc - Helpers shared by the gpulin subcommands.

#include "util.h"

#include <cinttypes>
#include <cstdio>
#include <cstdlib>

#include "gpulin/visualize.h"

namespace gpulin {
namespace cli {

bool ParseUint(const std::string& text, uint64_t* value) {
  if (text.empty() ||
      text.find_first_not_of("0123456789") != std::string::npos) {
    return false;
  }
  *value = std::strtoull(text.c_str(), nullptr, 10);
  return true;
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

const char* VerdictName(Verdict verdict) {
  switch (verdict) {
    case Verdict::kPass:
      return "PASS";
    case Verdict::kFail:
      return "FAIL";
    default:
      return "TIMEOUT";
  }
}

int ExitStatusFor(Verdict verdict) {
  switch (verdict) {
    case Verdict::kPass:
      return kExitPass;
    case Verdict::kFail:
      return kExitFail;
    default:
      return kExitTimeout;
  }
}

void PrintEvents(const std::vector<Event>& events) {
  uint64_t t0 = UINT64_MAX;
  for (const Event& e : events) t0 = e.start_ns < t0 ? e.start_ns : t0;
  for (const Event& e : events) {
    std::printf("    thread %-6u [%7" PRIu64 ", %7" PRIu64 "] ns  %-7s",
                e.thread_id, e.start_ns - t0, e.end_ns - t0, OpName(e.op));
    if (e.op == OpType::kInsert || e.op == OpType::kFind ||
        e.op == OpType::kErase) {
      std::printf(" key %-6" PRIu64, e.key);
    }
    if (e.op == OpType::kInsert || e.op == OpType::kEnqueue) {
      std::printf(" value %-8" PRIu64, e.arg);
    }
    std::printf(" -> %s", e.ret_ok ? "ok" : "no");
    if ((e.op == OpType::kFind || e.op == OpType::kDequeue) && e.ret_ok) {
      std::printf(" (value %" PRIu64 ")", e.ret_value);
    }
    std::printf("\n");
  }
}

bool WriteWitness(const std::string& prefix, const History& history,
                  const std::vector<Event>& witness, const std::string& title,
                  std::string* error) {
  History out;
  out.config = history.config;
  out.events = witness;
  return WriteHistory(prefix + ".bin", out, error) &&
         WriteTimelineHtml(prefix + ".html", witness, title, error);
}

}  // namespace cli
}  // namespace gpulin
