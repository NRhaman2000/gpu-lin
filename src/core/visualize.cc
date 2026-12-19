// SPDX-License-Identifier: MIT
//
// visualize.cc - HTML timeline of a history.

#include "gpulin/visualize.h"

#include <algorithm>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace gpulin {
namespace {

constexpr size_t kMaxEvents = 5000;
constexpr int kLeft = 90;        // Width of the thread-label column.
constexpr int kPlotWidth = 900;  // Width of the time axis.
constexpr int kRowHeight = 34;
constexpr int kTop = 30;

/// Escapes text for HTML element content and attribute values.
std::string Escape(const std::string& s) {
  std::string out;
  for (const char c : s) {
    switch (c) {
      case '&':
        out += "&amp;";
        break;
      case '<':
        out += "&lt;";
        break;
      case '>':
        out += "&gt;";
        break;
      case '"':
        out += "&quot;";
        break;
      default:
        out += c;
    }
  }
  return out;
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

const char* OpColor(OpType op) {
  switch (op) {
    case OpType::kInsert:
    case OpType::kEnqueue:
      return "#2e7d32";
    case OpType::kFind:
      return "#1565c0";
    default:
      return "#c62828";
  }
}

/// "insert(k=3, v=17) -> ok", "find(k=3) -> 17", "erase(k=3) -> no".
std::string Label(const Event& e) {
  char buf[160];
  const bool has_arg = e.op == OpType::kInsert || e.op == OpType::kEnqueue;
  const bool shows_value =
      (e.op == OpType::kFind || e.op == OpType::kDequeue) && e.ret_ok;
  char result[48];
  if (shows_value) {
    std::snprintf(result, sizeof(result), "%" PRIu64, e.ret_value);
  } else {
    std::snprintf(result, sizeof(result), "%s", e.ret_ok ? "ok" : "no");
  }
  if (has_arg) {
    std::snprintf(buf, sizeof(buf), "%s(k=%" PRIu64 ", v=%" PRIu64 ") -> %s",
                  OpName(e.op), e.key, e.arg, result);
  } else {
    std::snprintf(buf, sizeof(buf), "%s(k=%" PRIu64 ") -> %s", OpName(e.op),
                  e.key, result);
  }
  return buf;
}

}  // namespace

bool WriteTimelineHtml(const std::string& path,
                       const std::vector<Event>& events,
                       const std::string& title, std::string* error) {
  if (events.size() > kMaxEvents) {
    *error = "timeline limited to " + std::to_string(kMaxEvents) + " events";
    return false;
  }
  std::vector<Event> sorted = events;
  std::sort(sorted.begin(), sorted.end(), [](const Event& a, const Event& b) {
    return a.start_ns < b.start_ns;
  });

  uint64_t t0 = UINT64_MAX;
  uint64_t t1 = 0;
  std::map<uint32_t, int> row_of_thread;
  for (const Event& e : sorted) {
    t0 = std::min(t0, e.start_ns);
    t1 = std::max(t1, e.end_ns);
    row_of_thread.emplace(e.thread_id, 0);
  }
  int next_row = 0;
  for (auto& [thread, row] : row_of_thread) row = next_row++;
  const double span = t1 > t0 ? static_cast<double>(t1 - t0) : 1.0;
  auto x = [&](uint64_t t) {
    return kLeft + static_cast<double>(t - t0) / span * kPlotWidth;
  };

  FILE* f = std::fopen(path.c_str(), "w");
  if (f == nullptr) {
    *error = "cannot open " + path;
    return false;
  }
  const int height = kTop + next_row * kRowHeight + 30;
  std::fprintf(f,
               "<!DOCTYPE html>\n<html><head><meta charset=\"utf-8\">"
               "<title>%s</title>\n<style>body{font-family:system-ui,sans-"
               "serif;margin:24px;color:#222;background:#fff}table{border-"
               "collapse:collapse;"
               "font-size:13px}td,th{border:1px solid #ccc;padding:3px 8px;"
               "text-align:left}text{font-size:11px}</style></head><body>\n"
               "<h2>%s</h2>\n<p>%zu operations over %" PRIu64
               " ns. Each bar runs from the call to the return. Times are "
               "relative to the first call. The object starts empty (map key "
               "absent).</p>\n",
               Escape(title).c_str(), Escape(title).c_str(), sorted.size(),
               t1 - t0);

  std::fprintf(f, "<svg width=\"%d\" height=\"%d\">\n",
               kLeft + kPlotWidth + 260, height);
  for (const auto& [thread, row] : row_of_thread) {
    std::fprintf(f, "<text x=\"4\" y=\"%d\">thread %u</text>\n",
                 kTop + row * kRowHeight + 16, thread);
  }
  for (const Event& e : sorted) {
    const int y = kTop + row_of_thread[e.thread_id] * kRowHeight;
    const double x0 = x(e.start_ns);
    const double w = std::max(2.0, x(e.end_ns) - x0);
    const std::string label = Escape(Label(e));
    std::fprintf(f,
                 "<rect x=\"%.1f\" y=\"%d\" width=\"%.1f\" height=\"12\" "
                 "fill=\"%s\" opacity=\"0.8\"><title>%s [%" PRIu64 ", %" PRIu64
                 "] ns</title></rect>\n"
                 "<text x=\"%.1f\" y=\"%d\">%s</text>\n",
                 x0, y + 4, w, OpColor(e.op), label.c_str(), e.start_ns - t0,
                 e.end_ns - t0, x0, y + 28, label.c_str());
  }
  std::fprintf(f,
               "</svg>\n<table><tr><th>#</th><th>Thread</th><th>Start "
               "(ns)</th><th>End (ns)</th><th>Operation</th></tr>\n");
  for (size_t i = 0; i < sorted.size(); ++i) {
    const Event& e = sorted[i];
    std::fprintf(f,
                 "<tr><td>%zu</td><td>%u</td><td>%" PRIu64 "</td><td>%" PRIu64
                 "</td><td>%s</td></tr>\n",
                 i + 1, e.thread_id, e.start_ns - t0, e.end_ns - t0,
                 Escape(Label(e)).c_str());
  }
  std::fprintf(f, "</table>\n</body></html>\n");
  if (std::fclose(f) != 0) {
    *error = "error writing " + path;
    return false;
  }
  return true;
}

}  // namespace gpulin
