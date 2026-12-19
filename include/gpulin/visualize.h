// SPDX-License-Identifier: MIT
//
// visualize.h - HTML timeline of a history.

#ifndef GPULIN_VISUALIZE_H_
#define GPULIN_VISUALIZE_H_

#include <string>
#include <vector>

#include "gpulin/event.h"

namespace gpulin {

/// Writes a self-contained HTML page (inline SVG, no external resources)
/// showing `events` as a timeline: one row per thread, one bar per operation
/// from start_ns to end_ns, labelled with the call and its result, followed
/// by a table of the events in start order. Intended for minimized witnesses;
/// histories above 5,000 events are rejected. Returns false and sets `error`
/// on failure. See docs/DESIGN.md section 3.10.
bool WriteTimelineHtml(const std::string& path,
                       const std::vector<Event>& events,
                       const std::string& title, std::string* error);

}  // namespace gpulin

#endif  // GPULIN_VISUALIZE_H_
