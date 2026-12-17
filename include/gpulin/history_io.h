// SPDX-License-Identifier: MIT
//
// history_io.h - Reading and writing GPU-Lin history files.

#ifndef GPULIN_HISTORY_IO_H_
#define GPULIN_HISTORY_IO_H_

#include <cstdint>
#include <string>
#include <vector>

#include "gpulin/event.h"

namespace gpulin {

/// Kind of object a history was recorded against.
enum class ObjectKind : uint32_t {
  kMap = 0,
  kQueue = 1,
};

/// Run configuration stored alongside the events.
struct RunConfig {
  uint64_t seed = 1;
  uint64_t threads = 65536;
  uint64_t ops_per_thread = 16;
  uint64_t key_range = 64;
  uint64_t max_delay_ns = 0;
  ObjectKind kind = ObjectKind::kMap;
  std::string target;  ///< Adapter name, at most 31 bytes.
  std::string gpu;     ///< Device name, at most 31 bytes.
};

/// A recorded history.
struct History {
  RunConfig config;
  std::vector<Event> events;
};

/// Format constants. See docs/DESIGN.md section 3.6.
inline constexpr char kHistoryMagic[8] = {'G', 'P', 'U', 'L', 'I', 'N', 0, 1};
inline constexpr uint32_t kHistoryVersion = 1;
inline constexpr size_t kHistoryHeaderSize = 128;

/// Writes `history` to `path`. Returns false and sets `error` on failure.
bool WriteHistory(const std::string& path, const History& history,
                  std::string* error);

/// Reads a history from `path`. Rejects files with an unknown magic, version
/// or event size. Returns false and sets `error` on failure.
bool ReadHistory(const std::string& path, History* history, std::string* error);

/// Writes `history` as a Porcupine-compatible JSON array to `path`.
bool ExportPorcupineJson(const std::string& path, const History& history,
                         std::string* error);

}  // namespace gpulin

#endif  // GPULIN_HISTORY_IO_H_
