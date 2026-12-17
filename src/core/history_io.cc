// SPDX-License-Identifier: MIT
//
// history_io.cc - Binary and JSON serialization of histories.
//
// The binary format is defined in docs/DESIGN.md section 3.6. Integers are
// stored little-endian; this implementation requires a little-endian host.

#include "gpulin/history_io.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace gpulin {
namespace {

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "gpulin history I/O requires a little-endian host"
#endif

constexpr size_t kOffVersion = 8;
constexpr size_t kOffEventSize = 12;
constexpr size_t kOffNumEvents = 16;
constexpr size_t kOffKind = 24;
constexpr size_t kOffConfig = 32;  // Five uint64_t fields.
constexpr size_t kOffTarget = 72;
constexpr size_t kOffGpu = 100;
constexpr size_t kNameSize = 28;

static_assert(kOffGpu + kNameSize == kHistoryHeaderSize,
              "Header fields must fill exactly kHistoryHeaderSize bytes");

template <typename T>
void Put(unsigned char* header, size_t offset, T value) {
  std::memcpy(header + offset, &value, sizeof(T));
}

template <typename T>
T Get(const unsigned char* header, size_t offset) {
  T value;
  std::memcpy(&value, header + offset, sizeof(T));
  return value;
}

void PutName(unsigned char* header, size_t offset, const std::string& name) {
  std::memcpy(header + offset, name.data(),
              name.size() < kNameSize ? name.size() : kNameSize - 1);
}

std::string GetName(const unsigned char* header, size_t offset) {
  const char* begin = reinterpret_cast<const char*>(header + offset);
  return std::string(begin, strnlen(begin, kNameSize));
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
    case OpType::kDequeue:
      return "dequeue";
  }
  return "unknown";
}

bool Fail(std::string* error, const std::string& message) {
  if (error != nullptr) *error = message;
  return false;
}

}  // namespace

bool WriteHistory(const std::string& path, const History& history,
                  std::string* error) {
  unsigned char header[kHistoryHeaderSize] = {};
  std::memcpy(header, kHistoryMagic, sizeof(kHistoryMagic));
  Put<uint32_t>(header, kOffVersion, kHistoryVersion);
  Put<uint32_t>(header, kOffEventSize, sizeof(Event));
  Put<uint64_t>(header, kOffNumEvents, history.events.size());
  Put<uint32_t>(header, kOffKind, static_cast<uint32_t>(history.config.kind));
  const RunConfig& c = history.config;
  const uint64_t config[5] = {c.seed, c.threads, c.ops_per_thread, c.key_range,
                              c.max_delay_ns};
  std::memcpy(header + kOffConfig, config, sizeof(config));
  PutName(header, kOffTarget, c.target);
  PutName(header, kOffGpu, c.gpu);

  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) return Fail(error, "cannot open " + path + " for writing");
  out.write(reinterpret_cast<const char*>(header), sizeof(header));
  out.write(
      reinterpret_cast<const char*>(history.events.data()),
      static_cast<std::streamsize>(history.events.size() * sizeof(Event)));
  if (!out) return Fail(error, "write failed: " + path);
  return true;
}

bool ReadHistory(const std::string& path, History* history,
                 std::string* error) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return Fail(error, "cannot open " + path);

  unsigned char header[kHistoryHeaderSize];
  if (!in.read(reinterpret_cast<char*>(header), sizeof(header))) {
    return Fail(error, path + ": truncated header");
  }
  if (std::memcmp(header, kHistoryMagic, sizeof(kHistoryMagic)) != 0) {
    return Fail(error, path + ": not a GPU-Lin history file");
  }
  const uint32_t version = Get<uint32_t>(header, kOffVersion);
  if (version != kHistoryVersion) {
    return Fail(error,
                path + ": unsupported version " + std::to_string(version));
  }
  const uint32_t event_size = Get<uint32_t>(header, kOffEventSize);
  if (event_size != sizeof(Event)) {
    return Fail(error, path + ": event size " + std::to_string(event_size) +
                           ", expected " + std::to_string(sizeof(Event)));
  }
  const uint32_t kind = Get<uint32_t>(header, kOffKind);
  if (kind > static_cast<uint32_t>(ObjectKind::kQueue)) {
    return Fail(error, path + ": unknown object kind " + std::to_string(kind));
  }

  History result;
  RunConfig& c = result.config;
  uint64_t config[5];
  std::memcpy(config, header + kOffConfig, sizeof(config));
  c.seed = config[0];
  c.threads = config[1];
  c.ops_per_thread = config[2];
  c.key_range = config[3];
  c.max_delay_ns = config[4];
  c.kind = static_cast<ObjectKind>(kind);
  c.target = GetName(header, kOffTarget);
  c.gpu = GetName(header, kOffGpu);

  const uint64_t num_events = Get<uint64_t>(header, kOffNumEvents);
  result.events.resize(num_events);
  if (!in.read(reinterpret_cast<char*>(result.events.data()),
               static_cast<std::streamsize>(num_events * sizeof(Event)))) {
    return Fail(error, path + ": truncated events (expected " +
                           std::to_string(num_events) + ")");
  }

  *history = std::move(result);
  return true;
}

bool ExportPorcupineJson(const std::string& path, const History& history,
                         std::string* error) {
  std::FILE* out = std::fopen(path.c_str(), "w");
  if (out == nullptr)
    return Fail(error, "cannot open " + path + " for writing");

  std::fputs("[\n", out);
  for (size_t i = 0; i < history.events.size(); ++i) {
    const Event& e = history.events[i];
    std::fprintf(out,
                 "  {\"ClientId\": %u, \"Input\": {\"op\": \"%s\", \"key\": "
                 "%llu, \"value\": %llu}, \"Call\": %llu, \"Output\": {\"ok\": "
                 "%s, \"value\": %llu}, \"Return\": %llu}%s\n",
                 e.thread_id, OpName(e.op),
                 static_cast<unsigned long long>(e.key),
                 static_cast<unsigned long long>(e.arg),
                 static_cast<unsigned long long>(e.start_ns),
                 e.ret_ok ? "true" : "false",
                 static_cast<unsigned long long>(e.ret_value),
                 static_cast<unsigned long long>(e.end_ns),
                 i + 1 < history.events.size() ? "," : "");
  }
  std::fputs("]\n", out);
  const bool ok = std::ferror(out) == 0;
  std::fclose(out);
  return ok ? true : Fail(error, "write failed: " + path);
}

}  // namespace gpulin
