// SPDX-License-Identifier: MIT
//
// stdgpu_map.cuh - Adapter for stdgpu's stdgpu::unordered_map
// (https://github.com/stotko/stdgpu).
//
// stdgpu's device operations are called per thread (the library keeps the
// warp converged internally), so the map runs under the per-thread kernel
// in workload.cuh.
//
// Operation mapping:
//   Insert -> insert({key, value}).second: true only if this call added it.
//   Find   -> find(key): an iterator to the entry, or end(). The value is
//             read through the iterator, as application code would.
//   Erase  -> erase(key) == 1: true only if this call removed the key.
//
// stdgpu's insert also returns false when the table or its overflow list is
// full. The runner sizes the table at four slots per key, far below that
// limit, and the history checker would flag such a refusal as a violation.

#ifndef GPULIN_CUDA_ADAPTERS_STDGPU_MAP_CUH_
#define GPULIN_CUDA_ADAPTERS_STDGPU_MAP_CUH_

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdgpu/unordered_map.cuh>

#include "targets/library_targets.h"

namespace gpulin {
namespace cuda {

class StdgpuMap {
 public:
  static constexpr const char* kName = kStdgpuTarget;
  static constexpr bool kWarpCooperative = false;
  // stdgpu reserves no key values.
  static constexpr uint32_t kMaxKey = 0xFFFFFFFFu;

  using Map = stdgpu::unordered_map<uint32_t, uint32_t>;

  /// Trivially copyable handle passed to kernels by value. stdgpu device
  /// objects are themselves shallow handles meant to be passed this way.
  class DeviceView {
   public:
    explicit DeviceView(Map map) : map_(map) {}

    /// Inserts `key` if absent. Returns true if this call inserted it.
    __device__ bool Insert(uint32_t key, uint32_t value) const {
      return map_.insert(Map::value_type(key, value)).second;
    }

    /// Looks up `key`; on success stores its value in `*value`.
    __device__ bool Find(uint32_t key, uint32_t* value) const {
      const auto it = map_.find(key);
      if (it == map_.end()) return false;
      *value = it->second;
      return true;
    }

    /// Removes `key` if present. Returns true if this call removed it.
    __device__ bool Erase(uint32_t key) const { return map_.erase(key) == 1; }

   private:
    // insert and erase are non-const members of a shallow handle.
    mutable Map map_;
  };

  /// Allocates a map with `capacity` entries. Sets `*error` and returns an
  /// empty map on failure.
  static StdgpuMap Create(size_t capacity, cudaError_t* error) {
    StdgpuMap map;
    map.map_ = Map::createDeviceObject(static_cast<stdgpu::index_t>(capacity));
    map.created_ = true;
    *error = cudaDeviceSynchronize();
    if (*error == cudaSuccess && map.map_.max_size() <= 0) {
      *error = cudaErrorMemoryAllocation;
    }
    if (*error != cudaSuccess) {
      map.Destroy();
      return StdgpuMap();
    }
    return map;
  }

  DeviceView View() { return DeviceView(map_); }

  void Destroy() {
    if (created_) Map::destroyDeviceObject(map_);
    created_ = false;
  }

 private:
  Map map_;
  bool created_ = false;
};

}  // namespace cuda
}  // namespace gpulin

#endif  // GPULIN_CUDA_ADAPTERS_STDGPU_MAP_CUH_
