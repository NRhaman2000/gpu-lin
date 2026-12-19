// SPDX-License-Identifier: MIT
//
// cuco_map.cuh - Adapter for cuCollections' cuco::static_map
// (https://github.com/NVIDIA/cuCollections).
//
// The map uses per-thread operations (linear probing with a cooperative
// group size of 1), so it runs under the per-thread kernel in workload.cuh.
// Erase support needs an erased-key sentinel, which the adapter reserves.
//
// Operation mapping:
//   Insert -> ref.insert(pair): true only if this call added the key.
//   Find   -> ref.find(key): an iterator to the slot, or end(). The value is
//             read through the iterator, as application code would.
//   Erase  -> ref.erase(key): true only if this call removed the key.
//
// cuco reports errors by throwing; Create() turns them into a cudaError_t.

#ifndef GPULIN_CUDA_ADAPTERS_CUCO_MAP_CUH_
#define GPULIN_CUDA_ADAPTERS_CUCO_MAP_CUH_

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cuco/static_map.cuh>
#include <exception>
#include <utility>

#include "targets/library_targets.h"

namespace gpulin {
namespace cuda {

class CucoMap {
 public:
  static constexpr const char* kName = kCucoTarget;
  static constexpr bool kWarpCooperative = false;

  static constexpr uint32_t kEmptyKey = 0xFFFFFFFFu;
  static constexpr uint32_t kErasedKey = 0xFFFFFFFEu;
  static constexpr uint32_t kEmptyValue = 0xFFFFFFFFu;
  static constexpr uint32_t kMaxKey = kErasedKey - 1;

  using Map = cuco::static_map<
      uint32_t, uint32_t, cuco::extent<std::size_t>,
      ::cuda::thread_scope_device, ::cuda::std::equal_to<uint32_t>,
      cuco::linear_probing<1, cuco::default_hash_function<uint32_t>>>;
  using Ref =
      decltype(std::declval<Map&>().ref(cuco::insert, cuco::find, cuco::erase));

  /// Trivially copyable handle passed to kernels by value.
  class DeviceView {
   public:
    explicit DeviceView(Ref ref) : ref_(ref) {}

    /// Inserts `key` if absent. Returns true if this call inserted it.
    __device__ bool Insert(uint32_t key, uint32_t value) const {
      return ref_.insert(cuco::pair<uint32_t, uint32_t>{key, value});
    }

    /// Looks up `key`; on success stores its value in `*value`.
    __device__ bool Find(uint32_t key, uint32_t* value) const {
      const auto it = ref_.find(key);
      if (it == ref_.end()) return false;
      *value = it->second;
      return true;
    }

    /// Removes `key` if present. Returns true if this call removed it.
    __device__ bool Erase(uint32_t key) const { return ref_.erase(key); }

   private:
    // The erase operator is non-const in cuco; the view itself is a value
    // copy per thread, so mutating it is harmless.
    mutable Ref ref_;
  };

  /// Allocates a map with at least `capacity` slots. Sets `*error` and
  /// returns an empty map on failure.
  static CucoMap Create(size_t capacity, cudaError_t* error) {
    CucoMap map;
    try {
      map.map_ = new Map(capacity, cuco::empty_key<uint32_t>{kEmptyKey},
                         cuco::empty_value<uint32_t>{kEmptyValue},
                         cuco::erased_key<uint32_t>{kErasedKey});
      *error = cudaDeviceSynchronize();
    } catch (const std::exception&) {
      *error = cudaGetLastError();
      if (*error == cudaSuccess) *error = cudaErrorMemoryAllocation;
    }
    if (*error != cudaSuccess) {
      map.Destroy();
      return CucoMap();
    }
    return map;
  }

  DeviceView View() {
    return DeviceView(map_->ref(cuco::insert, cuco::find, cuco::erase));
  }

  void Destroy() {
    delete map_;
    map_ = nullptr;
  }

 private:
  Map* map_ = nullptr;
};

}  // namespace cuda
}  // namespace gpulin

#endif  // GPULIN_CUDA_ADAPTERS_CUCO_MAP_CUH_
