// SPDX-License-Identifier: MIT
//
// slabhash_map.cuh - Adapter for SlabHash's concurrent map
// (https://github.com/owensgroup/SlabHash, Ashkiani et al., IPDPS 2018).
//
// SlabHash is warp-cooperative: insert, search and delete are warp-wide
// functions that every lane of the warp must call together. The adapter
// therefore exposes the Worker interface used by MapWarpWorkloadKernel
// (warp_workload.cuh).
//
// Operation mapping:
//   Insert -> insertPairUnique: true only if this call added the key.
//   Find   -> searchKey: true and the value, or SEARCH_NOT_FOUND.
//   Erase  -> deleteKey: true only if this call removed the key.
//
// The adapter builds the device context itself instead of using the
// library's GpuSlabHash host class, because that class keeps its context
// private and exits the process on CUDA errors. The table layout, hash
// function and allocator are exactly the library's.

#ifndef GPULIN_CUDA_ADAPTERS_SLABHASH_MAP_CUH_
#define GPULIN_CUDA_ADAPTERS_SLABHASH_MAP_CUH_

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <random>

// Only the pieces the adapter uses: types, the map context and the three
// warp-wide operations. The umbrella header slab_hash.cuh also pulls in the
// library's bulk host kernels, which this tool does not need.
// clang-format off
#include "slab_hash_global.cuh"
#include "slab_hash_helper_methods.cuh"
#include "concurrent_map/cmap_class.cuh"
#include "concurrent_map/warp/delete.cuh"
#include "concurrent_map/warp/insert.cuh"
#include "concurrent_map/warp/search.cuh"
// clang-format on
#include "targets/library_targets.h"

namespace gpulin {
namespace cuda {

class SlabHashMap {
 public:
  using Context =
      GpuSlabHashContext<uint32_t, uint32_t, SlabHashTypeT::ConcurrentMap>;

  static constexpr const char* kName = kSlabHashTarget;
  static constexpr bool kWarpCooperative = true;
  // EMPTY_KEY (0xFFFFFFFF) marks free slots; the key below it is kept free
  // as well so no key can be mistaken for a sentinel.
  static constexpr uint32_t kMaxKey = EMPTY_KEY - 2;
  // Keys per bucket. A base slab holds 15 pairs, so 24 keys per bucket
  // makes most buckets grow a second slab while the map is busy. Chained
  // slabs and the slab allocator are the parts of SlabHash most likely to
  // misbehave, so the adapter makes sure every run exercises them.
  static constexpr size_t kKeysPerBucket = 24;

  /// Per-thread handle used by the round-based kernel. Holds the warp's
  /// allocator state, which must live for the whole kernel.
  ///
  /// The library context is used through a pointer to device memory and is
  /// never copied on the device: its copy constructor calls the allocator
  /// context's host-only assignment operator.
  class Worker {
   public:
    __device__ explicit Worker(Context* context)
        : context_(context), allocator_(context->getAllocatorContext()) {
      uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
      lane_ = threadIdx.x & 0x1Fu;
      allocator_.initAllocator(tid, lane_);
    }

    /// Warp-wide. Inserts `key` for active lanes if it is absent.
    __device__ bool Insert(bool active, uint32_t key, uint32_t value) {
      bool pending = active;
      const uint32_t bucket = active ? context_->computeBucket(key) : 0;
      return context_->insertPairUnique(pending, lane_, key, value, bucket,
                                        allocator_);
    }

    /// Warp-wide. Looks up `key` for active lanes.
    __device__ bool Find(bool active, uint32_t key, uint32_t* value) {
      bool pending = active;
      const uint32_t bucket = active ? context_->computeBucket(key) : 0;
      uint32_t result = SEARCH_NOT_FOUND;
      context_->searchKey(pending, lane_, key, result, bucket);
      if (result == SEARCH_NOT_FOUND) return false;
      *value = result;
      return true;
    }

    /// Warp-wide. Removes `key` for active lanes.
    __device__ bool Erase(bool active, uint32_t key) {
      bool pending = active;
      const uint32_t bucket = active ? context_->computeBucket(key) : 0;
      return context_->deleteKey(pending, lane_, key, bucket);
    }

   private:
    Context* context_;
    AllocatorContextT allocator_;
    uint32_t lane_ = 0;
  };

  /// Trivially copyable handle passed to kernels by value.
  class DeviceView {
   public:
    explicit DeviceView(Context* context) : context_(context) {}

    __device__ Worker MakeWorker() const { return Worker(context_); }

   private:
    Context* context_;  // Device memory, filled by Create()
  };

  /// Allocates a table sized for `capacity / 4` keys (the runner passes four
  /// slots per key). Sets `*error` and returns an empty map on failure.
  static SlabHashMap Create(size_t capacity, cudaError_t* error) {
    SlabHashMap map;
    const size_t keys = capacity / 4 > 0 ? capacity / 4 : 1;
    map.num_buckets_ =
        static_cast<uint32_t>((keys + kKeysPerBucket - 1) / kKeysPerBucket);
    // The allocator reserves its memory pool in its constructor.
    map.allocator_ = new DynamicAllocatorT();
    const size_t bytes = Context::getSlabUnitSize() * map.num_buckets_;
    *error = cudaMalloc(&map.table_, bytes);
    if (*error != cudaSuccess) {
      map.Destroy();
      return SlabHashMap();
    }
    // All bits set: every slot EMPTY_KEY and every next pointer empty.
    *error = cudaMemset(map.table_, 0xFF, bytes);
    if (*error != cudaSuccess) {
      map.Destroy();
      return SlabHashMap();
    }
    // Same hash construction as GpuSlabHash, with a fixed seed so runs are
    // reproducible.
    std::mt19937 rng(1);
    uint32_t hash_x = rng() % Context::PRIME_DIVISOR_;
    if (hash_x < 1) hash_x = 1;
    const uint32_t hash_y = rng() % Context::PRIME_DIVISOR_;
    Context context;
    context.initParameters(map.num_buckets_, hash_x, hash_y, map.table_,
                           map.allocator_->getContextPtr());
    // The context is plain data; the library itself passes it to kernels by
    // value. One bitwise copy in device memory serves every thread.
    *error = cudaMalloc(&map.device_context_, sizeof(Context));
    if (*error == cudaSuccess) {
      *error = cudaMemcpy(map.device_context_, &context, sizeof(Context),
                          cudaMemcpyHostToDevice);
    }
    if (*error != cudaSuccess) {
      map.Destroy();
      return SlabHashMap();
    }
    return map;
  }

  DeviceView View() { return DeviceView(device_context_); }

  void Destroy() {
    if (device_context_ != nullptr) cudaFree(device_context_);
    device_context_ = nullptr;
    if (table_ != nullptr) cudaFree(table_);
    table_ = nullptr;
    delete allocator_;
    allocator_ = nullptr;
  }

 private:
  Context* device_context_ = nullptr;
  DynamicAllocatorT* allocator_ = nullptr;
  int8_t* table_ = nullptr;
  uint32_t num_buckets_ = 0;
};

}  // namespace cuda
}  // namespace gpulin

#endif  // GPULIN_CUDA_ADAPTERS_SLABHASH_MAP_CUH_
