// SPDX-License-Identifier: MIT
//
// slabhash_f2.cu - Minimal reproducer: SlabHash's ConcurrentMap stores a key
// twice when it is re-inserted after a delete, with no concurrency.
//
// Uses only the library's public host API (GpuSlabHash), one operation per
// kernel launch, so every operation finishes before the next one starts.
//
// Steps, with a single bucket so every key shares one slab chain:
//   1. Insert keys 0..14. They fill the 15 pairs of the bucket's base slab.
//   2. Insert key 15. It goes to a second slab.
//   3. Delete key 0. Its pair in the base slab becomes empty.
//   4. Insert key 15 again. It is already present, so a map with unique keys
//      should leave the table unchanged.
//   5. Count key 15. Expected 1.
//
// Build (SlabHash at eec7135, SlabAlloc at d6550289):
//   nvcc -std=c++17 -arch=sm_75 -I SlabHash/src -I SlabHash/SlabAlloc/src \
//        slabhash_f2.cu -o slabhash_f2

#include <cstdint>
#include <cstdio>
#include <vector>

#include "slab_hash.cuh"

using Map = GpuSlabHash<uint32_t, uint32_t, SlabHashTypeT::ConcurrentMap>;

namespace {

// Device buffers for one key/value pair and one result.
uint32_t* d_key = nullptr;
uint32_t* d_value = nullptr;
uint32_t* d_result = nullptr;

void InsertUnique(Map& map, uint32_t key, uint32_t value) {
  cudaMemcpy(d_key, &key, sizeof(key), cudaMemcpyHostToDevice);
  cudaMemcpy(d_value, &value, sizeof(value), cudaMemcpyHostToDevice);
  map.buildBulkWithUniqueKeys(d_key, d_value, 1);
  cudaDeviceSynchronize();
}

void Delete(Map& map, uint32_t key) {
  cudaMemcpy(d_key, &key, sizeof(key), cudaMemcpyHostToDevice);
  map.deleteIndividual(d_key, 1);
  cudaDeviceSynchronize();
}

uint32_t Count(Map& map, uint32_t key) {
  cudaMemcpy(d_key, &key, sizeof(key), cudaMemcpyHostToDevice);
  map.countIndividual(d_key, d_result, 1);
  uint32_t count = 0;
  cudaMemcpy(&count, d_result, sizeof(count), cudaMemcpyDeviceToHost);
  return count;
}

}  // namespace

int main() {
  cudaMalloc(&d_key, sizeof(uint32_t));
  cudaMalloc(&d_value, sizeof(uint32_t));
  cudaMalloc(&d_result, sizeof(uint32_t));

  DynamicAllocatorT allocator;
  Map map(/*num_buckets=*/1, &allocator, /*device_idx=*/0, /*seed=*/1);

  for (uint32_t k = 0; k < 15; ++k) InsertUnique(map, k, 100 + k);
  std::printf("1. inserted keys 0..14 (base slab full)\n");
  InsertUnique(map, 15, 115);
  std::printf("2. inserted key 15            count(15) = %u\n", Count(map, 15));
  Delete(map, 0);
  std::printf("3. deleted key 0              count(0)  = %u\n", Count(map, 0));
  InsertUnique(map, 15, 999);
  const uint32_t count = Count(map, 15);
  std::printf("4. inserted key 15 again\n");
  std::printf("5. count(15) = %u  (expected 1)\n", count);

  const cudaError_t status = cudaDeviceSynchronize();
  cudaFree(d_key);
  cudaFree(d_value);
  cudaFree(d_result);
  if (status != cudaSuccess) {
    std::printf("CUDA error: %s\n", cudaGetErrorString(status));
    return 1;
  }
  std::printf(count == 1 ? "RESULT: not reproduced\n"
                         : "RESULT: REPRODUCED - key 15 is stored %u times\n",
              count);
  return count == 1 ? 0 : 2;
}
