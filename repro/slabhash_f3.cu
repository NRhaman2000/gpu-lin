// SPDX-License-Identifier: MIT
//
// slabhash_f3.cu - Hardware reproducer for SlabHash issue #27: concurrent
// insertPairUnique calls for the same key, with a delete of another key in
// between, can both succeed and store the key twice.
//
// Scenario from the issue, run in many buckets at once. Each bucket i holds
// one key A_i in its base slab ([A, empty, ...]). Three warps then race on it:
//
//   warp 0: insertPairUnique(B_i)    may see [A, empty] and pick slot 1
//   warp 1: deleteKey(A_i)           frees slot 0
//   warp 2: insertPairUnique(B_i)    may see [empty, empty] and pick slot 0
//
// B_i is absent before the race and nothing deletes it, so in any sequential
// order exactly one of the two inserts can return true. The program counts
// buckets where both returned true, and confirms each one with countKey
// (count(B_i) == 2). Small per-bucket random delays spread the interleavings.
//
// Uses the device-side API that SlabHash documents for kernels
// (GpuSlabHashContext: insertPairUnique, deleteKey, countKey), with the
// context set up through its public initParameters().
//
// Build (SlabHash at eec7135, SlabAlloc at d6550289):
//   nvcc -std=c++17 -arch=sm_75 -I SlabHash/src -I SlabHash/SlabAlloc/src \
//        slabhash_f3.cu -o slabhash_f3
// Run:  ./slabhash_f3 [rounds]     (default 20 rounds of 4096 buckets)

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "slab_hash.cuh"

using Context =
    GpuSlabHashContext<uint32_t, uint32_t, SlabHashTypeT::ConcurrentMap>;

namespace {

constexpr uint32_t kBuckets = 4096;
constexpr uint32_t kWarp = 32;

// Inserts A_i into bucket i. One active lane per warp, one warp per bucket.
__global__ void PreloadKernel(Context ctx, const uint32_t* a_keys) {
  uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t lane = threadIdx.x & 0x1F;
  const uint32_t bucket = tid / kWarp;
  AllocatorContextT alloc(ctx.getAllocatorContext());
  alloc.initAllocator(tid, lane);
  bool active = lane == 0 && bucket < kBuckets;
  const uint32_t key = active ? a_keys[bucket] : 0;
  const uint32_t b = active ? ctx.computeBucket(key) : 0;
  ctx.insertPairUnique(active, lane, key, 1, b, alloc);
}

// Three warps per bucket: insert B, delete A, insert B. Lane 0 of each warp
// does the work; the other lanes take part as the API requires.
__global__ void RaceKernel(Context ctx, const uint32_t* a_keys,
                           const uint32_t* b_keys, const uint32_t* delays,
                           uint8_t* insert_ok) {
  uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t lane = threadIdx.x & 0x1F;
  const uint32_t warp = tid / kWarp;
  const uint32_t bucket = warp / 3;
  const uint32_t role = warp % 3;
  AllocatorContextT alloc(ctx.getAllocatorContext());
  alloc.initAllocator(tid, lane);
  if (bucket >= kBuckets) return;  // Whole warp leaves together.

  if (lane == 0) __nanosleep(delays[warp]);
  __syncwarp();

  bool active = lane == 0;
  if (role == 1) {
    const uint32_t key = a_keys[bucket];
    ctx.deleteKey(active, lane, key, ctx.computeBucket(key));
  } else {
    const uint32_t key = b_keys[bucket];
    const bool ok = ctx.insertPairUnique(active, lane, key, 2 + role,
                                         ctx.computeBucket(key), alloc);
    if (lane == 0) insert_ok[bucket * 2 + role / 2] = ok ? 1 : 0;
  }
}

// count(B_i) for every bucket; each lane of a warp handles one bucket.
__global__ void CountKernel(Context ctx, const uint32_t* b_keys,
                            uint32_t* counts) {
  uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t lane = threadIdx.x & 0x1F;
  if (tid - lane >= kBuckets) return;
  bool active = tid < kBuckets;
  const uint32_t key = active ? b_keys[tid] : 0;
  uint32_t count = 0;
  ctx.countKey(active, lane, key, count, active ? ctx.computeBucket(key) : 0);
  if (tid < kBuckets) counts[tid] = count;
}

void Check(cudaError_t status, const char* what) {
  if (status != cudaSuccess) {
    std::printf("CUDA error in %s: %s\n", what, cudaGetErrorString(status));
    std::exit(1);
  }
}

}  // namespace

int main(int argc, char** argv) {
  const int rounds = argc > 1 ? std::atoi(argv[1]) : 20;

  // Table: kBuckets base slabs, all bits set (every slot EMPTY).
  DynamicAllocatorT allocator;
  int8_t* table = nullptr;
  const size_t bytes = Context::getSlabUnitSize() * kBuckets;
  Check(cudaMalloc(&table, bytes), "cudaMalloc table");
  Context ctx;
  const uint32_t hash_x = 12345, hash_y = 67890;  // Fixed: reproducible.
  ctx.initParameters(kBuckets, hash_x, hash_y, table,
                     allocator.getContextPtr());

  // Two keys per bucket, found with the library's own hash.
  std::vector<uint32_t> a(kBuckets, 0xFFFFFFFFu), b(kBuckets, 0xFFFFFFFFu);
  uint32_t filled = 0;
  for (uint32_t key = 1; filled < 2 * kBuckets; ++key) {
    const uint32_t bucket = ctx.computeBucket(key);
    if (a[bucket] == 0xFFFFFFFFu) {
      a[bucket] = key;
      ++filled;
    } else if (b[bucket] == 0xFFFFFFFFu) {
      b[bucket] = key;
      ++filled;
    }
  }

  uint32_t *d_a, *d_b, *d_delays, *d_counts;
  uint8_t* d_ok;
  const uint32_t race_warps = 3 * kBuckets;
  Check(cudaMalloc(&d_a, kBuckets * 4), "malloc");
  Check(cudaMalloc(&d_b, kBuckets * 4), "malloc");
  Check(cudaMalloc(&d_delays, race_warps * 4), "malloc");
  Check(cudaMalloc(&d_counts, kBuckets * 4), "malloc");
  Check(cudaMalloc(&d_ok, kBuckets * 2), "malloc");
  cudaMemcpy(d_a, a.data(), kBuckets * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(d_b, b.data(), kBuckets * 4, cudaMemcpyHostToDevice);

  std::mt19937 rng(1);
  std::uniform_int_distribution<uint32_t> delay(0, 2000);  // ns
  std::vector<uint32_t> delays(race_warps);
  std::vector<uint8_t> ok(kBuckets * 2);
  std::vector<uint32_t> counts(kBuckets);
  uint64_t trials = 0, both_ok = 0, confirmed = 0, bad_state = 0;

  std::printf("SlabHash #27 race: %u buckets per round, %d rounds\n", kBuckets,
              rounds);
  for (int r = 0; r < rounds; ++r) {
    Check(cudaMemset(table, 0xFF, bytes), "reset table");
    PreloadKernel<<<kBuckets * kWarp / 128, 128>>>(ctx, d_a);
    Check(cudaDeviceSynchronize(), "preload");

    for (auto& d : delays) d = delay(rng);
    cudaMemcpy(d_delays, delays.data(), race_warps * 4, cudaMemcpyHostToDevice);
    RaceKernel<<<race_warps * kWarp / 128, 128>>>(ctx, d_a, d_b, d_delays,
                                                  d_ok);
    Check(cudaDeviceSynchronize(), "race");
    CountKernel<<<(kBuckets + 127) / 128, 128>>>(ctx, d_b, d_counts);
    Check(cudaDeviceSynchronize(), "count");

    cudaMemcpy(ok.data(), d_ok, kBuckets * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(counts.data(), d_counts, kBuckets * 4, cudaMemcpyDeviceToHost);
    uint64_t round_dup = 0;
    for (uint32_t i = 0; i < kBuckets; ++i) {
      const bool dup = ok[2 * i] && ok[2 * i + 1];
      if (dup) ++both_ok;
      if (dup && counts[i] == 2) ++confirmed;
      // Sanity: exactly one insert should win otherwise.
      if (!dup && (ok[2 * i] + ok[2 * i + 1] != 1 || counts[i] != 1)) {
        ++bad_state;
      }
      round_dup += dup;
    }
    trials += kBuckets;
    std::printf("round %2d: %4llu of %u buckets hold key B twice\n", r,
                static_cast<unsigned long long>(round_dup), kBuckets);
  }

  std::printf(
      "total: %llu of %llu races ended with both inserts returning "
      "true (%.3f%%); count(B) == 2 confirmed in %llu\n",
      static_cast<unsigned long long>(both_ok),
      static_cast<unsigned long long>(trials), 100.0 * both_ok / trials,
      static_cast<unsigned long long>(confirmed));
  if (bad_state != 0) {
    std::printf("note: %llu buckets ended in another unexpected state\n",
                static_cast<unsigned long long>(bad_state));
  }
  std::printf(both_ok ? "RESULT: REPRODUCED\n" : "RESULT: not reproduced\n");
  cudaFree(table);
  return both_ok ? 2 : 0;
}
