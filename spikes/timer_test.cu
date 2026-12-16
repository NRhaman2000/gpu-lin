// SPDX-License-Identifier: MIT
//
// timer_test.cu - Characterizes the NVIDIA %globaltimer register for use as
// the GPU-Lin history clock.
//
// GPU-Lin orders operations by comparing GPU-side timestamps. This spike
// validates the two properties that ordering depends on:
//
//   1. Resolution and monotonicity. Each thread brackets an atomic operation
//      with two timer reads. Reports the effective tick, the fraction of
//      operations shorter than one tick, and any end-before-start samples.
//
//   2. Cross-SM consistency. Writer/reader block pairs synchronize through a
//      global-memory flag. Since the reader observes the flag only after the
//      writer raises it, a globally consistent clock must satisfy
//      reader_time >= writer_time for every pair.
//
// Build: nvcc -O2 -arch=sm_<cc> timer_test.cu -o timer_test
// Run:   ./timer_test
// Exit:  0 if all checks pass, 2 if any check fails, 1 on CUDA error.
//
// Requires compute capability 7.0 or newer (__nanosleep).

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(call)                                          \
  do {                                                            \
    const cudaError_t err_ = (call);                              \
    if (err_ != cudaSuccess) {                                    \
      std::fprintf(stderr, "CUDA error: %s (%s:%d)\n",            \
                   cudaGetErrorString(err_), __FILE__, __LINE__); \
      std::exit(1);                                               \
    }                                                             \
  } while (0)

namespace {

constexpr int kThreadsPerBlock = 256;
constexpr int kBlocksPerSm = 4;
constexpr int kOpsPerThread = 8;
constexpr int kMaxPairs = 64;  // Kept small so all pair blocks are co-resident.

/// Returns the device-wide %globaltimer value in nanoseconds.
///
/// The asm is volatile with a memory clobber so the compiler cannot elide the
/// read or reorder surrounding memory operations across it.
__device__ __forceinline__ uint64_t GlobalTimerNs() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) : : "memory");
  return t;
}

/// Returns the ID of the SM executing the calling thread.
__device__ __forceinline__ unsigned SmId() {
  unsigned id;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(id));
  return id;
}

/// Records [start, end] timestamps around `ops_per_thread` atomic increments.
///
/// Each thread writes only to its own slots (tid * ops_per_thread + i), so the
/// recording path uses no atomics and does not perturb the measured timing.
__global__ void TickKernel(unsigned long long* counter, uint64_t* starts,
                           uint64_t* ends, int ops_per_thread) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  for (int i = 0; i < ops_per_thread; ++i) {
    const uint64_t t0 = GlobalTimerNs();
    atomicAdd(counter, 1ULL);
    __threadfence();  // Effect is device-visible before the end timestamp.
    const uint64_t t1 = GlobalTimerNs();
    const size_t slot = static_cast<size_t>(tid) * ops_per_thread + i;
    starts[slot] = t0;
    ends[slot] = t1;
  }
}

/// Cross-SM causality check. Launch with 2 * num_pairs blocks of 1 thread.
///
/// Even blocks are writers and odd blocks are readers. The reader spin-waits
/// on the writer's flag, which is only safe because every block in the grid
/// is co-resident (see kMaxPairs).
__global__ void CrossSmKernel(int* flags, uint64_t* writer_ts,
                              uint64_t* reader_ts, unsigned* sm_ids) {
  const int pair = blockIdx.x / 2;
  const bool is_writer = (blockIdx.x % 2) == 0;

  if (is_writer) {
    __nanosleep(1000 + 37 * (pair % 50));  // Let the reader start waiting.
    writer_ts[pair] = GlobalTimerNs();
    __threadfence();  // Timestamp precedes the flag.
    atomicExch(&flags[pair], 1);
    sm_ids[2 * pair] = SmId();
  } else {
    while (atomicAdd(&flags[pair], 0) == 0) {
    }
    __threadfence();
    reader_ts[pair] = GlobalTimerNs();
    sm_ids[2 * pair + 1] = SmId();
  }
}

template <typename T>
std::vector<T> CopyToHost(const T* device_ptr, size_t count) {
  std::vector<T> host(count);
  CUDA_CHECK(cudaMemcpy(host.data(), device_ptr, count * sizeof(T),
                        cudaMemcpyDeviceToHost));
  return host;
}

/// Runs the resolution test. Returns true if all sanity checks pass.
bool RunTickTest(const cudaDeviceProp& prop) {
  const int blocks = prop.multiProcessorCount * kBlocksPerSm;
  const size_t n =
      static_cast<size_t>(blocks) * kThreadsPerBlock * kOpsPerThread;

  unsigned long long* d_counter = nullptr;
  uint64_t* d_starts = nullptr;
  uint64_t* d_ends = nullptr;
  CUDA_CHECK(cudaMalloc(&d_counter, sizeof(*d_counter)));
  CUDA_CHECK(cudaMemset(d_counter, 0, sizeof(*d_counter)));
  CUDA_CHECK(cudaMalloc(&d_starts, n * sizeof(uint64_t)));
  CUDA_CHECK(cudaMalloc(&d_ends, n * sizeof(uint64_t)));

  TickKernel<<<blocks, kThreadsPerBlock>>>(d_counter, d_starts, d_ends,
                                           kOpsPerThread);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  const std::vector<uint64_t> starts = CopyToHost(d_starts, n);
  const std::vector<uint64_t> ends = CopyToHost(d_ends, n);
  const unsigned long long counter = CopyToHost(d_counter, 1).front();
  CUDA_CHECK(cudaFree(d_counter));
  CUDA_CHECK(cudaFree(d_starts));
  CUDA_CHECK(cudaFree(d_ends));

  size_t backwards = 0;
  size_t zero_length = 0;
  std::vector<uint64_t> durations;
  durations.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    if (ends[i] < starts[i]) ++backwards;
    if (ends[i] == starts[i]) ++zero_length;
    durations.push_back(ends[i] >= starts[i] ? ends[i] - starts[i] : 0);
  }
  std::sort(durations.begin(), durations.end());

  // Effective tick: median gap between adjacent distinct timer values.
  std::vector<uint64_t> values(starts);
  values.insert(values.end(), ends.begin(), ends.end());
  std::sort(values.begin(), values.end());
  values.erase(std::unique(values.begin(), values.end()), values.end());
  std::vector<uint64_t> gaps;
  for (size_t i = 1; i < values.size(); ++i) {
    gaps.push_back(values[i] - values[i - 1]);
  }
  std::sort(gaps.begin(), gaps.end());

  const bool counter_ok = counter == n;
  std::printf("TEST 1: resolution and monotonicity\n");
  std::printf("  operations recorded        : %zu\n", n);
  std::printf("  atomic counter             : %llu (%s)\n", counter,
              counter_ok ? "OK" : "MISMATCH");
  std::printf("  end before start           : %zu (%s)\n", backwards,
              backwards == 0 ? "OK" : "PROBLEM");
  std::printf("  zero-length operations     : %zu (%.1f%%)\n", zero_length,
              100.0 * static_cast<double>(zero_length) / n);
  std::printf("  distinct timer values      : %zu\n", values.size());
  if (!gaps.empty()) {
    std::printf("  min gap between values     : %llu ns\n",
                static_cast<unsigned long long>(gaps.front()));
    std::printf("  median gap (effective tick): %llu ns\n",
                static_cast<unsigned long long>(gaps[gaps.size() / 2]));
  }
  std::printf("  median op duration         : %llu ns\n",
              static_cast<unsigned long long>(durations[n / 2]));
  std::printf("  p99 op duration            : %llu ns\n\n",
              static_cast<unsigned long long>(durations[n * 99 / 100]));

  return counter_ok && backwards == 0;
}

/// Runs the cross-SM consistency test. Returns true if no pair violates
/// causality.
bool RunCrossSmTest(const cudaDeviceProp& prop) {
  const int pairs = std::min(kMaxPairs, prop.multiProcessorCount * 2);

  int* d_flags = nullptr;
  uint64_t* d_writer = nullptr;
  uint64_t* d_reader = nullptr;
  unsigned* d_sm = nullptr;
  CUDA_CHECK(cudaMalloc(&d_flags, pairs * sizeof(int)));
  CUDA_CHECK(cudaMemset(d_flags, 0, pairs * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_writer, pairs * sizeof(uint64_t)));
  CUDA_CHECK(cudaMalloc(&d_reader, pairs * sizeof(uint64_t)));
  CUDA_CHECK(cudaMalloc(&d_sm, 2 * pairs * sizeof(unsigned)));

  CrossSmKernel<<<2 * pairs, 1>>>(d_flags, d_writer, d_reader, d_sm);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  const std::vector<uint64_t> writer = CopyToHost(d_writer, pairs);
  const std::vector<uint64_t> reader = CopyToHost(d_reader, pairs);
  const std::vector<unsigned> sm = CopyToHost(d_sm, 2 * pairs);
  CUDA_CHECK(cudaFree(d_flags));
  CUDA_CHECK(cudaFree(d_writer));
  CUDA_CHECK(cudaFree(d_reader));
  CUDA_CHECK(cudaFree(d_sm));

  int violations = 0;
  int cross_sm_pairs = 0;
  for (int p = 0; p < pairs; ++p) {
    if (reader[p] < writer[p]) ++violations;
    if (sm[2 * p] != sm[2 * p + 1]) ++cross_sm_pairs;
  }

  std::printf("TEST 2: cross-SM consistency\n");
  std::printf("  writer/reader pairs        : %d\n", pairs);
  std::printf("  pairs on different SMs     : %d\n", cross_sm_pairs);
  std::printf("  reader time < writer time  : %d (%s)\n\n", violations,
              violations == 0 ? "OK" : "PROBLEM");

  return violations == 0;
}

}  // namespace

int main() {
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::printf("GPU: %s (compute capability %d.%d, %d SMs)\n\n", prop.name,
              prop.major, prop.minor, prop.multiProcessorCount);
  if (prop.major < 7) {
    std::fprintf(stderr, "Requires compute capability 7.0 or newer.\n");
    return 1;
  }

  const bool tick_ok = RunTickTest(prop);
  const bool cross_sm_ok = RunCrossSmTest(prop);

  std::printf("RESULT: %s\n", tick_ok && cross_sm_ok ? "PASS" : "FAIL");
  return tick_ok && cross_sm_ok ? 0 : 2;
}
