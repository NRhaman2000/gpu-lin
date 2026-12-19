// SPDX-License-Identifier: MIT
//
// run_adapter.cuh - Shared host code that runs one workload launch against
// an adapter: validation, allocation, launch, copy-back and history config.
// Included by runner.cu and by each library target's translation unit.

#ifndef GPULIN_CUDA_RUN_ADAPTER_CUH_
#define GPULIN_CUDA_RUN_ADAPTER_CUH_

#include <cuda_runtime.h>

#include <cstdint>
#include <string>

#include "gpulin/history_io.h"
#include "gpulin/workload_plan.h"
#include "warp_workload.cuh"
#include "workload.cuh"

namespace gpulin {
namespace cuda {

/// Threads per block. A multiple of the warp size, so every warp is whole.
constexpr unsigned kBlockSize = 256;
static_assert(kBlockSize % kWarpSize == 0, "blocks must hold whole warps");

/// Returns "<what>: <CUDA error string>".
inline std::string CudaMessage(const char* what, cudaError_t status) {
  return std::string(what) + ": " + cudaGetErrorString(status);
}

/// Checks the parameters against the limits of the workload and of a
/// target whose largest usable key is `max_key`.
inline bool ValidateParams(const WorkloadParams& p, uint64_t max_key,
                           std::string* error) {
  if (p.threads == 0 || p.ops_per_thread == 0) {
    *error = "threads and ops_per_thread must be positive";
    return false;
  }
  // Insert values are thread * ops_per_thread + index + 1 and must fit in 32
  // bits, as must thread ids.
  if (p.threads > UINT32_MAX || p.ops_per_thread > UINT32_MAX ||
      p.threads * p.ops_per_thread >= UINT32_MAX) {
    *error = "threads * ops_per_thread must be below 2^32";
    return false;
  }
  if (p.key_range == 0 || p.key_range - 1 > max_key) {
    *error = "key_range must be between 1 and " + std::to_string(max_key + 1);
    return false;
  }
  if (p.mix.insert_pct + p.mix.find_pct + p.mix.erase_pct != 100) {
    *error = "operation mix must sum to 100";
    return false;
  }
  if (p.max_delay_ns > UINT32_MAX) {
    *error = "max_delay_ns must fit in 32 bits";
    return false;
  }
  return true;
}

/// Runs one workload launch against `Adapter` and fills `history`. Picks
/// the round-based kernel for warp-cooperative adapters.
template <typename Adapter>
bool RunAdapter(const WorkloadParams& params, History* history,
                std::string* error) {
  if (!ValidateParams(params, Adapter::kMaxKey, error)) return false;
  const uint64_t num_events = params.threads * params.ops_per_thread;

  // Each key occupies at most one slot, so four slots per key keeps the load
  // factor at or below 25 percent.
  cudaError_t status = cudaSuccess;
  Adapter map = Adapter::Create(4 * params.key_range, &status);
  if (status != cudaSuccess) {
    *error = CudaMessage("allocating the table", status);
    return false;
  }

  Event* d_events = nullptr;
  status = cudaMalloc(&d_events, num_events * sizeof(Event));
  if (status != cudaSuccess) {
    map.Destroy();
    *error = CudaMessage("allocating the event buffer", status);
    return false;
  }

  const unsigned blocks =
      static_cast<unsigned>((params.threads + kBlockSize - 1) / kBlockSize);
  if constexpr (Adapter::kWarpCooperative) {
    MapWarpWorkloadKernel<Adapter>
        <<<blocks, kBlockSize>>>(map.View(), params, d_events);
  } else {
    MapWorkloadKernel<Adapter>
        <<<blocks, kBlockSize>>>(map.View(), params, d_events);
  }
  status = cudaGetLastError();
  if (status == cudaSuccess) status = cudaDeviceSynchronize();
  if (status != cudaSuccess) {
    cudaFree(d_events);
    map.Destroy();
    *error = CudaMessage("running the workload kernel", status);
    return false;
  }

  history->events.resize(num_events);
  status = cudaMemcpy(history->events.data(), d_events,
                      num_events * sizeof(Event), cudaMemcpyDeviceToHost);
  cudaFree(d_events);
  map.Destroy();
  if (status != cudaSuccess) {
    *error = CudaMessage("copying the history", status);
    return false;
  }

  int device = 0;
  cudaDeviceProp prop{};
  if (cudaGetDevice(&device) == cudaSuccess &&
      cudaGetDeviceProperties(&prop, device) == cudaSuccess) {
    history->config.gpu = prop.name;
  }
  history->config.seed = params.seed;
  history->config.threads = params.threads;
  history->config.ops_per_thread = params.ops_per_thread;
  history->config.key_range = params.key_range;
  history->config.max_delay_ns = params.max_delay_ns;
  history->config.kind = ObjectKind::kMap;
  history->config.target = Adapter::kName;
  return true;
}

}  // namespace cuda
}  // namespace gpulin

#endif  // GPULIN_CUDA_RUN_ADAPTER_CUH_
