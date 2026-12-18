// SPDX-License-Identifier: MIT
//
// runner.cu - Launches the map workload and copies the history to the host.

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

#include "adapters/toy_map.cuh"
#include "runner.h"
#include "workload.cuh"

namespace gpulin {
namespace cuda {
namespace {

constexpr unsigned kBlockSize = 256;

/// Returns "<what>: <CUDA error string>".
std::string CudaMessage(const char* what, cudaError_t status) {
  return std::string(what) + ": " + cudaGetErrorString(status);
}

bool ValidateParams(const WorkloadParams& p, uint64_t max_key,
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

template <typename Adapter>
bool Run(const WorkloadParams& params, History* history, std::string* error) {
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
  MapWorkloadKernel<Adapter>
      <<<blocks, kBlockSize>>>(map.View(), params, d_events);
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

}  // namespace

std::vector<std::string> MapTargets() {
  return {ToyMap<ToyVariant::kCorrect>::kName, ToyMap<ToyVariant::kP1>::kName,
          ToyMap<ToyVariant::kP2>::kName, ToyMap<ToyVariant::kP3>::kName};
}

bool RunMapWorkload(const std::string& target, const WorkloadParams& params,
                    History* history, std::string* error) {
  if (target == ToyMap<ToyVariant::kCorrect>::kName) {
    return Run<ToyMap<ToyVariant::kCorrect>>(params, history, error);
  }
  if (target == ToyMap<ToyVariant::kP1>::kName) {
    return Run<ToyMap<ToyVariant::kP1>>(params, history, error);
  }
  if (target == ToyMap<ToyVariant::kP2>::kName) {
    return Run<ToyMap<ToyVariant::kP2>>(params, history, error);
  }
  if (target == ToyMap<ToyVariant::kP3>::kName) {
    return Run<ToyMap<ToyVariant::kP3>>(params, history, error);
  }
  *error = "unknown target '" + target + "'";
  return false;
}

}  // namespace cuda
}  // namespace gpulin
