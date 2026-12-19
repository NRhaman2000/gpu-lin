// SPDX-License-Identifier: MIT
//
// stdgpu_target.cu - The "stdgpu-unordered-map" target. Compiled only when
// CMake option GPULIN_WITH_STDGPU is on.

#include "adapters/stdgpu_map.cuh"
#include "run_adapter.cuh"
#include "targets/library_targets.h"

namespace gpulin {
namespace cuda {

bool RunStdgpu(const WorkloadParams& params, History* history,
               std::string* error) {
  return RunAdapter<StdgpuMap>(params, history, error);
}

}  // namespace cuda
}  // namespace gpulin
