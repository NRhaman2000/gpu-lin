// SPDX-License-Identifier: MIT
//
// cuco_target.cu - The "cuco-static-map" target. Compiled only when
// CMake option GPULIN_WITH_CUCO is on, against the CCCL version cuco needs.

#include "adapters/cuco_map.cuh"
#include "run_adapter.cuh"
#include "targets/library_targets.h"

namespace gpulin {
namespace cuda {

bool RunCuco(const WorkloadParams& params, History* history,
             std::string* error) {
  return RunAdapter<CucoMap>(params, history, error);
}

}  // namespace cuda
}  // namespace gpulin
