// SPDX-License-Identifier: MIT
//
// slabhash_target.cu - The "slabhash" target. Compiled only when CMake
// option GPULIN_WITH_SLABHASH is on.

#include "adapters/slabhash_map.cuh"
#include "run_adapter.cuh"
#include "targets/library_targets.h"

namespace gpulin {
namespace cuda {

bool RunSlabHash(const WorkloadParams& params, History* history,
                 std::string* error) {
  return RunAdapter<SlabHashMap>(params, history, error);
}

}  // namespace cuda
}  // namespace gpulin
