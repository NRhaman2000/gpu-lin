// SPDX-License-Identifier: MIT
//
// runner.cu - Target registry: maps a target name to the code that runs it.
//
// The toy targets are compiled here. Library targets live in their own
// translation units and are listed only when CMake enabled them.

#include <string>
#include <vector>

#include "adapters/toy_map.cuh"
#include "adapters/warp_wrapped.cuh"
#include "run_adapter.cuh"
#include "runner.h"
#include "targets/library_targets.h"

namespace gpulin {
namespace cuda {

std::vector<std::string> MapTargets() {
  std::vector<std::string> names = {
      ToyMap<ToyVariant::kCorrect>::kName, ToyMap<ToyVariant::kP1>::kName,
      ToyMap<ToyVariant::kP2>::kName, ToyMap<ToyVariant::kP3>::kName,
      WarpWrapped<ToyMap<ToyVariant::kCorrect>>::kName};
#ifdef GPULIN_WITH_SLABHASH
  names.push_back(kSlabHashTarget);
#endif
#ifdef GPULIN_WITH_CUCO
  names.push_back(kCucoTarget);
#endif
#ifdef GPULIN_WITH_STDGPU
  names.push_back(kStdgpuTarget);
#endif
  return names;
}

bool RunMapWorkload(const std::string& target, const WorkloadParams& params,
                    History* history, std::string* error) {
  if (target == ToyMap<ToyVariant::kCorrect>::kName) {
    return RunAdapter<ToyMap<ToyVariant::kCorrect>>(params, history, error);
  }
  if (target == ToyMap<ToyVariant::kP1>::kName) {
    return RunAdapter<ToyMap<ToyVariant::kP1>>(params, history, error);
  }
  if (target == ToyMap<ToyVariant::kP2>::kName) {
    return RunAdapter<ToyMap<ToyVariant::kP2>>(params, history, error);
  }
  if (target == ToyMap<ToyVariant::kP3>::kName) {
    return RunAdapter<ToyMap<ToyVariant::kP3>>(params, history, error);
  }
  if (target == WarpWrapped<ToyMap<ToyVariant::kCorrect>>::kName) {
    return RunAdapter<WarpWrapped<ToyMap<ToyVariant::kCorrect>>>(
        params, history, error);
  }
#ifdef GPULIN_WITH_SLABHASH
  if (target == kSlabHashTarget) return RunSlabHash(params, history, error);
#endif
#ifdef GPULIN_WITH_CUCO
  if (target == kCucoTarget) return RunCuco(params, history, error);
#endif
#ifdef GPULIN_WITH_STDGPU
  if (target == kStdgpuTarget) return RunStdgpu(params, history, error);
#endif
  *error = "unknown target '" + target + "'";
  return false;
}

}  // namespace cuda
}  // namespace gpulin
