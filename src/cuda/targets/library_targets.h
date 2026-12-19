// SPDX-License-Identifier: MIT
//
// library_targets.h - Entry points for the third-party library targets.
//
// Each library is compiled in its own translation unit (targets/*.cu) with
// its own include paths and flags, because the libraries pin different CCCL
// versions and compiler options. The runner reaches them only through the
// plain functions declared here. A function exists only when CMake enabled
// the matching GPULIN_WITH_* option.

#ifndef GPULIN_CUDA_TARGETS_LIBRARY_TARGETS_H_
#define GPULIN_CUDA_TARGETS_LIBRARY_TARGETS_H_

#include <string>

#include "gpulin/history_io.h"
#include "gpulin/workload_plan.h"

namespace gpulin {
namespace cuda {

/// Target names, shared by gpulin_run and the history config.
inline constexpr const char* kSlabHashTarget = "slabhash";
inline constexpr const char* kCucoTarget = "cuco-static-map";
inline constexpr const char* kStdgpuTarget = "stdgpu-unordered-map";

/// Each function runs one workload launch against its library and fills
/// `history`. Returns false and sets `error` on failure.
bool RunSlabHash(const WorkloadParams& params, History* history,
                 std::string* error);
bool RunCuco(const WorkloadParams& params, History* history,
             std::string* error);
bool RunStdgpu(const WorkloadParams& params, History* history,
               std::string* error);

}  // namespace cuda
}  // namespace gpulin

#endif  // GPULIN_CUDA_TARGETS_LIBRARY_TARGETS_H_
