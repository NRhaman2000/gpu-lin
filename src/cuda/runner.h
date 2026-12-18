// SPDX-License-Identifier: MIT
//
// runner.h - Host API for running a workload on the GPU and collecting its
// history. This header has no CUDA dependencies, so plain C++ code (the
// command-line driver) can include it.

#ifndef GPULIN_CUDA_RUNNER_H_
#define GPULIN_CUDA_RUNNER_H_

#include <string>
#include <vector>

#include "gpulin/history_io.h"
#include "gpulin/workload_plan.h"

namespace gpulin {
namespace cuda {

/// Names of the map targets this build can run.
std::vector<std::string> MapTargets();

/// Runs one map workload launch against `target` and returns its history.
///
/// `params` selects the workload; the history's config records it together
/// with the target and device names. Returns false and sets `error` if the
/// target is unknown, the parameters are invalid, or a CUDA call fails.
bool RunMapWorkload(const std::string& target, const WorkloadParams& params,
                    History* history, std::string* error);

}  // namespace cuda
}  // namespace gpulin

#endif  // GPULIN_CUDA_RUNNER_H_
