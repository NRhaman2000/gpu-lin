// SPDX-License-Identifier: MIT
//
// warp_wrapped.cuh - Runs a per-thread adapter through the warp-cooperative
// interface, so the round-based kernel can be tested on its own.
//
// Target "toy-warp" is the correct toy table driven by MapWarpWorkloadKernel.
// It must PASS with no malformed events, like "toy". If a warp-cooperative
// library target records malformed events but toy-warp does not, the fault
// is in that library's adapter, not in the kernel.

#ifndef GPULIN_CUDA_ADAPTERS_WARP_WRAPPED_CUH_
#define GPULIN_CUDA_ADAPTERS_WARP_WRAPPED_CUH_

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gpulin {
namespace cuda {

template <typename Inner>
class WarpWrapped {
 public:
  static constexpr const char* kName = "toy-warp";
  static constexpr bool kWarpCooperative = true;
  static constexpr uint32_t kMaxKey = Inner::kMaxKey;

  /// Every lane calls; only active lanes issue their operation.
  class Worker {
   public:
    __device__ explicit Worker(typename Inner::DeviceView inner)
        : inner_(inner) {}

    __device__ bool Insert(bool active, uint32_t key, uint32_t value) {
      return active && inner_.Insert(key, value);
    }
    __device__ bool Find(bool active, uint32_t key, uint32_t* value) {
      return active && inner_.Find(key, value);
    }
    __device__ bool Erase(bool active, uint32_t key) {
      return active && inner_.Erase(key);
    }

   private:
    typename Inner::DeviceView inner_;
  };

  /// Trivially copyable handle passed to kernels by value.
  class DeviceView {
   public:
    explicit DeviceView(typename Inner::DeviceView inner) : inner_(inner) {}
    __device__ Worker MakeWorker() const { return Worker(inner_); }

   private:
    typename Inner::DeviceView inner_;
  };

  static WarpWrapped Create(size_t capacity, cudaError_t* error) {
    WarpWrapped wrapped;
    wrapped.inner_ = Inner::Create(capacity, error);
    return wrapped;
  }

  DeviceView View() { return DeviceView(inner_.View()); }
  void Destroy() { inner_.Destroy(); }

 private:
  Inner inner_;
};

}  // namespace cuda
}  // namespace gpulin

#endif  // GPULIN_CUDA_ADAPTERS_WARP_WRAPPED_CUH_
