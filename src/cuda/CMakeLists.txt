# GPU side: recorder, workload kernel, adapters and the gpulin_run driver.

find_package(CUDAToolkit REQUIRED)

add_library(gpulin_cuda STATIC runner.cu)
add_library(gpulin::cuda ALIAS gpulin_cuda)
target_include_directories(gpulin_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
# cudart is linked explicitly because gpulin_run is a C++ target.
target_link_libraries(gpulin_cuda PUBLIC gpulin::core CUDA::cudart)
target_compile_options(gpulin_cuda PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>)

add_executable(gpulin_run run_main.cc)
target_link_libraries(gpulin_run PRIVATE gpulin::cuda)
target_compile_options(gpulin_run PRIVATE
  $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic -Werror>)
