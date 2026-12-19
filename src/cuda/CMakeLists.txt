# GPU side: recorder, workload kernels, adapters and the gpulin_run driver.

find_package(CUDAToolkit REQUIRED)

# Third-party library targets. Each is off by default because it downloads
# and builds a library; the Colab notebook turns them on.
option(GPULIN_WITH_SLABHASH "Add the SlabHash target (downloads SlabHash)" OFF)
option(GPULIN_WITH_CUCO
       "Add the cuCollections target (downloads cuCollections and CCCL)" OFF)
option(GPULIN_WITH_STDGPU "Add the stdgpu target (downloads stdgpu)" OFF)

add_library(gpulin_cuda STATIC runner.cu)
add_library(gpulin::cuda ALIAS gpulin_cuda)
target_include_directories(gpulin_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
# cudart is linked explicitly because gpulin_run is a C++ target.
target_link_libraries(gpulin_cuda PUBLIC gpulin::core CUDA::cudart)
target_compile_options(gpulin_cuda PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>)

include(FetchContent)

# Every library is pinned to an exact commit so that a reported result can be
# reproduced against the same code. SOURCE_SUBDIR points at a directory that
# does not exist, so FetchContent only downloads the header-only libraries and
# never runs their own CMake projects.

if(GPULIN_WITH_SLABHASH)
  FetchContent_Declare(slabhash
    GIT_REPOSITORY https://github.com/owensgroup/SlabHash.git
    GIT_TAG eec7135a3e5d40ba7fb9a7e88f7bd6d49abc4dee
    GIT_SUBMODULES SlabAlloc  # pinned by SlabHash at d6550289
    SOURCE_SUBDIR gpulin-headers-only)
  FetchContent_MakeAvailable(slabhash)
  target_sources(gpulin_cuda PRIVATE targets/slabhash_target.cu)
  set_source_files_properties(targets/slabhash_target.cu PROPERTIES
    INCLUDE_DIRECTORIES
      "${slabhash_SOURCE_DIR}/src;${slabhash_SOURCE_DIR}/SlabAlloc/src")
  target_compile_definitions(gpulin_cuda PRIVATE GPULIN_WITH_SLABHASH)
endif()

if(GPULIN_WITH_CUCO)
  # cuCollections needs CCCL 3.6 or newer, which is newer than the CCCL that
  # ships with most CUDA toolkits. Its headers go first on the include path of
  # this one translation unit only, so the rest of the build keeps the
  # toolkit's CCCL.
  FetchContent_Declare(cccl
    GIT_REPOSITORY https://github.com/NVIDIA/cccl.git
    GIT_TAG v3.6.1  # shallow clone; the commit is checked below
    GIT_SHALLOW TRUE
    SOURCE_SUBDIR gpulin-headers-only)
  FetchContent_Declare(cuco
    GIT_REPOSITORY https://github.com/NVIDIA/cuCollections.git
    GIT_TAG d3f8e6129b2c56267ac6c419baf4bcd9395d7663
    SOURCE_SUBDIR gpulin-headers-only)
  FetchContent_MakeAvailable(cccl cuco)
  execute_process(COMMAND git rev-parse HEAD
    WORKING_DIRECTORY ${cccl_SOURCE_DIR}
    OUTPUT_VARIABLE _gpulin_cccl_commit OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(NOT _gpulin_cccl_commit STREQUAL
     "51ff67e003ddce4f4e54250fb18b3b4906bfc7ef")
    message(FATAL_ERROR "CCCL tag v3.6.1 resolved to an unexpected commit "
                        "'${_gpulin_cccl_commit}'")
  endif()
  target_sources(gpulin_cuda PRIVATE targets/cuco_target.cu)
  set_source_files_properties(targets/cuco_target.cu PROPERTIES
    INCLUDE_DIRECTORIES
      "${cccl_SOURCE_DIR}/libcudacxx/include;${cccl_SOURCE_DIR}/cub;${cccl_SOURCE_DIR}/thrust;${cuco_SOURCE_DIR}/include"
    COMPILE_OPTIONS "--expt-extended-lambda;--expt-relaxed-constexpr")
  target_compile_definitions(gpulin_cuda PRIVATE GPULIN_WITH_CUCO)
endif()

if(GPULIN_WITH_STDGPU)
  # stdgpu has compiled sources, so it is built with its own CMake project.
  set(STDGPU_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(STDGPU_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
  set(STDGPU_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(STDGPU_BACKEND STDGPU_BACKEND_CUDA CACHE STRING "" FORCE)
  FetchContent_Declare(stdgpu
    GIT_REPOSITORY https://github.com/stotko/stdgpu.git
    GIT_TAG 503c63af2dcdfac4dfeb36c261a5dd37466a5f55)
  FetchContent_MakeAvailable(stdgpu)
  target_sources(gpulin_cuda PRIVATE targets/stdgpu_target.cu)
  target_link_libraries(gpulin_cuda PRIVATE stdgpu::stdgpu)
  target_compile_definitions(gpulin_cuda PRIVATE GPULIN_WITH_STDGPU)
endif()

add_executable(gpulin_run run_main.cc)
target_link_libraries(gpulin_run PRIVATE gpulin::cuda)
target_compile_options(gpulin_run PRIVATE
  $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic -Werror>)
