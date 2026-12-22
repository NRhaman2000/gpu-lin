cmake_minimum_required(VERSION 3.24)
project(gpulin VERSION 0.4.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
  set(_gpulin_cuda_default ON)
else()
  set(_gpulin_cuda_default OFF)
endif()
option(GPULIN_ENABLE_CUDA "Build the GPU recorder and workloads" ${_gpulin_cuda_default})
option(GPULIN_BUILD_TESTS "Build unit tests" ON)

find_package(Threads REQUIRED)

# Core library: models, history I/O and checker. Portable C++17, no CUDA.
add_library(gpulin_core
  src/core/model.cc
  src/core/history_io.cc
  src/core/checker.cc
  src/core/minimize.cc
  src/core/visualize.cc
)
add_library(gpulin::core ALIAS gpulin_core)
target_include_directories(gpulin_core PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(gpulin_core PUBLIC Threads::Threads)
target_compile_options(gpulin_core PRIVATE
  $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic -Werror>)

if(GPULIN_ENABLE_CUDA AND EXISTS ${PROJECT_SOURCE_DIR}/src/cuda/CMakeLists.txt)
  # Default to Turing through Hopper (DESIGN.md section 4). Override with
  # -DCMAKE_CUDA_ARCHITECTURES=75 to build for the Colab T4 only.
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75 80 86 89 90)
  endif()
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  enable_language(CUDA)
  add_subdirectory(src/cuda)
endif()

# The gpulin command-line tool (docs/DESIGN.md section 3.11). The commands
# live in a library so that the unit tests can call them; `run` is added only
# when the GPU side is built.
add_library(gpulin_cli STATIC
  src/cli/cli.cc
  src/cli/offline_commands.cc
  src/cli/util.cc
)
target_include_directories(gpulin_cli PUBLIC ${PROJECT_SOURCE_DIR}/src/cli)
target_link_libraries(gpulin_cli PUBLIC gpulin::core)
target_compile_definitions(gpulin_cli PRIVATE
  GPULIN_VERSION="${PROJECT_VERSION}")
target_compile_options(gpulin_cli PRIVATE
  $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic -Werror>)
if(TARGET gpulin_cuda)
  target_sources(gpulin_cli PRIVATE src/cli/run_command.cc)
  target_link_libraries(gpulin_cli PUBLIC gpulin::cuda)
  target_compile_definitions(gpulin_cli PUBLIC GPULIN_HAVE_CUDA)
endif()

add_executable(gpulin src/cli/main.cc)
target_link_libraries(gpulin PRIVATE gpulin_cli)
target_compile_options(gpulin PRIVATE
  $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic -Werror>)

if(GPULIN_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
