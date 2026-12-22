include(FetchContent)
# GoogleTest v1.15.2, pinned to its release commit so the fetched source
# cannot change underneath the build.
FetchContent_Declare(
  googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG b514bdc898e2951020cbdca1304b75f5950d1f59  # v1.15.2
  GIT_SHALLOW FALSE
)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

add_executable(gpulin_tests
  model_test.cc
  checker_test.cc
  history_io_test.cc
  workload_plan_test.cc
  visualize_test.cc
  cli_test.cc
)
target_link_libraries(gpulin_tests PRIVATE gpulin_cli GTest::gtest_main)
target_compile_options(gpulin_tests PRIVATE
  $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Werror>)

include(GoogleTest)
gtest_discover_tests(gpulin_tests)
