// SPDX-License-Identifier: MIT
//
// main.cc - The gpulin command-line tool. See cli.h for the commands.

#include <string>
#include <vector>

#include "cli.h"

int main(int argc, char** argv) {
  const std::vector<std::string> args(argv + 1, argv + argc);
  return gpulin::cli::Main(args);
}
