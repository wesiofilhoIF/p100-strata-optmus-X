#pragma once

#include "cli_types.hpp"

#include <string>
#include <vector>

namespace strata::optmus {

EnvMap capture_process_env();
void print_global_help();
int run_cli(int argc, char** argv);

}  // namespace strata::optmus
