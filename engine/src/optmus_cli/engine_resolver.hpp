#pragma once

#include "cli_types.hpp"

#include <string>

namespace strata::optmus {

std::string get_self_exe_path();
ResolvedPaths resolve_paths(const Config& cfg,
                            const LaunchOverrides& overrides,
                            const EnvMap& caller_env,
                            const std::string& self_exe_path,
                            const std::string& cwd = "");

bool build_launch_spec(const Config& base_cfg,
                       const LaunchOverrides& overrides,
                       const EnvMap& caller_env,
                       const XdgPaths& xdg,
                       const ResolvedPaths& paths,
                       LaunchSpec& out_spec,
                       std::string& err);

}  // namespace strata::optmus
