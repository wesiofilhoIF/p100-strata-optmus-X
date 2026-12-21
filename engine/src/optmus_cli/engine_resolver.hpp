#pragma once

#include "cli_types.hpp"

#include <string>

namespace strata::optmus {

std::string get_self_exe_path();
// Two-decimal GiB formatting shared by launch and benchmark (the engine flags must be spelled identically).
std::string format_gib(double v);

// True for variable / option names that carry a credential (API_KEY, TOKEN, SECRET, PASSWORD...). Such values are masked
// in dry-run/--json output and are never persisted into runconfig.json.
bool is_secret_name(const std::string& name);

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
