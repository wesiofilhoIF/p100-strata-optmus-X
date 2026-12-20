#pragma once

#include "cli_types.hpp"

#include <string>

namespace strata::optmus {

XdgPaths resolve_xdg_paths(const EnvMap& env);
XdgPaths resolve_xdg_paths_from_process();

bool ensure_parent_dir(const std::string& file_path, std::string& err);
bool ensure_dir(const std::string& dir_path, std::string& err);
bool file_exists(const std::string& path);
bool read_text_file(const std::string& path, std::string& out, std::string& err);
bool write_file_atomic(const std::string& path, const std::string& content, std::string& err);
bool remove_file_if_exists(const std::string& path, std::string& err);

}  // namespace strata::optmus
