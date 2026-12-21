#pragma once

#include "cli_types.hpp"

#include <string>
#include <sys/types.h>

namespace strata::optmus {

XdgPaths resolve_xdg_paths(const EnvMap& env);
XdgPaths resolve_xdg_paths_from_process();

bool ensure_parent_dir(const std::string& file_path, std::string& err);
bool ensure_dir(const std::string& dir_path, std::string& err);            // missing components are created 0700
bool ensure_private_dir(const std::string& dir_path, std::string& err);    // owned by us, no group/other bits
bool file_exists(const std::string& path);
bool read_text_file(const std::string& path, std::string& out, std::string& err);
// Reads a regular file through ONE descriptor (checks and read cannot race): FIFOs, devices and directories are refused, so are files
// over max_bytes. nofollow refuses a final symlink; require_own requires the file to belong to the current user.
bool read_regular_file(const std::string& path, std::string& out, std::string& err, size_t max_bytes, bool nofollow = false,
                       bool require_own = false);
// Atomic, fsync()ed replacement; refuses symlink/non-regular targets; result has exactly `mode`.
bool write_file_atomic(const std::string& path, const std::string& content, std::string& err, mode_t mode = 0600);
// write_file_atomic() into a private directory of this program (config, state, cache): for files that may hold secrets.
bool write_private_file_atomic(const std::string& path, const std::string& content, std::string& err);
int open_private_append(const std::string& path, std::string& err);       // fd for a 0600 log; -1 on error
bool truncate_private_file(const std::string& path, std::string& err);
int path_mode_bits(const std::string& path);                               // -1 if missing
bool remove_file_if_exists(const std::string& path, std::string& err);

}  // namespace strata::optmus
