#pragma once

#include "cli_types.hpp"

#include <string>
#include <sys/types.h>
#include <vector>

namespace strata::optmus {

// Pure parser exposed for unit tests (handles process names with spaces and parentheses).
bool parse_proc_stat_starttime(const std::string& stat_line, std::string& starttime_out);

std::string read_proc_starttime(pid_t pid);
std::vector<std::string> read_proc_cmdline(pid_t pid);
int64_t read_proc_rss_kib(pid_t pid);
std::string current_iso_utc();

std::string serialize_instance_state(const InstanceState& st);
bool parse_instance_state(const std::string& json_text, InstanceState& out, std::string& err);
bool load_instance_state(const std::string& path, InstanceState& out, bool& existed, std::string& err);

VerifyStatus verify_managed_instance(const InstanceState& st, std::string& detail_out);

struct StopResult {
    bool stopped = false;
    bool stale_cleaned = false;
    bool refused = false;
    bool used_sigkill = false;
    bool dry_run = false;
    int64_t pid = 0;
    std::string message;
};

ExitCode launch_managed(const LaunchSpec& spec,
                        const XdgPaths& xdg,
                        bool foreground,
                        bool dry_run,
                        InstanceState& out_state,
                        std::string& err);

ExitCode stop_managed(const XdgPaths& xdg,
                      int timeout_sec,
                      bool force,
                      bool dry_run,
                      StopResult& out_res,
                      std::string& err);

}  // namespace strata::optmus
