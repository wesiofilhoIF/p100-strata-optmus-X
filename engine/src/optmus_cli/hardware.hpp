#pragma once

#include "cli_types.hpp"

#include <string>
#include <vector>

namespace strata::optmus {

// Pure parsers exposed for deterministic offline unit tests.
bool parse_cpuinfo(const std::string& text, HardwareInfo& hw);
bool parse_meminfo(const std::string& text, HardwareInfo& hw);
std::vector<GpuInfo> parse_nvidia_smi_csv(const std::string& csv);
bool parse_cuda_version_output(const std::string& text, std::string& version_out, int& major_out, int& minor_out);
bool is_p100_pci_device(const std::string& vendor_hex, const std::string& device_hex, std::string& label_out);

// Safe subprocess helper (fork/execvp + pipe, no shell).
bool run_command_capture(const std::vector<std::string>& argv,
                         std::string& stdout_out,
                         int& exit_code_out,
                         std::string& err,
                         int timeout_ms = 5000);

struct CommandSpec {
    std::vector<std::string> argv;
    EnvMap env;                          // set in the child (overrides the inherited value)
    std::vector<std::string> unset_env;  // removed in the child before `env` is applied
    int timeout_ms = 5000;
    size_t max_output_bytes = 0;         // 0 -> 1 MiB (excess is drained and dropped)
};

struct CommandResult {
    std::string output;      // merged stdout+stderr
    int exit_code = -1;      // 128+signal when killed by a signal
    bool timed_out = false;
    bool truncated = false;
    int64_t max_rss_kib = 0; // peak RSS of the child (getrusage via wait4)
    double wall_ms = 0.0;
    std::string error;
};

// Like run_command_capture, with an explicit child environment, peak-RSS and timeout reporting.
bool run_command_ex(const CommandSpec& spec, CommandResult& res);

// Live system probes (no CUDA linking, no root required).
std::string find_in_path(const std::string& name, const std::string& path_env);
bool is_executable_file(const std::string& path);
bool is_tcp_port_listening(const std::string& host, int port, int timeout_ms = 150);
HardwareInfo detect_hardware(const std::string& python_bin = "python3");

}  // namespace strata::optmus
