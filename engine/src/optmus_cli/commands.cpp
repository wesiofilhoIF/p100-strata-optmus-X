#include "commands.hpp"
#include "bench.hpp"
#include "config.hpp"
#include "engine_resolver.hpp"
#include "hardware.hpp"
#include "json_util.hpp"
#include "process_mgr.hpp"
#include "xdg_paths.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <deque>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <thread>
#include <unistd.h>

extern char** environ;

namespace strata::optmus {

namespace {

std::string require_arg(int argc, char** argv, int& i, const char* opt, bool& ok) {
    if (i + 1 >= argc) {
        std::fprintf(stderr, "error: option '%s' requires a value\n", opt);
        ok = false;
        return {};
    }
    return argv[++i];
}

bool parse_int_arg(const std::string& raw, const char* opt, int& out) {
    char* endp = nullptr;
    long v = std::strtol(raw.c_str(), &endp, 10);
    if (raw.empty() || endp == raw.c_str() || *endp != '\0') {
        std::fprintf(stderr, "error: option '%s' expects an integer, got '%s'\n", opt, raw.c_str());
        return false;
    }
    out = static_cast<int>(v);
    return true;
}

bool parse_i64_arg(const std::string& raw, const char* opt, int64_t& out) {
    char* endp = nullptr;
    long long v = std::strtoll(raw.c_str(), &endp, 10);
    if (raw.empty() || endp == raw.c_str() || *endp != '\0') {
        std::fprintf(stderr, "error: option '%s' expects an integer, got '%s'\n", opt, raw.c_str());
        return false;
    }
    out = static_cast<int64_t>(v);
    return true;
}

bool parse_double_arg(const std::string& raw, const char* opt, double& out) {
    char* endp = nullptr;
    double v = std::strtod(raw.c_str(), &endp);
    if (raw.empty() || endp == raw.c_str() || *endp != '\0') {
        std::fprintf(stderr, "error: option '%s' expects a number, got '%s'\n", opt, raw.c_str());
        return false;
    }
    out = v;
    return true;
}

int rc_of(ExitCode c) {
    return static_cast<int>(c);
}

void print_subcommand_help(const std::string& cmd) {
    if (cmd == "setup") {
        std::printf(
            "Usage: strata-optmus setup [options]\n\n"
            "Validate environment and optionally prepare XDG directories and config.toml.\n\n"
            "Options:\n"
            "  --write-config   Create ~/.config/strata-optmus/config.toml (does not overwrite unless --force)\n"
            "  --force          Overwrite an existing config.toml when used with --write-config\n"
            "  --dry-run        Show what would be created without writing anything\n"
            "  --json           Emit machine-readable JSON output\n"
            "  -h, --help       Show this help\n");
    } else if (cmd == "launch") {
        std::printf(
            "Usage: strata-optmus launch [options] [-- <extra engine args>]\n\n"
            "Launch the managed engine or OpenAI-compatible server (bound to 127.0.0.1 by default).\n\n"
            "Modes: 'server' starts the OpenAI-compatible server (no prompt tokens needed). 'engine' runs ONE\n"
            "generation and needs token input after '--', e.g.\n"
            "  strata-optmus launch --mode engine --model M.gguf --kernel xmad -- --tokens 1,2,3,4 --max-new 32\n"
            "It runs in the foreground (output and exit status reach you) unless --background is given or the\n"
            "engine args contain --serve. Flags launch controls itself (--native, --max-context, --kv, --pack, --gpu)\n"
            "are rejected after '--'.\n\n"
            "General & model options:\n"
            "  --profile NAME           p100-conservative | stock | p100-xmad | p100-hfma2\n"
            "  --mode MODE              server | engine | nemochonk\n"
            "  --engine-bin PATH        Explicit path to strata-optmus-engine binary\n"
            "  --server-script PATH     Explicit path to terminal/serve/server.py\n"
            "  --python PATH            Python interpreter for server mode\n"
            "  --model PATH             Model GGUF shard or directory\n"
            "  --pack DIR               Pack directory (--pack)\n"
            "  --tokenizer DIR          Tokenizer directory\n"
            "  --mtp DIR                MTP drafter directory (--mtp)\n"
            "  --model-name NAME        Advertised model name for /v1/models\n\n"
            "Hardware & memory options:\n"
            "  --gpu LIST               GPU index list (passed to --gpu)\n"
            "  --context N              Context size (--max-context)\n"
            "  --kv TYPE                int8 | q4_0 | fp16 | k8v4 | fp8\n"
            "  --kv-grow                Enable elastic KV allocation (--kv-grow)\n"
            "  --no-kv-grow             Disable elastic KV allocation\n"
            "  --vram-reserve-mib N     VRAM reserve in MiB (default: 768)\n"
            "  --ram-keep-gib F         RAM headroom kept free in GiB (default: 4.0)\n"
            "  --resident-budget-gib F  Resident CPU expert budget in GiB (default: 6.0)\n"
            "  --expert-cache VAL       auto or integer slot count\n"
            "  --conversation-cache-mib N   Host RAM cache for parked conversations\n"
            "  --conversation-cache-slots N Max parked conversations\n\n"
            "Server options (port 8096 by default; never auto-occupies hub port 20120):\n"
            "  --host ADDR              Listen address (default: 127.0.0.1)\n"
            "  --port PORT              Listen port (default: 8096)\n"
            "  --api-key KEY            API key for /v1/* endpoints\n"
            "  --idle-unload S          Idle unload timeout in seconds\n"
            "  --lazy                   Start unloaded until first request\n"
            "  --no-offline             Allow remote fetches/MCP in server mode\n\n"
            "P100 (sm_60) opt-in kernel options (explicit flags always win):\n"
            "  --kernel MODE            default | xmad | hfma2 (STRATA_IQ_SM60_IMPL)\n"
            "  --smem-grid 0..3         STRATA_IQ_SM60_SMEM_GRID (xmad only)\n"
            "  --smem-signs 0..3        STRATA_IQ_SM60_SMEM_SIGNS (xmad only)\n"
            "  --prefill-fast           STRATA_P100_PREFILL_FAST=1\n"
            "  --no-prefill-fast        Unset STRATA_P100_PREFILL_FAST\n"
            "  --half2-prefill          STRATA_PF_H2_SM60=1\n"
            "  --no-half2-prefill       Unset STRATA_PF_H2_SM60\n"
            "  --hgemm-sm60 N           STRATA_HGEMM_SM60=N\n"
            "  --attn-hfma2             STRATA_ATTN_SM60_HFMA2=1\n"
            "  --scores-hfma2           STRATA_SCORES_DX_HFMA2=1\n"
            "  --q8-hfma2               STRATA_Q8_SM60_HFMA2=1\n"
            "  --gr-q8                  STRATA_GR_Q8_SM60=12\n"
            "  --no-gr-q8               Unset STRATA_GR_Q8_SM60\n"
            "  --mtp-hc-q8              STRATA_MTP_HC_Q8=1\n"
            "  --mtp-penalty            STRATA_MTP_PENALTY=1\n"
            "  --mtp-penalty-temp F     STRATA_MTP_PENALTY_TEMP=F\n"
            "  --df2-hfma2              STRATA_DF2_HFMA2=1\n"
            "  --df2-head-q4            STRATA_DF2_HEAD_Q4=1\n"
            "  --nvfp4-sm60 MODE        off | 1 | gu | down | dequant (STRATA_NVFP4_SM60)\n"
            "  --nvfp4-avx2-packed      STRATA_NVFP4_AVX2_PACKED=1\n"
            "  --kq256                  STRATA_KQ256=1\n\n"
            "Control options:\n"
            "  --foreground             Run attached in foreground (forwards SIGINT/SIGTERM)\n"
            "  --background             Detach even for a one-shot --mode engine run (output goes to the log)\n"
            "  --dry-run                Print resolved command and env without starting\n"
            "  --allow-root             Allow launching as UID 0\n"
            "  --json                   Emit machine-readable JSON output\n"
            "  -h, --help               Show this help\n");
    } else if (cmd == "stop") {
        std::printf(
            "Usage: strata-optmus stop [options]\n\n"
            "Stop the managed strata-optmus instance after verifying PID, starttime, and cmdline.\n"
            "Never uses killall/pkill and never touches upstream Strata instances.\n\n"
            "Options:\n"
            "  --timeout SEC    Graceful wait after SIGTERM (default: 15)\n"
            "  --force          Send SIGKILL (re-verifying PID identity) after timeout\n"
            "  --dry-run        Show what would happen without sending signals\n"
            "  --json           Emit machine-readable JSON output\n"
            "  -h, --help       Show this help\n");
    } else if (cmd == "status") {
        std::printf(
            "Usage: strata-optmus status [--json]\n\n"
            "Show managed instance state, verified PID, RSS memory, host/port, GPU info, and hub port 20120 status.\n");
    } else if (cmd == "doctor") {
        std::printf(
            "Usage: strata-optmus doctor [--strict] [--json]\n\n"
            "Diagnose CPU, RAM, NVIDIA GPU/driver, CUDA 12.x sm_60 toolkit, toolchain, engine binaries,\n"
            "Python server packages, config validity, and port 20120 conflict check.\n\n"
            "Options:\n"
            "  --strict   Treat warnings and missing GPU/CUDA as non-zero exit (6)\n"
            "  --json     Emit machine-readable JSON output\n");
    } else if (cmd == "benchmark") {
        std::printf(
            "Usage: strata-optmus benchmark [options] [-- <extra engine args>]\n\n"
            "Run reproducible benchmarks. Every number comes from the engine's own output; nothing is estimated.\n"
            "The child starts from a clean baseline: all experimental P100 STRATA_* switches are removed from its\n"
            "environment, then --kernel sets STRATA_IQ_SM60_IMPL (xmad/hfma2). 'default' is the stock path.\n\n"
            "Options:\n"
            "  --suite NAME        engine (default) | nemochonk | cpu\n"
            "  --model PATH        GGUF model (engine/nemochonk); falls back to model.path in config.toml\n"
            "  --kernel MODE       default | xmad | hfma2\n"
            "  --tokens CSV        Explicit prompt token ids, e.g. \"1,2,3,4\" (engine suite)\n"
            "  --tokens-file PATH  Prompt token ids from a file (engine suite; max 8 MiB)\n"
            "  --pp CSV            Synthetic prefill lengths (default 512,2048); one engine run per length.\n"
            "                      Not allowed together with --tokens/--tokens-file\n"
            "  --tg N              Tokens to decode per run (--max-new, default 128)\n"
            "  --repeats N         Independent engine runs per prompt, 1..100 (default 1)\n"
            "  --context N         Context size (default: hardware.context_size); must fit prefill+decode\n"
            "  --kv TYPE           KV cache type (default: hardware.kv_cache)\n"
            "  --timeout SEC       Per-run timeout (default 900)\n"
            "  --engine-bin PATH   Engine executable (default: resolved like 'launch')\n"
            "  --cpu-bench-bin P   Executable for --suite cpu (functional *_test binaries are refused)\n"
            "  --allow-no-gpu      Run even without an NVIDIA GPU; the report records gpu_available=false\n"
            "  --save PATH         Save the JSON report to PATH\n"
            "  --dry-run           Validate inputs and print the plan without running\n"
            "  --json              Emit machine-readable JSON\n"
            "  -h, --help          Show this help\n"
            "\nReported per prompt: prefill and decode tok/s (mean/min/max/stddev over repeats), time to first token,\n"
            "peak RSS of the engine process, effective kernel and environment, context, KV type and commit.\n"
            "VRAM is not sampled (reported as null).\n");
    } else if (cmd == "config") {
        std::printf(
            "Usage: strata-optmus config <subcommand> [args] [options]\n\n"
            "Subcommands:\n"
            "  show [--json]                 Display effective configuration\n"
            "  get KEY [--json]              Read a single key\n"
            "  set KEY VALUE [--dry-run]     Validate and save a configuration value\n"
            "  unset KEY [--dry-run]         Reset a key to its default value\n"
            "  validate [--json]             Validate config.toml and show errors/warnings\n"
            "  init [--force] [--dry-run]    Write default conservative config.toml\n"
            "  keys [--json]                 List all valid configuration keys\n"
            "  path [--json]                 Print XDG config/state/cache paths\n");
    } else if (cmd == "logs") {
        std::printf(
            "Usage: strata-optmus logs [options]\n\n"
            "Inspect the managed instance log file.\n\n"
            "Options:\n"
            "  -n, --lines N    Number of trailing lines (default: 50)\n"
            "  -f, --follow     Follow new log lines until interrupted\n"
            "  --path           Print log file path only\n"
            "  --clear          Truncate the log file\n"
            "  --dry-run        Preview --clear without modifying the file\n"
            "  -h, --help       Show this help\n");
    } else if (cmd == "version") {
        std::printf(
            "Usage: strata-optmus version [--json]\n\n"
            "Print CLI version, base Strata version, git commit, compiled geometry, and backend.\n");
    } else if (cmd == "completion") {
        std::printf(
            "Usage: strata-optmus completion <bash|fish>\n\n"
            "Print shell completion script to stdout.\n");
    } else {
        print_global_help();
    }
}

void write_doctor_json(const DoctorReport& rep, const XdgPaths& xdg) {
    JsonBuilder jb;
    jb.begin_object();
    jb.field_bool("ok", rep.ok);
    jb.field_int("fail_count", rep.fail_count);
    jb.field_int("warn_count", rep.warn_count);
    jb.field_str("app", kAppName);
    jb.field_str("cli_version", kCliVersion);
    jb.field_str("backend", STRATA_OPTMUS_BACKEND);
    jb.field_str("compiled_geometry", STRATA_OPTMUS_COMPILED_GEOMETRY);
    jb.field_str("commit", STRATA_OPTMUS_GIT_COMMIT);

    JsonBuilder hwb;
    hwb.begin_object();
    hwb.field_str("cpu_model", rep.hw.cpu_model);
    hwb.field_int("cpu_cores", rep.hw.cpu_cores);
    hwb.field_bool("avx2", rep.hw.has_avx2);
    hwb.field_bool("avx512f", rep.hw.has_avx512f);
    hwb.field_int("ram_total_mib", rep.hw.ram_total_mib);
    hwb.field_int("ram_available_mib", rep.hw.ram_available_mib);
    hwb.field_int("swap_total_mib", rep.hw.swap_total_mib);
    hwb.field_int("swap_free_mib", rep.hw.swap_free_mib);
    hwb.field_bool("nvidia_smi_found", rep.hw.nvidia_smi_found);
    hwb.field_bool("libcuda_available", rep.hw.libcuda_available);
    hwb.field_bool("gpu_available", !rep.hw.gpus.empty());
    std::string gpus_arr = "[";
    for (size_t i = 0; i < rep.hw.gpus.size(); ++i) {
        if (i > 0) gpus_arr += ",";
        JsonBuilder gb;
        gb.begin_object();
        gb.field_int("index", rep.hw.gpus[i].index);
        gb.field_str("name", rep.hw.gpus[i].name);
        gb.field_int("memory_total_mib", rep.hw.gpus[i].memory_total_mib);
        gb.field_int("memory_free_mib", rep.hw.gpus[i].memory_free_mib);
        gb.field_str("compute_cap", rep.hw.gpus[i].compute_cap);
        gb.field_str("driver_version", rep.hw.gpus[i].driver_version);
        gb.field_bool("is_p100", rep.hw.gpus[i].is_p100);
        gb.end_object();
        gpus_arr += gb.str();
    }
    gpus_arr += "]";
    hwb.field_raw("gpus", gpus_arr);
    hwb.field_str("nvcc_path", rep.hw.nvcc_path);
    hwb.field_str("cuda_version", rep.hw.cuda_version);
    hwb.field_bool("cuda_sm60_capable", rep.hw.cuda_sm60_capable);
    hwb.field_bool("cmake", rep.hw.has_cmake);
    hwb.field_bool("ninja", rep.hw.has_ninja);
    hwb.field_bool("gcc14", rep.hw.has_gcc14);
    hwb.field_bool("gxx14", rep.hw.has_gxx14);
    hwb.field_bool("python3", rep.hw.has_python3);
    hwb.field_str_array("missing_server_py_modules", rep.hw.missing_server_py_modules);
    hwb.field_bool("hub_port_20120_listening", rep.hw.hub_port_20120_listening);
    hwb.end_object();
    jb.field_raw("hardware", hwb.str());

    JsonBuilder pb;
    pb.begin_object();
    pb.field_str("config_file", xdg.config_file);
    pb.field_str("state_file", xdg.state_file);
    pb.field_str("log_file", xdg.log_file);
    pb.field_str("engine_bin", rep.paths.engine_bin);
    pb.field_str("engine_source", rep.paths.engine_source);
    pb.field_str("nemochonk_bin", rep.paths.nemochonk_bin);
    pb.field_str("gguf_bin", rep.paths.gguf_bin);
    pb.field_str("server_script", rep.paths.server_script);
    pb.end_object();
    jb.field_raw("paths", pb.str());

    std::string checks_arr = "[";
    for (size_t i = 0; i < rep.checks.size(); ++i) {
        if (i > 0) checks_arr += ",";
        JsonBuilder cb;
        cb.begin_object();
        cb.field_str("id", rep.checks[i].id);
        cb.field_str("status", rep.checks[i].status);
        cb.field_str("summary", rep.checks[i].summary);
        cb.field_str("detail", rep.checks[i].detail);
        cb.end_object();
        checks_arr += cb.str();
    }
    checks_arr += "]";
    jb.field_raw("checks", checks_arr);
    jb.end_object();
    std::printf("%s\n", jb.str().c_str());
}

DoctorReport build_doctor_report(const Config& cfg,
                                 bool cfg_existed,
                                 const std::string& cfg_load_err,
                                 const XdgPaths& xdg,
                                 const EnvMap& env) {
    DoctorReport rep;
    rep.hw = detect_hardware(cfg.general.python_bin);
    rep.paths = resolve_paths(cfg, LaunchOverrides{}, env, get_self_exe_path());

    auto add = [&](const std::string& id, const std::string& status, const std::string& summary, const std::string& detail = "") {
        rep.checks.push_back({id, status, summary, detail});
        if (status == "fail") ++rep.fail_count;
        if (status == "warn") ++rep.warn_count;
    };

    // CPU
    if (rep.hw.cpu_cores > 0) {
        std::string isa = rep.hw.has_avx512f ? "AVX-512F" : (rep.hw.has_avx2 ? "AVX2" : "baseline");
        add("cpu", "ok",
            rep.hw.cpu_model + " (" + std::to_string(rep.hw.cpu_cores) + " threads, " + isa + ")",
            rep.hw.has_avx2 ? "AVX2 CPU expert kernels supported" : "AVX2 not detected");
    } else {
        add("cpu", "warn", "could not parse /proc/cpuinfo", "");
    }

    // RAM / Swap
    if (rep.hw.ram_total_mib > 0) {
        std::string st = (rep.hw.ram_total_mib < 14000) ? "warn" : "ok";
        add("ram", st,
            std::to_string(rep.hw.ram_total_mib) + " MiB total, " + std::to_string(rep.hw.ram_available_mib) +
                " MiB available, swap " + std::to_string(rep.hw.swap_total_mib) + " MiB",
            "Target profile uses conservative memory budgets for 16 GB RAM hosts");
    } else {
        add("ram", "warn", "could not parse /proc/meminfo", "");
    }

    // GPU & Driver
    if (!rep.hw.gpus.empty()) {
        bool has_p100 = false;
        std::string desc;
        for (const auto& g : rep.hw.gpus) {
            if (g.is_p100) has_p100 = true;
            if (!desc.empty()) desc += "; ";
            desc += "[" + std::to_string(g.index) + "] " + g.name + " (cc " + g.compute_cap + ", " +
                    std::to_string(g.memory_total_mib) + " MiB, driver " + g.driver_version + ")";
        }
        add("gpu", has_p100 ? "ok" : "warn", desc,
            has_p100 ? "Tesla P100 (sm_60) detected" : "NVIDIA GPU detected, not cc 6.0 (P100 opt-in kernels only run on cc 6.0)");
    } else {
        std::string pci_note;
        for (const auto& pd : rep.hw.pci_nvidia_devices) {
            if (!pci_note.empty()) pci_note += "; ";
            pci_note += pd.slot + " " + pd.label;
        }
        add("gpu", "warn", "no active NVIDIA GPU reported by nvidia-smi",
            pci_note.empty() ? "GPU validation requires physical Tesla P100 hardware" : "PCI NVIDIA device(s): " + pci_note);
    }

    // libcuda
    add("libcuda", rep.hw.libcuda_available ? "ok" : "warn",
        rep.hw.libcuda_available ? "libcuda.so.1 loadable" : "libcuda.so.1 not found",
        "strata-optmus CLI does not link libcuda; required only when running CUDA engine on GPU");

    // CUDA toolkit
    if (rep.hw.cuda_sm60_capable) {
        add("cuda_toolkit", "ok", "CUDA " + rep.hw.cuda_version + " (" + rep.hw.nvcc_path + ")",
            "Supports sm_60 builds (-DSTRATA_EXPERIMENTAL_SM60=ON)");
    } else if (!rep.hw.nvcc_path.empty()) {
        add("cuda_toolkit", "warn", "CUDA " + rep.hw.cuda_version + " (" + rep.hw.nvcc_path + ") cannot build sm_60",
            "CUDA 13+ dropped Pascal sm_60; install CUDA 12.x (e.g. /opt/cuda-12.8) for Tesla P100 builds");
    } else {
        add("cuda_toolkit", "warn", "nvcc not found",
            "Required only for building the CUDA engine from source");
    }

    // Build tools
    {
        std::string missing;
        if (!rep.hw.has_cmake) missing += " cmake";
        if (!rep.hw.has_ninja) missing += " ninja";
        if (!rep.hw.has_gxx14) missing += " g++-14";
        add("build_tools", missing.empty() ? "ok" : "warn",
            missing.empty() ? "cmake, ninja, g++-14 available" : ("missing:" + missing),
            "g++-14 is recommended as host compiler with CUDA 12.8 on Arch Linux");
    }

    // Private files: the config can hold server.api_key and the logs/runconfig describe the running service.
    {
        std::string loose;
        auto want = [&](const std::string& path, int max_bits) {
            const int bits = path_mode_bits(path);
            if (bits >= 0 && (bits & ~max_bits & 0777) != 0) {
                char b[16];
                std::snprintf(b, sizeof b, "%04o", bits);
                loose += (loose.empty() ? "" : "; ") + path + " is " + b;
            }
        };
        for (const std::string* d : {&xdg.config_dir, &xdg.state_dir, &xdg.cache_dir}) want(*d, 0700);
        for (const std::string* f : {&xdg.config_file, &xdg.state_file, &xdg.runconfig_file, &xdg.log_file}) want(*f, 0600);
        if (loose.empty()) {
            add("private_files", "ok", "config, state and log files are private to this user", "");
        } else {
            add("private_files", "warn", "sensitive files are readable by other users",
                loose + " (run 'strata-optmus setup' or 'chmod go-rwx' to tighten; the CLI itself now writes 0600/0700)");
        }
    }

    // Engine binary
    if (!rep.paths.engine_bin.empty()) {
        add("engine_bin", "ok", rep.paths.engine_bin, "resolved via " + rep.paths.engine_source);
    } else {
        add("engine_bin", "warn", "strata-optmus-engine binary not found",
            "Build with CUDA 12.x + sm_60 or pass --engine-bin / STRATA_OPTMUS_ENGINE");
    }

    // Server script & Python packages
    if (!rep.paths.server_script.empty()) {
        if (rep.hw.missing_server_py_modules.empty()) {
            add("server_api", "ok", rep.paths.server_script, "all optional server.py Python packages present");
        } else {
            std::string m;
            for (size_t i = 0; i < rep.hw.missing_server_py_modules.size(); ++i) {
                if (i > 0) m += ", ";
                m += rep.hw.missing_server_py_modules[i];
            }
            add("server_api", "warn", rep.paths.server_script + " (missing Python packages: " + m + ")",
                "Direct --mode engine does not require these packages");
        }
    } else {
        add("server_api", "warn", "terminal/serve/server.py not found",
            "OpenAI-compatible server mode requires server.py; --mode engine still works");
    }

    // Config validity
    if (!cfg_load_err.empty()) {
        add("config", "fail", "invalid config.toml", cfg_load_err);
    } else {
        std::vector<std::string> c_errs, c_warns;
        validate_config(cfg, c_errs, c_warns);
        if (!c_errs.empty()) {
            add("config", "fail", c_errs.front(), xdg.config_file);
        } else if (!c_warns.empty()) {
            add("config", "warn", cfg_existed ? "config valid with warnings" : "using defaults (no config.toml yet)", c_warns.front());
        } else {
            add("config", "ok", cfg_existed ? ("valid: " + xdg.config_file) : "using conservative defaults (no config.toml yet)", "");
        }
    }

    // Hub port 20120 check (non-intrusive)
    if (rep.hw.hub_port_20120_listening) {
        add("hub_port_20120", "ok", "local LLM hub port 20120 is active (Optmus defaults to port " + std::to_string(kDefaultServerPort) + ")",
            "strata-optmus never occupies port 20120 automatically");
    } else {
        add("hub_port_20120", "ok", "port 20120 not listening (Optmus defaults to port " + std::to_string(kDefaultServerPort) + ")", "");
    }

    rep.ok = (rep.fail_count == 0);
    return rep;
}

int cmd_version(int argc, char** argv) {
    bool as_json = false;
    for (int i = 0; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") { print_subcommand_help("version"); return 0; }
        if (a == "--json") as_json = true;
        else { std::fprintf(stderr, "error: unknown option '%s'\n", a.c_str()); return rc_of(ExitCode::InvalidUsage); }
    }
    if (as_json) {
        JsonBuilder jb;
        jb.begin_object();
        jb.field_str("app", kAppName);
        jb.field_str("cli", kCliName);
        jb.field_str("version", kCliVersion);
        jb.field_str("strata_version", STRATA_OPTMUS_STRATA_VERSION);
        jb.field_str("commit", STRATA_OPTMUS_GIT_COMMIT);
        jb.field_str("backend", STRATA_OPTMUS_BACKEND);
        jb.field_str("geometry", STRATA_OPTMUS_COMPILED_GEOMETRY);
        jb.end_object();
        std::printf("%s\n", jb.str().c_str());
    } else {
        std::printf("%s (%s) %s\n", kAppName, kCliName, kCliVersion);
        std::printf("  base strata : %s\n", STRATA_OPTMUS_STRATA_VERSION);
        std::printf("  commit      : %s\n", STRATA_OPTMUS_GIT_COMMIT);
        std::printf("  backend     : %s\n", STRATA_OPTMUS_BACKEND);
        std::printf("  geometry    : %s\n", STRATA_OPTMUS_COMPILED_GEOMETRY);
    }
    return 0;
}

int cmd_setup(int argc, char** argv, const XdgPaths& xdg, const EnvMap& env) {
    bool write_cfg = false;
    bool force = false;
    bool dry_run = false;
    bool as_json = false;
    for (int i = 0; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") { print_subcommand_help("setup"); return 0; }
        else if (a == "--write-config") write_cfg = true;
        else if (a == "--force") force = true;
        else if (a == "--dry-run") dry_run = true;
        else if (a == "--json") as_json = true;
        else { std::fprintf(stderr, "error: unknown option '%s'\n", a.c_str()); return rc_of(ExitCode::InvalidUsage); }
    }

    Config cfg;
    bool cfg_existed = false;
    std::string cfg_err;
    load_config_file(xdg.config_file, cfg, cfg_existed, cfg_err);

    std::vector<std::string> actions;
    bool wrote_config = false;
    std::string io_err;

    auto maybe_mkdir = [&](const std::string& dir) -> bool {
        const bool existed_dir = file_exists(dir);
        if (!existed_dir) actions.push_back(std::string(dry_run ? "would create dir: " : "created dir: ") + dir);
        if (dry_run) return true;
        const int before = path_mode_bits(dir);
        if (!ensure_private_dir(dir, io_err)) return false;   // 0700, owned by this user; tightens an existing one
        if (existed_dir && before >= 0 && path_mode_bits(dir) != before) actions.push_back("restricted permissions: " + dir);
        return true;
    };

    if (!maybe_mkdir(xdg.config_dir) ||
        !maybe_mkdir(xdg.state_dir) ||
        !maybe_mkdir(xdg.state_dir + "/logs") ||
        !maybe_mkdir(xdg.cache_dir) ||
        !maybe_mkdir(xdg.bench_dir)) {
        if (as_json) {
            JsonBuilder jb;
            jb.begin_object();
            jb.field_bool("ok", false);
            jb.field_str("error", io_err);
            jb.end_object();
            std::printf("%s\n", jb.str().c_str());
        } else {
            std::fprintf(stderr, "error: %s\n", io_err.c_str());
        }
        return rc_of(ExitCode::RuntimeError);
    }

    if (write_cfg) {
        if (cfg_existed && !force) {
            actions.push_back("kept existing config (use --force to overwrite): " + xdg.config_file);
        } else {
            actions.push_back(std::string(dry_run ? "would write config: " : "wrote config: ") + xdg.config_file);
            if (!dry_run) {
                Config def = default_config();
                if (!save_config_file(xdg.config_file, def, io_err)) {
                    std::fprintf(stderr, "error: %s\n", io_err.c_str());
                    return rc_of(ExitCode::RuntimeError);
                }
                wrote_config = true;
                cfg = def;
                cfg_existed = true;
                cfg_err.clear();
            }
        }
    }

    DoctorReport rep = build_doctor_report(cfg, cfg_existed, cfg_err, xdg, env);

    if (as_json) {
        JsonBuilder jb;
        jb.begin_object();
        jb.field_bool("ok", rep.ok);
        jb.field_bool("dry_run", dry_run);
        jb.field_bool("wrote_config", wrote_config);
        jb.field_str("config_file", xdg.config_file);
        jb.field_str("state_dir", xdg.state_dir);
        jb.field_str("cache_dir", xdg.cache_dir);
        jb.field_str_array("actions", actions);
        jb.field_int("fail_count", rep.fail_count);
        jb.field_int("warn_count", rep.warn_count);
        jb.field_bool("gpu_available", !rep.hw.gpus.empty());
        jb.field_bool("cuda_sm60_capable", rep.hw.cuda_sm60_capable);
        jb.end_object();
        std::printf("%s\n", jb.str().c_str());
    } else {
        std::printf("%s setup (%s)\n", kAppName, dry_run ? "dry-run" : "complete");
        std::printf("  config dir : %s\n", xdg.config_dir.c_str());
        std::printf("  state dir  : %s\n", xdg.state_dir.c_str());
        std::printf("  cache dir  : %s\n", xdg.cache_dir.c_str());
        for (const auto& act : actions) std::printf("  - %s\n", act.c_str());
        std::printf("  checks     : %d failed, %d warnings\n", rep.fail_count, rep.warn_count);
        if (!write_cfg && !cfg_existed) {
            std::printf("  tip        : run 'strata-optmus setup --write-config' to create default config.toml\n");
        }
    }
    return rep.ok ? 0 : rc_of(ExitCode::CheckFailed);
}

int cmd_doctor(int argc, char** argv, const XdgPaths& xdg, const EnvMap& env) {
    bool strict = false;
    bool as_json = false;
    for (int i = 0; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") { print_subcommand_help("doctor"); return 0; }
        else if (a == "--strict") strict = true;
        else if (a == "--json") as_json = true;
        else { std::fprintf(stderr, "error: unknown option '%s'\n", a.c_str()); return rc_of(ExitCode::InvalidUsage); }
    }

    Config cfg;
    bool cfg_existed = false;
    std::string cfg_err;
    load_config_file(xdg.config_file, cfg, cfg_existed, cfg_err);

    DoctorReport rep = build_doctor_report(cfg, cfg_existed, cfg_err, xdg, env);
    if (as_json) {
        write_doctor_json(rep, xdg);
    } else {
        std::printf("%s doctor (%s, %s, commit %s)\n",
                    kAppName, STRATA_OPTMUS_BACKEND, STRATA_OPTMUS_COMPILED_GEOMETRY, STRATA_OPTMUS_GIT_COMMIT);
        for (const auto& c : rep.checks) {
            std::printf("  [%-4s] %-16s %s\n", c.status.c_str(), c.id.c_str(), c.summary.c_str());
            if (!c.detail.empty()) std::printf("         %s\n", c.detail.c_str());
        }
        std::printf("Summary: %d fail, %d warn\n", rep.fail_count, rep.warn_count);
    }
    if (rep.fail_count > 0) return rc_of(ExitCode::CheckFailed);
    if (strict && (rep.warn_count > 0 || rep.hw.gpus.empty())) return rc_of(ExitCode::CheckFailed);
    return 0;
}

int cmd_config(int argc, char** argv, const XdgPaths& xdg) {
    if (argc == 0 || std::string(argv[0]) == "-h" || std::string(argv[0]) == "--help") {
        print_subcommand_help("config");
        return 0;
    }
    const std::string sub = argv[0];
    bool as_json = false;
    bool force = false;
    bool dry_run = false;
    std::vector<std::string> pos;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") { print_subcommand_help("config"); return 0; }
        else if (a == "--json") as_json = true;
        else if (a == "--force") force = true;
        else if (a == "--dry-run") dry_run = true;
        else if (!a.empty() && a[0] == '-' && sub != "set") {
            std::fprintf(stderr, "error: unknown option '%s'\n", a.c_str());
            return rc_of(ExitCode::InvalidUsage);
        } else {
            pos.push_back(a);
        }
    }

    if (sub == "path") {
        if (as_json) {
            JsonBuilder jb;
            jb.begin_object();
            jb.field_str("config_dir", xdg.config_dir);
            jb.field_str("config_file", xdg.config_file);
            jb.field_str("state_dir", xdg.state_dir);
            jb.field_str("state_file", xdg.state_file);
            jb.field_str("runconfig_file", xdg.runconfig_file);
            jb.field_str("log_file", xdg.log_file);
            jb.field_str("cache_dir", xdg.cache_dir);
            jb.field_str("bench_dir", xdg.bench_dir);
            jb.end_object();
            std::printf("%s\n", jb.str().c_str());
        } else {
            std::printf("config : %s\nstate  : %s\nlog    : %s\ncache  : %s\n",
                        xdg.config_file.c_str(), xdg.state_file.c_str(),
                        xdg.log_file.c_str(), xdg.cache_dir.c_str());
        }
        return 0;
    }

    if (sub == "keys") {
        auto keys = list_config_keys();
        if (as_json) {
            JsonBuilder jb;
            jb.begin_object();
            jb.field_str_array("keys", keys);
            jb.end_object();
            std::printf("%s\n", jb.str().c_str());
        } else {
            for (const auto& k : keys) std::printf("%s\n", k.c_str());
        }
        return 0;
    }

    if (sub == "init") {
        bool exists = file_exists(xdg.config_file);
        if (exists && !force) {
            std::fprintf(stderr, "error: '%s' already exists (use --force to overwrite)\n", xdg.config_file.c_str());
            return rc_of(ExitCode::RuntimeError);
        }
        if (dry_run) {
            std::printf("dry-run: would write default config to %s\n", xdg.config_file.c_str());
            return 0;
        }
        std::string err;
        if (!save_config_file(xdg.config_file, default_config(), err)) {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return rc_of(ExitCode::RuntimeError);
        }
        if (as_json) {
            JsonBuilder jb;
            jb.begin_object();
            jb.field_bool("ok", true);
            jb.field_str("config_file", xdg.config_file);
            jb.end_object();
            std::printf("%s\n", jb.str().c_str());
        } else {
            std::printf("wrote default config to %s\n", xdg.config_file.c_str());
        }
        return 0;
    }

    Config cfg;
    bool existed = false;
    std::string err;
    if (!load_config_file(xdg.config_file, cfg, existed, err)) {
        if (as_json) {
            JsonBuilder jb;
            jb.begin_object();
            jb.field_bool("ok", false);
            jb.field_str("error", err);
            jb.field_str("config_file", xdg.config_file);
            jb.end_object();
            std::printf("%s\n", jb.str().c_str());
        } else {
            std::fprintf(stderr, "error: %s: %s\n", xdg.config_file.c_str(), err.c_str());
        }
        return rc_of(ExitCode::InvalidUsage);
    }

    if (sub == "show") {
        if (as_json) {
            std::map<std::string, std::string> kv;
            for (const auto& k : list_config_keys()) {
                std::string v, gerr;
                config_get(cfg, k, v, gerr);
                if (k == "server.api_key" && !v.empty()) v = "<redacted>";   // 'config get server.api_key' prints it on request
                kv[k] = v;
            }
            JsonBuilder jb;
            jb.begin_object();
            jb.field_str("config_file", xdg.config_file);
            jb.field_bool("exists", existed);
            jb.field_str_map("values", kv);
            jb.end_object();
            std::printf("%s\n", jb.str().c_str());
        } else {
            Config shown = cfg;
            if (!shown.server.api_key.empty()) shown.server.api_key = "<redacted>";
            std::printf("# file: %s (%s)\n%s",
                        xdg.config_file.c_str(), existed ? "loaded" : "defaults",
                        serialize_config_toml(shown).c_str());
        }
        return 0;
    }

    if (sub == "validate") {
        std::vector<std::string> errs, warns;
        bool ok = validate_config(cfg, errs, warns);
        if (as_json) {
            JsonBuilder jb;
            jb.begin_object();
            jb.field_bool("ok", ok);
            jb.field_str("config_file", xdg.config_file);
            jb.field_bool("exists", existed);
            jb.field_str_array("errors", errs);
            jb.field_str_array("warnings", warns);
            jb.end_object();
            std::printf("%s\n", jb.str().c_str());
        } else {
            std::printf("%s: %s\n", xdg.config_file.c_str(), ok ? "valid" : "INVALID");
            for (const auto& e : errs) std::fprintf(stderr, "  ERROR: %s\n", e.c_str());
            for (const auto& w : warns) std::printf("  WARN : %s\n", w.c_str());
        }
        return ok ? 0 : rc_of(ExitCode::InvalidUsage);
    }

    if (sub == "get") {
        if (pos.size() != 1) {
            std::fprintf(stderr, "error: usage: strata-optmus config get KEY\n");
            return rc_of(ExitCode::InvalidUsage);
        }
        std::string v;
        if (!config_get(cfg, pos[0], v, err)) {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return rc_of(ExitCode::InvalidUsage);
        }
        if (as_json) {
            JsonBuilder jb;
            jb.begin_object();
            jb.field_str("key", pos[0]);
            jb.field_str("value", v);
            jb.end_object();
            std::printf("%s\n", jb.str().c_str());
        } else {
            std::printf("%s\n", v.c_str());
        }
        return 0;
    }

    if (sub == "set") {
        if (pos.size() != 2) {
            std::fprintf(stderr, "error: usage: strata-optmus config set KEY VALUE\n");
            return rc_of(ExitCode::InvalidUsage);
        }
        if (!config_set(cfg, pos[0], pos[1], err)) {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return rc_of(ExitCode::InvalidUsage);
        }
        if (!dry_run && !save_config_file(xdg.config_file, cfg, err)) {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return rc_of(ExitCode::RuntimeError);
        }
        std::string norm_val;
        std::string gerr;
        config_get(cfg, pos[0], norm_val, gerr);
        // The value was just written to the private config file; never echo a credential back (scrollback, CI logs, agent context).
        if (is_secret_name(pos[0]) && !norm_val.empty()) norm_val = "<redacted>";
        if (as_json) {
            JsonBuilder jb;
            jb.begin_object();
            jb.field_bool("ok", true);
            jb.field_bool("dry_run", dry_run);
            jb.field_str("key", pos[0]);
            jb.field_str("value", norm_val);
            jb.field_str("config_file", xdg.config_file);
            jb.end_object();
            std::printf("%s\n", jb.str().c_str());
        } else {
            std::printf("%s%s = %s\n", dry_run ? "dry-run: would set " : "", pos[0].c_str(), norm_val.c_str());
        }
        return 0;
    }

    if (sub == "unset") {
        if (pos.size() != 1) {
            std::fprintf(stderr, "error: usage: strata-optmus config unset KEY\n");
            return rc_of(ExitCode::InvalidUsage);
        }
        if (!config_unset(cfg, pos[0], err)) {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return rc_of(ExitCode::InvalidUsage);
        }
        if (!dry_run && !save_config_file(xdg.config_file, cfg, err)) {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return rc_of(ExitCode::RuntimeError);
        }
        std::string def_val, gerr;
        config_get(cfg, pos[0], def_val, gerr);
        if (as_json) {
            JsonBuilder jb;
            jb.begin_object();
            jb.field_bool("ok", true);
            jb.field_bool("dry_run", dry_run);
            jb.field_str("key", pos[0]);
            jb.field_str("value", def_val);
            jb.end_object();
            std::printf("%s\n", jb.str().c_str());
        } else {
            std::printf("%sreset %s = %s\n", dry_run ? "dry-run: would " : "", pos[0].c_str(), def_val.c_str());
        }
        return 0;
    }

    std::fprintf(stderr, "error: unknown config subcommand '%s'\n", sub.c_str());
    return rc_of(ExitCode::InvalidUsage);
}

// The API key must never be echoed by the CLI itself (dry-run, --json, config show): mask secret-looking values.
std::vector<std::string> redact_argv(const std::vector<std::string>& argv) {
    std::vector<std::string> out = argv;
    for (size_t i = 0; i < out.size(); ++i) {
        if (out[i].rfind("--api-key=", 0) == 0) {
            out[i] = "--api-key=<redacted>";
        } else if (is_secret_name(out[i]) && out[i].rfind("--", 0) == 0 && i + 1 < out.size()) {
            out[++i] = "<redacted>";
        }
    }
    return out;
}

EnvMap redact_env(const EnvMap& env) {
    EnvMap out = env;
    for (auto& kv : out) {
        if (is_secret_name(kv.first) && !kv.second.empty()) kv.second = "<redacted>";
    }
    return out;
}

int cmd_launch(int argc, char** argv, const XdgPaths& xdg, const EnvMap& env) {
    LaunchOverrides ov;
    bool foreground = false;
    bool background = false;
    bool dry_run = false;
    bool allow_root = false;
    bool as_json = false;
    bool ok = true;

    for (int i = 0; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--") {
            for (int j = i + 1; j < argc; ++j) ov.extra_args.push_back(argv[j]);
            break;
        }
        if (a == "-h" || a == "--help") { print_subcommand_help("launch"); return 0; }
        else if (a == "--foreground") foreground = true;
        else if (a == "--background") background = true;
        else if (a == "--dry-run") dry_run = true;
        else if (a == "--allow-root") allow_root = true;
        else if (a == "--json") as_json = true;
        else if (a == "--profile") { ov.has_profile = true; ov.profile = require_arg(argc, argv, i, "--profile", ok); }
        else if (a == "--mode") { ov.has_mode = true; ov.mode = require_arg(argc, argv, i, "--mode", ok); }
        else if (a == "--engine-bin") { ov.has_engine_bin = true; ov.engine_bin = require_arg(argc, argv, i, "--engine-bin", ok); }
        else if (a == "--server-script") { ov.has_server_script = true; ov.server_script = require_arg(argc, argv, i, "--server-script", ok); }
        else if (a == "--python") { ov.has_python_bin = true; ov.python_bin = require_arg(argc, argv, i, "--python", ok); }
        else if (a == "--model") { ov.has_model = true; ov.model = require_arg(argc, argv, i, "--model", ok); }
        else if (a == "--pack") { ov.has_pack_dir = true; ov.pack_dir = require_arg(argc, argv, i, "--pack", ok); }
        else if (a == "--tokenizer") { ov.has_tokenizer_dir = true; ov.tokenizer_dir = require_arg(argc, argv, i, "--tokenizer", ok); }
        else if (a == "--mtp") { ov.has_mtp_dir = true; ov.mtp_dir = require_arg(argc, argv, i, "--mtp", ok); }
        else if (a == "--model-name") { ov.has_model_name = true; ov.model_name = require_arg(argc, argv, i, "--model-name", ok); }
        else if (a == "--gpu") { ov.has_gpu = true; ov.gpu = require_arg(argc, argv, i, "--gpu", ok); }
        else if (a == "--context") {
            ov.has_context_size = true;
            std::string s = require_arg(argc, argv, i, "--context", ok);
            if (ok && !parse_i64_arg(s, "--context", ov.context_size)) return rc_of(ExitCode::InvalidUsage);
        } else if (a == "--kv") { ov.has_kv_cache = true; ov.kv_cache = require_arg(argc, argv, i, "--kv", ok); }
        else if (a == "--kv-grow") { ov.has_kv_grow = true; ov.kv_grow = true; }
        else if (a == "--no-kv-grow") { ov.has_kv_grow = true; ov.kv_grow = false; }
        else if (a == "--vram-reserve-mib") {
            ov.has_vram_reserve_mib = true;
            std::string s = require_arg(argc, argv, i, "--vram-reserve-mib", ok);
            if (ok && !parse_int_arg(s, "--vram-reserve-mib", ov.vram_reserve_mib)) return rc_of(ExitCode::InvalidUsage);
        } else if (a == "--ram-keep-gib") {
            ov.has_ram_keep_gib = true;
            std::string s = require_arg(argc, argv, i, "--ram-keep-gib", ok);
            if (ok && !parse_double_arg(s, "--ram-keep-gib", ov.ram_keep_gib)) return rc_of(ExitCode::InvalidUsage);
        } else if (a == "--resident-budget-gib") {
            ov.has_resident_budget_gib = true;
            std::string s = require_arg(argc, argv, i, "--resident-budget-gib", ok);
            if (ok && !parse_double_arg(s, "--resident-budget-gib", ov.resident_budget_gib)) return rc_of(ExitCode::InvalidUsage);
        } else if (a == "--expert-cache") { ov.has_expert_cache = true; ov.expert_cache = require_arg(argc, argv, i, "--expert-cache", ok); }
        else if (a == "--conversation-cache-mib") {
            ov.has_conversation_cache_mib = true;
            std::string s = require_arg(argc, argv, i, "--conversation-cache-mib", ok);
            if (ok && !parse_i64_arg(s, "--conversation-cache-mib", ov.conversation_cache_mib)) return rc_of(ExitCode::InvalidUsage);
        } else if (a == "--conversation-cache-slots") {
            ov.has_conversation_cache_slots = true;
            std::string s = require_arg(argc, argv, i, "--conversation-cache-slots", ok);
            if (ok && !parse_int_arg(s, "--conversation-cache-slots", ov.conversation_cache_slots)) return rc_of(ExitCode::InvalidUsage);
        } else if (a == "--host") { ov.has_host = true; ov.host = require_arg(argc, argv, i, "--host", ok); }
        else if (a == "--port") {
            ov.has_port = true;
            std::string s = require_arg(argc, argv, i, "--port", ok);
            if (ok && !parse_int_arg(s, "--port", ov.port)) return rc_of(ExitCode::InvalidUsage);
        } else if (a == "--api-key") { ov.has_api_key = true; ov.api_key = require_arg(argc, argv, i, "--api-key", ok); }
        else if (a == "--idle-unload") {
            ov.has_idle_unload_s = true;
            std::string s = require_arg(argc, argv, i, "--idle-unload", ok);
            if (ok && !parse_double_arg(s, "--idle-unload", ov.idle_unload_s)) return rc_of(ExitCode::InvalidUsage);
        } else if (a == "--lazy") { ov.has_lazy_load = true; ov.lazy_load = true; }
        else if (a == "--no-offline") { ov.has_offline = true; ov.offline = false; }
        else if (a == "--kernel") { ov.has_kernel = true; ov.kernel = require_arg(argc, argv, i, "--kernel", ok); }
        else if (a == "--smem-grid") {
            ov.has_smem_grid = true;
            std::string s = require_arg(argc, argv, i, "--smem-grid", ok);
            if (ok && !parse_int_arg(s, "--smem-grid", ov.smem_grid)) return rc_of(ExitCode::InvalidUsage);
        } else if (a == "--smem-signs") {
            ov.has_smem_signs = true;
            std::string s = require_arg(argc, argv, i, "--smem-signs", ok);
            if (ok && !parse_int_arg(s, "--smem-signs", ov.smem_signs)) return rc_of(ExitCode::InvalidUsage);
        } else if (a == "--prefill-fast") { ov.has_prefill_fast = true; ov.prefill_fast = true; }
        else if (a == "--no-prefill-fast") { ov.has_prefill_fast = true; ov.prefill_fast = false; }
        else if (a == "--half2-prefill") { ov.has_half2_prefill = true; ov.half2_prefill = true; }
        else if (a == "--no-half2-prefill") { ov.has_half2_prefill = true; ov.half2_prefill = false; }
        else if (a == "--hgemm-sm60") {
            ov.has_hgemm_sm60 = true;
            std::string s = require_arg(argc, argv, i, "--hgemm-sm60", ok);
            if (ok && !parse_int_arg(s, "--hgemm-sm60", ov.hgemm_sm60)) return rc_of(ExitCode::InvalidUsage);
        } else if (a == "--attn-hfma2") { ov.has_attn_hfma2 = true; ov.attn_hfma2 = true; }
        else if (a == "--scores-hfma2") { ov.has_scores_hfma2 = true; ov.scores_hfma2 = true; }
        else if (a == "--q8-hfma2") { ov.has_q8_hfma2 = true; ov.q8_hfma2 = true; }
        else if (a == "--gr-q8") { ov.has_gr_q8_sm60 = true; ov.gr_q8_sm60 = true; }
        else if (a == "--no-gr-q8") { ov.has_gr_q8_sm60 = true; ov.gr_q8_sm60 = false; }
        else if (a == "--mtp-hc-q8") { ov.has_mtp_hc_q8 = true; ov.mtp_hc_q8 = true; }
        else if (a == "--mtp-penalty") { ov.has_mtp_penalty = true; ov.mtp_penalty = true; }
        else if (a == "--mtp-penalty-temp") {
            ov.has_mtp_penalty_temp = true;
            std::string s = require_arg(argc, argv, i, "--mtp-penalty-temp", ok);
            if (ok && !parse_double_arg(s, "--mtp-penalty-temp", ov.mtp_penalty_temp)) return rc_of(ExitCode::InvalidUsage);
        } else if (a == "--df2-hfma2") { ov.has_df2_hfma2 = true; ov.df2_hfma2 = true; }
        else if (a == "--df2-head-q4") { ov.has_df2_head_q4 = true; ov.df2_head_q4 = true; }
        else if (a == "--nvfp4-sm60") { ov.has_nvfp4_sm60 = true; ov.nvfp4_sm60 = require_arg(argc, argv, i, "--nvfp4-sm60", ok); }
        else if (a == "--nvfp4-avx2-packed") { ov.has_nvfp4_avx2_packed = true; ov.nvfp4_avx2_packed = true; }
        else if (a == "--kq256") { ov.has_kq256 = true; ov.kq256 = true; }
        else {
            std::fprintf(stderr, "error: unknown launch option '%s' (pass engine-specific flags after '--')\n", a.c_str());
            return rc_of(ExitCode::InvalidUsage);
        }
        if (!ok) return rc_of(ExitCode::InvalidUsage);
    }

    if (!dry_run && ::geteuid() == 0 && !allow_root) {
        std::fprintf(stderr, "error: refusing to launch as root (use a regular user, or pass --allow-root explicitly)\n");
        return rc_of(ExitCode::InvalidUsage);
    }

    Config cfg;
    bool existed = false;
    std::string err;
    if (!load_config_file(xdg.config_file, cfg, existed, err)) {
        std::fprintf(stderr, "error: %s: %s\n", xdg.config_file.c_str(), err.c_str());
        return rc_of(ExitCode::InvalidUsage);
    }

    ResolvedPaths paths = resolve_paths(cfg, ov, env, get_self_exe_path());
    LaunchSpec spec;
    if (!build_launch_spec(cfg, ov, env, xdg, paths, spec, err)) {
        const bool missing_bin = (err.find("not found") != std::string::npos);
        if (as_json) {
            JsonBuilder jb;
            jb.begin_object();
            jb.field_bool("ok", false);
            jb.field_str("error", err);
            jb.end_object();
            std::printf("%s\n", jb.str().c_str());
        } else {
            std::fprintf(stderr, "error: %s\n", err.c_str());
        }
        return rc_of(missing_bin ? ExitCode::MissingDependency : ExitCode::InvalidUsage);
    }

    // Refuse occupying an already-listening port in server/nemochonk modes (never kills other services!).
    if (!dry_run && (spec.mode == "server" || spec.mode == "nemochonk")) {
        if (is_tcp_port_listening(spec.host, spec.port, 120)) {
            std::string perr = "port " + std::to_string(spec.port) + " on " + spec.host +
                               " is already in use; choose another --port (never stops existing services)";
            if (as_json) {
                JsonBuilder jb;
                jb.begin_object();
                jb.field_bool("ok", false);
                jb.field_str("error", perr);
                jb.end_object();
                std::printf("%s\n", jb.str().c_str());
            } else {
                std::fprintf(stderr, "error: %s\n", perr.c_str());
            }
            return rc_of(ExitCode::ProcessStateError);
        }
    }

    if (foreground && background) {
        std::fprintf(stderr, "error: --foreground and --background are mutually exclusive\n");
        return rc_of(ExitCode::InvalidUsage);
    }
    // A one-shot engine run (no --serve) is a job, not a service: run it in the foreground so its output and exit
    // status reach the caller. A detached launch would report success before the engine even finished loading.
    const bool one_shot_engine = spec.mode == "engine" && !engine_args_have_flag(ov.extra_args, "--serve");
    if (one_shot_engine && !background) foreground = true;

    InstanceState st;
    ExitCode rc = launch_managed(spec, xdg, foreground, dry_run, st, err);
    if (rc != ExitCode::Ok) {
        if (as_json) {
            JsonBuilder jb;
            jb.begin_object();
            jb.field_bool("ok", false);
            jb.field_str("error", err);
            jb.end_object();
            std::printf("%s\n", jb.str().c_str());
        } else {
            std::fprintf(stderr, "error: %s\n", err.c_str());
        }
        return rc_of(rc);
    }

    if (as_json) {
        JsonBuilder jb;
        jb.begin_object();
        jb.field_bool("ok", true);
        jb.field_bool("dry_run", dry_run);
        jb.field_bool("foreground", foreground);
        jb.field_str("mode", spec.mode);
        jb.field_str("profile", spec.profile);
        jb.field_str("kernel_mode", spec.kernel_mode);
        jb.field_str("executable", spec.executable);
        jb.field_str("engine_bin", spec.engine_bin);
        jb.field_str_array("argv", redact_argv(spec.argv));
        jb.field_str_map("env", redact_env(spec.env));
        jb.field_str_array("unset_env", spec.unset_env);
        jb.field_str("host", spec.host);
        jb.field_int("port", spec.port);
        jb.field_int("pid", st.pid);
        jb.field_str("log_file", st.log_file);
        jb.field_str("state_file", xdg.state_file);
        if (spec.write_runconfig) {
            jb.field_str("runconfig_file", spec.runconfig_path);
        }
        jb.field_str_array("warnings", spec.warnings);
        jb.end_object();
        std::printf("%s\n", jb.str().c_str());
    } else if (dry_run) {
        std::printf("dry-run launch (%s, profile=%s, kernel=%s)\n",
                    spec.mode.c_str(), spec.profile.c_str(), spec.kernel_mode.c_str());
        std::printf("  executable : %s\n", spec.executable.c_str());
        std::printf("  engine     : %s\n", spec.engine_bin.c_str());
        std::printf("  argv       :");
        for (const auto& a : redact_argv(spec.argv)) std::printf(" %s", a.c_str());
        std::printf("\n");
        if (!spec.env.empty()) {
            std::printf("  env        :\n");
            for (const auto& kv : redact_env(spec.env)) std::printf("    %s=%s\n", kv.first.c_str(), kv.second.c_str());
        }
        for (const auto& w : spec.warnings) std::printf("  WARN       : %s\n", w.c_str());
    } else {
        std::printf("started %s (%s, PID %lld, profile=%s, kernel=%s)\n",
                    kAppName, spec.mode.c_str(), static_cast<long long>(st.pid),
                    spec.profile.c_str(), spec.kernel_mode.c_str());
        if (spec.mode == "server" || spec.mode == "nemochonk") {
            std::printf("  endpoint   : http://%s:%d/v1\n", spec.host.c_str(), spec.port);
        }
        if (!st.log_file.empty()) std::printf("  logs       : %s\n", st.log_file.c_str());
        for (const auto& w : spec.warnings) std::printf("  WARN       : %s\n", w.c_str());
    }
    return 0;
}

int cmd_stop(int argc, char** argv, const XdgPaths& xdg) {
    int timeout_sec = 15;
    bool force = false;
    bool dry_run = false;
    bool as_json = false;
    bool ok = true;

    for (int i = 0; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") { print_subcommand_help("stop"); return 0; }
        else if (a == "--force") force = true;
        else if (a == "--dry-run") dry_run = true;
        else if (a == "--json") as_json = true;
        else if (a == "--timeout") {
            std::string s = require_arg(argc, argv, i, "--timeout", ok);
            if (!ok || !parse_int_arg(s, "--timeout", timeout_sec) || timeout_sec < 1) {
                std::fprintf(stderr, "error: --timeout must be >= 1 second\n");
                return rc_of(ExitCode::InvalidUsage);
            }
        } else {
            std::fprintf(stderr, "error: unknown option '%s'\n", a.c_str());
            return rc_of(ExitCode::InvalidUsage);
        }
    }

    StopResult res;
    std::string err;
    ExitCode rc = stop_managed(xdg, timeout_sec, force, dry_run, res, err);
    if (as_json) {
        JsonBuilder jb;
        jb.begin_object();
        jb.field_bool("ok", rc == ExitCode::Ok);
        jb.field_bool("dry_run", dry_run);
        jb.field_bool("stopped", res.stopped);
        jb.field_bool("stale_cleaned", res.stale_cleaned);
        jb.field_bool("refused", res.refused);
        jb.field_bool("used_sigkill", res.used_sigkill);
        jb.field_int("pid", res.pid);
        jb.field_str("message", rc == ExitCode::Ok ? res.message : err);
        jb.end_object();
        std::printf("%s\n", jb.str().c_str());
    } else if (rc == ExitCode::Ok) {
        std::printf("%s\n", res.message.c_str());
    } else {
        std::fprintf(stderr, "error: %s\n", err.c_str());
    }
    return rc_of(rc);
}

int cmd_status(int argc, char** argv, const XdgPaths& xdg) {
    bool as_json = false;
    for (int i = 0; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") { print_subcommand_help("status"); return 0; }
        else if (a == "--json") as_json = true;
        else { std::fprintf(stderr, "error: unknown option '%s'\n", a.c_str()); return rc_of(ExitCode::InvalidUsage); }
    }

    InstanceState st;
    bool existed = false;
    std::string err;
    bool loaded = load_instance_state(xdg.state_file, st, existed, err);

    std::string state_label = "stopped";
    std::string detail = "no managed instance running";
    bool running = false;
    bool stale = false;
    int64_t rss_kib = 0;

    if (!loaded) {
        state_label = "error";
        detail = err;
    } else if (existed) {
        VerifyStatus vs = verify_managed_instance(st, detail);
        if (vs == VerifyStatus::RunningVerified) {
            state_label = "running";
            running = true;
            rss_kib = read_proc_rss_kib(static_cast<pid_t>(st.pid));
        } else if (vs == VerifyStatus::StalePidReused || vs == VerifyStatus::NotRunning) {
            state_label = "stale";
            stale = true;
        } else {
            state_label = "mismatch";
            stale = true;
        }
    }

    HardwareInfo hw = detect_hardware();

    if (as_json) {
        JsonBuilder jb;
        jb.begin_object();
        jb.field_str("state", state_label);
        jb.field_bool("running", running);
        jb.field_bool("stale", stale);
        jb.field_str("detail", detail);
        jb.field_int("pid", running ? st.pid : (existed ? st.pid : 0));
        jb.field_str("mode", st.mode);
        jb.field_str("profile", st.profile);
        jb.field_str("kernel_mode", st.kernel_mode);
        jb.field_str("host", st.host);
        jb.field_int("port", st.port);
        jb.field_int("rss_mib", rss_kib / 1024);
        jb.field_int("ram_total_mib", hw.ram_total_mib);
        jb.field_int("ram_available_mib", hw.ram_available_mib);
        jb.field_bool("gpu_available", !hw.gpus.empty());
        if (!hw.gpus.empty()) {
            JsonBuilder gb;
            gb.begin_object();
            gb.field_str("name", hw.gpus.front().name);
            gb.field_str("compute_cap", hw.gpus.front().compute_cap);
            gb.field_int("memory_total_mib", hw.gpus.front().memory_total_mib);
            gb.field_int("memory_free_mib", hw.gpus.front().memory_free_mib);
            gb.end_object();
            jb.field_raw("gpu", gb.str());
        } else {
            jb.field_null("gpu");
        }
        jb.field_bool("hub_port_20120_listening", hw.hub_port_20120_listening);
        jb.field_str("state_file", xdg.state_file);
        jb.field_str("log_file", existed ? st.log_file : xdg.log_file);
        jb.end_object();
        std::printf("%s\n", jb.str().c_str());
    } else {
        std::printf("%s status: %s\n", kAppName, state_label.c_str());
        std::printf("  detail : %s\n", detail.c_str());
        if (existed) {
            std::printf("  pid    : %lld\n", static_cast<long long>(st.pid));
            std::printf("  mode   : %s (profile=%s, kernel=%s)\n",
                        st.mode.c_str(), st.profile.c_str(), st.kernel_mode.c_str());
            if (st.port > 0) std::printf("  bind   : %s:%d\n", st.host.c_str(), st.port);
            if (running) std::printf("  rss    : %lld MiB\n", static_cast<long long>(rss_kib / 1024));
        }
        std::printf("  ram    : %lld / %lld MiB available\n",
                    static_cast<long long>(hw.ram_available_mib), static_cast<long long>(hw.ram_total_mib));
        if (!hw.gpus.empty()) {
            const auto& g = hw.gpus.front();
            std::printf("  gpu    : %s (cc %s, %lld / %lld MiB free)\n",
                        g.name.c_str(), g.compute_cap.c_str(),
                        static_cast<long long>(g.memory_free_mib), static_cast<long long>(g.memory_total_mib));
        } else {
            std::printf("  gpu    : none detected (CPU-only host)\n");
        }
        std::printf("  hub    : port 20120 %s\n", hw.hub_port_20120_listening ? "listening" : "not listening");
    }
    return 0;
}

namespace {

struct BenchRun {
    int run = 0;
    int pp = 0;
    int64_t prompt_tokens = 0;
    int exit_code = -1;
    std::string status = "not_run";  // ok | failed | timeout | no_metrics | not_run
    std::string note;
    double wall_ms = 0.0;
    int64_t max_rss_kib = 0;
    bool have_prefill = false, have_decode = false;
    double prefill_tps = 0.0, decode_tps = 0.0, ttft_ms = -1.0;
    int64_t prefill_tokens = 0, decode_tokens = 0;
    std::string hit_pct;  // nemochonk only
};

struct BenchCase {
    int pp = 0;
    std::string prompt_source;  // explicit-tokens | tokens-file | synthetic | engine-internal
    std::vector<int64_t> tokens;
    std::string tokens_file;  // set when the prompt is passed by file
    std::vector<std::string> argv;
    std::vector<BenchRun> runs;
};

std::string stats_json(const Stats& s) {
    JsonBuilder jb;
    jb.begin_object();
    jb.field_int("n", s.n);
    jb.field_double("mean", s.mean, 3);
    jb.field_double("min", s.min, 3);
    jb.field_double("max", s.max, 3);
    jb.field_double("stddev", s.stddev, 3);
    jb.end_object();
    return jb.str();
}

std::string run_json(const BenchRun& r, bool nemo) {
    JsonBuilder jb;
    jb.begin_object();
    jb.field_int("run", r.run);
    jb.field_str("status", r.status);
    jb.field_int("exit_code", r.exit_code);
    if (!r.note.empty()) jb.field_str("note", r.note);
    jb.field_double("wall_ms", r.wall_ms, 1);
    jb.field_int("max_rss_mib", r.max_rss_kib / 1024);
    if (r.have_prefill) {
        jb.field_int("prefill_tokens", r.prefill_tokens);
        jb.field_double("prefill_tps", r.prefill_tps, 2);
    } else {
        jb.field_null("prefill_tps");
    }
    if (r.ttft_ms >= 0.0) jb.field_double("ttft_ms", r.ttft_ms, 1);
    if (r.have_decode) {
        jb.field_int("decode_tokens", r.decode_tokens);
        jb.field_double("decode_tps", r.decode_tps, 2);
    } else {
        jb.field_null("decode_tps");
    }
    if (nemo && !r.hit_pct.empty()) jb.field_str("vram_expert_hit_pct", r.hit_pct);
    jb.end_object();
    return jb.str();
}

bool is_safe_word(const std::string& s) {
    if (s.empty() || s.size() > 32) return false;
    for (char c : s) {
        if (!std::isalnum(static_cast<unsigned char>(c)) && c != '_' && c != '.' && c != '-') return false;
    }
    return s[0] != '-';
}

}  // namespace

int cmd_benchmark(int argc, char** argv, const XdgPaths& xdg, const EnvMap& env) {
    std::string suite = "engine";
    std::string model, kernel = "default", pp_csv, kv_override, engine_bin_override, cpu_bench_bin;
    std::string tokens_csv, tokens_file;
    bool have_pp = false, have_tokens = false, have_tokens_file = false, have_context = false, have_kv = false;
    int tg = 128, repeats = 1, timeout_s = 900;
    int64_t context_override = 0;
    std::string save_path;
    bool dry_run = false, as_json = false, allow_no_gpu = false, ok = true;
    std::vector<std::string> extra;

    auto bad = [&](const std::string& msg) {
        std::fprintf(stderr, "error: %s\n", msg.c_str());
        return rc_of(ExitCode::InvalidUsage);
    };

    for (int i = 0; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--") {
            for (int j = i + 1; j < argc; ++j) extra.push_back(argv[j]);
            break;
        }
        if (a == "-h" || a == "--help") { print_subcommand_help("benchmark"); return 0; }
        else if (a == "--suite") suite = require_arg(argc, argv, i, "--suite", ok);
        else if (a == "--model") model = require_arg(argc, argv, i, "--model", ok);
        else if (a == "--kernel") kernel = require_arg(argc, argv, i, "--kernel", ok);
        else if (a == "--engine-bin") engine_bin_override = require_arg(argc, argv, i, "--engine-bin", ok);
        else if (a == "--cpu-bench-bin") cpu_bench_bin = require_arg(argc, argv, i, "--cpu-bench-bin", ok);
        else if (a == "--pp") { pp_csv = require_arg(argc, argv, i, "--pp", ok); have_pp = true; }
        else if (a == "--tokens") { tokens_csv = require_arg(argc, argv, i, "--tokens", ok); have_tokens = true; }
        else if (a == "--tokens-file") { tokens_file = require_arg(argc, argv, i, "--tokens-file", ok); have_tokens_file = true; }
        else if (a == "--kv") { kv_override = require_arg(argc, argv, i, "--kv", ok); have_kv = true; }
        else if (a == "--context") {
            std::string s = require_arg(argc, argv, i, "--context", ok);
            if (!ok || !parse_i64_arg(s, "--context", context_override) || context_override < 2) return rc_of(ExitCode::InvalidUsage);
            have_context = true;
        } else if (a == "--tg") {
            std::string s = require_arg(argc, argv, i, "--tg", ok);
            if (!ok || !parse_int_arg(s, "--tg", tg) || tg < 1 || tg > 1000000) return bad("--tg must be 1..1000000");
        } else if (a == "--repeats") {
            std::string s = require_arg(argc, argv, i, "--repeats", ok);
            if (!ok || !parse_int_arg(s, "--repeats", repeats) || repeats < 1 || repeats > 100) return bad("--repeats must be 1..100");
        } else if (a == "--timeout") {
            std::string s = require_arg(argc, argv, i, "--timeout", ok);
            if (!ok || !parse_int_arg(s, "--timeout", timeout_s) || timeout_s < 1 || timeout_s > 86400) return bad("--timeout must be 1..86400 seconds");
        } else if (a == "--save") save_path = require_arg(argc, argv, i, "--save", ok);
        else if (a == "--dry-run") dry_run = true;
        else if (a == "--allow-no-gpu") allow_no_gpu = true;
        else if (a == "--json") as_json = true;
        else { std::fprintf(stderr, "error: unknown option '%s'\n", a.c_str()); return rc_of(ExitCode::InvalidUsage); }
        if (!ok) return rc_of(ExitCode::InvalidUsage);
    }

    // ---- Validation: nothing starts on invalid input -------------------------------------------------------
    if (suite != "cpu" && suite != "engine" && suite != "nemochonk") return bad("--suite must be cpu, engine, or nemochonk");
    BenchEnv benv;
    {
        std::string e;
        if (!build_bench_env(kernel, env, benv, e)) return bad("--kernel must be default, xmad, or hfma2");
    }
    if (have_tokens && have_tokens_file) return bad("supply --tokens or --tokens-file, not both");
    const bool explicit_prompt = have_tokens || have_tokens_file;
    if (explicit_prompt && suite != "engine") return bad("--tokens/--tokens-file are only valid for --suite engine (nemochonk builds its own prompts)");
    if (explicit_prompt && have_pp) return bad("--pp cannot be combined with --tokens/--tokens-file: the prompt length is the number of token ids given");
    if (suite == "cpu" && (have_pp || have_kv || have_context)) return bad("--pp/--kv/--context do not apply to --suite cpu");
    if (have_kv && !is_safe_word(kv_override)) return bad("--kv value is not valid");
    for (const auto& x : extra) {
        static const char* kControlled[] = {"--tokens", "--tokens-file", "--max-new", "--native", "--model", "--serve",
                                            "--stats", "--bench", "--pp", "--tg", "--repeats"};
        for (const char* c : kControlled) {
            if (x == c) return bad("'" + x + "' is controlled by 'benchmark' and cannot be passed after '--'; use the matching benchmark option");
        }
    }

    Config cfg;
    bool existed = false;
    std::string cfg_err;
    if (!load_config_file(xdg.config_file, cfg, existed, cfg_err)) {
        // A broken config.toml used to be ignored silently and the benchmark ran on defaults: results would then not
        // match what `launch` runs. Fail like launch/config do (exit 2) and say where.
        if (as_json) {
            JsonBuilder jb;
            jb.begin_object();
            jb.field_bool("ok", false);
            jb.field_str("error", cfg_err);
            jb.field_str("config_file", xdg.config_file);
            jb.end_object();
            std::printf("%s\n", jb.str().c_str());
        } else {
            std::fprintf(stderr, "error: %s: %s\n", xdg.config_file.c_str(), cfg_err.c_str());
        }
        return rc_of(ExitCode::InvalidUsage);
    }

    std::vector<int64_t> explicit_tokens;
    std::string tokens_err;
    if (have_tokens && !parse_token_list(tokens_csv, explicit_tokens, tokens_err)) return bad("--tokens: " + tokens_err);
    if (have_tokens_file && !load_token_file(tokens_file, explicit_tokens, tokens_err)) return bad("--tokens-file: " + tokens_err);

    std::vector<int> pp_list;
    if (!explicit_prompt && suite != "cpu") {
        std::string e;
        if (!parse_pp_list(have_pp ? pp_csv : "512,2048", pp_list, e)) return bad(e);
    }
    if (explicit_prompt) pp_list = {static_cast<int>(explicit_tokens.size())};

    if (model.empty()) model = cfg.model.path;
    const int64_t context = have_context ? context_override : cfg.hardware.context_size;
    const std::string kv = have_kv ? kv_override : cfg.hardware.kv_cache;
    if (suite != "cpu") {
        int64_t need = 0;
        for (int p : pp_list) need = std::max<int64_t>(need, static_cast<int64_t>(p) + tg);
        if (need > context) {
            return bad("context " + std::to_string(context) + " is too small for prefill+decode " + std::to_string(need) +
                       " tokens; raise --context or lower --pp/--tg");
        }
    }

    HardwareInfo hw = detect_hardware(cfg.general.python_bin);
    LaunchOverrides ov;
    if (!engine_bin_override.empty()) { ov.has_engine_bin = true; ov.engine_bin = engine_bin_override; }
    ResolvedPaths paths = resolve_paths(cfg, ov, env, get_self_exe_path());

    std::vector<std::string> warnings;
    if (suite != "cpu" && model.empty()) {
        if (!dry_run) return bad("--model is required (or set model.path in config.toml)");
        warnings.push_back("no --model given; the plan omits it");
    }
    if (suite != "cpu" && !model.empty() && !dry_run) {
        std::error_code ec;
        if (suite == "nemochonk") {
            // strata-nemochonk-p100 takes a Safetensors directory, a GGUF directory or a GGUF shard
            if (!std::filesystem::is_directory(model, ec) && !std::filesystem::is_regular_file(model, ec)) {
                return bad("model '" + model + "' is neither a readable file nor a directory");
            }
        } else if (!std::filesystem::is_regular_file(model, ec)) {
            return bad("model '" + model + "' is not a readable file");
        }
    }
    if (suite == "cpu") {
        if (cpu_bench_bin.empty()) {
            return bad("--suite cpu needs --cpu-bench-bin PATH: this tree has no stock CPU benchmark executable, and unit tests (*_test) are functional checks, not benchmarks");
        }
        const std::string base = std::filesystem::path(cpu_bench_bin).filename().string();
        if (base.size() >= 5 && base.compare(base.size() - 5, 5, "_test") == 0) {
            return bad("'" + base + "' is a functional test, not a benchmark; refusing to report it as a performance measurement");
        }
    }

    // Effective runtime configuration, identical to what `launch` hands the engine (hardware.* from config.toml).
    // (both `--flag value` and `--flag=value` count as the user's own setting, NEW-05)
    auto has_flag = [&](const char* f) {
        const std::string name(f), eq = name + "=";
        for (const auto& x : extra)
            if (x == name || x.compare(0, eq.size(), eq) == 0) return true;
        return false;
    };
    std::vector<std::string> cfg_engine_args;   // flags derived from config.toml; an explicit flag after '--' replaces them
    std::vector<std::string> cfg_nemo_args;
    if (!cfg.hardware.gpu.empty() && !has_flag("--gpu")) { cfg_engine_args.push_back("--gpu"); cfg_engine_args.push_back(cfg.hardware.gpu); }
    if (!has_flag("--vram-reserve-mib")) { cfg_engine_args.push_back("--vram-reserve-mib"); cfg_engine_args.push_back(std::to_string(cfg.hardware.vram_reserve_mib)); }
    if (cfg.hardware.ram_keep_gib > 0.0 && !has_flag("--ram-keep-gib")) { cfg_engine_args.push_back("--ram-keep-gib"); cfg_engine_args.push_back(format_gib(cfg.hardware.ram_keep_gib)); }
    if (cfg.hardware.resident_budget_gib > 0.0 && !has_flag("--resident-budget-gib")) { cfg_engine_args.push_back("--resident-budget-gib"); cfg_engine_args.push_back(format_gib(cfg.hardware.resident_budget_gib)); }
    if (!has_flag("--expert-cache")) { cfg_engine_args.push_back("--expert-cache"); cfg_engine_args.push_back(cfg.hardware.expert_cache); }
    if (!cfg.hardware.gpu.empty() && !has_flag("--gpu-ids")) { cfg_nemo_args.push_back("--gpu-ids"); cfg_nemo_args.push_back(cfg.hardware.gpu); }
    if (!has_flag("--vram-reserve-gb")) { cfg_nemo_args.push_back("--vram-reserve-gb"); cfg_nemo_args.push_back(format_gib(static_cast<double>(cfg.hardware.vram_reserve_mib) / 1024.0)); }

    // ---- Plan -----------------------------------------------------------------------------------------------
    std::string nemo_exe;
    const std::string engine_exe = !paths.engine_bin.empty() ? paths.engine_bin : "strata-optmus-engine";
    std::vector<BenchCase> cases;
    const std::string run_tag = std::to_string(static_cast<long long>(::getpid())) + "-" +
                                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    if (suite == "engine") {
        for (int p : pp_list) {
            BenchCase c;
            c.pp = p;
            if (explicit_prompt) {
                c.tokens = explicit_tokens;
                c.prompt_source = have_tokens_file ? "tokens-file" : "explicit-tokens";
            } else {
                c.tokens = synth_prompt(p);
                c.prompt_source = "synthetic";
            }
            const std::string csv = join_tokens(c.tokens);
            c.argv = {engine_exe};
            if (!model.empty()) { c.argv.push_back("--native"); c.argv.push_back(model); }
            if (csv.size() <= 4096) {
                c.argv.push_back("--tokens");
                c.argv.push_back(csv);
            } else {
                // unique per process and per case: two benchmarks in parallel (or a leftover file) never collide
                c.tokens_file = xdg.bench_dir + "/prompts/" + (explicit_prompt ? "explicit" : "synthetic-pp" + std::to_string(p)) + "-" +
                                run_tag + ".tokens";
                c.argv.push_back("--tokens-file");
                c.argv.push_back(c.tokens_file);
            }
            for (const char* f : {"--max-new"}) { c.argv.push_back(f); c.argv.push_back(std::to_string(tg)); }
            c.argv.push_back("--max-context"); c.argv.push_back(std::to_string(context));
            c.argv.push_back("--kv"); c.argv.push_back(kv);
            c.argv.push_back("--greedy");
            c.argv.push_back("--stats");
            for (const auto& x : cfg_engine_args) c.argv.push_back(x);
            for (const auto& x : extra) c.argv.push_back(x);
            cases.push_back(std::move(c));
        }
    } else if (suite == "nemochonk") {
        BenchCase c;
        c.pp = 0;
        c.prompt_source = "engine-internal";
        // --engine-bin names the binary this suite runs (it used to be ignored here)
        nemo_exe = !engine_bin_override.empty() ? engine_bin_override : paths.nemochonk_bin;
        const std::string bin = nemo_exe.empty() ? "strata-nemochonk-p100" : nemo_exe;
        std::string csv;
        for (size_t i = 0; i < pp_list.size(); ++i) csv += (i ? "," : "") + std::to_string(pp_list[i]);
        c.argv = {bin, "--bench", "--pp", csv, "--tg", std::to_string(tg), "--repeats", std::to_string(repeats),
                  "--ctx", std::to_string(context)};
        if (!model.empty()) { c.argv.push_back("--model"); c.argv.push_back(model); }
        for (const auto& x : cfg_nemo_args) c.argv.push_back(x);
        for (const auto& x : extra) c.argv.push_back(x);
        cases.push_back(std::move(c));
    } else {
        BenchCase c;
        c.prompt_source = "none";
        c.argv = {cpu_bench_bin};
        for (const auto& x : extra) c.argv.push_back(x);
        cases.push_back(std::move(c));
    }

    std::string overall_status = dry_run ? "dry_run" : "completed";
    std::string message = dry_run ? (hw.gpus.empty() ? "plan only; real GPU benchmark requires Tesla P100 hardware"
                                                      : "plan only; ready to execute on the detected GPU")
                                  : "benchmark finished";
    int rc = 0;
    bool run_ok = true;
    const bool nemo = suite == "nemochonk";

    auto finish_with = [&](const std::string& status, const std::string& msg, ExitCode code) {
        overall_status = status;
        message = msg;
        run_ok = false;
        rc = rc_of(code);
    };

    // ---- Execution ------------------------------------------------------------------------------------------
    if (!dry_run) {
        if (suite != "cpu" && hw.gpus.empty() && !allow_no_gpu) {
            finish_with("hardware_unavailable",
                        "no active NVIDIA GPU detected; refusing to fabricate benchmark numbers (validate on Tesla P100; --allow-no-gpu runs the engine anyway and records gpu_available=false)",
                        ExitCode::HardwareUnavailable);
        } else if ((suite == "engine" && paths.engine_bin.empty()) || (nemo && nemo_exe.empty())) {
            finish_with("missing_dependency", "required engine binary is not installed", ExitCode::MissingDependency);
        } else if (suite == "engine" && !is_executable_file(paths.engine_bin)) {
            finish_with("missing_dependency", "engine binary '" + paths.engine_bin + "' is not an executable file", ExitCode::MissingDependency);
        } else if (nemo && !is_executable_file(nemo_exe)) {
            finish_with("missing_dependency", "nemochonk binary '" + nemo_exe + "' is not an executable file", ExitCode::MissingDependency);
        } else if (suite == "cpu" && !is_executable_file(cpu_bench_bin)) {
            finish_with("missing_dependency", "'" + cpu_bench_bin + "' is not an executable file", ExitCode::MissingDependency);
        }
    }

    struct TokenFileCleanup {
        std::vector<BenchCase>* cases;
        ~TokenFileCleanup() {
            for (auto& c : *cases) {
                if (!c.tokens_file.empty()) { std::error_code ec; std::filesystem::remove(c.tokens_file, ec); }
            }
        }
    } token_file_cleanup{&cases};   // per-run prompt files do not outlive the benchmark, on any exit path

    if (!dry_run && run_ok) {
        // Materialise long prompts as files (a single argv entry is capped near 128 KiB by the kernel).
        for (auto& c : cases) {
            if (!c.tokens_file.empty()) {
                std::string werr;
                if (!write_private_file_atomic(c.tokens_file, join_tokens(c.tokens) + "\n", werr)) {
                    finish_with("error", werr, ExitCode::RuntimeError);
                    break;
                }
            }
        }
    }

    if (!dry_run && run_ok) {
        int failed_runs = 0;
        for (auto& c : cases) {
            CommandSpec spec;
            spec.argv = c.argv;
            spec.env = benv.set;
            spec.unset_env = benv.unset;
            spec.max_output_bytes = 8u << 20;
            if (suite == "engine") {
                for (int r = 1; r <= repeats; ++r) {
                    BenchRun br;
                    br.run = r;
                    br.pp = c.pp;
                    spec.timeout_ms = timeout_s * 1000;
                    CommandResult res;
                    bool launched = run_command_ex(spec, res);
                    br.exit_code = res.exit_code;
                    br.wall_ms = res.wall_ms;
                    br.max_rss_kib = res.max_rss_kib;
                    if (res.timed_out) {
                        br.status = "timeout";
                        br.note = "no result within " + std::to_string(timeout_s) + " s";
                    } else if (!launched) {
                        br.status = "failed";
                        br.note = res.error;
                    } else if (res.exit_code != 0) {
                        br.status = "failed";
                        br.note = "engine exited with status " + std::to_string(res.exit_code) + ": " +
                                  (res.output.size() > 600 ? res.output.substr(res.output.size() - 600) : res.output);
                    } else {
                        EngineMetrics m;
                        parse_engine_metrics(res.output, m);
                        const bool need_prefill = c.tokens.size() > 1;
                        const bool finite = std::isfinite(m.decode_tps) && std::isfinite(m.prefill_tps);
                        if (!m.have_decode || (need_prefill && !m.have_prefill) || !finite || m.decode_tps <= 0.0) {
                            br.status = "no_metrics";
                            br.note = "engine exited 0 but its output carries no usable prefill/decode line";
                        } else {
                            br.status = "ok";
                            br.have_prefill = m.have_prefill;
                            br.have_decode = m.have_decode;
                            br.prefill_tps = m.prefill_tps;
                            br.decode_tps = m.decode_tps;
                            br.ttft_ms = m.ttft_ms;
                            br.prefill_tokens = m.prefill_tokens;
                            br.decode_tokens = m.decode_tokens;
                        }
                    }
                    if (br.status != "ok") ++failed_runs;
                    c.runs.push_back(std::move(br));
                }
            } else if (nemo) {
                spec.timeout_ms = static_cast<int>(std::min<int64_t>(2000000000, static_cast<int64_t>(timeout_s) * 1000 * std::max<int64_t>(1, static_cast<int64_t>(pp_list.size()) * repeats)));
                CommandResult res;
                bool launched = run_command_ex(spec, res);
                if (!launched || res.exit_code != 0) {
                    BenchRun br;
                    br.run = 1;
                    br.status = res.timed_out ? "timeout" : "failed";
                    br.exit_code = res.exit_code;
                    br.wall_ms = res.wall_ms;
                    br.max_rss_kib = res.max_rss_kib;
                    br.note = res.timed_out ? "timed out" : (launched ? "nemochonk exited with status " + std::to_string(res.exit_code) + ": " +
                                  (res.output.size() > 600 ? res.output.substr(res.output.size() - 600) : res.output) : res.error);
                    ++failed_runs;
                    c.runs.push_back(std::move(br));
                } else {
                    auto rows = parse_nemochonk_table(res.output);
                    const size_t expected = pp_list.size() * static_cast<size_t>(repeats);
                    int idx = 0;
                    for (const auto& row : rows) {
                        BenchRun br;
                        br.run = ++idx;
                        br.pp = row.prompt_tokens;
                        br.prompt_tokens = row.prompt_tokens;
                        br.exit_code = 0;
                        br.status = "ok";
                        br.wall_ms = res.wall_ms;
                        br.max_rss_kib = res.max_rss_kib;
                        br.have_prefill = br.have_decode = true;
                        br.prefill_tokens = row.prompt_tokens;
                        br.decode_tokens = row.gen_tokens;
                        br.prefill_tps = row.pp_tps;
                        br.decode_tps = row.tg_tps;
                        char hb[32];
                        std::snprintf(hb, sizeof hb, "%.1f", row.hit_pct);
                        br.hit_pct = hb;
                        c.runs.push_back(std::move(br));
                    }
                    if (rows.size() != expected) {
                        BenchRun br;
                        br.run = idx + 1;
                        br.exit_code = res.exit_code;
                        br.status = rows.empty() ? "no_metrics" : "failed";
                        br.note = "expected " + std::to_string(expected) + " result rows, parsed " + std::to_string(rows.size());
                        ++failed_runs;
                        c.runs.push_back(std::move(br));
                    }
                }
            } else {
                for (int r = 1; r <= repeats; ++r) {
                    BenchRun br;
                    br.run = r;
                    spec.timeout_ms = timeout_s * 1000;
                    CommandResult res;
                    bool launched = run_command_ex(spec, res);
                    br.exit_code = res.exit_code;
                    br.wall_ms = res.wall_ms;
                    br.max_rss_kib = res.max_rss_kib;
                    br.status = res.timed_out ? "timeout" : (launched && res.exit_code == 0 ? "ok" : "failed");
                    if (br.status != "ok") { br.note = res.timed_out ? "timed out" : res.error; ++failed_runs; }
                    c.runs.push_back(std::move(br));
                }
            }
        }
        if (failed_runs > 0) {
            finish_with("failed", std::to_string(failed_runs) + " run(s) did not produce valid measurements", ExitCode::RuntimeError);
        }
    }

    // ---- Report ---------------------------------------------------------------------------------------------
    JsonBuilder jb;
    jb.begin_object();
    jb.field_bool("ok", run_ok);
    jb.field_bool("dry_run", dry_run);
    jb.field_str("status", overall_status);
    jb.field_str("message", message);
    jb.field_str("suite", suite);
    jb.field_str("kernel_requested", kernel);
    jb.field_str("kernel_effective", kernel == "default" ? "stock" : kernel);
    jb.field_str_map("env_set", benv.set);
    jb.field_str_array("env_unset", benv.unset);
    jb.field_int("tg", tg);
    jb.field_int("repeats", repeats);
    if (suite != "cpu") {
        jb.field_int("context", context);
        jb.field_str("kv_cache", kv);
        if (!model.empty()) {
            JsonBuilder mj;
            mj.begin_object();
            mj.field_str("path", model);
            mj.field_str("file", std::filesystem::path(model).filename().string());
            std::error_code ec;
            const auto sz = std::filesystem::is_regular_file(model, ec) ? std::filesystem::file_size(model, ec) : 0;
            if (sz > 0 && !ec) mj.field_int("size_bytes", static_cast<int64_t>(sz)); else mj.field_null("size_bytes");
            mj.end_object();
            jb.field_raw("model", mj.str());
        } else {
            jb.field_null("model");
        }
    }
    jb.field_bool("gpu_available", !hw.gpus.empty());
    jb.field_bool("allow_no_gpu", allow_no_gpu);
    jb.field_null("vram_used_mib");  // not sampled: nvidia-smi cannot give a peak for a finished process
    jb.field_int("ram_total_mib", hw.ram_total_mib);
    jb.field_str("timestamp_utc", current_iso_utc());
    jb.field_str("commit", STRATA_OPTMUS_GIT_COMMIT);
    jb.field_str_array("warnings", warnings);
    {   // what the engine was actually given from config.toml (same flags `launch` uses); no secrets are involved here
        JsonBuilder ec;
        ec.begin_object();
        ec.field_str("config_file", existed ? xdg.config_file : "");
        // Read back from the argv the engine really gets (config values AND user overrides after '--'); a flag that suite
        // does not pass is null, never the config value it did not receive.
        const std::vector<std::string> no_argv;
        const std::vector<std::string>& fin = cases.empty() ? no_argv : cases.front().argv;
        auto argval = [&](const char* f, std::string& v) {
            const std::string name(f), eq = name + "=";
            bool found = false;
            for (size_t i = 0; i < fin.size(); ++i) {   // the last occurrence wins, as in the engines' parsers
                if (fin[i] == name && i + 1 < fin.size()) { v = fin[i + 1]; found = true; }
                else if (fin[i].compare(0, eq.size(), eq) == 0) { v = fin[i].substr(eq.size()); found = true; }
            }
            return found;
        };
        auto emit_str = [&](const char* key, const char* flagname) {
            std::string v;
            if (argval(flagname, v)) ec.field_str(key, v); else ec.field_null(key);
        };
        auto emit_num = [&](const char* key, const char* flagname, bool integer) {
            std::string v;
            char* endp = nullptr;
            const double d = argval(flagname, v) ? std::strtod(v.c_str(), &endp) : 0.0;
            if (!v.empty() && endp && *endp == '\0' && std::isfinite(d)) {
                if (integer) ec.field_int(key, static_cast<int64_t>(d)); else ec.field_double(key, d, 2);
            } else {
                ec.field_null(key);
            }
        };
        if (suite == "nemochonk") {
            emit_str("gpu", "--gpu-ids");
            emit_num("vram_reserve_gb", "--vram-reserve-gb", false);
        } else {
            emit_str("gpu", "--gpu");
            emit_num("vram_reserve_mib", "--vram-reserve-mib", true);
            emit_num("ram_keep_gib", "--ram-keep-gib", false);
            emit_num("resident_budget_gib", "--resident-budget-gib", false);
            emit_str("expert_cache", "--expert-cache");
        }
        ec.field_str("binary", suite == "nemochonk" ? nemo_exe : (suite == "engine" ? paths.engine_bin : cpu_bench_bin));
        ec.end_object();
        jb.field_raw("effective_config", ec.str());
    }

    std::string cases_json = "[";
    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const auto& c = cases[ci];
        JsonBuilder cj;
        cj.begin_object();
        cj.field_int("pp", c.pp);
        cj.field_str("prompt_source", c.prompt_source);
        if (suite == "engine") cj.field_int("prompt_tokens", static_cast<int64_t>(c.tokens.size()));
        cj.field_str_array("argv", c.argv);
        std::string runs = "[";
        std::vector<double> pre, dec, ttft;
        int64_t rss = 0;
        for (size_t ri = 0; ri < c.runs.size(); ++ri) {
            const auto& r = c.runs[ri];
            runs += (ri ? "," : "") + run_json(r, nemo);
            if (r.status == "ok") {
                if (r.have_prefill) pre.push_back(r.prefill_tps);
                if (r.have_decode) dec.push_back(r.decode_tps);
                if (r.ttft_ms >= 0.0) ttft.push_back(r.ttft_ms);
            }
            rss = std::max(rss, r.max_rss_kib);
        }
        runs += "]";
        cj.field_raw("runs", runs);
        cj.field_raw("prefill_tps", stats_json(compute_stats(pre)));
        cj.field_raw("decode_tps", stats_json(compute_stats(dec)));
        cj.field_raw("ttft_ms", stats_json(compute_stats(ttft)));
        cj.field_int("peak_rss_mib", rss / 1024);
        cj.end_object();
        cases_json += (ci ? "," : "") + cj.str();
    }
    cases_json += "]";
    jb.field_raw("cases", cases_json);
    jb.end_object();
    const std::string json_str = jb.str() + "\n";

    if (!dry_run && !save_path.empty()) {
        std::string werr;
        if (!write_file_atomic(save_path, json_str, werr)) std::fprintf(stderr, "warning: cannot save report: %s\n", werr.c_str());
    }
    if (as_json) {
        std::printf("%s", json_str.c_str());
    } else {
        std::printf("benchmark [%s] status=%s kernel=%s gpu=%s\n", suite.c_str(), overall_status.c_str(), kernel.c_str(),
                    hw.gpus.empty() ? "unavailable" : "detected");
        std::printf("  %s\n", message.c_str());
        for (const auto& c : cases) {
            if (dry_run) {
                std::printf("  plan:");
                for (const auto& a : c.argv) std::printf(" %s", a.size() > 120 ? (a.substr(0, 117) + "...").c_str() : a.c_str());
                std::printf("\n");
                continue;
            }
            for (const auto& r : c.runs) {
                std::printf("  pp=%d run=%d %s", r.pp, r.run, r.status.c_str());
                if (r.status == "ok") std::printf(" prefill=%.2f tok/s decode=%.2f tok/s", r.prefill_tps, r.decode_tps);
                if (!r.note.empty()) std::printf(" (%s)", r.note.c_str());
                std::printf("\n");
            }
        }
    }
    return rc;
}

int cmd_logs(int argc, char** argv, const XdgPaths& xdg) {
    size_t lines = 50;
    bool follow = false;
    bool path_only = false;
    bool clear = false;
    bool dry_run = false;
    bool ok = true;

    for (int i = 0; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") { print_subcommand_help("logs"); return 0; }
        else if (a == "-f" || a == "--follow") follow = true;
        else if (a == "--path") path_only = true;
        else if (a == "--clear") clear = true;
        else if (a == "--dry-run") dry_run = true;
        else if (a == "-n" || a == "--lines") {
            int n = 0;
            std::string s = require_arg(argc, argv, i, a.c_str(), ok);
            if (!ok || !parse_int_arg(s, a.c_str(), n) || n < 0) return rc_of(ExitCode::InvalidUsage);
            lines = static_cast<size_t>(n);
        } else {
            std::fprintf(stderr, "error: unknown option '%s'\n", a.c_str());
            return rc_of(ExitCode::InvalidUsage);
        }
    }

    std::string log_path = xdg.log_file;
    InstanceState st;
    bool existed = false;
    std::string lerr;
    if (load_instance_state(xdg.state_file, st, existed, lerr) && existed && !st.log_file.empty()) {
        log_path = st.log_file;
    }

    if (path_only) {
        std::printf("%s\n", log_path.c_str());
        return 0;
    }

    // lstat, not file_exists(): a dangling symlink must not look like "no file" (it used to print "cleared" and do nothing).
    struct stat lst {};
    const bool have_entry = ::lstat(log_path.c_str(), &lst) == 0;

    if (clear) {
        if (dry_run) {
            std::printf("dry-run: would truncate %s\n", log_path.c_str());
            return 0;
        }
        if (!have_entry) {
            std::printf("nothing to clear: %s does not exist\n", log_path.c_str());
            return 0;
        }
        std::string terr;
        if (!truncate_private_file(log_path, terr)) {
            std::fprintf(stderr, "error: %s\n", terr.c_str());
            return rc_of(ExitCode::RuntimeError);
        }
        std::printf("cleared %s\n", log_path.c_str());
        return 0;
    }

    if (!have_entry) {
        std::fprintf(stderr, "no log file yet: %s\n", log_path.c_str());
        return rc_of(ExitCode::ProcessStateError);
    }

    // The log may be named by the state file, which another process could have forged: open without following a symlink and
    // only accept a regular file of this user (the same rule the writer applies in open_private_append).
    const int lfd = ::open(log_path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
    if (lfd < 0) {
        std::fprintf(stderr, "error: cannot open '%s': %s\n", log_path.c_str(),
                     errno == ELOOP ? "it is a symbolic link (refused)" : std::strerror(errno));
        return rc_of(ExitCode::RuntimeError);
    }
    struct stat fst {};
    if (::fstat(lfd, &fst) != 0 || !S_ISREG(fst.st_mode) || fst.st_uid != ::geteuid()) {
        std::fprintf(stderr, "error: refusing to read '%s': not a regular file owned by the current user\n", log_path.c_str());
        ::close(lfd);
        return rc_of(ExitCode::RuntimeError);
    }
    FILE* fp = ::fdopen(lfd, "rb");
    if (!fp) {
        std::fprintf(stderr, "error: cannot open '%s': %s\n", log_path.c_str(), std::strerror(errno));
        ::close(lfd);
        return rc_of(ExitCode::RuntimeError);
    }

    std::deque<std::string> tail;
    char* lbuf = nullptr;
    size_t lcap = 0;
    ssize_t ln;
    while ((ln = ::getline(&lbuf, &lcap, fp)) >= 0) {
        if (lines == 0) continue;
        size_t n = static_cast<size_t>(ln);
        if (n > 0 && lbuf[n - 1] == '\n') --n;
        tail.emplace_back(lbuf, n);
        if (tail.size() > lines) tail.pop_front();
    }
    for (const auto& l : tail) std::printf("%s\n", l.c_str());
    std::fflush(stdout);

    if (follow) {
        clearerr(fp);
        while (true) {
            const long pos = std::ftell(fp);
            ln = ::getline(&lbuf, &lcap, fp);
            if (ln > 0 && lbuf[ln - 1] == '\n') {
                std::printf("%.*s\n", static_cast<int>(ln - 1), lbuf);
                std::fflush(stdout);
            } else {
                clearerr(fp);
                if (ln > 0 && pos >= 0) std::fseek(fp, pos, SEEK_SET);   // a partial line: wait until it is complete
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
            }
        }
    }
    std::free(lbuf);
    std::fclose(fp);
    return 0;
}

int cmd_completion(int argc, char** argv) {
    if (argc == 0 || std::string(argv[0]) == "-h" || std::string(argv[0]) == "--help") {
        print_subcommand_help("completion");
        return 0;
    }
    std::string shell = argv[0];
    if (shell == "bash") {
        std::printf(
            "_strata_optmus_completions() {\n"
            "  local cur prev cmd\n"
            "  cur=\"${COMP_WORDS[COMP_CWORD]}\"\n"
            "  prev=\"${COMP_WORDS[COMP_CWORD-1]}\"\n"
            "  cmd=\"${COMP_WORDS[1]}\"\n"
            "  if [[ $COMP_CWORD -eq 1 ]]; then\n"
            "    COMPREPLY=( $(compgen -W \"setup launch stop status doctor benchmark config logs version completion help --help\" -- \"$cur\") )\n"
            "    return\n"
            "  fi\n"
            "  case \"$prev\" in\n"
            "    --kernel) COMPREPLY=( $(compgen -W \"default xmad hfma2\" -- \"$cur\") ); return ;;\n"
            "    --profile) COMPREPLY=( $(compgen -W \"p100-conservative stock p100-xmad p100-hfma2\" -- \"$cur\") ); return ;;\n"
            "    --mode) COMPREPLY=( $(compgen -W \"server engine nemochonk\" -- \"$cur\") ); return ;;\n"
            "    --kv) COMPREPLY=( $(compgen -W \"int8 q4_0 fp16 k8v4 fp8\" -- \"$cur\") ); return ;;\n"
            "    --suite) COMPREPLY=( $(compgen -W \"cpu engine nemochonk\" -- \"$cur\") ); return ;;\n"
            "    --nvfp4-sm60) COMPREPLY=( $(compgen -W \"off 1 gu down dequant\" -- \"$cur\") ); return ;;\n"
            "  esac\n"
            "  case \"$cmd\" in\n"
            "    setup) COMPREPLY=( $(compgen -W \"--write-config --force --dry-run --json --help\" -- \"$cur\") ) ;;\n"
            "    launch) COMPREPLY=( $(compgen -W \"--profile --mode --engine-bin --model --pack --tokenizer --mtp --gpu --context --kv --kv-grow --vram-reserve-mib --ram-keep-gib --resident-budget-gib --expert-cache --host --port --api-key --kernel --smem-grid --smem-signs --prefill-fast --half2-prefill --hgemm-sm60 --attn-hfma2 --scores-hfma2 --q8-hfma2 --gr-q8 --mtp-hc-q8 --mtp-penalty --df2-hfma2 --df2-head-q4 --nvfp4-sm60 --nvfp4-avx2-packed --kq256 --foreground --background --dry-run --json --help\" -- \"$cur\") ) ;;\n"
            "    stop) COMPREPLY=( $(compgen -W \"--timeout --force --dry-run --json --help\" -- \"$cur\") ) ;;\n"
            "    status) COMPREPLY=( $(compgen -W \"--json --help\" -- \"$cur\") ) ;;\n"
            "    doctor) COMPREPLY=( $(compgen -W \"--strict --json --help\" -- \"$cur\") ) ;;\n"
            "    benchmark) COMPREPLY=( $(compgen -W \"--suite --model --kernel --tokens --tokens-file --pp --tg --repeats --context --kv --timeout --engine-bin --cpu-bench-bin --allow-no-gpu --save --dry-run --json --help\" -- \"$cur\") ) ;;\n"
            "    config) COMPREPLY=( $(compgen -W \"show get set unset validate init keys path --json --dry-run --force --help\" -- \"$cur\") ) ;;\n"
            "    logs) COMPREPLY=( $(compgen -W \"--lines --follow --path --clear --dry-run --help\" -- \"$cur\") ) ;;\n"
            "    version) COMPREPLY=( $(compgen -W \"--json --help\" -- \"$cur\") ) ;;\n"
            "    completion) COMPREPLY=( $(compgen -W \"bash fish\" -- \"$cur\") ) ;;\n"
            "  esac\n"
            "}\n"
            "complete -F _strata_optmus_completions strata-optmus\n");
        return 0;
    }
    if (shell == "fish") {
        std::printf(
            "complete -c strata-optmus -f\n"
            "complete -c strata-optmus -n __fish_use_subcommand -a 'setup launch stop status doctor benchmark config logs version completion help'\n"
            "complete -c strata-optmus -n '__fish_seen_subcommand_from config' -a 'show get set unset validate init keys path'\n"
            "complete -c strata-optmus -n '__fish_seen_subcommand_from completion' -a 'bash fish'\n"
            "complete -c strata-optmus -n '__fish_seen_subcommand_from launch benchmark' -l kernel -xa 'default xmad hfma2'\n"
            "complete -c strata-optmus -n '__fish_seen_subcommand_from launch' -l profile -xa 'p100-conservative stock p100-xmad p100-hfma2'\n"
            "complete -c strata-optmus -n '__fish_seen_subcommand_from launch' -l mode -xa 'server engine nemochonk'\n"
            "complete -c strata-optmus -n '__fish_seen_subcommand_from launch' -l kv -xa 'int8 q4_0 fp16 k8v4 fp8'\n"
            "complete -c strata-optmus -n '__fish_seen_subcommand_from benchmark' -l suite -xa 'cpu engine nemochonk'\n"
            "complete -c strata-optmus -l json -d 'JSON output'\n"
            "complete -c strata-optmus -l dry-run -d 'Preview without side effects'\n");
        return 0;
    }
    std::fprintf(stderr, "error: unsupported shell '%s' (expected bash or fish)\n", shell.c_str());
    return rc_of(ExitCode::InvalidUsage);
}

}  // namespace

EnvMap capture_process_env() {
    EnvMap out;
    if (environ != nullptr) {
        for (char** ep = environ; *ep != nullptr; ++ep) {
            std::string entry(*ep);
            size_t eq = entry.find('=');
            if (eq != std::string::npos) {
                out[entry.substr(0, eq)] = entry.substr(eq + 1);
            }
        }
    }
    return out;
}

void print_global_help() {
    std::printf(
        "%s (%s %s)\n"
        "Native CLI for the Tesla P100 (sm_60) opt-in fork of Strata.\n\n"
        "Usage: strata-optmus <command> [options]\n\n"
        "Commands:\n"
        "  setup       Validate environment and optionally initialize XDG config\n"
        "  launch      Launch the managed engine or OpenAI-compatible server\n"
        "  stop        Stop the verified managed instance cleanly\n"
        "  status      Show managed instance state, PID, GPU, port, and memory\n"
        "  doctor      Diagnose dependencies, CUDA 12.x sm_60 toolkit, and ports\n"
        "  benchmark   Run reproducible benchmarks (never fabricates GPU metrics)\n"
        "  config      View, validate, and manage XDG configuration\n"
        "  logs        Read, follow, or clear managed instance logs\n"
        "  version     Print version, base Strata version, commit, and backend\n"
        "  completion  Generate bash or fish shell completion\n"
        "  help        Show help for a command\n\n"
        "Examples:\n"
        "  strata-optmus doctor --json\n"
        "  strata-optmus setup --write-config\n"
        "  strata-optmus launch --kernel xmad --model /path/to/model.gguf --dry-run\n"
        "  strata-optmus launch --kernel hfma2 --context 16384 --kv int8\n"
        "  strata-optmus status --json\n"
        "  strata-optmus stop\n\n"
        "Exit codes:\n"
        "  0 ok | 1 runtime | 2 usage/config | 3 missing dependency\n"
        "  4 process state | 5 hardware unavailable | 6 check failed\n\n"
        "Engine alias: %s (does not overwrite upstream 'strata').\n"
        "Default server bind: 127.0.0.1:%d (never auto-occupies hub port %d).\n",
        kAppName, kCliName, kCliVersion, kEngineAliasName, kDefaultServerPort, kHubReservedPort);
}

int run_cli(int argc, char** argv) {
    if (argc < 2) {
        print_global_help();
        return rc_of(ExitCode::InvalidUsage);
    }

    const std::string cmd = argv[1];
    if (cmd == "-h" || cmd == "--help") {
        print_global_help();
        return 0;
    }
    if (cmd == "-V" || cmd == "--version") {
        return cmd_version(0, nullptr);
    }
    if (cmd == "help") {
        if (argc >= 3) print_subcommand_help(argv[2]);
        else print_global_help();
        return 0;
    }

    const EnvMap env = capture_process_env();
    const XdgPaths xdg = resolve_xdg_paths(env);

    int sub_argc = argc - 2;
    char** sub_argv = argv + 2;

    if (cmd == "setup") return cmd_setup(sub_argc, sub_argv, xdg, env);
    if (cmd == "launch") return cmd_launch(sub_argc, sub_argv, xdg, env);
    if (cmd == "stop") return cmd_stop(sub_argc, sub_argv, xdg);
    if (cmd == "status") return cmd_status(sub_argc, sub_argv, xdg);
    if (cmd == "doctor") return cmd_doctor(sub_argc, sub_argv, xdg, env);
    if (cmd == "benchmark") return cmd_benchmark(sub_argc, sub_argv, xdg, env);
    if (cmd == "config") return cmd_config(sub_argc, sub_argv, xdg);
    if (cmd == "logs") return cmd_logs(sub_argc, sub_argv, xdg);
    if (cmd == "version") return cmd_version(sub_argc, sub_argv);
    if (cmd == "completion") return cmd_completion(sub_argc, sub_argv);

    std::fprintf(stderr, "error: unknown command '%s'. Run 'strata-optmus --help' for usage.\n", cmd.c_str());
    return rc_of(ExitCode::InvalidUsage);
}

}  // namespace strata::optmus
