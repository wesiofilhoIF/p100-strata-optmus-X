#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace strata::optmus {

inline constexpr const char* kAppName = "P100 Strata Optmus X";
inline constexpr const char* kCliName = "strata-optmus";
inline constexpr const char* kEngineAliasName = "strata-optmus-engine";
inline constexpr const char* kCliVersion = "0.1.0";
inline constexpr int kDefaultServerPort = 8096;
inline constexpr int kHubReservedPort = 20120;

#ifndef STRATA_OPTMUS_GIT_COMMIT
#define STRATA_OPTMUS_GIT_COMMIT "unknown"
#endif

#ifndef STRATA_OPTMUS_BACKEND
#define STRATA_OPTMUS_BACKEND "cpu-only"
#endif

#ifndef STRATA_OPTMUS_COMPILED_GEOMETRY
#define STRATA_OPTMUS_COMPILED_GEOMETRY "q4_lite"
#endif

#ifndef STRATA_OPTMUS_STRATA_VERSION
#define STRATA_OPTMUS_STRATA_VERSION "0.1.85"
#endif

using EnvMap = std::map<std::string, std::string>;

enum class ExitCode : int {
    Ok = 0,
    RuntimeError = 1,
    InvalidUsage = 2,
    MissingDependency = 3,
    ProcessStateError = 4,
    HardwareUnavailable = 5,
    CheckFailed = 6,
};

struct XdgPaths {
    std::string config_dir;
    std::string state_dir;
    std::string cache_dir;
    std::string config_file;
    std::string state_file;
    std::string runconfig_file;
    std::string log_file;
    std::string bench_dir;
};

struct P100Options {
    std::string kernel = "default";   // "default", "xmad", "hfma2" -> STRATA_IQ_SM60_IMPL
    int smem_grid = 0;                // 0..3 -> STRATA_IQ_SM60_SMEM_GRID
    int smem_signs = 0;               // 0..3 -> STRATA_IQ_SM60_SMEM_SIGNS
    bool prefill_fast = false;        // STRATA_P100_PREFILL_FAST=1
    bool half2_prefill = false;       // STRATA_PF_H2_SM60=1
    int hgemm_sm60 = 0;               // >=0 -> STRATA_HGEMM_SM60
    bool attn_hfma2 = false;          // STRATA_ATTN_SM60_HFMA2=1
    bool scores_hfma2 = false;        // STRATA_SCORES_DX_HFMA2=1
    bool q8_hfma2 = false;            // STRATA_Q8_SM60_HFMA2=1
    bool gr_q8_sm60 = false;          // STRATA_GR_Q8_SM60=12 (must be 12!)
    bool mtp_hc_q8 = false;           // STRATA_MTP_HC_Q8=1
    bool mtp_penalty = false;         // STRATA_MTP_PENALTY=1
    double mtp_penalty_temp = 0.0;    // >0 -> STRATA_MTP_PENALTY_TEMP
    bool df2_hfma2 = false;           // STRATA_DF2_HFMA2=1
    bool df2_head_q4 = false;         // STRATA_DF2_HEAD_Q4=1
    std::string nvfp4_sm60 = "off";   // "off", "1", "gu", "down", "dequant" -> STRATA_NVFP4_SM60
    bool nvfp4_avx2_packed = false;   // STRATA_NVFP4_AVX2_PACKED=1
    bool kq256 = false;               // STRATA_KQ256=1
};

struct GeneralConfig {
    std::string profile = "p100-conservative";  // p100-conservative, stock, p100-xmad, p100-hfma2
    std::string mode = "server";                // server, engine, nemochonk
    std::string engine_path;
    std::string server_script;
    std::string python_bin = "python3";
    std::string geometry = STRATA_OPTMUS_COMPILED_GEOMETRY;
};

struct ModelConfig {
    std::string path;
    std::string pack_dir;
    std::string tokenizer_dir;
    std::string mtp_dir;
    std::string model_name;
};

struct HardwareConfig {
    std::string gpu;
    int64_t context_size = 16384;
    std::string kv_cache = "int8";   // int8, q4_0, fp16, k8v4, fp8
    int vram_reserve_mib = 768;
    double ram_keep_gib = 4.0;
    double resident_budget_gib = 6.0;
    std::string expert_cache = "auto";
    int64_t conversation_cache_mib = 1024;
    int conversation_cache_slots = 2;
    bool kv_grow = false;
};

struct ServerConfig {
    std::string host = "127.0.0.1";
    int port = kDefaultServerPort;
    std::string api_key;
    double idle_unload_s = 0.0;
    bool lazy_load = false;
    bool offline = true;
};

struct Config {
    GeneralConfig general;
    ModelConfig model;
    HardwareConfig hardware;
    ServerConfig server;
    P100Options p100;
};

struct LaunchOverrides {
    bool has_profile = false;
    std::string profile;
    bool has_mode = false;
    std::string mode;
    bool has_engine_bin = false;
    std::string engine_bin;
    bool has_server_script = false;
    std::string server_script;
    bool has_python_bin = false;
    std::string python_bin;
    bool has_model = false;
    std::string model;
    bool has_pack_dir = false;
    std::string pack_dir;
    bool has_tokenizer_dir = false;
    std::string tokenizer_dir;
    bool has_mtp_dir = false;
    std::string mtp_dir;
    bool has_model_name = false;
    std::string model_name;
    bool has_gpu = false;
    std::string gpu;
    bool has_context_size = false;
    int64_t context_size = 0;
    bool has_kv_cache = false;
    std::string kv_cache;
    bool has_vram_reserve_mib = false;
    int vram_reserve_mib = 0;
    bool has_ram_keep_gib = false;
    double ram_keep_gib = 0.0;
    bool has_resident_budget_gib = false;
    double resident_budget_gib = 0.0;
    bool has_expert_cache = false;
    std::string expert_cache;
    bool has_conversation_cache_mib = false;
    int64_t conversation_cache_mib = 0;
    bool has_conversation_cache_slots = false;
    int conversation_cache_slots = 0;
    bool has_kv_grow = false;
    bool kv_grow = false;
    bool has_host = false;
    std::string host;
    bool has_port = false;
    int port = 0;
    bool has_api_key = false;
    std::string api_key;
    bool has_idle_unload_s = false;
    double idle_unload_s = 0.0;
    bool has_lazy_load = false;
    bool lazy_load = false;
    bool has_offline = false;
    bool offline = true;

    // P100 explicit overrides
    bool has_kernel = false;
    std::string kernel;
    bool has_smem_grid = false;
    int smem_grid = 0;
    bool has_smem_signs = false;
    int smem_signs = 0;
    bool has_prefill_fast = false;
    bool prefill_fast = false;
    bool has_half2_prefill = false;
    bool half2_prefill = false;
    bool has_hgemm_sm60 = false;
    int hgemm_sm60 = 0;
    bool has_attn_hfma2 = false;
    bool attn_hfma2 = false;
    bool has_scores_hfma2 = false;
    bool scores_hfma2 = false;
    bool has_q8_hfma2 = false;
    bool q8_hfma2 = false;
    bool has_gr_q8_sm60 = false;
    bool gr_q8_sm60 = false;
    bool has_mtp_hc_q8 = false;
    bool mtp_hc_q8 = false;
    bool has_mtp_penalty = false;
    bool mtp_penalty = false;
    bool has_mtp_penalty_temp = false;
    double mtp_penalty_temp = 0.0;
    bool has_df2_hfma2 = false;
    bool df2_hfma2 = false;
    bool has_df2_head_q4 = false;
    bool df2_head_q4 = false;
    bool has_nvfp4_sm60 = false;
    std::string nvfp4_sm60;
    bool has_nvfp4_avx2_packed = false;
    bool nvfp4_avx2_packed = false;
    bool has_kq256 = false;
    bool kq256 = false;

    std::vector<std::string> extra_args;
};

struct GpuInfo {
    int index = 0;
    std::string name;
    int64_t memory_total_mib = 0;
    int64_t memory_free_mib = 0;
    std::string compute_cap;
    std::string driver_version;
    bool is_p100 = false;
};

struct PciNvidiaDevice {
    std::string slot;
    std::string vendor_id;
    std::string device_id;
    std::string label;
    bool is_p100 = false;
};

struct HardwareInfo {
    std::string cpu_model;
    int cpu_cores = 0;
    bool has_avx2 = false;
    bool has_avx512f = false;
    int64_t ram_total_mib = 0;
    int64_t ram_available_mib = 0;
    int64_t swap_total_mib = 0;
    int64_t swap_free_mib = 0;
    bool nvidia_smi_found = false;
    bool libcuda_available = false;
    std::vector<GpuInfo> gpus;
    std::vector<PciNvidiaDevice> pci_nvidia_devices;
    std::string nvcc_path;
    std::string cuda_version;
    int cuda_major = 0;
    int cuda_minor = 0;
    bool cuda_sm60_capable = false;
    bool has_cmake = false;
    bool has_ninja = false;
    bool has_gxx14 = false;
    bool has_gcc14 = false;
    bool has_python3 = false;
    std::vector<std::string> missing_server_py_modules;
    bool hub_port_20120_listening = false;
};

struct ResolvedPaths {
    std::string engine_bin;
    std::string engine_source;
    std::string nemochonk_bin;
    std::string gguf_bin;
    std::string server_script;
    std::string python_bin;
};

struct LaunchSpec {
    std::string mode;
    std::string profile;
    std::string executable;
    std::string engine_bin;
    std::vector<std::string> argv;
    EnvMap env;
    std::vector<std::string> unset_env;
    std::string runconfig_json;
    bool write_runconfig = false;
    std::string runconfig_path;
    std::string host;
    int port = 0;
    std::string model_path;
    std::string kernel_mode;
    std::string signature;
    std::vector<std::string> warnings;
};

struct InstanceState {
    int64_t pid = 0;
    // Process group created for a background launch (setsid): equal to pid, 0 for a foreground launch (no group of our own).
    int64_t pgid = 0;
    std::string starttime_ticks;
    std::string mode;
    std::string profile;
    std::string executable;
    std::string engine_bin;
    std::string host;
    int port = 0;
    std::string model_path;
    std::string kernel_mode;
    std::string log_file;
    std::string runconfig_file;
    std::string started_at_iso;
    std::string signature;
};

enum class VerifyStatus {
    RunningVerified,
    NotRunning,
    StalePidReused,
    IdentityMismatch,
};

struct CheckItem {
    std::string id;
    std::string status;   // "ok", "warn", "fail", "skip"
    std::string summary;
    std::string detail;
};

struct DoctorReport {
    bool ok = true;
    int fail_count = 0;
    int warn_count = 0;
    HardwareInfo hw;
    ResolvedPaths paths;
    std::vector<CheckItem> checks;
};

}  // namespace strata::optmus
