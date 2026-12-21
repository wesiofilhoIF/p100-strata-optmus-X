#include "engine_resolver.hpp"

#include <cctype>
#include "bench.hpp"
#include "config.hpp"
#include "hardware.hpp"
#include "json_util.hpp"
#include "xdg_paths.hpp"

#include <algorithm>
#include <filesystem>
#include <initializer_list>
#include <iomanip>
#include <sstream>
#include <vector>
#include <unistd.h>

namespace strata::optmus {

namespace {

std::string env_val(const EnvMap& env, const std::string& key) {
    auto it = env.find(key);
    return it != env.end() ? it->second : std::string();
}

bool env_has(const EnvMap& env, const std::string& key) {
    return env.find(key) != env.end();
}


std::string dirname_of(const std::string& p) {
    if (p.empty()) return {};
    return std::filesystem::path(p).parent_path().string();
}

std::string basename_of(const std::string& p) {
    if (p.empty()) return {};
    return std::filesystem::path(p).filename().string();
}

std::string join_norm(const std::string& a, const std::string& b) {
    std::filesystem::path p = std::filesystem::path(a) / b;
    return p.lexically_normal().string();
}

void resolve_first_exec(const std::vector<std::pair<std::string, std::string>>& candidates,
                        std::string& out_path,
                        std::string& out_source) {
    for (const auto& item : candidates) {
        if (!item.second.empty() && is_executable_file(item.second)) {
            out_path = item.second;
            out_source = item.first;
            return;
        }
    }
    out_path.clear();
    out_source.clear();
}

void resolve_first_file(const std::vector<std::string>& candidates, std::string& out_path) {
    for (const auto& cand : candidates) {
        if (!cand.empty() && file_exists(cand)) {
            out_path = cand;
            return;
        }
    }
    out_path.clear();
}

// Applies a P100 env var respecting: CLI explicit > caller env > config > preset.
void apply_env_choice(EnvMap& out_env,
                      std::vector<std::string>& out_unset,
                      const EnvMap& caller_env,
                      const std::string& key,
                      bool cli_explicit,
                      bool config_or_preset_on,
                      const std::string& value) {
    if (cli_explicit) {
        if (config_or_preset_on) {
            out_env[key] = value;
        } else {
            out_env.erase(key);
            out_unset.push_back(key);
        }
        return;
    }
    if (env_has(caller_env, key)) {
        out_env[key] = env_val(caller_env, key);
        return;
    }
    if (config_or_preset_on) {
        out_env[key] = value;
    }
}

bool cfg_str_eq_default(const std::string& s) {
    return s.empty() || s == "default";
}


// Validates the arguments of a one-shot `--mode engine` run. The engine needs token input (it has no tokenizer);
// without it it exits with a usage error only after loading, which a background launch would never report.
bool validate_engine_token_args(const std::vector<std::string>& args, int64_t context, std::string& err) {
    const bool serve = engine_args_have_flag(args, "--serve");
    const bool has_tokens = engine_args_have_flag(args, "--tokens");
    const bool has_file = engine_args_have_flag(args, "--tokens-file");
    if (has_tokens && has_file) {
        err = "supply one token input only: --tokens or --tokens-file";
        return false;
    }
    int64_t n_tokens = 0;
    if (has_tokens || has_file) {
        const std::string flag = has_tokens ? "--tokens" : "--tokens-file";
        auto it = std::find(args.begin(), args.end(), flag);
        if (it + 1 == args.end()) {
            err = flag + " needs a value";
            return false;
        }
        std::vector<int64_t> toks;
        std::string e;
        const bool okp = has_tokens ? parse_token_list(*(it + 1), toks, e) : load_token_file(*(it + 1), toks, e);
        if (!okp) {
            err = flag + ": " + e;
            return false;
        }
        n_tokens = static_cast<int64_t>(toks.size());
    } else if (!serve) {
        err = "--mode engine runs one generation and needs token input (the engine has no tokenizer): pass '-- --tokens 1,2,3,4 [--max-new N]' "
              "or '-- --tokens-file FILE'; use --mode server for the OpenAI-compatible server";
        return false;
    }
    int64_t max_new = 0;
    auto mn = std::find(args.begin(), args.end(), "--max-new");
    if (mn != args.end()) {
        char* endp = nullptr;
        const std::string v = (mn + 1 == args.end()) ? std::string() : *(mn + 1);
        const long long x = std::strtoll(v.c_str(), &endp, 10);
        if (v.empty() || *endp != '\0' || x < 1) {
            err = "--max-new must be a positive integer";
            return false;
        }
        max_new = x;
    }
    if (n_tokens > 0 && n_tokens + max_new > context) {
        err = "prompt (" + std::to_string(n_tokens) + " tokens) + --max-new (" + std::to_string(max_new) + ") exceeds the context of " +
              std::to_string(context) + " tokens; raise --context or shorten the prompt";
        return false;
    }
    return true;
}

}  // namespace

std::string format_gib(double v) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2) << v;
    return oss.str();
}

// Whether an environment variable / option NAME denotes a credential (its value must not be echoed or persisted).
// Rules are word-based, not a blunt substring match, so technical counters such as STRATA_PREFILL_YIELD_TOKENS or
// STRATA_SELECT_ALT_MIN_TOKENS are not hidden while credentials still are:
//   - unambiguous words anywhere: SECRET(S), PASSWORD, PASSWD, PASSPHRASE, CREDENTIAL(S), BEARER, AUTHORIZATION, APIKEY
//   - word AUTH on its own (STRATA_AUTH, STRATA_AUTH_HEADER)
//   - API/ACCESS/PRIVATE/SECRET/SIGNING/ENCRYPTION/MASTER/AUTH followed by KEY
//   - TOKEN (singular) as the LAST word (STRATA_HF_TOKEN; but not PER_TOKEN/ONE_TOKEN/MAX_TOKEN) or after ACCESS/AUTH/API/BEARER/SESSION/REFRESH/ID/SECRET/BOT
// TOKENS (plural) and TOKEN followed by a qualifier (TOKEN_BUDGET, TOKEN_COUNT) are not credentials.
bool is_secret_name(const std::string& name) {
    std::string up;
    for (char c : name) {
        const unsigned char u = static_cast<unsigned char>(c);
        up += (u == '-' || u == '.') ? '_' : static_cast<char>(std::toupper(u));
    }
    static const char* kSubstr[] = {"SECRET", "PASSWORD", "PASSWD", "PASSPHRASE", "CREDENTIAL", "BEARER", "AUTHORIZATION", "APIKEY"};
    for (const char* w : kSubstr) {
        if (up.find(w) != std::string::npos) return true;
    }
    std::vector<std::string> words;
    size_t b = 0;
    while (b <= up.size()) {
        size_t e = up.find('_', b);
        if (e == std::string::npos) e = up.size();
        if (e > b) words.push_back(up.substr(b, e - b));
        b = e + 1;
    }
    auto is_in = [](const std::string& w, std::initializer_list<const char*> set) {
        for (const char* x : set) if (w == x) return true;
        return false;
    };
    for (size_t i = 0; i < words.size(); ++i) {
        const std::string& w = words[i];
        const std::string* prev = i > 0 ? &words[i - 1] : nullptr;
        if (w == "AUTH") return true;
        if (w == "KEY" && prev && is_in(*prev, {"API", "ACCESS", "PRIVATE", "SECRET", "SIGNING", "ENCRYPTION", "MASTER", "AUTH"})) return true;
        if (w == "TOKEN") {
            if (i + 1 == words.size()) {
                // "per token", "one token", "max token" describe a unit of text, not a credential
                if (prev && is_in(*prev, {"PER", "EACH", "ONE", "MAX", "MIN", "NUM", "N"})) continue;
                return true;
            }
            if (prev && is_in(*prev, {"ACCESS", "AUTH", "API", "BEARER", "SESSION", "REFRESH", "ID", "SECRET", "BOT"})) return true;
        }
    }
    return false;
}

std::string get_self_exe_path() {
    char buf[4096];
    ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) {
        buf[n] = '\0';
        return std::string(buf);
    }
    return {};
}

ResolvedPaths resolve_paths(const Config& cfg,
                            const LaunchOverrides& overrides,
                            const EnvMap& caller_env,
                            const std::string& self_exe_path,
                            const std::string& cwd) {
    ResolvedPaths rp;
    const std::string path_env = env_val(caller_env, "PATH");
    const std::string self_dir = dirname_of(self_exe_path);
    const std::string base_cwd = cwd.empty() ? std::filesystem::current_path().string() : cwd;

    // 1. Engine binary resolution (NEVER falls back to bare `strata` in $PATH to avoid colliding with upstream Strata).
    if (overrides.has_engine_bin && !overrides.engine_bin.empty()) {
        rp.engine_bin = overrides.engine_bin;
        rp.engine_source = "cli:--engine-bin";
    } else if (const std::string ev = env_val(caller_env, "STRATA_OPTMUS_ENGINE"); !ev.empty()) {
        rp.engine_bin = ev;
        rp.engine_source = "env:STRATA_OPTMUS_ENGINE";
    } else if (!cfg.general.engine_path.empty()) {
        rp.engine_bin = cfg.general.engine_path;
        rp.engine_source = "config:general.engine_path";
    } else {
        std::vector<std::pair<std::string, std::string>> cands;
        if (!self_dir.empty()) {
            cands.push_back({"sibling:strata-optmus-engine", join_norm(self_dir, kEngineAliasName)});
            cands.push_back({"installed:lib/strata-optmus-engine", join_norm(self_dir, "../lib/strata-optmus/strata-optmus-engine")});
            cands.push_back({"sibling:strata", join_norm(self_dir, "strata")});
        }
        const std::string path_alias = find_in_path(kEngineAliasName, path_env);
        if (!path_alias.empty()) cands.push_back({"path:strata-optmus-engine", path_alias});
        cands.push_back({"build:sm60/strata", join_norm(base_cwd, "build/sm60/strata")});
        cands.push_back({"build:sm60/strata-optmus-engine", join_norm(base_cwd, "build/sm60/strata-optmus-engine")});
        cands.push_back({"build:cpu/strata-optmus-engine", join_norm(base_cwd, "build/cpu/strata-optmus-engine")});
        resolve_first_exec(cands, rp.engine_bin, rp.engine_source);
    }

    // 2. Optional companion binaries
    {
        std::string src;
        std::vector<std::pair<std::string, std::string>> nc_cands;
        if (!self_dir.empty()) {
            nc_cands.push_back({"sibling", join_norm(self_dir, "strata-nemochonk-p100")});
            nc_cands.push_back({"installed", join_norm(self_dir, "../lib/strata-optmus/strata-nemochonk-p100")});
        }
        nc_cands.push_back({"path", find_in_path("strata-nemochonk-p100", path_env)});
        nc_cands.push_back({"build:sm60", join_norm(base_cwd, "build/sm60/nemochonk_p100/strata-nemochonk-p100")});
        nc_cands.push_back({"build:sm60_flat", join_norm(base_cwd, "build/sm60/strata-nemochonk-p100")});
        resolve_first_exec(nc_cands, rp.nemochonk_bin, src);
    }
    {
        std::string src;
        std::vector<std::pair<std::string, std::string>> gg_cands;
        if (!self_dir.empty()) {
            gg_cands.push_back({"sibling", join_norm(self_dir, "strata-gguf")});
            gg_cands.push_back({"installed", join_norm(self_dir, "../lib/strata-optmus/strata-gguf")});
        }
        gg_cands.push_back({"build:sm60", join_norm(base_cwd, "build/sm60/strata-gguf")});
        gg_cands.push_back({"build:cpu", join_norm(base_cwd, "build/cpu/strata-gguf")});
        resolve_first_exec(gg_cands, rp.gguf_bin, src);
    }

    // 3. OpenAI-compatible server script (reusing existing terminal/serve/server.py)
    if (overrides.has_server_script && !overrides.server_script.empty()) {
        rp.server_script = overrides.server_script;
    } else if (const std::string ev = env_val(caller_env, "STRATA_OPTMUS_SERVER_SCRIPT"); !ev.empty()) {
        rp.server_script = ev;
    } else if (!cfg.general.server_script.empty()) {
        rp.server_script = cfg.general.server_script;
    } else {
        std::vector<std::string> srv_cands;
        if (!self_dir.empty()) {
            srv_cands.push_back(join_norm(self_dir, "../share/strata-optmus/terminal/serve/server.py"));
            srv_cands.push_back(join_norm(self_dir, "../../terminal/serve/server.py"));
        }
        srv_cands.push_back(join_norm(base_cwd, "terminal/serve/server.py"));
        resolve_first_file(srv_cands, rp.server_script);
    }

    // 4. Python interpreter
    std::string py = overrides.has_python_bin ? overrides.python_bin : cfg.general.python_bin;
    if (py.empty()) py = "python3";
    if (py.find('/') != std::string::npos) {
        rp.python_bin = py;
    } else {
        std::string found = find_in_path(py, path_env);
        rp.python_bin = found.empty() ? py : found;
    }

    return rp;
}

bool build_launch_spec(const Config& base_cfg,
                       const LaunchOverrides& overrides,
                       const EnvMap& caller_env,
                       const XdgPaths& xdg,
                       const ResolvedPaths& paths,
                       LaunchSpec& out_spec,
                       std::string& err) {
    Config cfg = base_cfg;

    // 1. Apply profile presets FIRST (user config / caller env / CLI flags override presets!).
    if (overrides.has_profile) cfg.general.profile = overrides.profile;
    const std::string prof = cfg.general.profile;
    if (prof == "p100-xmad") {
        if (cfg_str_eq_default(cfg.p100.kernel)) cfg.p100.kernel = "xmad";
    } else if (prof == "p100-hfma2") {
        if (cfg_str_eq_default(cfg.p100.kernel)) cfg.p100.kernel = "hfma2";
    } else if (prof == "stock") {
        // Keep stock defaults (no experimental P100 optimizations forced).
    } else if (prof == "p100-conservative") {
        // Conservative memory profile ONLY — never enables experimental P100 kernel flags automatically!
    } else {
        err = "unknown profile '" + prof + "' (expected: p100-conservative, stock, p100-xmad, p100-hfma2)";
        return false;
    }

    // 2. Apply explicit CLI overrides
    if (overrides.has_mode) cfg.general.mode = overrides.mode;
    if (overrides.has_model) cfg.model.path = overrides.model;
    if (overrides.has_pack_dir) cfg.model.pack_dir = overrides.pack_dir;
    if (overrides.has_tokenizer_dir) cfg.model.tokenizer_dir = overrides.tokenizer_dir;
    if (overrides.has_mtp_dir) cfg.model.mtp_dir = overrides.mtp_dir;
    if (overrides.has_model_name) cfg.model.model_name = overrides.model_name;
    if (overrides.has_gpu) cfg.hardware.gpu = overrides.gpu;
    if (overrides.has_context_size) cfg.hardware.context_size = overrides.context_size;
    if (overrides.has_kv_cache) cfg.hardware.kv_cache = overrides.kv_cache;
    if (overrides.has_vram_reserve_mib) cfg.hardware.vram_reserve_mib = overrides.vram_reserve_mib;
    if (overrides.has_ram_keep_gib) cfg.hardware.ram_keep_gib = overrides.ram_keep_gib;
    if (overrides.has_resident_budget_gib) cfg.hardware.resident_budget_gib = overrides.resident_budget_gib;
    if (overrides.has_expert_cache) cfg.hardware.expert_cache = overrides.expert_cache;
    if (overrides.has_conversation_cache_mib) cfg.hardware.conversation_cache_mib = overrides.conversation_cache_mib;
    if (overrides.has_conversation_cache_slots) cfg.hardware.conversation_cache_slots = overrides.conversation_cache_slots;
    if (overrides.has_kv_grow) cfg.hardware.kv_grow = overrides.kv_grow;
    if (overrides.has_host) cfg.server.host = overrides.host;
    if (overrides.has_port) cfg.server.port = overrides.port;
    if (overrides.has_api_key) cfg.server.api_key = overrides.api_key;
    if (overrides.has_idle_unload_s) cfg.server.idle_unload_s = overrides.idle_unload_s;
    if (overrides.has_lazy_load) cfg.server.lazy_load = overrides.lazy_load;
    if (overrides.has_offline) cfg.server.offline = overrides.offline;

    if (overrides.has_kernel) cfg.p100.kernel = overrides.kernel;
    if (overrides.has_smem_grid) cfg.p100.smem_grid = overrides.smem_grid;
    if (overrides.has_smem_signs) cfg.p100.smem_signs = overrides.smem_signs;
    if (overrides.has_prefill_fast) cfg.p100.prefill_fast = overrides.prefill_fast;
    if (overrides.has_half2_prefill) cfg.p100.half2_prefill = overrides.half2_prefill;
    if (overrides.has_hgemm_sm60) cfg.p100.hgemm_sm60 = overrides.hgemm_sm60;
    if (overrides.has_attn_hfma2) cfg.p100.attn_hfma2 = overrides.attn_hfma2;
    if (overrides.has_scores_hfma2) cfg.p100.scores_hfma2 = overrides.scores_hfma2;
    if (overrides.has_q8_hfma2) cfg.p100.q8_hfma2 = overrides.q8_hfma2;
    if (overrides.has_gr_q8_sm60) cfg.p100.gr_q8_sm60 = overrides.gr_q8_sm60;
    if (overrides.has_mtp_hc_q8) cfg.p100.mtp_hc_q8 = overrides.mtp_hc_q8;
    if (overrides.has_mtp_penalty) cfg.p100.mtp_penalty = overrides.mtp_penalty;
    if (overrides.has_mtp_penalty_temp) cfg.p100.mtp_penalty_temp = overrides.mtp_penalty_temp;
    if (overrides.has_df2_hfma2) cfg.p100.df2_hfma2 = overrides.df2_hfma2;
    if (overrides.has_df2_head_q4) cfg.p100.df2_head_q4 = overrides.df2_head_q4;
    if (overrides.has_nvfp4_sm60) cfg.p100.nvfp4_sm60 = overrides.nvfp4_sm60;
    if (overrides.has_nvfp4_avx2_packed) cfg.p100.nvfp4_avx2_packed = overrides.nvfp4_avx2_packed;
    if (overrides.has_kq256) cfg.p100.kq256 = overrides.kq256;

    std::vector<std::string> errors;
    std::vector<std::string> warnings;
    if (!validate_config(cfg, errors, warnings)) {
        err = errors.front();
        return false;
    }

    // 3. Build P100 environment variables map (exact verified STRATA_* variable names).
    EnvMap strata_env;
    std::vector<std::string> unset_env;

    // Preserve any existing STRATA_* vars from caller environment as baseline (explicit CLI flags win below).
    for (const auto& kv : caller_env) {
        // A credential exported in the caller's shell (STRATA_API_KEY...) is not copied here: strata_env is written to
        // runconfig.json. The server child inherits the caller's environment anyway, so its behaviour is unchanged.
        if (kv.first.rfind("STRATA_", 0) == 0 && kv.first.rfind("STRATA_OPTMUS_", 0) != 0 && !is_secret_name(kv.first)) {
            strata_env[kv.first] = kv.second;
        }
    }

    // Kernel selector (xmad / hfma2 / default)
    apply_env_choice(strata_env, unset_env, caller_env,
                     "STRATA_IQ_SM60_IMPL",
                     overrides.has_kernel,
                     cfg.p100.kernel == "xmad" || cfg.p100.kernel == "hfma2",
                     cfg.p100.kernel);

    apply_env_choice(strata_env, unset_env, caller_env,
                     "STRATA_IQ_SM60_SMEM_GRID",
                     overrides.has_smem_grid,
                     cfg.p100.smem_grid > 0,
                     std::to_string(cfg.p100.smem_grid));

    apply_env_choice(strata_env, unset_env, caller_env,
                     "STRATA_IQ_SM60_SMEM_SIGNS",
                     overrides.has_smem_signs,
                     cfg.p100.smem_signs > 0,
                     std::to_string(cfg.p100.smem_signs));

    apply_env_choice(strata_env, unset_env, caller_env,
                     "STRATA_P100_PREFILL_FAST",
                     overrides.has_prefill_fast,
                     cfg.p100.prefill_fast,
                     "1");

    apply_env_choice(strata_env, unset_env, caller_env,
                     "STRATA_PF_H2_SM60",
                     overrides.has_half2_prefill,
                     cfg.p100.half2_prefill,
                     "1");

    apply_env_choice(strata_env, unset_env, caller_env,
                     "STRATA_HGEMM_SM60",
                     overrides.has_hgemm_sm60,
                     cfg.p100.hgemm_sm60 > 0,
                     std::to_string(cfg.p100.hgemm_sm60));

    apply_env_choice(strata_env, unset_env, caller_env,
                     "STRATA_ATTN_SM60_HFMA2",
                     overrides.has_attn_hfma2,
                     cfg.p100.attn_hfma2,
                     "1");

    apply_env_choice(strata_env, unset_env, caller_env,
                     "STRATA_SCORES_DX_HFMA2",
                     overrides.has_scores_hfma2,
                     cfg.p100.scores_hfma2,
                     "1");

    apply_env_choice(strata_env, unset_env, caller_env,
                     "STRATA_Q8_SM60_HFMA2",
                     overrides.has_q8_hfma2,
                     cfg.p100.q8_hfma2,
                     "1");

    // Verified contract (engine/src/kernels/cuda/fused_gr.cu:10988): STRATA_GR_Q8_SM60 must equal "12"!
    apply_env_choice(strata_env, unset_env, caller_env,
                     "STRATA_GR_Q8_SM60",
                     overrides.has_gr_q8_sm60,
                     cfg.p100.gr_q8_sm60,
                     "12");

    apply_env_choice(strata_env, unset_env, caller_env,
                     "STRATA_MTP_HC_Q8",
                     overrides.has_mtp_hc_q8,
                     cfg.p100.mtp_hc_q8,
                     "1");

    apply_env_choice(strata_env, unset_env, caller_env,
                     "STRATA_MTP_PENALTY",
                     overrides.has_mtp_penalty,
                     cfg.p100.mtp_penalty,
                     "1");

    apply_env_choice(strata_env, unset_env, caller_env,
                     "STRATA_MTP_PENALTY_TEMP",
                     overrides.has_mtp_penalty_temp,
                     cfg.p100.mtp_penalty_temp > 0.0,
                     format_gib(cfg.p100.mtp_penalty_temp));

    apply_env_choice(strata_env, unset_env, caller_env,
                     "STRATA_DF2_HFMA2",
                     overrides.has_df2_hfma2,
                     cfg.p100.df2_hfma2,
                     "1");

    apply_env_choice(strata_env, unset_env, caller_env,
                     "STRATA_DF2_HEAD_Q4",
                     overrides.has_df2_head_q4,
                     cfg.p100.df2_head_q4,
                     "1");

    apply_env_choice(strata_env, unset_env, caller_env,
                     "STRATA_NVFP4_SM60",
                     overrides.has_nvfp4_sm60,
                     cfg.p100.nvfp4_sm60 != "off",
                     cfg.p100.nvfp4_sm60);

    apply_env_choice(strata_env, unset_env, caller_env,
                     "STRATA_NVFP4_AVX2_PACKED",
                     overrides.has_nvfp4_avx2_packed,
                     cfg.p100.nvfp4_avx2_packed,
                     "1");

    apply_env_choice(strata_env, unset_env, caller_env,
                     "STRATA_KQ256",
                     overrides.has_kq256,
                     cfg.p100.kq256,
                     "1");

    // 4. Construct effective kernel label for status/logs
    std::string effective_kernel = "default";
    if (auto it = strata_env.find("STRATA_IQ_SM60_IMPL"); it != strata_env.end() && !it->second.empty()) {
        effective_kernel = it->second;
    }

    // 5. Build engine arguments using real Strata CLI flags (verified in generate.cpp / nc_main.cpp)
    LaunchSpec spec;
    spec.mode = cfg.general.mode;
    spec.profile = cfg.general.profile;
    spec.env = strata_env;
    spec.unset_env = unset_env;
    spec.host = cfg.server.host;
    spec.port = cfg.server.port;
    spec.model_path = cfg.model.path;
    spec.kernel_mode = effective_kernel;
    spec.warnings = warnings;

    if (cfg.general.mode == "nemochonk") {
        if (paths.nemochonk_bin.empty()) {
            err = "strata-nemochonk-p100 not found (build with -DSTRATA_ENABLE_CUDA=ON -DSTRATA_EXPERIMENTAL_SM60=ON -DSTRATA_BUILD_NEMOCHONK_P100=ON)";
            return false;
        }
        spec.engine_bin = paths.nemochonk_bin;
        spec.executable = paths.nemochonk_bin;
        spec.argv.push_back(paths.nemochonk_bin);
        if (!cfg.model.path.empty()) {
            spec.argv.push_back("--model");
            spec.argv.push_back(cfg.model.path);
        }
        if (!cfg.hardware.gpu.empty()) {
            spec.argv.push_back("--gpu-ids");
            spec.argv.push_back(cfg.hardware.gpu);
        }
        spec.argv.push_back("--ctx");
        spec.argv.push_back(std::to_string(cfg.hardware.context_size));
        spec.argv.push_back("--vram-reserve-gb");
        spec.argv.push_back(format_gib(static_cast<double>(cfg.hardware.vram_reserve_mib) / 1024.0));
        if (cfg.hardware.conversation_cache_mib > 0) {
            spec.argv.push_back("--conversation-cache-mib");
            spec.argv.push_back(std::to_string(cfg.hardware.conversation_cache_mib));
            spec.argv.push_back("--conversation-cache-slots");
            spec.argv.push_back(std::to_string(cfg.hardware.conversation_cache_slots));
        }
        if (!cfg.model.mtp_dir.empty()) {
            spec.argv.push_back("--mtp");
            spec.argv.push_back("1");
            spec.argv.push_back("--mtp-dir");
            spec.argv.push_back(cfg.model.mtp_dir);
        }
        spec.argv.push_back("--host");
        spec.argv.push_back(cfg.server.host);
        spec.argv.push_back("--port");
        spec.argv.push_back(std::to_string(cfg.server.port));
        if (!cfg.model.model_name.empty()) {
            spec.argv.push_back("--served-model-name");
            spec.argv.push_back(cfg.model.model_name);
        }
        for (const auto& extra : overrides.extra_args) spec.argv.push_back(extra);
        spec.signature = paths.nemochonk_bin;
        out_spec = spec;
        return true;
    }

    // Standard engine (`engine` or `server` mode)
    if (paths.engine_bin.empty()) {
        err = "strata-optmus-engine not found. Set --engine-bin, STRATA_OPTMUS_ENGINE, general.engine_path, or build with CUDA 12.x + sm_60.";
        return false;
    }
    spec.engine_bin = paths.engine_bin;

    // Extra engine arguments: reject flags that `launch` itself controls (a later duplicate would silently win in the
    // engine and make the reported config/state lie) and validate the one-shot token input before anything starts.
    {
        static const char* kControlled[] = {"--native", "--model", "--max-context", "--kv", "--pack", "--gpu"};
        for (const auto& x : overrides.extra_args) {
            for (const char* c : kControlled) {
                if (x == c) {
                    err = "'" + x + "' is controlled by launch; use the matching launch option (--model, --context, --kv, --pack, --gpu) instead of passing it after '--'";
                    return false;
                }
            }
        }
    }
    if (cfg.general.mode == "engine") {
        if (!validate_engine_token_args(overrides.extra_args, cfg.hardware.context_size, err)) return false;
    }

    std::vector<std::string> engine_args;
    if (!cfg.hardware.gpu.empty()) {
        engine_args.push_back("--gpu");
        engine_args.push_back(cfg.hardware.gpu);
    }
    if (!cfg.model.path.empty()) {
        engine_args.push_back("--native");
        engine_args.push_back(cfg.model.path);
    }
    if (!cfg.model.pack_dir.empty()) {
        engine_args.push_back("--pack");
        engine_args.push_back(cfg.model.pack_dir);
    }
    engine_args.push_back("--max-context");
    engine_args.push_back(std::to_string(cfg.hardware.context_size));
    engine_args.push_back("--kv");
    engine_args.push_back(cfg.hardware.kv_cache);
    if (cfg.hardware.kv_grow) {
        engine_args.push_back("--kv-grow");
    }
    engine_args.push_back("--vram-reserve-mib");
    engine_args.push_back(std::to_string(cfg.hardware.vram_reserve_mib));
    if (cfg.hardware.ram_keep_gib > 0.0) {
        engine_args.push_back("--ram-keep-gib");
        engine_args.push_back(format_gib(cfg.hardware.ram_keep_gib));
    }
    if (cfg.hardware.resident_budget_gib > 0.0) {
        engine_args.push_back("--resident-budget-gib");
        engine_args.push_back(format_gib(cfg.hardware.resident_budget_gib));
    }
    engine_args.push_back("--expert-cache");
    engine_args.push_back(cfg.hardware.expert_cache);
    if (cfg.general.mode == "server") {
        engine_args.push_back("--serve");
        engine_args.push_back("--conversation-cache-mib");
        engine_args.push_back(std::to_string(cfg.hardware.conversation_cache_mib));
        engine_args.push_back("--conversation-cache-slots");
        engine_args.push_back(std::to_string(cfg.hardware.conversation_cache_slots));
    }
    if (!cfg.model.mtp_dir.empty()) {
        engine_args.push_back("--mtp");
        engine_args.push_back(cfg.model.mtp_dir);
    }
    for (const auto& extra : overrides.extra_args) engine_args.push_back(extra);

    if (cfg.general.mode == "engine") {
        spec.executable = paths.engine_bin;
        spec.argv.push_back(paths.engine_bin);
        for (const auto& a : engine_args) spec.argv.push_back(a);
        spec.signature = paths.engine_bin;
        out_spec = spec;
        return true;
    }

    // Server mode (reuses existing terminal/serve/server.py with generated runconfig.json)
    if (paths.server_script.empty()) {
        err = "server.py not found (expected terminal/serve/server.py or /usr/share/strata-optmus/terminal/serve/server.py). Use --mode engine to run the engine binary directly.";
        return false;
    }

    std::string model_name = cfg.model.model_name;
    if (model_name.empty() && !cfg.model.path.empty()) {
        model_name = basename_of(cfg.model.path);
    }
    if (model_name.empty()) model_name = "strata-optmus";

    JsonBuilder jb;
    jb.begin_object();
    jb.field_str("exe", paths.engine_bin);
    jb.field_str_array("args", engine_args);
    jb.field_str_map("env", strata_env);
    jb.field_str("host", cfg.server.host);
    jb.field_int("port", cfg.server.port);
    jb.field_str("model_name", model_name);
    if (!cfg.hardware.gpu.empty()) jb.field_str("gpu", cfg.hardware.gpu);
    if (!cfg.model.tokenizer_dir.empty()) jb.field_str("tokenizer", cfg.model.tokenizer_dir);
    if (cfg.server.idle_unload_s > 0.0) jb.field_double("idle_unload_s", cfg.server.idle_unload_s, 1);
    if (cfg.server.lazy_load) jb.field_bool("lazy_load", true);
    jb.end_object();

    spec.write_runconfig = true;
    spec.runconfig_path = xdg.runconfig_file;
    spec.runconfig_json = jb.str() + "\n";

    spec.executable = paths.python_bin;
    spec.argv.push_back(paths.python_bin);
    spec.argv.push_back(paths.server_script);
    spec.argv.push_back("--engine");
    spec.argv.push_back("strata");
    spec.argv.push_back("--config");
    spec.argv.push_back(xdg.runconfig_file);
    spec.argv.push_back("--host");
    spec.argv.push_back(cfg.server.host);
    spec.argv.push_back("--port");
    spec.argv.push_back(std::to_string(cfg.server.port));
    if (cfg.server.offline) spec.argv.push_back("--offline");
    if (cfg.server.lazy_load) spec.argv.push_back("--lazy");
    if (!cfg.model.tokenizer_dir.empty()) {
        spec.argv.push_back("--tokenizer");
        spec.argv.push_back(cfg.model.tokenizer_dir);
    }
    // The key travels in the child's environment (STRATA_API_KEY, which server.py reads): /proc/PID/environ is
    // readable only by the same user, while an --api-key argument is visible to every local user in `ps`.
    if (!cfg.server.api_key.empty()) spec.env["STRATA_API_KEY"] = cfg.server.api_key;
    if (!cfg.hardware.gpu.empty()) {
        spec.argv.push_back("--gpu");
        spec.argv.push_back(cfg.hardware.gpu);
    }
    spec.signature = paths.server_script;

    out_spec = spec;
    return true;
}

}  // namespace strata::optmus
