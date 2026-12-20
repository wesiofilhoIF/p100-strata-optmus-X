#include "config.hpp"
#include "xdg_paths.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <iomanip>
#include <sstream>

namespace strata::optmus {

namespace {

std::string trim(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

std::string strip_toml_comment(const std::string& line) {
    bool in_str = false;
    bool escape = false;
    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (escape) {
            escape = false;
            continue;
        }
        if (in_str && c == '\\') {
            escape = true;
            continue;
        }
        if (c == '"') {
            in_str = !in_str;
            continue;
        }
        if (!in_str && c == '#') {
            return line.substr(0, i);
        }
    }
    return line;
}

std::string toml_escape_str(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    for (char c : s) {
        switch (c) {
            case '\\': out += "\\\\"; break;
            case '"': out += "\\\""; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out.push_back(c); break;
        }
    }
    return out;
}

std::string format_double(double v) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2) << v;
    return oss.str();
}

bool parse_toml_string(const std::string& raw, std::string& out, std::string& err) {
    std::string s = trim(raw);
    if (s.size() >= 2 && s.front() == '"' && s.back() == '"') {
        out.clear();
        for (size_t i = 1; i + 1 < s.size(); ++i) {
            char c = s[i];
            if (c == '\\') {
                if (i + 2 >= s.size()) {
                    err = "unterminated escape sequence in string";
                    return false;
                }
                char n = s[++i];
                switch (n) {
                    case '\\': out.push_back('\\'); break;
                    case '"': out.push_back('"'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default:
                        err = std::string("unsupported escape sequence '\\") + n + "'";
                        return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return true;
    }
    if (s.size() >= 2 && s.front() == '\'' && s.back() == '\'') {
        out = s.substr(1, s.size() - 2);
        return true;
    }
    err = "expected quoted string, got '" + s + "'";
    return false;
}

bool parse_bool(const std::string& raw, bool& out, std::string& err) {
    std::string s = trim(raw);
    if (s == "true" || s == "1" || s == "yes" || s == "on") {
        out = true;
        return true;
    }
    if (s == "false" || s == "0" || s == "no" || s == "off") {
        out = false;
        return true;
    }
    err = "expected boolean (true/false), got '" + s + "'";
    return false;
}

bool parse_int64(const std::string& raw, int64_t& out, std::string& err) {
    std::string s = trim(raw);
    if (s.empty()) {
        err = "expected integer, got empty value";
        return false;
    }
    char* endp = nullptr;
    long long v = std::strtoll(s.c_str(), &endp, 10);
    if (endp == s.c_str() || *endp != '\0') {
        err = "expected integer, got '" + s + "'";
        return false;
    }
    out = static_cast<int64_t>(v);
    return true;
}

bool parse_double(const std::string& raw, double& out, std::string& err) {
    std::string s = trim(raw);
    if (s.empty()) {
        err = "expected number, got empty value";
        return false;
    }
    char* endp = nullptr;
    double v = std::strtod(s.c_str(), &endp);
    if (endp == s.c_str() || *endp != '\0') {
        err = "expected number, got '" + s + "'";
        return false;
    }
    out = v;
    return true;
}

bool in_list(const std::string& val, const std::vector<const char*>& allowed) {
    for (const char* a : allowed) {
        if (val == a) return true;
    }
    return false;
}

bool unquote_if_quoted(const std::string& raw, std::string& out, std::string& err) {
    std::string s = trim(raw);
    if (!s.empty() && (s.front() == '"' || s.front() == '\'')) {
        return parse_toml_string(s, out, err);
    }
    out = s;
    return true;
}

bool set_key_internal(Config& cfg, const std::string& full_key, const std::string& raw, bool strict_toml_quotes, std::string& err) {
    auto read_str = [&](std::string& dst) -> bool {
        if (strict_toml_quotes) return parse_toml_string(raw, dst, err);
        return unquote_if_quoted(raw, dst, err);
    };
    auto read_bool = [&](bool& dst) -> bool {
        if (strict_toml_quotes) {
            std::string t = trim(raw);
            if (t == "true") { dst = true; return true; }
            if (t == "false") { dst = false; return true; }
            err = "expected TOML boolean true/false for '" + full_key + "', got '" + t + "'";
            return false;
        }
        return parse_bool(raw, dst, err);
    };
    auto read_i64 = [&](int64_t& dst) -> bool {
        return parse_int64(raw, dst, err);
    };
    auto read_int = [&](int& dst) -> bool {
        int64_t v = 0;
        if (!parse_int64(raw, v, err)) return false;
        if (v < -2147483648LL || v > 2147483647LL) {
            err = "integer out of 32-bit range for '" + full_key + "'";
            return false;
        }
        dst = static_cast<int>(v);
        return true;
    };
    auto read_dbl = [&](double& dst) -> bool {
        return parse_double(raw, dst, err);
    };

    if (full_key == "general.profile") return read_str(cfg.general.profile);
    if (full_key == "general.mode") return read_str(cfg.general.mode);
    if (full_key == "general.engine_path") return read_str(cfg.general.engine_path);
    if (full_key == "general.server_script") return read_str(cfg.general.server_script);
    if (full_key == "general.python_bin") return read_str(cfg.general.python_bin);
    if (full_key == "general.geometry") return read_str(cfg.general.geometry);

    if (full_key == "model.path") return read_str(cfg.model.path);
    if (full_key == "model.pack_dir") return read_str(cfg.model.pack_dir);
    if (full_key == "model.tokenizer_dir") return read_str(cfg.model.tokenizer_dir);
    if (full_key == "model.mtp_dir") return read_str(cfg.model.mtp_dir);
    if (full_key == "model.model_name") return read_str(cfg.model.model_name);

    if (full_key == "hardware.gpu") return read_str(cfg.hardware.gpu);
    if (full_key == "hardware.context_size") return read_i64(cfg.hardware.context_size);
    if (full_key == "hardware.kv_cache") return read_str(cfg.hardware.kv_cache);
    if (full_key == "hardware.vram_reserve_mib") return read_int(cfg.hardware.vram_reserve_mib);
    if (full_key == "hardware.ram_keep_gib") return read_dbl(cfg.hardware.ram_keep_gib);
    if (full_key == "hardware.resident_budget_gib") return read_dbl(cfg.hardware.resident_budget_gib);
    if (full_key == "hardware.expert_cache") {
        if (strict_toml_quotes) return parse_toml_string(raw, cfg.hardware.expert_cache, err);
        return unquote_if_quoted(raw, cfg.hardware.expert_cache, err);
    }
    if (full_key == "hardware.conversation_cache_mib") return read_i64(cfg.hardware.conversation_cache_mib);
    if (full_key == "hardware.conversation_cache_slots") return read_int(cfg.hardware.conversation_cache_slots);
    if (full_key == "hardware.kv_grow") return read_bool(cfg.hardware.kv_grow);

    if (full_key == "server.host") return read_str(cfg.server.host);
    if (full_key == "server.port") return read_int(cfg.server.port);
    if (full_key == "server.api_key") return read_str(cfg.server.api_key);
    if (full_key == "server.idle_unload_s") return read_dbl(cfg.server.idle_unload_s);
    if (full_key == "server.lazy_load") return read_bool(cfg.server.lazy_load);
    if (full_key == "server.offline") return read_bool(cfg.server.offline);

    if (full_key == "p100.kernel") return read_str(cfg.p100.kernel);
    if (full_key == "p100.smem_grid") return read_int(cfg.p100.smem_grid);
    if (full_key == "p100.smem_signs") return read_int(cfg.p100.smem_signs);
    if (full_key == "p100.prefill_fast") return read_bool(cfg.p100.prefill_fast);
    if (full_key == "p100.half2_prefill") return read_bool(cfg.p100.half2_prefill);
    if (full_key == "p100.hgemm_sm60") return read_int(cfg.p100.hgemm_sm60);
    if (full_key == "p100.attn_hfma2") return read_bool(cfg.p100.attn_hfma2);
    if (full_key == "p100.scores_hfma2") return read_bool(cfg.p100.scores_hfma2);
    if (full_key == "p100.q8_hfma2") return read_bool(cfg.p100.q8_hfma2);
    if (full_key == "p100.gr_q8_sm60") return read_bool(cfg.p100.gr_q8_sm60);
    if (full_key == "p100.mtp_hc_q8") return read_bool(cfg.p100.mtp_hc_q8);
    if (full_key == "p100.mtp_penalty") return read_bool(cfg.p100.mtp_penalty);
    if (full_key == "p100.mtp_penalty_temp") return read_dbl(cfg.p100.mtp_penalty_temp);
    if (full_key == "p100.df2_hfma2") return read_bool(cfg.p100.df2_hfma2);
    if (full_key == "p100.df2_head_q4") return read_bool(cfg.p100.df2_head_q4);
    if (full_key == "p100.nvfp4_sm60") return read_str(cfg.p100.nvfp4_sm60);
    if (full_key == "p100.nvfp4_avx2_packed") return read_bool(cfg.p100.nvfp4_avx2_packed);
    if (full_key == "p100.kq256") return read_bool(cfg.p100.kq256);

    err = "unknown configuration key '" + full_key + "'";
    return false;
}

}  // namespace

Config default_config() {
    return Config{};
}

bool parse_config_toml(const std::string& text, Config& out, std::string& err) {
    Config cfg = default_config();
    std::istringstream iss(text);
    std::string line;
    std::string section;
    int lineno = 0;

    while (std::getline(iss, line)) {
        ++lineno;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::string cleaned = trim(strip_toml_comment(line));
        if (cleaned.empty()) continue;

        if (cleaned.front() == '[' && cleaned.back() == ']') {
            section = trim(cleaned.substr(1, cleaned.size() - 2));
            if (section.empty() || !in_list(section, {"general", "model", "hardware", "server", "p100"})) {
                err = "line " + std::to_string(lineno) + ": unknown TOML section '[" + section + "]'";
                return false;
            }
            continue;
        }

        size_t eq = cleaned.find('=');
        if (eq == std::string::npos) {
            err = "line " + std::to_string(lineno) + ": expected key = value";
            return false;
        }
        std::string k = trim(cleaned.substr(0, eq));
        std::string v = trim(cleaned.substr(eq + 1));
        std::string full_key = section.empty() ? k : (section + "." + k);

        std::string kerr;
        if (!set_key_internal(cfg, full_key, v, true, kerr)) {
            err = "line " + std::to_string(lineno) + ": " + kerr;
            return false;
        }
    }

    out = cfg;
    return true;
}

bool load_config_file(const std::string& path, Config& out, bool& existed, std::string& err) {
    out = default_config();
    existed = file_exists(path);
    if (!existed) return true;
    std::string text;
    if (!read_text_file(path, text, err)) return false;
    return parse_config_toml(text, out, err);
}

std::string serialize_config_toml(const Config& cfg) {
    std::ostringstream oss;
    oss << "# P100 Strata Optmus X configuration\n";
    oss << "# All experimental P100 kernel flags default to off.\n\n";

    oss << "[general]\n";
    oss << "profile = \"" << toml_escape_str(cfg.general.profile) << "\"\n";
    oss << "mode = \"" << toml_escape_str(cfg.general.mode) << "\"\n";
    oss << "engine_path = \"" << toml_escape_str(cfg.general.engine_path) << "\"\n";
    oss << "server_script = \"" << toml_escape_str(cfg.general.server_script) << "\"\n";
    oss << "python_bin = \"" << toml_escape_str(cfg.general.python_bin) << "\"\n";
    oss << "geometry = \"" << toml_escape_str(cfg.general.geometry) << "\"\n\n";

    oss << "[model]\n";
    oss << "path = \"" << toml_escape_str(cfg.model.path) << "\"\n";
    oss << "pack_dir = \"" << toml_escape_str(cfg.model.pack_dir) << "\"\n";
    oss << "tokenizer_dir = \"" << toml_escape_str(cfg.model.tokenizer_dir) << "\"\n";
    oss << "mtp_dir = \"" << toml_escape_str(cfg.model.mtp_dir) << "\"\n";
    oss << "model_name = \"" << toml_escape_str(cfg.model.model_name) << "\"\n\n";

    oss << "[hardware]\n";
    oss << "gpu = \"" << toml_escape_str(cfg.hardware.gpu) << "\"\n";
    oss << "context_size = " << cfg.hardware.context_size << "\n";
    oss << "kv_cache = \"" << toml_escape_str(cfg.hardware.kv_cache) << "\"\n";
    oss << "vram_reserve_mib = " << cfg.hardware.vram_reserve_mib << "\n";
    oss << "ram_keep_gib = " << format_double(cfg.hardware.ram_keep_gib) << "\n";
    oss << "resident_budget_gib = " << format_double(cfg.hardware.resident_budget_gib) << "\n";
    oss << "expert_cache = \"" << toml_escape_str(cfg.hardware.expert_cache) << "\"\n";
    oss << "conversation_cache_mib = " << cfg.hardware.conversation_cache_mib << "\n";
    oss << "conversation_cache_slots = " << cfg.hardware.conversation_cache_slots << "\n";
    oss << "kv_grow = " << (cfg.hardware.kv_grow ? "true" : "false") << "\n\n";

    oss << "[server]\n";
    oss << "host = \"" << toml_escape_str(cfg.server.host) << "\"\n";
    oss << "port = " << cfg.server.port << "\n";
    oss << "api_key = \"" << toml_escape_str(cfg.server.api_key) << "\"\n";
    oss << "idle_unload_s = " << format_double(cfg.server.idle_unload_s) << "\n";
    oss << "lazy_load = " << (cfg.server.lazy_load ? "true" : "false") << "\n";
    oss << "offline = " << (cfg.server.offline ? "true" : "false") << "\n\n";

    oss << "[p100]\n";
    oss << "kernel = \"" << toml_escape_str(cfg.p100.kernel) << "\"\n";
    oss << "smem_grid = " << cfg.p100.smem_grid << "\n";
    oss << "smem_signs = " << cfg.p100.smem_signs << "\n";
    oss << "prefill_fast = " << (cfg.p100.prefill_fast ? "true" : "false") << "\n";
    oss << "half2_prefill = " << (cfg.p100.half2_prefill ? "true" : "false") << "\n";
    oss << "hgemm_sm60 = " << cfg.p100.hgemm_sm60 << "\n";
    oss << "attn_hfma2 = " << (cfg.p100.attn_hfma2 ? "true" : "false") << "\n";
    oss << "scores_hfma2 = " << (cfg.p100.scores_hfma2 ? "true" : "false") << "\n";
    oss << "q8_hfma2 = " << (cfg.p100.q8_hfma2 ? "true" : "false") << "\n";
    oss << "gr_q8_sm60 = " << (cfg.p100.gr_q8_sm60 ? "true" : "false") << "\n";
    oss << "mtp_hc_q8 = " << (cfg.p100.mtp_hc_q8 ? "true" : "false") << "\n";
    oss << "mtp_penalty = " << (cfg.p100.mtp_penalty ? "true" : "false") << "\n";
    oss << "mtp_penalty_temp = " << format_double(cfg.p100.mtp_penalty_temp) << "\n";
    oss << "df2_hfma2 = " << (cfg.p100.df2_hfma2 ? "true" : "false") << "\n";
    oss << "df2_head_q4 = " << (cfg.p100.df2_head_q4 ? "true" : "false") << "\n";
    oss << "nvfp4_sm60 = \"" << toml_escape_str(cfg.p100.nvfp4_sm60) << "\"\n";
    oss << "nvfp4_avx2_packed = " << (cfg.p100.nvfp4_avx2_packed ? "true" : "false") << "\n";
    oss << "kq256 = " << (cfg.p100.kq256 ? "true" : "false") << "\n";
    return oss.str();
}

bool save_config_file(const std::string& path, const Config& cfg, std::string& err) {
    return write_private_file_atomic(path, serialize_config_toml(cfg), err);
}

bool validate_config(const Config& cfg,
                     std::vector<std::string>& errors,
                     std::vector<std::string>& warnings) {
    errors.clear();
    warnings.clear();

    if (!in_list(cfg.general.profile, {"p100-conservative", "stock", "p100-xmad", "p100-hfma2"})) {
        errors.push_back("general.profile must be one of: p100-conservative, stock, p100-xmad, p100-hfma2");
    }
    if (!in_list(cfg.general.mode, {"server", "engine", "nemochonk"})) {
        errors.push_back("general.mode must be one of: server, engine, nemochonk");
    }
    if (!in_list(cfg.general.geometry, {"q4_lite", "flash_next", "q4_mid", "q4_big", "q4_deep"})) {
        errors.push_back("general.geometry must be one of: q4_lite, flash_next, q4_mid, q4_big, q4_deep");
    }
    if (cfg.general.python_bin.empty()) {
        errors.push_back("general.python_bin must not be empty");
    }

    if (cfg.hardware.context_size < 256 || cfg.hardware.context_size > 1048576) {
        errors.push_back("hardware.context_size must be between 256 and 1048576");
    }
    if (!in_list(cfg.hardware.kv_cache, {"int8", "q4_0", "fp16", "k8v4", "fp8"})) {
        errors.push_back("hardware.kv_cache must be one of: int8, q4_0, fp16, k8v4, fp8");
    }
    if (cfg.hardware.vram_reserve_mib < 0) {
        errors.push_back("hardware.vram_reserve_mib must be >= 0");
    }
    if (cfg.hardware.ram_keep_gib < 0.0) {
        errors.push_back("hardware.ram_keep_gib must be >= 0");
    }
    if (cfg.hardware.resident_budget_gib < 0.0) {
        errors.push_back("hardware.resident_budget_gib must be >= 0");
    }
    if (cfg.hardware.expert_cache != "auto") {
        int64_t val = 0;
        std::string ierr;
        if (!parse_int64(cfg.hardware.expert_cache, val, ierr) || val < 0) {
            errors.push_back("hardware.expert_cache must be 'auto' or a non-negative integer");
        }
    }
    if (cfg.hardware.conversation_cache_mib < 0) {
        errors.push_back("hardware.conversation_cache_mib must be >= 0");
    }
    if (cfg.hardware.conversation_cache_slots < 0) {
        errors.push_back("hardware.conversation_cache_slots must be >= 0");
    }

    if (cfg.server.host.empty()) {
        errors.push_back("server.host must not be empty");
    }
    if (cfg.server.port < 1 || cfg.server.port > 65535) {
        errors.push_back("server.port must be between 1 and 65535");
    }
    if (cfg.server.idle_unload_s < 0.0) {
        errors.push_back("server.idle_unload_s must be >= 0");
    }

    if (!in_list(cfg.p100.kernel, {"default", "xmad", "hfma2"})) {
        errors.push_back("p100.kernel must be one of: default, xmad, hfma2");
    }
    if (cfg.p100.smem_grid < 0 || cfg.p100.smem_grid > 3) {
        errors.push_back("p100.smem_grid must be 0, 1 (gate/up), 2 (down), or 3 (both)");
    }
    if (cfg.p100.smem_signs < 0 || cfg.p100.smem_signs > 3) {
        errors.push_back("p100.smem_signs must be 0, 1 (gate/up), 2 (down), or 3 (both)");
    }
    if (cfg.p100.hgemm_sm60 < 0) {
        errors.push_back("p100.hgemm_sm60 must be >= 0");
    }
    if (cfg.p100.mtp_penalty_temp < 0.0) {
        errors.push_back("p100.mtp_penalty_temp must be >= 0");
    }
    if (!in_list(cfg.p100.nvfp4_sm60, {"off", "1", "gu", "down", "dequant"})) {
        errors.push_back("p100.nvfp4_sm60 must be one of: off, 1, gu, down, dequant");
    }

    // Warnings (non-fatal)
    if (cfg.server.port == kHubReservedPort) {
        warnings.push_back("server.port is set to 20120, which is conventionally reserved for the local LLM hub; avoid occupying it unintentionally");
    }
    if (cfg.server.host != "127.0.0.1" && cfg.server.host != "::1" && cfg.server.host != "localhost" && cfg.server.api_key.empty()) {
        warnings.push_back("server.host exposes the server beyond localhost without server.api_key configured");
    }
    const bool effective_xmad = (cfg.p100.kernel == "xmad") ||
                                (cfg.p100.kernel == "default" && cfg.general.profile == "p100-xmad");
    if ((cfg.p100.smem_grid > 0 || cfg.p100.smem_signs > 0) && !effective_xmad) {
        warnings.push_back("p100.smem_grid/p100.smem_signs only take effect when STRATA_IQ_SM60_IMPL=xmad (p100.kernel = \"xmad\")");
    }
    if (cfg.hardware.context_size >= 262144) {
        warnings.push_back("256K+ context (e.g. with KV q4_0) is a validation target on Tesla P100 16 GB / 16 GB RAM, not a hardware guarantee");
    }
    if (cfg.hardware.resident_budget_gib > 0.0 && cfg.hardware.ram_keep_gib == 0.0) {
        warnings.push_back("hardware.ram_keep_gib is 0 with a non-zero resident_budget_gib; on a 16 GB RAM host, keep >= 3-4 GiB free to avoid swapping/OOM");
    }
    if (cfg.p100.nvfp4_sm60 != "off" && cfg.general.geometry == "q4_lite") {
        warnings.push_back("p100.nvfp4_sm60 targets NVFP4 (type 40, e.g. flash_next geometry) and does not accelerate Qwen4 ISTA IQ3_XXS on q4_lite");
    }

    return errors.empty();
}

std::vector<std::string> list_config_keys() {
    return {
        "general.profile",
        "general.mode",
        "general.engine_path",
        "general.server_script",
        "general.python_bin",
        "general.geometry",
        "model.path",
        "model.pack_dir",
        "model.tokenizer_dir",
        "model.mtp_dir",
        "model.model_name",
        "hardware.gpu",
        "hardware.context_size",
        "hardware.kv_cache",
        "hardware.vram_reserve_mib",
        "hardware.ram_keep_gib",
        "hardware.resident_budget_gib",
        "hardware.expert_cache",
        "hardware.conversation_cache_mib",
        "hardware.conversation_cache_slots",
        "hardware.kv_grow",
        "server.host",
        "server.port",
        "server.api_key",
        "server.idle_unload_s",
        "server.lazy_load",
        "server.offline",
        "p100.kernel",
        "p100.smem_grid",
        "p100.smem_signs",
        "p100.prefill_fast",
        "p100.half2_prefill",
        "p100.hgemm_sm60",
        "p100.attn_hfma2",
        "p100.scores_hfma2",
        "p100.q8_hfma2",
        "p100.gr_q8_sm60",
        "p100.mtp_hc_q8",
        "p100.mtp_penalty",
        "p100.mtp_penalty_temp",
        "p100.df2_hfma2",
        "p100.df2_head_q4",
        "p100.nvfp4_sm60",
        "p100.nvfp4_avx2_packed",
        "p100.kq256",
    };
}

bool config_get(const Config& cfg, const std::string& key, std::string& value, std::string& err) {
    if (key == "general.profile") value = cfg.general.profile;
    else if (key == "general.mode") value = cfg.general.mode;
    else if (key == "general.engine_path") value = cfg.general.engine_path;
    else if (key == "general.server_script") value = cfg.general.server_script;
    else if (key == "general.python_bin") value = cfg.general.python_bin;
    else if (key == "general.geometry") value = cfg.general.geometry;
    else if (key == "model.path") value = cfg.model.path;
    else if (key == "model.pack_dir") value = cfg.model.pack_dir;
    else if (key == "model.tokenizer_dir") value = cfg.model.tokenizer_dir;
    else if (key == "model.mtp_dir") value = cfg.model.mtp_dir;
    else if (key == "model.model_name") value = cfg.model.model_name;
    else if (key == "hardware.gpu") value = cfg.hardware.gpu;
    else if (key == "hardware.context_size") value = std::to_string(cfg.hardware.context_size);
    else if (key == "hardware.kv_cache") value = cfg.hardware.kv_cache;
    else if (key == "hardware.vram_reserve_mib") value = std::to_string(cfg.hardware.vram_reserve_mib);
    else if (key == "hardware.ram_keep_gib") value = format_double(cfg.hardware.ram_keep_gib);
    else if (key == "hardware.resident_budget_gib") value = format_double(cfg.hardware.resident_budget_gib);
    else if (key == "hardware.expert_cache") value = cfg.hardware.expert_cache;
    else if (key == "hardware.conversation_cache_mib") value = std::to_string(cfg.hardware.conversation_cache_mib);
    else if (key == "hardware.conversation_cache_slots") value = std::to_string(cfg.hardware.conversation_cache_slots);
    else if (key == "hardware.kv_grow") value = cfg.hardware.kv_grow ? "true" : "false";
    else if (key == "server.host") value = cfg.server.host;
    else if (key == "server.port") value = std::to_string(cfg.server.port);
    else if (key == "server.api_key") value = cfg.server.api_key;
    else if (key == "server.idle_unload_s") value = format_double(cfg.server.idle_unload_s);
    else if (key == "server.lazy_load") value = cfg.server.lazy_load ? "true" : "false";
    else if (key == "server.offline") value = cfg.server.offline ? "true" : "false";
    else if (key == "p100.kernel") value = cfg.p100.kernel;
    else if (key == "p100.smem_grid") value = std::to_string(cfg.p100.smem_grid);
    else if (key == "p100.smem_signs") value = std::to_string(cfg.p100.smem_signs);
    else if (key == "p100.prefill_fast") value = cfg.p100.prefill_fast ? "true" : "false";
    else if (key == "p100.half2_prefill") value = cfg.p100.half2_prefill ? "true" : "false";
    else if (key == "p100.hgemm_sm60") value = std::to_string(cfg.p100.hgemm_sm60);
    else if (key == "p100.attn_hfma2") value = cfg.p100.attn_hfma2 ? "true" : "false";
    else if (key == "p100.scores_hfma2") value = cfg.p100.scores_hfma2 ? "true" : "false";
    else if (key == "p100.q8_hfma2") value = cfg.p100.q8_hfma2 ? "true" : "false";
    else if (key == "p100.gr_q8_sm60") value = cfg.p100.gr_q8_sm60 ? "true" : "false";
    else if (key == "p100.mtp_hc_q8") value = cfg.p100.mtp_hc_q8 ? "true" : "false";
    else if (key == "p100.mtp_penalty") value = cfg.p100.mtp_penalty ? "true" : "false";
    else if (key == "p100.mtp_penalty_temp") value = format_double(cfg.p100.mtp_penalty_temp);
    else if (key == "p100.df2_hfma2") value = cfg.p100.df2_hfma2 ? "true" : "false";
    else if (key == "p100.df2_head_q4") value = cfg.p100.df2_head_q4 ? "true" : "false";
    else if (key == "p100.nvfp4_sm60") value = cfg.p100.nvfp4_sm60;
    else if (key == "p100.nvfp4_avx2_packed") value = cfg.p100.nvfp4_avx2_packed ? "true" : "false";
    else if (key == "p100.kq256") value = cfg.p100.kq256 ? "true" : "false";
    else {
        err = "unknown configuration key '" + key + "'";
        return false;
    }
    return true;
}

bool config_set(Config& cfg, const std::string& key, const std::string& raw_value, std::string& err) {
    Config candidate = cfg;
    if (!set_key_internal(candidate, key, raw_value, false, err)) return false;
    std::vector<std::string> errors;
    std::vector<std::string> warnings;
    if (!validate_config(candidate, errors, warnings)) {
        err = errors.front();
        return false;
    }
    cfg = candidate;
    return true;
}

bool config_unset(Config& cfg, const std::string& key, std::string& err) {
    const Config def = default_config();
    std::string def_val;
    if (!config_get(def, key, def_val, err)) return false;
    return config_set(cfg, key, def_val, err);
}

}  // namespace strata::optmus
