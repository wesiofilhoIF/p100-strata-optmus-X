#pragma once

#include "cli_types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::optmus {

// ---- Token input (shared by `benchmark` and `launch --mode engine`) -------------------------------------------

inline constexpr size_t kMaxTokenFileBytes = 8u * 1024u * 1024u;
inline constexpr size_t kMaxTokenCount = 4u * 1024u * 1024u;
inline constexpr int64_t kMaxTokenId = 2147483647;  // the engine reads token ids as int32

// Accepts "1,2,3" or whitespace/comma separated ids. Rejects empty input, empty fields ("1,,2"), signs,
// non-digits, ids above kMaxTokenId and more than kMaxTokenCount ids.
bool parse_token_list(const std::string& text, std::vector<int64_t>& out, std::string& err);
bool load_token_file(const std::string& path, std::vector<int64_t>& out, std::string& err);
std::string join_tokens(const std::vector<int64_t>& tokens);

// "512,2048" -> {512, 2048}. Positive ints only, at most 64 entries, no duplicates.
bool parse_pp_list(const std::string& text, std::vector<int>& out, std::string& err);

// Deterministic synthetic prompt of exactly n ids in [1000, 51000). Used only when no token input is given.
std::vector<int64_t> synth_prompt(int n);

// True when the engine args (after "--") already carry token input or serve mode, so a one-shot run is valid.
bool engine_args_have_token_input(const std::vector<std::string>& args);
bool engine_args_have_flag(const std::vector<std::string>& args, const std::string& flag);

// ---- Measurement helpers ---------------------------------------------------------------------------------------

struct Stats {
    int n = 0;
    double mean = 0.0;
    double min = 0.0;
    double max = 0.0;
    double stddev = 0.0;  // sample standard deviation (n-1); 0 when n < 2
};
Stats compute_stats(const std::vector<double>& v);

struct EngineMetrics {
    bool have_prefill = false;
    bool have_decode = false;
    int64_t prefill_tokens = 0;
    double prefill_ms = 0.0;
    double prefill_tps = 0.0;
    double ttft_ms = -1.0;
    int64_t decode_tokens = 0;
    double decode_ms = 0.0;
    double decode_tps = 0.0;
    std::vector<int64_t> output_tokens;
    bool have_output = false;
};

// Parses what the engine really printed: the Flash-Next path ("prefill ... -> X tok/s", "decode ... -> X tok/s",
// "output  : ids") and the Qwen3.6/Qwen4 path ("strata-q36: prompt N tokens in X ms (Y tok/s), M generated in ...").
// Never invents a number: fields stay unset when the line is absent.
bool parse_engine_metrics(const std::string& text, EngineMetrics& out);

struct NemoRow {
    std::string mode;
    int gpus = 0;
    int prompt_tokens = 0;
    int gen_tokens = 0;
    double pp_tps = 0.0;
    double tg_tps = 0.0;
    double hit_pct = 0.0;
};
// Parses the markdown table printed by strata-nemochonk-p100 --bench.
std::vector<NemoRow> parse_nemochonk_table(const std::string& text);

// ---- Subprocess environment ------------------------------------------------------------------------------------

// Every experimental P100 switch the CLI knows. A benchmark starts from a clean baseline: all of these are removed
// from the child's environment, then the requested kernel is applied.
const std::vector<std::string>& p100_env_keys();

struct BenchEnv {
    EnvMap set;
    std::vector<std::string> unset;
};
// kernel: "default" (stock path: nothing set), "xmad" or "hfma2" (STRATA_IQ_SM60_IMPL). Other STRATA_P100 keys
// inherited from the caller are always unset. Returns false (err set) for an unknown kernel.
bool build_bench_env(const std::string& kernel, const EnvMap& caller_env, BenchEnv& out, std::string& err);

}  // namespace strata::optmus
