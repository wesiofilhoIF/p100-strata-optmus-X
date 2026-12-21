#include "bench.hpp"
#include "xdg_paths.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <cstring>
#include <set>

namespace strata::optmus {

namespace {

bool parse_u64(const std::string& s, uint64_t& out) {
    if (s.empty() || s.size() > 19) return false;
    uint64_t v = 0;
    for (char c : s) {
        if (c < '0' || c > '9') return false;
        v = v * 10 + static_cast<uint64_t>(c - '0');
    }
    out = v;
    return true;
}

// Calls `accept(rest)` for every line that starts (after optional blanks) with `prefix` followed by a non-identifier
// character, in order, with the rest of the line (CR stripped). Returns true if `accept` returned true for at least one;
// when several lines are valid the LAST one wins (a final summary supersedes earlier warm-up or progress lines).
// Diagnostics that merely start with the same word ("prefill: half2 experts active") are skipped because they do not parse.
template <typename F>
bool scan_lines(const std::string& text, const std::string& prefix, F accept) {
    bool any = false;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t eol = text.find('\n', pos);
        if (eol == std::string::npos) eol = text.size();
        size_t b = pos;
        while (b < eol && (text[b] == ' ' || text[b] == '\t')) ++b;
        size_t e = eol;
        while (e > b && text[e - 1] == '\r') --e;
        if (e - b > prefix.size() && text.compare(b, prefix.size(), prefix) == 0) {
            const char c = text[b + prefix.size()];
            const bool ident = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
            if (!ident) {
                if (accept(text.substr(b + prefix.size(), e - (b + prefix.size())))) any = true;
            }
        }
        pos = eol + 1;
    }
    return any;
}

// Strict: "<N> tokens in <X> ms -> <Y> tok/s" with nothing else but an optional "(time to first token <T> ms)" after it.
// Numbers must be plain finite non-negative decimals; "nan", "inf", hex floats and exponents are not metrics.
bool plain_number(const char* p, double& v, const char** endp) {
    const char* q = p;
    if (*q < '0' || *q > '9') return false;
    while ((*q >= '0' && *q <= '9') || *q == '.') ++q;
    char* e = nullptr;
    v = std::strtod(p, &e);
    if (e != q) return false;
    *endp = q;
    return std::isfinite(v) && v >= 0.0;
}

const char* skip_blanks(const char* p) {
    while (*p == ' ' || *p == '\t') ++p;
    return p;
}

bool parse_tokens_ms_tps(const std::string& rest, int64_t& n, double& ms, double& tps, double* ttft) {
    const char* p = skip_blanks(rest.c_str());
    if (*p < '0' || *p > '9') return false;
    long long nn = 0;
    int digits = 0;
    while (*p >= '0' && *p <= '9') {
        if (++digits > 15) return false;
        nn = nn * 10 + (*p - '0');
        ++p;
    }
    p = skip_blanks(p);
    if (std::strncmp(p, "tokens", 6) != 0) return false;
    p = skip_blanks(p + 6);
    if (std::strncmp(p, "in", 2) != 0 || (p[2] != ' ' && p[2] != '\t')) return false;
    p = skip_blanks(p + 2);
    double m = 0, t = 0;
    const char* e = nullptr;
    if (!plain_number(p, m, &e)) return false;
    p = skip_blanks(e);
    if (std::strncmp(p, "ms", 2) != 0) return false;
    p = skip_blanks(p + 2);
    if (std::strncmp(p, "->", 2) != 0) return false;
    p = skip_blanks(p + 2);
    if (!plain_number(p, t, &e)) return false;
    p = skip_blanks(e);
    if (std::strncmp(p, "tok/s", 5) != 0) return false;
    p += 5;
    double tt = -1.0;
    p = skip_blanks(p);
    if (*p != '\0') {
        // only the documented trailer is tolerated
        if (std::strncmp(p, "(time to first token", 20) != 0) return false;
        const char* f = skip_blanks(p + 20);
        const char* fe = nullptr;
        if (!plain_number(f, tt, &fe)) return false;
        fe = skip_blanks(fe);
        if (std::strncmp(fe, "ms", 2) != 0) return false;
        fe = skip_blanks(fe + 2);
        if (*fe != ')') return false;                      // the trailer is "(time to first token <T> ms)"
        if (*skip_blanks(fe + 1) != '\0') return false;   // nothing after it
    }
    n = nn;
    ms = m;
    tps = t;
    if (ttft) *ttft = tt;
    return true;
}

// strata-q36 summary, after "strata-q36:". Both forms printed by q36_engine.cu are accepted (all numbers plain, finite, >= 0):
//   " prompt N tokens in X ms (Y tok/s), M generated in Z ms (W tok/s)"
//   " prompt N tokens in X ms, M generated in Z ms (W tok/s), MTP D drafts: A of B accepted (P%)"   (MTP; no prompt tok/s)
// Lines such as "prompt experts on ..." or "prompt chunk (...)" simply do not parse. A missing prompt rate is derived from N and X.
bool parse_q36_summary(const std::string& rest, int64_t& pn, double& pms, double& pt, int64_t& gn, double& gms, double& gt) {
    const char* p = skip_blanks(rest.c_str());
    if (std::strncmp(p, "prompt", 6) != 0) return false;
    p = skip_blanks(p + 6);
    auto uint_at = [&](int64_t& v) {
        if (*p < '0' || *p > '9') return false;
        long long x = 0;
        int digits = 0;
        while (*p >= '0' && *p <= '9') { if (++digits > 15) return false; x = x * 10 + (*p - '0'); ++p; }
        v = x;
        p = skip_blanks(p);
        return true;
    };
    auto word = [&](const char* w) {
        const size_t n = std::strlen(w);
        if (std::strncmp(p, w, n) != 0) return false;
        p = skip_blanks(p + n);
        return true;
    };
    const char* e = nullptr;
    if (!uint_at(pn) || !word("tokens") || !word("in")) return false;
    if (!plain_number(p, pms, &e)) return false;
    p = skip_blanks(e);
    if (!word("ms")) return false;
    bool have_pt = false;
    if (*p == '(') {
        p = skip_blanks(p + 1);
        if (!plain_number(p, pt, &e)) return false;
        p = skip_blanks(e);
        if (!word("tok/s") || *p != ')') return false;
        p = skip_blanks(p + 1);
        have_pt = true;
    }
    if (*p != ',') return false;
    p = skip_blanks(p + 1);
    if (!uint_at(gn) || !word("generated") || !word("in")) return false;
    if (!plain_number(p, gms, &e)) return false;
    p = skip_blanks(e);
    if (!word("ms") || *p != '(') return false;
    p = skip_blanks(p + 1);
    if (!plain_number(p, gt, &e)) return false;
    p = skip_blanks(e);
    if (!word("tok/s") || *p != ')') return false;
    p = skip_blanks(p + 1);
    if (*p != '\0') {   // only the MTP statistics may follow
        if (*p != ',') return false;
        p = skip_blanks(p + 1);
        if (std::strncmp(p, "MTP", 3) != 0) return false;
    }
    if (!have_pt) pt = pms > 0.0 ? static_cast<double>(pn) * 1000.0 / pms : 0.0;
    return true;
}

}  // namespace

bool parse_token_list(const std::string& text, std::vector<int64_t>& out, std::string& err) {
    out.clear();
    if (text.find('\0') != std::string::npos) {
        err = "token input contains a NUL byte";
        return false;
    }
    auto ws = [](char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; };
    // Trim, then split on commas: every comma-separated field must be non-empty. Inside a field, whitespace
    // (newlines in a token file) separates ids too.
    size_t b = 0, e = text.size();
    while (b < e && ws(text[b])) ++b;
    while (e > b && ws(text[e - 1])) --e;
    if (b == e) {
        err = "token list is empty";
        return false;
    }
    auto add = [&](const std::string& tok) -> bool {
        uint64_t v = 0;
        if (!parse_u64(tok, v) || v > static_cast<uint64_t>(kMaxTokenId)) {
            err = "invalid token id '" + tok.substr(0, 24) + "' (expected integers in 0.." + std::to_string(kMaxTokenId) + ")";
            return false;
        }
        if (out.size() >= kMaxTokenCount) {
            err = "too many token ids (max " + std::to_string(kMaxTokenCount) + ")";
            return false;
        }
        out.push_back(static_cast<int64_t>(v));
        return true;
    };
    size_t pos = b;
    while (pos <= e) {
        size_t comma = text.find(',', pos);
        if (comma == std::string::npos || comma > e) comma = e;
        size_t fb = pos, fe = comma;
        while (fb < fe && ws(text[fb])) ++fb;
        while (fe > fb && ws(text[fe - 1])) --fe;
        if (fb == fe) {
            err = "empty field in token list";
            return false;
        }
        size_t i = fb;
        while (i < fe) {
            while (i < fe && ws(text[i])) ++i;
            size_t j = i;
            while (j < fe && !ws(text[j])) ++j;
            if (j > i && !add(text.substr(i, j - i))) return false;
            i = j;
        }
        if (comma >= e) break;
        pos = comma + 1;
    }
    return true;
}

bool load_token_file(const std::string& path, std::vector<int64_t>& out, std::string& err) {
    // One descriptor for type, size and content: no is_regular_file()/file_size()/read() gap to race, and a FIFO or device is
    // refused instead of blocking or reading forever. A symlink is followed (the user named the path on purpose).
    std::string text, rerr;
    if (!read_regular_file(path, text, rerr, kMaxTokenFileBytes)) {
        err = "token file: " + rerr;
        return false;
    }
    if (!parse_token_list(text, out, err)) {
        err = "token file '" + path + "': " + err;
        return false;
    }
    return true;
}

std::string join_tokens(const std::vector<int64_t>& tokens) {
    std::string s;
    s.reserve(tokens.size() * 6);
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (i) s.push_back(',');
        s += std::to_string(tokens[i]);
    }
    return s;
}

bool parse_pp_list(const std::string& text, std::vector<int>& out, std::string& err) {
    out.clear();
    std::vector<int64_t> v;
    if (!parse_token_list(text, v, err)) {
        err = "--pp: " + err;
        return false;
    }
    std::set<int64_t> seen;
    for (int64_t x : v) {
        if (x < 1 || x > 1048576) {
            err = "--pp: prefill length " + std::to_string(x) + " out of range (1..1048576)";
            return false;
        }
        if (!seen.insert(x).second) {
            err = "--pp: duplicate prefill length " + std::to_string(x);
            return false;
        }
        out.push_back(static_cast<int>(x));
    }
    if (out.size() > 64) {
        err = "--pp: at most 64 prefill lengths";
        return false;
    }
    return true;
}

std::vector<int64_t> synth_prompt(int n) {
    std::vector<int64_t> v;
    if (n <= 0) return v;
    v.reserve(static_cast<size_t>(n));
    uint64_t x = 0x9E3779B97F4A7C15ull;  // fixed seed: every run and every host builds the same prompt
    for (int i = 0; i < n; ++i) {
        x = x * 6364136223846793005ull + 1442695040888963407ull;
        v.push_back(1000 + static_cast<int64_t>((x >> 33) % 50000u));
    }
    return v;
}

bool engine_args_have_flag(const std::vector<std::string>& args, const std::string& flag) {
    return std::find(args.begin(), args.end(), flag) != args.end();
}

bool engine_args_have_token_input(const std::vector<std::string>& args) {
    return engine_args_have_flag(args, "--tokens") || engine_args_have_flag(args, "--tokens-file") ||
           engine_args_have_flag(args, "--serve");
}

Stats compute_stats(const std::vector<double>& v) {
    Stats s;
    s.n = static_cast<int>(v.size());
    if (v.empty()) return s;
    s.min = *std::min_element(v.begin(), v.end());
    s.max = *std::max_element(v.begin(), v.end());
    double sum = 0.0;
    for (double x : v) sum += x;
    s.mean = sum / static_cast<double>(v.size());
    if (v.size() > 1) {
        double acc = 0.0;
        for (double x : v) acc += (x - s.mean) * (x - s.mean);
        s.stddev = std::sqrt(acc / static_cast<double>(v.size() - 1));
    }
    return s;
}

bool parse_engine_metrics(const std::string& text, EngineMetrics& out) {
    out = EngineMetrics{};
    // Flash-Next / generic path. Only lines in the exact metric format count; the last valid one of each kind wins.
    scan_lines(text, "prefill", [&](const std::string& rest) {
        int64_t n = 0;
        double ms = 0, tps = 0, ttft = -1.0;
        if (!parse_tokens_ms_tps(rest, n, ms, tps, &ttft)) return false;
        out.prefill_tokens = n; out.prefill_ms = ms; out.prefill_tps = tps; out.ttft_ms = ttft; out.have_prefill = true;
        return true;
    });
    scan_lines(text, "decode", [&](const std::string& rest) {
        int64_t n = 0;
        double ms = 0, tps = 0;
        if (!parse_tokens_ms_tps(rest, n, ms, tps, nullptr)) return false;
        out.decode_tokens = n; out.decode_ms = ms; out.decode_tps = tps; out.have_decode = true;
        return true;
    });
    scan_lines(text, "output", [&](const std::string& rest) {
        const size_t colon = rest.find(':');
        if (colon == std::string::npos) return false;
        std::string err;
        std::vector<int64_t> toks;
        if (!parse_token_list(rest.substr(colon + 1), toks, err)) return false;
        out.output_tokens = toks; out.have_output = true;
        return true;
    });
    // Qwen3.6 / Qwen4 path: "strata-q36: prompt N tokens in X ms (Y tok/s), M generated in Z ms (W tok/s)"
    if (!out.have_prefill || !out.have_decode) {
        int64_t pn = 0, gn = 0;
        double pms = 0, pt = 0, gms = 0, gt = 0;
        const bool got = scan_lines(text, "strata-q36:", [&](const std::string& rest) {   // the last valid summary wins
            int64_t pn2 = 0, gn2 = 0;
            double pms2 = 0, pt2 = 0, gms2 = 0, gt2 = 0;
            if (!parse_q36_summary(rest, pn2, pms2, pt2, gn2, gms2, gt2)) return false;
            pn = pn2; pms = pms2; pt = pt2; gn = gn2; gms = gms2; gt = gt2;
            return true;
        });
        if (got) {
            if (!out.have_prefill) { out.prefill_tokens = pn; out.prefill_ms = pms; out.prefill_tps = pt; out.have_prefill = true; }
            if (!out.have_decode) { out.decode_tokens = gn; out.decode_ms = gms; out.decode_tps = gt; out.have_decode = true; }
        }
    }
    return out.have_prefill || out.have_decode;
}

std::vector<NemoRow> parse_nemochonk_table(const std::string& text) {
    std::vector<NemoRow> rows;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t eol = text.find('\n', pos);
        if (eol == std::string::npos) eol = text.size();
        std::string line = text.substr(pos, eol - pos);
        pos = eol + 1;
        if (line.empty() || line[0] != '|') continue;
        std::vector<std::string> cells;
        size_t b = 1;
        while (b < line.size()) {
            size_t e = line.find('|', b);
            if (e == std::string::npos) break;
            std::string c = line.substr(b, e - b);
            const size_t l = c.find_first_not_of(" \t");
            const size_t r = c.find_last_not_of(" \t");
            cells.push_back(l == std::string::npos ? "" : c.substr(l, r - l + 1));
            b = e + 1;
        }
        if (cells.size() < 7) continue;
        char* e1 = nullptr;
        long g = std::strtol(cells[1].c_str(), &e1, 10);
        if (cells[1].empty() || *e1 != '\0') continue;  // header / separator rows
        char *e2 = nullptr, *e3 = nullptr, *e4 = nullptr, *e5 = nullptr, *e6 = nullptr;
        long pn = std::strtol(cells[2].c_str(), &e2, 10);
        long gn = std::strtol(cells[3].c_str(), &e3, 10);
        double pp = std::strtod(cells[4].c_str(), &e4);
        double tg = std::strtod(cells[5].c_str(), &e5);
        double hit = std::strtod(cells[6].c_str(), &e6);
        if (cells[2].empty() || *e2 != '\0' || cells[3].empty() || *e3 != '\0' || cells[4].empty() || *e4 != '\0' ||
            cells[5].empty() || *e5 != '\0' || cells[6].empty() || (*e6 != '\0' && *e6 != '%'))
            continue;
        if (!std::isfinite(pp) || !std::isfinite(tg)) continue;
        NemoRow r;
        r.mode = cells[0];
        r.gpus = static_cast<int>(g);
        r.prompt_tokens = static_cast<int>(pn);
        r.gen_tokens = static_cast<int>(gn);
        r.pp_tps = pp;
        r.tg_tps = tg;
        r.hit_pct = hit;
        rows.push_back(r);
    }
    return rows;
}

const std::vector<std::string>& p100_env_keys() {
    static const std::vector<std::string> keys = {
        "STRATA_IQ_SM60_IMPL",      "STRATA_IQ_SM60_SMEM_GRID", "STRATA_IQ_SM60_SMEM_SIGNS", "STRATA_P100_PREFILL_FAST",
        "STRATA_PF_H2_SM60",        "STRATA_HGEMM_SM60",        "STRATA_ATTN_SM60_HFMA2",    "STRATA_SCORES_DX_HFMA2",
        "STRATA_Q8_SM60_HFMA2",     "STRATA_GR_Q8_SM60",        "STRATA_MTP_HC_Q8",          "STRATA_MTP_PENALTY",
        "STRATA_MTP_PENALTY_TEMP",  "STRATA_DF2_HFMA2",         "STRATA_DF2_HEAD_Q4",        "STRATA_NVFP4_SM60",
        "STRATA_NVFP4_AVX2_PACKED", "STRATA_KQ256",
    };
    return keys;
}

bool build_bench_env(const std::string& kernel, const EnvMap& caller_env, BenchEnv& out, std::string& err) {
    out = BenchEnv{};
    if (kernel != "default" && kernel != "xmad" && kernel != "hfma2") {
        err = "unknown kernel '" + kernel + "' (expected default, xmad or hfma2)";
        return false;
    }
    for (const auto& k : p100_env_keys()) {
        if (caller_env.find(k) != caller_env.end()) out.unset.push_back(k);
    }
    if (kernel != "default") out.set["STRATA_IQ_SM60_IMPL"] = kernel;
    return true;
}

}  // namespace strata::optmus
