#include "bench.hpp"
#include "config.hpp"
#include "engine_resolver.hpp"
#include "hardware.hpp"
#include "json_util.hpp"
#include "process_mgr.hpp"
#include "xdg_paths.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <unistd.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <vector>

using namespace strata::optmus;

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

void test_json_roundtrip() {
    JsonBuilder jb;
    jb.begin_object();
    jb.field_int("pid", 12345);
    jb.field_str("executable", "/opt/bin/strata \"test\"\\path");
    jb.field_str("mode", "server");
    jb.field_bool("active", true);
    jb.field_null("optional");
    jb.end_object();

    FlatJsonObject obj;
    std::string err;
    check(parse_flat_json_object(jb.str(), obj, err), "parse_flat_json_object valid");
    check(obj.get_int("pid") == 12345, "json int roundtrip");
    check(obj.get_str("executable") == "/opt/bin/strata \"test\"\\path", "json escaped string roundtrip");
    check(obj.get_str("mode") == "server", "json string roundtrip");
    check(obj.get_bool("active") == true, "json bool roundtrip");
    check(obj.has("optional"), "json null key present");

    check(!parse_flat_json_object("{bad", obj, err), "parse_flat_json_object rejects malformed");
}

void test_xdg_paths() {
    EnvMap env = {
        {"HOME", "/tmp/fakehome"},
        {"XDG_CONFIG_HOME", "/tmp/xcfg"},
        {"XDG_STATE_HOME", "/tmp/xstate"},
        {"XDG_CACHE_HOME", "/tmp/xcache"},
    };
    XdgPaths p = resolve_xdg_paths(env);
    check(p.config_dir == "/tmp/xcfg/strata-optmus", "XDG_CONFIG_HOME honored");
    check(p.config_file == "/tmp/xcfg/strata-optmus/config.toml", "config file path");
    check(p.state_file == "/tmp/xstate/strata-optmus/instance.json", "state file path");
    check(p.log_file == "/tmp/xstate/strata-optmus/logs/strata-optmus.log", "log file path");
    check(p.bench_dir == "/tmp/xcache/strata-optmus/benchmarks", "bench dir path");

    EnvMap fallback_env = {{"HOME", "/tmp/onlyhome"}};
    XdgPaths pf = resolve_xdg_paths(fallback_env);
    check(pf.config_dir == "/tmp/onlyhome/.config/strata-optmus", "XDG config fallback");
    check(pf.state_dir == "/tmp/onlyhome/.local/state/strata-optmus", "XDG state fallback");
    check(pf.cache_dir == "/tmp/onlyhome/.cache/strata-optmus", "XDG cache fallback");
}

void test_config_roundtrip_and_validation() {
    Config cfg = default_config();
    std::vector<std::string> errs, warns;
    check(validate_config(cfg, errs, warns), "default config valid");
    check(errs.empty(), "default config zero errors");
    check(cfg.server.host == "127.0.0.1", "default host localhost");
    check(cfg.server.port == 8096, "default port != hub 20120");
    check(cfg.p100.kernel == "default", "default kernel has no experimental override");
    check(!cfg.p100.prefill_fast && !cfg.p100.half2_prefill && !cfg.p100.gr_q8_sm60,
          "default P100 experimental flags are OFF");

    cfg.model.path = "/models/qwen4-iq3xxs.gguf";
    cfg.hardware.context_size = 32768;
    cfg.hardware.kv_cache = "q4_0";
    cfg.p100.kernel = "xmad";
    cfg.p100.smem_grid = 3;
    cfg.p100.gr_q8_sm60 = true;

    std::string toml = serialize_config_toml(cfg);
    Config parsed;
    std::string err;
    check(parse_config_toml(toml, parsed, err), "TOML roundtrip parses cleanly");
    check(parsed.model.path == "/models/qwen4-iq3xxs.gguf", "TOML model.path preserved");
    check(parsed.hardware.context_size == 32768, "TOML context_size preserved");
    check(parsed.hardware.kv_cache == "q4_0", "TOML kv_cache preserved");
    check(parsed.p100.kernel == "xmad", "TOML p100.kernel preserved");
    check(parsed.p100.smem_grid == 3, "TOML p100.smem_grid preserved");
    check(parsed.p100.gr_q8_sm60 == true, "TOML p100.gr_q8_sm60 preserved");

    // Validation error cases
    Config bad = default_config();
    check(!config_set(bad, "server.port", "0", err), "port 0 rejected");
    check(!config_set(bad, "server.port", "70000", err), "port 70000 rejected");
    check(!config_set(bad, "p100.kernel", "bogus", err), "invalid kernel rejected");
    check(!config_set(bad, "p100.smem_grid", "9", err), "smem_grid 9 rejected");
    check(!config_set(bad, "hardware.kv_cache", "int3", err), "invalid kv_cache rejected");
    check(!config_set(bad, "hardware.context_size", "64", err), "tiny context rejected");
    check(!config_set(bad, "does.not.exist", "1", err), "unknown key rejected");

    // Warning cases
    Config warn_cfg = default_config();
    warn_cfg.server.port = 20120;
    warn_cfg.p100.smem_grid = 2;
    warn_cfg.hardware.context_size = 262144;
    check(validate_config(warn_cfg, errs, warns), "warning config still valid");
    check(warns.size() >= 3, "warnings emitted for port 20120, smem without xmad, and 256K ctx");
}

void test_hardware_parsers() {
    HardwareInfo hw;
    const std::string cpu =
        "processor\t: 0\n"
        "model name\t: Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz\n"
        "flags\t\t: fpu sse4_2 avx avx2 fma\n"
        "processor\t: 1\n"
        "flags\t\t: fpu sse4_2 avx avx2 fma\n";
    check(parse_cpuinfo(cpu, hw), "parse_cpuinfo ok");
    check(hw.cpu_cores == 2, "cpu_cores == 2");
    check(hw.has_avx2 && !hw.has_avx512f, "avx2 true, avx512f false");

    const std::string mem =
        "MemTotal:       16384000 kB\n"
        "MemAvailable:   12288000 kB\n"
        "SwapTotal:       8192000 kB\n"
        "SwapFree:        8000000 kB\n";
    check(parse_meminfo(mem, hw), "parse_meminfo ok");
    check(hw.ram_total_mib == 16000, "ram_total_mib parsed");
    check(hw.ram_available_mib == 12000, "ram_available_mib parsed");

    const std::string smi_p100 = "0, Tesla P100-PCIE-16GB, 16384, 16120, 6.0, 550.120\n";
    auto gpus = parse_nvidia_smi_csv(smi_p100);
    check(gpus.size() == 1 && gpus[0].is_p100 && gpus[0].memory_total_mib == 16384, "nvidia-smi P100 parsed");

    const std::string smi_other = "0, NVIDIA GeForce RTX 3060, 12288, 12000, 8.6, 560.35\n";
    auto gpus2 = parse_nvidia_smi_csv(smi_other);
    check(gpus2.size() == 1 && !gpus2[0].is_p100, "nvidia-smi non-P100 flagged false");

    std::string ver;
    int maj = 0, min = 0;
    check(parse_cuda_version_output("Cuda compilation tools, release 12.8, V12.8.61\n", ver, maj, min) &&
              maj == 12 && min == 8 && ver == "12.8",
          "CUDA 12.8 version parsed");
    check(parse_cuda_version_output("Cuda compilation tools, release 13.5, V13.5.1\n", ver, maj, min) &&
              maj == 13 && min == 5,
          "CUDA 13.5 version parsed");

    std::string label;
    check(is_p100_pci_device("0x10de", "0x15f8", label), "PCI 0x15f8 detected as P100 16GB");
    check(!is_p100_pci_device("0x1002", "0x6649", label), "AMD PCI device not P100");
}

void test_proc_stat_parser() {
    std::string st;
    // Comm containing both spaces and parentheses!
    const std::string line =
        "4242 (strata (test) worker) S 1 4242 4242 0 -1 4194304 100 0 0 0 1 2 0 0 20 0 1 0 9876543 1024 10 0 0\n";
    check(parse_proc_stat_starttime(line, st), "parse_proc_stat_starttime ok");
    check(st == "9876543", "starttime handles spaces and parens in comm");
    check(!parse_proc_stat_starttime("broken line", st), "malformed stat line rejected");
}

void test_resolver_and_env_precedence() {
    Config cfg = default_config();
    XdgPaths xdg = resolve_xdg_paths({{"HOME", "/tmp/test"}});
    ResolvedPaths rp;
    rp.engine_bin = "/usr/lib/strata-optmus/strata-optmus-engine";
    rp.server_script = "/usr/share/strata-optmus/terminal/serve/server.py";
    rp.python_bin = "/usr/bin/python3";

    // 1. Default conservative profile sets NO experimental P100 env vars
    {
        LaunchOverrides ov;
        LaunchSpec spec;
        std::string err;
        check(build_launch_spec(cfg, ov, {}, xdg, rp, spec, err), "default build_launch_spec ok");
        check(spec.env.count("STRATA_IQ_SM60_IMPL") == 0, "default sets no STRATA_IQ_SM60_IMPL");
        check(spec.env.count("STRATA_GR_Q8_SM60") == 0, "default sets no STRATA_GR_Q8_SM60");
        check(spec.env.count("STRATA_PF_H2_SM60") == 0, "default sets no STRATA_PF_H2_SM60");
        check(spec.env.count("STRATA_P100_PREFILL_FAST") == 0, "default sets no STRATA_P100_PREFILL_FAST");
        check(spec.host == "127.0.0.1" && spec.port == 8096, "default server bind 127.0.0.1:8096");
    }

    // 2. Explicit XMAD + GR Q8 + half2 prefill mapping (STRATA_GR_Q8_SM60 MUST be "12"!)
    {
        LaunchOverrides ov;
        ov.has_kernel = true; ov.kernel = "xmad";
        ov.has_smem_grid = true; ov.smem_grid = 3;
        ov.has_smem_signs = true; ov.smem_signs = 1;
        ov.has_gr_q8_sm60 = true; ov.gr_q8_sm60 = true;
        ov.has_half2_prefill = true; ov.half2_prefill = true;
        ov.has_prefill_fast = true; ov.prefill_fast = true;
        ov.has_attn_hfma2 = true; ov.attn_hfma2 = true;
        ov.has_scores_hfma2 = true; ov.scores_hfma2 = true;
        ov.has_q8_hfma2 = true; ov.q8_hfma2 = true;
        ov.has_mtp_hc_q8 = true; ov.mtp_hc_q8 = true;
        ov.has_mtp_penalty = true; ov.mtp_penalty = true;
        ov.extra_args = {"--stats", "--max-new", "32"};
        LaunchSpec spec;
        std::string err;
        check(build_launch_spec(cfg, ov, {}, xdg, rp, spec, err), "xmad launch spec ok");
        check(spec.env["STRATA_IQ_SM60_IMPL"] == "xmad", "STRATA_IQ_SM60_IMPL=xmad");
        check(spec.env["STRATA_IQ_SM60_SMEM_GRID"] == "3", "STRATA_IQ_SM60_SMEM_GRID=3");
        check(spec.env["STRATA_IQ_SM60_SMEM_SIGNS"] == "1", "STRATA_IQ_SM60_SMEM_SIGNS=1");
        check(spec.env["STRATA_GR_Q8_SM60"] == "12", "STRATA_GR_Q8_SM60=12 (verified contract)");
        check(spec.env["STRATA_PF_H2_SM60"] == "1", "STRATA_PF_H2_SM60=1");
        check(spec.env["STRATA_P100_PREFILL_FAST"] == "1", "STRATA_P100_PREFILL_FAST=1");
        check(spec.env["STRATA_ATTN_SM60_HFMA2"] == "1", "STRATA_ATTN_SM60_HFMA2=1");
        check(spec.env["STRATA_SCORES_DX_HFMA2"] == "1", "STRATA_SCORES_DX_HFMA2=1");
        check(spec.env["STRATA_Q8_SM60_HFMA2"] == "1", "STRATA_Q8_SM60_HFMA2=1");
        check(spec.env["STRATA_MTP_HC_Q8"] == "1", "STRATA_MTP_HC_Q8=1");
        check(spec.env["STRATA_MTP_PENALTY"] == "1", "STRATA_MTP_PENALTY=1");
        check(spec.runconfig_json.find("\"--stats\"") != std::string::npos, "extra args forwarded into runconfig");
    }

    // 3. Precedence: CLI flag > caller env > config > preset
    {
        Config c = default_config();
        c.general.profile = "p100-xmad";
        c.p100.kernel = "xmad";
        EnvMap caller_env = {{"STRATA_IQ_SM60_IMPL", "hfma2"}, {"STRATA_CUSTOM_KEEP", "42"}};
        LaunchOverrides ov;
        LaunchSpec spec;
        std::string err;
        check(build_launch_spec(c, ov, caller_env, xdg, rp, spec, err), "caller env precedence spec ok");
        check(spec.env["STRATA_IQ_SM60_IMPL"] == "hfma2", "caller env overrides config/preset");
        check(spec.env["STRATA_CUSTOM_KEEP"] == "42", "unrelated STRATA_* env preserved");

        ov.has_kernel = true; ov.kernel = "xmad";
        check(build_launch_spec(c, ov, caller_env, xdg, rp, spec, err), "CLI override spec ok");
        check(spec.env["STRATA_IQ_SM60_IMPL"] == "xmad", "explicit CLI flag overrides caller env");
    }

    // 4. Engine resolver precedence (CLI > env > config)
    {
        Config c = default_config();
        c.general.engine_path = "/cfg/engine";
        LaunchOverrides ov;
        ResolvedPaths r1 = resolve_paths(c, ov, {}, "/bin/strata-optmus", "/nowhere");
        check(r1.engine_bin == "/cfg/engine", "config engine_path used");
        ResolvedPaths r2 = resolve_paths(c, ov, {{"STRATA_OPTMUS_ENGINE", "/env/engine"}}, "/bin/strata-optmus", "/nowhere");
        check(r2.engine_bin == "/env/engine", "env STRATA_OPTMUS_ENGINE overrides config");
        ov.has_engine_bin = true; ov.engine_bin = "/cli/engine";
        ResolvedPaths r3 = resolve_paths(c, ov, {{"STRATA_OPTMUS_ENGINE", "/env/engine"}}, "/bin/strata-optmus", "/nowhere");
        check(r3.engine_bin == "/cli/engine", "CLI --engine-bin overrides env and config");
    }
}

}  // namespace

void test_secure_file_helpers() {
    namespace fs = std::filesystem;
    char tmpl[] = "/tmp/optmus-sec-XXXXXX";
    char* made = ::mkdtemp(tmpl);
    check(made != nullptr, "mkdtemp");
    const std::string root = made;
    std::string err;
    auto mode_of = [](const std::string& p) { return path_mode_bits(p); };

    // missing components are created 0700 whatever the umask
    const mode_t old_umask = ::umask(0);
    check(ensure_dir(root + "/a/b/c", err), "ensure_dir nested");
    check(mode_of(root + "/a") == 0700 && mode_of(root + "/a/b/c") == 0700, "ensure_dir creates 0700 even with umask 0");

    // ... and also with a umask that strips the owner's own bits: the directory is still usable (0700), not mode 000
    ::umask(0777);
    check(ensure_dir(root + "/hostile/umask/dir", err), "ensure_dir under umask 0777");
    ::umask(0);
    check(mode_of(root + "/hostile") == 0700 && mode_of(root + "/hostile/umask/dir") == 0700,
          "ensure_dir restores 0700 on directories it created under umask 0777");
    check(write_file_atomic(root + "/hostile/umask/dir/x", "x", err), "a file can be written inside a directory made under umask 0777");

    // atomic write: exactly 0600 (umask 0 must not widen it), content intact, no temp left behind
    const std::string f = root + "/a/secret.toml";
    check(write_file_atomic(f, "api_key = \"k\"\n", err), "write_file_atomic");
    check(mode_of(f) == 0600, "file is 0600");
    std::string back;
    check(read_text_file(f, back, err) && back == "api_key = \"k\"\n", "content roundtrip");
    size_t leftovers = 0;
    for (const auto& e : fs::directory_iterator(root + "/a")) {
        if (e.path().filename().string().find(".tmp.") != std::string::npos) ++leftovers;
    }
    check(leftovers == 0, "no temporary file left behind");

    // replacing an existing, looser file tightens it
    ::chmod(f.c_str(), 0644);
    check(write_file_atomic(f, "x", err) && mode_of(f) == 0600, "rewrite tightens a 0644 file");

    // a symlink at the target is refused, and its destination is untouched
    const std::string victim = root + "/victim.txt";
    check(write_file_atomic(victim, "orig", err), "victim file");
    const std::string link = root + "/a/link.toml";
    check(::symlink(victim.c_str(), link.c_str()) == 0, "symlink");
    check(!write_file_atomic(link, "pwned", err) && err.find("symbolic link") != std::string::npos, "symlink target refused");
    check(read_text_file(victim, back, err) && back == "orig", "symlink destination untouched");

    // a pre-planted temp-file symlink is never written through
    const std::string planted = root + "/a/p.toml.tmp." + std::to_string(static_cast<long long>(::getpid()));
    check(::symlink(victim.c_str(), planted.c_str()) == 0, "plant tmp symlink");
    check(write_file_atomic(root + "/a/p.toml", "data", err), "write succeeds using another temp name");
    check(read_text_file(victim, back, err) && back == "orig", "planted symlink not followed");

    // a non-regular target (directory) is refused
    check(!write_file_atomic(root + "/a/b", "x", err), "directory target refused");

    // private dirs: loose mode is tightened, a symlink to a dir we own is accepted, a file is rejected
    check(ensure_dir(root + "/loose", err), "loose dir");
    ::chmod((root + "/loose").c_str(), 0755);
    check(ensure_private_dir(root + "/loose", err) && mode_of(root + "/loose") == 0700, "private dir tightened to 0700");
    check(!ensure_private_dir(f, err), "a regular file is not a private dir");
    check(::symlink((root + "/loose").c_str(), (root + "/linkdir").c_str()) == 0, "dir symlink");
    check(ensure_private_dir(root + "/linkdir", err), "symlink to an owned dir accepted");

    // write_private_file_atomic tightens its parent
    ::chmod((root + "/loose").c_str(), 0755);
    check(write_private_file_atomic(root + "/loose/x.json", "{}", err) && mode_of(root + "/loose") == 0700 && mode_of(root + "/loose/x.json") == 0600,
          "write_private_file_atomic: 0700 parent, 0600 file");

    // private append log: created 0600, a looser pre-existing one is tightened, a symlink is refused
    const std::string log = root + "/loose/l.log";
    int fd = open_private_append(log, err);
    check(fd >= 0 && mode_of(log) == 0600, "log created 0600");
    if (fd >= 0) ::close(fd);
    ::chmod(log.c_str(), 0644);
    fd = open_private_append(log, err);
    check(fd >= 0 && mode_of(log) == 0600, "existing 0644 log tightened");
    if (fd >= 0) ::close(fd);
    check(::symlink(victim.c_str(), (root + "/loose/ll.log").c_str()) == 0, "log symlink");
    fd = open_private_append(root + "/loose/ll.log", err);
    check(fd < 0, "logging through a symlink refused");
    check(!truncate_private_file(root + "/loose/ll.log", err), "truncating through a symlink refused");
    check(read_text_file(victim, back, err) && back == "orig", "symlinked log destination untouched");
    check(path_mode_bits(root + "/does-not-exist") == -1, "path_mode_bits of a missing path");

    ::umask(old_umask);
    std::error_code ec;
    fs::remove_all(root, ec);
}

void test_bench_helpers() {
    std::vector<int64_t> t;
    std::string err;
    check(parse_token_list("1,2,3,4", t, err) && t.size() == 4 && t[3] == 4, "token list parses");
    check(parse_token_list(" 1, 2 ,3\n4\n", t, err) && t.size() == 4, "whitespace/newlines separate ids");
    check(parse_token_list("2147483647", t, err), "max int32 id accepted");
    check(!parse_token_list("", t, err), "empty token list rejected");
    check(!parse_token_list("   ", t, err), "blank token list rejected");
    check(!parse_token_list("1,,2", t, err), "empty field rejected");
    check(!parse_token_list(",1", t, err), "leading comma rejected");
    check(!parse_token_list("1,2,", t, err), "trailing comma rejected");
    check(!parse_token_list("1,x", t, err), "non-digit rejected");
    check(!parse_token_list("-3", t, err), "negative id rejected");
    check(!parse_token_list("2147483648", t, err), "id above int32 rejected");
    check(!parse_token_list("1.5", t, err), "fractional id rejected");
    check(!parse_token_list(std::string("1,2\0003", 5), t, err), "NUL byte rejected");
    check(join_tokens({1, 22, 333}) == "1,22,333", "join_tokens");

    std::vector<int> pp;
    check(parse_pp_list("512,2048", pp, err) && pp.size() == 2 && pp[1] == 2048, "pp list parses");
    check(!parse_pp_list("0", pp, err), "pp 0 rejected");
    check(!parse_pp_list("8,8", pp, err), "duplicate pp rejected");
    check(!parse_pp_list("2000000", pp, err), "huge pp rejected");

    auto s1 = synth_prompt(100);
    check(s1.size() == 100 && s1 == synth_prompt(100), "synthetic prompt is deterministic");
    bool in_range = true;
    for (auto v : s1) in_range = in_range && v >= 1000 && v < 51000;
    check(in_range, "synthetic ids stay in a safe range");

    check(engine_args_have_token_input({"--tokens", "1"}) && engine_args_have_token_input({"--serve"}) &&
              !engine_args_have_token_input({"--max-new", "4"}),
          "engine token-input detection");

    Stats st = compute_stats({2.0, 4.0, 6.0});
    check(st.n == 3 && st.mean == 4.0 && st.min == 2.0 && st.max == 6.0 && st.stddev == 2.0, "stats (sample stddev)");
    check(compute_stats({5.0}).stddev == 0.0 && compute_stats({}).n == 0, "stats edge cases");

    EngineMetrics m;
    const std::string out =
        "prompt  : 1 2 3 4\noutput  : 9 8 7\n"
        "decode                   3 tokens in 75.0 ms  ->  40.00 tok/s\n"
        "prefill                  3 tokens in 15.0 ms  ->  200.00 tok/s  (time to first token 12.5 ms)\n";
    check(parse_engine_metrics(out, m) && m.have_decode && m.have_prefill, "engine metrics parsed");
    check(m.decode_tps == 40.0 && m.prefill_tps == 200.0 && m.ttft_ms == 12.5 && m.prefill_tokens == 3, "engine metric values");
    check(m.have_output && m.output_tokens.size() == 3 && m.output_tokens[0] == 9, "output tokens parsed");
    check(!parse_engine_metrics("garbage\n", m) && !m.have_decode && !m.have_prefill, "no metrics invented from garbage");
    EngineMetrics q;
    check(parse_engine_metrics("strata-q36: prompt 10 tokens in 50.0 ms (200.0 tok/s), 4 generated in 100.0 ms (40.0 tok/s)\n", q) &&
              q.prefill_tps == 200.0 && q.decode_tps == 40.0 && q.decode_tokens == 4,
          "qwen3.6 summary line parsed");
    {   // NEW-07: the MTP form (no prompt tok/s), the last valid summary, noise lines and bad numbers
        EngineMetrics mt;
        check(parse_engine_metrics("strata-q36: prompt experts on the fused int8 kernels\n"
                                   "strata-q36: prompt 4 tokens in 20.0 ms, 4 generated in 80.0 ms (50.0 tok/s), MTP 2 drafts: 3 of 4 accepted (75%)\n",
                                   mt) && mt.have_prefill && mt.have_decode && mt.decode_tps == 50.0 && mt.decode_tokens == 4 &&
                  mt.prefill_tps == 200.0 && mt.prefill_ms == 20.0,
              "MTP summary parsed (prompt rate derived), 'prompt experts' noise skipped");
        check(parse_engine_metrics("strata-q36: prompt 2 tokens in 10.0 ms (200.0 tok/s), 2 generated in 50.0 ms (40.0 tok/s)\n"
                                   "strata-q36: prompt 8 tokens in 40.0 ms (200.0 tok/s), 8 generated in 100.0 ms (80.0 tok/s)\n", mt) &&
                  mt.decode_tokens == 8 && mt.decode_tps == 80.0,
              "last strata-q36 summary wins");
        for (const char* bad : {"strata-q36: prompt 4 tokens in nan ms (1.0 tok/s), 4 generated in 100.0 ms (40.0 tok/s)\n",
                                "strata-q36: prompt 4 tokens in 5.0 ms (inf tok/s), 4 generated in 100.0 ms (40.0 tok/s)\n",
                                "strata-q36: prompt 4 tokens in -5.0 ms (1.0 tok/s), 4 generated in 100.0 ms (40.0 tok/s)\n",
                                "strata-q36: prompt 4 tokens in 5.0 ms (1.0 tok/s), 4 generated in 1e2 ms (40.0 tok/s)\n",
                                "strata-q36: prompt 4 tokens in 5.0 ms (1.0 tok/s), 4 generated in 100.0 ms (40.0 tok/s) trailing\n"})
            check(!parse_engine_metrics(bad, mt), (std::string("rejected: ") + bad).c_str());
        check(!parse_engine_metrics("prefill  3 tokens in 5.0 ms -> 60.0 tok/s (time to first token 7.5 ms\n", mt),
              "TTFT trailer without the closing parenthesis is rejected");
    }

    {   // AUD-06: credential names are redacted, technical *_TOKENS counters are not
        for (const char* n : {"STRATA_API_KEY", "STRATA_APIKEY", "strata_api_key", "STRATA_FOO_TOKEN", "STRATA_HF_TOKEN", "STRATA_ACCESS_TOKEN",
                              "STRATA_AUTH_TOKEN", "STRATA_BEARER", "STRATA_BEARER_TOKEN", "STRATA_AUTH", "STRATA_SECRET", "STRATA_CLIENT_SECRET",
                              "STRATA_DB_PASSWORD", "STRATA_PASSWD", "STRATA_CREDENTIALS", "STRATA_PRIVATE_KEY", "STRATA_SESSION_TOKEN",
                              "STRATA_API_KEY_FILE", "--api-key", "--api-token", "--access-token", "STRATA_AUTHORIZATION"})
            check(is_secret_name(n), (std::string("secret name redacted: ") + n).c_str());
        for (const char* n : {"STRATA_PREFILL_YIELD_TOKENS", "STRATA_PREFILL_YIELD_TOKENS_EXACT", "STRATA_SELECT_ALT_MIN_TOKENS",
                              "STRATA_PREFILL_LM_TOKENS", "STRATA_GREEN_PREFILL_MIN_TOKENS", "STRATA_ONE_TOKEN_COMMIT",
                              "STRATA_INDEXER_PER_TOKEN", "STRATA_ROUTE_PER_TOKEN", "STRATA_TOKEN_BUDGET", "STRATA_AUTHOR_NOTE",
                              "STRATA_IQ_SM60_IMPL", "STRATA_KEYFRAME_INTERVAL", "STRATA_MONKEY_PATCH", "STRATA_P100_PREFILL_FAST", "--tokens", "--max-tokens"})
            check(!is_secret_name(n), (std::string("technical name kept visible: ") + n).c_str());
    }

    {   // AUD-04: diagnostics that start with the same word must not hide the real metric lines
        EngineMetrics d;
        check(parse_engine_metrics("prefill: half2 experts active (sm_60)\n"
                                   "decode                   4 tokens in 100.0 ms  ->  40.00 tok/s\n"
                                   "prefill                  3 tokens in 50.0 ms  ->  60.00 tok/s\n", d) &&
                  d.have_prefill && d.have_decode && d.prefill_tps == 60.0 && d.decode_tps == 40.0 &&
                  d.prefill_tokens == 3 && d.decode_tokens == 4,
              "diagnostic 'prefill:' line before the summary is skipped");
        EngineMetrics o;   // out of order, CRLF, stderr noise in between, a duplicate (last valid wins), a malformed line after
        check(parse_engine_metrics("strata generate: prefill 3 tokens in 1 chunks, 5.0 ms (600.0 tok/s)\r\n"
                                   "decode: warming up\r\n"
                                   "prefill                  3 tokens in 99.0 ms  ->  30.00 tok/s\r\n"
                                   "output tokens: 1 2 3\r\n"
                                   "decode                   4 tokens in 100.0 ms  ->  40.00 tok/s\r\n"
                                   "prefill                  3 tokens in 50.0 ms  ->  60.00 tok/s  (time to first token 7.5 ms)\r\n"
                                   "decode                   garbage tokens in x ms  ->  y tok/s\r\n", o) &&
                  o.prefill_tps == 60.0 && o.ttft_ms == 7.5 && o.decode_tps == 40.0,
              "mixed log: out of order, CRLF, duplicate, malformed line");
        for (const char* bad : {"decode  4 tokens in nan ms -> 40.0 tok/s\n", "decode  4 tokens in 100.0 ms -> inf tok/s\n",
                                "decode  4 tokens in -5 ms -> 40.0 tok/s\n", "decode  4 tokens in 100.0 ms -> 40.0\n",
                                "decode  4 tokens in 100.0 ms -> 40.0 tok/s trailing junk\n", "decode  4 tok in 100.0 ms -> 40.0 tok/s\n",
                                "decoded 4 tokens in 100.0 ms -> 40.0 tok/s\n", "decode  0x4 tokens in 100.0 ms -> 40.0 tok/s\n",
                                "decode  4 tokens in 1e3 ms -> 40.0 tok/s\n", "prefill  3 tokens in 5.0 ms -> 60.0 tok/s (time to first token x ms)\n"}) {
            EngineMetrics z;
            check(!parse_engine_metrics(bad, z) && !z.have_decode && !z.have_prefill, bad);
        }
    }

    auto rows = parse_nemochonk_table(
        "| Mode | GPUs | Prompt (tok) | Gen (tok) | pp (tok/s) | tg (tok/s) | VRAM Hit% | Promotes |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|\n"
        "| Base | 1 | 512 | 128 | 900.50 | 31.25 | 87.5% | 4 |\n");
    check(rows.size() == 1 && rows[0].prompt_tokens == 512 && rows[0].tg_tps == 31.25 && rows[0].mode == "Base",
          "nemochonk table parsed (header/separator skipped)");

    BenchEnv be;
    EnvMap dirty = {{"STRATA_GR_Q8_SM60", "12"}, {"STRATA_IQ_SM60_IMPL", "hfma2"}, {"STRATA_FOO", "x"}};
    check(build_bench_env("xmad", dirty, be, err) && be.set.at("STRATA_IQ_SM60_IMPL") == "xmad", "bench env sets kernel");
    check(be.unset.size() == 2, "bench env unsets inherited P100 switches only");
    check(build_bench_env("default", dirty, be, err) && be.set.empty() && be.unset.size() == 2, "default kernel = clean baseline");
    check(!build_bench_env("bogus", dirty, be, err), "unknown kernel rejected");
}

int main() {
    test_json_roundtrip();
    test_xdg_paths();
    test_config_roundtrip_and_validation();
    test_hardware_parsers();
    test_proc_stat_parser();
    test_resolver_and_env_precedence();
    test_bench_helpers();
    test_secure_file_helpers();

    std::printf("strata_optmus_cli_test: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
