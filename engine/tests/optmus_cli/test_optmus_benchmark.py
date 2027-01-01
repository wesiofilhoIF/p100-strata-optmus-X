#!/usr/bin/env python3
"""Offline regression tests for `strata-optmus benchmark` (stub engine, no GPU, no model).

The stub engine records the environment and arguments it really received, so these tests prove that
--kernel changes the child's environment and that --tokens/--pp/--tg/--repeats control the run.
They exercise the CLI plumbing only; none of the numbers they print is a hardware measurement.
"""
from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
from pathlib import Path


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(f"FAIL: {msg}")


def run(cli: str, args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run([cli, *args], env=env, text=True, capture_output=True, timeout=60)


STUB = r'''#!/usr/bin/env python3
import json, os, sys
a = sys.argv[1:]
def val(f):
    return a[a.index(f) + 1] if f in a else None
dump = os.environ.get("STUB_DUMP")
if dump:
    with open(dump, "a") as fh:
        fh.write(json.dumps({"argv": a, "strata_env": {k: v for k, v in os.environ.items() if k.startswith("STRATA_")}}) + "\n")
mode = os.environ.get("STUB_MODE", "ok")
if mode == "crash":
    sys.stderr.write("boom\n"); sys.exit(7)
if mode == "nometrics":
    print("hello"); sys.exit(0)
if mode == "hang":
    import time; time.sleep(30)
if mode == "diag":   # AUD-04: diagnostics that start with the metric words come BEFORE the real summary lines
    sys.stderr.write("prefill: half2 experts active (sm_60)\n")
    sys.stderr.write("decode: warm-up skipped\n")
toks = val("--tokens")
if toks is None and val("--tokens-file"):
    toks = open(val("--tokens-file")).read()
n = len(toks.replace(",", " ").split())
mx = int(val("--max-new"))
print("prompt  : " + " ".join(toks.replace(",", " ").split()))
print("output  : " + " ".join(str(i) for i in range(mx)))
print("%-24s %d tokens in %.1f ms  ->  %.2f tok/s" % ("decode", mx, 100.0, 40.0 + n * 0.0))
if n > 1:
    print("%-24s %d tokens in %.1f ms  ->  %.2f tok/s  (time to first token %.1f ms)" % ("prefill", n - 1, 50.0, 200.0, 12.5))
'''


def main() -> int:
    cli = sys.argv[1]
    with tempfile.TemporaryDirectory(prefix="optmus-bench-") as td:
        tmp = Path(td)
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(tmp / "home"),
            "XDG_CONFIG_HOME": str(tmp / "cfg"),
            "XDG_STATE_HOME": str(tmp / "state"),
            "XDG_CACHE_HOME": str(tmp / "cache"),
        }
        stub = tmp / "stub-engine"
        stub.write_text(STUB, encoding="utf-8")
        stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
        model = tmp / "m.gguf"
        model.write_bytes(b"GGUF0000")
        dump = tmp / "dump.jsonl"
        base = ["benchmark", "--engine-bin", str(stub), "--model", str(model), "--allow-no-gpu", "--json"]
        senv = {**env, "STUB_DUMP": str(dump)}

        def calls() -> list[dict]:
            return [json.loads(l) for l in dump.read_text().splitlines()] if dump.exists() else []

        # 1. --kernel xmad really reaches the child, and inherited experimental flags are stripped.
        dirty = {**senv, "STRATA_GR_Q8_SM60": "12", "STRATA_PF_H2_SM60": "1", "STRATA_IQ_SM60_IMPL": "hfma2",
                 "STRATA_UNRELATED": "keep"}
        r = run(cli, [*base, "--tokens", "1,2,3,4", "--kernel", "xmad", "--tg", "5"], dirty)
        check(r.returncode == 0, f"xmad run rc 0 (rc={r.returncode} err={r.stderr} out={r.stdout[:300]})")
        rep = json.loads(r.stdout)
        c = calls()
        check(len(c) == 1, "engine launched once")
        check(c[0]["strata_env"].get("STRATA_IQ_SM60_IMPL") == "xmad", "child sees STRATA_IQ_SM60_IMPL=xmad")
        check("STRATA_GR_Q8_SM60" not in c[0]["strata_env"] and "STRATA_PF_H2_SM60" not in c[0]["strata_env"],
              "inherited experimental flags are removed")
        check(c[0]["strata_env"].get("STRATA_UNRELATED") == "keep", "unrelated STRATA_* variables are preserved")
        check(rep["kernel_effective"] == "xmad" and rep["env_set"] == {"STRATA_IQ_SM60_IMPL": "xmad"}, "report shows effective kernel/env")
        a = c[0]["argv"]
        check(a[a.index("--tokens") + 1] == "1,2,3,4" and a[a.index("--max-new") + 1] == "5", "tokens and --tg forwarded")
        case = rep["cases"][0]
        check(case["prompt_tokens"] == 4 and case["runs"][0]["decode_tps"] == 40.0 and case["runs"][0]["prefill_tps"] == 200.0,
              "metrics parsed from engine output")
        # The probe reports the real hardware (nvidia-smi and a PCI scan), so this box may have a GPU: the invariant is that
        # no VRAM number is made up and gpu_available is a plain answer, not that the box has no NVIDIA card.
        check(rep["vram_used_mib"] is None and isinstance(rep["gpu_available"], bool), "no fabricated VRAM / GPU info")

        # 1b. AUD-04: a diagnostic line starting with "prefill"/"decode" must not turn a valid run into no_metrics
        r = run(cli, [*base, "--tokens", "1,2,3,4", "--tg", "5"], {**senv, "STUB_MODE": "diag"})
        check(r.returncode == 0, f"diagnostic-prefixed log still yields metrics (rc={r.returncode} {r.stdout[:300]})")
        run0 = json.loads(r.stdout)["cases"][0]["runs"][0]
        check(run0["status"] == "ok" and run0["decode_tps"] == 40.0 and run0["prefill_tps"] == 200.0, f"metrics from diag log ({run0})")

        # 1c. AUD-07: hardware.* from config.toml reaches the engine (same flags as `launch`); an explicit flag after -- wins, once
        for k, v in (("hardware.vram_reserve_mib", "1234"), ("hardware.ram_keep_gib", "3.5"), ("hardware.resident_budget_gib", "9.25"),
                     ("hardware.expert_cache", "4096"), ("hardware.gpu", "1")):
            rs = run(cli, ["config", "set", k, v], env)
            check(rs.returncode == 0, f"config set {k} ({rs.stderr})")
        r = run(cli, [*base, "--tokens", "1,2,3", "--dry-run"], env)
        a = json.loads(r.stdout)["cases"][0]["argv"]
        def flag(argv, f):
            return argv[argv.index(f) + 1] if f in argv else None
        check(r.returncode == 0 and flag(a, "--vram-reserve-mib") == "1234" and flag(a, "--ram-keep-gib") == "3.50"
              and flag(a, "--resident-budget-gib") == "9.25" and flag(a, "--expert-cache") == "4096" and flag(a, "--gpu") == "1",
              f"config.toml memory/GPU limits are forwarded to the engine ({a})")
        eff = json.loads(r.stdout)["effective_config"]
        check(eff["vram_reserve_mib"] == 1234 and eff["gpu"] == "1" and eff["expert_cache"] == "4096", f"effective_config reported ({eff})")
        r = run(cli, [*base, "--tokens", "1,2,3", "--dry-run", "--", "--vram-reserve-mib", "7"], env)
        a = json.loads(r.stdout)["cases"][0]["argv"]
        check(a.count("--vram-reserve-mib") == 1 and flag(a, "--vram-reserve-mib") == "7", "an explicit flag replaces the config value (no duplicate)")
        # NEW-05: effective_config follows the user's override; `--flag=value` is an override too; unused flags are null
        check(json.loads(r.stdout)["effective_config"]["vram_reserve_mib"] == 7, "effective_config reports the overridden value")
        r = run(cli, [*base, "--tokens", "1,2,3", "--dry-run", "--", "--vram-reserve-mib=9"], env)
        j = json.loads(r.stdout)
        a = j["cases"][0]["argv"]
        check("--vram-reserve-mib" not in a and a.count("--vram-reserve-mib=9") == 1, f"--flag=value replaces the config flag ({a})")
        check(j["effective_config"]["vram_reserve_mib"] == 9, "effective_config reports --flag=value")
        r = run(cli, [*base, "--suite", "nemochonk", "--dry-run"], env)
        eff = json.loads(r.stdout)["effective_config"]
        check("expert_cache" not in eff and "vram_reserve_mib" not in eff and eff["gpu"] == "1" and eff["vram_reserve_gb"] is not None,
              f"nemochonk effective_config only lists what that suite receives ({eff})")
        for k in ("hardware.vram_reserve_mib", "hardware.ram_keep_gib", "hardware.resident_budget_gib", "hardware.expert_cache", "hardware.gpu"):
            run(cli, ["config", "unset", k], env)

        # 1d. AUD-07: a malformed config.toml is an error (exit 2), for dry-run and real runs, not a silent fallback to defaults
        cfgfile = tmp / "cfg" / "strata-optmus" / "config.toml"
        good = cfgfile.read_text() if cfgfile.exists() else None
        cfgfile.parent.mkdir(parents=True, exist_ok=True)
        cfgfile.write_text("[broken\n", encoding="utf-8")
        for extra in (["--dry-run"], []):
            r = run(cli, [*base, "--tokens", "1,2,3", *extra], env)
            check(r.returncode == 2, f"benchmark with a malformed config.toml exits 2 {extra} (rc={r.returncode})")
        if good is None:
            cfgfile.unlink()
        else:
            cfgfile.write_text(good)

        # 1e. AUD-07: a missing engine binary is a missing dependency (exit 3), not a generic runtime error
        r = run(cli, ["benchmark", "--engine-bin", str(tmp / "no-such-engine"), "--model", str(model), "--allow-no-gpu", "--tokens", "1,2", "--json"], env)
        check(r.returncode == 3 and json.loads(r.stdout)["status"] == "missing_dependency", f"missing --engine-bin exits 3 (rc={r.returncode} {r.stdout[:200]})")

        # 1f. AUD-07: nemochonk suite takes a model directory and honours --engine-bin
        nemo = tmp / "fake-nemochonk"
        nemo.write_text("#!/bin/sh\necho '| Mode | GPUs | Prompt (tok) | Gen (tok) | pp (tok/s) | tg (tok/s) | VRAM Hit% | Promotes |'\n"
                        "echo '|---|---:|---:|---:|---:|---:|---:|---:|'\n"
                        "echo '| Base | 1 | 512 | 8 | 900.50 | 31.25 | 87.5% | 4 |'\n"
                        "echo \"$@\" > " + str(tmp / "nemo.args") + "\n", encoding="utf-8")
        nemo.chmod(0o755)
        mdir = tmp / "model-dir"
        mdir.mkdir()
        r = run(cli, ["benchmark", "--suite", "nemochonk", "--engine-bin", str(nemo), "--model", str(mdir), "--pp", "512", "--tg", "8",
                      "--allow-no-gpu", "--json"], env)
        check(r.returncode == 0, f"nemochonk accepts a model directory and runs the --engine-bin binary (rc={r.returncode} {r.stdout[:300]} {r.stderr[:200]})")
        nrep = json.loads(r.stdout)
        check(nrep["cases"][0]["argv"][0] == str(nemo) and (tmp / "nemo.args").exists(), "--engine-bin selected the nemochonk binary")
        check(str(mdir) in (tmp / "nemo.args").read_text(), "the model directory reached the nemochonk binary")
        r = run(cli, ["benchmark", "--suite", "nemochonk", "--engine-bin", str(nemo), "--model", str(tmp / "absent-dir"), "--pp", "512", "--allow-no-gpu", "--json"], env)
        check(r.returncode == 2, "a model path that does not exist is still rejected for nemochonk")

        # 1g. AUD-07: long synthetic prompts go through per-run files that are removed afterwards (no shared fixed name)
        prompts = tmp / "cache" / "strata-optmus" / "benchmarks" / "prompts"
        r1 = run(cli, [*base, "--pp", "2048", "--tg", "2", "--context", "4096"], senv)
        r2 = run(cli, [*base, "--pp", "2048", "--tg", "2", "--context", "4096"], senv)
        check(r1.returncode == 0 and r2.returncode == 0, f"long-prompt benchmark runs (rc={r1.returncode}/{r2.returncode} {r1.stdout[:200]} {r1.stderr[:200]})")
        f1 = flag(json.loads(r1.stdout)["cases"][0]["argv"], "--tokens-file")
        f2 = flag(json.loads(r2.stdout)["cases"][0]["argv"], "--tokens-file")
        check(f1 and f2 and f1 != f2, f"two runs use different prompt files ({f1} / {f2})")
        check(not prompts.exists() or not list(prompts.iterdir()), "prompt files are removed after the run")

        # 2. hfma2 and default (stock) kernels.
        dump.unlink()
        run(cli, [*base, "--tokens", "1,2,3", "--kernel", "hfma2"], dirty)
        check(calls()[0]["strata_env"].get("STRATA_IQ_SM60_IMPL") == "hfma2", "child sees hfma2")
        dump.unlink()
        run(cli, [*base, "--tokens", "1,2,3"], dirty)
        e = calls()[0]["strata_env"]
        check("STRATA_IQ_SM60_IMPL" not in e and "STRATA_GR_Q8_SM60" not in e, "default baseline strips every P100 switch")

        # 3. --pp synthesises prompts of the right length; --repeats runs the engine that many times.
        dump.unlink()
        r = run(cli, [*base, "--pp", "8,32", "--repeats", "3", "--tg", "2"], senv)
        check(r.returncode == 0, f"pp run rc 0 ({r.stderr})")
        rep = json.loads(r.stdout)
        check([x["pp"] for x in rep["cases"]] == [8, 32], "one case per --pp")
        check(all(len(x["runs"]) == 3 and x["decode_tps"]["n"] == 3 for x in rep["cases"]), "--repeats controls runs")
        check(len(calls()) == 6, "engine launched pp*repeats times")
        lens = sorted({len(cl["argv"][cl["argv"].index("--tokens") + 1].split(",")) for cl in calls()})
        check(lens == [8, 32], "synthetic prompts have the requested lengths")
        check(rep["cases"][0]["decode_tps"]["stddev"] == 0.0, "stats computed over repeats")

        # 4. Long synthetic prompt is passed by file.
        dump.unlink()
        r = run(cli, [*base, "--pp", "3000", "--context", "4096", "--tg", "1"], senv)
        check(r.returncode == 0, f"long prompt rc 0 ({r.stderr})")
        a = calls()[0]["argv"]
        check("--tokens-file" in a and "--tokens" not in a, "long prompt uses --tokens-file")

        # 5. Token file input.
        tf = tmp / "t.txt"
        tf.write_text("5,6,7\n8\n", encoding="utf-8")
        dump.unlink()
        r = run(cli, [*base, "--tokens-file", str(tf), "--tg", "2"], senv)
        check(r.returncode == 0 and json.loads(r.stdout)["cases"][0]["prompt_tokens"] == 4, "tokens-file parsed")

        # 6. Invalid input never starts the engine.
        dump.unlink() if dump.exists() else None
        bad_cases = [
            ["--tokens", "1,,2"], ["--tokens", "a,b"], ["--tokens", "-1"], ["--tokens", ""],
            ["--tokens", "99999999999"], ["--tokens", "1,2", "--pp", "8"], ["--tokens", "1", "--tokens-file", str(tf)],
            ["--tokens-file", str(tmp / "missing")], ["--pp", "0"], ["--pp", "8,8"], ["--pp", "x"],
            ["--repeats", "0"], ["--tg", "0"], ["--kernel", "bogus"], ["--context", "10", "--pp", "64"],
            ["--tokens", "1,2", "--", "--max-new", "9"], ["--suite", "nemochonk", "--tokens", "1,2"],
        ]
        for extra in bad_cases:
            rb = run(cli, [*base, *extra], senv)
            check(rb.returncode == 2, f"invalid {extra} rejected with rc 2 (rc={rb.returncode} out={rb.stdout[:120]})")
        check(not dump.exists(), "engine never started for invalid input")

        # 7. Failures are reported, never hidden.
        for mode, status in (("crash", "failed"), ("nometrics", "no_metrics")):
            rb = run(cli, [*base, "--tokens", "1,2,3"], {**senv, "STUB_MODE": mode})
            check(rb.returncode == 1, f"{mode}: rc 1")
            check(json.loads(rb.stdout)["cases"][0]["runs"][0]["status"] == status, f"{mode}: status {status}")
        rb = run(cli, [*base, "--tokens", "1,2,3", "--timeout", "1"], {**senv, "STUB_MODE": "hang"})
        check(rb.returncode == 1 and json.loads(rb.stdout)["cases"][0]["runs"][0]["status"] == "timeout", "timeout identified")

        # 8. Without a GPU and without --allow-no-gpu: exit 5, nothing launched.
        dump.unlink()
        rg = run(cli, ["benchmark", "--engine-bin", str(stub), "--model", str(model), "--tokens", "1,2", "--json"], senv)
        if json.loads(rg.stdout)["gpu_available"] is False:
            check(rg.returncode == 5 and not dump.exists(), "no GPU: exit 5 and engine not started")

        # 9. cpu suite refuses functional tests as benchmarks.
        rc = run(cli, ["benchmark", "--suite", "cpu", "--cpu-bench-bin", str(tmp / "strata_optmus_cli_test"), "--dry-run"], env)
        check(rc.returncode == 2, "cpu suite rejects *_test binaries")
        rc = run(cli, ["benchmark", "--suite", "cpu", "--dry-run"], env)
        check(rc.returncode == 2, "cpu suite requires an explicit benchmark binary")

        # 11. launch --mode engine: token input is validated, forwarded, run in the foreground, exit status propagates.
        lbase = ["launch", "--mode", "engine", "--engine-bin", str(stub), "--model", str(model), "--allow-root"]
        for extra in (["--tokens", "1,,2"], ["--tokens", "1,2", "--tokens-file", str(tf)], ["--tokens-file", str(tmp / "nope")],
                      ["--max-new", "4"], [], ["--tokens", "1,2", "--max-new", "0"],
                      ["--tokens", "1,2", "--max-context", "9"], ["--tokens", "1,2", "--native", "x"]):
            dump.exists() and dump.unlink()
            rl = run(cli, [*lbase, "--json", "--", *extra], senv)
            check(rl.returncode == 2, f"launch engine rejects {extra} with rc 2 (rc={rl.returncode} out={rl.stdout[:160]})")
            check(not dump.exists(), f"engine never started for {extra}")
        rl = run(cli, [*lbase, "--context", "8", "--", "--tokens", "1,2,3,4,5,6,7,8", "--max-new", "4"], senv)
        check(rl.returncode == 2, "prompt+max-new beyond the context is rejected")
        rl = run(cli, [*lbase, "--kernel", "xmad", "--", "--tokens", "1,2,3,4", "--max-new", "3"], {**senv, "STRATA_GR_Q8_SM60": "12"})
        check(rl.returncode == 0, f"one-shot engine launch rc 0 (rc={rl.returncode} err={rl.stderr})")
        check("output  :" in rl.stdout, "one-shot run is attached: engine output reaches stdout")
        c = calls()[-1]
        check(c["strata_env"].get("STRATA_IQ_SM60_IMPL") == "xmad", "launch forwards the kernel selection")
        check(c["argv"][c["argv"].index("--tokens") + 1] == "1,2,3,4", "launch forwards tokens")
        rl = run(cli, [*lbase, "--json", "--", "--tokens", "1,2"], {**senv, "STUB_MODE": "crash"})
        check(rl.returncode == 1, f"engine failure exit status propagates (rc={rl.returncode})")
        st = run(cli, ["status", "--json"], env)
        check(json.loads(st.stdout)["running"] is False, "no stale managed instance after a one-shot run")
        rl = run(cli, [*lbase, "--background", "--foreground", "--", "--serve"], senv)
        check(rl.returncode == 2, "--foreground and --background are exclusive")

        # 10. dry-run validates and prints the plan.
        rd = run(cli, ["benchmark", "--model", str(model), "--tokens", "1,2,3", "--kernel", "xmad", "--dry-run", "--json"], senv)
        check(rd.returncode == 0 and json.loads(rd.stdout)["status"] == "dry_run", "dry-run ok")

    print("strata_optmus_benchmark_test: ALL PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
