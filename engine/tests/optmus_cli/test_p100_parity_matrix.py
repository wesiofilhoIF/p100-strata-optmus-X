#!/usr/bin/env python3
"""Deterministic offline tests for tools/p100_parity_matrix.py (stub engine, no GPU, no model).

The stub writes the engine's real formats: an ``output  :`` token line and a binary ``--dump-logits`` file
(int32 n_vocab, int32 n_rows, float32 rows). Its log lines change on every run on purpose: the runner must not
treat log differences as numerical divergence.
"""
from __future__ import annotations

import json
import stat
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(f"FAIL: {msg}")


def run(script: Path, args: list[str], env: dict[str, str] | None = None, timeout: int = 60) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(script), *args], text=True, capture_output=True, timeout=timeout, env=env)


STUB = r'''#!/usr/bin/env python3
import json, os, struct, sys, time
a = sys.argv[1:]
def val(f):
    return a[a.index(f) + 1] if f in a else None
if os.environ.get("STUB_DUMP"):
    with open(os.environ["STUB_DUMP"], "a") as fh:
        fh.write(json.dumps({"argv": a, "env": {k: v for k, v in os.environ.items() if k.startswith("STRATA_")}}) + "\n")
impl = os.environ.get("STRATA_IQ_SM60_IMPL", "")
gr = os.environ.get("STRATA_GR_Q8_SM60", "")
pf = os.environ.get("STRATA_PF_H2_SM60", "")
hg = os.environ.get("STRATA_HGEMM_SM60", "")
q8 = os.environ.get("STRATA_Q8_SM60_HFMA2", "")
at = os.environ.get("STRATA_ATTN_SM60_HFMA2", "")
mode = os.environ.get("STUB_MODE", "")
if mode == "crash":
    sys.stderr.write("CUDA error: out of memory (stub)\n"); sys.exit(9)
if mode == "hang":
    time.sleep(60)
# logs vary run to run: pid and clock must never matter
print("log: pid=%d t=%.6f loading..." % (os.getpid(), time.time()))
tokens = [11, 22, 33, 44]
logits = [[0.1, 0.2, 0.9], [0.3, 0.8, 0.1]]
if impl == "hfma2":
    tokens = [11, 22, 99, 44]          # token drift, logits identical
if gr == "12":
    logits = [[0.1005, 0.2, 0.9], [0.3, 0.8, 0.1]]   # +0.0005
if hg == "1":
    logits = [[0.1, 0.2, 0.9], [0.3, 0.1, 0.8]]       # argmax flips on row 1, diff 0.7
if pf == "1":
    logits = [[0.1, float("nan"), 0.9], [0.3, 0.8, 0.1]]
if at == "1":
    logits = [[0.1, 0.2], [0.3, 0.8]]                  # shape mismatch (2 cols)
if q8 == "1":
    print("warning: inf scale clamped")               # NaN/Inf word only in a log
if mode == "notokens":
    print("done")
else:
    print("prompt  : 1 2 3 4")
    print("output  : " + " ".join(map(str, tokens)))
print("decode                   4 tokens in 100.0 ms  ->  40.00 tok/s")
lf = val("--dump-logits")
if lf:
    rows, cols = len(logits), len(logits[0])
    with open(lf, "wb") as fh:
        if mode == "truncated":
            fh.write(struct.pack("<ii", cols, rows)); fh.write(struct.pack("<f", 0.1))
        else:
            fh.write(struct.pack("<ii", cols, rows))
            for r in logits:
                fh.write(struct.pack("<%df" % cols, *r))
'''


def main() -> int:
    repo = Path(sys.argv[1]) if len(sys.argv) >= 2 else Path.cwd()
    script = repo / "tools" / "p100_parity_matrix.py"
    check(script.exists(), f"missing script: {script}")

    rl = run(script, ["--list-cases"])
    check(rl.returncode == 0 and "STRATA_GR_Q8_SM60=12" in rl.stdout and "iq_xmad" in rl.stdout and "baseline_repeat" in rl.stdout,
          "--list-cases includes verified P100 switches and the determinism case")

    rd = run(script, ["--dry-run", "--cases", "iq_xmad,gr_q8_sm60", "--json"])
    check(rd.returncode == 0, "--dry-run rc 0")
    ddata = json.loads(rd.stdout)
    check(ddata["dry_run"] is True and [r["name"] for r in ddata["results"]] == ["baseline", "iq_xmad", "gr_q8_sm60"],
          "--dry-run JSON case list")
    check(all(r["status"] == "DRY_RUN" for r in ddata["results"]), "dry-run marks every case DRY_RUN")

    for bad in (["--tokens", "1,,2"], ["--tokens", "a"], ["--max-new", "0"], ["--logit-tol", "nan"], ["--cases", "nope"]):
        rb = run(script, [*bad, "--dry-run"])
        check(rb.returncode == 2, f"invalid argument {bad} rejected with rc 2")

    with tempfile.TemporaryDirectory(prefix="parity-test-") as td:
        tmp = Path(td)
        stub = tmp / "fake_engine.py"
        stub.write_text(STUB, encoding="utf-8")
        stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
        dump = tmp / "env.jsonl"
        base_env = {"PATH": "/usr/bin:/bin", "STUB_DUMP": str(dump)}

        def case(name: str, extra: list[str] | None = None, env: dict[str, str] | None = None) -> tuple[subprocess.CompletedProcess[str], dict]:
            p = run(script, ["--engine", str(stub), "--cases", name, "--json", *(extra or [])], env or base_env)
            return p, json.loads(p.stdout)

        # 1. Log noise (pid/time differ every run) is NOT divergence; within-tolerance logits pass; perf is informational.
        p, rep = case("iq_xmad,gr_q8_sm60", ["--dump-logits", "--logit-tol", "0.001", "--json-out", str(tmp / "r.json"),
                                              "--markdown-out", str(tmp / "r.md")])
        check(p.returncode == 0 and rep["ok"] is True, f"matching stub passes (rc={p.returncode} out={p.stdout[:400]})")
        gr = next(r for r in rep["results"] if r["name"] == "gr_q8_sm60")
        check(gr["status"] == "PASS" and abs(gr["logits"]["max_abs_diff"] - 0.0005) < 1e-6, "binary logits parsed, diff measured")
        check(gr["tokens"]["match"] is True and gr["tokens"]["generated"] == [11, 22, 33, 44], "tokens compared separately")
        check(gr["perf"]["decode_tps"] == 40.0, "perf parsed but kept apart")
        check((tmp / "r.json").exists() and (tmp / "r.md").exists(), "reports written")

        # 2. Baseline env is clean, and each case sets only its own switch.
        dirty = {**base_env, "STRATA_IQ_SM60_IMPL": "xmad", "STRATA_GR_Q8_SM60": "12", "STRATA_KEEP": "1"}
        dump.unlink(missing_ok=True)
        case("iq_hfma2", env=dirty)
        calls = [json.loads(l) for l in dump.read_text().splitlines()]
        check("STRATA_IQ_SM60_IMPL" not in calls[0]["env"] and "STRATA_GR_Q8_SM60" not in calls[0]["env"], "baseline strips inherited P100 switches")
        check(calls[0]["env"].get("STRATA_KEEP") == "1", "unrelated STRATA_* preserved")
        check(calls[1]["env"] == {"STRATA_KEEP": "1", "STRATA_IQ_SM60_IMPL": "hfma2"}, "case sets only its own switch")

        # 3. Tight tolerance fails; the failure names the logits.
        p, rep = case("gr_q8_sm60", ["--dump-logits", "--logit-tol", "0.0001"])
        r = rep["results"][1]
        check(p.returncode == 1 and r["status"] == "FAIL" and "logit diff" in " ".join(r["reasons"]), "tolerance exceeded fails")

        # 4. Token drift fails even though logits are identical, and is never hidden.
        p, rep = case("iq_hfma2", ["--dump-logits", "--logit-tol", "1.0"])
        r = rep["results"][1]
        check(p.returncode == 1 and r["status"] == "FAIL" and r["tokens"]["match"] is False and r["tokens"]["first_divergence"] == 2,
              "token divergence fails with first divergent position")
        check(r["logits"]["max_abs_diff"] == 0.0, "logits identical while tokens differ")

        # 5. Argmax flips are reported separately from the max diff.
        p, rep = case("hgemm_sm60", ["--dump-logits", "--logit-tol", "10"])
        r = rep["results"][1]
        check(r["logits"]["argmax_mismatch_rows"] == 1 and r["logits"]["first_argmax_mismatch_row"] == 1, "argmax mismatch reported")

        # 6. NaN in logits fails; NaN/Inf word in a log fails; shape mismatch fails; truncated dump fails.
        p, rep = case("half2_prefill", ["--dump-logits"])
        r = rep["results"][1]
        check(p.returncode == 1 and r["nonfinite"] is True and r["status"] == "FAIL", "NaN logits detected")
        p, rep = case("q8_hfma2")
        check(p.returncode == 1 and rep["results"][1]["log_nonfinite"] is True, "NaN/Inf word in logs fails")
        p, rep = case("attn_hfma2", ["--dump-logits"])
        check(p.returncode == 1 and "shape mismatch" in " ".join(rep["results"][1]["reasons"]), "logit shape mismatch fails")
        p, rep = case("iq_xmad", ["--dump-logits"], {**base_env, "STUB_MODE": "truncated"})
        check(p.returncode == 1 and "invalid logits dump" in " ".join(rep["results"][0]["reasons"]), "truncated logits dump rejected")

        # 7. Engine crash: exit code and stderr tail are preserved; the other cases are skipped, not passed.
        p, rep = case("iq_xmad", env={**base_env, "STUB_MODE": "crash"})
        check(p.returncode == 1 and rep["results"][0]["status"] == "FAIL" and rep["results"][0]["exit_code"] == 9, "crash fails with exit code")
        check("out of memory" in rep["results"][0]["error_excerpt"], "stderr excerpt preserved")
        check(rep["results"][1]["status"] == "SKIP", "cases after a failed baseline are skipped")

        # 8. Missing token line cannot be verified -> FAIL; timeout identified; missing engine is an ERROR.
        p, rep = case("iq_xmad", env={**base_env, "STUB_MODE": "notokens"})
        check(p.returncode == 1 and "no parseable output token line" in " ".join(rep["results"][0]["reasons"]), "missing token line fails")
        p, rep = case("iq_xmad", ["--timeout", "1"], {**base_env, "STUB_MODE": "hang"})
        check(p.returncode == 1 and rep["results"][0]["status"] == "TIMEOUT", "timeout identified")
        p2 = run(script, ["--engine", str(tmp / "nope"), "--cases", "iq_xmad", "--json"])
        check(p2.returncode == 1 and json.loads(p2.stdout)["results"][0]["status"] == "ERROR", "missing engine is an ERROR")

        # 9. Determinism case passes against an identical baseline.
        p, rep = case("baseline_repeat", ["--dump-logits", "--logit-tol", "0"])
        check(p.returncode == 0 and rep["results"][1]["logits"]["max_abs_diff"] == 0.0, "baseline_repeat bit-identical with tol 0")

    print("strata_optmus_parity_matrix_test: ALL PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
