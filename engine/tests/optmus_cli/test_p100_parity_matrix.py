#!/usr/bin/env python3
"""Deterministic offline tests for tools/p100_parity_matrix.py."""
from __future__ import annotations

import json
import stat
import subprocess
import sys
import tempfile
from pathlib import Path


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(f"FAIL: {msg}")


def run(script: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(script), *args], text=True, capture_output=True, timeout=20)


def main() -> int:
    repo = Path(sys.argv[1]) if len(sys.argv) >= 2 else Path.cwd()
    script = repo / "tools" / "p100_parity_matrix.py"
    check(script.exists(), f"missing script: {script}")

    # 1. --list-cases
    rl = run(script, ["--list-cases"])
    check(rl.returncode == 0 and "STRATA_GR_Q8_SM60=12" in rl.stdout and "iq_xmad" in rl.stdout,
          "--list-cases includes verified P100 switches")

    # 2. --dry-run --json
    rd = run(script, ["--dry-run", "--cases", "iq_xmad,gr_q8_sm60", "--json"])
    check(rd.returncode == 0, "--dry-run rc 0")
    ddata = json.loads(rd.stdout)
    check(ddata["dry_run"] is True and [r["name"] for r in ddata["results"]] == ["baseline", "iq_xmad", "gr_q8_sm60"],
          "--dry-run JSON case list")

    with tempfile.TemporaryDirectory(prefix="parity-test-") as td:
        tmp = Path(td)
        stub = tmp / "fake_engine.py"
        stub.write_text(
            "#!/usr/bin/env python3\n"
            "import os, sys\n"
            "logits_path = None\n"
            "if '--dump-logits' in sys.argv:\n"
            "    logits_path = sys.argv[sys.argv.index('--dump-logits') + 1]\n"
            "impl = os.environ.get('STRATA_IQ_SM60_IMPL', '')\n"
            "gr = os.environ.get('STRATA_GR_Q8_SM60', '')\n"
            "pf = os.environ.get('STRATA_PF_H2_SM60', '')\n"
            "if pf == '1':\n"
            "    print('tokens: 1 2 nan')\n"
            "    if logits_path:\n"
            "        open(logits_path, 'w').write('0.1 nan\\n')\n"
            "elif impl == 'hfma2':\n"
            "    print('tokens: 1 2 99')\n"
            "    if logits_path:\n"
            "        open(logits_path, 'w').write('0.1 0.9\\n')\n"
            "elif gr == '12':\n"
            "    print('tokens: 1 2 3')\n"
            "    if logits_path:\n"
            "        open(logits_path, 'w').write('0.1005 0.2000\\n')\n"
            "else:\n"
            "    print('tokens: 1 2 3')\n"
            "    if logits_path:\n"
            "        open(logits_path, 'w').write('0.1000 0.2000\\n')\n",
            encoding="utf-8",
        )
        stub.chmod(stub.stat().st_mode | stat.S_IEXEC)

        # 3. Matching stub (PASS) with logit diff within tolerance
        md_out = tmp / "report.md"
        js_out = tmp / "report.json"
        rp = run(script, [
            "--engine", str(stub), "--cases", "iq_xmad,gr_q8_sm60",
            "--dump-logits", "--logit-tol", "0.001", "--json",
            "--json-out", str(js_out), "--markdown-out", str(md_out),
        ])
        check(rp.returncode == 0, f"matching stub passes (out={rp.stdout}, err={rp.stderr})")
        pdata = json.loads(rp.stdout)
        check(pdata["ok"] is True and md_out.exists() and js_out.exists(), "reports written on PASS")
        gr_res = next(r for r in pdata["results"] if r["name"] == "gr_q8_sm60")
        check(gr_res["status"] == "PASS" and abs(gr_res["max_logit_diff"] - 0.0005) < 1e-6, "logit diff measured")

        # 4. Tight tolerance triggers FAIL
        rt = run(script, [
            "--engine", str(stub), "--cases", "gr_q8_sm60",
            "--dump-logits", "--logit-tol", "0.0001", "--json",
        ])
        check(rt.returncode == 1 and json.loads(rt.stdout)["results"][1]["status"] == "FAIL",
              "exceeded logit tolerance fails")

        # 5. Token drift stub fails
        rdiff = run(script, ["--engine", str(stub), "--cases", "iq_hfma2", "--json"])
        check(rdiff.returncode == 1 and json.loads(rdiff.stdout)["results"][1]["status"] == "FAIL",
              "token drift detected as FAIL")

        # 6. NaN stub fails
        rnan = run(script, ["--engine", str(stub), "--cases", "half2_prefill", "--dump-logits", "--json"])
        ndata = json.loads(rnan.stdout)
        check(rnan.returncode == 1 and ndata["results"][1]["nonfinite"] is True and ndata["results"][1]["status"] == "FAIL",
              "NaN output detected as FAIL")

    print("strata_optmus_parity_matrix_test: ALL PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
