#!/usr/bin/env python3
"""Day-1 Tesla P100 (sm_60) parity matrix runner (stdlib-only, offline-safe).

Runs a deterministic baseline (no experimental sm_60 env switches) and then each
isolated opt-in switch (XMAD, HFMA2, shared-memory tables, prefill fast, half2
prefill, attention/QSA/Q8/GR HFMA2, MTP switches, KQ256) to detect token drift,
NaN/Inf, or logit divergence once physical P100 hardware is available.

Never fabricates GPU metrics or results.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

P100_ENV_KEYS = (
    "STRATA_IQ_SM60_IMPL",
    "STRATA_IQ_SM60_SMEM_GRID",
    "STRATA_IQ_SM60_SMEM_SIGNS",
    "STRATA_P100_PREFILL_FAST",
    "STRATA_PF_H2_SM60",
    "STRATA_HGEMM_SM60",
    "STRATA_ATTN_SM60_HFMA2",
    "STRATA_SCORES_DX_HFMA2",
    "STRATA_Q8_SM60_HFMA2",
    "STRATA_GR_Q8_SM60",
    "STRATA_MTP_HC_Q8",
    "STRATA_MTP_PENALTY",
    "STRATA_MTP_PENALTY_TEMP",
    "STRATA_DF2_HFMA2",
    "STRATA_DF2_HEAD_Q4",
    "STRATA_NVFP4_SM60",
    "STRATA_NVFP4_AVX2_PACKED",
    "STRATA_KQ256",
)

CASES: list[tuple[str, dict[str, str], str]] = [
    ("baseline", {}, "Stock path (all experimental sm_60 switches stripped)"),
    ("iq_xmad", {"STRATA_IQ_SM60_IMPL": "xmad"}, "Pascal XMAD IQ2/IQ3 experts"),
    ("iq_xmad_smem_grid", {"STRATA_IQ_SM60_IMPL": "xmad", "STRATA_IQ_SM60_SMEM_GRID": "3"}, "XMAD + IQ codebook in shared memory"),
    ("iq_xmad_smem_both", {"STRATA_IQ_SM60_IMPL": "xmad", "STRATA_IQ_SM60_SMEM_GRID": "3", "STRATA_IQ_SM60_SMEM_SIGNS": "3"}, "XMAD + codebook & signs in shared memory"),
    ("iq_hfma2", {"STRATA_IQ_SM60_IMPL": "hfma2"}, "qr0n HFMA2 gate/up backend"),
    ("prefill_fast", {"STRATA_P100_PREFILL_FAST": "1"}, "P100 prefill fast switch bundle"),
    ("half2_prefill", {"STRATA_PF_H2_SM60": "1"}, "half2 routed prompt experts"),
    ("hgemm_sm60", {"STRATA_HGEMM_SM60": "1"}, "HFMA2 HGEMM with split-K"),
    ("attn_hfma2", {"STRATA_ATTN_SM60_HFMA2": "1"}, "INT8 KV decode attention in HFMA2"),
    ("scores_hfma2", {"STRATA_SCORES_DX_HFMA2": "1"}, "QSA block scorer in HFMA2"),
    ("q8_hfma2", {"STRATA_Q8_SM60_HFMA2": "1"}, "Q8_0 GEMV FP16 block dots"),
    ("gr_q8_sm60", {"STRATA_GR_Q8_SM60": "12"}, "Packed-plane HFMA2 HC kernels (must be 12)"),
    ("mtp_hc_q8", {"STRATA_MTP_HC_Q8": "1"}, "Q8_0 copies of MTP draft HC projections"),
    ("mtp_penalty", {"STRATA_MTP_PENALTY": "1"}, "Penalty-aware greedy MTP drafts"),
    ("kq256_cpu", {"STRATA_KQ256": "1"}, "AVX2 multi-token CPU expert path"),
]

CASE_MAP = {name: (env, desc) for name, env, desc in CASES}
NAN_INF_RE = re.compile(r"\b(?:nan|-?inf|infinity)\b", re.IGNORECASE)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:16]


def parse_logits_file(path: Path) -> tuple[list[list[float]], bool]:
    """Parse whitespace-separated float rows from --dump-logits output."""
    rows: list[list[float]] = []
    has_nonfinite = False
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s:
            continue
        vals: list[float] = []
        for tok in s.split():
            v = float(tok)
            if not math.isfinite(v):
                has_nonfinite = True
            vals.append(v)
        rows.append(vals)
    return rows, has_nonfinite


def compare_logits(base_rows: list[list[float]], cand_rows: list[list[float]]) -> tuple[float | None, str | None]:
    if len(base_rows) != len(cand_rows):
        return None, f"row count mismatch: baseline={len(base_rows)} vs case={len(cand_rows)}"
    max_diff = 0.0
    for r_idx, (br, cr) in enumerate(zip(base_rows, cand_rows)):
        if len(br) != len(cr):
            return None, f"col count mismatch at row {r_idx}: baseline={len(br)} vs case={len(cr)}"
        for bv, cv in zip(br, cr):
            if not math.isfinite(bv) or not math.isfinite(cv):
                return float("inf"), f"non-finite value at row {r_idx}"
            d = abs(bv - cv)
            if d > max_diff:
                max_diff = d
    return max_diff, None


def render_markdown(report: dict) -> str:
    lines = [
        "# P100 Parity Matrix Report",
        "",
        f"- Engine: `{report['engine']}`",
        f"- Model: `{report['model'] or '(none)'}`",
        f"- Dry run: `{report['dry_run']}`",
        f"- Logit tolerance: `{report['logit_tol']}`",
        "",
        "| Case | Status | Exact Output | Max Logit Diff | Non-finite | Elapsed (s) | Notes |",
        "|---|---|---|---:|---|---:|---|",
    ]
    for r in report["results"]:
        md = "-" if r["max_logit_diff"] is None else (
            "inf" if not math.isfinite(r["max_logit_diff"]) else f"{r['max_logit_diff']:.6g}"
        )
        lines.append(
            f"| `{r['name']}` | **{r['status']}** | {r['output_match']} | {md} | {r['nonfinite']} | "
            f"{r['elapsed_s']:.3f} | {r['note']} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    extra_args: list[str] = []
    if "--" in raw:
        idx = raw.index("--")
        extra_args = raw[idx + 1 :]
        raw = raw[:idx]

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", default="strata-optmus-engine", help="Engine executable path")
    ap.add_argument("--model", default="", help="Model GGUF shard path (--native)")
    ap.add_argument("--tokens", default="1,2,3,4", help="Comma-separated prompt token IDs")
    ap.add_argument("--max-new", type=int, default=16, help="Tokens to generate per case")
    ap.add_argument("--max-context", type=int, default=4096, help="Context size per case")
    ap.add_argument("--kv", default="int8", help="KV cache type (int8, q4_0, fp16, k8v4, fp8)")
    ap.add_argument("--cases", default="", help="Comma-separated subset of cases (always includes baseline)")
    ap.add_argument("--dump-logits", action="store_true", help="Pass --dump-logits and compare max abs diff")
    ap.add_argument("--logit-tol", type=float, default=1e-2, help="Max absolute logit diff allowed vs baseline")
    ap.add_argument("--timeout", type=int, default=180, help="Per-case timeout in seconds")
    ap.add_argument("--dry-run", action="store_true", help="Print matrix plan without executing engine")
    ap.add_argument("--list-cases", action="store_true", help="List available parity cases and exit")
    ap.add_argument("--json", action="store_true", help="Print JSON report to stdout")
    ap.add_argument("--json-out", default="", help="Write JSON report to file")
    ap.add_argument("--markdown-out", default="", help="Write Markdown report to file")
    args = ap.parse_args(raw)

    if args.list_cases:
        for name, env_vars, desc in CASES:
            env_str = " ".join(f"{k}={v}" for k, v in env_vars.items()) or "(clean baseline)"
            print(f"{name:20s}  {env_str}  -- {desc}")
        return 0

    selected: list[str] = ["baseline"]
    if args.cases:
        for item in args.cases.split(","):
            cname = item.strip()
            if not cname:
                continue
            if cname not in CASE_MAP:
                print(f"error: unknown case '{cname}' (use --list-cases)", file=sys.stderr)
                return 2
            if cname != "baseline" and cname not in selected:
                selected.append(cname)
    else:
        selected = [name for name, _, _ in CASES]

    base_env = {k: v for k, v in os.environ.items() if k not in P100_ENV_KEYS}

    def build_cmd(logits_file: Path | None) -> list[str]:
        cmd = [
            args.engine,
            "--tokens", args.tokens,
            "--max-new", str(args.max_new),
            "--max-context", str(args.max_context),
            "--kv", args.kv,
            "--greedy",
            "--deterministic",
        ]
        if args.model:
            cmd.extend(["--native", args.model])
        if logits_file is not None:
            cmd.extend(["--dump-logits", str(logits_file)])
        cmd.extend(extra_args)
        return cmd

    results: list[dict] = []
    any_fail = False

    if args.dry_run:
        for name in selected:
            env_overrides, desc = CASE_MAP[name]
            cmd = build_cmd(Path("<tmp>/logits.txt") if args.dump_logits else None)
            results.append({
                "name": name,
                "env": env_overrides,
                "argv": cmd,
                "status": "DRY_RUN",
                "exit_code": 0,
                "output_sha256": "",
                "output_match": None,
                "max_logit_diff": None,
                "nonfinite": False,
                "elapsed_s": 0.0,
                "note": desc,
            })
    else:
        baseline_out: str | None = None
        baseline_logits: list[list[float]] | None = None
        with tempfile.TemporaryDirectory(prefix="p100-parity-") as td:
            tmpdir = Path(td)
            for name in selected:
                env_overrides, desc = CASE_MAP[name]
                case_env = dict(base_env)
                case_env.update(env_overrides)
                logits_path = (tmpdir / f"{name}.logits") if args.dump_logits else None
                cmd = build_cmd(logits_path)
                t0 = time.monotonic()
                try:
                    proc = subprocess.run(
                        cmd, env=case_env, text=True, capture_output=True, timeout=args.timeout
                    )
                    elapsed = time.monotonic() - t0
                    rc = proc.returncode
                    out_text = proc.stdout or ""
                    err_text = proc.stderr or ""
                except FileNotFoundError:
                    elapsed = time.monotonic() - t0
                    results.append({
                        "name": name, "env": env_overrides, "argv": cmd,
                        "status": "ERROR", "exit_code": 127,
                        "output_sha256": "", "output_match": False,
                        "max_logit_diff": None, "nonfinite": False,
                        "elapsed_s": round(elapsed, 4),
                        "note": f"engine not found: {args.engine}",
                    })
                    any_fail = True
                    continue
                except subprocess.TimeoutExpired:
                    elapsed = time.monotonic() - t0
                    results.append({
                        "name": name, "env": env_overrides, "argv": cmd,
                        "status": "TIMEOUT", "exit_code": 124,
                        "output_sha256": "", "output_match": False,
                        "max_logit_diff": None, "nonfinite": False,
                        "elapsed_s": round(elapsed, 4),
                        "note": f"timed out after {args.timeout}s",
                    })
                    any_fail = True
                    continue

                nonfinite = bool(NAN_INF_RE.search(out_text) or NAN_INF_RE.search(err_text))
                out_hash = sha256_text(out_text.strip())
                max_diff: float | None = None
                note = desc
                status = "PASS"
                output_match: bool | None = True

                cand_logits: list[list[float]] | None = None
                if logits_path is not None and logits_path.exists():
                    try:
                        cand_logits, l_nonfinite = parse_logits_file(logits_path)
                        if l_nonfinite:
                            nonfinite = True
                    except ValueError as exc:
                        status = "FAIL"
                        note = f"invalid logits output: {exc}"

                if rc != 0:
                    status = "FAIL"
                    output_match = False
                    note = f"exit code {rc}"
                elif nonfinite:
                    status = "FAIL"
                    note = "detected NaN/Inf in output or logits"

                if name == "baseline":
                    if status == "PASS":
                        baseline_out = out_text.strip()
                        baseline_logits = cand_logits
                        note = "baseline reference"
                    else:
                        output_match = False
                        any_fail = True
                else:
                    if baseline_out is None:
                        status = "SKIP"
                        output_match = None
                        note = "skipped because baseline failed"
                    else:
                        output_match = (out_text.strip() == baseline_out)
                        if not output_match and status == "PASS":
                            status = "FAIL"
                            note = "output diverged from baseline"
                        if baseline_logits is not None and cand_logits is not None:
                            max_diff, lerr = compare_logits(baseline_logits, cand_logits)
                            if lerr is not None:
                                status = "FAIL"
                                note = lerr
                            elif max_diff is not None and max_diff > args.logit_tol:
                                status = "FAIL"
                                note = f"max logit diff {max_diff:.6g} > tol {args.logit_tol}"
                        elif baseline_logits is not None and cand_logits is None and args.dump_logits:
                            status = "FAIL"
                            note = "missing logits dump"

                if status in ("FAIL", "ERROR", "TIMEOUT"):
                    any_fail = True

                results.append({
                    "name": name,
                    "env": env_overrides,
                    "argv": cmd,
                    "status": status,
                    "exit_code": rc,
                    "output_sha256": out_hash,
                    "output_match": output_match,
                    "max_logit_diff": max_diff,
                    "nonfinite": nonfinite,
                    "elapsed_s": round(elapsed, 4),
                    "note": note,
                })

    report = {
        "engine": args.engine,
        "model": args.model,
        "dry_run": args.dry_run,
        "logit_tol": args.logit_tol,
        "ok": not any_fail,
        "results": results,
    }

    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md = render_markdown(report)
    if args.markdown_out:
        Path(args.markdown_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.markdown_out).write_text(md, encoding="utf-8")

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(md, end="")

    return 0 if not any_fail else 1


if __name__ == "__main__":
    raise SystemExit(main())
