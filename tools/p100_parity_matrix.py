#!/usr/bin/env python3
"""Day-1 Tesla P100 (sm_60) parity matrix runner (stdlib-only, offline-safe).

Runs a clean baseline (every experimental sm_60 switch removed from the environment) and then each opt-in
switch ON ITS OWN (XMAD, HFMA2, shared-memory tables, prefill fast, half2 prefill, attention/QSA/Q8/GR HFMA2,
MTP switches, KQ256) to detect token drift, NaN/Inf and logit divergence once a physical P100 is available.

What is compared, kept apart on purpose:

  tokens   The generated token ids, parsed from the engine's own ``output  :`` line (``gen:`` for the Qwen3.6
           path). Compared EXACTLY against the baseline. Any difference fails the case and the first divergent
           position is reported; it is never hidden by a logit tolerance.
  logits   ``--dump-logits`` files (binary: int32 n_vocab, int32 n_rows, then float32 rows). Reported as max
           absolute difference and number of rows whose argmax differs; fails when the max difference exceeds
           ``--logit-tol``, on any non-finite value, or when the shapes differ. ``--logit-tol`` is an absolute
           bound on raw logits. Its default (1e-2) is a placeholder that has NOT been calibrated against
           hardware: calibrate it from the ``baseline_repeat`` case and a reference run on the P100 before
           trusting a PASS. Bitwise-equal baselines are expected from ``--deterministic``.
  logs     Free-form stdout/stderr. Never compared (they carry timings and paths). They are only scanned for
           NaN/Inf words, which fail the case.
  errors   Exit status, timeout and the tail of stderr/stdout of a failing case are preserved in the report.
  perf     prefill/decode tok/s parsed from the engine's output. Informational only; never a pass/fail input.

``baseline_repeat`` runs the clean baseline a second time and compares it with the first: if that case is not
bit-identical the matrix is measuring noise, not the switches.

Never fabricates GPU metrics or results. A PASS here is only as good as the engine that produced it: with a
stub engine it proves the runner, not the hardware.
"""
from __future__ import annotations

import argparse
import array
import hashlib
import json
import math
import os
import re
import struct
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
    ("baseline_repeat", {}, "Second clean run: determinism / noise floor of the baseline itself"),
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
NONFINITE_WORD_RE = re.compile(r"(?<![A-Za-z0-9_])(?:nan|[-+]?inf|[-+]?infinity)(?![A-Za-z0-9_])", re.IGNORECASE)
OUTPUT_LINE_RE = re.compile(r"^\s*(?:output\s*:|gen\s*:)\s*(.*)$", re.MULTILINE)
PERF_RE = {
    "decode_tps": re.compile(r"^\s*decode\b.*?->\s*([0-9.]+)\s*tok/s", re.MULTILINE),
    "prefill_tps": re.compile(r"^\s*prefill\b.*?->\s*([0-9.]+)\s*tok/s", re.MULTILINE),
}
TAIL_BYTES = 1500


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:16]


def parse_generated_tokens(stdout: str) -> list[int] | None:
    """Token ids from the engine's ``output  :`` (or ``gen:``) line; None when the line is absent or malformed."""
    m = OUTPUT_LINE_RE.search(stdout)
    if m is None:
        return None
    body = m.group(1).strip()
    if not body:
        return []
    try:
        return [int(t) for t in body.split()]
    except ValueError:
        return None


def parse_perf(text: str) -> dict[str, float]:
    perf: dict[str, float] = {}
    for key, rx in PERF_RE.items():
        m = rx.search(text)
        if m:
            try:
                v = float(m.group(1))
            except ValueError:
                continue
            if math.isfinite(v):
                perf[key] = v
    return perf


class LogitsDump:
    def __init__(self, n_vocab: int, n_rows: int, values: "array.array[float]") -> None:
        self.n_vocab = n_vocab
        self.n_rows = n_rows
        self.values = values

    def has_nonfinite(self) -> bool:
        return any(not math.isfinite(v) for v in self.values)

    def row(self, r: int) -> "array.array[float]":
        return self.values[r * self.n_vocab:(r + 1) * self.n_vocab]


def parse_logits_file(path: Path) -> LogitsDump:
    """Parse the engine's binary ``--dump-logits`` file: int32 n_vocab, int32 n_rows, then n_rows*n_vocab float32."""
    data = path.read_bytes()
    if len(data) < 8:
        raise ValueError(f"logits file too short ({len(data)} bytes)")
    n_vocab, n_rows = struct.unpack("<ii", data[:8])
    if n_vocab <= 0 or n_rows < 0:
        raise ValueError(f"bad logits header n_vocab={n_vocab} n_rows={n_rows}")
    expected = 8 + 4 * n_vocab * n_rows
    if len(data) != expected:
        raise ValueError(f"logits file size {len(data)} != header-implied {expected} (n_vocab={n_vocab}, n_rows={n_rows})")
    vals = array.array("f")
    vals.frombytes(data[8:])
    if sys.byteorder != "little":
        vals.byteswap()
    return LogitsDump(n_vocab, n_rows, vals)


def argmax(row: "array.array[float]") -> int:
    best, bi = -math.inf, 0
    for i, v in enumerate(row):
        if v > best:
            best, bi = v, i
    return bi


def compare_logits(base: LogitsDump, cand: LogitsDump) -> dict:
    """Numeric comparison. Raises nothing; shape problems come back as ``error``."""
    if (base.n_vocab, base.n_rows) != (cand.n_vocab, cand.n_rows):
        return {"error": f"shape mismatch: baseline={base.n_rows}x{base.n_vocab} vs case={cand.n_rows}x{cand.n_vocab}"}
    max_diff = 0.0
    argmax_mismatch = 0
    first_argmax_row = None
    for r in range(base.n_rows):
        br, cr = base.row(r), cand.row(r)
        for bv, cv in zip(br, cr):
            d = abs(bv - cv)
            if d > max_diff:
                max_diff = d
        if argmax(br) != argmax(cr):
            argmax_mismatch += 1
            if first_argmax_row is None:
                first_argmax_row = r
    return {"max_abs_diff": max_diff, "argmax_mismatch_rows": argmax_mismatch, "first_argmax_mismatch_row": first_argmax_row,
            "rows": base.n_rows}


def compare_tokens(base: list[int], cand: list[int]) -> tuple[bool, int | None]:
    if base == cand:
        return True, None
    for i, (a, b) in enumerate(zip(base, cand)):
        if a != b:
            return False, i
    return False, min(len(base), len(cand))


def tail(text: str) -> str:
    return text if len(text) <= TAIL_BYTES else "..." + text[-TAIL_BYTES:]


def fmt_num(v: float | None, spec: str = ".6g") -> str:
    if v is None:
        return "-"
    return "inf" if not math.isfinite(v) else format(v, spec)


def render_markdown(report: dict) -> str:
    lines = [
        "# P100 Parity Matrix Report",
        "",
        f"- Engine: `{report['engine']}`",
        f"- Model: `{report['model'] or '(none)'}`",
        f"- Dry run: `{report['dry_run']}`",
        f"- Logit tolerance (absolute, uncalibrated placeholder): `{report['logit_tol']}`",
        "- Tokens are compared exactly; logs are never compared; perf columns are informational only.",
        "",
        "| Case | Status | Tokens == baseline | First token divergence | Max abs logit diff | Argmax-mismatch rows | Non-finite | decode tok/s (info) | Elapsed (s) | Notes |",
        "|---|---|---|---:|---:|---:|---|---:|---:|---|",
    ]
    for r in report["results"]:
        lg = r.get("logits") or {}
        perf = r.get("perf") or {}
        tk = r.get("tokens") or {}
        lines.append(
            f"| `{r['name']}` | **{r['status']}** | {tk.get('match', '-')} | {tk.get('first_divergence', '-') if tk.get('first_divergence') is not None else '-'} | "
            f"{fmt_num(lg.get('max_abs_diff'))} | {lg.get('argmax_mismatch_rows', '-')} | {r['nonfinite']} | "
            f"{fmt_num(perf.get('decode_tps'), '.2f')} | {r['elapsed_s']:.3f} | {'; '.join(r['reasons']) or r['note']} |"
        )
    return "\n".join(lines) + "\n"


def blank_result(name: str, env: dict, cmd: list[str], note: str) -> dict:
    return {
        "name": name, "env": env, "argv": cmd, "status": "PASS", "exit_code": None, "reasons": [], "note": note,
        "tokens": None, "logits": None, "perf": {}, "nonfinite": False, "log_nonfinite": False,
        "elapsed_s": 0.0, "error_excerpt": "", "tokens_sha256": "",
    }


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    extra_args: list[str] = []
    if "--" in raw:
        idx = raw.index("--")
        extra_args = raw[idx + 1:]
        raw = raw[:idx]

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", default="strata-optmus-engine", help="Engine executable path")
    ap.add_argument("--model", default="", help="Model GGUF shard path (--native)")
    ap.add_argument("--tokens", default="1,2,3,4", help="Comma-separated prompt token IDs")
    ap.add_argument("--max-new", type=int, default=16, help="Tokens to generate per case")
    ap.add_argument("--max-context", type=int, default=4096, help="Context size per case")
    ap.add_argument("--kv", default="int8", help="KV cache type (int8, q4_0, fp16, k8v4, fp8)")
    ap.add_argument("--cases", default="", help="Comma-separated subset of cases (always includes baseline)")
    ap.add_argument("--dump-logits", action="store_true", help="Pass --dump-logits and compare the binary logits dumps")
    ap.add_argument("--logit-tol", type=float, default=1e-2, help="Max absolute logit diff allowed vs baseline (uncalibrated default)")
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

    if args.max_new < 1 or args.timeout < 1 or not math.isfinite(args.logit_tol) or args.logit_tol < 0:
        print("error: --max-new/--timeout must be >= 1 and --logit-tol a finite non-negative number", file=sys.stderr)
        return 2
    if not re.fullmatch(r"\s*\d+(\s*,\s*\d+)*\s*", args.tokens):
        print("error: --tokens must be a comma-separated list of non-negative integers", file=sys.stderr)
        return 2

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
            "--stats",
        ]
        if args.model:
            cmd.extend(["--native", args.model])
        if logits_file is not None:
            cmd.extend(["--dump-logits", str(logits_file)])
        cmd.extend(extra_args)
        return cmd

    results: list[dict] = []

    if args.dry_run:
        for name in selected:
            env_overrides, desc = CASE_MAP[name]
            res = blank_result(name, env_overrides, build_cmd(Path("<tmp>/logits.bin") if args.dump_logits else None), desc)
            res["status"] = "DRY_RUN"
            results.append(res)
    else:
        baseline_tokens: list[int] | None = None
        baseline_logits: LogitsDump | None = None
        with tempfile.TemporaryDirectory(prefix="p100-parity-") as td:
            tmpdir = Path(td)
            for name in selected:
                env_overrides, desc = CASE_MAP[name]
                case_env = dict(base_env)
                case_env.update(env_overrides)
                logits_path = (tmpdir / f"{name}.logits") if args.dump_logits else None
                cmd = build_cmd(logits_path)
                res = blank_result(name, env_overrides, cmd, desc)
                results.append(res)
                is_base = name == "baseline"

                t0 = time.monotonic()
                try:
                    proc = subprocess.run(cmd, env=case_env, text=True, capture_output=True, timeout=args.timeout,
                                          errors="replace")
                except FileNotFoundError:
                    res.update(status="ERROR", exit_code=127, elapsed_s=round(time.monotonic() - t0, 4),
                               note=f"engine not found: {args.engine}", reasons=["engine not found"])
                    continue
                except subprocess.TimeoutExpired as exc:
                    partial = (exc.stderr or b"") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
                    if isinstance(partial, bytes):
                        partial = partial.decode("utf-8", errors="replace")
                    res.update(status="TIMEOUT", exit_code=124, elapsed_s=round(time.monotonic() - t0, 4),
                               note=f"timed out after {args.timeout}s", reasons=[f"timeout after {args.timeout}s"],
                               error_excerpt=tail(partial))
                    continue
                res["elapsed_s"] = round(time.monotonic() - t0, 4)
                res["exit_code"] = proc.returncode
                out_text, err_text = proc.stdout or "", proc.stderr or ""
                res["perf"] = parse_perf(out_text) or parse_perf(err_text)
                reasons: list[str] = []

                if proc.returncode != 0:
                    reasons.append(f"engine exit code {proc.returncode}")
                    res["error_excerpt"] = tail((err_text or out_text))

                # --- tokens (from the structured output line, not from raw stdout)
                toks = parse_generated_tokens(out_text)
                if proc.returncode == 0:
                    if toks is None:
                        reasons.append("no parseable output token line (cannot verify tokens)")
                    elif len(toks) == 0:
                        reasons.append("engine generated no tokens")
                res["tokens"] = {"generated": toks, "count": None if toks is None else len(toks), "match": None,
                                 "first_divergence": None}
                if toks is not None:
                    res["tokens_sha256"] = sha256_text(" ".join(map(str, toks)))

                # --- NaN/Inf: logits file and any NaN/Inf word in the logs
                if NONFINITE_WORD_RE.search(out_text) or NONFINITE_WORD_RE.search(err_text):
                    res["log_nonfinite"] = True
                    res["nonfinite"] = True
                    reasons.append("NaN/Inf reported in engine output")

                cand_logits: LogitsDump | None = None
                if logits_path is not None and proc.returncode == 0:
                    if not logits_path.exists():
                        reasons.append("missing logits dump")
                    else:
                        try:
                            cand_logits = parse_logits_file(logits_path)
                            if cand_logits.has_nonfinite():
                                res["nonfinite"] = True
                                reasons.append("non-finite value in logits")
                        except ValueError as exc:
                            reasons.append(f"invalid logits dump: {exc}")

                # --- comparison against the baseline
                if is_base:
                    if not reasons and toks:
                        baseline_tokens, baseline_logits = toks, cand_logits
                        res["note"] = "baseline reference"
                    else:
                        baseline_tokens = None
                else:
                    if baseline_tokens is None:
                        res["status"] = "SKIP"
                        res["note"] = "skipped because the baseline failed"
                        res["reasons"] = reasons + ["baseline failed"] if reasons else ["baseline failed"]
                        continue
                    if toks is not None:
                        match, first = compare_tokens(baseline_tokens, toks)
                        res["tokens"]["match"] = match
                        res["tokens"]["first_divergence"] = first
                        if not match:
                            reasons.append(f"generated tokens diverge from baseline at position {first}")
                    if baseline_logits is not None and cand_logits is not None:
                        cmp = compare_logits(baseline_logits, cand_logits)
                        if "error" in cmp:
                            reasons.append(cmp["error"])
                        else:
                            res["logits"] = cmp
                            if cmp["max_abs_diff"] > args.logit_tol:
                                reasons.append(f"max abs logit diff {cmp['max_abs_diff']:.6g} > tol {args.logit_tol}")
                    elif args.dump_logits and baseline_logits is None and not reasons:
                        reasons.append("baseline has no logits to compare")

                res["reasons"] = reasons
                if reasons:
                    res["status"] = "FAIL"

    any_fail = any(r["status"] in ("FAIL", "ERROR", "TIMEOUT") for r in results)
    report = {
        "engine": args.engine,
        "model": args.model,
        "dry_run": args.dry_run,
        "logit_tol": args.logit_tol,
        "logit_tol_calibrated": False,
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
