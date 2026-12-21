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
           NaN/Inf words, which fail the case. File names and paths ("/models/nan-model/x.gguf") are not words.
  errors   Exit status, timeout and the tail of stderr/stdout of a failing case are preserved in the report.
  perf     prefill/decode tok/s parsed from the engine's output. Informational only; never a pass/fail input.

Logits formats (the engines differ; the matrix says which one it got and never invents the rest):

  generate  ``--dump-logits F``: header + one row per position (the non-native paths). A NATIVE PACK (IQ3_XXS
            ``--native``) leaves that file at 0 bytes because it never reaches the per-token dump site. The matrix
            therefore also sets ``STRATA_DUMP_FIRST_LOGITS=<file>`` (one raw float32 row, no header: the logits of
            the first verify window), which a native pack does write. Whichever file has data is compared.
  q36       ``--logits-format q36``: ``--dump-full-logits F`` (raw float32, ``--max-new`` rows, no header).
  none      an engine that writes neither: tokens are still compared; the report says "LOGITS NOT VERIFIED". It is
            never a logits PASS. ``--require-logits`` turns that into a failure.

Logit files are streamed row by row (memory is O(n_vocab), not O(file)); sizes are validated against the header and
``--max-logits-bytes`` before anything is read. An argmax change fails the case (``--allow-argmax-flip`` records it as
a warning instead) because a tolerance on raw logits must not hide a different greedy token.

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
# NaN/Inf as a standalone word. Anything glued to a path or file name ('/', '\\', '-', '_', '.', alphanumerics on either
# side) is not a numeric report ("/models/nan-model/q.gguf", "inf.log", "nan.gguf").
NONFINITE_WORD_RE = re.compile(
    r"(?<![\w/\\.\-])(?:nan|[-+]?inf(?:inity)?)(?![\w/\\\-])(?!\.\w)", re.IGNORECASE)
OUTPUT_LINE_RE = re.compile(r"^[ \t]*(?:output|gen)[ \t]*:[ \t]*(.*?)\r?$", re.MULTILINE)
_NUM = r"([0-9]+(?:\.[0-9]+)?)"
PERF_RE = {
    "decode_tps": re.compile(r"^[ \t]*decode[ \t]+\d+[ \t]+tokens[ \t]+in[ \t]+[0-9.]+[ \t]+ms[ \t]+->[ \t]*" + _NUM + r"[ \t]*tok/s", re.MULTILINE),
    "prefill_tps": re.compile(r"^[ \t]*prefill[ \t]+\d+[ \t]+tokens[ \t]+in[ \t]+[0-9.]+[ \t]+ms[ \t]+->[ \t]*" + _NUM + r"[ \t]*tok/s", re.MULTILINE),
}
# Qwen3.6 / Qwen4 engine summary lines (stderr), both shapes it prints:
#   strata-q36: prompt N tokens in X ms (Y tok/s), M generated in Z ms (W tok/s)
#   strata-q36: prompt N tokens in X ms, M generated in Z ms (W tok/s), MTP d drafts: ...
Q36_PLAIN_RE = re.compile(r"^[ \t]*strata-q36: prompt (\d+) tokens in " + _NUM + r" ms \(" + _NUM + r" tok/s\), (\d+) generated in "
                          + _NUM + r" ms \(" + _NUM + r" tok/s\)", re.MULTILINE)
Q36_MTP_RE = re.compile(r"^[ \t]*strata-q36: prompt (\d+) tokens in " + _NUM + r" ms, (\d+) generated in " + _NUM + r" ms \("
                        + _NUM + r" tok/s\), MTP", re.MULTILINE)
UNSUPPORTED_FLAG_RE = re.compile(r"unknown (?:option|argument|flag)|unrecognized|unrecognised|invalid option|usage:|unexpected argument",
                                 re.IGNORECASE)
TAIL_BYTES = 1500
MAX_VOCAB = 1 << 22          # 4,194,304 columns: far above any real vocabulary, far below a corrupt header
MAX_ROWS = 1 << 24
DEFAULT_MAX_LOGITS_BYTES = 4 << 30


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:16]


def parse_generated_tokens(stdout: str) -> list[int] | None:
    """Token ids from the engine's ``output  :`` (or ``gen:``) line; None when no line parses as a list of ids.

    The LAST well-formed line wins, so a diagnostic such as ``output: written to x.log`` is skipped instead of
    hiding the real token line (or being mistaken for it)."""
    found: list[int] | None = None
    for m in OUTPUT_LINE_RE.finditer(stdout):
        body = m.group(1).strip()
        if not body:
            found = [] if found is None else found
            continue
        try:
            found = [int(t) for t in body.split()]
        except ValueError:
            continue
    return found


def parse_perf(text: str) -> dict[str, float]:
    perf: dict[str, float] = {}

    def put(key: str, raw: str) -> None:
        try:
            v = float(raw)
        except ValueError:
            return
        if math.isfinite(v):
            perf[key] = v

    for key, rx in PERF_RE.items():
        ms = list(rx.finditer(text))
        if ms:
            put(key, ms[-1].group(1))
    m = None
    for m in Q36_PLAIN_RE.finditer(text):
        pass
    if m is not None:
        put("prefill_tps", m.group(3)); put("decode_tps", m.group(6))
    else:
        for m in Q36_MTP_RE.finditer(text):
            pass
        if m is not None:
            put("decode_tps", m.group(5))
            try:
                n, ms_ = float(m.group(1)), float(m.group(2))
                if ms_ > 0:
                    put("prefill_tps", repr(n / (ms_ / 1000.0)))
            except ValueError:
                pass
    return perf


class LogitsUnavailable(Exception):
    """The engine wrote no logits in this format (empty or missing file). Not an error of the case by itself."""


class LogitsSource:
    """A validated logits file read lazily, one row at a time."""

    def __init__(self, path: Path, kind: str, n_vocab: int, n_rows: int, offset: int) -> None:
        self.path, self.kind, self.n_vocab, self.n_rows, self.offset = path, kind, n_vocab, n_rows, offset

    def rows(self):
        with open(self.path, "rb") as fh:
            fh.seek(self.offset)
            width = 4 * self.n_vocab
            for _ in range(self.n_rows):
                buf = fh.read(width)
                if len(buf) != width:
                    raise ValueError(f"logits file {self.path.name} truncated while reading")
                yield buf


def open_logits(path: Path, kind: str, max_bytes: int, expect_rows: int | None = None) -> LogitsSource:
    """Validate a logits file WITHOUT reading it. kind: 'dump' (int32 n_vocab, int32 n_rows, rows), 'first' (one raw row),
    'q36' (``expect_rows`` raw rows). Raises LogitsUnavailable for missing/empty files, ValueError for malformed ones."""
    try:
        size = path.stat().st_size
    except FileNotFoundError:
        raise LogitsUnavailable("no file written")
    if size == 0:
        raise LogitsUnavailable("empty file (0 bytes)")
    if size > max_bytes:
        raise ValueError(f"logits file is {size} bytes, over --max-logits-bytes {max_bytes}")
    if kind == "dump":
        if size < 8:
            raise ValueError(f"logits file too short ({size} bytes)")
        with open(path, "rb") as fh:
            n_vocab, n_rows = struct.unpack("<ii", fh.read(8))
        if not (0 < n_vocab <= MAX_VOCAB) or not (0 <= n_rows <= MAX_ROWS):
            raise ValueError(f"bad logits header n_vocab={n_vocab} n_rows={n_rows}")
        expected = 8 + 4 * n_vocab * n_rows
        if size != expected:
            raise ValueError(f"logits file size {size} != header-implied {expected} (n_vocab={n_vocab}, n_rows={n_rows})")
        return LogitsSource(path, kind, n_vocab, n_rows, 8)
    if size % 4:
        raise ValueError(f"raw logits file size {size} is not a multiple of 4")
    floats = size // 4
    rows = 1 if kind == "first" else (expect_rows or 0)
    if rows <= 0 or floats % rows:
        raise ValueError(f"raw logits file holds {floats} floats, not divisible into {rows} row(s)")
    n_vocab = floats // rows
    if not (0 < n_vocab <= MAX_VOCAB):
        raise ValueError(f"implied n_vocab {n_vocab} out of range")
    return LogitsSource(path, kind, n_vocab, rows, 0)


def _to_array(buf: bytes) -> "array.array[float]":
    a = array.array("f")
    a.frombytes(buf)
    if sys.byteorder != "little":
        a.byteswap()
    return a


def _argmax(row: "array.array[float]") -> int:
    best, bi = -math.inf, 0
    for i, v in enumerate(row):
        if v > best:
            best, bi = v, i
    return bi


try:  # optional accelerator; the stdlib path below is the reference and gives the same numbers
    if os.environ.get("P100_PARITY_NO_NUMPY"):
        raise ImportError("numpy disabled by P100_PARITY_NO_NUMPY (tests the stdlib path)")
    import numpy as _np
except ImportError:
    _np = None


def row_nonfinite(buf: bytes) -> bool:
    if _np is not None:
        return bool(not _np.isfinite(_np.frombuffer(buf, dtype="<f4")).all())
    return any(not math.isfinite(v) for v in _to_array(buf))


def scan_nonfinite(src: LogitsSource) -> bool:
    return any(row_nonfinite(b) for b in src.rows())


def _row_stats(bb: bytes, cb: bytes) -> tuple[float, bool]:
    """(max abs diff over finite diffs, argmax differs)."""
    if _np is not None:
        b = _np.frombuffer(bb, dtype="<f4"); c = _np.frombuffer(cb, dtype="<f4")
        d = _np.abs(b.astype("f8") - c.astype("f8"))
        d = d[~_np.isnan(d)]
        return (float(d.max()) if d.size else 0.0), bool(int(_np.argmax(b)) != int(_np.argmax(c)))
    ba, ca = _to_array(bb), _to_array(cb)
    md = 0.0
    for x, y in zip(ba, ca):
        d = abs(x - y)
        if d > md:
            md = d
    return md, _argmax(ba) != _argmax(ca)


def compare_logits(base: LogitsSource, cand: LogitsSource) -> dict:
    """Streaming numeric comparison. Shape/kind problems come back as ``error``."""
    if base.kind != cand.kind:
        return {"error": f"logits format differs: baseline={base.kind} vs case={cand.kind}"}
    if (base.n_vocab, base.n_rows) != (cand.n_vocab, cand.n_rows):
        return {"error": f"shape mismatch: baseline={base.n_rows}x{base.n_vocab} vs case={cand.n_rows}x{cand.n_vocab}"}
    max_diff = 0.0
    mismatch = 0
    first = None
    for r, (bb, cb) in enumerate(zip(base.rows(), cand.rows())):
        d, flip = _row_stats(bb, cb)
        if d > max_diff:
            max_diff = d
        if flip:
            mismatch += 1
            if first is None:
                first = r
    return {"max_abs_diff": max_diff, "argmax_mismatch_rows": mismatch, "first_argmax_mismatch_row": first,
            "rows": base.n_rows, "format": base.kind}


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
        f"- Logits: **{'VERIFIED' if report.get('logits_verified') else ('NOT VERIFIED' if report.get('logits_requested') else 'not requested')}**"
        f" ({report.get('logits_cases_compared', 0)} case(s) compared, format `{report.get('logits_format') or '-'}`)",
        *[f"  - limitation: {x}" for x in report.get("logits_limitations", [])],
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
            f"{fmt_num(lg.get('max_abs_diff')) if 'max_abs_diff' in lg else ('n/a' if r.get('logits_status') in ('unavailable', 'invalid') else '-')} | "
            f"{lg.get('argmax_mismatch_rows', '-')} | {r['nonfinite']} | "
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
    ap.add_argument("--dump-logits", action="store_true", help="Request logits dumps and compare them (see 'Logits formats' in the docstring)")
    ap.add_argument("--logits-format", choices=("generate", "q36"), default="generate",
                    help="Which engine's dump to request: generate (--dump-logits + STRATA_DUMP_FIRST_LOGITS) or q36 (--dump-full-logits)")
    ap.add_argument("--require-logits", action="store_true", help="Fail a case whose logits could not be compared (default: report the limitation)")
    ap.add_argument("--allow-argmax-flip", action="store_true", help="Record argmax changes as a warning instead of failing the case")
    ap.add_argument("--max-logits-bytes", type=int, default=DEFAULT_MAX_LOGITS_BYTES, help="Refuse logits files larger than this (default 4 GiB)")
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

    if args.max_new < 1 or args.timeout < 1 or args.max_logits_bytes < 16 or not math.isfinite(args.logit_tol) or args.logit_tol < 0:
        print("error: --max-new/--timeout must be >= 1, --max-logits-bytes >= 16 and --logit-tol a finite non-negative number", file=sys.stderr)
        return 2
    if args.require_logits and not args.dump_logits:
        print("error: --require-logits needs --dump-logits (nothing would be checked otherwise)", file=sys.stderr)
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

    base_env = {k: v for k, v in os.environ.items() if k not in P100_ENV_KEYS and k != "STRATA_DUMP_FIRST_LOGITS"}

    def build_cmd(logits_file: Path | None) -> list[str]:
        cmd = [
            args.engine,
            "--tokens", args.tokens,
            "--max-new", str(args.max_new),
            "--max-context", str(args.max_context),
            "--kv", args.kv,
            "--greedy",
        ]
        if args.logits_format != "q36":
            # strata-q36 (q36_engine.cu) rejects both outside --serve ("usage: strata-q36 ..." exit 2)
            cmd.extend(["--deterministic", "--stats"])
        if args.model:
            cmd.extend(["--native", args.model])
        if logits_file is not None:
            cmd.extend(["--dump-full-logits" if args.logits_format == "q36" else "--dump-logits", str(logits_file)])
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
        baseline_logits: LogitsSource | None = None
        with tempfile.TemporaryDirectory(prefix="p100-parity-") as td:
            tmpdir = Path(td)
            for name in selected:
                env_overrides, desc = CASE_MAP[name]
                case_env = dict(base_env)
                case_env.update(env_overrides)
                logits_path = (tmpdir / f"{name}.logits") if args.dump_logits else None
                first_path = (tmpdir / f"{name}.first-logits") if (args.dump_logits and args.logits_format == "generate") else None
                if first_path is not None:
                    # a native pack never writes the per-position dump; it does write this one (first verify window)
                    case_env["STRATA_DUMP_FIRST_LOGITS"] = str(first_path)
                cmd = build_cmd(logits_path)
                res = blank_result(name, env_overrides, cmd, desc)
                results.append(res)
                is_base = name == "baseline"

                def run_engine(c: list[str]) -> "subprocess.CompletedProcess[str]":
                    return subprocess.run(c, env=case_env, text=True, capture_output=True, timeout=args.timeout, errors="replace")

                t0 = time.monotonic()
                try:
                    proc = run_engine(cmd)
                    if (logits_path is not None and proc.returncode != 0
                            and UNSUPPORTED_FLAG_RE.search((proc.stderr or "") + (proc.stdout or ""))):
                        # the engine does not know the logits flag: keep the token comparison, say so, never fake logits
                        res["logits_unsupported_by_engine"] = tail(proc.stderr or proc.stdout or "")
                        logits_path = first_path = None
                        case_env.pop("STRATA_DUMP_FIRST_LOGITS", None)
                        cmd = build_cmd(None)
                        res["argv"] = cmd
                        proc = run_engine(cmd)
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
                res["perf"] = parse_perf(out_text + "\n" + err_text)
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
                scrub = [x for x in {args.model, args.engine, str(tmpdir), *extra_args} if x and len(x) > 2]

                def scrubbed(t: str) -> str:
                    for x in scrub:
                        t = t.replace(x, " ")
                    return t

                if NONFINITE_WORD_RE.search(scrubbed(out_text)) or NONFINITE_WORD_RE.search(scrubbed(err_text)):
                    res["log_nonfinite"] = True
                    res["nonfinite"] = True
                    reasons.append("NaN/Inf reported in engine output")

                cand_logits: LogitsSource | None = None
                logits_note = ""
                res["logits_status"] = "not_requested" if not args.dump_logits else "unavailable"
                if logits_path is not None and proc.returncode == 0:
                    attempts = ([("q36", logits_path)] if args.logits_format == "q36"
                                else [("dump", logits_path), ("first", first_path)])
                    notes: list[str] = []
                    for kind, fpath in attempts:
                        if fpath is None:
                            continue
                        try:
                            cand_logits = open_logits(fpath, kind, args.max_logits_bytes, args.max_new if kind == "q36" else None)
                            res["logits_kind"] = kind
                            break
                        except LogitsUnavailable as exc:
                            notes.append(f"{kind}: {exc}")
                        except ValueError as exc:
                            reasons.append(f"invalid logits dump: {exc}")
                            res["logits_status"] = "invalid"
                            break
                    if cand_logits is not None:
                        try:
                            if scan_nonfinite(cand_logits):
                                res["nonfinite"] = True
                                reasons.append("non-finite value in logits")
                        except ValueError as exc:
                            reasons.append(f"invalid logits dump: {exc}")
                            res["logits_status"] = "invalid"
                            cand_logits = None
                    elif res["logits_status"] != "invalid":
                        logits_note = ("the engine wrote no logits (" + "; ".join(notes) + "); a native pack never reaches the "
                                       "per-position dump and only writes STRATA_DUMP_FIRST_LOGITS on its verify path")
                elif args.dump_logits and "logits_unsupported_by_engine" in res:
                    logits_note = "the engine rejected the logits flag; tokens compared without logits"
                res["logits_note"] = logits_note

                # --- comparison against the baseline
                if is_base:
                    base_needs_logits = args.require_logits and args.dump_logits and cand_logits is None
                    if not reasons and toks and not base_needs_logits:
                        baseline_tokens, baseline_logits = toks, cand_logits
                        res["note"] = "baseline reference"
                        if cand_logits is not None:
                            res["logits_status"] = "reference"
                            res["logits"] = {"format": cand_logits.kind, "rows": cand_logits.n_rows, "n_vocab": cand_logits.n_vocab}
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
                        try:
                            cmp = compare_logits(baseline_logits, cand_logits)
                        except ValueError as exc:
                            cmp = {"error": f"invalid logits dump: {exc}"}
                        if "error" in cmp:
                            reasons.append(cmp["error"])
                            res["logits_status"] = "invalid"
                        else:
                            res["logits"] = cmp
                            res["logits_status"] = "compared"
                            if cmp["max_abs_diff"] > args.logit_tol:
                                reasons.append(f"max abs logit diff {cmp['max_abs_diff']:.6g} > tol {args.logit_tol}")
                            if cmp["argmax_mismatch_rows"] > 0:
                                msg = (f"argmax changed in {cmp['argmax_mismatch_rows']} row(s), first at row "
                                       f"{cmp['first_argmax_mismatch_row']} (a tolerance on raw logits must not hide a different greedy token)")
                                if args.allow_argmax_flip:
                                    res.setdefault("warnings", []).append(msg)
                                else:
                                    reasons.append(msg)
                    elif args.dump_logits and res["logits_status"] != "invalid":
                        res["logits_status"] = "unavailable"
                        if not res["logits_note"]:
                            res["logits_note"] = "the baseline wrote no comparable logits" if baseline_logits is None else res["logits_note"]
                        if args.require_logits:
                            reasons.append("logits required but not available: " + (res["logits_note"] or "see logits_note"))

                if is_base and args.require_logits and args.dump_logits and cand_logits is None and res["logits_status"] != "invalid":
                    reasons.append("logits required but not available: " + (res["logits_note"] or "see logits_note"))

                res["reasons"] = reasons
                if reasons:
                    res["status"] = "FAIL"

    any_fail = any(r["status"] in ("FAIL", "ERROR", "TIMEOUT") for r in results)
    compared = [r for r in results if r.get("logits_status") == "compared"]
    limitations = sorted({r["logits_note"] for r in results if r.get("logits_note")})
    kinds = sorted({r["logits_kind"] for r in results if r.get("logits_kind")})
    if "first" in kinds:
        limitations.append("coverage: only the first verify window (STRATA_DUMP_FIRST_LOGITS, one row) was compared for "
                           "at least one case; the logits of the other generated tokens were not checked")
    if args.dump_logits and args.logits_format == "q36":
        limitations.append("--dump-full-logits makes q36_engine.cu skip its MTP path: this comparison does not cover MTP")
    report = {
        "logits_requested": bool(args.dump_logits),
        "logits_format": args.logits_format if args.dump_logits else None,
        "logits_kinds_observed": kinds,
        "logits_verified": bool(compared) and not any(r.get("logits_status") in ("unavailable", "invalid") for r in results if r["status"] != "SKIP"),
        "logits_cases_compared": len(compared),
        "logits_limitations": limitations,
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
