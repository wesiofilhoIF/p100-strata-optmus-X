#!/usr/bin/env python3
"""Offline security regression tests for the strata-optmus CLI (no GPU, no model, no network).

Covers: private (0700/0600) state, the API key kept out of argv / runconfig / JSON / dry-run / `config show`,
refusal to write through symlinks, and `doctor` flagging loose permissions.
"""
from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

KEY = "sk-test-0123456789abcdef"


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(f"FAIL: {msg}")


def run(cli: str, args: list[str], env: dict[str, str], timeout: int = 30) -> subprocess.CompletedProcess[str]:
    return subprocess.run([cli, *args], env=env, text=True, capture_output=True, timeout=timeout)


def mode(p: Path) -> int:
    return stat.S_IMODE(p.lstat().st_mode)


def main() -> int:
    cli = sys.argv[1]
    with tempfile.TemporaryDirectory(prefix="optmus-sec-") as td:
        tmp = Path(td)
        cfg_home, state_home, cache_home = tmp / "cfg", tmp / "state", tmp / "cache"
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(tmp / "home"),
            "XDG_CONFIG_HOME": str(cfg_home),
            "XDG_STATE_HOME": str(state_home),
            "XDG_CACHE_HOME": str(cache_home),
        }
        app_cfg, app_state, app_cache = cfg_home / "strata-optmus", state_home / "strata-optmus", cache_home / "strata-optmus"

        # 1. a permissive umask must not leak: setup creates 0700 dirs and a 0600 config
        old = os.umask(0)
        try:
            r = run(cli, ["setup", "--write-config", "--json"], env)
        finally:
            os.umask(old)
        check(r.returncode == 0, f"setup rc 0 ({r.stderr})")
        for d in (app_cfg, app_state, app_state / "logs", app_cache, app_cache / "benchmarks"):
            check(d.is_dir() and mode(d) == 0o700, f"{d.name} is 0700 (got {oct(mode(d))})")
        cfgfile = app_cfg / "config.toml"
        check(cfgfile.exists() and mode(cfgfile) == 0o600, f"config.toml 0600 (got {oct(mode(cfgfile))})")

        # 2. setup tightens an existing loose directory and config left by an older version
        os.chmod(app_cfg, 0o755)
        os.chmod(cfgfile, 0o644)
        r = run(cli, ["setup", "--json"], env)
        check(r.returncode == 0 and mode(app_cfg) == 0o700, "setup re-tightens the config directory")
        r = run(cli, ["setup", "--write-config", "--force", "--json"], env)
        check(r.returncode == 0 and mode(cfgfile) == 0o600, "setup --write-config --force rewrites the config as 0600")
        r = run(cli, ["config", "set", "server.api_key", KEY], env)
        check(r.returncode == 0 and mode(cfgfile) == 0o600, f"config set rewrites 0600 (rc={r.returncode} {r.stderr})")
        # AUD-01: `config set` must not echo the credential (text, --json, --dry-run), yet must still persist it
        check(KEY not in r.stdout + r.stderr and "<redacted>" in r.stdout, f"config set text output masks the key ({r.stdout!r})")
        KEY2 = KEY + "-second"
        for flags in (["--dry-run"], ["--dry-run", "--json"], [], ["--json"]):
            r = run(cli, ["config", "set", "server.api_key", KEY2, *flags], env)
            check(r.returncode == 0, f"config set {flags} rc 0 ({r.stderr})")
            check(KEY2 not in r.stdout + r.stderr, f"config set {flags} never prints the key")
            check("<redacted>" in r.stdout, f"config set {flags} shows <redacted>")
            if "--dry-run" in flags:
                check(KEY2 not in cfgfile.read_text(), f"config set {flags} does not write the key")
            else:
                check(KEY2 in cfgfile.read_text(), "config set persisted the new key in the private file")
        r = run(cli, ["config", "set", "server.api_key", KEY], env)
        r = run(cli, ["config", "set", "server.port", "8123", "--json"], env)
        check(json.loads(r.stdout)["value"] == "8123", "non-secret values are still echoed")

        # 3. doctor warns about a loose sensitive file and is quiet when fixed
        os.chmod(cfgfile, 0o644)
        d = json.loads(run(cli, ["doctor", "--json"], env).stdout)
        pf = next(c for c in d["checks"] if c["id"] == "private_files")
        check(pf["status"] == "warn" and "config.toml" in pf["detail"], f"doctor flags a 0644 config ({pf})")
        os.chmod(cfgfile, 0o600)
        d = json.loads(run(cli, ["doctor", "--json"], env).stdout)
        check(next(c for c in d["checks"] if c["id"] == "private_files")["status"] == "ok", "doctor quiet when private")

        # 4. config show masks the key; config get still returns it on explicit request
        r = run(cli, ["config", "show"], env)
        check(KEY not in r.stdout and "<redacted>" in r.stdout, "config show masks api_key")
        r = run(cli, ["config", "show", "--json"], env)
        check(KEY not in r.stdout, "config show --json masks api_key")
        r = run(cli, ["config", "get", "server.api_key"], env)
        check(KEY in r.stdout, "config get returns the key when asked for it explicitly")

        # 5. server launch: key goes in the child's environment only
        stub = tmp / "server.py"
        dump = tmp / "dump.json"
        stub.write_text(
            "import json, os, sys, time, signal\n"
            f"open({str(dump)!r}, 'w').write(json.dumps({{'argv': sys.argv, 'env_key': os.environ.get('STRATA_API_KEY', ''),\n"
            "    'cfg': open(sys.argv[sys.argv.index('--config') + 1]).read() if '--config' in sys.argv else ''}))\n"
            "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n"
            "while True:\n    time.sleep(0.1)\n",
            encoding="utf-8",
        )
        engine = tmp / "engine"
        engine.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        engine.chmod(0o755)
        model = tmp / "m.gguf"
        model.write_bytes(b"GGUF")
        base = ["launch", "--mode", "server", "--server-script", str(stub), "--engine-bin", str(engine), "--model", str(model),
                "--port", "18943", "--api-key", KEY, "--allow-root"]

        for flags in (["--dry-run", "--json"], ["--dry-run"]):
            r = run(cli, [*base, *flags], env)
            check(r.returncode == 0, f"dry-run rc 0 ({r.stderr})")
            check(KEY not in r.stdout + r.stderr, f"dry-run {flags} never prints the API key")
        r = run(cli, [*base, "--json"], env)
        check(r.returncode == 0, f"server launch rc 0 ({r.stderr} {r.stdout[:200]})")
        check(KEY not in r.stdout + r.stderr, "launch --json never prints the API key")
        for _ in range(50):
            if dump.exists():
                break
            time.sleep(0.1)
        check(dump.exists(), "server stub started")
        got = json.loads(dump.read_text())
        check(KEY not in " ".join(got["argv"]), "the API key is not on the server command line (visible in ps)")
        check("--api-key" not in got["argv"], "no --api-key argument")
        check(got["env_key"] == KEY, "the key reaches the server through STRATA_API_KEY")
        check(KEY not in got["cfg"], "runconfig.json does not contain the key")
        runconfig = app_state / "runconfig.json"
        check(mode(runconfig) == 0o600, f"runconfig.json 0600 (got {oct(mode(runconfig))})")
        check(mode(app_state / "instance.json") == 0o600, "instance.json 0600")
        log = app_state / "logs" / "strata-optmus.log"
        check(log.exists() and mode(log) == 0o600, f"log 0600 (got {oct(mode(log)) if log.exists() else 'missing'})")
        check(KEY not in (app_state / "instance.json").read_text(), "instance.json does not hold the key")
        st = run(cli, ["status", "--json"], env)
        check(KEY not in st.stdout, "status never prints the key")
        run(cli, ["stop", "--json"], env)

        # 5b. a credential merely exported in the caller's shell is not persisted either: runconfig.json records the
        #     STRATA_* switches the caller exported, and STRATA_API_KEY must not be one of them
        INHERITED = "sk-inherited-from-shell-9876543210"
        base_nokey = base[:base.index("--api-key")] + ["--allow-root"]
        dump.unlink()
        env_inh = {**env, "STRATA_API_KEY": INHERITED, "STRATA_FOO_TOKEN": INHERITED, "STRATA_IQ_SM60_IMPL": "hfma2",
                   "STRATA_AUTH_TOKEN": INHERITED, "STRATA_BEARER": INHERITED, "STRATA_PREFILL_YIELD_TOKENS": "1024"}
        r = run(cli, [*base_nokey, "--json"], env_inh)
        check(r.returncode == 0, f"launch with an inherited key rc 0 ({r.stderr} {r.stdout[:200]})")
        for _ in range(50):
            if dump.exists():
                break
            time.sleep(0.1)
        check(dump.exists(), "server stub started (inherited env)")
        rc_text = (app_state / "runconfig.json").read_text()
        check(INHERITED not in rc_text, "runconfig.json does not persist an API key / token inherited from the shell")
        check("STRATA_API_KEY" not in rc_text and "STRATA_FOO_TOKEN" not in rc_text,
              "runconfig.json does not even name the inherited secret variables")
        check("STRATA_IQ_SM60_IMPL" in rc_text, "ordinary STRATA_* switches are still recorded (no over-filtering)")
        # AUD-06: a technical *_TOKENS counter is not a credential and must stay in the reproducible record
        check('"STRATA_PREFILL_YIELD_TOKENS"' in rc_text and "1024" in rc_text, "STRATA_PREFILL_YIELD_TOKENS is recorded in runconfig.json")
        check("STRATA_AUTH_TOKEN" not in rc_text and "STRATA_BEARER" not in rc_text, "auth/bearer credentials are not recorded")
        check(INHERITED not in r.stdout + r.stderr, "launch --json does not print the inherited key")
        run(cli, ["stop", "--json"], env)   # a live instance would make the dry-run fail early and prove nothing
        r = run(cli, [*base_nokey, "--dry-run", "--json"], env_inh)
        check(r.returncode == 0 and '"dry_run":true' in r.stdout, f"dry-run with an inherited key succeeds (rc={r.returncode} {r.stderr[:200]})")
        check(INHERITED not in r.stdout + r.stderr, "dry-run does not print the inherited key")
        check("STRATA_PREFILL_YIELD_TOKENS" in r.stdout and "1024" in r.stdout, "dry-run shows STRATA_PREFILL_YIELD_TOKENS=1024 (not redacted)")
        run(cli, ["stop", "--json"], env)

        # 6. an old, world-readable log is tightened on the next launch, and a symlinked log is refused
        os.chmod(log, 0o644)
        dump.unlink()
        r = run(cli, [*base, "--json"], env)
        check(r.returncode == 0 and mode(log) == 0o600, "an existing 0644 log is tightened")
        run(cli, ["stop", "--json"], env)
        victim = tmp / "victim.txt"
        victim.write_text("orig")
        log.unlink()
        log.symlink_to(victim)
        r = run(cli, [*base, "--json"], env)
        check(r.returncode != 0 and victim.read_text() == "orig", "a symlinked log is refused and its target untouched")
        check(not (app_state / "instance.json").exists(), "no state recorded for a launch that never started")
        log.unlink()

        # 7. state/config symlinks are not followed or replaced
        cfgfile.unlink()
        cfgfile.symlink_to(victim)
        r = run(cli, ["config", "set", "server.port", "9000"], env)
        check(r.returncode != 0 and victim.read_text() == "orig" and cfgfile.is_symlink(), "config write refuses to replace a symlink")

        # 8. logs --clear does not follow a symlink either
        log.symlink_to(victim)
        r = run(cli, ["logs", "--clear"], env)
        check(r.returncode != 0 and victim.read_text() == "orig", "logs --clear refuses a symlinked log")

        # 9. AUD-09: a dangling symlink is an error, not a silent "cleared"; reading one is refused too
        log.unlink()
        log.symlink_to(tmp / "does-not-exist")
        r = run(cli, ["logs", "--clear"], env)
        check(r.returncode != 0 and "cleared" not in r.stdout and not (tmp / "does-not-exist").exists(),
              f"logs --clear on a dangling symlink fails and creates nothing (rc={r.returncode} {r.stdout!r} {r.stderr!r})")
        r = run(cli, ["logs"], env)
        check(r.returncode != 0 and "symbolic link" in r.stderr and victim.read_text() == "orig", f"logs refuses to read through a symlink ({r.stderr!r})")
        log.unlink()

        # 10. AUD-09: a missing log is "nothing to clear" (success); a directory or FIFO in its place is refused, not followed or hung on
        r = run(cli, ["logs", "--clear"], env)
        check(r.returncode == 0 and "nothing to clear" in r.stdout, f"logs --clear with no log is a no-op ({r.stdout!r})")
        log.mkdir()
        r = run(cli, ["logs", "--clear"], env)
        check(r.returncode != 0, "logs --clear refuses a directory")
        log.rmdir()
        os.mkfifo(log)
        r = run(cli, ["logs", "--clear"], env, timeout=10)
        check(r.returncode != 0, "logs --clear refuses a FIFO without hanging")
        r = run(cli, ["logs"], env, timeout=10)
        check(r.returncode != 0, "logs refuses to read a FIFO without hanging")
        log.unlink()

        # 11. AUD-09: a loose 0644 log is tightened by --clear and really emptied; content is read back through the descriptor
        log.write_text("one\ntwo\nthree\n")
        log.chmod(0o644)
        r = run(cli, ["logs", "-n", "2"], env)
        check(r.returncode == 0 and r.stdout == "two\nthree\n", f"logs tail through the descriptor ({r.stdout!r})")
        r = run(cli, ["logs", "--clear"], env)
        check(r.returncode == 0 and log.stat().st_size == 0 and mode(log) == 0o600, f"logs --clear empties and tightens ({oct(mode(log))})")

        # 12. AUD-09: --tokens-file of benchmark refuses FIFOs/devices/directories/oversized files instead of blocking, and reads a symlinked file
        if cfgfile.is_symlink():
            cfgfile.unlink()   # step 7 left a symlinked (and no longer valid) config behind
        tokf = tmp / "toks.txt"
        tokf.write_text("1,2,3\n")
        modelf = tmp / "m.gguf"
        modelf.write_bytes(b"GGUF")
        fifo = tmp / "toks.fifo"
        os.mkfifo(fifo)
        base = ["benchmark", "--dry-run", "--allow-no-gpu", "--model", str(modelf), "--suite", "engine", "--json"]
        r = run(cli, [*base, "--tokens-file", str(fifo)], env, timeout=10)
        check(r.returncode == 2 and "not a regular file" in r.stderr, f"--tokens-file FIFO refused without hanging ({r.stderr!r})")
        r = run(cli, [*base, "--tokens-file", "/dev/zero"], env, timeout=10)
        check(r.returncode == 2, "--tokens-file /dev/zero refused (no unbounded read)")
        r = run(cli, [*base, "--tokens-file", str(tmp)], env, timeout=10)
        check(r.returncode == 2, "--tokens-file directory refused")
        big = tmp / "big.txt"
        big.write_bytes(b"1," * (5 * 1024 * 1024))
        r = run(cli, [*base, "--tokens-file", str(big)], env, timeout=20)
        check(r.returncode == 2 and "too large" in r.stderr, f"oversized --tokens-file refused ({r.stderr[:120]!r})")
        link = tmp / "toks.link"
        link.symlink_to(tokf)
        r = run(cli, [*base, "--tokens-file", str(link)], env, timeout=10)
        check(r.returncode == 0, f"a symlinked --tokens-file the user named is still read ({r.stderr!r})")

    print("strata_optmus_security_test: ALL PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
