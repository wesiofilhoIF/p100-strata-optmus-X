#!/usr/bin/env python3
"""Deterministic offline E2E tests for strata-optmus CLI."""
from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def run(cli: str, args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run([cli, *args], env=env, text=True, capture_output=True, timeout=20)


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(f"FAIL: {msg}")


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: test_optmus_cli_e2e.py <strata-optmus-bin> [repo-root]", file=sys.stderr)
        return 2
    cli = sys.argv[1]
    repo_root = Path(sys.argv[2]) if len(sys.argv) >= 3 else Path.cwd()

    with tempfile.TemporaryDirectory(prefix="optmus-e2e-") as td:
        tmp = Path(td)
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(tmp / "home"),
            "XDG_CONFIG_HOME": str(tmp / "cfg"),
            "XDG_STATE_HOME": str(tmp / "state"),
            "XDG_CACHE_HOME": str(tmp / "cache"),
        }
        (tmp / "home").mkdir()

        # 1. Help & version
        r = run(cli, ["--help"], env)
        check(r.returncode == 0 and "strata-optmus-engine" in r.stdout and "20120" in r.stdout, "--help output")
        for sub in ("setup", "launch", "stop", "status", "doctor", "benchmark", "config", "logs", "version", "completion"):
            rs = run(cli, [sub, "--help"], env)
            check(rs.returncode == 0 and len(rs.stdout.strip()) > 20, f"{sub} --help ok")

        rv = run(cli, ["version", "--json"], env)
        check(rv.returncode == 0, "version --json rc 0")
        vdata = json.loads(rv.stdout)
        check(vdata["cli"] == "strata-optmus" and "backend" in vdata and "geometry" in vdata, "version JSON fields")

        # 2. Completions
        rb = run(cli, ["completion", "bash"], env)
        check(rb.returncode == 0 and "complete -F" in rb.stdout, "bash completion emitted")
        rf = run(cli, ["completion", "fish"], env)
        check(rf.returncode == 0 and "complete -c strata-optmus" in rf.stdout, "fish completion emitted")

        # 3. Doctor JSON (works without GPU)
        rd = run(cli, ["doctor", "--json"], env)
        check(rd.returncode == 0, f"doctor --json rc 0 (got {rd.returncode})")
        ddata = json.loads(rd.stdout)
        check("hardware" in ddata and "checks" in ddata and isinstance(ddata["checks"], list), "doctor JSON schema")

        # 4. Setup dry-run MUST NOT create config or dirs
        rsd = run(cli, ["setup", "--write-config", "--dry-run", "--json"], env)
        check(rsd.returncode == 0, "setup --dry-run rc 0")
        cfg_file = tmp / "cfg" / "strata-optmus" / "config.toml"
        check(not cfg_file.exists(), "setup --dry-run did not write config.toml")

        # 5. Setup write-config + config commands
        rsw = run(cli, ["setup", "--write-config", "--json"], env)
        check(rsw.returncode == 0 and cfg_file.exists(), "setup --write-config created config.toml")
        check(run(cli, ["config", "validate", "--json"], env).returncode == 0, "config validate ok")
        rset = run(cli, ["config", "set", "p100.kernel", "xmad"], env)
        check(rset.returncode == 0, "config set p100.kernel xmad")
        rget = run(cli, ["config", "get", "p100.kernel", "--json"], env)
        check(rget.returncode == 0 and json.loads(rget.stdout)["value"] == "xmad", "config get verified")
        rbad = run(cli, ["config", "set", "server.port", "99999"], env)
        check(rbad.returncode == 2, f"invalid port rejected with rc 2 (got {rbad.returncode})")
        run(cli, ["config", "unset", "p100.kernel"], env)
        check(json.loads(run(cli, ["config", "get", "p100.kernel", "--json"], env).stdout)["value"] == "default",
              "config unset resets to default")

        # 6. Missing engine binary -> exit code 3
        # The resolver also looks for a `strata` binary next to the CLI. A CUDA build tree has one, so run a copy of the CLI
        # from an empty directory: the scenario is "no engine anywhere", whatever tree the test is run from.
        isolated = tmp / "isolated-bin"
        isolated.mkdir()
        cli_alone = str(isolated / "strata-optmus")
        shutil.copy2(cli, cli_alone)
        rmiss = run(cli_alone, ["launch", "--mode", "engine", "--dry-run", "--", "--tokens", "1,2"], env)
        check(rmiss.returncode == 3, f"missing engine exits 3 (got {rmiss.returncode}: {rmiss.stderr})")

        # 7. Create deterministic stub engine executable
        stub = tmp / "fake-optmus-engine"
        stub.write_text(
            "#!/usr/bin/env python3\n"
            "import os, signal, sys, time\n"
            "print('stub started impl=' + os.environ.get('STRATA_IQ_SM60_IMPL', 'unset') + "
            "' gr=' + os.environ.get('STRATA_GR_Q8_SM60', 'unset'), flush=True)\n"
            "print('stub args=' + ' '.join(sys.argv[1:]), flush=True)\n"
            "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n"
            "while True:\n"
            "    time.sleep(0.1)\n",
            encoding="utf-8",
        )
        stub.chmod(stub.stat().st_mode | stat.S_IEXEC)

        # 8. launch --dry-run --json preserves P100 flags, caller env precedence, and extra args
        rl_dry = run(
            cli,
            [
                "launch", "--mode", "engine", "--engine-bin", str(stub),
                "--kernel", "hfma2", "--gr-q8", "--half2-prefill", "--dry-run", "--json",
                "--", "--tokens", "1,2,3", "--stats", "--max-new", "8",
            ],
            {**env, "STRATA_IQ_SM60_IMPL": "xmad", "STRATA_KEEP_ME": "yes"},
        )
        check(rl_dry.returncode == 0, f"launch dry-run rc 0 (stderr={rl_dry.stderr})")
        ldata = json.loads(rl_dry.stdout)
        check(ldata["env"]["STRATA_IQ_SM60_IMPL"] == "hfma2", "CLI --kernel hfma2 overrides caller env")
        check(ldata["env"]["STRATA_GR_Q8_SM60"] == "12", "STRATA_GR_Q8_SM60=12 set")
        check(ldata["env"]["STRATA_PF_H2_SM60"] == "1", "STRATA_PF_H2_SM60=1 set")
        check(ldata["env"]["STRATA_KEEP_ME"] == "yes", "caller STRATA_* preserved")
        check("--stats" in ldata["argv"] and "--max-new" in ldata["argv"], "extra engine args forwarded")

        # 9. Real managed process lifecycle: launch -> double-launch refused -> status -> logs -> stop --dry-run -> stop
        rl = run(
            cli,
            ["launch", "--mode", "engine", "--engine-bin", str(stub), "--kernel", "xmad", "--gr-q8", "--json", "--", "--serve"],
            env,
        )
        check(rl.returncode == 0, f"launch rc 0 (stderr={rl.stderr})")
        pid = json.loads(rl.stdout)["pid"]
        check(pid > 1, "launched valid pid")

        # Double launch refused with rc 4
        rl2 = run(cli, ["launch", "--mode", "engine", "--engine-bin", str(stub), "--json", "--", "--serve"], env)
        check(rl2.returncode == 4, f"double launch refused with rc 4 (got {rl2.returncode})")

        # Status verifies running
        rst = json.loads(run(cli, ["status", "--json"], env).stdout)
        check(rst["running"] is True and rst["pid"] == pid, "status reports verified running PID")

        # Logs capture stub output
        time.sleep(0.15)
        rlog = run(cli, ["logs", "--lines", "10"], env)
        check(rlog.returncode == 0 and "impl=xmad gr=12" in rlog.stdout, f"logs show stub env ({rlog.stdout!r})")

        # stop --dry-run leaves process alive
        rstd = run(cli, ["stop", "--dry-run", "--json"], env)
        check(rstd.returncode == 0, "stop --dry-run rc 0")
        os.kill(pid, 0)  # must still be alive!

        # stop terminates cleanly and removes state file
        rstop = run(cli, ["stop", "--timeout", "5", "--json"], env)
        check(rstop.returncode == 0 and json.loads(rstop.stdout)["stopped"] is True, "stop succeeded")
        state_file = tmp / "state" / "strata-optmus" / "instance.json"
        check(not state_file.exists(), "instance.json removed after stop")
        check(json.loads(run(cli, ["status", "--json"], env).stdout)["running"] is False, "status reports stopped")

        # 10. Safety check: stop MUST refuse to signal an unverified live PID (current test process)
        state_file.parent.mkdir(parents=True, exist_ok=True)
        fake_state = {
            "pid": os.getpid(),
            "starttime_ticks": "",
            "mode": "engine",
            "profile": "p100-conservative",
            "executable": "/nonexistent/fake-optmus-engine",
            "engine_bin": "/nonexistent/fake-optmus-engine",
            "host": "127.0.0.1",
            "port": 8096,
            "model_path": "",
            "kernel_mode": "default",
            "log_file": "",
            "runconfig_file": "",
            "started_at_iso": "2026-12-20T00:00:00Z",
            "signature": "totally-different-signature-xyz",
        }
        state_file.write_text(json.dumps(fake_state), encoding="utf-8")
        rref = run(cli, ["stop", "--json"], env)
        check(rref.returncode == 4 and json.loads(rref.stdout)["refused"] is True,
              f"stop refused unverified live PID (rc={rref.returncode}, out={rref.stdout})")

        # 11. Stale dead PID cleaned cleanly without error
        fake_state["pid"] = 999999
        state_file.write_text(json.dumps(fake_state), encoding="utf-8")
        rstale = run(cli, ["stop", "--json"], env)
        check(rstale.returncode == 0 and json.loads(rstale.stdout)["stale_cleaned"] is True, "stale PID cleaned")
        check(not state_file.exists(), "stale instance.json removed")

        # 12. Benchmark honesty check (no GPU fabricated)
        rb_dry = run(cli, ["benchmark", "--suite", "engine", "--kernel", "xmad", "--dry-run", "--json"], env)
        check(rb_dry.returncode == 0 and json.loads(rb_dry.stdout)["dry_run"] is True, "benchmark dry-run ok")
        if not ddata["hardware"]["gpu_available"]:
            fake_model = tmp / "fake-model.gguf"
            fake_model.write_bytes(b"GGUF")
            rb_nogpu = run(cli, ["benchmark", "--suite", "engine", "--model", str(fake_model), "--json"], env)
            check(rb_nogpu.returncode == 5 and json.loads(rb_nogpu.stdout)["status"] == "hardware_unavailable",
                  f"benchmark without GPU exits 5 (got {rb_nogpu.returncode})")

        # 13. Verify repo packaging files exist
        check((repo_root / "packaging" / "arch" / "PKGBUILD").exists(), "PKGBUILD exists")

    print("strata_optmus_e2e_test: ALL PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
