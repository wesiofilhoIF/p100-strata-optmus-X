#!/usr/bin/env python3
"""Offline process-lifecycle tests for the strata-optmus CLI (AUD-05). Fake subprocesses only: no GPU, no model.

Covers: stop/--force reach the whole managed tree (server -> engine child -> grandchild), a timed-out benchmark leaves
no orphan, a corrupted instance.json is neither overwritten nor trusted, an instance without a start time is not
signalled, an unrelated python process is never signalled, a leader killed from outside leaves orphans that `stop`
cleans up, and two concurrent launches cannot both win.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(f"FAIL: {msg}")


def run(cli, args, env, timeout=60):
    return subprocess.run([cli, *args], env=env, text=True, capture_output=True, timeout=timeout)


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:  # a zombie still answers kill(0); treat it as gone
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def wait_for(pred, secs=8.0):
    end = time.time() + secs
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.05)
    return False


def read_pids(f: Path) -> list[int]:
    return [int(x) for x in f.read_text().split()] if f.exists() else []


# server stub: spawns an "engine" child that itself spawns a grandchild; every level ignores SIGTERM when STUB_STUBBORN=1
SERVER = r'''
import os, signal, subprocess, sys, time
pidfile = os.environ["STUB_PIDFILE"]
stubborn = os.environ.get("STUB_STUBBORN") == "1"
child_code = (
    "import os,signal,subprocess,sys,time\n"
    "if %r: signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
    "g = subprocess.Popen([sys.executable, '-c', 'import signal,time\\nif %r: signal.signal(signal.SIGTERM, signal.SIG_IGN)\\nwhile True: time.sleep(0.1)'])\n"
    "open(%r, 'a').write(str(os.getpid()) + ' ' + str(g.pid) + ' ')\n"
    "while True: time.sleep(0.1)\n"
) % (stubborn, stubborn, pidfile)
c = subprocess.Popen([sys.executable, "-c", child_code])
open(pidfile, "a").write(str(os.getpid()) + " ")
if stubborn:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
else:
    signal.signal(signal.SIGTERM, lambda *_: os._exit(0))   # dies on TERM, leaves the (stubborn-less) child to the group signal
while True:
    time.sleep(0.1)
'''


def main() -> int:
    cli = sys.argv[1]
    with tempfile.TemporaryDirectory(prefix="optmus-proc-") as td:
        tmp = Path(td)
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(tmp / "home"),
            "XDG_CONFIG_HOME": str(tmp / "cfg"),
            "XDG_STATE_HOME": str(tmp / "state"),
            "XDG_CACHE_HOME": str(tmp / "cache"),
        }
        state_dir = tmp / "state" / "strata-optmus"
        statefile = state_dir / "instance.json"
        server = tmp / "server.py"
        server.write_text(SERVER, encoding="utf-8")
        engine = tmp / "engine"
        engine.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        engine.chmod(0o755)
        model = tmp / "m.gguf"
        model.write_bytes(b"GGUF")
        base = ["launch", "--mode", "server", "--server-script", str(server), "--engine-bin", str(engine),
                "--model", str(model), "--port", "18951", "--allow-root", "--json"]

        def launch(extra_env=None):
            pidfile = tmp / "pids.txt"
            if pidfile.exists():
                pidfile.unlink()
            e = {**env, "STUB_PIDFILE": str(pidfile), **(extra_env or {})}
            r = run(cli, base, e)
            return r, pidfile

        def tree_up(pidfile):  # server, child, grandchild
            return wait_for(lambda: len(read_pids(pidfile)) >= 3)

        # a bystander python process that must never be signalled
        bystander = subprocess.Popen([sys.executable, "-c", "import time\nwhile True: time.sleep(0.1)"])
        try:
            # 1. force-stop of a stubborn tree: every level is gone, state removed
            r, pf = launch({"STUB_STUBBORN": "1"})
            check(r.returncode == 0, f"launch rc 0 ({r.stderr})")
            check(tree_up(pf), "fake server, engine child and grandchild started")
            pids = read_pids(pf)
            st = json.loads(statefile.read_text())
            check(st.get("pgid") == st["pid"] and st["starttime_ticks"], f"state records pgid/starttime ({st})")
            r = run(cli, ["stop", "--timeout", "1", "--json"], env)
            check(r.returncode != 0 and all(alive(p) for p in pids), "stop without --force leaves a stubborn tree alive and fails")
            r = run(cli, ["stop", "--timeout", "1", "--force", "--json"], env)
            check(r.returncode == 0, f"stop --force rc 0 ({r.stdout} {r.stderr})")
            check(wait_for(lambda: not any(alive(p) for p in pids)), f"stop --force killed the whole tree {pids}")
            check(not statefile.exists(), "state removed after stop --force")
            check(alive(bystander.pid), "bystander python untouched")

            # 2. cooperative stop: SIGTERM to the group reaches the grandchild too
            r, pf = launch()
            check(r.returncode == 0 and tree_up(pf), "second launch")
            pids = read_pids(pf)
            r = run(cli, ["stop", "--timeout", "5", "--json"], env)
            check(r.returncode == 0, f"stop rc 0 ({r.stdout} {r.stderr})")
            check(wait_for(lambda: not any(alive(p) for p in pids)), "graceful stop took down server, child and grandchild")

            # 3. leader killed from outside: orphans remain; relaunch is refused, stop cleans them up
            r, pf = launch({"STUB_STUBBORN": "1"})
            check(r.returncode == 0 and tree_up(pf), "third launch")
            pids = read_pids(pf)
            os.kill(pids[0], signal.SIGKILL)
            check(wait_for(lambda: not alive(pids[0])), "leader killed externally")
            check(alive(pids[1]) and alive(pids[2]), "orphans survive the leader (the AUD-05 scenario)")
            r2, _ = launch()
            check(r2.returncode == 4 and "orphan" in (r2.stderr + r2.stdout).lower(), f"launch refuses while orphans live ({r2.returncode} {r2.stderr})")
            r = run(cli, ["stop", "--timeout", "1", "--force", "--json"], env)
            check(r.returncode == 0, f"stop cleans orphans ({r.stdout} {r.stderr})")
            check(wait_for(lambda: not any(alive(p) for p in pids[1:])), "orphans terminated")
            check(not statefile.exists(), "state removed after orphan cleanup")
            check(alive(bystander.pid), "bystander python untouched (orphan cleanup)")

            # 4. corrupted instance.json: not overwritten, not trusted, nothing signalled
            statefile.write_text("{ this is not json", encoding="utf-8")
            os.chmod(statefile, 0o600)
            r = run(cli, ["stop", "--json"], env)
            check(r.returncode == 4 and statefile.read_text() == "{ this is not json", f"stop on corrupt state: rc 4, file kept ({r.returncode})")
            r, _ = launch()
            check(r.returncode == 4 and statefile.read_text() == "{ this is not json", f"launch on corrupt state: rc 4, file kept ({r.returncode} {r.stderr})")
            statefile.unlink()

            # 5. state without starttime pointing at a live python process: refused, bystander survives
            for sig in ("python3", str(server)):
                statefile.write_text(json.dumps({"pid": bystander.pid, "pgid": 0, "starttime_ticks": "", "mode": "server",
                                                 "executable": "python3", "engine_bin": "", "signature": sig}), encoding="utf-8")
                os.chmod(statefile, 0o600)
                r = run(cli, ["stop", "--force", "--json"], env)
                check(r.returncode == 4 and alive(bystander.pid), f"missing starttime ({sig}): refused, bystander alive (rc {r.returncode})")
            # 5b. with a correct starttime but a generic signature the cmdline still does not match
            real_start = Path(f"/proc/{bystander.pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
            statefile.write_text(json.dumps({"pid": bystander.pid, "pgid": 0, "starttime_ticks": real_start, "mode": "server",
                                             "executable": "python3", "engine_bin": "", "signature": "python3"}), encoding="utf-8")
            r = run(cli, ["stop", "--force", "--json"], env)
            check(r.returncode == 4 and alive(bystander.pid), "generic 'python3' signature is not an identity")
            statefile.unlink()

            # 6. a foreign group must never be signalled: state claims pgid == pid of the bystander, which is NOT a session
            #    leader created by us (setsid) -> owns_group() is false, and identity fails anyway
            statefile.write_text(json.dumps({"pid": bystander.pid, "pgid": bystander.pid, "starttime_ticks": real_start,
                                             "mode": "server", "executable": "python3", "engine_bin": "", "signature": "nope.py"}), encoding="utf-8")
            r = run(cli, ["stop", "--force", "--json"], env)
            check(r.returncode == 4 and alive(bystander.pid), "forged state cannot make stop signal a foreign process/group")
            statefile.unlink()

            # 7. concurrent launches: exactly one wins
            pidfile = tmp / "pids2.txt"
            e = {**env, "STUB_PIDFILE": str(pidfile)}
            procs = [subprocess.Popen([cli, *base], env=e, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for _ in range(4)]
            rcs = []
            for p in procs:
                p.communicate(timeout=60)
                rcs.append(p.returncode)
            check(rcs.count(0) == 1, f"exactly one concurrent launch succeeds (rcs={rcs})")
            check(all(rc in (0, 4) for rc in rcs), f"the losers fail with the process-state exit code (rcs={rcs})")
            tree_up(pidfile)
            pids = read_pids(pidfile)
            r = run(cli, ["stop", "--timeout", "5", "--force", "--json"], env)
            check(r.returncode == 0, "stop after the concurrent launches")
            check(wait_for(lambda: not any(alive(p) for p in pids)), "the winner's tree is gone")

            # 7b. NEW-06: instance.json as a symlink (valid or dangling) is refused, never followed, never signalled
            statefile.unlink(missing_ok=True)
            ext = tmp / "external_state.json"
            ext.write_text(json.dumps({"pid": 9999999, "starttime_ticks": "1", "pgid": 9999999}), encoding="utf-8")
            for target, label in ((ext, "valid"), (tmp / "nope.json", "dangling")):
                statefile.unlink(missing_ok=True)
                statefile.symlink_to(target)
                r = run(cli, ["status", "--json"], env)
                check("symbolic link" in (r.stdout + r.stderr) and "\"state\":\"stale\"" not in r.stdout, f"status refuses a {label} symlink ({r.stdout} {r.stderr})")
                r = run(cli, ["stop", "--json"], env)
                check(r.returncode == 4 and statefile.is_symlink(), f"stop refuses a {label} symlink, link kept ({r.returncode} {r.stderr})")
                r = run(cli, base, {**env, "STUB_PIDFILE": str(tmp / "p.txt")})
                check(r.returncode == 4 and statefile.is_symlink(), f"launch refuses a {label} symlink ({r.returncode} {r.stderr})")
            statefile.unlink(missing_ok=True)

            # 7c. NEW-08: stop --dry-run reports the same refusal as the real run when the group has foreign members
            #     (covered by 6); a leader-less state with an empty group is cleaned in both modes
            statefile.write_text(json.dumps({"pid": 9999999, "starttime_ticks": "1", "pgid": 0}), encoding="utf-8")
            statefile.chmod(0o600)
            r = run(cli, ["stop", "--dry-run", "--json"], env)
            check(r.returncode == 0 and statefile.exists(), f"dry-run keeps the stale state ({r.returncode} {r.stderr})")
            r = run(cli, ["stop", "--json"], env)
            check(r.returncode == 0 and not statefile.exists(), f"real stop cleans the stale state ({r.returncode} {r.stderr})")

            # 8. benchmark timeout leaves no orphan: the engine stub forks a grandchild and hangs
            gpid = tmp / "grandchild.pid"
            hang = tmp / "hang.sh"
            hang.write_text(f"#!/bin/sh\nsleep 300 &\necho $! > {gpid}\nwait\n", encoding="utf-8")
            hang.chmod(0o755)
            r = run(cli, ["benchmark", "--engine-bin", str(hang), "--model", str(model), "--allow-no-gpu", "--tokens", "1,2,3",
                          "--timeout", "1", "--json"], env)
            check(r.returncode == 1, f"benchmark timeout rc 1 ({r.returncode} {r.stderr})")
            check(wait_for(gpid.exists), "grandchild started")
            gp = int(gpid.read_text())
            check(wait_for(lambda: not alive(gp)), "timed-out benchmark left no orphaned grandchild")
        finally:
            bystander.kill()
            bystander.wait()
    print("strata_optmus_process_test: ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
