#!/usr/bin/env python3
"""Static and tool-assisted validation of Arch Linux PKGBUILD and shell completions."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(f"FAIL: {msg}")


def main() -> int:
    repo = Path(sys.argv[1]) if len(sys.argv) >= 2 else Path.cwd()
    pkgbuild = repo / "packaging" / "arch" / "PKGBUILD"
    bash_comp = repo / "packaging" / "completions" / "strata-optmus.bash"
    fish_comp = repo / "packaging" / "completions" / "strata-optmus.fish"
    wrapper = repo / "packaging" / "bin" / "strata-optmus-engine.in"

    for f in (pkgbuild, bash_comp, fish_comp, wrapper):
        check(f.exists(), f"missing file: {f}")

    text = pkgbuild.read_text(encoding="utf-8")
    check("pkgname=strata-optmus-git" in text, "pkgname=strata-optmus-git present")
    check("license=('MIT')" in text, "license MIT present")
    check("sudo " not in text, "PKGBUILD must not use sudo")
    check("curl " not in text and "wget " not in text, "PKGBUILD must not download remote scripts")
    check("-DSTRATA_GEOMETRY=" in text, "PKGBUILD configures geometry")
    check("-DSTRATA_EXPERIMENTAL_SM60=ON" in text, "PKGBUILD supports sm_60")
    check('DESTDIR="${pkgdir}" cmake --install' in text, "PKGBUILD installs cleanly into pkgdir")
    check("/usr/bin/strata\"" not in text and "RENAME strata\n" not in text, "PKGBUILD must not overwrite /usr/bin/strata")

    # Syntax checks
    r_pb = subprocess.run(["bash", "-n", str(pkgbuild)], text=True, capture_output=True)
    check(r_pb.returncode == 0, f"bash -n PKGBUILD failed: {r_pb.stderr}")

    r_bc = subprocess.run(["bash", "-n", str(bash_comp)], text=True, capture_output=True)
    check(r_bc.returncode == 0, f"bash -n bash completion failed: {r_bc.stderr}")

    r_wr = subprocess.run(["bash", "-n", str(wrapper)], text=True, capture_output=True)
    check(r_wr.returncode == 0, f"bash -n wrapper failed: {r_wr.stderr}")

    if shutil.which("fish"):
        r_fc = subprocess.run(["fish", "-n", str(fish_comp)], text=True, capture_output=True)
        check(r_fc.returncode == 0, f"fish -n fish completion failed: {r_fc.stderr}")

    if shutil.which("namcap"):
        r_nc = subprocess.run(["namcap", str(pkgbuild)], text=True, capture_output=True)
        combined = (r_nc.stdout or "") + (r_nc.stderr or "")
        err_lines = [ln for ln in combined.splitlines() if " E: " in ln or ln.startswith("E:")]
        check(not err_lines, f"namcap reported PKGBUILD errors:\n" + "\n".join(err_lines))
        print(f"namcap PKGBUILD output:\n{combined.strip()}")

    print("strata_optmus_pkgbuild_test: ALL PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
