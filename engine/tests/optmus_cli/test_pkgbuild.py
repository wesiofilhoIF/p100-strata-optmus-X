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

    # AUD-03: distributable builds must not be -march=native; gcc14 is a build requirement; srcinfo matches
    check('STRATA_OPTMUS_PORTABLE:-on' in text and "-DSTRATA_PORTABLE=ON" in text, "PKGBUILD builds portable CPU code by default")
    check("'gcc14'" in text.split("optdepends=(")[0], "gcc14 is a makedepend, not only an optdepend")
    check("gcc14:" not in text.split("optdepends=(")[1].split(")")[0], "gcc14 is not listed as optional")
    srcinfo = (pkgbuild.parent / ".SRCINFO").read_text(encoding="utf-8")
    check("makedepends = gcc14" in srcinfo and "optdepends = gcc14" not in srcinfo, ".SRCINFO matches the gcc14 change")
    check(srcinfo.count("depends = nvidia-utils") == 1 and "\n\tdepends = nvidia-utils" not in srcinfo, "nvidia-utils stays optional in .SRCINFO")
    check("libcuda.so.1" in wrapper.read_text(encoding="utf-8") and "exit 3" in wrapper.read_text(encoding="utf-8"), "wrapper reports missing CUDA/driver libraries")
    if shutil.which("makepkg"):
        r_si = subprocess.run(["makepkg", "--printsrcinfo", "-p", str(pkgbuild.resolve())], text=True, capture_output=True, cwd=str(pkgbuild.parent))
        check(r_si.returncode == 0 and r_si.stdout == srcinfo, ".SRCINFO is in sync with the PKGBUILD (makepkg --printsrcinfo)")

    # AUD-10: every notice in notices/ and the bundled zstd licence must be installed
    cm = (repo / "engine" / "cmake" / "strata_optmus.cmake").read_text(encoding="utf-8")
    for n in sorted((repo / "notices").glob("*.txt")):
        check(f"notices/{n.name}" in cm, f"cmake installs notices/{n.name}")
    check("third_party/zstd-dec/LICENSE" in cm and "ZSTD-DEC-BSD-3-CLAUSE.txt" in cm, "cmake installs the zstd-dec licence")
    check((repo / "engine" / "third_party" / "zstd-dec" / "LICENSE").is_file(), "zstd-dec LICENSE exists")
    check("third_party/strata-ggml/LICENSE" in cm and "GGML-MIT.txt" in cm, "cmake installs the vendored ggml licence (NEW-09/AUD-10)")
    check((repo / "engine" / "third_party" / "strata-ggml" / "LICENSE").is_file(), "strata-ggml LICENSE exists")

    # Syntax checks
    r_pb = subprocess.run(["bash", "-n", str(pkgbuild)], text=True, capture_output=True)
    check(r_pb.returncode == 0, f"bash -n PKGBUILD failed: {r_pb.stderr}")

    r_bc = subprocess.run(["bash", "-n", str(bash_comp)], text=True, capture_output=True)
    check(r_bc.returncode == 0, f"bash -n bash completion failed: {r_bc.stderr}")

    r_wr = subprocess.run(["bash", "-n", str(wrapper)], text=True, capture_output=True)
    check(r_wr.returncode == 0, f"bash -n wrapper failed: {r_wr.stderr}")

    # NEW-09: the wrapper never puts CUDA directories ahead of the user's own LD_LIBRARY_PATH; ldd runs with LC_ALL=C
    check("LC_ALL=C ldd" in wrapper.read_text(encoding="utf-8"), "wrapper runs ldd with LC_ALL=C")
    import os
    import tempfile
    with tempfile.TemporaryDirectory(prefix="optmus-wrap-") as td:
        t = Path(td)
        cuda = t / "cfgcuda"
        cuda.mkdir()
        eng = t / "eng.sh"
        eng.write_text('#!/bin/sh\necho "$LD_LIBRARY_PATH"\n', encoding="utf-8")
        eng.chmod(0o755)
        rendered = t / "wrapper.sh"
        rendered.write_text(wrapper.read_text(encoding="utf-8").replace("@STRATA_OPTMUS_CUDA_LIBDIR@", str(cuda))
                            .replace("@CMAKE_INSTALL_FULL_LIBDIR@", str(t)), encoding="utf-8")
        rendered.chmod(0o755)
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "STRATA_OPTMUS_ENGINE_BIN": str(eng), "LD_LIBRARY_PATH": "/user/own/lib"}
        r = subprocess.run(["bash", str(rendered)], text=True, capture_output=True, env=env)
        parts = r.stdout.strip().split(":")
        check(r.returncode == 0 and parts[0] == "/user/own/lib" and str(cuda) in parts and parts.index(str(cuda)) > 0,
              f"user LD_LIBRARY_PATH stays first, configured CUDA dir appended ({r.stdout!r} {r.stderr!r})")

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
