# p100-strata-optmus-X

[![Português (BR)](https://img.shields.io/badge/lang-Portugu%C3%AAs--BR-green)](README.pt-BR.md)

An opt-in **Tesla P100 (`sm_60`)** fork of [Strata](https://github.com/Niko1221/Strata) (based on `v0.2.35`), bringing together community Pascal optimizations into a single clean, switch-gated codebase.

> **Status: the `v0.2.41` branch is validated on real Tesla P100 hardware (2026-12-29); this `main` branch (`v0.2.35`) is not.**

**Documentation by topic:**

[![Status](https://img.shields.io/badge/Status-test_bed-blue)](docs/P100_STATUS.md) [![New benchmark](https://img.shields.io/badge/New_benchmark-2027--01--01-orange)](docs/official-vs-fork-2027-01-01/REPORT.md) [![Previous comparison](https://img.shields.io/badge/Previous_comparison-official_vs_fork-green)](docs/official-vs-fork/P100_OFFICIAL_VS_FORK.md) [![Summary](https://img.shields.io/badge/Summary-official_vs_fork-green)](docs/OFFICIAL_VS_FORK_SUMMARY.md) [![About](https://img.shields.io/badge/About-project-lightgrey)](docs/ABOUT.md) [![Results](https://img.shields.io/badge/Latest_results-P100-blue)](docs/P100_RESULTS.md) [![Features](https://img.shields.io/badge/Features-Pascal-blue)](docs/FEATURES.md) [![Building](https://img.shields.io/badge/Building-sm__60-blue)](docs/BUILDING.md) [![CLI](https://img.shields.io/badge/Native_CLI-strata--optmus-blue)](docs/CLI_NATIVE.md) [![Roadmap](https://img.shields.io/badge/Roadmap-lightgrey)](docs/ROADMAP.md) [![Credits](https://img.shields.io/badge/Credits-and_licenses-lightgrey)](#credits--licenses)

---

## Credits & Licenses

This repository builds on MIT-licensed open-source work:

- **[Niko1221/Strata](https://github.com/Niko1221/Strata)** — upstream inference engine (MIT)
- **[zzzprojectpage/P100-Strata-Special-Kernels](https://github.com/zzzprojectpage/P100-Strata-Special-Kernels)** — Pascal `sm_60` kernels, NVFP4, and NemoChonk P100 code (MIT on `main` through `eb3d2e474`; `p100-optmus-0241-special-mitnc` also includes MITNC-1.0 code from `511a175` — see `notices/P100-STRATA-SPECIAL-KERNELS.txt`)
- **[qr0n/p100-strata](https://github.com/qr0n/p100-strata)** — `HFMA2` gate/up backend for P100 (MIT — see `notices/QR0N-P100-STRATA.txt`)
- **Project-Neo** — additional `sm_60` prefill, Q8, HC, and MTP optimizations

> License note: this `main` branch (`v0.2.35`) carries only the MIT ports (through `eb3d2e474`). Branch `p100-optmus-0241-special-mitnc`, which produced these results, also includes MIT + NO CLAUDE (`MITNC-1.0`) code (from `511a175`), which is not OSI open source; see that branch's `notices/P100-STRATA-SPECIAL-KERNELS.txt`.

All original copyright and license notices are preserved.

> Note: This is an independent fork and is not affiliated with or endorsed by upstream Strata.
