# p100-strata-optmus-X

[![Português (BR)](https://img.shields.io/badge/lang-Portugu%C3%AAs--BR-green)](README.pt-BR.md)

A **Tesla P100 (`sm_60`)** fork of [Strata](https://github.com/Niko1221/Strata) (rebased onto `v0.2.41` / engine `0.1.93`), bringing together community Pascal optimizations with out-of-the-box GP100 defaults and full switch-gated fallback.

> **Status: validated on real Tesla P100 PCIe 16 GB hardware (2026-12-29).**

The previous state of `main` (Strata v0.2.35, MIT-licensed code only) is preserved on the branch [`p100-optmus-0235-mit`](https://github.com/wesiofilhoIF/p100-strata-optmus-X/tree/p100-optmus-0235-mit).

**Documentation by topic:**

[![Status](https://img.shields.io/badge/Status-test_bed-blue)](docs/P100_STATUS.md) [![New benchmark](https://img.shields.io/badge/New_benchmark-2027--01--01-orange)](docs/official-vs-fork-2027-01-01/REPORT.md) [![Previous comparison](https://img.shields.io/badge/Previous_comparison-official_vs_fork-green)](docs/official-vs-fork/P100_OFFICIAL_VS_FORK.md) [![Summary](https://img.shields.io/badge/Summary-official_vs_fork-green)](docs/OFFICIAL_VS_FORK_SUMMARY.md) [![About](https://img.shields.io/badge/About-project-lightgrey)](docs/ABOUT.md) [![Results](https://img.shields.io/badge/Measured_results-P100-blue)](docs/P100_RESULTS.md) [![Features](https://img.shields.io/badge/Features-Pascal-blue)](docs/FEATURES.md) [![Building](https://img.shields.io/badge/Building-sm__60-blue)](docs/BUILDING.md) [![CLI](https://img.shields.io/badge/Native_CLI-strata--optmus-blue)](docs/CLI_NATIVE.md) [![Roadmap](https://img.shields.io/badge/Roadmap-lightgrey)](docs/ROADMAP.md) [![Credits](https://img.shields.io/badge/Credits-and_licenses-lightgrey)](#credits--licenses)

---

## Credits & Licenses

Upstream [Strata](https://github.com/Niko1221/Strata) and [qr0n/p100-strata](https://github.com/qr0n/p100-strata) are open-source software under the MIT License. Material ported from [zzzprojectpage/P100-Strata-Special-Kernels](https://github.com/zzzprojectpage/P100-Strata-Special-Kernels) is not uniformly under one license: portions taken through upstream commit `eb3d2e474` (before `86d5528`) remain under the MIT License, while portions taken from commit `511a175` onward (after the upstream license change at `86d5528`) follow the MIT + NO CLAUDE License (MITNC-1.0). MITNC-1.0 is not classified as open-source under the Open Source Initiative definition. Both license texts are preserved in `notices/P100-STRATA-SPECIAL-KERNELS.txt`.

- **[Niko1221/Strata](https://github.com/Niko1221/Strata)** — upstream inference engine (MIT)
- **[zzzprojectpage/P100-Strata-Special-Kernels](https://github.com/zzzprojectpage/P100-Strata-Special-Kernels)** — Pascal `sm_60` kernels, NVFP4, and NemoChonk P100 code (MIT for `eb3d2e474` ports; MITNC-1.0 for ports from `511a175` / `86d5528` onward — see `notices/P100-STRATA-SPECIAL-KERNELS.txt`)
- **[qr0n/p100-strata](https://github.com/qr0n/p100-strata)** — `HFMA2` gate/up backend for P100 (MIT — see `notices/QR0N-P100-STRATA.txt`)
- **Project-Neo** — additional `sm_60` prefill, Q8, HC, and MTP optimizations

All original copyright and license notices are preserved.

> Note: This is an independent fork and is not affiliated with or endorsed by upstream Strata.
