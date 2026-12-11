# Contributing to Mahix

Thank you for your interest in contributing to **Mahix**! All contributions are governed by the **GNU General Public License v3.0 (GPL-3.0-only)** — see [LICENSE](LICENSE).

## Prerequisites

- **Python:** 3.10+ (tested on Python 3.11) with dependencies from `requirements.txt` (`pip install -r requirements.txt`)
- **C++20 Compiler:**
  - **x86_64:** `g++`/`clang++` with `-std=c++20` and `-march=x86-64-v3` (Linux GCC/Clang or Windows MSYS2 / bundled MinGW-w64 w64devkit)
  - **macOS Apple Silicon:** Xcode Command Line Tools (`xcode-select --install`); `python native/build_m18_native.py --no-pgo` auto-selects `--arch native`

## Building & Running Local Checks

```powershell
# Build both native/mahix_m18_core.{dll,so} and mahix_uci(.exe)
python native/build_m18_native.py --no-pgo   # fast dev build (omit --no-pgo for release PGO+LTO)

# Correctness & benchmark verification
.\mahix_uci.exe perft          # Windows
./mahix_uci perft              # Linux / macOS
.\mahix_uci.exe bench 11       # Windows
./mahix_uci bench 11           # Linux / macOS

# Python unit & integration tests
python -m unittest discover -s tests -v
```

## Search & Evaluation Changes (SPRT)

Any functional change to search pruning, time management, or NNUE weights should be validated with `fastchess` SPRT before merging:

```powershell
python scripts/run_sprt.py --dev mahix_uci.exe --base tools/fastchess/base_v4_certified.exe
```

## Licensing & Headers

- Mahix is licensed strictly under **GPL-3.0-only**. New `.py`, `.cpp`, `.h`, and `.js` source files should include a brief copyright header and `SPDX-License-Identifier: GPL-3.0-only`.
- Only submit original work or dependencies with GPL-3.0-compatible permissive licenses (e.g., MIT, BSD-2/3-Clause, Apache-2.0 — no AGPL or proprietary code/weights).
- Do not commit local configuration (`configs/local_infra.json`, `config.json`), large datasets (`*.jsonl`, `*.epd`), or compiled binaries/weights (`*.bin`, `*.exe`, `*.dll`, `*.so`).

## Other Ways to Support

You can also help fund future self-play datagen, GPU training, and SPRT validation runs — see [Support & Donations](README.md#support--donations).
