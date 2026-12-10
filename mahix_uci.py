#!/usr/bin/env python3
# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""
Mahix 2.0 (MNN7 Native) — Universal Chess Interface Entry Point.
Delegates directly to the standalone native C++ UCI binary (mahix_uci / mahix_uci.exe).
Pass --legacy-python to run the historical Python/ONNX engine.
"""

import os
import sys
import subprocess

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

def main():
    if "--legacy-python" not in sys.argv:
        exe_names = (
            ["mahix_uci.exe", "mahix_uci"]
            if sys.platform == "win32"
            else ["mahix_uci", "mahix_uci.exe"]
        )
        candidates = [
            os.path.join(PROJECT_ROOT, name)
            for name in exe_names
        ] + [
            os.path.join(PROJECT_ROOT, "native", name)
            for name in exe_names
        ]
        for cand in candidates:
            if os.path.isfile(cand):
                res = subprocess.run([cand] + sys.argv[1:])
                sys.exit(res.returncode)

    if PROJECT_ROOT not in sys.path:
        sys.path.insert(0, PROJECT_ROOT)
    import torch
    torch.set_num_threads(1)
    from engine.uci.uci_engine import UCIEngine
    engine = UCIEngine()
    engine.loop()

if __name__ == "__main__":
    main()
