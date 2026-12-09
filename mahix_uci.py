#!/usr/bin/env python3
# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""
Mahix 2.0 (MNN7 Native) — Universal Chess Interface Entry Point.
Delegates directly to the standalone native C++ UCI binary (mahix_uci.exe).
Pass --legacy-python to run the historical Python/ONNX engine.
"""

import os
import sys
import subprocess

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

def main():
    if "--legacy-python" not in sys.argv:
        for cand in [
            os.path.join(PROJECT_ROOT, "mahix_uci.exe"),
            os.path.join(PROJECT_ROOT, "native", "mahix_uci.exe"),
        ]:
            if os.path.exists(cand):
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
