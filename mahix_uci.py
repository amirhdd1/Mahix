#!/usr/bin/env python3
"""
Mahix 1.0 (EvilTwin) — Universal Chess Interface Entry Point.
Compatible with Cutechess-cli, Arena, Banksia, Lichess, and standard UCI tools.
Usage:
  python mahix_uci.py
"""

import sys
import os

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
torch.set_num_threads(1)

from engine.uci.uci_engine import UCIEngine

if __name__ == "__main__":
    engine = UCIEngine()
    engine.loop()
