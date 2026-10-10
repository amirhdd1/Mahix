import os
import sys
import chess
import chess.syzygy

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEST_DIR = os.path.join(PROJECT_ROOT, "data", "syzygy")

tb = chess.syzygy.open_tablebase(DEST_DIR)
print("Keys in tb.wdl:", sorted(list(tb.wdl.keys())))
