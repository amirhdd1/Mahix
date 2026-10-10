import os
import sys
import chess
import chess.syzygy

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEST_DIR = os.path.join(PROJECT_ROOT, "data", "syzygy")

tb = chess.syzygy.open_tablebase(DEST_DIR)
b = chess.Board("8/8/3k4/8/P7/8/7Q/4K3 w - - 0 1")

print("Board pieces:", {chess.square_name(sq): p.symbol() for sq, p in b.piece_map().items()})
try:
    wdl = tb.probe_wdl(b)
    print("Direct chess.syzygy wdl:", wdl)
except Exception as e:
    print("Direct chess.syzygy error:", type(e), e)
