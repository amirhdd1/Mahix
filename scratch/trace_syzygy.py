import os
import sys
import chess
import chess.syzygy
import inspect

print("File of chess.syzygy:", inspect.getfile(chess.syzygy))
b = chess.Board("8/8/3k4/8/P7/8/7Q/4K3 w - - 0 1")
try:
    tb = chess.syzygy.open_tablebase("data/syzygy")
    tb.probe_wdl(b)
except Exception as e:
    import traceback
    traceback.print_exc()
