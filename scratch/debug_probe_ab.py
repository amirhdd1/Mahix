import chess
import chess.syzygy

b = chess.Board("8/8/3k4/8/P7/8/7Q/4K3 w - - 0 1")
tb = chess.syzygy.open_tablebase("data/syzygy")

# Monkeypatch probe_wdl_table to print board when key is KQPv
orig = tb.probe_wdl_table
def debug_probe_wdl_table(board):
    key = chess.syzygy.calc_key(board)
    print(f"probe_wdl_table called with key='{key}', fen='{board.fen()}'")
    return orig(board)

tb.probe_wdl_table = debug_probe_wdl_table
try:
    tb.probe_wdl(b)
except Exception as e:
    print("Caught:", type(e), e)
