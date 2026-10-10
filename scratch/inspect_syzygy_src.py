import chess
import chess.syzygy

b = chess.Board("8/8/3k4/8/P7/8/7Q/4K3 w - - 0 1")
print("Board pieces:", b.piece_map())
print("White pieces:", [p.symbol() for p in b.piece_map().values() if p.color == chess.WHITE])
print("Black pieces:", [p.symbol() for p in b.piece_map().values() if p.color == chess.BLACK])

# Let's inspect calc_key or how key is created
import inspect
lines = inspect.getsourcelines(chess.syzygy.Tablebase.probe_wdl_table)[0]
print("".join(lines[:30]))
