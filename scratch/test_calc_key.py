import chess
import chess.syzygy

b = chess.Board("8/8/3k4/8/P7/8/7Q/4K3 w - - 0 1")
print("calc_key:", chess.syzygy.calc_key(b))
b2 = chess.Board("8/8/8/8/8/5K2/4Q3/7k w - - 0 1")
print("calc_key b2:", chess.syzygy.calc_key(b2))
b3 = chess.Board("8/3k4/8/8/4P3/6PK/8/8 w - - 0 1")
print("calc_key b3:", chess.syzygy.calc_key(b3))
