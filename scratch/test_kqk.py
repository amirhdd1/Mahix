import chess

fen = "8/8/8/8/8/5K2/4Q3/7k w - - 0 1"
board = chess.Board(fen)

def kqk_eval(board):
    # Winning side is White
    wk = board.king(chess.WHITE)
    bk = board.king(chess.BLACK)
    
    # Distance between kings
    dist = max(abs(chess.square_file(wk) - chess.square_file(bk)), abs(chess.square_rank(wk) - chess.square_rank(bk)))
    
    # Distance of losing king to center (0 to 3)
    bk_file = chess.square_file(bk)
    bk_rank = chess.square_rank(bk)
    dist_center = max(abs(bk_file - 3.5), abs(bk_rank - 3.5))
    
    return 10000 + int(dist_center * 50) - (dist * 20)

print("KQK gradient test:")
moves = list(board.legal_moves)
for m in moves:
    board.push(m)
    ev = kqk_eval(board)
    print(f"Move: {m.uci()} -> Eval: {ev}")
    board.pop()
