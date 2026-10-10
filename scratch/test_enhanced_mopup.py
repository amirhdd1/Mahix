import os
import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import chess
from engine.uci.uci_engine import UCIEngine

eng = UCIEngine()
eng._init_evaluator()

def new_heuristic(board: chess.Board):
    pieces = board.piece_map()
    if len(pieces) > 8:
        return None

    white_pieces = [p for p in pieces.values() if p.color == chess.WHITE]
    black_pieces = [p for p in pieces.values() if p.color == chess.BLACK]

    if len(black_pieces) == 1 and black_pieces[0].piece_type == chess.KING:
        wk = board.king(chess.WHITE)
        bk = board.king(chess.BLACK)
        if wk is None or bk is None: return None
        w_types = [p.piece_type for p in white_pieces if p.piece_type != chess.KING]
        has_queen = chess.QUEEN in w_types
        has_rook = chess.ROOK in w_types
        has_bishops = w_types.count(chess.BISHOP) >= 2 or (chess.BISHOP in w_types and chess.KNIGHT in w_types)
        pawns = [sq for sq, p in pieces.items() if p.color == chess.WHITE and p.piece_type == chess.PAWN]

        if has_queen or has_rook or has_bishops or len(pawns) >= 1:
            bk_f, bk_r = chess.square_file(bk), chess.square_rank(bk)
            dist_center = max(abs(bk_f - 3.5), abs(bk_r - 3.5))
            wk_f, wk_r = chess.square_file(wk), chess.square_rank(wk)
            dist_kings = max(abs(wk_f - bk_f), abs(wk_r - bk_r))
            pawn_bonus = sum(chess.square_rank(sq) * 60 for sq in pawns)
            score = 15000 + (3000 if has_queen else 0) + (1500 if has_rook else 0) + int(dist_center * 100) + (7 - dist_kings) * 40 + pawn_bonus
            return score if board.turn == chess.WHITE else -score

    if len(white_pieces) == 1 and white_pieces[0].piece_type == chess.KING:
        wk = board.king(chess.WHITE)
        bk = board.king(chess.BLACK)
        if wk is None or bk is None: return None
        b_types = [p.piece_type for p in black_pieces if p.piece_type != chess.KING]
        has_queen = chess.QUEEN in b_types
        has_rook = chess.ROOK in b_types
        has_bishops = b_types.count(chess.BISHOP) >= 2 or (chess.BISHOP in b_types and chess.KNIGHT in b_types)
        pawns = [sq for sq, p in pieces.items() if p.color == chess.BLACK and p.piece_type == chess.PAWN]

        if has_queen or has_rook or has_bishops or len(pawns) >= 1:
            wk_f, wk_r = chess.square_file(wk), chess.square_rank(wk)
            dist_center = max(abs(wk_f - 3.5), abs(wk_r - 3.5))
            bk_f, bk_r = chess.square_file(bk), chess.square_rank(bk)
            dist_kings = max(abs(wk_f - bk_f), abs(wk_r - bk_r))
            pawn_bonus = sum((7 - chess.square_rank(sq)) * 60 for sq in pawns)
            score = 15000 + (3000 if has_queen else 0) + (1500 if has_rook else 0) + int(dist_center * 100) + (7 - dist_kings) * 40 + pawn_bonus
            return -score if board.turn == chess.WHITE else score

    return None

# Patch tablebase manager
eng.tablebase_manager.evaluate_endgame_heuristic = new_heuristic

b = chess.Board("7K/Q7/3k1P2/P7/8/8/8/8 w - - 0 1")
print("Searching position with enhanced mop-up heuristic:")

for ply in range(30):
    if b.is_game_over():
        print(f"Game over at ply {ply}: result={b.result()} ({b.outcome().termination})")
        break
    res = eng.search_engine.search(b, time_limit=0.100)
    if res.best_move is None:
        print("No move returned!")
        break
    b.push(res.best_move)
    print(f"Ply {ply+1:02d}: {res.best_move.uci()} (score={res.score}, depth={res.depth}) -> FEN: {b.fen()}")

print(f"Final status: is_game_over={b.is_game_over()}, result={b.result()}")
