# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""
Classical Tapered Evaluator for EvilTwin (Mahix).
Combines material, piece-square tables (MG and EG), pawn structure,
bishop pair bonus, and mobility.
"""

import chess
from engine.evaluation.base import BaseEvaluator
from engine.board.representation import calculate_phase

# Opening/Middlegame (MG) Piece-Square Tables (White's perspective, index 0=A1, 63=H8)
# Tables flipped horizontally/vertically as needed.
PAWN_TABLE_MG = [
     0,  0,  0,  0,  0,  0,  0,  0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
     5,  5, 10, 25, 25, 10,  5,  5,
     0,  0,  0, 20, 20,  0,  0,  0,
     5, -5,-10,  0,  0,-10, -5,  5,
     5, 10, 10,-20,-20, 10, 10,  5,
     0,  0,  0,  0,  0,  0,  0,  0
]

PAWN_TABLE_EG = [
     0,  0,  0,  0,  0,  0,  0,  0,
    80, 80, 80, 80, 80, 80, 80, 80,
    50, 50, 50, 50, 50, 50, 50, 50,
    30, 30, 30, 30, 30, 30, 30, 30,
    20, 20, 20, 20, 20, 20, 20, 20,
    10, 10, 10, 10, 10, 10, 10, 10,
    10, 10, 10, 10, 10, 10, 10, 10,
     0,  0,  0,  0,  0,  0,  0,  0
]

KNIGHT_TABLE_MG = [
    -50,-40,-30,-30,-30,-30,-40,-50,
    -40,-20,  0,  0,  0,  0,-20,-40,
    -30,  0, 10, 15, 15, 10,  0,-30,
    -30,  5, 15, 20, 20, 15,  5,-30,
    -30,  0, 15, 20, 20, 15,  0,-30,
    -30,  5, 10, 15, 15, 10,  5,-30,
    -40,-20,  0,  5,  5,  0,-20,-40,
    -50,-40,-30,-30,-30,-30,-40,-50,
]

KNIGHT_TABLE_EG = [
    -20,-10,-10,-10,-10,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5,  5,  5,  5,  0,-10,
    -10,  0,  5, 10, 10,  5,  0,-10,
    -10,  0,  5, 10, 10,  5,  0,-10,
    -10,  0,  5,  5,  5,  5,  0,-10,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -20,-10,-10,-10,-10,-10,-10,-20,
]

BISHOP_TABLE_MG = [
    -20,-10,-10,-10,-10,-10,-10,-20,
    -10,  0,  5, 10, 10,  5,  0,-10,
    -10,  5,  5, 10, 10,  5,  5,-10,
    -10,  0, 10, 10, 10, 10,  0,-10,
    -10, 10, 10, 10, 10, 10, 10,-10,
    -10,  5,  0,  0,  0,  0,  5,-10,
    -10, 10,  5,  0,  0,  5, 10,-10,
    -20,-10,-40,-10,-10,-40,-10,-20,
]

BISHOP_TABLE_EG = [
    -10, -5, -5, -5, -5, -5, -5,-10,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  5,  5,  5,  5,  0, -5,
     -5,  0,  5, 10, 10,  5,  0, -5,
     -5,  0,  5, 10, 10,  5,  0, -5,
     -5,  0,  5,  5,  5,  5,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
    -10, -5, -5, -5, -5, -5, -5,-10,
]

ROOK_TABLE_MG = [
      0,  0,  0,  0,  0,  0,  0,  0,
      5, 10, 10, 10, 10, 10, 10,  5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
      0,  0,  0,  5,  5,  0,  0,  0
]

ROOK_TABLE_EG = [
      0,  0,  0,  0,  0,  0,  0,  0,
      5,  5,  5,  5,  5,  5,  5,  5,
      0,  0,  0,  0,  0,  0,  0,  0,
      0,  0,  0,  0,  0,  0,  0,  0,
      0,  0,  0,  0,  0,  0,  0,  0,
      0,  0,  0,  0,  0,  0,  0,  0,
      0,  0,  0,  0,  0,  0,  0,  0,
      0,  0,  0,  0,  0,  0,  0,  0
]

QUEEN_TABLE_MG = [
    -20,-10,-10, -5, -5,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5,  5,  5,  5,  0,-10,
     -5,  0,  5,  5,  5,  5,  0, -5,
      0,  0,  5,  5,  5,  5,  0, -5,
    -10,  5,  5,  5,  5,  5,  0,-10,
    -10,  0,  5,  0,  0,  0,  0,-10,
    -20,-10,-10, -5, -5,-10,-10,-20
]

QUEEN_TABLE_EG = [
    -10, -5, -5,  0,  0, -5, -5,-10,
     -5,  0,  5,  5,  5,  5,  0, -5,
     -5,  5, 10, 10, 10, 10,  5, -5,
      0,  5, 10, 15, 15, 10,  5,  0,
      0,  5, 10, 15, 15, 10,  5,  0,
     -5,  5, 10, 10, 10, 10,  5, -5,
     -5,  0,  5,  5,  5,  5,  0, -5,
    -10, -5, -5,  0,  0, -5, -5,-10
]

KING_TABLE_MG = [
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -20,-30,-30,-40,-40,-30,-30,-20,
    -10,-20,-20,-20,-20,-20,-20,-10,
     20, 20,  0,  0,  0,  0, 20, 20,
     20, 30, 10,  0,  0, 10, 30, 20
]

KING_TABLE_EG = [
    -50,-40,-30,-20,-20,-30,-40,-50,
    -30,-20,-10,  0,  0,-10,-20,-30,
    -30,-10, 20, 30, 30, 20,-10,-30,
    -30,-10, 30, 40, 40, 30,-10,-30,
    -30,-10, 30, 40, 40, 30,-10,-30,
    -30,-10, 20, 30, 30, 20,-10,-30,
    -30,-30,  0,  0,  0,  0,-30,-30,
    -50,-30,-30,-30,-30,-30,-30,-50
]

PST_MG = {
    chess.PAWN: PAWN_TABLE_MG,
    chess.KNIGHT: KNIGHT_TABLE_MG,
    chess.BISHOP: BISHOP_TABLE_MG,
    chess.ROOK: ROOK_TABLE_MG,
    chess.QUEEN: QUEEN_TABLE_MG,
    chess.KING: KING_TABLE_MG,
}

PST_EG = {
    chess.PAWN: PAWN_TABLE_EG,
    chess.KNIGHT: KNIGHT_TABLE_EG,
    chess.BISHOP: BISHOP_TABLE_EG,
    chess.ROOK: ROOK_TABLE_EG,
    chess.QUEEN: QUEEN_TABLE_EG,
    chess.KING: KING_TABLE_EG,
}

MATERIAL_MG = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}

MATERIAL_EG = {
    chess.PAWN: 120,
    chess.KNIGHT: 310,
    chess.BISHOP: 335,
    chess.ROOK: 520,
    chess.QUEEN: 930,
    chess.KING: 0,
}


class ClassicalEvaluator(BaseEvaluator):
    def evaluate(self, board: chess.Board) -> int:
        if board.is_checkmate():
            return -30000
        if board.is_stalemate() or board.is_insufficient_material() or board.can_claim_draw():
            return 0

        phase = calculate_phase(board)  # 1.0 (MG) to 0.0 (EG)
        mg_score = 0
        eg_score = 0

        # Material & PST
        for sq in chess.SQUARES:
            piece = board.piece_at(sq)
            if piece is not None:
                pt = piece.piece_type
                # For black, mirror the rank
                sq_idx = sq if piece.color == chess.WHITE else chess.square_mirror(sq)
                
                mg_val = MATERIAL_MG[pt] + PST_MG[pt][63 - sq_idx]
                eg_val = MATERIAL_EG[pt] + PST_EG[pt][63 - sq_idx]

                if piece.color == chess.WHITE:
                    mg_score += mg_val
                    eg_score += eg_val
                else:
                    mg_score -= mg_val
                    eg_score -= eg_val

        # Bishop pair bonus
        if len(board.pieces(chess.BISHOP, chess.WHITE)) >= 2:
            mg_score += 30
            eg_score += 45
        if len(board.pieces(chess.BISHOP, chess.BLACK)) >= 2:
            mg_score -= 30
            eg_score -= 45

        # Tapered blend
        white_eval = int(phase * mg_score + (1.0 - phase) * eg_score)

        return white_eval if board.turn == chess.WHITE else -white_eval
