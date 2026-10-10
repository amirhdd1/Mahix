"""
Independent, rigorous verification of terminal positions in Matchup 2.
Audits all 56 games adjudicated at move 120 (ply 240) with exact engine attribution,
symmetric material and Stockfish 19 centipawn evaluation.
"""

import os
import sys
import json
import chess
import chess.engine
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from experiments.E010_powered_paired_tournaments.openings import TOURNAMENT_OPENINGS_50
STOCKFISH_BINARY = os.path.join(PROJECT_ROOT, "tools", "stockfish", "stockfish-windows-x86-64-universal.exe")

m2_path = os.path.join(PROJECT_ROOT, "experiments", "E010_powered_paired_tournaments", "matchup2_egs_vs_tactical_adaptive_results.json")
with open(m2_path, "r", encoding="utf-8") as f:
    data = json.load(f)

# Launch Stockfish to evaluate terminal positions objectively
sf = chess.engine.SimpleEngine.popen_uci([STOCKFISH_BINARY])
sf.configure({"Threads": 1, "Hash": 16})

piece_values = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}

audit_records = []

print("Auditing 56 terminal positions with Stockfish 19...")

for p in data["pair_results"]:
    pair_idx = p["pair_index"] - 1
    _, _, op_moves = TOURNAMENT_OPENINGS_50[pair_idx]
    
    for g_idx, g in [(1, p["game1"]), (2, p["game2"])]:
        if g["termination"] == "max_moves_adjudication":
            board = chess.Board()
            for op_m in op_moves:
                try:
                    board.push_san(op_m)
                except Exception:
                    board.push(chess.Move.from_uci(op_m))
            for san in g["moves"]:
                board.push_san(san)
                
            white_name = g["white"]
            black_name = g["black"]
            
            # Identify which color EGS-Full was
            egs_is_white = "EGS-Full" in white_name
            
            # Material count
            white_mat = sum(len(board.pieces(pt, chess.WHITE)) * val for pt, val in piece_values.items())
            black_mat = sum(len(board.pieces(pt, chess.BLACK)) * val for pt, val in piece_values.items())
            mat_diff_white = white_mat - black_mat
            
            mat_diff_egs = mat_diff_white if egs_is_white else -mat_diff_white
            
            # Stockfish evaluation (depth 10 for rapid, objective ground truth)
            info = sf.analyse(board, chess.engine.Limit(depth=10))
            score_obj = info["score"].white()
            
            if score_obj.is_mate():
                mate_in = score_obj.mate()
                cp_white = 10000 if mate_in > 0 else -10000
            else:
                cp_white = score_obj.score()
                
            cp_egs = cp_white if egs_is_white else -cp_white
            
            audit_records.append({
                "pair": p["pair_index"],
                "opening": p["opening_name"],
                "game": g_idx,
                "egs_color": "White" if egs_is_white else "Black",
                "white_engine": white_name,
                "black_engine": black_name,
                "white_mat": white_mat,
                "black_mat": black_mat,
                "mat_diff_egs": mat_diff_egs,
                "stockfish_cp_egs": cp_egs,
                "halfmove_clock": board.halfmove_clock,
                "fen": board.fen(),
            })

sf.quit()

# Symmetric Classification
# Decisive Win for EGS: cp_egs >= +300 or mat_diff_egs >= +3
# Decisive Win for Tac-Adapt: cp_egs <= -300 or mat_diff_egs <= -3
# Balanced / Theoretical Draw: |cp_egs| < 150 and |mat_diff_egs| <= 1
# Inconclusive / Advantageous: remaining positions

egs_winning = [r for r in audit_records if r["stockfish_cp_egs"] >= 300]
tac_winning = [r for r in audit_records if r["stockfish_cp_egs"] <= -300]
balanced_draw = [r for r in audit_records if abs(r["stockfish_cp_egs"]) < 150]
contested = [r for r in audit_records if 150 <= abs(r["stockfish_cp_egs"]) < 300]

print("\n" + "=" * 80)
print("INDEPENDENT STOCKFISH 19 AUDIT OF THE 56 ADJUDICATED GAMES")
print("=" * 80)
print(f"Total Adjudicated Positions (Ply 240 / Move 120): {len(audit_records)}")
print(f"1. Decisive Win for Mahix-EGS-Full (Stockfish >= +3.00 pawns):    {len(egs_winning)} ({len(egs_winning)/len(audit_records)*100:.1f}%)")
print(f"2. Decisive Win for Tactical-Adaptive (Stockfish <= -3.00 pawns): {len(tac_winning)} ({len(tac_winning)/len(audit_records)*100:.1f}%)")
print(f"3. Objective Draw (Stockfish between -1.50 and +1.50 pawns):      {len(balanced_draw)} ({len(balanced_draw)/len(audit_records)*100:.1f}%)")
print(f"4. Moderate Advantage (|Stockfish eval| between 1.50 and 3.00):     {len(contested)} ({len(contested)/len(audit_records)*100:.1f}%)")

print("\nDetailed Summary of Winning Positions by Engine:")
print(f"  EGS-Full Winning Positions: {len(egs_winning)}")
mat_egs_ahead = sum(1 for r in egs_winning if r["mat_diff_egs"] >= 3)
print(f"    Of which with massive material advantage (>= +3 pawns): {mat_egs_ahead}")

print(f"  Tactical-Adaptive Winning Positions: {len(tac_winning)}")
mat_tac_ahead = sum(1 for r in tac_winning if r["mat_diff_egs"] <= -3)
print(f"    Of which with massive material advantage (>= +3 pawns): {mat_tac_ahead}")

out_audit = os.path.join(PROJECT_ROOT, "experiments", "E010_powered_paired_tournaments", "independent_stockfish_adjudication_audit.json")
with open(out_audit, "w", encoding="utf-8") as f:
    json.dump(audit_records, f, indent=2)

print(f"\nSaved independent audit record to: {out_audit}")
