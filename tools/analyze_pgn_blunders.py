#!/usr/bin/env python3
"""
tools/analyze_pgn_blunders.py — Blunder Forensics Pipeline for EvilTwin / Mahix Milestone 11.
Mines and analyzes positions from Mahix tournament games (PGNs and JSON logs),
evaluating played moves against Stockfish 19 teacher analysis and Syzygy tablebases.
Identifies serious blunders (>=200 cp loss), major blunders (>=400 cp loss),
and exports candidates to Parquet and JSON summary.
"""

import os
import sys
import time
import json
import argparse
import glob
from typing import Dict, List, Optional, Tuple, Any
import chess
import chess.pgn
import chess.engine
import pandas as pd
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from engine.board.representation import calculate_material_balance, calculate_phase, get_phase_name, cp_to_win_prob
from engine.evaluation.onnx_dlr_evaluator import ONNXDLRModel
from engine.endgame.tablebase import TablebaseManager
from experiments.E010_powered_paired_tournaments.openings import TOURNAMENT_OPENINGS_50

# Map opening names to their move lists for correct PGN reconstruction
OPENING_LOOKUP = {name: (eco, moves) for name, eco, moves in TOURNAMENT_OPENINGS_50}
# Also index by ECO for fallback
ECO_LOOKUP = {eco: (name, moves) for name, eco, moves in TOURNAMENT_OPENINGS_50}

STOCKFISH_DEFAULT = os.path.join(
    PROJECT_ROOT, "tools", "stockfish", "stockfish-windows-x86-64-universal.exe"
)
MODEL_V1_ONNX = os.path.join(PROJECT_ROOT, "models", "fixed_t1_v1.onnx")
if not os.path.exists(MODEL_V1_ONNX):
    MODEL_V1_ONNX = os.path.join(
        PROJECT_ROOT, "experiments", "E009_compiled_inference_benchmark", "onnx_models", "dlr_t1.onnx"
    )


class BlunderAnalyzer:
    def __init__(
        self,
        stockfish_path: str = STOCKFISH_DEFAULT,
        model_path: str = MODEL_V1_ONNX,
        teacher_nodes: int = 35000,
        threads: int = 4,
        blunder_thresh: int = 200,
        major_thresh: int = 400,
    ):
        self.stockfish_path = stockfish_path
        self.model_path = model_path
        self.teacher_nodes = teacher_nodes
        self.threads = threads
        self.blunder_thresh = blunder_thresh
        self.major_thresh = major_thresh

        # Lazy init
        self.teacher_engine: Optional[chess.engine.SimpleEngine] = None
        self.evaluator: Optional[ONNXDLRModel] = None
        self.tb_manager = TablebaseManager()

    def start_engines(self):
        print(f"Initializing Stockfish teacher from {self.stockfish_path}...")
        self.teacher_engine = chess.engine.SimpleEngine.popen_uci(self.stockfish_path)
        self.teacher_engine.configure({"Threads": self.threads, "Hash": 128})
        print(f"Teacher online: {self.teacher_engine.id.get('name', 'Stockfish')}")

        print(f"Initializing Fixed-T1 baseline evaluator from {self.model_path}...")
        self.evaluator = ONNXDLRModel(
            t1_onnx_path=self.model_path,
            t4_onnx_path=self.model_path,
            multi_onnx_path=None,
            intra_threads=1,
        )
        print("Fixed-T1 evaluator online.")

    def close(self):
        if self.teacher_engine is not None:
            self.teacher_engine.quit()
            self.teacher_engine = None

    def evaluate_teacher(self, board: chess.Board) -> Tuple[int, Optional[chess.Move], List[str]]:
        """
        Runs teacher analysis on board from the perspective of side to move.
        Returns: (score_cp, best_move, pv_list)
        """
        limit = chess.engine.Limit(nodes=self.teacher_nodes)
        info = self.teacher_engine.analyse(board, limit)
        score_obj = info.get("score")
        if score_obj is not None:
            score_cp = score_obj.relative.score(mate_score=30000)
        else:
            score_cp = 0

        pv = info.get("pv", [])
        best_move = pv[0] if pv else None
        pv_uci = [m.uci() for m in pv[:5]]
        return score_cp, best_move, pv_uci

    def extract_mahix_positions_from_pgn(
        self, pgn_path: str, max_games: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """Extracts positions from a PGN file where a Mahix variant was the player to move."""
        candidates = []
        with open(pgn_path, "r", encoding="utf-8", errors="ignore") as f:
            game_idx = 0
            while True:
                game = chess.pgn.read_game(f)
                if game is None:
                    break
                game_idx += 1
                if max_games and game_idx > max_games:
                    break

                headers = game.headers
                event = headers.get("Event", "Unknown")
                white = headers.get("White", "Unknown")
                black = headers.get("Black", "Unknown")
                round_str = headers.get("Round", str(game_idx))
                opening_name = headers.get("Opening", "Unknown")
                eco = headers.get("ECO", "A00")
                result = headers.get("Result", "*")

                is_white_mahix = any(k in white for k in ["Fixed-T1", "Mahix", "Tactical", "EGS", "Baseline"])
                is_black_mahix = any(k in black for k in ["Fixed-T1", "Mahix", "Tactical", "EGS", "Baseline"])

                # Determine if game starts from FEN header or an opening line
                fen_header = headers.get("FEN")
                if fen_header:
                    board = chess.Board(fen_header)
                else:
                    board = chess.Board()
                    if opening_name in OPENING_LOOKUP:
                        eco_ref, op_moves = OPENING_LOOKUP[opening_name]
                        for m_str in op_moves:
                            try:
                                board.push_san(m_str)
                            except Exception:
                                try:
                                    board.push(chess.Move.from_uci(m_str))
                                except Exception:
                                    pass
                    elif eco in ECO_LOOKUP:
                        _, op_moves = ECO_LOOKUP[eco]
                        for m_str in op_moves:
                            try:
                                board.push_san(m_str)
                            except Exception:
                                try:
                                    board.push(chess.Move.from_uci(m_str))
                                except Exception:
                                    pass

                # Replay moves in game
                move_num = 1
                for node in game.mainline():
                    move = node.move
                    if move not in board.legal_moves:
                        # Move not legal in this board state; skip rest of game
                        break

                    side_to_move = "white" if board.turn == chess.WHITE else "black"
                    is_mahix_turn = (side_to_move == "white" and is_white_mahix) or (
                        side_to_move == "black" and is_black_mahix
                    )

                    if is_mahix_turn and not board.is_game_over():
                        fen_before = board.fen()
                        candidates.append({
                            "source_file": os.path.basename(pgn_path),
                            "event": event,
                            "round": round_str,
                            "white_player": white,
                            "black_player": black,
                            "result": result,
                            "opening_name": opening_name,
                            "eco": eco,
                            "move_number": board.fullmove_number,
                            "side_to_move": side_to_move,
                            "fen_before": fen_before,
                            "move_played": move.uci(),
                        })

                    try:
                        board.push(move)
                    except Exception:
                        break
                    move_num += 1

        return candidates

    def extract_mahix_positions_from_json(
        self, json_path: str, max_games: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """Extracts positions from tournament JSON result logs (like E015, E016)."""
        candidates = []
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        pair_results = data.get("pair_results", [])
        game_count = 0
        for pair in pair_results:
            op_name = pair.get("opening_name", "Unknown")
            eco = pair.get("eco", "A00")
            for g_key in ["game1", "game2"]:
                if g_key not in pair:
                    continue
                g_info = pair[g_key]
                game_count += 1
                if max_games and game_count > max_games:
                    break

                white = g_info.get("white", "Unknown")
                black = g_info.get("black", "Unknown")
                result = g_info.get("result", "*")
                moves = g_info.get("moves", [])

                is_white_mahix = any(k in white for k in ["Fixed-T1", "Mahix", "Tactical", "EGS"])
                is_black_mahix = any(k in black for k in ["Fixed-T1", "Mahix", "Tactical", "EGS"])

                board = chess.Board()
                if op_name in OPENING_LOOKUP:
                    _, op_moves = OPENING_LOOKUP[op_name]
                    for m_str in op_moves:
                        try:
                            board.push_san(m_str)
                        except Exception:
                            try:
                                board.push(chess.Move.from_uci(m_str))
                            except Exception:
                                pass

                for m_uci in moves:
                    try:
                        move = chess.Move.from_uci(m_uci)
                        if move not in board.legal_moves:
                            continue
                    except Exception:
                        continue

                    side_to_move = "white" if board.turn == chess.WHITE else "black"
                    is_mahix_turn = (side_to_move == "white" and is_white_mahix) or (
                        side_to_move == "black" and is_black_mahix
                    )

                    if is_mahix_turn and not board.is_game_over():
                        candidates.append({
                            "source_file": os.path.basename(json_path),
                            "event": data.get("matchup", "Tournament"),
                            "round": f"{pair.get('pair_index', 0)}.{g_key}",
                            "white_player": white,
                            "black_player": black,
                            "result": result,
                            "opening_name": op_name,
                            "eco": eco,
                            "move_number": board.fullmove_number,
                            "side_to_move": side_to_move,
                            "fen_before": board.fen(),
                            "move_played": m_uci,
                        })

                    board.push(move)

        return candidates

    def analyze_candidate(self, cand: Dict[str, Any]) -> Dict[str, Any]:
        """Analyzes a candidate position with Teacher, Evaluator, and Syzygy."""
        board = chess.Board(cand["fen_before"])
        played_move = chess.Move.from_uci(cand["move_played"])

        # 1. Evaluator output (Fixed-T1) before move
        eval_before, unc_before = self.evaluator.evaluate_board(board, steps=1)

        # 2. Material & Phase before move
        mat_before = calculate_material_balance(board)
        phase = calculate_phase(board)
        phase_name = get_phase_name(phase)

        # 3. Syzygy WDL/DTZ before move
        tb_wdl = None
        tb_dtz = None
        if len(board.piece_map()) <= 5:
            tb_wdl = self.tb_manager.probe_wdl(board)
            tb_dtz = self.tb_manager.probe_dtz(board)

        # 4. Teacher evaluation before move (best move evaluation)
        teacher_best_cp, teacher_best_move, teacher_pv = self.evaluate_teacher(board)
        teacher_best_uci = teacher_best_move.uci() if teacher_best_move else None

        # 5. Teacher evaluation after played move
        board.push(played_move)
        eval_after, _ = self.evaluator.evaluate_board(board, steps=1)
        mat_after = calculate_material_balance(board)

        # Teacher score after played move (normalized to same perspective as before move)
        # Note: side to move inverted, so relative score is negated!
        teacher_after_rel_cp, _, _ = self.evaluate_teacher(board)
        teacher_played_cp = -teacher_after_rel_cp
        board.pop()

        # Delta: score drop caused by played move
        delta_cp = max(0, teacher_best_cp - teacher_played_cp)

        # Categorize mistake
        if delta_cp >= self.major_thresh:
            category = "major_blunder"
        elif delta_cp >= self.blunder_thresh:
            category = "significant_blunder"
        elif delta_cp >= 100:
            category = "inaccuracy"
        else:
            category = "good_or_best"

        cand_out = dict(cand)
        cand_out.update({
            "phase": phase,
            "phase_name": phase_name,
            "material_balance_before": mat_before,
            "material_balance_after": mat_after,
            "evaluator_score_cp": eval_before,
            "evaluator_uncertainty": unc_before,
            "teacher_best_move": teacher_best_uci,
            "teacher_best_cp": teacher_best_cp,
            "teacher_best_pv": " ".join(teacher_pv),
            "teacher_played_cp": teacher_played_cp,
            "score_delta_cp": delta_cp,
            "mistake_category": category,
            "teacher_win_prob": cp_to_win_prob(float(teacher_best_cp)),
            "syzygy_wdl": tb_wdl,
            "syzygy_dtz": tb_dtz,
        })
        return cand_out


def run_pipeline(
    output_parquet: str,
    output_summary: str,
    sample_limit: int = 5000,
    teacher_nodes: int = 35000,
    threads: int = 4,
):
    analyzer = BlunderAnalyzer(teacher_nodes=teacher_nodes, threads=threads)
    analyzer.start_engines()

    print("Collecting candidate positions across Mahix tournament archives...")
    all_raw_candidates = []

    # 1. Collect from PGNs
    pgn_patterns = [
        os.path.join(PROJECT_ROOT, "experiments", "**", "*.pgn")
    ]
    pgn_files = []
    for pat in pgn_patterns:
        pgn_files.extend(glob.glob(pat, recursive=True))

    for pf in sorted(pgn_files):
        cands = analyzer.extract_mahix_positions_from_pgn(pf)
        print(f"Extracted {len(cands):4d} positions from {os.path.basename(pf)}")
        all_raw_candidates.extend(cands)

    # 2. Collect from decisive tournament JSONs (E015, E016)
    json_files = [
        os.path.join(PROJECT_ROOT, "experiments", "E015_milestone10_fixed_t1_vs_egs_full", "fixed_t1_vs_egs_full_results.json"),
        os.path.join(PROJECT_ROOT, "experiments", "E016_fixed_t1_vs_tactical_adaptive_natural", "fixed_t1_vs_tactical_adaptive_results.json"),
    ]
    for jf in json_files:
        if os.path.exists(jf):
            cands = analyzer.extract_mahix_positions_from_json(jf)
            print(f"Extracted {len(cands):4d} positions from {os.path.basename(jf)}")
            all_raw_candidates.extend(cands)

    print(f"Total raw positions harvested: {len(all_raw_candidates)}")

    # Deduplicate by FEN
    seen_fens = set()
    deduped_candidates = []
    for c in all_raw_candidates:
        fen = c["fen_before"]
        if fen not in seen_fens:
            seen_fens.add(fen)
            deduped_candidates.append(c)

    print(f"Unique positions after deduplication: {len(deduped_candidates)}")

    # If exceeding sample limit, sample across opening families and move phases
    if len(deduped_candidates) > sample_limit:
        np.random.seed(42)
        idx_sample = np.random.choice(len(deduped_candidates), size=sample_limit, replace=False)
        selected_candidates = [deduped_candidates[i] for i in idx_sample]
    else:
        selected_candidates = deduped_candidates

    print(f"Proceeding with teacher evaluation of {len(selected_candidates)} positions...")
    analyzed_records = []
    t0 = time.perf_counter()
    for idx, c in enumerate(selected_candidates):
        rec = analyzer.analyze_candidate(c)
        analyzed_records.append(rec)
        if (idx + 1) % 100 == 0 or (idx + 1) == len(selected_candidates):
            elapsed = time.perf_counter() - t0
            rate = (idx + 1) / max(1e-4, elapsed)
            print(f"[{idx+1}/{len(selected_candidates)}] Analyzed {rate:.1f} pos/sec (Elapsed: {elapsed:.1f}s)")

    analyzer.close()

    # Convert to DataFrame
    df = pd.DataFrame(analyzed_records)
    os.makedirs(os.path.dirname(output_parquet), exist_ok=True)
    df.to_parquet(output_parquet, index=False)
    print(f"Saved {len(df)} analyzed records to {output_parquet}")

    # Generate blunder summary
    cat_counts = df["mistake_category"].value_counts().to_dict()
    phase_counts = df["phase_name"].value_counts().to_dict()
    opening_blunders = (
        df[df["mistake_category"].isin(["significant_blunder", "major_blunder"])]
        ["opening_name"].value_counts().head(10).to_dict()
    )

    blunder_df = df[df["mistake_category"].isin(["significant_blunder", "major_blunder"])]
    major_df = df[df["mistake_category"] == "major_blunder"]

    summary = {
        "total_analyzed_positions": len(df),
        "mistake_category_distribution": cat_counts,
        "phase_distribution": phase_counts,
        "blunder_rates": {
            "significant_blunders_count": int(cat_counts.get("significant_blunder", 0)),
            "major_blunders_count": int(cat_counts.get("major_blunder", 0)),
            "total_serious_blunders": int(cat_counts.get("significant_blunder", 0) + cat_counts.get("major_blunder", 0)),
            "serious_blunder_percentage": float(
                (cat_counts.get("significant_blunder", 0) + cat_counts.get("major_blunder", 0)) / max(1, len(df)) * 100.0
            )
        },
        "mean_score_delta_cp": float(df["score_delta_cp"].mean()),
        "max_score_delta_cp": float(df["score_delta_cp"].max()),
        "top_blunder_openings": opening_blunders,
        "teacher_configuration": {
            "engine": "Stockfish 19",
            "node_budget": teacher_nodes,
            "threads": threads,
            "threshold_significant_cp": analyzer.blunder_thresh,
            "threshold_major_cp": analyzer.major_thresh
        },
        "syzygy_coverage": {
            "positions_covered": int((df["syzygy_wdl"].notna()).sum()),
            "tablebase_blunders": int(((df["syzygy_wdl"].notna()) & df["mistake_category"].isin(["significant_blunder", "major_blunder"])).sum())
        }
    }

    with open(output_summary, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved blunder forensics summary to {output_summary}")
    print(f"Summary metrics: {summary['blunder_rates']}")


def main():
    parser = argparse.ArgumentParser(description="Analyze Mahix PGNs for blunders and construct forensic dataset")
    parser.add_argument("--output-parquet", default=os.path.join(PROJECT_ROOT, "experiments", "M11", "blunder_candidates.parquet"))
    parser.add_argument("--output-summary", default=os.path.join(PROJECT_ROOT, "experiments", "M11", "blunder_summary.json"))
    parser.add_argument("--sample-limit", type=int, default=2000, help="Number of positions to analyze in forensics phase")
    parser.add_argument("--nodes", type=int, default=30000, help="Teacher search node budget per position")
    parser.add_argument("--threads", type=int, default=4, help="Stockfish threads")
    args = parser.parse_args()

    run_pipeline(
        output_parquet=args.output_parquet,
        output_summary=args.output_summary,
        sample_limit=args.sample_limit,
        teacher_nodes=args.nodes,
        threads=args.threads,
    )


if __name__ == "__main__":
    main()
