#!/usr/bin/env python3
"""
tools/diagnose_v2_model.py — Phase 3: Diagnose V2 Model Weaknesses
Measures evaluation errors by position class against Stockfish 19 teacher ground truth,
verifies win probability calibration, and tests correlation with uncertainty output.

Evaluates:
- Model V2: models/fixed_t1_v2.onnx
- Model V1: models/fixed_t1_v1.onnx (Generational control)

Dataset:
- data/failure_corpus.json (Tactical, Endgame, Positional)
- Stockfish 19 analysis at 50,000 nodes

Emits:
- experiments/E017_egs_ta_native_revival/model_v2_diagnostics.json
- Formatted Markdown Diagnostic Summary
"""

import os
import sys
import json
import math
from typing import Dict, List, Any, Tuple
import numpy as np
import chess
import chess.engine
import onnxruntime as ort

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from engine.board.representation import board_to_feature_vector, win_prob_to_cp, cp_to_win_prob
from engine.endgame.tablebase import TablebaseManager

SF_PATH = os.path.join(PROJECT_ROOT, "tools", "stockfish", "stockfish-windows-x86-64-universal.exe")
CORPUS_PATH = os.path.join(PROJECT_ROOT, "data", "failure_corpus.json")
V1_PATH = os.path.join(PROJECT_ROOT, "models", "fixed_t1_v1.onnx")
V2_PATH = os.path.join(PROJECT_ROOT, "models", "fixed_t1_v2.onnx")
OUTPUT_PATH = os.path.join(PROJECT_ROOT, "experiments", "E017_egs_ta_native_revival", "model_v2_diagnostics.json")

def load_ort_session(model_path: str) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])

def evaluate_model(session: ort.InferenceSession, board: chess.Board) -> Tuple[float, float, float]:
    """
    Returns: (win_prob, score_cp, uncertainty)
    from perspective of side to move.
    """
    feat = board_to_feature_vector(board).reshape(1, 773).astype(np.float32)
    inputs = {session.get_inputs()[0].name: feat}
    outputs = session.run(None, inputs)
    
    val = float(outputs[0][0][0]) # win prob in [0, 1]
    val = max(1e-5, min(1.0 - 1e-5, val))
    cp = float(win_prob_to_cp(val))
    
    unc = float(outputs[1][0][0]) if len(outputs) > 1 else 0.0
    return val, cp, unc

def evaluate_stockfish(sf: chess.engine.SimpleEngine, board: chess.Board, nodes: int = 50000) -> Tuple[int, float]:
    """
    Returns: (score_cp, win_prob)
    from perspective of side to move.
    """
    limit = chess.engine.Limit(nodes=nodes)
    info = sf.analyse(board, limit)
    score_obj = info.get("score")
    if score_obj is not None:
        score_cp = score_obj.relative.score(mate_score=20000)
    else:
        score_cp = 0
    # Clamping extreme centipawns for numerical stability
    score_cp_clamped = max(-2000, min(2000, score_cp))
    p = cp_to_win_prob(score_cp_clamped)
    return score_cp, p

def main():
    print("=" * 80)
    print("PHASE 3: DIAGNOSE MODEL V2 WEAKNESSES AND CALIBRATION")
    print("=" * 80)

    if not os.path.exists(SF_PATH):
        print(f"Error: Stockfish not found at {SF_PATH}")
        sys.exit(1)

    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        corpus = json.load(f)["positions"]

    print(f"Loaded {len(corpus)} positions from Failure Corpus: {CORPUS_PATH}")

    sf = chess.engine.SimpleEngine.popen_uci(SF_PATH)
    sf.configure({"Threads": 2, "Hash": 64})
    print(f"Stockfish online: {sf.id.get('name', 'Stockfish')}")

    sess_v1 = load_ort_session(V1_PATH)
    sess_v2 = load_ort_session(V2_PATH)
    print("ONNX Inference Sessions loaded for Model V1 and Model V2.")

    records = []
    
    for idx, p in enumerate(corpus):
        board = chess.Board(p["fen"])
        pos_id = p["id"]
        pos_class = p["class"]
        pos_subclass = p.get("subclass", "general")
        
        # Ground truth
        sf_cp, sf_p = evaluate_stockfish(sf, board, nodes=50000)
        
        # Model V1
        v1_p, v1_cp, v1_unc = evaluate_model(sess_v1, board)
        
        # Model V2
        v2_p, v2_cp, v2_unc = evaluate_model(sess_v2, board)
        
        err_v1_cp = abs(v1_cp - sf_cp)
        err_v2_cp = abs(v2_cp - sf_cp)
        err_v1_p = abs(v1_p - sf_p)
        err_v2_p = abs(v2_p - sf_p)
        
        records.append({
            "id": pos_id,
            "class": pos_class,
            "subclass": pos_subclass,
            "sf_cp": sf_cp,
            "sf_p": sf_p,
            "v1_cp": v1_cp,
            "v1_p": v1_p,
            "v1_unc": v1_unc,
            "err_v1_cp": err_v1_cp,
            "err_v1_p": err_v1_p,
            "v2_cp": v2_cp,
            "v2_p": v2_p,
            "v2_unc": v2_unc,
            "err_v2_cp": err_v2_cp,
            "err_v2_p": err_v2_p,
        })
        
        print(f"[{idx+1:>2}/{len(corpus)}] {pos_id:<14} ({pos_class:<9}): SF={sf_cp:>+5d}cp | V2={v2_cp:>+6.1f}cp (err={err_v2_cp:>5.1f}cp, unc={v2_unc:.3f}) | V1={v1_cp:>+6.1f}cp (err={err_v1_cp:>5.1f}cp)")

    sf.quit()

    # Aggregate Statistics
    by_class = {}
    for r in records:
        c = r["class"]
        by_class.setdefault(c, []).append(r)

    print("\n" + "=" * 80)
    print("MODEL V2 VS MODEL V1 ERROR ANALYSIS BY POSITION CLASS:")
    print("=" * 80)
    print(f"{'Class':<12} | {'N':<3} | {'V2 MAE (cp)':<12} | {'V1 MAE (cp)':<12} | {'MAE Imp. (%)':<13} | {'V2 MAE (p)':<11} | {'V1 MAE (p)':<11} | {'Mean Unc'}")
    print("-" * 95)

    summary_class = {}
    for c_name, rows in sorted(by_class.items()):
        v2_cp_mae = float(np.mean([r["err_v2_cp"] for r in rows]))
        v1_cp_mae = float(np.mean([r["err_v1_cp"] for r in rows]))
        v2_p_mae = float(np.mean([r["err_v2_p"] for r in rows]))
        v1_p_mae = float(np.mean([r["err_v1_p"] for r in rows]))
        mean_unc = float(np.mean([r["v2_unc"] for r in rows]))
        
        improvement_pct = ((v1_cp_mae - v2_cp_mae) / v1_cp_mae) * 100.0 if v1_cp_mae > 0 else 0.0
        
        summary_class[c_name] = {
            "n": len(rows),
            "v2_mae_cp": v2_cp_mae,
            "v1_mae_cp": v1_cp_mae,
            "improvement_pct": improvement_pct,
            "v2_mae_prob": v2_p_mae,
            "v1_mae_prob": v1_p_mae,
            "mean_uncertainty": mean_unc,
        }
        print(f"{c_name:<12} | {len(rows):<3} | {v2_cp_mae:<12.1f} | {v1_cp_mae:<12.1f} | {improvement_pct:>+12.1f}% | {v2_p_mae:<11.4f} | {v1_p_mae:<11.4f} | {mean_unc:.4f}")

    total_v2_mae = float(np.mean([r["err_v2_cp"] for r in records]))
    total_v1_mae = float(np.mean([r["err_v1_cp"] for r in records]))
    total_imp = ((total_v1_mae - total_v2_mae) / total_v1_mae) * 100.0
    print("-" * 95)
    print(f"{'OVERALL':<12} | {len(records):<3} | {total_v2_mae:<12.1f} | {total_v1_mae:<12.1f} | {total_imp:>+12.1f}% |")

    # Uncertainty Validation: Correlation between Uncertainty Head and Prediction Error
    unc_values = np.array([r["v2_unc"] for r in records])
    err_values = np.array([r["err_v2_cp"] for r in records])
    
    # Pearson and Spearman rank correlation
    from scipy.stats import pearsonr, spearmanr
    corr_pearson, p_pearson = pearsonr(unc_values, err_values)
    corr_spearman, p_spearman = spearmanr(unc_values, err_values)

    print("\n" + "=" * 80)
    print("UNCERTAINTY HEAD VALIDATION (Does high uncertainty correlate with actual error?):")
    print("=" * 80)
    print(f"Pearson Correlation (Uncertainty vs Absolute CP Error): r = {corr_pearson:.3f} (p = {p_pearson:.4e})")
    print(f"Spearman Rank Corr  (Uncertainty vs Absolute CP Error): rho = {corr_spearman:.3f} (p = {p_spearman:.4e})")

    out_doc = {
        "title": "Mahix Model V2 vs V1 Diagnostic Decomposition",
        "date": "2026-10-11",
        "overall_summary": {
            "total_positions": len(records),
            "v2_mae_cp": total_v2_mae,
            "v1_mae_cp": total_v1_mae,
            "overall_improvement_pct": total_imp,
            "uncertainty_correlation": {
                "pearson_r": float(corr_pearson),
                "pearson_p": float(p_pearson),
                "spearman_rho": float(corr_spearman),
                "spearman_p": float(p_spearman),
            }
        },
        "by_class": summary_class,
        "position_records": records
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out_doc, f, indent=2)

    print(f"\nDetailed diagnostics saved to: {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
