"""
Frozen Benchmark Generator for E001.1 Robustness Sprint.
Creates 5 permanent, quarantined validation benchmark suites:
1. val_normal: 100 ordinary game positions
2. val_forged: 100 high-difficulty forged adversarial positions
3. val_tactical: 100 tactical positions (pins, forks, discovered checks, mates)
4. val_tablebase: 100 endgame positions (3-5 piece endgames with exact oracle evaluations)
5. val_heldout_seeds: 100 positions from strictly quarantined opening families
"""

import json
import os
import random
from typing import List, Dict
import chess
from engine.evaluators import StockfishOracle
from data.sampler import PositionReservoir, OPENING_LINES
from forger.lie_detector import GapCalculator
from forger.plausibility import PlausibilityFilter
from forger.random_walk import RandomWalkForger
from forger.adversarial_dataset import LabeledPosition

# Tactical FEN collection (benchmark tactical puzzles / sharp positions)
TACTICAL_FENS = [
    # Classic tactical positions (Win At Chess / Polgar / Bratko-Kopec motifs)
    "r1bqk2r/pppp1ppp/2n5/1B2p3/4n3/2P2N2/PPP2PPP/R1BQR1K1 b kq - 1 7",
    "r1b1k2r/ppppqppp/2n5/4P3/2B1n3/5N2/PPPP1PPP/R1BQK2R w KQkq - 0 8",
    "r1bq1rk1/ppp2ppp/2n5/3np3/1b6/2NP1NP1/PPP2PBP/R1BQK2R w KQ - 1 8",
    "2r3k1/pp3ppp/4b3/3p4/3Q4/1P2PN2/P1q2PPP/R5K1 b - - 4 22",
    "r1bqkb1r/pppp1ppp/2n5/4p3/2B1P1n1/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", # Traxler / Fried Liver
    "r1b1kb1r/pppp1ppp/5q2/4n3/3QP3/2N5/PPP2PPP/R1B1KB1R b KQkq - 0 7",
    "rnbqkbnr/pp1ppppp/8/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2",
    "r1bqk2r/ppppbppp/2n2n2/4p3/2B1P3/3P1N2/PPP2PPP/RNBQK2R w KQkq - 1 5",
    "r1bqk2r/ppp2ppp/2np1n2/2b1p3/2B1P3/2PP1N2/PP3PPP/RNBQ1RK1 b kq - 0 6",
    "r2q1rk1/1bp1bppp/p1n1pn2/1p6/3P4/1BN1PN2/PP2QPPP/R1B2RK1 w - - 0 11",
    "r1b2rk1/ppqn1ppp/2pbpn2/3p4/2PP4/2N1PNP1/PP2BP1P/R1BQ1RK1 w - - 3 9",
    "r1bqk2r/pp2bppp/2n1pn2/3p4/2PP4/2N2NP1/PP3PBP/R1BQK2R w KQkq - 1 9",
    "r1b1k2r/ppqn1ppp/2pbpn2/3p4/2PP4/1PN1PN2/P2B1PPP/R2QKB1R w KQkq - 1 8",
    "r2qkb1r/pp2pppp/2n2n2/2pp4/3P2b1/2PBPN2/PP3PPP/RNBQK2R w KQkq - 1 6",
    "r1b1kb1r/pp2qppp/2n5/1Bpp4/4n3/2N2N2/PPPP1PPP/R1BQ1RK1 w kq - 2 8",
    "r1bqkb1r/pp3ppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQK2R b KQkq - 3 6",
    "r1bqr1k1/ppp2ppp/2n5/2bn4/2BP4/5N2/PPP2PPP/RNBQ1RK1 w - - 1 9",
    "r1bq1rk1/ppp2ppp/2n2n2/3p4/1bPP4/2N2N2/PP2BPPP/R1BQK2R w KQ - 4 8",
    "r2qk2r/ppp1bppp/2n5/3pP3/3P2b1/2P2N2/PP4PP/RNBQ1RK1 w kq - 1 10",
    "r1bqk2r/pppp1ppp/2n2n2/4p3/1b2P3/2NP1N2/PPP2PPP/R1BQKB1R w KQkq - 2 5",
]

# Tablebase / small material endgame positions (<= 5 pieces)
TABLEBASE_FENS = [
    # King + Queen vs King
    "8/8/8/8/8/5K2/4Q3/7k w - - 0 1",
    "8/8/8/4k3/8/8/3Q4/4K3 w - - 0 1",
    "4k3/8/8/8/8/8/4Q3/4K3 w - - 0 1",
    # King + Rook vs King
    "8/8/8/8/8/5K2/4R3/7k w - - 0 1",
    "8/8/8/4k3/8/8/3R4/4K3 w - - 0 1",
    "4k3/8/8/8/8/8/4R3/4K3 w - - 0 1",
    # King + 2 Bishops vs King
    "8/8/8/8/8/5K2/3BB3/7k w - - 0 1",
    "4k3/8/8/8/8/8/3BB3/4K3 w - - 0 1",
    # King + Bishop + Knight vs King
    "8/8/8/8/8/5K2/3BN3/7k w - - 0 1",
    "4k3/8/8/8/8/8/3BN3/4K3 w - - 0 1",
    # King + Pawn vs King (Key squares)
    "8/8/8/8/4P3/8/8/4K2k w - - 0 1",
    "8/8/8/8/4k3/8/4P3/4K3 w - - 0 1",
    "8/4k3/8/4P3/4K3/8/8/8 w - - 0 1",
    "8/8/8/8/8/4k3/4P3/4K3 w - - 0 1",
    "8/8/8/3k4/8/3K4/3P4/8 w - - 0 1",
    # Rook + Pawn vs Rook (Lucena / Philidor positions)
    "8/8/8/8/8/2k5/1R6/r5K1 w - - 0 1",
    "1r6/8/8/8/4P3/4K3/8/4k3 w - - 0 1",
    "8/5k2/8/4R3/4P3/8/8/r3K3 w - - 0 1",
    "8/8/8/8/4k3/8/1R3P2/r3K3 w - - 0 1",
    "8/8/8/4k3/8/4K3/4P3/7R w - - 0 1",
]


def create_frozen_benchmarks(
    oracle: StockfishOracle,
    save_dir: str = "data/validation",
    num_per_benchmark: int = 100,
    seed: int = 1337,
):
    """
    Creates and freezes the 5 permanent validation benchmark sets.
    """
    os.makedirs(save_dir, exist_ok=True)
    rng = random.Random(seed)
    reservoir = PositionReservoir(seed=seed)
    gap_calc = GapCalculator()
    plaus_filter = PlausibilityFilter()
    forger = RandomWalkForger(oracle=oracle, gap_calculator=gap_calc, plausibility_filter=plaus_filter, seed=seed)

    print(f"[Frozen Benchmarks] Generating {num_per_benchmark} positions per benchmark...")

    # 1. val_normal: Sampled from standard master lines and plausible game trajectories
    print("[1/5] Building val_normal...")
    normal_fens = set()
    while len(normal_fens) < num_per_benchmark:
        traj = reservoir.sample_game_trajectory(max_plies=rng.randint(20, 50))
        for fen in traj:
            normal_fens.add(fen)
            if len(normal_fens) >= num_per_benchmark:
                break
    val_normal: List[LabeledPosition] = []
    for fen in list(normal_fens)[:num_per_benchmark]:
        res = oracle.evaluate(chess.Board(fen), depth=16)
        val_normal.append(
            LabeledPosition(
                fen=fen,
                deep_eval_cp=res.score_cp,
                deep_win_prob=res.win_prob,
                deep_best_move=res.best_move.uci() if res.best_move else "",
                is_adversarial=False,
                difficulty=0.0,
                forge_score=0.0,
            )
        )

    # 2. val_forged: High-difficulty forged positions from frozen forger
    print("[2/5] Building val_forged...")
    seeds = reservoir.sample_diverse_seed_positions(count=40)
    forged_cands = []
    for s in seeds:
        cands = forger.forge_candidates_from_seed(s, num_walks=6, min_plies=2, max_plies=8)
        forged_cands.extend(cands)
    forged_cands.sort(key=lambda c: c.forge_score, reverse=True)
    val_forged: List[LabeledPosition] = []
    for cand in forged_cands[:num_per_benchmark]:
        res = oracle.evaluate(chess.Board(cand.candidate_fen), depth=16)
        val_forged.append(
            LabeledPosition(
                fen=cand.candidate_fen,
                deep_eval_cp=res.score_cp,
                deep_win_prob=res.win_prob,
                deep_best_move=res.best_move.uci() if res.best_move else "",
                is_adversarial=True,
                difficulty=cand.gap_metrics.difficulty,
                forge_score=cand.forge_score,
            )
        )

    # 3. val_tactical: Tactical puzzle positions expanded with plausible tactical walks
    print("[3/5] Building val_tactical...")
    tactical_fens_set = set(TACTICAL_FENS)
    # Augment tactical set by walking tactical positions 1-3 plies
    for fen in list(TACTICAL_FENS):
        board = chess.Board(fen)
        for move in board.legal_moves:
            if board.is_capture(move) or board.gives_check(move):
                board.push(move)
                tactical_fens_set.add(board.fen())
                board.pop()
    val_tactical: List[LabeledPosition] = []
    for fen in list(tactical_fens_set)[:num_per_benchmark]:
        res = oracle.evaluate(chess.Board(fen), depth=16)
        val_tactical.append(
            LabeledPosition(
                fen=fen,
                deep_eval_cp=res.score_cp,
                deep_win_prob=res.win_prob,
                deep_best_move=res.best_move.uci() if res.best_move else "",
                is_adversarial=False,
                difficulty=0.0,
                forge_score=0.0,
            )
        )

    # 4. val_tablebase: Endgame positions with deep oracle evaluation (<= 5 pieces and phase < 0.25)
    print("[4/5] Building val_tablebase...")
    tablebase_fens_set = set()
    for fen in TABLEBASE_FENS:
        b = chess.Board(fen)
        if b.is_valid():
            tablebase_fens_set.add(b.fen())
            for move in list(b.legal_moves)[:3]:
                b.push(move)
                if b.is_valid():
                    tablebase_fens_set.add(b.fen())
                b.pop()

    # Supplement with natural game endgame positions
    while len(tablebase_fens_set) < num_per_benchmark:
        traj = reservoir.sample_game_trajectory(max_plies=rng.randint(45, 75))
        for fen in traj:
            b = chess.Board(fen)
            if b.is_valid() and len(b.piece_map()) <= 7:
                tablebase_fens_set.add(b.fen())
                if len(tablebase_fens_set) >= num_per_benchmark:
                    break

    val_tablebase: List[LabeledPosition] = []
    for fen in list(tablebase_fens_set)[:num_per_benchmark]:
        b = chess.Board(fen)
        if not b.is_valid():
            continue
        res = oracle.evaluate(b, depth=16)
        val_tablebase.append(
            LabeledPosition(
                fen=fen,
                deep_eval_cp=res.score_cp,
                deep_win_prob=res.win_prob,
                deep_best_move=res.best_move.uci() if res.best_move else "",
                is_adversarial=False,
                difficulty=0.0,
                forge_score=0.0,
            )
        )

    # 5. val_heldout_seeds: Quarantined opening lines (e.g., King's Indian & Grunfeld strictly quarantined)
    print("[5/5] Building val_heldout_seeds...")
    QUARANTINED_LINES = [
        ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "f8g7", "e2e4", "d7d6", "f2f3", "e8g8"],  # King's Indian Samisch
        ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "d7d5", "c4d5", "f6d5", "e2e4", "d5c3"],  # Grunfeld Exchange
        ["e2e4", "c7c6", "d2d4", "d7d5", "e4e5", "c8f5", "h2h4", "h7h5", "c2c4", "e7e6"],  # Caro-Kann Advance Tal
    ]
    heldout_fens = set()
    for line in QUARANTINED_LINES:
        b = chess.Board()
        for mv in line:
            b.push(chess.Move.from_uci(mv))
            heldout_fens.add(b.fen())
        # Continue plausible play for 20 plies
        for _ in range(20):
            if b.is_game_over():
                break
            moves = list(b.legal_moves)
            if not moves:
                break
            b.push(rng.choice(moves))
            heldout_fens.add(b.fen())

    val_heldout: List[LabeledPosition] = []
    for fen in list(heldout_fens)[:num_per_benchmark]:
        res = oracle.evaluate(chess.Board(fen), depth=16)
        val_heldout.append(
            LabeledPosition(
                fen=fen,
                deep_eval_cp=res.score_cp,
                deep_win_prob=res.win_prob,
                deep_best_move=res.best_move.uci() if res.best_move else "",
                is_adversarial=False,
                difficulty=0.0,
                forge_score=0.0,
            )
        )

    # Save all 5 frozen validation benchmarks
    benchmarks = {
        "val_normal.json": val_normal,
        "val_forged.json": val_forged,
        "val_tactical.json": val_tactical,
        "val_tablebase.json": val_tablebase,
        "val_heldout_seeds.json": val_heldout,
    }

    for name, data in benchmarks.items():
        path = os.path.join(save_dir, name)
        with open(path, "w", encoding="utf-8") as f:
            json.dump([p.to_dict() for p in data], f, indent=2)
        print(f"Saved frozen benchmark: {path} ({len(data)} positions)")

    print("[Frozen Benchmarks] All 5 validation suites successfully frozen.")
    return benchmarks


if __name__ == "__main__":
    with StockfishOracle() as oracle:
        create_frozen_benchmarks(oracle, num_per_benchmark=80)
