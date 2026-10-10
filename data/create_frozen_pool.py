"""
Frozen Training Pools Generator for E001.1 Robustness Sprint.
Generates and freezes:
1. data/positions/frozen_normal_pool.json (2,000 normal positions)
2. data/positions/frozen_forged_pool.json (500 top forged positions)
All future experiments sample deterministically from these frozen pools.
"""

import json
import os
import random
from typing import List
import chess
from engine.evaluators import StockfishOracle
from data.sampler import PositionReservoir
from forger.lie_detector import GapCalculator
from forger.plausibility import PlausibilityFilter
from forger.random_walk import RandomWalkForger
from forger.adversarial_dataset import LabeledPosition


def create_frozen_pools(
    oracle: StockfishOracle,
    save_dir: str = "data/positions",
    num_normal: int = 1600,
    num_forged_seeds: int = 80,
    walks_per_seed: int = 8,
    seed: int = 4242,
):
    os.makedirs(save_dir, exist_ok=True)
    rng = random.Random(seed)
    reservoir = PositionReservoir(seed=seed)
    gap_calc = GapCalculator()
    plaus_filter = PlausibilityFilter()
    forger = RandomWalkForger(oracle=oracle, gap_calculator=gap_calc, plausibility_filter=plaus_filter, seed=seed)

    print(f"[Frozen Pools] Generating frozen training pools (Seed {seed})...")

    # 1. Normal Pool
    print(f"[1/2] Sampling {num_normal} normal positions...")
    normal_fens_set = set()
    # Initial seeds
    for fen in reservoir.generate_opening_positions():
        normal_fens_set.add(fen)

    while len(normal_fens_set) < num_normal:
        traj = reservoir.sample_game_trajectory(max_plies=rng.randint(20, 55))
        for f in traj:
            normal_fens_set.add(f)
            if len(normal_fens_set) >= num_normal:
                break

    normal_fens = list(normal_fens_set)[:num_normal]
    rng.shuffle(normal_fens)

    print(f"Deep-labeling {len(normal_fens)} normal positions at depth 16...")
    normal_labeled: List[LabeledPosition] = []
    for i, fen in enumerate(normal_fens):
        res = oracle.evaluate(chess.Board(fen), depth=16)
        normal_labeled.append(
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
        if (i + 1) % 400 == 0:
            print(f"  Labeled {i + 1}/{len(normal_fens)} normal positions...")

    # 2. Forged Pool
    print(f"[2/2] Generating forged candidates from {num_forged_seeds} seeds...")
    seeds = reservoir.sample_diverse_seed_positions(count=num_forged_seeds)
    all_cands = []
    for s in seeds:
        cands = forger.forge_candidates_from_seed(s, num_walks=walks_per_seed, min_plies=2, max_plies=8)
        all_cands.extend(cands)

    # Deduplicate by FEN and keep highest forge_score
    unique_cands = {}
    for c in all_cands:
        if c.candidate_fen not in unique_cands or c.forge_score > unique_cands[c.candidate_fen].forge_score:
            unique_cands[c.candidate_fen] = c

    cand_list = list(unique_cands.values())
    cand_list.sort(key=lambda x: x.forge_score, reverse=True)
    print(f"Generated {len(cand_list)} unique forged candidates. Taking top candidates...")

    top_forged_cands = cand_list[:400]
    print(f"Deep-labeling {len(top_forged_cands)} top forged positions at depth 16...")
    forged_labeled: List[LabeledPosition] = []
    for i, cand in enumerate(top_forged_cands):
        res = oracle.evaluate(chess.Board(cand.candidate_fen), depth=16)
        forged_labeled.append(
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

    # Save frozen pools
    normal_path = os.path.join(save_dir, "frozen_normal_pool.json")
    forged_path = os.path.join(save_dir, "frozen_forged_pool.json")

    with open(normal_path, "w", encoding="utf-8") as f:
        json.dump([p.to_dict() for p in normal_labeled], f, indent=2)
    with open(forged_path, "w", encoding="utf-8") as f:
        json.dump([p.to_dict() for p in forged_labeled], f, indent=2)

    print(f"Successfully saved frozen normal pool: {normal_path} ({len(normal_labeled)} positions)")
    print(f"Successfully saved frozen forged pool: {forged_path} ({len(forged_labeled)} positions)")
    return normal_labeled, forged_labeled


if __name__ == "__main__":
    with StockfishOracle() as oracle:
        create_frozen_pools(oracle, num_normal=1500, num_forged_seeds=60, walks_per_seed=6)
