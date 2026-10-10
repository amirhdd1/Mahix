"""
Adversarial Dataset Pipeline for EvilTwin (Mahix).
Generates normal and top-forged datasets with deep oracle labels
for controlled scientific comparison.
"""

from dataclasses import dataclass
import json
import os
import random
from typing import Dict, List, Optional, Tuple
import chess
from engine.evaluators import StockfishOracle
from data.sampler import PositionReservoir
from forger.random_walk import RandomWalkForger, ForgedCandidate


@dataclass
class LabeledPosition:
    fen: str
    deep_eval_cp: float
    deep_win_prob: float
    deep_best_move: str
    is_adversarial: bool
    difficulty: float
    forge_score: float

    def to_dict(self) -> dict:
        return {
            "fen": self.fen,
            "deep_eval_cp": self.deep_eval_cp,
            "deep_win_prob": self.deep_win_prob,
            "deep_best_move": self.deep_best_move,
            "is_adversarial": self.is_adversarial,
            "difficulty": self.difficulty,
            "forge_score": self.forge_score,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "LabeledPosition":
        return cls(
            fen=d["fen"],
            deep_eval_cp=d["deep_eval_cp"],
            deep_win_prob=d["deep_win_prob"],
            deep_best_move=d["deep_best_move"],
            is_adversarial=d["is_adversarial"],
            difficulty=d["difficulty"],
            forge_score=d["forge_score"],
        )


class AdversarialDataPipeline:
    def __init__(
        self,
        oracle: StockfishOracle,
        reservoir: Optional[PositionReservoir] = None,
        forger: Optional[RandomWalkForger] = None,
    ):
        self.oracle = oracle
        self.reservoir = reservoir or PositionReservoir()
        self.forger = forger or RandomWalkForger(oracle=oracle)

    def label_position(
        self, fen: str, is_adversarial: bool = False, difficulty: float = 0.0, forge_score: float = 0.0, depth: int = 16
    ) -> LabeledPosition:
        board = chess.Board(fen)
        res = self.oracle.evaluate(board, depth=depth)
        best_move_str = res.best_move.uci() if res.best_move else ""
        return LabeledPosition(
            fen=fen,
            deep_eval_cp=res.score_cp,
            deep_win_prob=res.win_prob,
            deep_best_move=best_move_str,
            is_adversarial=is_adversarial,
            difficulty=difficulty,
            forge_score=forge_score,
        )

    def generate_datasets(
        self,
        total_train_positions: int = 1000,
        adversarial_ratio: float = 0.15,
        val_positions: int = 200,
        num_seeds: int = 120,
        walks_per_seed: int = 8,
        save_dir: str = "data",
    ) -> Tuple[List[LabeledPosition], List[LabeledPosition], List[LabeledPosition], List[LabeledPosition]]:
        """
        Creates:
        1. train_normal: 100% normal positions (size = total_train_positions)
        2. train_adversarial: (1 - ratio) normal + ratio top-forged positions (same total size!)
        3. val_normal: held-out normal positions
        4. val_adversarial: held-out forged positions
        """
        os.makedirs(os.path.join(save_dir, "positions"), exist_ok=True)
        os.makedirs(os.path.join(save_dir, "validation"), exist_ok=True)

        print(f"[Data Pipeline] Sampling {num_seeds} seed positions...")
        seeds = self.reservoir.sample_diverse_seed_positions(count=num_seeds)

        # 1. Generate adversarial candidates via random walks
        print(f"[Data Pipeline] Generating forged candidates ({num_seeds} seeds x {walks_per_seed} walks)...")
        all_candidates: List[ForgedCandidate] = []
        for i, seed in enumerate(seeds):
            cands = self.forger.forge_candidates_from_seed(
                seed_fen=seed,
                num_walks=walks_per_seed,
                min_plies=2,
                max_plies=8,
            )
            all_candidates.extend(cands)

        # Deduplicate candidates by FEN
        unique_candidates: Dict[str, ForgedCandidate] = {}
        for c in all_candidates:
            if c.candidate_fen not in unique_candidates:
                unique_candidates[c.candidate_fen] = c
            else:
                if c.forge_score > unique_candidates[c.candidate_fen].forge_score:
                    unique_candidates[c.candidate_fen] = c

        candidate_list = list(unique_candidates.values())
        # Sort candidates descending by forge_score
        candidate_list.sort(key=lambda x: x.forge_score, reverse=True)
        print(f"[Data Pipeline] Generated {len(candidate_list)} unique forged candidates.")

        num_forged_needed = int(total_train_positions * adversarial_ratio)
        top_forged = candidate_list[:num_forged_needed]
        val_forged = candidate_list[num_forged_needed : num_forged_needed + val_positions]

        # 2. Generate normal positions pool
        print(f"[Data Pipeline] Generating normal training positions...")
        needed_normal = total_train_positions + val_positions + 100
        normal_fens_set = set(seeds)
        while len(normal_fens_set) < needed_normal:
            traj = self.reservoir.sample_game_trajectory(max_plies=40)
            for f in traj:
                if f not in unique_candidates:
                    normal_fens_set.add(f)
                if len(normal_fens_set) >= needed_normal:
                    break

        normal_fens = list(normal_fens_set)
        random.shuffle(normal_fens)

        train_normal_fens = normal_fens[:total_train_positions]
        val_normal_fens = normal_fens[total_train_positions : total_train_positions + val_positions]

        # 3. Label positions with deep oracle (depth 16)
        print(f"[Data Pipeline] Deep-labeling normal training set ({len(train_normal_fens)} positions)...")
        train_normal_labeled: List[LabeledPosition] = []
        for fen in train_normal_fens:
            train_normal_labeled.append(self.label_position(fen, is_adversarial=False))

        print(f"[Data Pipeline] Deep-labeling top forged positions ({len(top_forged)} positions)...")
        top_forged_labeled: List[LabeledPosition] = []
        for cand in top_forged:
            top_forged_labeled.append(
                self.label_position(
                    cand.candidate_fen,
                    is_adversarial=True,
                    difficulty=cand.gap_metrics.difficulty,
                    forge_score=cand.forge_score,
                )
            )

        print(f"[Data Pipeline] Deep-labeling normal validation set ({len(val_normal_fens)} positions)...")
        val_normal_labeled: List[LabeledPosition] = []
        for fen in val_normal_fens:
            val_normal_labeled.append(self.label_position(fen, is_adversarial=False))

        print(f"[Data Pipeline] Deep-labeling adversarial validation set ({len(val_forged)} positions)...")
        val_adversarial_labeled: List[LabeledPosition] = []
        for cand in val_forged:
            val_adversarial_labeled.append(
                self.label_position(
                    cand.candidate_fen,
                    is_adversarial=True,
                    difficulty=cand.gap_metrics.difficulty,
                    forge_score=cand.forge_score,
                )
            )

        # 4. Construct Dataset B (Adversarial Augmented):
        # exactly same size as Dataset A (total_train_positions)
        # replacing the last num_forged_needed items with top_forged_labeled
        num_normal_in_b = total_train_positions - len(top_forged_labeled)
        train_adversarial_labeled = train_normal_labeled[:num_normal_in_b] + top_forged_labeled
        random.shuffle(train_adversarial_labeled)

        # 5. Save datasets to disk
        self._save_json(
            os.path.join(save_dir, "positions", "train_normal.json"),
            [p.to_dict() for p in train_normal_labeled],
        )
        self._save_json(
            os.path.join(save_dir, "positions", "train_adversarial.json"),
            [p.to_dict() for p in train_adversarial_labeled],
        )
        self._save_json(
            os.path.join(save_dir, "validation", "val_normal.json"),
            [p.to_dict() for p in val_normal_labeled],
        )
        self._save_json(
            os.path.join(save_dir, "validation", "val_adversarial.json"),
            [p.to_dict() for p in val_adversarial_labeled],
        )

        print("[Data Pipeline] Datasets successfully saved.")
        return train_normal_labeled, train_adversarial_labeled, val_normal_labeled, val_adversarial_labeled

    @staticmethod
    def _save_json(path: str, data: list):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    @staticmethod
    def load_dataset(path: str) -> List[LabeledPosition]:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return [LabeledPosition.from_dict(d) for d in data]
