# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""
PyTorch Dataset for Chess Position Value Training.
"""

from dataclasses import dataclass
import json
from typing import List, Union
import torch
from torch.utils.data import Dataset
from neural.encoder.board_encoder import BoardEncoder


@dataclass
class LabeledPosition:
    fen: str
    deep_eval_cp: float
    deep_win_prob: float
    deep_best_move: str = ""


class ChessValueDataset(Dataset):
    def __init__(self, positions_or_path: Union[str, List[LabeledPosition]]):
        if isinstance(positions_or_path, str):
            with open(positions_or_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            self.positions = [
                LabeledPosition(
                    fen=item["fen"],
                    deep_eval_cp=float(item.get("deep_eval_cp", 0.0)),
                    deep_win_prob=float(item.get("deep_win_prob", 0.5)),
                    deep_best_move=str(item.get("deep_best_move", "")),
                )
                for item in raw
            ]
        else:
            self.positions = positions_or_path

        # Pre-encode all boards for fast in-memory training
        fens = [p.fen for p in self.positions]
        self.features = BoardEncoder.encode_batch(fens)
        targets = [p.deep_win_prob for p in self.positions]
        self.targets = torch.tensor(targets, dtype=torch.float32).unsqueeze(1)

    def __len__(self) -> int:
        return len(self.positions)

    def __getitem__(self, idx: int):
        return self.features[idx], self.targets[idx]
