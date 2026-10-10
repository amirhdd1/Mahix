"""
PyTorch Dataset for Chess Position Value Training.
"""

from typing import List, Union
import torch
from torch.utils.data import Dataset
from forger.adversarial_dataset import LabeledPosition, AdversarialDataPipeline
from neural.encoder.board_encoder import BoardEncoder


class ChessValueDataset(Dataset):
    def __init__(self, positions_or_path: Union[str, List[LabeledPosition]]):
        if isinstance(positions_or_path, str):
            self.positions = AdversarialDataPipeline.load_dataset(positions_or_path)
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
