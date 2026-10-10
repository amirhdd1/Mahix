"""
Position Reservoir & Sampler for EvilTwin (Mahix).
Generates diverse seed positions across openings, middlegames, endgames,
and tactical configurations.
"""

from dataclasses import dataclass
import random
from typing import List, Optional
import chess
from engine.board.representation import calculate_phase, calculate_material_balance, get_phase_name

# Standard opening move sequences (ECO variations) to generate realistic positions
OPENING_LINES = [
    # King's Pawn
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "c2c3", "g8f6"],  # Giuoco Piano
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6"],  # Ruy Lopez
    ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6"],  # Sicilian Najdorf setup
    ["e2e4", "c7c5", "b1c3", "b8c6", "g2g3", "g7g6", "f1g2", "f8g2"],  # Closed Sicilian
    ["e2e4", "e7e6", "d2d4", "d7d5", "b1c3", "g8f6", "e4e5", "f6d7"],  # French Classical
    ["e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "c8f5"],  # Caro-Kann Classical
    ["e2e4", "d7d6", "d2d4", "g8f6", "b1c3", "g7g6", "f2f4", "f8g7"],  # Pirc Austrian
    ["e2e4", "g8f6", "e4e5", "f6d5", "d2d4", "d7d6", "g1f3", "g7g6"],  # Alekhine

    # Queen's Pawn & Indian Defenses
    ["d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6", "c1g5", "f8e7"],  # QGD Tartakower/Orthodox
    ["d2d4", "d7d5", "c2c4", "c7c6", "g1f3", "g8f6", "b1c3", "d5c4"],  # Slav
    ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "f8g7", "e2e4", "d7d6"],  # King's Indian
    ["d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "f8b4", "e2e3", "e8g8"],  # Nimzo-Indian
    ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "d7d5", "c4d5", "f6d5"],  # Grunfeld
    ["d2d4", "f7f5", "g2g3", "g8f6", "f1g2", "e7e6", "g1f3", "d7d5"],  # Dutch Defense

    # Flank Openings
    ["c2c4", "e7e5", "b1c3", "g8f6", "g1f3", "b8c6", "g2g3", "f8b4"],  # English Four Knights
    ["g1f3", "d7d5", "g2g3", "g8f6", "f1g2", "c7c6", "e1g1", "c8g4"],  # Reti Opening
    ["b2b3", "e7e5", "c1b2", "b8c6", "e2e3", "g8f6", "f1b5", "f8d6"],  # Nimzowitsch-Larsen
]


@dataclass
class PositionMetadata:
    fen: str
    ply: int
    material_balance: int
    phase: float
    phase_name: str
    legal_moves_count: int
    source: str


class PositionReservoir:
    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)

    def generate_opening_positions(self) -> List[str]:
        """
        Generates diverse positions along standard opening lines.
        """
        positions = []
        for line in OPENING_LINES:
            board = chess.Board()
            for move_uci in line:
                try:
                    move = chess.Move.from_uci(move_uci)
                    if move in board.legal_moves:
                        board.push(move)
                        positions.append(board.fen())
                except Exception:
                    break
        return positions

    def sample_game_trajectory(self, max_plies: int = 60) -> List[str]:
        """
        Generates a plausible game trajectory starting from an opening line
        followed by semi-random plausible moves (captures/checks preferred).
        """
        board = chess.Board()
        # Pick a random opening prefix
        line = self.rng.choice(OPENING_LINES)
        prefix_len = self.rng.randint(2, min(len(line), 8))
        for move_uci in line[:prefix_len]:
            move = chess.Move.from_uci(move_uci)
            if move in board.legal_moves:
                board.push(move)

        positions = [board.fen()]

        # Continue game
        for _ in range(max_plies - prefix_len):
            if board.is_game_over():
                break

            legal_moves = list(board.legal_moves)
            if not legal_moves:
                break

            # Plausible bias: captures, checks, or forward piece developments
            tactical_moves = [m for m in legal_moves if board.is_capture(m) or board.gives_check(m)]
            if tactical_moves and self.rng.random() < 0.65:
                move = self.rng.choice(tactical_moves)
            else:
                move = self.rng.choice(legal_moves)

            board.push(move)
            positions.append(board.fen())

        return positions

    def sample_diverse_seed_positions(self, count: int = 200) -> List[str]:
        """
        Samples a balanced collection of seed positions across game phases.
        """
        positions_set = set()
        
        # 1. Opening lines
        for fen in self.generate_opening_positions():
            positions_set.add(fen)

        # 2. Game trajectories
        while len(positions_set) < count:
            traj = self.sample_game_trajectory(max_plies=self.rng.randint(15, 60))
            for fen in traj:
                positions_set.add(fen)
                if len(positions_set) >= count:
                    break

        return list(positions_set)[:count]

    @staticmethod
    def extract_metadata(fen: str, source: str = "sampler") -> PositionMetadata:
        board = chess.Board(fen)
        phase = calculate_phase(board)
        mat = calculate_material_balance(board)
        return PositionMetadata(
            fen=fen,
            ply=board.ply(),
            material_balance=mat,
            phase=phase,
            phase_name=get_phase_name(phase),
            legal_moves_count=board.legal_moves.count(),
            source=source,
        )
