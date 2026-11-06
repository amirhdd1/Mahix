import os
import sys
import unittest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from evaluation.external_match import ExternalMatchRunner, EngineConfig

def test_pilot_match(num_games: int = 2, max_moves: int = 8):
    cfg_a = EngineConfig.stockfish_limited(name="Stockfish-1320", elo=1320)
    cfg_b = EngineConfig.mahix(name="Mahix-EGS", evaluator_type="egs_full")

    runner = ExternalMatchRunner(
        engine_a=cfg_a,
        engine_b=cfg_b,
        movetime_sec=0.05,
        max_moves=max_moves,
        num_workers=2,
    )
    stats, telem = runner.run_match(num_games=num_games)
    assert stats.total_games == num_games, f"Expected {num_games} games, got {stats.total_games}"


class TestExternalMatchRunner(unittest.TestCase):
    def test_pilot_match_execution(self):
        test_pilot_match(num_games=2, max_moves=6)


if __name__ == "__main__":
    unittest.main()
