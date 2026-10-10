import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from evaluation.external_match import ExternalMatchRunner, EngineConfig

def test_pilot_match():
    cfg_a = EngineConfig.stockfish_limited(name="Stockfish-1320", elo=1320)
    cfg_b = EngineConfig.mahix(name="Mahix-EGS", evaluator_type="egs_full")

    runner = ExternalMatchRunner(
        engine_a=cfg_a,
        engine_b=cfg_b,
        movetime_sec=0.1,  # 100 ms per move pilot
        max_moves=20,      # quick 20 moves pilot
        num_workers=2,
    )
    print("Running 4 pilot games...")
    stats, telem = runner.run_match(num_games=4)
    print("Stats:", stats)
    print("Telemetry:", telem)
    assert stats.total_games == 4, f"Expected 4 games, got {stats.total_games}"
    print(">>> PILOT EXTERNAL MATCH SUCCESSFUL! <<<")

if __name__ == "__main__":
    test_pilot_match()
