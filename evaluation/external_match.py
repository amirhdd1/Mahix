"""
Fixed-Time External Match Runner for EvilTwin (Mahix).
Orchestrates fixed-time matches between Mahix and external UCI engines (Stockfish 19)
or internal architecture variants under strict wall-clock time constraints.
"""

import os
import sys
import time
import math
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from concurrent.futures import ProcessPoolExecutor, as_completed
import chess
import chess.engine
import chess.pgn

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from evaluation.match import compute_elo_diff, MatchStats
from evaluation.parallel_match import EXPANDED_TEST_SUITE

STOCKFISH_BINARY = os.path.join(PROJECT_ROOT, "tools", "stockfish", "stockfish-windows-x86-64-universal.exe")
PYTHON_EXE = sys.executable
MAHIX_UCI_SCRIPT = os.path.join(PROJECT_ROOT, "mahix_uci.py")


@dataclass
class EngineConfig:
    name: str
    command: List[str]
    options: Dict[str, Any]

    @classmethod
    def mahix(cls, name: str, evaluator_type: str = "egs_full", hash_mb: int = 16) -> "EngineConfig":
        return cls(
            name=name,
            command=[PYTHON_EXE, MAHIX_UCI_SCRIPT],
            options={"EvaluatorType": evaluator_type, "Hash": hash_mb},
        )

    @classmethod
    def stockfish_limited(cls, name: str = "Stockfish-1320", elo: int = 1320, threads: int = 1, hash_mb: int = 16) -> "EngineConfig":
        return cls(
            name=name,
            command=[STOCKFISH_BINARY],
            options={"UCI_LimitStrength": True, "UCI_Elo": elo, "Threads": threads, "Hash": hash_mb},
        )

    @classmethod
    def stockfish_skill(cls, name: str = "Stockfish-Skill0", skill_level: int = 0, threads: int = 1, hash_mb: int = 16) -> "EngineConfig":
        return cls(
            name=name,
            command=[STOCKFISH_BINARY],
            options={"Skill Level": skill_level, "Threads": threads, "Hash": hash_mb},
        )


def _worker_play_external_pair(args: Tuple[EngineConfig, EngineConfig, str, float, int]) -> Tuple[int, int, Dict[str, Any]]:
    """
    Plays a paired game between Engine A and Engine B with strict color reversal.
    args: (cfg_a, cfg_b, fen, time_limit_sec, max_moves)
    returns: (out1, out2, telemetry_dict)
    out1: 1 = Engine A won, 2 = Engine B won, 0 = Draw
    out2: 1 = Engine A won, 2 = Engine B won, 0 = Draw
    """
    cfg_a, cfg_b, start_fen, time_sec, max_moves = args

    def play_one(white_cfg: EngineConfig, black_cfg: EngineConfig, white_is_a: bool) -> Tuple[int, int, List[float], List[float], str]:
        board = chess.Board(start_fen)
        game = chess.pgn.Game()
        game.headers["White"] = white_cfg.name
        game.headers["Black"] = black_cfg.name
        if start_fen != chess.STARTING_FEN:
            game.headers["SetUp"] = "1"
            game.headers["FEN"] = start_fen

        white_times = []
        black_times = []
        node = game
        moves_count = 0

        # Launch both engine subprocesses
        with chess.engine.SimpleEngine.popen_uci(white_cfg.command) as eng_w, \
             chess.engine.SimpleEngine.popen_uci(black_cfg.command) as eng_b:

            eng_w.configure(white_cfg.options)
            eng_b.configure(black_cfg.options)

            limit = chess.engine.Limit(time=time_sec)

            while moves_count < max_moves:
                if (
                    board.is_checkmate()
                    or board.is_stalemate()
                    or board.is_insufficient_material()
                    or board.can_claim_threefold_repetition()
                    or board.can_claim_fifty_moves()
                ):
                    break

                curr_eng = eng_w if board.turn == chess.WHITE else eng_b
                t0 = time.perf_counter()
                try:
                    res = curr_eng.play(board, limit)
                    move = res.move
                except Exception as e:
                    move = None

                elapsed_ms = (time.perf_counter() - t0) * 1000.0

                if board.turn == chess.WHITE:
                    white_times.append(elapsed_ms)
                else:
                    black_times.append(elapsed_ms)

                if move is None or move not in board.legal_moves:
                    legals = list(board.legal_moves)
                    if not legals:
                        break
                    move = legals[0]

                node = node.add_variation(move)
                board.push(move)
                moves_count += 1

        if board.is_checkmate():
            white_won = board.turn == chess.BLACK
            if white_is_a:
                outcome = 1 if white_won else 2
            else:
                outcome = 2 if white_won else 1
            game.headers["Result"] = "1-0" if white_won else "0-1"
        else:
            outcome = 0
            game.headers["Result"] = "1/2-1/2"

        return outcome, moves_count, white_times, black_times, str(game)

    # Game 1: A is White, B is Black
    out1, plies1, w_times1, b_times1, pgn1 = play_one(cfg_a, cfg_b, white_is_a=True)
    # Game 2: B is White, A is Black
    out2, plies2, w_times2, b_times2, pgn2 = play_one(cfg_b, cfg_a, white_is_a=False)

    times_a = w_times1 + b_times2
    times_b = b_times1 + w_times2

    telemetry = {
        "mean_time_a_ms": float(sum(times_a) / max(1, len(times_a))),
        "mean_time_b_ms": float(sum(times_b) / max(1, len(times_b))),
        "plies1": plies1,
        "plies2": plies2,
        "pgn1": pgn1,
        "pgn2": pgn2,
    }

    return out1, out2, telemetry


class ExternalMatchRunner:
    def __init__(
        self,
        engine_a: EngineConfig,
        engine_b: EngineConfig,
        movetime_sec: float = 0.3,
        max_moves: int = 70,
        num_workers: Optional[int] = None,
        test_positions: Optional[List[str]] = None,
    ):
        self.engine_a = engine_a
        self.engine_b = engine_b
        self.movetime_sec = movetime_sec
        self.max_moves = max_moves
        self.num_workers = num_workers or min(5, max(1, (os.cpu_count() or 4) - 1))
        self.test_positions = test_positions or EXPANDED_TEST_SUITE

    def run_match(self, num_games: int = 40) -> Tuple[MatchStats, Dict[str, Any]]:
        num_pairs = max(1, num_games // 2)
        tasks = []
        for i in range(num_pairs):
            fen = self.test_positions[i % len(self.test_positions)]
            tasks.append((self.engine_a, self.engine_b, fen, self.movetime_sec, self.max_moves))

        print(
            f"[Fixed-Time Match] Running {num_pairs * 2} games: {self.engine_a.name} vs {self.engine_b.name} "
            f"({self.movetime_sec * 1000:.0f} ms/move, {self.num_workers} workers)..."
        )

        wins_a = 0
        wins_b = 0
        draws = 0
        completed_games = 0
        all_times_a = []
        all_times_b = []

        with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
            futures = [executor.submit(_worker_play_external_pair, t) for t in tasks]
            for fut in as_completed(futures):
                out1, out2, telem = fut.result()
                all_times_a.append(telem["mean_time_a_ms"])
                all_times_b.append(telem["mean_time_b_ms"])

                for out in (out1, out2):
                    completed_games += 1
                    if out == 1:
                        wins_a += 1
                    elif out == 2:
                        wins_b += 1
                    else:
                        draws += 1

                if completed_games % 10 == 0 or completed_games == len(tasks) * 2:
                    sc_a = wins_a + 0.5 * draws
                    sc_b = wins_b + 0.5 * draws
                    print(
                        f"  [{completed_games:03d}/{len(tasks) * 2} games] "
                        f"{self.engine_a.name}: {wins_a}W ({sc_a:.1f}) | {self.engine_b.name}: {wins_b}W ({sc_b:.1f}) | Draws: {draws}",
                        flush=True,
                    )

        score_a = wins_a + 0.5 * draws
        score_b = wins_b + 0.5 * draws
        elo, ci = compute_elo_diff(wins_a, wins_b, draws)

        stats = MatchStats(
            total_games=completed_games,
            wins_a=wins_a,
            wins_b=wins_b,
            draws=draws,
            score_a=score_a,
            score_b=score_b,
            elo_diff_b_vs_a=elo,
            elo_ci_95=ci,
        )

        telemetry_summary = {
            "mean_movetime_a_ms": float(sum(all_times_a) / max(1, len(all_times_a))),
            "mean_movetime_b_ms": float(sum(all_times_b) / max(1, len(all_times_b))),
            "target_movetime_ms": self.movetime_sec * 1000.0,
        }

        return stats, telemetry_summary
