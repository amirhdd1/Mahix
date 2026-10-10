"""
Fixed-Node Engine Match Runner & Tournament Evaluation for EvilTwin (Mahix).
Conducts fair head-to-head matches between engines at strictly controlled fixed-node budgets.
"""

from dataclasses import dataclass
import math
import random
from typing import Dict, List, Optional, Tuple
import chess
from engine.search.alpha_beta import SearchEngine
from engine.evaluation.neural_evaluator import NeuralEvaluator
from neural.value.small_value_net import SmallValueNet

STANDARD_TEST_SUITE = [
    # 10 Diverse opening test positions (fen)
    chess.STARTING_FEN,
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",  # Open Game
    "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq c6 0 2",     # Sicilian
    "rnbqkbnr/pppp1ppp/4p3/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",       # French
    "rnbqkbnr/pp1ppppp/2p5/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",       # Caro-Kann
    "rnbqkb1r/pppppppp/5n2/8/3P4/8/PPP1PPPP/RNBQKBNR w KQkq - 1 2",       # Indian
    "rnbqkbnr/ppp1pppp/8/3p4/2PP4/8/PP2PPPP/RNBQKBNR b KQkq c3 0 2",     # Queen's Gambit
    "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQK2R b KQkq - 0 5", # Italian setup
    "rnbqkb1r/pp2pppp/3p1n2/2p5/3PP3/2N5/PPP2PPP/R1BQKBNR w KQkq - 0 4", # Sicilian Dragon setup
    "r1bqkbnr/ppp2ppp/2np4/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4",  # Scotch/Italian
]


@dataclass
class MatchStats:
    total_games: int
    wins_a: int
    wins_b: int
    draws: int
    score_a: float
    score_b: float
    elo_diff_b_vs_a: float
    elo_ci_95: float

    def summary(self, name_a: str = "Engine A (Normal)", name_b: str = "Engine B (Adversarial)") -> str:
        pct_b = (self.score_b / max(1, self.total_games)) * 100
        return (
            f"==========================================================\n"
            f"Fixed-Node Match Results ({self.total_games} games)\n"
            f"----------------------------------------------------------\n"
            f"{name_a}: {self.wins_a} wins ({self.score_a:.1f} pts)\n"
            f"{name_b}: {self.wins_b} wins ({self.score_b:.1f} pts) [{pct_b:.1f}%]\n"
            f"Draws: {self.draws}\n"
            f"Elo Advantage ({name_b} vs {name_a}): {self.elo_diff_b_vs_a:+.1f} ± {self.elo_ci_95:.1f} Elo\n"
            f"=========================================================="
        )


def compute_elo_diff(wins_a: int, wins_b: int, draws: int) -> Tuple[float, float]:
    total = wins_a + wins_b + draws
    if total == 0:
        return 0.0, 0.0

    score_b = (wins_b + 0.5 * draws) / total
    score_b_clamped = max(0.001, min(0.999, score_b))
    elo = -400.0 * math.log10(1.0 / score_b_clamped - 1.0)

    # 95% confidence interval via standard error of Bernoulli/multinomial
    variance = (
        wins_b * ((1.0 - score_b) ** 2)
        + draws * ((0.5 - score_b) ** 2)
        + wins_a * ((0.0 - score_b) ** 2)
    ) / (total * total)
    se = math.sqrt(max(1e-6, variance))
    ci = 1.96 * se * (400.0 / (math.log(10) * score_b_clamped * (1.0 - score_b_clamped)))
    return elo, ci


class MatchRunner:
    def __init__(
        self,
        engine_a: SearchEngine,
        engine_b: SearchEngine,
        fixed_nodes: int = 1000,
        max_moves_per_game: int = 100,
    ):
        self.engine_a = engine_a
        self.engine_b = engine_b
        self.fixed_nodes = fixed_nodes
        self.max_moves = max_moves_per_game

    def play_game(
        self,
        start_fen: str,
        engine_white: SearchEngine,
        engine_black: SearchEngine,
    ) -> Tuple[str, int]:
        """
        Plays a single game between two engines from start_fen.
        Returns ('white', 'black', or 'draw', move_count).
        """
        board = chess.Board(start_fen)
        moves_count = 0

        while moves_count < self.max_moves:
            if board.is_checkmate():
                return ("white" if board.turn == chess.BLACK else "black"), moves_count
            if board.is_stalemate() or board.is_insufficient_material() or board.is_fivefold_repetition() or board.is_seventyfive_moves():
                return "draw", moves_count
            if moves_count >= 30 and board.can_claim_threefold_repetition():
                return "draw", moves_count

            curr_engine = engine_white if board.turn == chess.WHITE else engine_black
            res = curr_engine.search(board, max_depth=12, max_nodes=self.fixed_nodes)
            
            if res.best_move is None or res.best_move not in board.legal_moves:
                legal = list(board.legal_moves)
                if not legal:
                    break
                move = legal[0]
            else:
                move = res.best_move

            board.push(move)
            moves_count += 1

        # Determine outcome
        if board.is_checkmate():
            return ("white" if board.turn == chess.BLACK else "black"), moves_count
        else:
            return "draw", moves_count

    def run_tournament(
        self,
        test_positions: Optional[List[str]] = None,
        repeat: int = 2,
    ) -> MatchStats:
        """
        Runs balanced tournament: each position played twice with swapped colors.
        """
        positions = test_positions or STANDARD_TEST_SUITE
        wins_a = 0
        wins_b = 0
        draws = 0

        game_idx = 0
        total_games = len(positions) * 2 * repeat

        print(f"[Match] Starting {total_games} fixed-node games ({self.fixed_nodes} nodes/move)...")

        for r in range(repeat):
            for fen in positions:
                # Game 1: A is White, B is Black
                game_idx += 1
                outcome1, plies1 = self.play_game(fen, self.engine_a, self.engine_b)
                if outcome1 == "white":
                    wins_a += 1
                    res_str = "Engine A won"
                elif outcome1 == "black":
                    wins_b += 1
                    res_str = "Engine B won"
                else:
                    draws += 1
                    res_str = "Draw"
                print(f"Game {game_idx:02d}/{total_games} (A=W, B=B, {plies1} plies): {res_str}")

                # Game 2: B is White, A is Black (Color reversal for strict fairness)
                game_idx += 1
                outcome2, plies2 = self.play_game(fen, self.engine_b, self.engine_a)
                if outcome2 == "white":
                    wins_b += 1
                    res_str = "Engine B won"
                elif outcome2 == "black":
                    wins_a += 1
                    res_str = "Engine A won"
                else:
                    draws += 1
                    res_str = "Draw"
                print(f"Game {game_idx:02d}/{total_games} (B=W, A=B, {plies2} plies): {res_str}")

        score_a = wins_a + 0.5 * draws
        score_b = wins_b + 0.5 * draws
        elo, ci = compute_elo_diff(wins_a, wins_b, draws)

        return MatchStats(
            total_games=total_games,
            wins_a=wins_a,
            wins_b=wins_b,
            draws=draws,
            score_a=score_a,
            score_b=score_b,
            elo_diff_b_vs_a=elo,
            elo_ci_95=ci,
        )
