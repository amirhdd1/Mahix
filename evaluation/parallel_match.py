"""
High-Throughput Parallel Tournament Runner for EvilTwin (Mahix).
Runs fixed-node games in parallel across CPU cores with strict color reversal.
"""

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import math
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from typing import Dict, List, Optional, Tuple
import chess
import chess.pgn

from engine.search.alpha_beta import SearchEngine
from engine.evaluation.neural_evaluator import NeuralEvaluator
from neural.value.small_value_net import SmallValueNet
from evaluation.match import STANDARD_TEST_SUITE, compute_elo_diff, MatchStats

# Additional opening test suite to allow up to 200+ distinct opening variations
EXPANDED_TEST_SUITE = STANDARD_TEST_SUITE + [
    # English Opening
    "rnbqkbnr/pppppppp/8/8/2P5/8/PP1PPPPP/RNBQKBNR b KQkq - 0 1",
    # Reti Opening
    "rnbqkbnr/pppppppp/8/8/8/5N2/PPPPPPPP/RNBQKB1R b KQkq - 1 1",
    # King's Indian setup
    "rnbqkb1r/pppppp1p/5np1/8/2PP4/8/PP2PPPP/RNBQKBNR w KQkq - 0 3",
    # Dutch Defense
    "rnbqkbnr/ppppp1pp/8/5p2/3P4/8/PPP1PPPP/RNBQKBNR w KQkq - 0 2",
    # Nimzo-Indian setup
    "rnbqk2r/pppp1ppp/4pn2/8/1bPP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 2 4",
    # Scandinavian Defense
    "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
    # Alekhine Defense
    "rnbqkb1r/pppppppp/5n2/4P3/8/8/PPPP1PPP/RNBQKBNR b KQkq - 0 2",
    # Pirc Defense
    "rnbqkb1r/ppp1pp1p/3p1np1/8/3PP3/2N5/PPP2PPP/R1BQKBNR w KQkq - 0 4",
    # Grunfeld Defense setup
    "rnbqkb1r/ppp1pp1p/5np1/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 0 4",
    # Benoni Defense setup
    "rnbqkb1r/pp1p1ppp/4pn2/2pP4/2P5/8/PP2PPPP/RNBQKBNR w KQkq - 0 4",
    # Sicilian Najdorf
    "rnbqkb1r/pp2pppp/3p1n2/8/3NP3/8/PPP2PPP/RNBQKB1R w KQkq - 1 5",
    # Sicilian Dragon
    "rnbqk2r/pp2ppbp/3p1np1/8/3NP3/2N5/PPP1BPPP/R1BQK2R w KQkq - 2 6",
    # Ruy Lopez Closed
    "r1bqk2r/1ppp1ppp/p1n2n2/4p3/B3P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 2 5",
    # French Winawer
    "rnbqk1nr/ppp2ppp/4p3/3p4/1b1PP3/2N5/PPP2PPP/R1BQKBNR w KQkq - 2 4",
    # Caro-Kann Classical
    "rnbqkbnr/pp2pppp/2p5/3p4/3PP3/8/PPP2PPP/RNBQKBNR w KQkq - 0 3",
    # Queen's Gambit Declined
    "rnbqkb1r/ppp2ppp/4pn2/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 2 4",
    # Slav Defense
    "rnbqkb1r/pp2pppp/2p2n2/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 2 4",
    # King's Indian Mar del Plata
    "rnbq1rk1/ppp1ppbp/3p1np1/8/2PPP3/2N2N2/PP2BPPP/R1BQK2R b KQ - 1 6",
    # Scotch Game
    "r1bqkbnr/pppp1ppp/2n5/4p3/3PP3/5N2/PPP2PPP/RNBQKB1R b KQkq - 0 3",
    # Giuoco Piano
    "r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    # Four Knights Game
    "r1bqkb1r/pppp1ppp/2n2n2/4p3/4P3/2N2N2/PPPP1PPP/R1BQKB1R w KQkq - 4 4",
    # Vienna Game
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/2N5/PPPP1PPP/R1BQKBNR w KQkq - 2 3",
    # King's Gambit
    "rnbqkbnr/pppp1ppp/8/4p3/4PP2/8/PPPP2PP/RNBQKBNR b KQkq - 0 2",
    # Benko Gambit
    "rnbqkb1r/p2ppppp/5n2/1ppP4/2P5/8/PP2PPPP/RNBQKBNR w KQkq - 0 4",
]


def load_evaluator(model_path: str):
    import torch
    from neural.value.small_value_net import SmallValueNet
    from neural.recurrent.dlr_net import DLRNetwork
    from neural.recurrent.feedforward_baseline import FeedForwardBaseline
    from engine.evaluation.neural_evaluator import NeuralEvaluator
    from engine.evaluation.dlr_evaluator import DLREvaluator
    from engine.search.grounded_adaptive_search import GroundedAdaptiveEvaluator
    from engine.adaptive.compute_allocator import AdaptiveEvaluator

    # Parse prefix if present (e.g. "gas_full:path/to/model.pt")
    spec = None
    actual_path = model_path
    if ":" in model_path:
        parts = model_path.split(":", 1)
        # Handle drive letters like "c:" vs prefix "gas_full:c:\..."
        if len(parts[0]) > 1:
            spec = parts[0].lower()
            actual_path = parts[1]

    if not os.path.exists(actual_path):
        # Fallback for distributed workers running in temporary or different directories
        base_name = os.path.basename(actual_path)
        found_path = None
        for root, _, files in os.walk(REPO_ROOT):
            if base_name in files:
                found_path = os.path.join(root, base_name)
                break
        if found_path and os.path.exists(found_path):
            actual_path = found_path

    state = torch.load(actual_path, map_location="cpu")
    if "recurrent_block.dense1.weight" in state:
        m = DLRNetwork()
        m.load_state_dict(state)
        m.eval()

        from engine.search.grounded_adaptive_search import UncertaintyRouter
        from engine.search.efficient_grounded_search import EfficientGroundedEvaluator

        if spec in ("egs", "egs_full", "efficient_grounded") or "egs_full" in model_path.lower():
            return EfficientGroundedEvaluator(m, enable_verifier=True)
        elif spec in ("tactical_adaptive", "egs_no_verif", "egs_no_verifier") or "tactical_adaptive" in model_path.lower():
            return EfficientGroundedEvaluator(m, enable_verifier=False, tactical_only_adaptive=True)
        elif spec in ("gas", "gas_full") or "gas_full" in model_path.lower():
            return GroundedAdaptiveEvaluator(m, enable_verifier=True)
        elif spec in ("gas_no_verif", "gas_no_verifier") or "no_verifier" in model_path.lower():
            return GroundedAdaptiveEvaluator(m, enable_verifier=False)
        elif spec in ("gas_tactical", "tactical"):
            return GroundedAdaptiveEvaluator(m, router=UncertaintyRouter(mode="tactical"), enable_verifier=True)
        elif spec in ("gas_uncertainty", "uncertainty"):
            return GroundedAdaptiveEvaluator(m, router=UncertaintyRouter(mode="uncertainty"), enable_verifier=True)
        elif spec in ("gas_random", "random"):
            return GroundedAdaptiveEvaluator(m, router=UncertaintyRouter(mode="random"), enable_verifier=True)
        elif spec in ("t1", "dlr_t1") or "t1" in model_path.lower():
            return DLREvaluator(m, thought_steps=1)
        elif spec in ("t2", "dlr_t2") or "t2" in model_path.lower():
            return DLREvaluator(m, thought_steps=2)
        elif spec in ("t4", "dlr_t4") or "t4" in model_path.lower():
            return DLREvaluator(m, thought_steps=4)
        elif spec in ("t8", "dlr_t8") or "t8" in model_path.lower():
            return DLREvaluator(m, thought_steps=8)
        else:
            return GroundedAdaptiveEvaluator(m, enable_verifier=True)
    elif "stacked_layers.0.1.weight" in state:
        m = FeedForwardBaseline()
        m.load_state_dict(state)
        m.eval()
        return NeuralEvaluator(m)
    else:
        m = SmallValueNet()
        m.load_state_dict(state)
        m.eval()
        return NeuralEvaluator(m)


def _worker_play_paired_game(
    args: Tuple[str, str, str, int, int]
) -> Tuple[int, int, str, str, int, int]:
    """
    Worker function to play 2 games on the same start_fen with colors swapped.
    args: (model_path_a, model_path_b, start_fen, fixed_nodes, max_moves)
    Returns: (outcome1_code, outcome2_code, pgn1, pgn2, plies1, plies2)
    outcome_code: 1 = Engine A won, 2 = Engine B won, 0 = Draw
    """
    model_path_a, model_path_b, start_fen, fixed_nodes, max_moves = args

    # Initialize models and engines inside worker process
    eval_a = load_evaluator(model_path_a)
    eng_a = SearchEngine(evaluator=eval_a)

    eval_b = load_evaluator(model_path_b)
    eng_b = SearchEngine(evaluator=eval_b)

    def play_one_game(eng_white: SearchEngine, eng_black: SearchEngine, white_is_a: bool) -> Tuple[int, int, str]:
        board = chess.Board(start_fen)
        game = chess.pgn.Game()
        game.headers["White"] = "Engine A" if white_is_a else "Engine B"
        game.headers["Black"] = "Engine B" if white_is_a else "Engine A"
        if start_fen != chess.STARTING_FEN:
            game.headers["SetUp"] = "1"
            game.headers["FEN"] = start_fen

        node = game
        moves_count = 0

        while moves_count < max_moves:
            if board.is_checkmate():
                break
            if (
                board.is_stalemate()
                or board.is_insufficient_material()
                or board.is_fivefold_repetition()
                or board.is_seventyfive_moves()
            ):
                break
            if moves_count >= 30 and board.can_claim_threefold_repetition():
                break

            curr_eng = eng_white if board.turn == chess.WHITE else eng_black
            res = curr_eng.search(board, max_depth=12, max_nodes=fixed_nodes)

            if res.best_move is None or res.best_move not in board.legal_moves:
                legal = list(board.legal_moves)
                if not legal:
                    break
                move = legal[0]
            else:
                move = res.best_move

            node = node.add_variation(move)
            board.push(move)
            moves_count += 1

        if board.is_checkmate():
            # Side that just moved won
            white_won = board.turn == chess.BLACK
            if white_is_a:
                outcome = 1 if white_won else 2
            else:
                outcome = 2 if white_won else 1
            game.headers["Result"] = "1-0" if white_won else "0-1"
        else:
            outcome = 0
            game.headers["Result"] = "1/2-1/2"

        return outcome, moves_count, str(game)

    # Game 1: A is White, B is Black
    out1, plies1, pgn1 = play_one_game(eng_a, eng_b, white_is_a=True)
    # Game 2: B is White, A is Black
    out2, plies2, pgn2 = play_one_game(eng_b, eng_a, white_is_a=False)

    return out1, out2, pgn1, pgn2, plies1, plies2


class ParallelMatchRunner:
    def __init__(
        self,
        model_path_a: str,
        model_path_b: str,
        fixed_nodes: int = 150,
        max_moves: int = 70,
        num_workers: Optional[int] = None,
        test_positions: Optional[List[str]] = None,
    ):
        self.model_path_a = model_path_a
        self.model_path_b = model_path_b
        self.fixed_nodes = fixed_nodes
        self.max_moves = max_moves
        self.num_workers = num_workers or min(7, max(1, (os.cpu_count() or 4) - 1))
        self.test_positions = test_positions

    def run_match(
        self,
        num_games: int = 200,
        test_positions: Optional[List[str]] = None,
    ) -> MatchStats:
        positions_pool = test_positions or self.test_positions or EXPANDED_TEST_SUITE
        # We need num_games // 2 paired matchups
        num_pairs = max(1, num_games // 2)

        tasks = []
        for i in range(num_pairs):
            fen = positions_pool[i % len(positions_pool)]
            tasks.append((self.model_path_a, self.model_path_b, fen, self.fixed_nodes, self.max_moves))

        wins_a = 0
        wins_b = 0
        draws = 0
        completed_games = 0

        print(
            f"[Parallel Match] Running {num_pairs * 2} games across {self.num_workers} worker processes "
            f"({self.fixed_nodes} nodes/move)..."
        )

        with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
            futures = [executor.submit(_worker_play_paired_game, t) for t in tasks]
            for fut in as_completed(futures):
                out1, out2, pgn1, pgn2, plies1, plies2 = fut.result()

                for out in (out1, out2):
                    completed_games += 1
                    if out == 1:
                        wins_a += 1
                    elif out == 2:
                        wins_b += 1
                    else:
                        draws += 1

                if completed_games % 40 == 0 or completed_games == len(tasks) * 2:
                    sc_a = wins_a + 0.5 * draws
                    sc_b = wins_b + 0.5 * draws
                    print(
                        f"  [{completed_games:03d}/{len(tasks) * 2} games] "
                        f"Engine A: {wins_a}W ({sc_a:.1f}pts) | Engine B: {wins_b}W ({sc_b:.1f}pts) | Draws: {draws}"
                    )

        score_a = wins_a + 0.5 * draws
        score_b = wins_b + 0.5 * draws
        elo, ci = compute_elo_diff(wins_a, wins_b, draws)

        return MatchStats(
            total_games=completed_games,
            wins_a=wins_a,
            wins_b=wins_b,
            draws=draws,
            score_a=score_a,
            score_b=score_b,
            elo_diff_b_vs_a=elo,
            elo_ci_95=ci,
        )
