"""
Engine Game Controller for EvilTwin (Mahix).
Manages chess board state, move history, evaluator loading,
threaded search execution, telemetry callbacks, and game mode logic.
"""

import os
import sys
import time
import threading
from typing import Optional, List, Dict, Callable, Any
import chess
import chess.pgn

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from engine.search.alpha_beta import SearchEngine, SearchResult
from engine.search.time_manager import TimeManager
from engine.search.efficient_grounded_search import EfficientGroundedEvaluator
from engine.evaluation.dlr_evaluator import DLREvaluator
from engine.evaluation.neural_evaluator import NeuralEvaluator
from engine.tt.transposition_table import TranspositionTable
from neural.recurrent.dlr_net import DLRNetwork
from neural.value.small_value_net import SmallValueNet


class MoveRecord:
    def __init__(self, move: chess.Move, san: str, fen_before: str, eval_score: Optional[int] = None):
        self.move = move
        self.san = san
        self.fen_before = fen_before
        self.eval_score = eval_score  # centipawns (from White's perspective)


class EngineGameController:
    """Controls game flow, threading, and engine interaction."""

    def __init__(self):
        self.board = chess.Board()
        self.history: List[MoveRecord] = []

        # Game mode: "human_vs_engine", "engine_vs_human", "human_vs_human", "engine_vs_engine"
        self.game_mode = "human_vs_engine"
        self.human_color = chess.WHITE

        # Engine settings
        self.default_model_path = os.path.join(
            PROJECT_ROOT, "experiments", "E002_dlr_and_evolutionary", "dlr_model.pt"
        )
        self.model_path = self.default_model_path
        self.evaluator_type = "egs_full"
        self.time_limit: float = 1.5      # seconds per move
        self.max_depth: int = 12          # search depth limit
        self.hash_size_mb: int = 64

        # Search components
        self.tt = TranspositionTable(size_power_of_two=16)
        self.evaluator = None
        self.search_engine: Optional[SearchEngine] = None
        self.is_evaluator_loaded = False
        self.evaluator_lock = threading.Lock()

        # Search execution state
        self.search_thread: Optional[threading.Thread] = None
        self.is_searching = False
        self.current_search_board: Optional[chess.Board] = None

        # Telemetry
        self.last_telemetry: Dict[str, Any] = {
            "depth": 0,
            "score": 0,
            "eval_white": 0.0,
            "nodes": 0,
            "nps": 0,
            "time_ms": 0,
            "pv": [],
            "pv_san": "",
            "is_mate": False,
            "mate_moves": 0,
        }

        # Event callbacks
        self.on_move_callback: Optional[Callable[[chess.Move, str], None]] = None
        self.on_telemetry_callback: Optional[Callable[[Dict[str, Any]], None]] = None
        self.on_status_callback: Optional[Callable[[str], None]] = None
        self.on_evaluator_loaded_callback: Optional[Callable[[], None]] = None

    def find_available_models(self) -> List[str]:
        """Finds all .pt model weights inside the repository."""
        models = []
        for root, _, files in os.walk(PROJECT_ROOT):
            for f in files:
                if f.endswith(".pt"):
                    rel = os.path.relpath(os.path.join(root, f), PROJECT_ROOT)
                    models.append(rel)
        return sorted(models)

    def load_evaluator_async(self, on_complete: Optional[Callable[[], None]] = None):
        """Loads engine model in background to keep GUI snappy."""
        def loader():
            self._init_evaluator()
            if on_complete:
                on_complete()
            if self.on_evaluator_loaded_callback:
                self.on_evaluator_loaded_callback()

        t = threading.Thread(target=loader, daemon=True)
        t.start()

    def _init_evaluator(self):
        with self.evaluator_lock:
            resolved_path = self.model_path
            if not os.path.isabs(resolved_path):
                resolved_path = os.path.join(PROJECT_ROOT, resolved_path)

            if not os.path.exists(resolved_path):
                alt = os.path.join(PROJECT_ROOT, os.path.basename(resolved_path))
                if os.path.exists(alt):
                    resolved_path = alt
                else:
                    for root, _, files in os.walk(PROJECT_ROOT):
                        if os.path.basename(resolved_path) in files:
                            resolved_path = os.path.join(root, os.path.basename(resolved_path))
                            break

            if self.evaluator_type == "baseline":
                base_model_path = os.path.join(
                    PROJECT_ROOT, "experiments", "E001_baseline_vs_adversarial", "model_b_adversarial.pt"
                )
                net = SmallValueNet()
                import torch
                net.load_state_dict(torch.load(base_model_path, map_location="cpu"))
                net.eval()
                self.evaluator = NeuralEvaluator(net)
            else:
                net = DLRNetwork(latent_dim=128, expansion_dim=256, default_steps=4)
                net.load_weights(resolved_path)
                net.eval()

                if self.evaluator_type == "dlr_t1":
                    self.evaluator = DLREvaluator(net, thought_steps=1)
                elif self.evaluator_type == "dlr_t4":
                    self.evaluator = DLREvaluator(net, thought_steps=4)
                elif self.evaluator_type == "tactical_adaptive":
                    self.evaluator = EfficientGroundedEvaluator(
                        net, enable_verifier=False, tactical_only_adaptive=True
                    )
                else:  # egs_full
                    self.evaluator = EfficientGroundedEvaluator(net, enable_verifier=True)

            self.search_engine = SearchEngine(evaluator=self.evaluator, tt=self.tt)
            self.is_evaluator_loaded = True

    def set_evaluator_config(self, evaluator_type: str, model_path: Optional[str] = None):
        """Switches evaluator type or model path and reloads evaluator."""
        self.stop_search()
        self.evaluator_type = evaluator_type
        if model_path:
            self.model_path = model_path
        self.load_evaluator_async()

    def new_game(self, fen: Optional[str] = None):
        """Starts a fresh game from starting position or custom FEN."""
        self.stop_search()
        self.tt.clear()
        if fen:
            self.board = chess.Board(fen)
        else:
            self.board = chess.Board()
        self.history.clear()
        self.last_telemetry = {
            "depth": 0,
            "score": 0,
            "eval_white": 0.0,
            "nodes": 0,
            "nps": 0,
            "time_ms": 0,
            "pv": [],
            "pv_san": "",
            "is_mate": False,
            "mate_moves": 0,
        }
        self._check_engine_turn()

    def set_fen(self, fen: str) -> bool:
        """Sets a custom FEN position."""
        try:
            b = chess.Board(fen)
            self.stop_search()
            self.board = b
            self.history.clear()
            self._check_engine_turn()
            return True
        except Exception:
            return False

    def is_engine_turn(self) -> bool:
        """Checks if the engine should move based on current game mode and board turn."""
        if self.board.is_game_over():
            return False
        if self.game_mode == "human_vs_engine":
            return self.board.turn != self.human_color
        elif self.game_mode == "engine_vs_human":
            return self.board.turn == self.human_color
        elif self.game_mode == "engine_vs_engine":
            return True
        elif self.game_mode == "human_vs_human":
            return False
        return False

    def make_human_move(self, move: chess.Move) -> bool:
        """Executes a move played by the human."""
        if self.is_searching:
            return False
        if move not in self.board.legal_moves:
            return False

        fen_before = self.board.fen()
        san = self.board.san(move)
        self.board.push(move)
        self.history.append(MoveRecord(move, san, fen_before))

        # Quick static evaluation for immediate eval bar responsiveness
        self.update_static_evaluation()

        if self.on_move_callback:
            self.on_move_callback(move, san)

        self._check_engine_turn()
        return True

    def update_static_evaluation(self):
        """Computes quick static evaluation for immediate UI response."""
        if not self.is_evaluator_loaded or self.evaluator is None:
            return
        try:
            score = self.evaluator.evaluate(self.board)
            eval_white = (score if self.board.turn == chess.WHITE else -score) / 100.0
            self.last_telemetry["eval_white"] = round(eval_white, 2)
            if self.on_telemetry_callback:
                self.on_telemetry_callback(self.last_telemetry)
        except Exception:
            pass

    def undo_move(self) -> bool:
        """
        Takes back the last move(s).
        If playing against the engine, takes back 2 plies (both engine and human move).
        If human vs human or only 1 ply exists, takes back 1 ply.
        """
        self.stop_search()
        if not self.history:
            return False

        plies_to_undo = 1
        if self.game_mode in ("human_vs_engine", "engine_vs_human"):
            # If it's human's turn now, undoing requires popping engine move + human move
            is_human_turn = not self.is_engine_turn()
            if is_human_turn and len(self.history) >= 2:
                plies_to_undo = 2

        for _ in range(plies_to_undo):
            if self.history:
                self.board.pop()
                self.history.pop()

        self.update_static_evaluation()
        return True

    def stop_search(self):
        """Immediately halts active engine search."""
        if self.search_engine:
            self.search_engine.stop()
        if self.search_thread and self.search_thread.is_alive():
            self.search_thread.join(timeout=1.0)
        self.is_searching = False

    def trigger_engine_move(self):
        """Forces the engine to move now, regardless of game mode."""
        if not self.board.is_game_over() and not self.is_searching:
            self._start_search()

    def _check_engine_turn(self):
        if self.is_engine_turn() and not self.is_searching:
            self._start_search()

    def _info_callback(self, **kwargs):
        """Translates search info into GUI telemetry dict."""
        depth = kwargs.get("depth", 0)
        score = kwargs.get("score", 0)
        nodes = kwargs.get("nodes", 0)
        nps = kwargs.get("nps", 0)
        time_ms = kwargs.get("time_ms", 0)
        pv = kwargs.get("pv", [])

        is_mate = abs(score) >= 29000
        mate_moves = 0
        if is_mate:
            mate_plies = 30000 - abs(score)
            mate_moves = (mate_plies + 1) // 2
            if score < 0:
                mate_moves = -mate_moves

        # Negamax score perspective: score is relative to side to move at root!
        turn_multiplier = 1 if self.board.turn == chess.WHITE else -1
        eval_white = (score * turn_multiplier) / 100.0

        # Construct SAN PV string
        pv_san_list = []
        sim_board = self.board.copy()
        for mv in pv[:6]:
            if mv in sim_board.legal_moves:
                pv_san_list.append(sim_board.san(mv))
                sim_board.push(mv)
            else:
                break
        pv_san_str = " ".join(pv_san_list)

        self.last_telemetry = {
            "depth": depth,
            "score": score,
            "eval_white": round(eval_white, 2),
            "nodes": nodes,
            "nps": nps,
            "time_ms": time_ms,
            "pv": [m.uci() for m in pv],
            "pv_san": pv_san_str,
            "is_mate": is_mate,
            "mate_moves": mate_moves,
        }

        if self.on_telemetry_callback:
            self.on_telemetry_callback(self.last_telemetry)

    def _start_search(self):
        if not self.is_evaluator_loaded or self.search_engine is None:
            # Evaluator not loaded yet; initialize on demand
            self._init_evaluator()

        if self.board.is_game_over():
            return

        def worker():
            self.is_searching = True
            if self.on_status_callback:
                self.on_status_callback("Engine is thinking...")

            search_board = self.board.copy()
            res = self.search_engine.search(
                search_board,
                max_depth=self.max_depth,
                time_limit=self.time_limit,
                info_callback=self._info_callback,
            )

            self.is_searching = False
            best = res.best_move
            if best is None or best not in self.board.legal_moves:
                legals = list(self.board.legal_moves)
                best = legals[0] if legals else None

            if best and not self.board.is_game_over():
                fen_before = self.board.fen()
                san = self.board.san(best)
                self.board.push(best)
                self.history.append(MoveRecord(best, san, fen_before, res.score))

                if self.on_move_callback:
                    self.on_move_callback(best, san)

                if self.on_status_callback:
                    self.on_status_callback("Ready")

                # If engine vs engine, trigger next move after short delay
                if self.game_mode == "engine_vs_engine" and not self.board.is_game_over():
                    time.sleep(0.3)
                    self._check_engine_turn()

        self.search_thread = threading.Thread(target=worker, daemon=True)
        self.search_thread.start()

    def get_game_status_text(self) -> str:
        """Returns human-readable game outcome or turn status."""
        if self.board.is_checkmate():
            winner = "Black" if self.board.turn == chess.WHITE else "White"
            return f"Checkmate! {winner} wins!"
        elif self.board.is_stalemate():
            return "Draw by Stalemate (1/2-1/2)"
        elif self.board.is_insufficient_material():
            return "Draw by Insufficient Material (1/2-1/2)"
        elif self.board.can_claim_threefold_repetition():
            return "Draw by Threefold Repetition (1/2-1/2)"
        elif self.board.can_claim_fifty_moves():
            return "Draw by 50-Move Rule (1/2-1/2)"
        elif self.board.is_check():
            turn_name = "White" if self.board.turn == chess.WHITE else "Black"
            return f"Check! {turn_name} to move"
        else:
            turn_name = "White" if self.board.turn == chess.WHITE else "Black"
            return f"{turn_name} to move"

    def export_pgn(self) -> str:
        """Generates PGN text for the current game."""
        game = chess.pgn.Game()
        game.headers["Event"] = "EvilTwin / Mahix Match"
        game.headers["Site"] = "Local GUI"
        game.headers["Date"] = time.strftime("%Y.%m.%d")
        game.headers["Round"] = "1"
        game.headers["White"] = "Human" if self.human_color == chess.WHITE else f"Mahix ({self.evaluator_type})"
        game.headers["Black"] = f"Mahix ({self.evaluator_type})" if self.human_color == chess.WHITE else "Human"

        if self.board.is_checkmate():
            game.headers["Result"] = "1-0" if self.board.turn == chess.BLACK else "0-1"
        elif self.board.is_game_over():
            game.headers["Result"] = "1/2-1/2"
        else:
            game.headers["Result"] = "*"

        node = game
        for rec in self.history:
            node = node.add_variation(rec.move)

        return str(game)
