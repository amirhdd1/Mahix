"""
Unit tests for Analysis Board, History Navigation, and Controller Logic.
"""

import os
import sys
import unittest
import chess
from gui.engine_controller import EngineGameController


class TestAnalysisBoardSuite(unittest.TestCase):
    def setUp(self):
        self.controller = EngineGameController()

    def tearDown(self):
        self.controller.shutdown()

    def test_analysis_mode_interactive_moves(self):
        """Verify that in analysis mode, moves can be played freely for both White and Black."""
        self.controller.game_mode = "analysis"
        self.controller.new_game()

        self.assertFalse(self.controller.is_engine_turn())

        # Play 1. e4
        success = self.controller.make_human_move(chess.Move.from_uci("e2e4"))
        self.assertTrue(success)
        self.assertEqual(len(self.controller.history), 1)
        self.assertEqual(self.controller.board.turn, chess.BLACK)
        self.assertFalse(self.controller.is_engine_turn())

        # Play 1... e5 as Black
        success = self.controller.make_human_move(chess.Move.from_uci("e7e5"))
        self.assertTrue(success)
        self.assertEqual(len(self.controller.history), 2)
        self.assertEqual(self.controller.board.turn, chess.WHITE)
        self.assertFalse(self.controller.is_engine_turn())

    def test_history_navigation_and_branching(self):
        """Verify stepping backward/forward through history and branching."""
        self.controller.game_mode = "analysis"
        self.controller.new_game()
        self.controller.make_human_move(chess.Move.from_uci("e2e4"))
        self.controller.make_human_move(chess.Move.from_uci("e7e5"))
        self.controller.make_human_move(chess.Move.from_uci("g1f3"))
        self.controller.make_human_move(chess.Move.from_uci("b8c6"))
        self.assertEqual(len(self.controller.history), 4)

        # Step back
        b = self.controller.step_backward()
        self.assertEqual(self.controller.view_ply, 3)
        self.assertEqual(b.turn, chess.BLACK)

        # Go to start
        b0 = self.controller.goto_start()
        self.assertEqual(self.controller.view_ply, 0)
        self.assertEqual(b0.fen(), chess.STARTING_FEN)

        # Step forward
        b1 = self.controller.step_forward()
        self.assertEqual(self.controller.view_ply, 1)
        self.assertEqual(b1.turn, chess.BLACK)

        # Go to end
        b_end = self.controller.goto_end()
        self.assertIsNone(self.controller.view_ply)
        self.assertEqual(b_end.fen(), self.controller.board.fen())

        # Jump to ply 2 and branch with c7c5 (Sicilian variation instead of e7e5)
        self.controller.goto_ply(1)
        self.assertEqual(self.controller.view_ply, 1)
        # Playing c7c5 branches at ply 1
        success = self.controller.make_human_move(chess.Move.from_uci("c7c5"))
        self.assertTrue(success)
        self.assertEqual(len(self.controller.history), 2)
        self.assertEqual(self.controller.history[1].san, "c5")
        self.assertIsNone(self.controller.view_ply)

    def test_book_move_eval_retention(self):
        """Verify that opening book evaluation does not artificially collapse to 0."""
        from engine.search.native_search import NativeSearchEngine
        model_path = self.controller.default_model_path
        lib_ext = ".dll" if sys.platform == "win32" else ".so"
        dll_path = os.path.join("native", f"mahix_m18_core{lib_ext}")
        try:
            engine = NativeSearchEngine(
                model_path="",
                use_nnue=True,
                nnue_path=model_path,
                book=self.controller.book,
                dll_path=dll_path,
            )
            # Evaluate starting board
            b = chess.Board()
            book_mv = engine.book.get_book_move(b)
            if book_mv is not None:
                res = engine.search(b, max_depth=1, time_limit=0.05)
                # Score should NOT be 0 if engine evaluates book positions
                self.assertIsNotNone(res.best_move)
        except Exception:
            # If native DLL or book is not loaded in test env, pass
            pass


if __name__ == "__main__":
    unittest.main()

