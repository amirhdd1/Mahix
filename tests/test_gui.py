"""
Unit tests for EvilTwin (Mahix 1.0) GUI Suite.
Verifies EngineGameController, ChessboardView, EvalBar, and Web API.
"""

import unittest
import tkinter as tk
import chess
from gui.engine_controller import EngineGameController
from gui.chessboard_view import ChessboardView
from gui.eval_bar import EvalBar
from gui.piece_renderer import PieceRenderer


class TestGUISuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = tk.Tk()
        cls.root.withdraw()

    @classmethod
    def tearDownClass(cls):
        cls.root.destroy()

    def setUp(self):
        self.controller = EngineGameController()

    def test_model_discovery(self):
        models = self.controller.find_available_models()
        self.assertIsInstance(models, list)
        self.assertTrue(len(models) > 0)
        # Should include dlr_model.pt
        has_dlr = any("dlr_model.pt" in m for m in models)
        self.assertTrue(has_dlr)

    def test_controller_moves_and_undo(self):
        self.controller.game_mode = "human_vs_human"
        self.controller.new_game()
        self.assertEqual(self.controller.board.fen(), chess.STARTING_FEN)

        # Make human move e2e4
        mv1 = chess.Move.from_uci("e2e4")
        success = self.controller.make_human_move(mv1)
        self.assertTrue(success)
        self.assertEqual(len(self.controller.history), 1)
        self.assertEqual(self.controller.history[0].san, "e4")

        # Make black move e7e5
        mv2 = chess.Move.from_uci("e7e5")
        success = self.controller.make_human_move(mv2)
        self.assertTrue(success)
        self.assertEqual(len(self.controller.history), 2)
        self.assertEqual(self.controller.history[1].san, "e5")

        # Test Undo
        undone = self.controller.undo_move()
        self.assertTrue(undone)
        self.assertEqual(len(self.controller.history), 1)
        self.assertEqual(self.controller.board.turn, chess.BLACK)

    def test_fen_and_pgn_export(self):
        self.controller.game_mode = "human_vs_human"
        self.controller.new_game()
        self.controller.make_human_move(chess.Move.from_uci("e2e4"))
        self.controller.make_human_move(chess.Move.from_uci("e7e5"))
        pgn_text = self.controller.export_pgn()
        self.assertIn("1. e4 e5", pgn_text)

        # Custom FEN
        fen = "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"
        success = self.controller.set_fen(fen)
        self.assertTrue(success)
        self.assertEqual(self.controller.board.fen(), fen)

    def test_eval_bar_math(self):
        bar = EvalBar(self.root, width=24, height=560)
        bar.set_evaluation(0.0)
        pct_equal = bar._calc_white_percentage()
        self.assertAlmostEqual(pct_equal, 0.5, places=2)

        bar.set_evaluation(5.0)
        pct_white_win = bar._calc_white_percentage()
        self.assertGreater(pct_white_win, 0.8)

        bar.set_evaluation(-5.0)
        pct_black_win = bar._calc_white_percentage()
        self.assertLess(pct_black_win, 0.2)

        bar.set_evaluation(0.0, is_mate=True, mate_moves=2)
        self.assertEqual(bar._calc_white_percentage(), 1.0)

    def test_chessboard_coords(self):
        cb = ChessboardView(self.root, square_size=70, flipped=False)
        sq_a1 = chess.A1
        x1, y1, x2, y2 = cb.square_to_screen_coords(sq_a1)
        self.assertEqual((x1, y1), (0, 7 * 70))
        self.assertEqual(cb.screen_coords_to_square(10, 7 * 70 + 10), sq_a1)

        # Flipped
        cb.flip_board()
        self.assertTrue(cb.flipped)
        x1_f, y1_f, _, _ = cb.square_to_screen_coords(sq_a1)
        self.assertEqual((x1_f, y1_f), (7 * 70, 0))

    def test_web_piece_svg(self):
        import play_web
        piece = chess.Piece.from_symbol("N")
        svg = chess.svg.piece(piece, size=60)
        self.assertIn("<svg", svg)
        self.assertIn("</svg>", svg)


if __name__ == "__main__":
    unittest.main()
