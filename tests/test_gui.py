"""
Unit tests for EvilTwin (Mahix 1.0) GUI Suite.
Verifies EngineGameController and Web SVG generation.
"""

import unittest
import chess
from gui.engine_controller import EngineGameController


class TestGUISuite(unittest.TestCase):
    def setUp(self):
        self.controller = EngineGameController()

    def test_model_discovery(self):
        models = self.controller.find_available_models()
        self.assertIsInstance(models, list)
        self.assertTrue(len(models) > 0)
        # Should include dlr_model.pt or nnue models
        has_models = any(".bin" in m or ".pt" in m or ".onnx" in m for m in models)
        self.assertTrue(has_models)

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

    def test_web_piece_svg(self):
        import play
        piece = chess.Piece.from_symbol("N")
        svg = chess.svg.piece(piece, size=60)
        self.assertIn("<svg", svg)
        self.assertIn("</svg>", svg)


if __name__ == "__main__":
    unittest.main()

