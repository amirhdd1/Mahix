"""
Unit Tests for Sprint 1 of EvilTwin (Mahix).
"""

import unittest
import chess
import torch

from engine.board.representation import (
    calculate_phase,
    calculate_material_balance,
    board_to_feature_vector,
    cp_to_win_prob,
    win_prob_to_cp,
)
from engine.tt.transposition_table import TranspositionTable, FLAG_EXACT
from engine.evaluation.classical import ClassicalEvaluator
from engine.search.alpha_beta import SearchEngine
from engine.evaluators import StockfishOracle
from forger.lie_detector import GapCalculator
from forger.plausibility import PlausibilityFilter
from neural.encoder.board_encoder import BoardEncoder
from neural.value.small_value_net import SmallValueNet
from engine.evaluation.neural_evaluator import NeuralEvaluator


class TestSprint1(unittest.TestCase):
    def test_board_representation(self):
        board = chess.Board()
        phase = calculate_phase(board)
        self.assertAlmostEqual(phase, 1.0, places=2)
        mat = calculate_material_balance(board)
        self.assertEqual(mat, 0)
        feat = board_to_feature_vector(board)
        self.assertEqual(feat.shape, (773,))
        self.assertEqual(feat[768], 1.0)  # White to move

    def test_win_prob_conversion(self):
        p_even = cp_to_win_prob(0.0)
        self.assertAlmostEqual(p_even, 0.5, places=2)
        cp_back = win_prob_to_cp(0.5)
        self.assertAlmostEqual(cp_back, 0.0, places=1)

    def test_transposition_table(self):
        tt = TranspositionTable(size_power_of_two=10)
        board = chess.Board()
        key = tt.get_hash(board)
        tt.store(key, depth=4, flag=FLAG_EXACT, value=50, best_move=chess.Move.from_uci("e2e4"))
        val, move = tt.probe(key, depth=4, alpha=-1000, beta=1000)
        self.assertEqual(val, 50)
        self.assertEqual(move, chess.Move.from_uci("e2e4"))

    def test_classical_evaluator(self):
        evaluator = ClassicalEvaluator()
        board = chess.Board()
        score = evaluator.evaluate(board)
        self.assertIsInstance(score, int)

    def test_search_engine_fixed_nodes(self):
        evaluator = ClassicalEvaluator()
        engine = SearchEngine(evaluator=evaluator)
        board = chess.Board()
        res = engine.search(board, max_depth=6, max_nodes=300)
        self.assertIsNotNone(res.best_move)
        self.assertGreaterEqual(res.nodes, 300)

    def test_small_value_net(self):
        model = SmallValueNet()
        board = chess.Board()
        p = model.predict_win_prob(board)
        self.assertGreaterEqual(p, 0.0)
        self.assertLessEqual(p, 1.0)
        evaluator = NeuralEvaluator(model)
        score = evaluator.evaluate(board)
        self.assertIsInstance(score, int)

    def test_plausibility_and_lie_detector(self):
        filter_ = PlausibilityFilter()
        p1 = filter_.move_plausibility(eval_move_cp=0.0, eval_best_cp=0.0)
        self.assertAlmostEqual(p1, 1.0)
        p_bad = filter_.move_plausibility(eval_move_cp=-200.0, eval_best_cp=0.0)
        self.assertLess(p_bad, 0.5)

    def test_stockfish_oracle(self):
        with StockfishOracle() as oracle:
            board = chess.Board()
            res = oracle.evaluate(board, depth=4)
            self.assertIsNotNone(res.best_move)
            self.assertIsInstance(res.score_cp, float)


if __name__ == "__main__":
    unittest.main()
