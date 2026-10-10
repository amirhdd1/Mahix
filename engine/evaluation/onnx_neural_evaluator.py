"""
ONNX Runtime-Accelerated Baseline Neural Evaluator for EvilTwin (Mahix).
Delivers compiled high-throughput inference for SmallValueNet.
"""

import os
from typing import Optional
import numpy as np
import chess
import onnxruntime as ort

from engine.evaluation.base import BaseEvaluator
from engine.board.representation import win_prob_to_cp
from engine.evaluation.onnx_dlr_evaluator import PIECE_OFFSETS


class ONNXNeuralEvaluator(BaseEvaluator):
    """
    Drop-in replacement for NeuralEvaluator(SmallValueNet) using ONNX Runtime.
    """
    def __init__(self, onnx_model_path: str, intra_threads: int = 1):
        self.onnx_model_path = onnx_model_path

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.intra_op_num_threads = intra_threads
        sess_options.inter_op_num_threads = 1
        sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        self.session = ort.InferenceSession(onnx_model_path, sess_options, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self._input_buffer = np.zeros((1, 773), dtype=np.float32)

    def _encode_into_buffer(self, board: chess.Board):
        buf = self._input_buffer[0]
        buf.fill(0.0)

        for sq, piece in board.piece_map().items():
            base = PIECE_OFFSETS.get((piece.piece_type, piece.color))
            if base is not None:
                buf[base + sq] = 1.0

        buf[768] = 1.0 if board.turn == chess.WHITE else -1.0
        buf[769] = 1.0 if board.has_kingside_castling_rights(chess.WHITE) else 0.0
        buf[770] = 1.0 if board.has_queenside_castling_rights(chess.WHITE) else 0.0
        buf[771] = 1.0 if board.has_kingside_castling_rights(chess.BLACK) else 0.0
        buf[772] = 1.0 if board.has_queenside_castling_rights(chess.BLACK) else 0.0

    def evaluate(self, board: chess.Board) -> int:
        if board.is_checkmate():
            return -30000
        if board.is_stalemate() or board.is_insufficient_material() or board.can_claim_draw():
            return 0

        self._encode_into_buffer(board)
        out = self.session.run(None, {self.input_name: self._input_buffer})
        p_white = float(out[0][0, 0])
        cp_white = win_prob_to_cp(p_white)
        return int(cp_white if board.turn == chess.WHITE else -cp_white)
