import os
import sys
import chess

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from engine.evaluation.onnx_dlr_evaluator import ONNXDLRModel
from engine.evaluation.onnx_neural_evaluator import ONNXNeuralEvaluator
from engine.search.efficient_grounded_search import EfficientGroundedEvaluator
from neural.recurrent.dlr_net import DLRNetwork
from engine.evaluation.neural_evaluator import NeuralEvaluator
from neural.value.small_value_net import SmallValueNet
import torch

def test():
    t1_path = os.path.join(PROJECT_ROOT, "experiments/E009_compiled_inference_benchmark/onnx_models/dlr_t1.onnx")
    t4_path = os.path.join(PROJECT_ROOT, "experiments/E009_compiled_inference_benchmark/onnx_models/dlr_t4.onnx")
    multi_path = os.path.join(PROJECT_ROOT, "experiments/E009_compiled_inference_benchmark/onnx_models/dlr_multi.onnx")
    base_path = os.path.join(PROJECT_ROOT, "experiments/E009_compiled_inference_benchmark/onnx_models/baseline_value.onnx")

    onnx_dlr = ONNXDLRModel(t1_path, t4_path, multi_path)
    egs_onnx = EfficientGroundedEvaluator(onnx_dlr, enable_verifier=True)
    base_onnx = ONNXNeuralEvaluator(base_path)

    # PyTorch counterparts
    dlr_net = DLRNetwork(latent_dim=128, expansion_dim=256, default_steps=4)
    dlr_net.load_weights(os.path.join(PROJECT_ROOT, "experiments/E002_dlr_and_evolutionary/dlr_model.pt"))
    dlr_net.eval()
    egs_torch = EfficientGroundedEvaluator(dlr_net, enable_verifier=True)

    base_net = SmallValueNet()
    base_net.load_state_dict(torch.load(os.path.join(PROJECT_ROOT, "experiments/E001_baseline_vs_adversarial/model_b_adversarial.pt"), map_location="cpu"))
    base_net.eval()
    base_torch = NeuralEvaluator(base_net)

    test_fens = [
        chess.STARTING_FEN,
        "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
        "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7",
        "r1b1k2r/pppp1ppp/8/4q3/1bP5/2N1P3/PP3PPP/R1BQKB1R w KQkq - 0 9",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    ]

    print("Verifying Evaluation Parity across test positions:")
    for i, fen in enumerate(test_fens):
        b = chess.Board(fen)
        cp_egs_torch = egs_torch.evaluate(b)
        cp_egs_onnx = egs_onnx.evaluate(b)
        cp_base_torch = base_torch.evaluate(b)
        cp_base_onnx = base_onnx.evaluate(b)

        print(f"Position {i+1}:")
        print(f"  EGS:      PyTorch = {cp_egs_torch} cp | ONNX = {cp_egs_onnx} cp (delta = {abs(cp_egs_torch - cp_egs_onnx)} cp)")
        print(f"  Baseline: PyTorch = {cp_base_torch} cp | ONNX = {cp_base_onnx} cp (delta = {abs(cp_base_torch - cp_base_onnx)} cp)")
        assert abs(cp_egs_torch - cp_egs_onnx) <= 1, "EGS parity error > 1 cp!"
        assert abs(cp_base_torch - cp_base_onnx) <= 1, "Baseline parity error > 1 cp!"

    print("\nALL PARITY CHECKS PASSED: PyTorch and ONNX Runtime are numerically equivalent within <= 1 cp!")

if __name__ == "__main__":
    test()
