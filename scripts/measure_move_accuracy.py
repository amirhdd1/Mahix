import json
import chess
from engine.search.alpha_beta import SearchEngine
from engine.evaluation.neural_evaluator import NeuralEvaluator
from neural.value.small_value_net import SmallValueNet

def test_move_accuracy(model_path: str, benchmark_path: str, fixed_nodes: int = 150) -> dict:
    model = SmallValueNet()
    model.load_weights(model_path)
    engine = SearchEngine(evaluator=NeuralEvaluator(model))

    with open(benchmark_path, "r", encoding="utf-8") as f:
        positions = json.load(f)

    correct_top1 = 0
    total = 0

    for item in positions:
        fen = item["fen"]
        oracle_best = item["deep_best_move"]
        if not oracle_best:
            continue

        board = chess.Board(fen)
        res = engine.search(board, max_depth=8, max_nodes=fixed_nodes)
        if res.best_move and res.best_move.uci() == oracle_best:
            correct_top1 += 1
        total += 1

    return {
        "total": total,
        "correct": correct_top1,
        "accuracy_pct": (correct_top1 / max(1, total)) * 100,
    }

if __name__ == "__main__":
    for tag, b_path in [("Tactical Suite", "data/validation/val_tactical.json"), ("Forged Suite", "data/validation/val_forged.json")]:
        acc_base = test_move_accuracy("experiments/E001_1_robustness_replication/model_N1400_base.pt", b_path)
        acc_adv = test_move_accuracy("experiments/E001_1_robustness_replication/model_N1400_adv.pt", b_path)
        print(f"[{tag}]")
        print(f"  N=1400 Baseline:    {acc_base['correct']}/{acc_base['total']} ({acc_base['accuracy_pct']:.1f}%)")
        print(f"  N=1400 Adversarial: {acc_adv['correct']}/{acc_adv['total']} ({acc_adv['accuracy_pct']:.1f}%)")
