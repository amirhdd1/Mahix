import chess
from engine.search.alpha_beta import SearchEngine
from engine.evaluation.neural_evaluator import NeuralEvaluator
from neural.value.small_value_net import SmallValueNet

m_a = SmallValueNet()
m_a.load_weights("experiments/E001_baseline_vs_adversarial/model_a_normal.pt")
eng_a = SearchEngine(evaluator=NeuralEvaluator(m_a))

m_b = SmallValueNet()
m_b.load_weights("experiments/E001_baseline_vs_adversarial/model_b_adversarial.pt")
eng_b = SearchEngine(evaluator=NeuralEvaluator(m_b))

b = chess.Board()
moves = []
for i in range(50):
    eng = eng_a if b.turn == chess.WHITE else eng_b
    res = eng.search(b, max_depth=10, max_nodes=200)
    if res.best_move is None or res.best_move not in b.legal_moves:
        break
    moves.append(res.best_move.uci())
    b.push(res.best_move)
    if b.is_checkmate():
        print(f"Checkmate at ply {i+1}!")
        break
    if b.is_game_over():
        print(f"Game over at ply {i+1}. Outcome: {b.outcome()}")
        break

print(f"Total plies: {len(moves)}")
print("Moves:", " ".join(moves))
