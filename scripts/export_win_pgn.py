import chess
import chess.pgn
from engine.search.alpha_beta import SearchEngine
from engine.evaluation.neural_evaluator import NeuralEvaluator
from neural.value.small_value_net import SmallValueNet
from evaluation.match import STANDARD_TEST_SUITE

# Load trained models
m_a = SmallValueNet()
m_a.load_weights("experiments/E001_baseline_vs_adversarial/model_a_normal.pt")
eng_a = SearchEngine(evaluator=NeuralEvaluator(m_a))

m_b = SmallValueNet()
m_b.load_weights("experiments/E001_baseline_vs_adversarial/model_b_adversarial.pt")
eng_b = SearchEngine(evaluator=NeuralEvaluator(m_b))

# Let's replay games where Engine B won: Game 2 (fen 0, B=White), Game 6 (fen 2, B=White), Game 9 (fen 4, A=White, B=Black), Game 18 (fen 8, B=White)
games_to_test = [
    (2, STANDARD_TEST_SUITE[0], eng_b, eng_a, "Engine B (Adversarial)", "Engine A (Normal)"),
    (6, STANDARD_TEST_SUITE[2], eng_b, eng_a, "Engine B (Adversarial)", "Engine A (Normal)"),
    (9, STANDARD_TEST_SUITE[4], eng_a, eng_b, "Engine A (Normal)", "Engine B (Adversarial)"),
    (12, STANDARD_TEST_SUITE[5], eng_b, eng_a, "Engine B (Adversarial)", "Engine A (Normal)"),
    (18, STANDARD_TEST_SUITE[8], eng_b, eng_a, "Engine B (Adversarial)", "Engine A (Normal)"),
]

for g_num, fen, white_eng, black_eng, white_name, black_name in games_to_test:
    board = chess.Board(fen)
    game = chess.pgn.Game()
    game.headers["Event"] = "EvilTwin E001 Tournament"
    game.headers["Site"] = "Mahix Fixed-Node Arena"
    game.headers["Round"] = str(g_num)
    game.headers["White"] = white_name
    game.headers["Black"] = black_name
    if fen != chess.STARTING_FEN:
        game.headers["SetUp"] = "1"
        game.headers["FEN"] = fen

    node = game
    moves_count = 0
    while moves_count < 80:
        if board.is_checkmate():
            game.headers["Result"] = "1-0" if board.turn == chess.BLACK else "0-1"
            break
        if board.is_stalemate() or board.is_insufficient_material() or board.is_fivefold_repetition():
            game.headers["Result"] = "1/2-1/2"
            break
        if moves_count >= 30 and board.can_claim_threefold_repetition():
            game.headers["Result"] = "1/2-1/2"
            break

        curr_engine = white_eng if board.turn == chess.WHITE else black_eng
        res = curr_engine.search(board, max_depth=12, max_nodes=150)
        mv = res.best_move if (res.best_move and res.best_move in board.legal_moves) else list(board.legal_moves)[0]

        node = node.add_variation(mv)
        board.push(mv)
        moves_count += 1

    if board.is_checkmate():
        game.headers["Result"] = "1-0" if board.turn == chess.BLACK else "0-1"
    elif "Result" not in game.headers:
        game.headers["Result"] = "1/2-1/2"

    print(f"=== Game {g_num} Result: {game.headers['Result']} ({moves_count} plies) ===")
    print(str(game))
    print("\n")
