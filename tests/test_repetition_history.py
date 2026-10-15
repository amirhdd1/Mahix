import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import chess
from engine.search.native_search import NativeSearchEngine, _dll

def test_repetition_tracking():
    print("Testing C API repetition detection...")
    moves_none = "e2e4 e7e5 g1f3 b8c6 f1c4"
    r_none = _dll.mahix_is_repetition(chess.STARTING_FEN.encode(), moves_none.encode(), 2)
    print("No repetition check:", r_none)
    assert r_none == 0, f"Expected 0, got {r_none}"

    # 1. Nf3 Nf6 2. Ng1 Ng8 (2nd occurrence of starting position)
    moves_rep2 = "g1f3 g8f6 f3g1 f6g8"
    r2 = _dll.mahix_is_repetition(chess.STARTING_FEN.encode(), moves_rep2.encode(), 2)
    r3 = _dll.mahix_is_repetition(chess.STARTING_FEN.encode(), moves_rep2.encode(), 3)
    print(f"After 2 occurrences: count=2 -> {r2}, count=3 -> {r3}")
    assert r2 == 1, f"Expected 1, got {r2}"
    assert r3 == 0, f"Expected 0, got {r3}"

    # 3. Nf3 Nf6 4. Ng1 Ng8 (3rd occurrence of starting position -> Threefold!)
    moves_rep3 = "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8"
    r3_actual = _dll.mahix_is_repetition(chess.STARTING_FEN.encode(), moves_rep3.encode(), 3)
    print(f"After 3 occurrences: count=3 -> {r3_actual}")
    assert r3_actual == 1, f"Expected 1, got {r3_actual}"

    print("Checking NativeSearchEngine with board.move_stack...")
    engine = NativeSearchEngine(search_policy="tactical_adaptive")
    
    # Create board with 2 repetitions
    board = chess.Board()
    for m in ["g1f3", "g8f6", "f3g1", "f6g8"]:
        board.push_san(m)
    
    res = engine.search(board, max_depth=6, time_limit=0.1)
    print(f"Search from repeated position: best_move={res.best_move}, score={res.score}, depth={res.depth}")
    # Nf3 would cause 3-fold repetition! White should NOT prefer repeating unless forced
    print("Move chosen:", res.best_move.uci())
    
    print("ALL TESTS PASSED SUCCESSFULLY!")

if __name__ == "__main__":
    test_repetition_tracking()
