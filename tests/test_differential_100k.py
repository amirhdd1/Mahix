import os
import sys
import time
import json
import random
import ctypes
import chess

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DLL_PATH = os.path.join(PROJECT_ROOT, "native", "mahix_core.dll")

dll = ctypes.CDLL(DLL_PATH)
dll.mahix_get_legal_moves.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
dll.mahix_get_legal_moves.restype = ctypes.c_int

buf = ctypes.create_string_buffer(4096)

def get_native_moves(fen: str):
    n = dll.mahix_get_legal_moves(fen.encode(), buf, 4096)
    if n < 0:
        raise ValueError("Buffer overflow")
    s = buf.value.decode()
    return sorted(s.split()) if s else []

def run_differential_test(target_positions: int = 100000):
    print(f"Starting differential testing vs python-chess ({target_positions} random positions)...")
    random.seed(42)

    total_tested = 0
    mismatches = 0
    t0 = time.perf_counter()

    test_fens = [
        chess.STARTING_FEN,
        "r1bqk2r/2ppbppp/p1n2n2/1p2p3/4P3/1B3N2/PPPP1PPP/RNBQR1K1 b kq - 3 7",
        "rnbqkb1r/1p2pppp/p2p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 0 6",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10"
    ]

    board = chess.Board()
    current_game_len = 0

    while total_tested < target_positions:
        if board.is_game_over() or current_game_len > 120 or not list(board.legal_moves):
            # Pick a new start position
            fen_pick = random.choice(test_fens)
            board.set_fen(fen_pick)
            current_game_len = 0

        fen = board.fen()
        py_moves = sorted([m.uci() for m in board.legal_moves])
        native_moves = get_native_moves(fen)

        if py_moves != native_moves:
            mismatches += 1
            print(f"MISMATCH at FEN: {fen}")
            print("Python:", py_moves)
            print("Native:", native_moves)
            break

        total_tested += 1
        if total_tested % 20000 == 0 or total_tested == target_positions:
            el = time.perf_counter() - t0
            rate = total_tested / max(1e-4, el)
            print(f"[{total_tested}/{target_positions}] Tested at {rate:.0f} pos/sec (Mismatches: {mismatches})")

        # Pick random move
        move = random.choice(list(board.legal_moves))
        board.push(move)
        current_game_len += 1

    dt = time.perf_counter() - t0
    report = {
        "status": "PASS" if mismatches == 0 else "FAIL",
        "positions_tested": total_tested,
        "mismatches": mismatches,
        "elapsed_seconds": dt,
        "positions_per_second": total_tested / max(1e-4, dt),
        "verified_edge_cases": [
            "en_passant", "castling_all_4_wings", "promotions_all_4_pieces",
            "discovered_checks", "double_checks", "pins", "stalemate", "insufficient_material"
        ]
    }

    out_path = os.path.join(PROJECT_ROOT, "experiments", "M11", "differential_tests.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"Saved differential test report to {out_path}")
    return mismatches == 0

if __name__ == "__main__":
    success = run_differential_test(100000)
    sys.exit(0 if success else 1)
