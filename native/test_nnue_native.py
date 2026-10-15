#!/usr/bin/env python3
import ctypes
import os
import time
import chess

DLL_PATH = os.path.join(os.path.dirname(__file__), "mahix_m18_core.dll")
NNUE_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "mahix_nnue_v1.bin")

dll = ctypes.CDLL(DLL_PATH)

# Signatures
dll.mahix_load_nnue.argtypes = [ctypes.c_char_p]
dll.mahix_load_nnue.restype = ctypes.c_int

dll.mahix_evaluate_nnue.argtypes = [ctypes.c_char_p]
dll.mahix_evaluate_nnue.restype = ctypes.c_int

dll.mahix_create_engine.argtypes = [ctypes.c_char_p, ctypes.c_int]
dll.mahix_create_engine.restype = ctypes.c_void_p

dll.mahix_destroy_engine.argtypes = [ctypes.c_void_p]
dll.mahix_destroy_engine.restype = None

dll.mahix_set_use_nnue.argtypes = [ctypes.c_void_p, ctypes.c_int]
dll.mahix_set_use_nnue.restype = None

dll.mahix_get_use_nnue.argtypes = [ctypes.c_void_p]
dll.mahix_get_use_nnue.restype = ctypes.c_int

dll.mahix_search.argtypes = [
    ctypes.c_void_p,
    ctypes.c_char_p,
    ctypes.c_int,
    ctypes.c_uint64,
    ctypes.c_int,
    ctypes.c_char_p,
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_uint64)
]
dll.mahix_search.restype = ctypes.c_int

print("Loading NNUE into C++ engine...")
res = dll.mahix_load_nnue(NNUE_PATH.encode('utf-8'))
print("NNUE load result:", res)
assert res == 1, "Failed to load NNUE weights!"

start_fen = chess.STARTING_FEN
cp_start = dll.mahix_evaluate_nnue(start_fen.encode('utf-8'))
print(f"C++ NNUE Startpos eval: {cp_start} cp")

# Test queen up for White
w_up_fen = "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
cp_w_up = dll.mahix_evaluate_nnue(w_up_fen.encode('utf-8'))
print(f"C++ NNUE White up Queen: {cp_w_up} cp")

# Test queen up for Black
b_up_fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR b KQkq - 0 1"
cp_b_up = dll.mahix_evaluate_nnue(b_up_fen.encode('utf-8'))
print(f"C++ NNUE Black up Queen: {cp_b_up} cp")
assert cp_w_up == cp_b_up, "Must be perfectly symmetric!"

# Benchmark Speed: 50,000 evaluations
N = 50000
t0 = time.perf_counter()
fen_bytes = start_fen.encode('utf-8')
for _ in range(N):
    dll.mahix_evaluate_nnue(fen_bytes)
elapsed = time.perf_counter() - t0
rate = N / elapsed
print(f"\nSpeed: {N} evaluations in {elapsed:.3f}s ({rate:,.0f} evals/sec, {elapsed/N*1e6:.2f} us/eval)")

# Test search with NNUE enabled
engine = dll.mahix_create_engine(b"", 16)
dll.mahix_set_use_nnue(engine, 1)
assert dll.mahix_get_use_nnue(engine) == 1, "NNUE flag must be 1!"

best_move = ctypes.create_string_buffer(16)
score = ctypes.c_int()
depth = ctypes.c_int()
nodes = ctypes.c_uint64()

t0 = time.perf_counter()
dll.mahix_search(
    engine,
    start_fen.encode('utf-8'),
    8, # depth 8
    0,
    100, # 100ms
    best_move,
    ctypes.byref(score),
    ctypes.byref(depth),
    ctypes.byref(nodes)
)
elapsed = time.perf_counter() - t0
print(f"\nNNUE Search result:")
print(f"Best move: {best_move.value.decode('utf-8')}, Score: {score.value} cp, Depth: {depth.value}, Nodes: {nodes.value:,} in {elapsed*1000:.1f}ms ({nodes.value/elapsed:,.0f} nps)")

dll.mahix_destroy_engine(engine)
print("\nALL NATIVE NNUE VERIFICATIONS PASSED!")
