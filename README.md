# Mahix (EvilTwin) — Adversarial & Native C++20 NNUE Chess Engine

**Mahix** (codenamed `EvilTwin`) is a hybrid C++20 / Python chess engine combining an AVX2-accelerated **MNN7 8-King-Bucket SCReLU NNUE** and native alpha-beta search core (`mahix_uci.exe` / `mahix_m18_core.dll`) with **Dynamic Latent Rollout (DLR)**, **Evil Twin Position Forger (ETPF)** adversarial data generation, and a zero-dependency **Web Chess Arena & Analysis Board** (`play.py`).

---

## 1. Architecture Overview

### Native C++20 Engine (`native/mahix_m18_core/`)
* **MNN7 NNUE Evaluation (`nnue.h`, `nnue.cpp`)**:
  - 8-King-Bucket horizontally mirrored input features (`8 x 768 -> 2x256`) with virtual factorization.
  - Dual-perspective accumulator with lazy incremental updates, Finny tables, and AVX2 SIMD inference (`2x256 -> 32 -> 32 -> 1` with SCReLU activations and skip-connection PSQT).
* **Alpha-Beta Search (`search.h`, `search.cpp`)**:
  - Principal Variation Search (PVS) with Iterative Deepening, Aspiration Windows, and Lazy SMP multi-threading.
  - 4-Way Lockless Cluster Transposition Table (`transposition_table.cpp`) with aging and Zobrist hashing.
  - Null-Move Pruning (NMP), Reverse Futility Pruning (RFP), Razoring, Late Move Pruning (LMP), ProbCut, Singular Extensions, and Logarithmic Late Move Reductions (LMR).
  - Move ordering via TT move, MVV-LVA + Static Exchange Evaluation (SEE), Killer moves, Countermoves, Continuation History (1-ply & 2-ply), and Capture History.
  - Native Polyglot opening book (`polyglot.h`) and Pyrrhic Syzygy endgame tablebase probing (`pyrrhic/`).
* **Standalone UCI Binary & Python C-API (`uci_main.cpp`, `c_api.cpp`)**:
  - Compiles to both a standalone UCI executable (`mahix_uci.exe`) and a shared library (`native/mahix_m18_core.dll`) bridged into Python via `engine/search/native_search.py`.

### Adversarial Research & Neural Stack (`engine/`, `neural/`, `forger/`, `training/`)
* **Dynamic Latent Rollout (`neural/recurrent/dlr_net.py`, `dlr_policy_net.py`)**: Recurrent latent reasoning and dual-head policy-value networks.
* **Evil Twin Position Forger (`forger/`)**: Lie detector, plausibility filter, and evolutionary adversarial position generator.
* **Continual Self-Play RL & Distillation (`training/train_nnue_v12_selfplay_rl.py`, `scripts/distributed_nnue_v12_selfplay_coordinator.py`)**: Distributed self-play data generation, Stockfish teacher labeling, and quantization-aware training (QAT).

---

## 2. Quick Start

### Launch the Web Chess Arena & Analysis Board
Start the browser-based arena with vector SVG pieces, smooth 60 FPS evaluation bar, engine telemetry HUD, arrow overlays, and move history navigation:
```powershell
python play.py
# Or on Windows:
.\play.bat
```

### Build the Native C++20 Engine
Compile `native/mahix_m18_core.dll` and `mahix_uci.exe` using the bundled MinGW-w64 toolchain:
```powershell
python native/build_m18_native.py
```

### Run as a UCI Engine
Use `mahix_uci.exe` directly in any UCI-compatible GUI (Arena, CuteChess, Fastchess, En Croissant) or via the Python wrapper:
```powershell
.\mahix_uci.exe
# Or via Python wrapper:
python mahix_uci.py
```

### Run Unit & Integration Tests
```powershell
python -m unittest discover -s tests
```

### Run SPRT & Stockfish Benchmarks
```powershell
# Run fastchess SPRT test between dev and base engines:
python scripts/run_sprt.py --dev mahix_uci.exe --base tools/fastchess/base_pre_v2_review.exe

# Run standardized Stockfish rating ladder benchmark:
python scripts/run_stockfish_benchmark.py
```

---

## 3. Repository Structure

* `configs/` — Certified engine and candidate configuration manifests.
* `data/` — Opening books (`master_book.bin`, `openings/`), Syzygy 3-4 piece tablebases (`syzygy/`), validation suites, and dataset builders.
* `dist/` — Distributed self-play and Stockfish evaluation worker (`worker.py`).
* `engine/` — Python board representation, Polyglot book, Syzygy tablebase manager, evaluators, and native C++ search bridge (`native_search.py`).
* `evaluation/` — Fixed-node, parallel, and distributed tournament match runners.
* `experiments/` — Milestone benchmark results, PGN archives, and certification reports (`E001`–`E018`, `M11`–`M22`, `stockfish_benchmark`).
* `forger/` — Evil Twin Position Forger (lie detector, random walk, evolutionary novelty, plausibility scoring).
* `gui/` — Threaded game and analysis controller (`engine_controller.py`) backing `play.py`.
* `models/` — Certified MNN7/MNN6/MNN5 NNUE binary weights (`.bin`), ONNX models (`.onnx`), and model manifests.
* `native/` — C++20 search & MNN7 NNUE engine core (`mahix_m18_core/`), baseline core (`mahix_core/`), ONNX Runtime headers, and native C++ tests (`tests/`).
* `neural/` — Board encoders, SmallValueNet, and Dynamic Latent Rollout (DLR) value/policy networks.
* `scripts/` — CLI utilities for SPRT testing (`run_sprt.py`), Stockfish benchmarking (`run_stockfish_benchmark.py`), Texel tuning (`texel_tune.py`), and distributed self-play RL (`distributed_nnue_v12_selfplay_coordinator.py`).
* `tests/` — Unit and integration test suite for engine search, encoder parity, differential perft, and Web GUI analysis.
* `tools/` — Analysis utilities, Stockfish reference binary, and fastchess tournament runner.
* `training/` — PyTorch training pipelines for NNUE QAT/self-play RL (`train_nnue_v12_selfplay_rl.py`) and DLR value/policy networks.
