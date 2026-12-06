# Mahix — Native C++20 MNN7 NNUE Chess Engine

**Mahix** (UCI ID `Mahix 2.0 (MNN7 Native)`) is a hybrid C++20 / Python chess engine combining an AVX2-accelerated **MNN7 4-King-Bucket x 8-Phase-Bucket SCReLU NNUE** and native alpha-beta search core (`mahix_uci.exe` / `mahix_m18_core.dll`) with **native multi-threaded self-play data generation**, **Quantization-Aware Training (QAT)**, and a zero-dependency **Web Chess Arena & Analysis Board** (`play.py`).

---

## 1. Architecture Overview

### Native C++20 Engine (`native/mahix_m18_core/`)
* **MNN7-256 NNUE Evaluation (`nnue.h`, `nnue.cpp`)**:
  - **4 File-Based King Buckets** (`a–b`, `c–d`, `e–f`, `g–h`) mapping `4 x 768 -> 2 x 256` (`k = 256` per perspective; also supports `k = 128` and backward compatibility with `MNN1`/`MNN3`/`MNN4`/`MNN5`/`MNN6`/`MNN7` weight files).
  - **Compact Dynamic-Stride Accumulator Stack (`AccumulatorStack`, 1 KB/ply at `k = 256`)** with lazy incremental updates along the search tree, orientation-outermost `FinnyTable` single-side refresh on king-bucket transitions, and load-time 4-byte chunk permutation eliminating cross-lane AVX2 permutes in hot eval loops.
  - **Sparse Chunk-Transposed AVX2 SIMD SCReLU Inference** into **8 material-phase output buckets** (`pb = clamp((piece_count - 2) >> 2, 0, 7)`):
    - First hidden layer `dense1` (`512 -> 32`) evaluated via sparse non-zero 4-byte chunk `maddubs` over `(v^2 + v) >> 7` SCReLU activations (`int8` weights `x64`, `int32` biases `x8128`).
    - Per-phase skip readout `d2_weight[pb]` (`32 -> 1`) + `d2_bias[pb]`.
    - Per-phase second hidden layer `h2_weight[pb]` (`32 -> 32` SCReLU in transposed AVX2 FMA layout) + `d3_weight[pb]` (`32 -> 1`).
    - Per-phase direct full-precision SCReLU accumulator skip-PSQT head `psqt_skip_weight[pb]` (`512 -> 1`) computed via `_mm256_madd_epi16` over `v^2` with `x65536` `int16` weight quantization.
  - Automatically loads `models/mahix_nnue_scratch_gen10.bin` by default (with fallback to `models/mahix_nnue_scratch_gen9.bin`, `models/mahix_nnue_scratch_gen8.bin`, `models/mahix_nnue_scratch_gen7.bin`, `models/mahix_nnue_scratch_gen6.bin`, `models/mahix_nnue_scratch_gen5.bin`, `models/mahix_nnue_scratch_gen4.bin`, `models/mahix_nnue_scratch_gen3.bin`, `models/mahix_nnue_scratch_gen2.bin`, `models/mahix_nnue_scratch_gen1.bin`, `models/mahix_nnue_v18_mnn7_frozen_backbone.bin`, or classical evaluation).
* **Bitboard Move Generation & Position State (`bitboard.h`, `bitboard.cpp`, `position.cpp`, `zobrist.cpp`)**:
  - Built with `-march=x86-64-v3`, using BMI2 `PEXT` slider lookups on Intel / AMD Zen 3+ and an automatic runtime Fancy Magic-Bitboard fallback on AMD Zen 1/2 (`family <= 0x17`) or when compiled with `-DMAHIX_USE_MAGIC=1`.
  - Incremental Zobrist hashing across board keys, pawn keys, per-color non-pawn keys, and minor/major piece keys (`m_minor_key`, `m_major_key`), with strict Polyglot/FIDE en-passant hashing (XORing the en-passant file only when a legal enemy pawn capture of the EP target square is possible).
* **Alpha-Beta Search (`search.h`, `search.cpp`)**:
  - Principal Variation Search (PVS) with Iterative Deepening, Aspiration Windows, root subtree-node move ordering, aborted fail-low root protection, smooth `node_scale` + EMA `avg_score` drop clock management, and Lazy SMP multi-threading (up to 16 threads).
  - 4-Way Lockless Cluster Transposition Table (`transposition_table.cpp`) with 64-bit XOR-keyed packed entries (`16b move | 16b score | 16b undamped static_eval | 7b depth | 2b flag | 1b tt_pv | 6b generation`), graduated age-weighted replacement (`8 * rel_age`, always-replace lowest-priority victim), and ply-adjusted mate / Syzygy tablebase bounds.
  - Mate Distance Pruning, Internal Iterative Reductions (IIR), Razoring, Reverse Futility Pruning (RFP, including NMP child nodes guarded at the NMP verification root), Null-Move Pruning (NMP) with verification, ProbCut, Late Move Pruning (LMP) with picker quiet-skip, Quiet History Pruning, Futility Pruning (FP), Main-Search & Quiescence Static Exchange Evaluation (SEE) Pruning, QSearch Delta (promotion/mate-guarded) & Per-Move Futility Pruning, Check Extensions, Singular Extensions (`depth >= 6`, single/double/negative including `cut_node`, and multi-cut), and Logarithmic Late Move Reductions (LMR) for both quiet moves and captures (`tt_pv`, `cut_node`, `improving`, killer/countermove, history, and capture-history modulated).
  - Move ordering and static eval correction via TT move, MVV-LVA + Capture History + lazy SEE, Killer moves, Countermoves, Pawn History (`m_pawn_history[512][12][64]`), threat-indexed Main History with prior-move eval-delta updates, TT-cutoff quiet bonuses, post-LMR false-alarm malus, linear shallow history bonus scaling, compact `[12][64][12][64]` Continuation History (`1-ply`, full `2-ply`, `4-ply`, and `6-ply`), History Gravity, and 6-table Correction History (Pawn + White/Black Non-Pawn + Minor + Major + Continuation `CorrHist`).
  - Native Polyglot opening book (`polyglot.h`, UCI options `OwnBook` / `BookFile`) and Pyrrhic Syzygy endgame tablebase probing (`pyrrhic/`, UCI option `SyzygyPath`, root DTZ and in-search WDL).
* **Standalone UCI Binary, Native Self-Play Datagen & Python C-API (`uci_main.cpp`, `c_api.cpp`)**:
  - Compiles to both a standalone UCI executable (`mahix_uci.exe`) and a shared library (`native/mahix_m18_core.dll`) bridged into Python via `engine/search/native_search.py`.
  - Includes built-in CLI subcommands (`bench`, `perft`, and multi-threaded `datagen` with balanced EPD book sampling, 6–8 random legal plies, `|eval| > 300` exit filtering, strictly quiet non-checking position reservoir sampling of 8–16 positions/game, and win/draw adjudication).

### Neural Training Stack (`training/`, `engine/`, `neural/`)
* **From-Scratch Self-Play MNN7 NNUE Trainer (`training/train_nnue_selfplay_scratch.py`)**:
  - Trains fresh MNN7 (`4x768 -> 2x128 -> 32 -> 32 -> 1 + 8-phase Skip-PSQT`) networks directly from `mahix_uci.exe datagen` JSONL self-play data.
  - Uses virtual feature factorization (`W_bucket = W_shared + W_delta`), Straight-Through Estimator (STE) QAT matching C++ fixed-point quantization (`x508` accumulator, `x64` `int8` `dense1`, `x65536` `int16` skip-PSQT), exact C++ logit-to-centipawn target scaling (`400 / ln(10) = 173.7178`), default `lambda-eval = 0.55` WDL/eval blending, post-Epoch-1 LR drop + Cosine Annealing schedule, late-epoch candidate export (`--save-late-epochs`), fast pure-Python compact `int16` FEN encoding (`1.28 GB` per 10M positions), on-the-fly 2-fold horizontal mirror batch augmentation, and strict game-level train/validation splitting.
* **Continual Self-Play RL & Stockfish Teacher Distillation (`training/train_nnue_v12_selfplay_rl.py`, `scripts/distributed_nnue_v12_selfplay_coordinator.py`)**:
  - Distributed self-play data generation, Stockfish teacher labeling, and QAT fine-tuning across generations (`v12`–`v19`).

---

## 2. Quick Start

### Launch the Web Chess Arena & Analysis Board
Start the zero-dependency browser interface with vector SVG pieces, smooth 60 FPS evaluation bar, engine telemetry HUD, suggestion arrows, and move history navigation:
```powershell
python play.py
# Optional flags: python play.py --port 8080 --no-browser
# Or on Windows:
.\play.bat
```

### Build the Native C++20 Engine
Compile `native/mahix_m18_core.dll` and `mahix_uci.exe` using the bundled MinGW-w64 toolchain:
```powershell
python native/build_m18_native.py
```

### Run as a UCI Engine & CLI Tool
Use `mahix_uci.exe` directly in any UCI-compatible GUI (Arena, CuteChess, Fastchess, En Croissant) or invoke its built-in CLI subcommands:
```powershell
# Interactive UCI mode (or via Python wrapper: python mahix_uci.py):
.\mahix_uci.exe

# Run standard 25-position search benchmark (reference at depth 11: 2,223,063 nodes with gen10 k=256 + Phase 13 search [+31.4 Elo PGO SPRT, 2729.3 MLE SF19 ladder]; 2,692,804 nodes with gen10 k=256 baseline; 3,518,201 nodes with gen5 k=256+search_v1; 3,355,562 nodes with gen5 k=128+search_v1; 3,582,050 nodes with gen5 k=128; 3,908,378 nodes with gen4; 3,808,780 nodes with gen3; 4,618,303 nodes with gen2; 4,382,389 nodes with gen1; 4,751,936 nodes with v18):
.\mahix_uci.exe bench 11

# Run native Perft verification suite:
.\mahix_uci.exe perft

# Generate self-play training data: datagen [games] [nodes_per_move] [threads] [out_jsonl] [epd_book]
.\mahix_uci.exe datagen 25000 5000 3 data/selfplay/gen1.jsonl data/openings/datagen_balanced.epd
```

**Supported UCI Options (`mahix_uci.exe`)**:
| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `Hash` | `spin` | `64` (`1`–`4096`) | Transposition table size in MB |
| `Threads` | `spin` | `1` (`1`–`16`) | Number of Lazy SMP search threads |
| `MoveOverhead` | `spin` | `15` (`0`–`500`) | Clock safety overhead per move in ms |
| `EvalFile` | `string` | `models/mahix_nnue_scratch_gen10.bin` | Path to `.bin` NNUE weights |
| `OwnBook` | `check` | `false` | Enable native Polyglot opening book probing |
| `BookFile` | `string` | `data/master_book.bin` | Path to Polyglot `.bin` opening book |
| `SyzygyPath` | `string` | `<empty>` | Path to Syzygy `.rtbw`/`.rtbz` endgame tablebases |
| `RFPImproving` .. `AspirationDelta` | `spin` | Engine defaults | 14 runtime search-margin & pruning parameters (`RFPImproving`, `RFPNonImproving`, `RazorMargin`, `NMPDivisor`, `LMPBase`, `HistoryPruningMargin`, `FutilityBase`, `FutilitySlope`, `FutilityImprovingSlope`, `SEEQuietMargin`, `SEECaptureMargin`, `SingularMargin`, `LMRDivisor`, `AspirationDelta`) for SPSA search tuning |

### Train MNN7 NNUE Weights
```powershell
# Train an MNN7 NNUE from scratch on native self-play JSONL data (6 epochs with post-Epoch-1 LR drop + Cosine Annealing):
python training/train_nnue_selfplay_scratch.py --jsonl "data/selfplay/gen2.jsonl,data/selfplay/gen3*.jsonl" --out models/mahix_nnue_scratch_gen3.bin --epochs 6 --lambda-eval 0.55 --save-late-epochs 2

# Continual self-play RL / QAT fine-tuning:
python training/train_nnue_v12_selfplay_rl.py
```

### Run SPRT, SPSA Search Tuning & Stockfish Benchmarks
```powershell
# 1. Test candidate NNUE weights vs baseline weights on identical search:
python scripts/run_sprt.py --dev mahix_uci.exe --base mahix_uci.exe `
  --dev-eval models/mahix_nnue_scratch_gen4.bin `
  --base-eval models/mahix_nnue_scratch_gen3.bin

# 2. Test dev engine binary vs certified v4 base engine binary:
python scripts/run_sprt.py --dev mahix_uci.exe --base tools/fastchess/base_v4_certified.exe

# 3. Run OpenBench/Fishtest-style SPSA search parameter tuning over fastchess:
python scripts/run_spsa.py --iterations 150 --games-per-iter 12 --tc 4+0.04 --concurrency 3

# 4. Run standardized Stockfish rating ladder benchmark:
python scripts/run_stockfish_benchmark.py
```

### Run Unit & Integration Tests
```powershell
python -m unittest discover -s tests
```

---

## 3. Repository Structure

* `configs/` — Certified engine and candidate configuration manifests.
* `data/` — Opening books (`master_book.bin`, `openings/UHO.epd`, `openings/datagen_balanced.epd`), Syzygy 3-4 piece tablebases (`syzygy/`), self-play JSONL/Parquet datasets, and validation suites.
* `dist/` — Distributed self-play and Stockfish evaluation worker (`worker.py`).
* `engine/` — Python board representation, Polyglot book, Syzygy tablebase manager, evaluators, and native C++ search bridge (`native_search.py`).
* `evaluation/` — Fixed-node, parallel, and distributed tournament match runners.
* `experiments/` — Milestone benchmark results, PGN archives, and Stockfish rating ladder benchmarks (`stockfish_benchmark`).
* `gui/` — Threaded game and analysis controller (`engine_controller.py`) backing `play.py`.
* `models/` — Certified MNN7/MNN6/MNN5 NNUE binary weights (`.bin`).
* `native/` — C++20 search & MNN7 NNUE engine core (`mahix_m18_core/`), baseline core (`mahix_core/`), build script (`build_m18_native.py`), and native C++ tests (`tests/`).
* `neural/` — Board feature encoders (`encoder/`), move mapping (`policy/`), and baseline value networks (`value/`).
* `scripts/` — CLI utilities for SPRT testing (`run_sprt.py`), Stockfish benchmarking (`run_stockfish_benchmark.py`), Texel tuning (`texel_tune.py`), and distributed self-play RL (`distributed_nnue_v12_selfplay_coordinator.py`).
* `tests/` — Unit and integration test suite for engine search, encoder parity, differential perft, and Web GUI analysis.
* `tools/` — Analysis utilities, Stockfish reference binary, bundled MinGW-w64 toolchain, and fastchess tournament runner.
* `training/` — PyTorch training pipelines for from-scratch self-play MNN7 NNUE (`train_nnue_selfplay_scratch.py`) and continual QAT/self-play RL (`train_nnue_v12_selfplay_rl.py`).
