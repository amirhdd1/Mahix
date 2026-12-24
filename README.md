# Mahix — Native C++20 NNUE Chess Engine

[![CI](https://github.com/amirhdd1/Mahix/actions/workflows/ci.yml/badge.svg)](https://github.com/amirhdd1/Mahix/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/amirhdd1/Mahix?include_prereleases&label=Release)](https://github.com/amirhdd1/Mahix/releases/latest)
[![License: GPL-3.0](https://img.shields.io/badge/License-GPL--3.0-blue.svg)](LICENSE)
[![Platforms](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux%20x86__64%20%7C%20macOS%20(Apple%20Silicon%2FIntel)-lightgrey.svg)](#3-quick-start)
[![Support Compute](https://img.shields.io/badge/Support-Self--Play%20Compute-yellow.svg)](#support--donations)

**Mahix** (`Mahix 2.5`) is an independent, from-scratch C++20/AVX2 NNUE chess engine (**~2923 Elo** SPRT-anchored; `2950.2 ± 95.5` pooled 120g Stockfish 19 ladder MLE) paired with a Bauhaus **3D WebGL Neural & Search Observatory** (`visualize_3d.py`) and a **white-box Local-LLM Chess Coach & Game Review Arena** (`play.py`). Zero cloud APIs, pure self-play neural weights, and full GPL-3.0 source.

![Mahix 3D Interactive NNUE and Search Observatory](docs/images/visualizer_3d.png)

*Watch a 12-second animated search-tree & NNUE signal walkthrough: [visualizer_3d_demo.mp4](docs/images/visualizer_3d_demo.mp4).*

### What's Inside
* **~2923 Elo Pure Self-Play Engine (`mahix_uci`):** Native C++20 PVS alpha-beta search with AVX2 shallow-wide SCReLU NNUE (`MN10-k768`, 2.37M params), Lazy SMP multi-threading, Syzygy tablebases, and built-in self-play `datagen`.
* **White-Box Local-LLM Chess Coach & Game Review (`play.py`):** Grounded move explanations backed by NNUE piece attribution, 24 C++ structural features, counterfactual probes, SAN verification, and full PGN Game Review (`!!`/`??` tags, accuracy %, SVG eval graph).
* **3D WebGL Search & NNUE Observatory (`visualize_3d.py`):** Real-time Three.js inspector for stepping through alpha-beta pruning, LMR, QSearch, 8-phase buckets, and per-piece NNUE activations.

---

## 1. Interactive Learning & Visual Tools

Beyond raw playing strength, Mahix is designed to help players and developers **study chess decisions and inspect neural search internals**:

### Mahix Coach — Grounded Local-LLM Chess Learning Companion (`play.py` + `coach/`)

![Mahix Web Chess Arena and Grounded Chess Coach](docs/images/web_arena_coach.png)

Unlike generic "LLM chess wrappers" that prompt a chatbot with a bare FEN and hallucinate variations, Mahix treats chess coaching as an **engine-native, white-box evidence pipeline** built directly on top of its C++ search core and NNUE internals:

1. **White-Box `MN10`/`MN11`/`MNN7` NNUE Piece-Level Attribution (`extract_nnue_delta`)**: Inspects Mahix's internal accumulator, 8-phase Skip-PSQT head, and (for `MN11`/`MNN7`) deep `dense2`/`h2` layers before and after a move—identifying *which pieces* drove the evaluation shift.
2. **24 Native C++ Structural Feature Deltas**: Calls `mahix_extract_classical_features` directly inside `mahix_m18_core.{dll,so}` to measure concrete changes across king safety, pawn structure, passed pawns, mobility, and center control.
3. **Active Counterfactual Search Probing**: Runs targeted null-move threat probes (*what happens if a side ignores threats*) and sacrifice-acceptance probes with trapped-piece detection (*why an apparently hanging piece cannot safely be captured*).
4. **Curated ECO Opening Plans & Multi-Entry Book Probing (`coach/openings.py`)**: Pairs a transposition-aware GPL-3.0 opening knowledge base with Polyglot book alternatives (`probe_book_options`) to teach strategic pawn breaks, piece plans, and opening principles.
5. **Hallucination Guard & 100% Offline Fallback (`verify_san_mentions`)**: Condenses the brief into plain chess prose (with **no centipawn/depth clutter**) narrated either via an external local open-weight model over `localhost` HTTP (managed `llama-server` + `.gguf`, Ollama, or LM Studio with `qwen3:8b`, `qwen3:4b`, `phi4-mini`) or through the built-in **100% offline deterministic prose explainer**—zero cloud APIs required.

In the **Web Chess Arena (`play.py`)**, toggle **Coach** (or pass `--coach`) to get live Move & Position explanations with board arrows, or import any FEN/PGN for full-game **Game Review** (`!!`, `!`, `★`, `✓`, `○`, `?!`, `?`, `??`, `📖` move tags, White/Black accuracy %, ACPL, and an interactive SVG advantage graph). See [docs/LLM_COACH_GUIDE.md](docs/LLM_COACH_GUIDE.md) for local model sizing, Ollama/managed `llama-server`/LM Studio setup, CLI flags, and study tips.

### Mahix 3D — Interactive NNUE & Search Observatory (`visualize_3d.py` + `visualizer/`)

A real-time Three.js WebGL observatory (shown in the hero preview above; clip in [visualizer_3d_demo.mp4](docs/images/visualizer_3d_demo.mp4)) for visually exploring how NNUE evaluation and Alpha-Beta PVS search interact move by move:

* **5 Camera Views & 5 Toggleable 3D Layers**: Switch across `1 Overview`, `2 Board`, `3 NNUE`, `4 Tree`, and `5 Fusion`, while toggling `Heatmap`, `Synapses`, `Pruned`, `QSearch`, and `Pulses`.
* **Search Timeline Scrubber**: Step-by-step and `0.5x`–`4x` animated playback with depth markers color-coding **PV / TT Hits**, **Normal / LMR**, **Beta Cuts / Pruned nodes**, and **QSearch / Check Extensions**.
* **3 Live Inspector Tabs**:
  - **Decision**: Best move card, native C++ library parity check, root candidate table (`Stage`, `NNUE`, `Score`, `Nodes`, `LMR`), and Iterative Deepening `cp vs depth` convergence chart.
  - **NNUE**: `MN10` shallow-wide / `MN11` pairwise / `MNN7` architecture telemetry, 8-phase bucket bar chart, Skip-PSQT/dense/deep head breakdown, clickable piece contributions highlighted directly on the 3D board, and incremental accumulator deltas.
  - **Search**: Node-level move ordering (`PickStage`, `Score`, `SEE`) and live pruning telemetry across the traced tree.
* **Built for Exploration**: Includes 6 curated tactical/endgame presets, custom FEN loading, interactive move play/undo, and a live model switcher across the last 3 reference generations (`Gen-12 MN10`, `Gen-11 MN11`, `Gen-10 MNN7`).

```powershell
python play.py --coach --coach-model qwen3:8b   # Launch Web Chess Arena + Coach
python visualize_3d.py                          # Launch 3D NNUE + Search Observatory
```

---

## 2. Architecture Overview

### Native C++20 Engine (`native/mahix_m18_core/`, UCI ID `Mahix 2.5 (MN10 Native)`)
* **MN10-768, MN11-512 & MNN7-256 NNUE Evaluation (`nnue.h`, `nnue.cpp`)**:
  - **MN10 4-HM Shallow-Wide SCReLU (`k = 768` per perspective, `m = 0`, 2.37M params)**: 4 symmetry-folded home/active king buckets (`768 -> 2 x 768`) feeding squared-clipped ReLU activations directly into 8 phase-bucketed output heads (no Dense1/H2 bottleneck, dense AVX2 accumulation). Trained from scratch for 16 epochs on **216.8M pure Gen-12 self-play positions** (using NVMe `--memmap` streaming). In `8+0.08` fastchess SPRTs, the 10-epoch `MN10-k768` net beat the Gen-11 `MN11-k512` WSP champion by **`+43.99 ± 17.16` Elo** (`532` games, `LLR +2.95`), and extending to 16 epochs gained another **`+10.33 ± 7.40` Elo** (`2,692` games, `LOS 99.69%`, `LLR +2.95`) — roughly **`+54` combined Elo** over Gen-11 (`~2923 Elo` SPRT-anchored). At `30+0.3` (200 games), `MN10-k768` also beat Gen-12 `MN11-k384` by **`+34.86 ± 26.69` Elo** (`LOS 99.51%`). Across 120 pooled 6-tier Stockfish 19 ladder games (`250 ms/move`: 10-epoch `48.5/60` = `3048.8` MLE; 16-epoch PGO `41.5/60` = `2855.6` MLE), Gen-12 `MN10-k768` scored **`90.0/120` (`75.0%`, `2950.2 ± 95.5` Elo MLE, `11.0/20` vs Stockfish Skill 16)**. Post-hoc `MN10` SPSA head calibration (`scripts/optimize_nnue_weights.py`) tested flat against the 16-epoch net (`+0.74 ± 9.83` Elo, 1,418 games) and was not promoted.
  - Backward-compatible with **MN11 4-HM Pairwise (`k = 512`)** (Gen-11 champion: `102.2M` positions, `2869.1` 6-tier SF19 ladder MLE), **MNN7** (`4 x 768 -> 2 x 256` SCReLU), and earlier formats (`MNN1`–`MNN9`, `MN10`, `MN11`) with compact dynamic-stride `AccumulatorStack` and orientation-outermost `FinnyTable` refreshes.
  - Automatically loads `models/mahix_nnue_scratch_gen12_mnn10_k768.bin` by default (`MN10` 4-King-Bucket Shallow-Wide `k=768`, with fallback to `MN11` / `MNN7` / earlier generation `.bin` files or classical evaluation if no NNUE weight file is present; pre-trained weights are distributed via GitHub Releases or trained locally from scratch).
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

## 3. Quick Start

### Fresh Clone & Pre-Trained Weights
```powershell
git clone https://github.com/amirhdd1/Mahix.git
cd Mahix
pip install -r requirements.txt
python native/build_m18_native.py   # builds native/mahix_m18_core.{dll,so} & mahix_uci(.exe)
python scripts/download_weights.py  # fetches & SHA-256 verifies models/mahix_nnue_scratch_gen12_mnn10_k768.bin
```
You can also download `mahix_nnue_scratch_gen12_mnn10_k768.bin` (plus precompiled Windows/Linux binaries) directly from the [latest GitHub Release](https://github.com/amirhdd1/Mahix/releases/latest) into `models/` (if omitted, `mahix_uci` automatically falls back to built-in classical evaluation).

#### macOS (Apple Silicon / Intel)
Official release binaries are Windows/Linux x86_64. On macOS, build the native engine locally (Apple Silicon uses host-native/scalar NNUE paths automatically):
```bash
# Xcode CLT required: xcode-select --install
python3 -m pip install -r requirements.txt
python3 native/build_m18_native.py --no-pgo   # --arch auto → native on Apple Silicon
# Weights (prefer gh if Python SSL certs are missing on macOS):
gh release download v2.5.0 --repo amirhdd1/Mahix \
  --pattern 'mahix_nnue_scratch_gen12_mnn10_k768.bin' --dir models
# Or: python3 scripts/download_weights.py
./mahix_uci bench 8
python3 play.py
```
Coach/Web Arena need `./mahix_uci` next to `play.py` (or under `native/`). Without it you will see “Mahix engine is unavailable…”.

### Launch the Web Chess Arena & 3D Engine Visualizer
Start the zero-dependency browser interface with vector SVG pieces, smooth 60 FPS evaluation bar, engine telemetry HUD, suggestion arrows, and move history navigation:
```powershell
python play.py
# Optional flags: python play.py --port 8080 --no-browser
# Enable optional Local-LLM Coach & Game Review on startup:
python play.py --coach --coach-model qwen3:8b
# Or on Windows:
.\play.bat
```

#### Local-LLM Coach & 3D Observatory Options
See [Interactive Learning & Visual Tools](#1-interactive-learning--visual-tools) and the step-by-step [LLM Coach Guide](docs/LLM_COACH_GUIDE.md):
```powershell
# Recommended OSI open-weight models via Ollama (default http://127.0.0.1:11434/v1):
ollama pull qwen3:8b       # or qwen3:4b / phi4-mini

# Or llama.cpp server (default port 8081 to avoid colliding with play.py on 8080):
llama-server -m qwen3-8b-q4_k_m.gguf --port 8081
```
*(In the Coach header settings you can also point directly to a local folder containing `llama-server` + `.gguf` weights for managed startup; all LLM communication stays strictly on loopback HTTP.)*

Launch the interactive **3D Engine Visualizer** (`visualizer/`):
```powershell
python visualize_3d.py
# Or on Windows:
.\visualize_3d.bat
```

### Build the Native C++20 Engine
Compile `native/mahix_m18_core.{dll,so}` and `mahix_uci(.exe)`:
```powershell
python native/build_m18_native.py
# Fast local/dev build (recommended on macOS):
python native/build_m18_native.py --no-pgo
# Force host-native flags (required default on Apple Silicon via --arch auto):
python native/build_m18_native.py --no-pgo --arch native
```
On Windows, the bundled MinGW-w64 toolchain under `tools/` is used when present. On Linux/macOS, system `g++`/`clang++` with C++20 support is required.

### Run as a UCI Engine & CLI Tool
Use `mahix_uci.exe` directly in any UCI-compatible GUI (Arena, CuteChess, Fastchess, En Croissant) or invoke its built-in CLI subcommands:
```powershell
# Interactive UCI mode (or via Python wrapper: python mahix_uci.py):
.\mahix_uci.exe

# Run standard 25-position search benchmark (reference at depth 11: 2,024,654 nodes with gen12 MN10 k=768 16ep [~+54 Elo SPRT vs gen11, ~2923 Elo SPRT-anchored / 2950.2 pooled 120g SF19 MLE]; 2,335,520 nodes with gen11 MN11 k=512 weight-opt [+10.9 Elo vs base, 2869.1 MLE 6-tier SF19 ladder]; 2,294,672 nodes with gen11 MN11 k=512 base [+54 Elo vs gen10 MNN7, 2828.8 MLE 6-tier / 2776.1 MLE 5-tier SF19 ladder]; 2,223,063 nodes with gen10 k=256 + Phase 13 search [+31.4 Elo PGO SPRT, 2729.3 MLE SF19 ladder]; 2,692,804 nodes with gen10 k=256 baseline; 3,518,201 nodes with gen5 k=256+search_v1; 3,355,562 nodes with gen5 k=128+search_v1; 3,582,050 nodes with gen5 k=128; 3,908,378 nodes with gen4; 3,808,780 nodes with gen3; 4,618,303 nodes with gen2; 4,382,389 nodes with gen1; 4,751,936 nodes with v18):
.\mahix_uci.exe bench 11

# Run native Perft verification suite:
.\mahix_uci.exe perft

# Generate self-play training data: datagen [games] [nodes_per_move] [threads] [out_jsonl] [epd_book]
# (Place a CC0 opening book such as UHO_Lichess_4852_v1.epd or 8moves_v3.epd from https://github.com/official-stockfish/books into data/openings/ before running datagen or SPRT)
.\mahix_uci.exe datagen 25000 5000 3 data/selfplay/gen1.jsonl data/openings/datagen_balanced.epd
```

**Supported UCI Options (`mahix_uci.exe`)**:
| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `Hash` | `spin` | `64` (`1`–`4096`) | Transposition table size in MB |
| `Threads` | `spin` | `1` (`1`–`16`) | Number of Lazy SMP search threads |
| `MoveOverhead` | `spin` | `15` (`0`–`2000`) | Clock safety overhead per move in ms |
| `Ponder` | `check` | `false` | Enable UCI pondering (`go ponder` / `ponderhit`) |
| `EvalFile` | `string` | `models/mahix_nnue_scratch_gen12_mnn10_k768.bin` | Path to `.bin` NNUE weights |
| `OwnBook` | `check` | `false` | Enable native Polyglot opening book probing |
| `BookFile` | `string` | `data/master_book.bin` | Path to Polyglot `.bin` opening book |
| `BookBestMove` | `check` | `false` | Always pick the highest-weighted book move instead of weighted-random selection |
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

*(Optional)* For distributed VPS self-play or remote SPRT runs, copy `configs/local_infra.example.json` to `configs/local_infra.json` (gitignored) and fill in your own hosts or folder IDs.

---

## 4. Repository Structure

* `coach/` — Optional, GPL-3.0-only white-box Chess Coach & async PGN Game Review module (NNUE piece-level attribution, C++ structural feature deltas, counterfactual threat/sacrifice probing, curated ECO opening knowledge base in `openings.py`, SAN verification, and local open-weight LLM narrator).
* `configs/` — Certified engine manifests and infrastructure config template (`local_infra.example.json`).
* `data/` — Self-generated Polyglot opening book (`master_book.bin`, built via `engine/book/build_master_book.py`), Syzygy 3–4 piece tablebases (`syzygy/`), validation suites, and local/gitignored `.epd` opening suites and self-play datasets.
* `dist/` — Distributed self-play and Stockfish evaluation worker (`worker.py`).
* `engine/` — Python board representation, Polyglot book, Syzygy tablebase manager, evaluators, and native C++ search bridge (`native_search.py`).
* `evaluation/` — Fixed-node, parallel, and distributed tournament match runners.
* `experiments/` — Milestone benchmark results, PGN archives, and Stockfish rating ladder benchmarks (`stockfish_benchmark`).
* `gui/` — Threaded game and analysis controller (`engine_controller.py`) backing `play.py`.
* `models/` — Local directory for MNN7/MNN10/MNN11 NNUE binary weights (`.bin`, distributed via Releases or trained locally).
* `native/` — C++20 search & MNN7 NNUE engine core (`mahix_m18_core/`), baseline core (`mahix_core/`), build script (`build_m18_native.py`), and native C++ tests (`tests/`).
* `neural/` — Board feature encoders (`encoder/`), move mapping (`policy/`), and baseline value networks (`value/`).
* `scripts/` — CLI utilities for NNUE weight download & SHA-256 verification (`download_weights.py`), post-hoc MN11 weight-space optimization (`optimize_nnue_weights.py`), SPRT testing (`run_sprt.py`), Stockfish benchmarking (`run_stockfish_benchmark.py`), Texel tuning (`texel_tune.py`), and distributed self-play RL (`distributed_nnue_v12_selfplay_coordinator.py`).
* `tests/` — Unit and integration test suite for engine search, encoder parity, differential perft, 3D visualizer, and Web GUI analysis.
* `tools/` — Analysis utilities, Stockfish reference binary, bundled MinGW-w64 toolchain, and fastchess tournament runner.
* `training/` — PyTorch training pipelines for from-scratch self-play MNN7 NNUE (`train_nnue_selfplay_scratch.py`) and continual QAT/self-play RL (`train_nnue_v12_selfplay_rl.py`).
* `visualizer/` — Interactive 3D board, search-tree, and NNUE activation visualizer (`visualize_3d.py`).

---

## Support & Donations

### Why Donations Are Necessary

Unlike engines backed by corporate clusters or huge volunteer grids, **Mahix** is developed independently and its modern NNUE weights are trained **from scratch on pure self-play**. Pushing playing strength forward every generation has real, recurring infrastructure costs:

* **Self-Play Data Generation (CPU / VPS Compute):** Generating tens of millions of clean, diverse, non-trivial self-play positions requires multi-core VPS and worker machines running continuously for days per generation.
* **Neural Network Training (Cloud GPU Compute):** Training wider NNUE architectures (`k = 256` to `k = 768+`), running Quantization-Aware Training (QAT) sweeps, and testing new feature sets (`MNN7` / `MNN10` / `MNN11`) requires dedicated GPU instances.
* **Statistical Validation (SPRT & SPSA Testing):** Every search heuristic or network candidate must pass thousands of automated `fastchess` games to verify real Elo gains—meaning continuous match compute before any change is promoted.
* **Open-Source Sustainability:** Community donations directly fund server/GPU bills and active development time, keeping Mahix free, independent, and open for everyone to study, run, and build upon.

### Donation Routes

If you find Mahix useful, enjoy analyzing games with it, or want to help fund the next training generation, you can donate directly using any of the addresses below:

| Asset | Network | Address |
| :--- | :--- | :--- |
| **BTC** | Bitcoin | `bc1qwdw6h6pryjxfmrvkztep5ncs9cweudxeld5pk2` |
| **USDT** | Ethereum (ERC-20) | `0x695E73083Cb0Ab032d4AdF2868241413E2260591` |
| **TRX** | TRON | `TXAeLcw7GWb2G4gaKYUdRDN5kuYz5AfTfa` |

> **Important:** Please double-check that you select the matching network before sending (Bitcoin mainnet for **BTC**, Ethereum / ERC-20 for **USDT**, and TRON for **TRX**). Thank you for supporting independent computer chess research!

---

## License & Third-Party Notices

Copyright (c) 2026 Amirhossein Haddadi

Mahix is free software licensed under the **GNU General Public License v3.0 (GPL-3.0)** — see [LICENSE](LICENSE) for the full text. Our self-generated Polyglot opening book (`data/master_book.bin`, built via `engine/book/build_master_book.py`) is likewise released under **GPL-3.0-only**.

See [CONTRIBUTING.md](CONTRIBUTING.md) for contributor guidelines and [SECURITY.md](SECURITY.md) for local network scope and vulnerability reporting.

### Third-Party Notices

* **Pyrrhic** (`native/mahix_m18_core/pyrrhic/`): Syzygy endgame tablebase probing code by Ronald de Man, Basil, Jon Dart, and Andrew Grant — **MIT License** ([pyrrhic/LICENSE](native/mahix_m18_core/pyrrhic/LICENSE)).
* **ONNX Runtime C/C++ Headers** (`native/include/onnxruntime/`): Microsoft Corporation — **MIT License**.
* **Three.js & OrbitControls** (`visualizer/static/vendor/`): Three.js Authors — **MIT License**.
* **python-chess**: Python chess library used by the training, evaluation, and GUI tooling — **GPL-3.0-or-later**.
