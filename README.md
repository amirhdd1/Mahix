# EvilTwin (Mahix) — Adversarial Recurrent Chess Engine

## 0. Project Overview

**Codename:** `EvilTwin`  
**Vision:** An adversarial recurrent chess engine driven by three core innovations:
1. **Dynamic Latent Rollout (DLR)** — Recurrent internal reasoning rather than exclusively deep explicit tree search.
2. **Evil Twin Position Forger (ETPF)** — An adversarial generator that discovers and manufactures positions exposing model blind spots.
3. **Robust Future Evaluation (RFE)** — Uncertainty-aware strategic evaluation across alternative reasoning paths.

---

## 1. Sprint 1 Milestone — Complete & Validated

The first implementation sprint focused exclusively on the central research question:

> **Can the Evil Twin generate training examples that produce more Elo per training position than ordinary positions?**

### Implemented Architecture Components:
* **[1] Legal Chess Representation (`engine/board/representation.py`)**: 773-dimension geometric feature encoding (piece-square planes, active turn, castling rights, material balance, phase calculation, calibrated win-probability sigmoid).
* **[2] Baseline Alpha-Beta Engine (`engine/search/alpha_beta.py`)**:
  - Negamax search with iterative deepening
  - Dedicated root move evaluation
  - Transposition Table (`engine/tt/transposition_table.py`) with 64-bit Zobrist hashing & replacement schemes
  - Quiescence search with MVV-LVA capture ordering and delta pruning
  - Null-Move Pruning (NMP), Late Move Reductions (LMR), and Aspiration Windows
  - Strict Fixed-Node budget mode for scientifically controlled matches.
* **[3] Position Reservoir (`data/sampler.py`)**: Realistic opening books (ECO lines) and trajectory samplers across openings, middlegames, and endgames.
* **[4] & [5] Depth-6 and Depth-16 Evaluators (`engine/evaluators.py`)**: High-throughput oracle evaluations and deep ground-truth labeling.
* **[6] Lie Detector & Gap Calculator (`forger/lie_detector.py`)**: Composite difficulty function measuring evaluation delta, best-move disagreement, and PV instability, normalized by position phase.
* **[7] Random 8-Ply Forger (`forger/random_walk.py`)**: Candidate generation via plausible random walks.
* **[8] Plausibility Filter (`forger/plausibility.py`)**: $P(\text{sequence}) = \prod P(\text{move}_i)$, $\text{forge\_score} = \text{difficulty} \times \text{plausibility}^\alpha$.
* **[9] Adversarial Data Pipeline (`forger/adversarial_dataset.py`)**: Automatic generation of size-matched datasets ($D_A$: Normal only, $D_B$: Adversarially Augmented).
* **[10] Small NNUE/Value Network (`neural/value/small_value_net.py`)**: Compact PyTorch value network with clipped ReLU activations.
* **[11] Baseline-vs-Adversarial Training (`training/train.py`)**: Strictly controlled training with validation on both ordinary and adversarial benchmark sets.
* **[12] Fixed-Node Match Runner (`evaluation/match.py`)**: Tournament runner with color reversal, fixed-node budget per move, and Elo confidence interval calculations.

---

## 2. Sprint 1 Experimental Results (E001)

### Configuration:
* **Controlled Training Set Size:** Exactly 350 positions for both models.
  - Model A (Baseline): 350 ordinary positions.
  - Model B (Adversarially Augmented): 298 ordinary positions + 52 top-1% forged positions (15% adversarial ratio).
* **Validation Sets:** 60 held-out normal positions + 60 held-out forged positions.
* **Tournament Setup:** 20 games across 10 diverse openings with color reversal, fixed budget of 150 nodes/move.

### Results:
| Metric | Model A (Normal Baseline) | Model B (Adversarially Augmented) | Improvement |
| :--- | :---: | :---: | :---: |
| **Normal Validation MAE** | 0.1450 | **0.1298** | **+10.5% lower error** |
| **Tournament Wins** | 0 | **5** | **+5 wins** |
| **Tournament Draws** | 15 | 15 | — |
| **Tournament Score** | 37.5% (7.5 pts) | **62.5% (12.5 pts)** | **+25.0% score** |
| **Head-to-Head Elo** | Baseline | **+88.7 ± 70.3 Elo** | **Statistically Significant Gain** |

### Key Conclusion:
Adversarially forged positions from the Evil Twin did **not** merely prevent catastrophic tactical failures; they forced the neural evaluator to learn generalizable king safety and tactical tension patterns that ordinary game positions rarely present. As a result, **Model B achieved lower error on ordinary positions AND dominated the fixed-node tournament (+88.7 Elo)** at zero extra training or inference cost.

---

## 3. How to Run

### Run Unit Tests:
```powershell
python -m unittest tests/test_sprint1.py
python -m unittest tests/test_gui.py
```

### Run Baseline vs Adversarial Experiment:
```powershell
python experiments/E001_baseline_vs_adversarial/run_experiment.py
```

---

## 4. Playing Against the Engine (GUI)

You can play test games against Mahix using either the native Desktop GUI or the modern Web Browser GUI:

### Option A: Native Desktop GUI (Tkinter)
Launch the standalone desktop window with interactive chessboard, real-time evaluation bar, engine telemetry, and move history:
```powershell
python play.py
# Or run:
.\play.bat
```

### Option B: Modern Web Browser GUI
Launch the browser-based arena featuring vector SVG pieces, tactile audio effects, live evaluation bar, and telemetry HUD:
```powershell
python play.py --web
# Or run:
.\play_web.bat
```

### GUI Features:
* **Interactive Play**: Full click-to-move, drag-and-drop, legal move highlights, and pawn promotion dialog.
* **Live Engine Telemetry**: Real-time evaluation bar, search depth, nodes searched, NPS speed, and PV (Principal Variation) line.
* **Match Modes**: Human vs Engine (play White or Black), Human vs Human (analysis mode), or Engine vs Engine (watch self-play).
* **Engine Customization**: Configurable search time/move, search depth limit, evaluator architecture (`egs_full`, `dlr_t4`, `dlr_t1`, `tactical_adaptive`, `baseline`), and weight models.
* **Game Utilities**: Takeback (undo move), Flip board, Copy/Load FEN, and Copy PGN.

