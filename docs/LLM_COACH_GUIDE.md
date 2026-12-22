# Local-LLM Chess Coach & Learning Guide

Mahix's **Coach & Game Review** module (`coach/`) turns raw search and NNUE evaluations into clear, grounded chess coaching inside the Web Chess Arena (`play.py`). Every explanation is built from engine-verified evidence rather than asking an LLM to guess from a bare FEN.

---

## 1. Offline Mode Works Out of the Box (No LLM Required)

You do **not** need a local LLM installed to learn with Mahix Coach:

```powershell
python play.py --coach
```

Without a running LLM server, Coach automatically uses its **100% offline deterministic prose explainer**, grounded in:
- **White-box `MN10`/`MN11`/`MNN7` NNUE piece attribution** (`top_piece_drivers`, piece-placement and, for `MN11`/`MNN7`, pairwise/deep coordination shifts)
- **24 native C++ structural deltas** (king safety, pawn structure, passed pawns, mobility, center control)
- **Counterfactual probes** (null-move opponent threats and sacrifice-acceptance / trapped-piece checks)
- **Curated ECO opening plans & Polyglot book alternatives** (`coach/openings.py`)

Connecting a local open-weight LLM simply upgrades the narration into smoother, adaptive instructional prose while keeping every tactical claim strictly checked (`verify_san_mentions`).

---

## 2. Choosing a Local Open-Weight Model

Coach uses strictly OSI-licensed (Apache-2.0 / MIT) local open-weight models:

| Model ID | License | Approx. Size | Best For |
| :--- | :--- | :--- | :--- |
| **`qwen3:8b`** *(default)* | Apache-2.0 | ~5.2 GB (Q4) | Best prose quality, opening plans, and tactical synthesis (`8 GB+` VRAM or `16 GB` RAM) |
| **`qwen3:4b`** | Apache-2.0 | ~2.6 GB (Q4) | Laptops and CPU-only inference with faster streaming |
| **`phi4-mini`** | MIT | ~2.5 GB (Q4) | Compact, fast MIT-licensed reasoning option |

*Tip:* Mahix automatically strips `<think>...</think>` blocks if a reasoning model emits them, and rejects unverified hallucinations back to the deterministic summary.

---

## 3. Setting Up a Local LLM Backend (3 Options)

### Option A: Ollama (Easiest)
1. Install Ollama and pull one of the recommended models:
   ```powershell
   ollama pull qwen3:8b   # or qwen3:4b / phi4-mini
   ```
2. Launch Mahix with Coach enabled:
   ```powershell
   python play.py --coach --coach-model qwen3:8b
   ```
   Coach connects to Ollama's default OpenAI-compatible endpoint (`http://127.0.0.1:11434/v1`).

### Option B: Managed `llama.cpp` Folder (Zero Background Daemons)
If you prefer standalone `llama-server` binaries and `.gguf` weights with automatic start/stop lifecycle:
1. Place `llama-server.exe` (or `llama-server` on Linux/macOS) and your `.gguf` model file(s) inside a folder (e.g. `%LOCALAPPDATA%\MahixLLM` on Windows or `~/MahixLLM` on Linux/macOS, or a `bin/` + `models/` layout up to 3 levels deep; `mmproj-*.gguf` files are filtered automatically).
2. Point Mahix at that folder either via CLI or via **Settings -> Browse** inside the Coach panel:
   ```powershell
   python play.py --coach --llm-folder "path/to/MahixLLM"
   ```
   Mahix picks a free loopback port, starts `llama-server` when needed, shuts it down cleanly on exit, and remembers your folder choice in `%LOCALAPPDATA%\Mahix\coach_settings.json` (Windows) or `~/.config/mahix/coach_settings.json` (Linux/macOS).

### Option C: External `llama-server`, LM Studio, or Custom Endpoint
Open **Coach Settings** (or pass `--coach-url` / `--coach-model`) to connect to any running OpenAI-compatible local server:
- **External `llama.cpp`:** `llama-server -m qwen3-8b-q4_k_m.gguf --port 8081` -> `http://127.0.0.1:8081/v1` (default `qwen3-8b`)
- **LM Studio:** Enable Local Server -> `http://127.0.0.1:1234/v1` (default `qwen3-8b`)

---

## 4. Study Workflow Inside `play.py`

1. **Position & Move Explainer:** As you play or step through moves, Coach explains *why* the played move helps or hurts (threats created/missed, sacrifice refutations, and key pieces) and draws **best-move / threat arrows** on the board.
2. **PGN / FEN Game Review:** Click **Import FEN / PGN** to load a game and run **Review Game** using one of 3 depth presets:
   - `Fast` (`depth 11`, `0.06s`/move)
   - `Balanced` *(default)* (`depth 14`, `0.15s`/move)
   - `Deep` (`depth 18`, `0.40s`/move)
   Coach tags every move (`!!`, `!`, `★`, `✓`, `○`, `?!`, `?`, `??`, `📖`), computes White/Black **Accuracy %** and **ACPL**, plots an **interactive SVG advantage graph**, and lets you click critical mistakes to read move explanations.

---

## 5. CLI Flags & Environment Variables

| CLI Flag | Environment Variable | Purpose |
| :--- | :--- | :--- |
| `--coach` | `MAHIX_COACH_ENABLED` | Enable Coach panel on startup (`1`/`true`) |
| `--coach-url URL` | `MAHIX_COACH_URL` | Override OpenAI-compatible base URL |
| `--coach-model NAME` | `MAHIX_COACH_MODEL` | Set model ID (e.g. `qwen3:8b`) |
| `--llm-folder PATH` | `MAHIX_COACH_LLM_FOLDER` | Managed folder containing `llama-server` + `.gguf` |
| — | `MAHIX_COACH_REVIEW_PRESET` | Default review speed (`fast`, `balanced`, `deep`) |
| — | `MAHIX_COACH_API_KEY` | Optional Bearer token if your local endpoint requires one |

---

## 6. Troubleshooting & Privacy

- **Port collision on `8080`:** `play.py` defaults to `8080`, so run external `llama-server` on **`8081`** (or pass `--port 8090` to `play.py`).
- **Slow first response / timeout on CPU:** Inference requests wait up to `45s`. If an 8B model times out on CPU, switch to `qwen3:4b` or `phi4-mini` (or increase speed with smaller Q4 GGUF quants).
- **100% Local Privacy:** Coach communicates strictly with loopback/local endpoints (`127.0.0.1` by default) and uses no cloud LLM APIs or telemetry.
