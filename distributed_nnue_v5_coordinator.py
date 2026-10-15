#!/usr/bin/env python3
"""
distributed_nnue_v5_coordinator.py — Dual-Laptop 2M+ Sample Scaling & NNUE v5 Coordinator (M54)
Master Node: Laptop 1 (http://192.168.50.1:8000)
Worker Node: Laptop 2 (192.168.50.2)

Orchestrates 3 sequential phases across Laptop 1 and Laptop 2:
  Phase 1: Stream & Label 260,000 NEW Lichess 2400+ Grandmaster Positions with Persistent
           Stockfish 19 Engine Pools (Depth 8, 80% Stockfish + 20% GM Outcome), merging with
           the 241,955 existing positions in `data/m52_lichess_master_base.parquet` to reach
           501,955+ unique base positions -> 2,007,820+ True 4-Fold Symmetric Training Samples!
  Phase 2: Warm-Start & Train NNUE v5 (`models/mahix_nnue_v5.bin`) on the 2M+ sample corpus.
  Phase 3: Distributed 50-Game Stockfish Rating Ladder Benchmark (Skills 0, 2, 4, 6, 8)
           across Laptop 1 and Laptop 2 to certify NNUE v5 against the 33.5/50 (~1638 Elo) baseline!
"""

import io
import os
import sys
import time
import math
import json
import random
import zipfile
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler
from socketserver import ThreadingMixIn
from typing import Dict, List, Tuple, Any, Optional

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import chess
import chess.pgn
import pandas as pd
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from experiments.E018_release_candidate_certification.certification_openings import CERTIFICATION_OPENINGS_50
from engine.search.native_search import NativeSearchEngine
from dist.worker import PersistentSFLabeler, play_single_game, find_stockfish

STOCKFISH_EXE = os.path.join(PROJECT_ROOT, "tools", "stockfish", "stockfish-windows-x86-64-universal.exe")
LICHESS_ZIP_PATH = os.path.join(PROJECT_ROOT, "data", "lichess_elite_sample.zip")
EXISTING_M52_PATH = os.path.join(PROJECT_ROOT, "data", "m52_lichess_master_base.parquet")
CHECKPOINT_M54_PATH = os.path.join(PROJECT_ROOT, "data", "m54_labeled_checkpoint.parquet")
MERGED_500K_PATH = os.path.join(PROJECT_ROOT, "data", "m54_lichess_master_500k_base.parquet")
NNUE_V5_PATH = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_v5.bin")

NOMINAL_ELO = {0: 925, 2: 1250, 4: 1500, 6: 1800, 8: 2100}


class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class PipelineCoordinatorV5:
    def __init__(self, target_new_positions: int = 260000, chunk_size: int = 1000, depth: int = 8):
        self.lock = threading.Lock()
        self.engine_lock = threading.Lock()
        self.phase = "LABELING"  # LABELING -> TRAINING -> BENCHMARK -> DONE
        self.status_msg = "Phase 1: Streaming & Labeling 260,000 Lichess GM Positions..."

        self.depth = depth
        self.chunk_size = chunk_size
        self.target_new_positions = target_new_positions
        self.total_chunks = (target_new_positions + chunk_size - 1) // chunk_size

        self.pending_chunks: List[Dict[str, Any]] = []
        self.in_flight_chunks: Dict[int, Tuple[float, Dict[str, Any]]] = {}
        self.completed_chunks: Dict[int, List[Dict[str, Any]]] = {}
        self.labeled_positions = 0
        self.streamed_positions = 0
        self.stream_complete = False
        self.t0_label = time.perf_counter()
        self.worker_chunk_counts: Dict[str, int] = {}

        # Load existing FEN keys so every new position is 100% unique
        self.seen_keys = set()
        if os.path.exists(EXISTING_M52_PATH):
            df_existing = pd.read_parquet(EXISTING_M52_PATH, columns=["fen"])
            for fen in df_existing["fen"].tolist():
                self.seen_keys.add(" ".join(fen.split(" ")[:4]))
            print(f"[INIT] Loaded {len(self.seen_keys):,d} existing unique FEN keys from {EXISTING_M52_PATH}", flush=True)

        # Resume from checkpoint if any chunks were already labeled
        self.resumed_records: List[Dict[str, Any]] = []
        if os.path.exists(CHECKPOINT_M54_PATH):
            try:
                df_ckpt = pd.read_parquet(CHECKPOINT_M54_PATH)
                self.resumed_records = df_ckpt.to_dict("records")
                for r in self.resumed_records:
                    self.seen_keys.add(" ".join(r["fen"].split(" ")[:4]))
                resumed_chunks = len(self.resumed_records) // self.chunk_size
                for cid in range(1, resumed_chunks + 1):
                    slice_recs = self.resumed_records[(cid - 1) * self.chunk_size : cid * self.chunk_size]
                    self.completed_chunks[cid] = slice_recs
                self.labeled_positions = resumed_chunks * self.chunk_size
                self.streamed_positions = self.labeled_positions
                print(f"[INIT] Resumed {self.labeled_positions:,d} labeled positions ({resumed_chunks} chunks) from checkpoint!", flush=True)
            except Exception as e:
                print(f"[INIT] Could not load checkpoint: {e}", flush=True)

        # Start background PGN streaming producer thread
        self.producer_thread = threading.Thread(target=self._stream_lichess_master_chunks, daemon=True)
        self.producer_thread.start()

        # Phase 3 state (50-Game Stockfish Rating Ladder: Skills 0, 2, 4, 6, 8 x 5 pairs = 25 pairs / 50 games)
        self.skill_levels = [0, 2, 4, 6, 8]
        self.pairs_per_tier = 5
        self.time_limit = 0.250
        self.pending_match_tasks: List[Dict[str, Any]] = []
        self.in_flight_matches: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self.completed_matches: Dict[str, Dict[str, Any]] = {}
        self.tier_results: Dict[int, Dict[str, Any]] = {
            sk: {"wins": 0, "draws": 0, "losses": 0, "score": 0.0, "games": 0}
            for sk in self.skill_levels
        }
        self.worker_game_counts: Dict[str, int] = {}
        self.mahix_engine: Optional[NativeSearchEngine] = None
        self.t0_bench = 0.0

        out_dir = os.path.join(PROJECT_ROOT, "experiments", "stockfish_benchmark")
        os.makedirs(out_dir, exist_ok=True)
        self.pgn_path = os.path.join(out_dir, "mahix_nnue_v5_2m_distributed_50g.pgn")
        self.json_path = os.path.join(out_dir, "mahix_nnue_v5_2m_distributed_50g_results.json")

    def _stream_lichess_master_chunks(self):
        """Streams 260,000 unique quiet GM positions from data/lichess_elite_sample.zip into pending_chunks."""
        rng = random.Random(20261013)
        next_chunk_id = len(self.completed_chunks) + 1
        current_batch: List[Tuple[str, float]] = []

        try:
            with zipfile.ZipFile(LICHESS_ZIP_PATH, "r") as zf:
                pgn_names = [n for n in zf.namelist() if n.endswith(".pgn")]
                pgn_name = pgn_names[0]
                with zf.open(pgn_name, "r") as raw_stream:
                    text_stream = io.TextIOWrapper(raw_stream, encoding="utf-8", errors="replace")

                    # Fast-skip first 13,500 games already sampled in M53
                    skipped = 0
                    while skipped < 13500:
                        if not chess.pgn.skip_game(text_stream):
                            break
                        skipped += 1

                    games_parsed = 0
                    while self.streamed_positions < self.target_new_positions:
                        game = chess.pgn.read_game(text_stream)
                        if game is None:
                            break

                        res_str = game.headers.get("Result", "*")
                        if res_str == "1-0":
                            outcome = 1.0
                        elif res_str == "0-1":
                            outcome = 0.0
                        elif res_str == "1/2-1/2":
                            outcome = 0.5
                        else:
                            continue

                        board = game.board()
                        candidates = []
                        ply = 0
                        for move in game.mainline_moves():
                            is_cap = board.is_capture(move)
                            board.push(move)
                            ply += 1
                            if ply < 12 or board.is_game_over():
                                continue
                            if not is_cap and not board.is_check():
                                candidates.append(board.fen())

                        if candidates:
                            k_sample = min(6, len(candidates))
                            sampled_fens = rng.sample(candidates, k_sample)
                            for fen in sampled_fens:
                                key = " ".join(fen.split(" ")[:4])
                                if key not in self.seen_keys:
                                    self.seen_keys.add(key)
                                    current_batch.append((fen, outcome))
                                    self.streamed_positions += 1

                                    if len(current_batch) >= self.chunk_size:
                                        ctask = {
                                            "task_type": "label_chunk",
                                            "chunk_id": next_chunk_id,
                                            "items": current_batch,
                                            "depth": self.depth,
                                        }
                                        with self.lock:
                                            self.pending_chunks.append(ctask)
                                        next_chunk_id += 1
                                        current_batch = []

                                    if self.streamed_positions >= self.target_new_positions:
                                        break
                        games_parsed += 1
                        # Throttle slightly if queue has > 40 chunks buffered ahead of workers
                        while len(self.pending_chunks) > 40 and self.phase == "LABELING":
                            time.sleep(0.2)

                    if current_batch and self.streamed_positions <= self.target_new_positions:
                        ctask = {
                            "task_type": "label_chunk",
                            "chunk_id": next_chunk_id,
                            "items": current_batch,
                            "depth": self.depth,
                        }
                        with self.lock:
                            self.pending_chunks.append(ctask)
                        next_chunk_id += 1
        except Exception as e:
            print(f"[STREAM ERROR] {e}", flush=True)
        finally:
            with self.lock:
                self.stream_complete = True
                self.total_chunks = next_chunk_id - 1
            print(f"[STREAM] Producer finished queueing {self.streamed_positions:,d} new GM positions ({self.total_chunks} chunks).", flush=True)

    def claim_task(self, worker_id: str) -> Dict[str, Any]:
        now = time.perf_counter()
        with self.lock:
            if self.phase == "LABELING":
                # Reclaim timed-out chunks (> 120s)
                expired = [cid for cid, (ts, _) in self.in_flight_chunks.items() if now - ts > 120.0]
                for cid in expired:
                    _, ctask = self.in_flight_chunks.pop(cid)
                    self.pending_chunks.insert(0, ctask)

                if self.pending_chunks:
                    ctask = self.pending_chunks.pop(0)
                    self.in_flight_chunks[ctask["chunk_id"]] = (now, ctask)
                    return ctask
                elif not self.stream_complete:
                    return {"wait": True, "status": "Streaming initial GM positions from archive..."}
                elif self.in_flight_chunks:
                    return {"wait": True, "status": f"Waiting for final {len(self.in_flight_chunks)} in-flight chunks..."}
                else:
                    return {"wait": True, "status": "Transitioning to Phase 2 (NNUE v5 2M+ Training)..."}

            elif self.phase == "TRAINING":
                return {"wait": True, "status": self.status_msg}

            elif self.phase == "BENCHMARK":
                expired = [tid for tid, (ts, _) in self.in_flight_matches.items() if now - ts > 180.0]
                for tid in expired:
                    _, mtask = self.in_flight_matches.pop(tid)
                    self.pending_match_tasks.insert(0, mtask)

                if self.pending_match_tasks:
                    mtask = self.pending_match_tasks.pop(0)
                    self.in_flight_matches[mtask["task_id"]] = (now, mtask)
                    return mtask
                elif self.in_flight_matches:
                    return {"wait": True, "status": f"Waiting for final {len(self.in_flight_matches)} match pairs..."}
                else:
                    self.phase = "DONE"
                    return {"done": True}

            else:
                return {"done": True}

    def submit_task(self, data: Dict[str, Any]) -> Dict[str, Any]:
        ttype = data.get("task_type")
        worker_id = data.get("worker_id", "Unknown")

        if ttype == "label_chunk":
            cid = data["chunk_id"]
            res_list = data.get("results", [])
            trigger_phase2 = False
            save_ckpt = False

            with self.lock:
                if cid not in self.completed_chunks:
                    self.in_flight_chunks.pop(cid, None)
                    self.completed_chunks[cid] = res_list
                    self.labeled_positions += len(res_list)
                    self.worker_chunk_counts[worker_id] = self.worker_chunk_counts.get(worker_id, 0) + len(res_list)

                    elapsed = time.perf_counter() - self.t0_label
                    rate = self.labeled_positions / elapsed if elapsed > 0 else 1.0
                    rem = max(0, self.target_new_positions - self.labeled_positions)
                    eta_min = (rem / rate) / 60.0
                    pct = (self.labeled_positions / self.target_new_positions) * 100.0

                    print(
                        f"[LABEL] [{worker_id}] Chunk #{cid:03d}/{self.total_chunks:03d} | "
                        f"Progress: {self.labeled_positions:7,d}/{self.target_new_positions:7,d} ({pct:5.1f}%) | "
                        f"Cluster Speed: {rate:6.1f} pos/s | ETA: {eta_min:4.1f}m",
                        flush=True,
                    )

                    if len(self.completed_chunks) % 25 == 0:
                        save_ckpt = True

                    if self.stream_complete and len(self.completed_chunks) >= self.total_chunks and self.phase == "LABELING":
                        self.phase = "TRAINING"
                        self.status_msg = "Merging 502k Master Dataset & Training NNUE v5 (2M+ samples)..."
                        trigger_phase2 = True
                else:
                    pct = (self.labeled_positions / self.target_new_positions) * 100.0
                    eta_min = 0.0

            if save_ckpt and not trigger_phase2:
                threading.Thread(target=self._save_checkpoint, daemon=True).start()

            if trigger_phase2:
                threading.Thread(target=self._run_phase2_and_start_phase3, daemon=True).start()

            return {
                "ok": True,
                "progress": {
                    "done": self.labeled_positions,
                    "total": self.target_new_positions,
                    "pct": pct,
                    "eta_min": eta_min,
                },
            }

        elif ttype == "play_pair":
            tid = data["task_id"]
            sk = data["skill_level"]
            g1 = data["g1"]
            g2 = data["g2"]

            with self.lock:
                if tid not in self.completed_matches:
                    self.in_flight_matches.pop(tid, None)
                    self.completed_matches[tid] = data
                    self.worker_game_counts[worker_id] = self.worker_game_counts.get(worker_id, 0) + 2

                    with open(self.pgn_path, "a", encoding="utf-8") as pf:
                        pf.write(g1["pgn"] + "\n\n" + g2["pgn"] + "\n\n")

                    t_stat = self.tier_results[sk]
                    for g in (g1, g2):
                        sc = g["mahix_score"]
                        t_stat["score"] += sc
                        t_stat["games"] += 1
                        if sc == 1.0:
                            t_stat["wins"] += 1
                        elif sc == 0.5:
                            t_stat["draws"] += 1
                        else:
                            t_stat["losses"] += 1

                    tot_games = sum(x["games"] for x in self.tier_results.values())
                    tot_score = sum(x["score"] for x in self.tier_results.values())
                    tot_target = len(self.skill_levels) * self.pairs_per_tier * 2
                    el = time.perf_counter() - self.t0_bench
                    rate = tot_games / el if el > 0 else 0.1
                    eta_min = ((tot_target - tot_games) / rate) / 60.0
                    pct = (tot_score / tot_games * 100.0) if tot_games > 0 else 0.0

                    print(
                        f"[LADDER] [{worker_id}] [{tid}] G1={g1['result']}, G2={g2['result']} | "
                        f"SF-Skill{sk}: {t_stat['score']:.1f}/{t_stat['games']} | "
                        f"Total: {tot_games:02d}/{tot_target:02d} | Score: {tot_score:.1f}/{tot_games} ({pct:.1f}%) | "
                        f"ETA: {eta_min:.1f}m",
                        flush=True,
                    )

                    if tot_games >= tot_target:
                        self.phase = "DONE"
                        self._finalize_benchmark()

                tot_games = sum(x["games"] for x in self.tier_results.values())
                tot_score = sum(x["score"] for x in self.tier_results.values())
                pct = (tot_score / tot_games * 100.0) if tot_games > 0 else 0.0
                return {
                    "ok": True,
                    "scoreboard": {"score": tot_score, "games": tot_games, "pct": pct, "eta_min": 0.0},
                }

        return {"ok": False}

    def _save_checkpoint(self):
        try:
            with self.lock:
                cids = sorted(self.completed_chunks.keys())
                rows = []
                for cid in cids:
                    rows.extend(self.completed_chunks[cid])
            if rows:
                pd.DataFrame(rows).to_parquet(CHECKPOINT_M54_PATH, index=False)
                print(f"[CHECKPOINT] Saved {len(rows):,d} labeled positions to {CHECKPOINT_M54_PATH}", flush=True)
        except Exception as e:
            print(f"[CHECKPOINT WARN] {e}", flush=True)

    def compute_move(self, fen: str, time_limit: float) -> str:
        b = chess.Board(fen)
        legal = list(b.legal_moves)
        if not legal:
            return ""
        with self.engine_lock:
            if self.mahix_engine is None:
                self.mahix_engine = NativeSearchEngine(use_nnue=True, nnue_path=NNUE_V5_PATH)
            res = self.mahix_engine.search(b, time_limit=time_limit)
        mv = res.best_move if (res.best_move and res.best_move in legal) else legal[0]
        return mv.uci()

    def _run_phase2_and_start_phase3(self):
        print("\n" + "=" * 95)
        print(f"[PHASE 1 COMPLETE] All {self.labeled_positions:,d} New Lichess Grandmaster Positions Labeled!")
        print(f"  Worker Contributions: {self.worker_chunk_counts}")
        print("=" * 95, flush=True)

        # Merge datasets
        all_new = []
        for cid in sorted(self.completed_chunks.keys()):
            all_new.extend(self.completed_chunks[cid])

        seen = set(" ".join(r["fen"].split(" ")[:4]) for r in all_new)
        combined = list(all_new)

        if os.path.exists(EXISTING_M52_PATH):
            df_old = pd.read_parquet(EXISTING_M52_PATH)
            print(f"Merging with {len(df_old):,d} existing base positions from {EXISTING_M52_PATH}...", flush=True)
            for _, row in df_old.iterrows():
                fen = row["fen"]
                key = " ".join(fen.split(" ")[:4])
                if key not in seen:
                    seen.add(key)
                    combined.append({
                        "fen": fen,
                        "target_win_prob": float(row["target_win_prob"]),
                        "sf_cp": float(row["sf_cp"]) if "sf_cp" in row else 0.0,
                    })

        df_merged = pd.DataFrame(combined)
        df_merged.to_parquet(MERGED_500K_PATH, index=False)
        print(f"Saved {len(df_merged):,d} unique base positions ({len(df_merged)*4:,d} 4-fold samples) to {MERGED_500K_PATH}!", flush=True)

        # Give local worker 2 seconds to close its Stockfish pool before PyTorch training
        time.sleep(2.0)

        # Run Phase 2: Train NNUE v5
        self.status_msg = f"Training NNUE v5 on {len(df_merged)*4:,d} samples..."
        from training.train_nnue_v5_2m import train_v5
        train_v5(epochs=5)

        # Initialize Phase 3: 50-Game Stockfish Rating Ladder
        print("\n" + "=" * 95)
        print("[PHASE 3 STARTING] Distributed 50-Game Stockfish Rating Ladder for NNUE v5 (2M+ Corpus)!")
        print("=" * 95, flush=True)

        with self.engine_lock:
            self.mahix_engine = NativeSearchEngine(use_nnue=True, nnue_path=NNUE_V5_PATH)

        if os.path.exists(self.pgn_path):
            os.remove(self.pgn_path)

        with self.lock:
            g_counter = 1
            for sk in self.skill_levels:
                for p_idx in range(1, self.pairs_per_tier + 1):
                    op_name, eco, op_moves = CERTIFICATION_OPENINGS_50[p_idx - 1]
                    tid = f"sf{sk}_p{p_idx:02d}"
                    self.pending_match_tasks.append({
                        "task_type": "play_pair",
                        "task_id": tid,
                        "skill_level": sk,
                        "pair_idx": p_idx,
                        "g1_idx": g_counter,
                        "g2_idx": g_counter + 1,
                        "opening_name": op_name,
                        "eco": eco,
                        "opening_moves": op_moves,
                        "time_limit": self.time_limit,
                        "engine_name": "Mahix-NNUE-v5",
                    })
                    g_counter += 2
            self.t0_bench = time.perf_counter()
            self.phase = "BENCHMARK"

    def _finalize_benchmark(self):
        el = time.perf_counter() - self.t0_bench
        tot_games = sum(x["games"] for x in self.tier_results.values())
        tot_score = sum(x["score"] for x in self.tier_results.values())
        tot_w = sum(x["wins"] for x in self.tier_results.values())
        tot_d = sum(x["draws"] for x in self.tier_results.values())
        tot_l = sum(x["losses"] for x in self.tier_results.values())
        win_frac = tot_score / tot_games if tot_games > 0 else 0.5
        avg_opp_elo = sum(NOMINAL_ELO[sk] for sk in self.skill_levels) / len(self.skill_levels)
        elo_diff = -400.0 * math.log10(1.0 / max(0.01, min(0.99, win_frac)) - 1.0)
        est_elo = avg_opp_elo + elo_diff

        summary = {
            "engine": "Mahix-NNUE-v5-2M-Master",
            "total_games": tot_games,
            "score": tot_score,
            "win_pct": win_frac * 100.0,
            "record": {"wins": tot_w, "draws": tot_d, "losses": tot_l},
            "estimated_elo": est_elo,
            "worker_games": self.worker_game_counts,
            "worker_labeled_positions": self.worker_chunk_counts,
            "tier_results": self.tier_results,
            "elapsed_seconds": el,
        }
        with open(self.json_path, "w", encoding="utf-8") as jf:
            json.dump(summary, jf, indent=2)

        print("\n" + "=" * 95)
        print("[BENCHMARK COMPLETE] MAHIX NNUE v5 (2M+ CORPUS) STOCKFISH LADDER CONCLUDED!")
        print(f"  Overall Score        : {tot_score:.1f} / {tot_games} ({win_frac*100.0:.1f}%)")
        print(f"  Match Record (+ = -) : +{tot_w} ={tot_d} -{tot_l}")
        print(f"  Estimated Performance: ~{est_elo:.0f} Elo")
        print(f"  Worker Games Played  : {self.worker_game_counts}")
        print(f"  Worker Labeled Pos   : {self.worker_chunk_counts}")
        print("-" * 95)
        for sk in self.skill_levels:
            st = self.tier_results[sk]
            pct = (st["score"] / st["games"] * 100.0) if st["games"] > 0 else 0.0
            print(f"  Skill {sk:<2d} (~{NOMINAL_ELO[sk]} Elo) : {st['score']:4.1f} / {st['games']:2d} ({pct:5.1f}%) | +{st['wins']} ={st['draws']} -{st['losses']}")
        print("=" * 95, flush=True)


coord: Optional[PipelineCoordinatorV5] = None


class CoordinatorHandlerV5(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_GET(self):
        if self.path in ("/worker.py", "/label_worker.py"):
            wpath = os.path.join(PROJECT_ROOT, "dist", "worker.py")
            with open(wpath, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/x-python")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        elif self.path == "/stockfish.exe":
            with open(STOCKFISH_EXE, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        elif self.path.startswith("/api/claim_pair"):
            worker_id = "Worker-2 (Laptop-2)"
            if "worker=" in self.path:
                import urllib.parse
                qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
                worker_id = qs.get("worker", [worker_id])[0]
            task = coord.claim_task(worker_id)
            payload = json.dumps(task).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        else:
            self.send_error(404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}

        if self.path == "/api/submit_pair":
            res = coord.submit_task(body)
            payload = json.dumps(res).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        elif self.path == "/api/search":
            mv = coord.compute_move(body.get("fen", ""), body.get("time", 0.250))
            payload = json.dumps({"move": mv}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        else:
            self.send_error(404)


def run_local_worker():
    time.sleep(1.0)
    worker_id = "Worker-1 (Laptop-1)"
    sf_exe = find_stockfish()
    server_url = "http://127.0.0.1:8000"
    local_cores = 6
    labeler = PersistentSFLabeler(sf_exe, workers=local_cores)

    try:
        while True:
            task = coord.claim_task(worker_id)
            if task.get("done"):
                break
            if task.get("wait"):
                if coord.phase != "LABELING":
                    labeler.close()
                time.sleep(1.0)
                continue

            ttype = task.get("task_type")
            if ttype == "label_chunk":
                cid = task["chunk_id"]
                items = task["items"]
                depth = task.get("depth", 8)
                labeled = labeler.evaluate_chunk(items, depth=depth)
                coord.submit_task({
                    "task_type": "label_chunk",
                    "chunk_id": cid,
                    "worker_id": worker_id,
                    "results": labeled,
                })
            elif ttype == "play_pair":
                labeler.close()
                tid = task["task_id"]
                pair_idx = task["pair_idx"]
                op_info = (task["opening_name"], task["eco"], task["opening_moves"])
                sk = task["skill_level"]
                tl = task["time_limit"]
                eng_name = task["engine_name"]
                res1 = play_single_game(task["g1_idx"], server_url, sf_exe, True, op_info, sk, tl, 150, eng_name, worker_id)
                res2 = play_single_game(task["g2_idx"], server_url, sf_exe, False, op_info, sk, tl, 150, eng_name, worker_id)
                coord.submit_task({
                    "task_type": "play_pair",
                    "task_id": tid,
                    "skill_level": sk,
                    "pair_idx": pair_idx,
                    "worker_id": worker_id,
                    "g1": res1,
                    "g2": res2,
                })
    finally:
        labeler.close()


def main():
    global coord
    coord = PipelineCoordinatorV5(target_new_positions=260000, chunk_size=1000, depth=8)

    t_local = threading.Thread(target=run_local_worker, daemon=True)
    t_local.start()

    httpd = ThreadedHTTPServer(("0.0.0.0", 8000), CoordinatorHandlerV5)
    print("=" * 95)
    print("[MAHIX] DUAL-LAPTOP DISTRIBUTED NNUE v5 (2M+ CORPUS) PIPELINE ON http://192.168.50.1:8000/")
    print("  Worker 1 (Laptop 1 @ 192.168.50.1) : ACTIVE (Persistent 6-Core Stockfish Pool)")
    print("  Worker 2 (Laptop 2 @ 192.168.50.2) : READY TO JOIN")
    print("  Run on Laptop 2 (192.168.50.2):")
    print("    cd ~; curl.exe -O http://192.168.50.1:8000/worker.py; python worker.py")
    print("=" * 95, flush=True)

    t_server = threading.Thread(target=httpd.serve_forever, daemon=True)
    t_server.start()

    while coord.phase != "DONE":
        time.sleep(1.0)
    time.sleep(3.0)
    httpd.shutdown()


if __name__ == "__main__":
    main()
