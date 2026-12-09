#!/usr/bin/env python3
# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""
distributed_nnue_v12_selfplay_coordinator.py — Continual Self-Play RL + STE QAT Coordinator for NNUE v12
Master Node: Laptop 1 (http://192.168.50.1:8000)
Worker Node: Laptop 2 (192.168.50.2)

Orchestrates 3 Phases across Laptop 1 & Laptop 2:
  1. PHASE 1 (SELFPLAY):
     - Distributed multi-core C++ AVX2 self-play (`NNUE v12` vs `NNUE v12` at depth=7, nodes=3500)
       across Laptop 1 and Laptop 2 (`selfplay_chunk` tasks).
     - Also supports fallback `label_chunk` refinement if Laptop 2 connects with an older `worker.py`.
     - Harvests ~35,000+ quiet self-play positions with deep-search centipawns, static 0-ply NNUE centipawns,
       TD-Leaf surprise (`|p_search - p_static|`), and game outcomes into `data/selfplay_v12_gen1.parquet`.
  2. PHASE 2 (TRAINING):
     - Runs `train_v12_selfplay()` (`training/train_nnue_v12_selfplay_rl.py`):
       Continual STE QAT + Self-Play Replay Buffer training (3x-4x oversampling on high TD-Leaf surprise blind spots
       + 500k Master Ground-Truth Anchor with 0% teacher dilution).
     - Runs a 20-game isolated two-process Head-to-Head Gauntlet (`NNUE v12-SelfPlay` vs `NNUE v12-PreSP`).
  3. PHASE 3 (BENCHMARK):
     - Distributed 50-Game Stockfish Rating Ladder (`Skills 0, 2, 4, 6, 8` at `250ms/move`) across Laptop 1 & Laptop 2
       comparing `NNUE v12-SelfPlay` against `NNUE v12-PreSP` (`35.5 / 50`, `~1671 Elo`) and `NNUE v10` (`37.0 / 50`).
"""

import os
import sys
import time
import math
import json
import shutil
import random
import threading
import urllib.parse
from http.server import HTTPServer, BaseHTTPRequestHandler
from socketserver import ThreadingMixIn
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Tuple, Any, Optional

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import chess
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from experiments.E018_release_candidate_certification.certification_openings import CERTIFICATION_OPENINGS_50
from engine.search.native_search import NativeSearchEngine
from dist.worker import (
    PersistentSelfPlayPool,
    PersistentSFLabeler,
    play_single_game,
    find_stockfish,
    cp_to_win_prob,
    _init_selfplay_worker,
)

STOCKFISH_EXE = os.path.join(PROJECT_ROOT, "tools", "stockfish", "stockfish-windows-x86-64-universal.exe")
NATIVE_DLL_PATH = os.path.join(PROJECT_ROOT, "native", "mahix_m18_core.dll")
NNUE_V12_PATH = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_v12.bin")
NNUE_V12_PRE_SP_PATH = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_v12_pre_sp.bin")
NNUE_V12_SP_PATH = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_v12_sp.bin")
MASTER_BOOK_PATH = os.path.join(PROJECT_ROOT, "data", "master_book.bin")
GEN2_SELFPLAY_PARQUET = os.path.join(PROJECT_ROOT, "data", "selfplay_v15_mnn6_gen9_clean_sf_teacher.parquet")
SELFPLAY_PARQUET = os.path.join(PROJECT_ROOT, "data", "selfplay_v18_mnn7_gen12_clean_sf_only.parquet")

NOMINAL_ELO = {0: 925, 2: 1250, 4: 1500, 6: 1800, 8: 2100, 10: 2300, 12: 2475, 14: 2625}


def _worker_search_move(fen: str, max_depth: int, max_nodes: int) -> Tuple[str, int]:
    """Subprocess helper for isolated process head-to-head play."""
    import ctypes
    from dist.worker import _WORKER_DLL, _WORKER_HANDLE

    out_move_buf = ctypes.create_string_buffer(16)
    out_score = ctypes.c_int(0)
    out_depth = ctypes.c_int(0)
    out_nodes = ctypes.c_uint64(0)
    ok = _WORKER_DLL.mahix_search(
        _WORKER_HANDLE,
        fen.encode("utf-8"),
        max_depth,
        max_nodes,
        0,
        out_move_buf,
        ctypes.byref(out_score),
        ctypes.byref(out_depth),
        ctypes.byref(out_nodes),
    )
    mv_str = out_move_buf.value.decode("utf-8") if (ok and out_move_buf.value) else ""
    return mv_str, int(out_score.value)


class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class SelfPlayPipelineCoordinatorV12:
    def __init__(self, total_sp_chunks: int = 30, games_per_chunk: int = 16, epochs: int = 2):
        self.lock = threading.Lock()
        self.engine_lock = threading.Lock()
        self.total_sp_chunks = total_sp_chunks
        self.games_per_chunk = games_per_chunk
        self.epochs = epochs

        # Preserve original pre-self-play NNUE v12 binary before any updates
        if not os.path.exists(NNUE_V12_PRE_SP_PATH) and os.path.exists(NNUE_V12_PATH):
            shutil.copy2(NNUE_V12_PATH, NNUE_V12_PRE_SP_PATH)

        self.phase = "SELFPLAY"
        self.status_msg = "Phase 1A: MNN6 8-Phase Pure-NNUE + Book + Syzygy Self-Play (Gen 7)..."

        # Self-Play task queues
        self.pending_sp_tasks: List[Dict[str, Any]] = []
        self.in_flight_sp: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self.completed_sp_chunks: int = 0
        self.harvested_positions: List[Dict[str, Any]] = []
        self.sp_worker_games: Dict[str, int] = {}
        self.sp_w_wins = 0
        self.sp_b_wins = 0
        self.sp_draws = 0
        self.t0_sp = time.perf_counter()

        # Fallback queue for older Laptop 2 worker.py (without sp=1) to refine high-surprise self-play FENs with SF
        self.pending_legacy_sf_chunks: List[Dict[str, Any]] = []
        self.in_flight_legacy_sf: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self.sf_refined_map: Dict[str, float] = {}
        self.legacy_chunk_seq = 0

        # Benchmark task queues (Phase 3 — Extended Master Ladder: Skills 6, 8, 10, 12, 14)
        self.skill_levels = [6, 8, 10, 12, 14]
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
        self.worker_engines: Dict[str, NativeSearchEngine] = {}
        self.worker_last_ply: Dict[str, int] = {}
        self.h2h_summary: Dict[str, Any] = {}
        self.t0_bench = 0.0

        out_dir = os.path.join(PROJECT_ROOT, "experiments", "stockfish_benchmark")
        os.makedirs(out_dir, exist_ok=True)
        self.pgn_path = os.path.join(out_dir, "mahix_nnue_v18_mnn7_champ_search_upgrade_extended_ladder_50g.pgn")
        self.json_path = os.path.join(out_dir, "mahix_nnue_v18_mnn7_champ_search_upgrade_extended_ladder_50g_results.json")

        self._build_selfplay_queue()
        self.pipeline_thread = threading.Thread(target=self._orchestrate_pipeline, daemon=True)
        self.pipeline_thread.start()

    def _build_selfplay_queue(self):
        rng = random.Random(20261031)
        for c_idx in range(1, self.total_sp_chunks + 1):
            games_spec = []
            for g_i in range(self.games_per_chunk):
                op_name, eco, op_moves = CERTIFICATION_OPENINGS_50[(c_idx * 19 + g_i) % len(CERTIFICATION_OPENINGS_50)]
                ply_cut = rng.randint(4, len(op_moves))
                games_spec.append(
                    {
                        "seed": c_idx * 10000 + g_i * 71 + rng.randint(1, 999),
                        "opening_moves": list(op_moves[:ply_cut]),
                        "explore_plies": rng.choice([1, 2, 2, 3]),
                    }
                )
            self.pending_sp_tasks.append(
                {
                    "task_type": "selfplay_chunk",
                    "chunk_id": c_idx,
                    "model_tag": "v14_mnn6_gen7",
                    "game_specs": games_spec,
                    "max_depth": 8,
                    "max_nodes": 4000,
                }
            )

    def _orchestrate_pipeline(self):
        if self.total_sp_chunks > 0:
            print("\n" + "=" * 95)
            print(
                f"[PHASE 1A: MNN6 8-PHASE PURE-NNUE SELF-PLAY (GEN 7)] Generating {self.total_sp_chunks * self.games_per_chunk} Games "
                f"({self.total_sp_chunks} chunks x {self.games_per_chunk} games) with MNN6 NNUE v14!"
            )
            print("=" * 95, flush=True)

            # Wait until all self-play chunks complete
            while True:
                with self.lock:
                    if not self.pending_sp_tasks and not self.in_flight_sp:
                        break
                time.sleep(0.5)

            with self.lock:
                self.phase = "TRAINING"
                self.status_msg = "Phase 1B: Stockfish Depth-8 Teacher Oracle Distillation on On-Policy Blind Spots..."
                rows = list(self.harvested_positions)

            el_sp = time.perf_counter() - self.t0_sp
            print("\n" + "=" * 95)
            print(
                f"[PHASE 1A COMPLETE] Harvested {len(rows):,d} pure-NNUE quiet positions from "
                f"{sum(self.sp_worker_games.values())} v12 self-play games in {el_sp:.1f}s! "
                f"(+{self.sp_w_wins} ={self.sp_draws} -{self.sp_b_wins})"
            )
            print("=" * 95, flush=True)

            # Phase 1B: Multi-Core Stockfish Depth-8 Teacher Oracle Distillation on Priority On-Policy Positions
            print("\n" + "=" * 95)
            print("[PHASE 1B: STOCKFISH TEACHER DISTILLATION] Labeling Top 7,500 On-Policy Blind Spots & Advanced-Pawn Positions (Depth 8)...")
            print("=" * 95, flush=True)
            t0_sf = time.perf_counter()

            # Deduplicate candidate FENs and prioritize advanced passed-pawn / endgame / high TD-surprise positions
            fen_to_rec: Dict[str, Dict[str, Any]] = {}
            for r in rows:
                f = r["fen"]
                if f not in fen_to_rec or r.get("td_surprise", 0.0) > fen_to_rec[f].get("td_surprise", 0.0):
                    fen_to_rec[f] = r

            candidates = list(fen_to_rec.values())
            candidates.sort(
                key=lambda x: float(x.get("td_surprise", 0.0))
                + (0.045 if x.get("has_adv_pawn", False) else 0.0)
                + (0.025 if int(x.get("piece_count", 32)) <= 16 else 0.0),
                reverse=True,
            )
            priority_candidates = candidates[:7500]
            sf_items = [(c["fen"], float(c.get("game_outcome", 0.5))) for c in priority_candidates]

            num_cores = max(2, os.cpu_count() or 8)
            sf_labeler = PersistentSFLabeler(STOCKFISH_EXE, workers=num_cores)
            try:
                batch_size = 750
                for b_start in range(0, len(sf_items), batch_size):
                    sub_items = sf_items[b_start : b_start + batch_size]
                    labeled = sf_labeler.evaluate_chunk(sub_items, depth=8)
                    for item in labeled:
                        self.sf_refined_map[item["fen"]] = (item["target_win_prob"], item["sf_cp"])
                    done_cnt = min(b_start + batch_size, len(sf_items))
                    dt_sf = max(0.1, time.perf_counter() - t0_sf)
                    print(
                        f"  [SF-TEACHER] Distilled {done_cnt:,d}/{len(sf_items):,d} on-policy positions "
                        f"({done_cnt/dt_sf:.0f} pos/s across {num_cores} cores)...",
                        flush=True,
                    )
            finally:
                sf_labeler.close()

            teacher_updated = 0
            for r in rows:
                f = r["fen"]
                if f in self.sf_refined_map:
                    sf_blended_prob, sf_cp = self.sf_refined_map[f]
                    sf_pure_prob = cp_to_win_prob(sf_cp)
                    r["target_win_prob"] = float(0.80 * sf_pure_prob + 0.12 * r["p_search_white"] + 0.08 * r["game_outcome"])
                    r["td_surprise"] = float(abs(sf_pure_prob - r["p_static_white"]))
                    r["sf_teacher"] = True
                    teacher_updated += 1
                else:
                    r["sf_teacher"] = False

            df_sp = pd.DataFrame(rows)
            if os.path.exists(GEN2_SELFPLAY_PARQUET):
                try:
                    df_gen2 = pd.read_parquet(GEN2_SELFPLAY_PARQUET)
                    if "sf_teacher" not in df_gen2.columns:
                        df_gen2["sf_teacher"] = False
                    if "has_adv_pawn" not in df_gen2.columns:
                        df_gen2["has_adv_pawn"] = False
                    df_sp = pd.concat([df_sp, df_gen2], ignore_index=True)
                except Exception:
                    pass

            os.makedirs(os.path.dirname(SELFPLAY_PARQUET), exist_ok=True)
            df_sp.to_parquet(SELFPLAY_PARQUET, index=False)
            el_sf = time.perf_counter() - t0_sf
            high_surprise_cnt = int((df_sp["td_surprise"] >= 0.050).sum()) if len(df_sp) > 0 else 0

            print(
                f"[PHASE 1B COMPLETE] Distilled {teacher_updated:,d} positions with Stockfish Depth-8 Teacher in {el_sf:.1f}s! "
                f"Combined Buffer: {len(df_sp):,d} rows ({high_surprise_cnt:,d} high-surprise blind spots) -> {SELFPLAY_PARQUET}",
                flush=True,
            )

        # Phase 2: Continual Self-Play + STE QAT Training
        if self.epochs > 0:
            from training.train_nnue_v12_selfplay_rl import train_v12_selfplay

            train_v12_selfplay(sp_parquet_path=SELFPLAY_PARQUET, epochs=0, freeze_backbone=True)

        # Phase 2B: Fast 20-game isolated Head-to-Head match (NNUE v12-PureSP vs NNUE v12-PreSP)
        self._run_head_to_head_verification()

        # Phase 3: Distributed 50-Game Extended Master Stockfish Rating Ladder (Skills 6, 8, 10, 12, 14)
        print("\n" + "=" * 95)
        print("[PHASE 3: EXTENDED MASTER LADDER] 50-Game Stockfish Rating Ladder (Skills 6, 8, 10, 12, 14 | 1800-2625 Elo)!")
        print("=" * 95, flush=True)

        with self.engine_lock:
            self.worker_engines.clear()
            self.worker_last_ply.clear()
            self.mahix_engine = NativeSearchEngine(hash_size_mb=128, use_nnue=True, nnue_path=NNUE_V12_PATH)

        if os.path.exists(self.pgn_path):
            os.remove(self.pgn_path)

        with self.lock:
            g_counter = 1
            for sk in self.skill_levels:
                for p_idx in range(1, self.pairs_per_tier + 1):
                    op_name, eco, op_moves = CERTIFICATION_OPENINGS_50[p_idx - 1]
                    tid = f"sf{sk}_p{p_idx:02d}"
                    self.pending_match_tasks.append(
                        {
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
                            "engine_name": "Mahix-NNUE-v12-PureSP-Book-TB",
                        }
                    )
                    g_counter += 2
            self.t0_bench = time.perf_counter()
            self.phase = "BENCHMARK"
            self.status_msg = "Phase 3: Distributed 50-Game Stockfish Rating Ladder"

    def _run_head_to_head_verification(self):
        print("\n" + "=" * 95)
        print("[HEAD-TO-HEAD GAUNTLET] NNUE v12-SelfPlay vs NNUE v12-PreSP (20 Games, Depth 7 / 3500 Nodes)")
        print("=" * 95, flush=True)
        t0 = time.perf_counter()

        # Process 1: New v12-SelfPlay; Process 2: Old v12-PreSP (completely isolated DLL static memory)
        pool_sp = ProcessPoolExecutor(
            max_workers=1,
            initializer=_init_selfplay_worker,
            initargs=(NATIVE_DLL_PATH, NNUE_V12_PATH),
        )
        pool_pre = ProcessPoolExecutor(
            max_workers=1,
            initializer=_init_selfplay_worker,
            initargs=(NATIVE_DLL_PATH, NNUE_V12_PRE_SP_PATH),
        )

        sp_wins = 0
        pre_wins = 0
        draws = 0
        try:
            for pair_i in range(10):
                op_name, eco, op_moves = CERTIFICATION_OPENINGS_50[pair_i]
                for sp_is_white in (True, False):
                    b = chess.Board()
                    for uci in op_moves:
                        try:
                            mv = chess.Move.from_uci(uci)
                            if mv in b.legal_moves:
                                b.push(mv)
                        except Exception:
                            pass

                    win_streak = 0
                    adj_res = None
                    for _ in range(130):
                        if b.is_game_over(claim_draw=True):
                            break
                        legals = list(b.legal_moves)
                        if not legals:
                            break
                        stm_is_sp = (b.turn == chess.WHITE) == sp_is_white
                        active_pool = pool_sp if stm_is_sp else pool_pre
                        mv_str, sc_stm = active_pool.submit(_worker_search_move, b.fen(), 7, 3500).result()
                        best_mv = None
                        if mv_str:
                            try:
                                cand = chess.Move.from_uci(mv_str)
                                if cand in legals:
                                    best_mv = cand
                            except Exception:
                                pass
                        if best_mv is None:
                            best_mv = legals[0]

                        sc_sp = sc_stm if stm_is_sp else -sc_stm
                        if abs(sc_sp) >= 700:
                            win_streak += 1
                            if win_streak >= 4:
                                adj_res = 1.0 if sc_sp > 0 else 0.0
                                break
                        else:
                            win_streak = 0
                        b.push(best_mv)

                    if adj_res is not None:
                        sp_score = adj_res
                    else:
                        res_str = b.result(claim_draw=True)
                        if res_str == "1-0":
                            sp_score = 1.0 if sp_is_white else 0.0
                        elif res_str == "0-1":
                            sp_score = 0.0 if sp_is_white else 1.0
                        else:
                            sp_score = 0.5

                    if sp_score == 1.0:
                        sp_wins += 1
                    elif sp_score == 0.0:
                        pre_wins += 1
                    else:
                        draws += 1
        finally:
            pool_sp.shutdown(wait=False)
            pool_pre.shutdown(wait=False)

        tot = sp_wins + pre_wins + draws
        pts = sp_wins + 0.5 * draws
        pct = (pts / tot * 100.0) if tot > 0 else 50.0
        elo_gain = -400.0 * math.log10(1.0 / max(0.05, min(0.95, pts / max(1, tot))) - 1.0)
        dt = time.perf_counter() - t0
        self.h2h_summary = {
            "games": tot,
            "sp_score": pts,
            "sp_wins": sp_wins,
            "draws": draws,
            "pre_sp_wins": pre_wins,
            "win_pct": pct,
            "elo_diff": elo_gain,
            "elapsed_s": dt,
        }
        print(
            f"[H2H RESULT] NNUE v12-SelfPlay vs NNUE v12-PreSP: {pts:.1f}/{tot} ({pct:.1f}%) "
            f"| +{sp_wins} ={draws} -{pre_wins} ({elo_gain:+.1f} Elo) in {dt:.1f}s!",
            flush=True,
        )

    def claim_task(self, worker_id: str, supports_sp: bool = False) -> Dict[str, Any]:
        now = time.perf_counter()
        with self.lock:
            if self.phase == "SELFPLAY":
                # Requeue expired self-play chunks (> 120s)
                expired = [cid for cid, (ts, _) in self.in_flight_sp.items() if now - ts > 120.0]
                for cid in expired:
                    _, ctask = self.in_flight_sp.pop(cid)
                    self.pending_sp_tasks.insert(0, ctask)

                if supports_sp:
                    if self.pending_sp_tasks:
                        ctask = self.pending_sp_tasks.pop(0)
                        self.in_flight_sp[ctask["chunk_id"]] = (now, ctask)
                        return ctask
                    elif self.in_flight_sp:
                        return {
                            "wait": True,
                            "status": f"Finishing final {len(self.in_flight_sp)} self-play chunks...",
                        }
                    else:
                        return {"wait": True, "status": "Transitioning to Phase 2 Training..."}
                else:
                    # Fallback for older worker.py without sp=1: give Stockfish depth-10 refinement chunk
                    if self.pending_legacy_sf_chunks:
                        ltask = self.pending_legacy_sf_chunks.pop(0)
                        self.in_flight_legacy_sf[ltask["chunk_id"]] = (now, ltask)
                        return ltask
                    return {
                        "wait": True,
                        "status": "Phase 1 Self-Play in progress (run curl.exe -O http://192.168.50.1:8000/worker.py for native C++ self-play)...",
                    }

            elif self.phase in ("TRAINING", "TEACHER_ORACLE"):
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
                    return {
                        "wait": True,
                        "status": f"Waiting for final {len(self.in_flight_matches)} match pairs...",
                    }
                else:
                    self.phase = "DONE"
                    return {"done": True}

            else:
                return {"done": True}

    def submit_task(self, data: Dict[str, Any]) -> Dict[str, Any]:
        ttype = data.get("task_type")
        worker_id = data.get("worker_id", "Unknown")

        if ttype == "selfplay_chunk":
            cid = data.get("chunk_id")
            positions = data.get("positions", [])
            games_played = int(data.get("games", data.get("games_played", 0)))
            w_w = int(data.get("w_wins", 0))
            b_w = int(data.get("b_wins", 0))
            dr = int(data.get("draws", 0))

            with self.lock:
                if cid in self.in_flight_sp:
                    self.in_flight_sp.pop(cid, None)
                    self.completed_sp_chunks += 1
                    self.harvested_positions.extend(positions)
                    self.sp_worker_games[worker_id] = self.sp_worker_games.get(worker_id, 0) + games_played
                    self.sp_w_wins += w_w
                    self.sp_b_wins += b_w
                    self.sp_draws += dr

                    # Populate fallback Stockfish refinement queue with high-surprise FENs in case legacy worker connects
                    high_items = [
                        (i, p["fen"], p.get("game_outcome", 0.5))
                        for i, p in enumerate(positions)
                        if p.get("td_surprise", 0.0) >= 0.06
                    ]
                    if len(high_items) >= 32 and len(self.pending_legacy_sf_chunks) < 10:
                        self.legacy_chunk_seq += 1
                        self.pending_legacy_sf_chunks.append(
                            {
                                "task_type": "label_chunk",
                                "chunk_id": self.legacy_chunk_seq,
                                "items": high_items[:64],
                                "depth": 10,
                            }
                        )

                    tot_games = sum(self.sp_worker_games.values())
                    target_games = self.total_sp_chunks * self.games_per_chunk
                    el = max(0.1, time.perf_counter() - self.t0_sp)
                    rate = tot_games / el
                    eta_s = max(0.0, (target_games - tot_games) / max(0.1, rate))

                    print(
                        f"[SELF-PLAY] [{worker_id}] [Chunk #{int(cid):02d}] +{len(positions)} quiet pos "
                        f"| Chunks: {self.completed_sp_chunks:02d}/{self.total_sp_chunks:02d} "
                        f"| Games: {tot_games}/{target_games} ({rate:.1f} g/s) "
                        f"| Harvested: {len(self.harvested_positions):,d} pos | ETA: {eta_s:.0f}s",
                        flush=True,
                    )

                tot_games = sum(self.sp_worker_games.values())
                target_games = self.total_sp_chunks * self.games_per_chunk
                return {
                    "ok": True,
                    "progress": {
                        "done_chunks": self.completed_sp_chunks,
                        "total_chunks": self.total_sp_chunks,
                        "positions": len(self.harvested_positions),
                        "total_positions": len(self.harvested_positions),
                        "games": tot_games,
                        "target_games": target_games,
                        "eta_min": eta_s / 60.0 if "eta_s" in locals() else 0.0,
                    },
                }

        elif ttype == "label_chunk":
            cid = data.get("chunk_id")
            results = data.get("results", [])
            with self.lock:
                self.in_flight_legacy_sf.pop(cid, None)
                for item in results:
                    if len(item) >= 3:
                        _, fn, cp_val = item[0], item[1], item[2]
                        self.sf_refined_map[fn] = cp_to_win_prob(cp_val)
                print(
                    f"[SF-REFINE] [{worker_id}] [Chunk #{cid}] Refined {len(results)} high-surprise self-play positions with Stockfish!",
                    flush=True,
                )
                return {
                    "ok": True,
                    "progress": {
                        "done": len(self.sf_refined_map),
                        "total": max(1, len(self.harvested_positions)),
                        "pct": 100.0,
                        "eta_min": 0.1,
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

    def compute_move(self, fen: str, time_limit: float, moves: Optional[List[str]] = None, client_ip: str = "127.0.0.1") -> str:
        if moves:
            b = chess.Board()
            try:
                for uci in moves:
                    b.push_uci(uci)
            except Exception:
                b = chess.Board(fen)
        else:
            b = chess.Board(fen)
        legal = list(b.legal_moves)
        if not legal:
            return ""
        cur_ply = len(b.move_stack)
        with self.engine_lock:
            eng = self.worker_engines.get(client_ip)
            if eng is None:
                eng = NativeSearchEngine(hash_size_mb=128, use_nnue=True, nnue_path=NNUE_V12_PATH)
                self.worker_engines[client_ip] = eng
                self.worker_last_ply[client_ip] = 0
            if cur_ply < self.worker_last_ply.get(client_ip, 0):
                eng.clear()
            self.worker_last_ply[client_ip] = cur_ply
            res = eng.search(b, time_limit=time_limit)
        mv = res.best_move if (res.best_move and res.best_move in legal) else legal[0]
        return mv.uci()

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
            "engine": "Mahix-NNUE-v12-PureNNUE-SelfPlay-Gen2",
            "selfplay_games_generated": sum(self.sp_worker_games.values()),
            "selfplay_positions_harvested": len(self.harvested_positions),
            "selfplay_worker_games": self.sp_worker_games,
            "head_to_head_vs_pre_sp": self.h2h_summary,
            "total_games": tot_games,
            "score": tot_score,
            "win_pct": win_frac * 100.0,
            "record": {"wins": tot_w, "draws": tot_d, "losses": tot_l},
            "estimated_elo": est_elo,
            "worker_games": self.worker_game_counts,
            "tier_results": self.tier_results,
            "elapsed_seconds": el,
        }
        with open(self.json_path, "w", encoding="utf-8") as jf:
            json.dump(summary, jf, indent=2)

        print("\n" + "=" * 95)
        print("[BENCHMARK COMPLETE] MAHIX PURE-NNUE v12 + BOOK + SYZYGY SELF-PLAY (GEN 2) RESULTS!")
        print(f"  Self-Play Harvest    : {len(self.harvested_positions):,d} quiet positions ({sum(self.sp_worker_games.values())} games)")
        if self.h2h_summary:
            print(
                f"  H2H vs Pre-SP v12    : {self.h2h_summary['sp_score']:.1f} / {self.h2h_summary['games']} "
                f"({self.h2h_summary['win_pct']:.1f}%, {self.h2h_summary['elo_diff']:+.1f} Elo)"
            )
        print(f"  Ladder Overall Score : {tot_score:.1f} / {tot_games} ({win_frac*100.0:.1f}%) [Pre-SP v12 was 35.5/50]")
        print(f"  Match Record (+ = -) : +{tot_w} ={tot_d} -{tot_l}")
        print(f"  Estimated Performance: ~{est_elo:.0f} Elo [Pre-SP v12 was ~1671 Elo]")
        print(f"  Worker Games Played  : {self.worker_game_counts}")
        print("-" * 95)
        for sk in self.skill_levels:
            st = self.tier_results[sk]
            pct = (st["score"] / st["games"] * 100.0) if st["games"] > 0 else 0.0
            print(
                f"  Skill {sk:<2d} (~{NOMINAL_ELO[sk]} Elo) : {st['score']:4.1f} / {st['games']:2d} ({pct:5.1f}%) "
                f"| +{st['wins']} ={st['draws']} -{st['losses']}"
            )
        print("=" * 95, flush=True)


coord: Optional[SelfPlayPipelineCoordinatorV12] = None


class CoordinatorHandlerV12SP(BaseHTTPRequestHandler):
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

        elif self.path == "/mahix_m18_core.dll":
            with open(NATIVE_DLL_PATH, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        elif self.path == "/current_nnue.bin":
            with open(NNUE_V12_PATH, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        elif self.path == "/master_book.bin":
            with open(MASTER_BOOK_PATH, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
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
            supports_sp = False
            if "?" in self.path:
                qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
                worker_id = qs.get("worker", [worker_id])[0]
                supports_sp = qs.get("sp", ["0"])[0] == "1"
            task = coord.claim_task(worker_id, supports_sp=supports_sp)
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
            client_ip = self.client_address[0] if self.client_address else "127.0.0.1"
            mv = coord.compute_move(body.get("fen", ""), body.get("time", 0.250), body.get("moves"), client_ip=client_ip)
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
    num_cores = max(2, os.cpu_count() or 4)
    sp_pool: Optional[PersistentSelfPlayPool] = None

    try:
        while True:
            task = coord.claim_task(worker_id, supports_sp=True)
            if task.get("done"):
                break
            if task.get("wait"):
                if sp_pool is not None and coord.phase != "SELFPLAY":
                    sp_pool.close()
                    sp_pool = None
                time.sleep(1.0)
                continue

            ttype = task.get("task_type")
            if ttype == "selfplay_chunk":
                sp_nnue = NNUE_V12_PATH
                if sp_pool is None:
                    sp_pool = PersistentSelfPlayPool(NATIVE_DLL_PATH, sp_nnue, workers=num_cores)
                cid = task["chunk_id"]
                games_spec = task["game_specs"]
                max_depth = int(task.get("max_depth", 7))
                max_nodes = int(task.get("max_nodes", 3500))
                sp_res = sp_pool.run_selfplay_chunk(
                    NATIVE_DLL_PATH, sp_nnue, games_spec, max_depth=max_depth, max_nodes=max_nodes
                )
                coord.submit_task(
                    {
                        "task_type": "selfplay_chunk",
                        "chunk_id": cid,
                        "worker_id": worker_id,
                        "positions": sp_res["positions"],
                        "games": sp_res["games"],
                        "total_plies": sp_res["total_plies"],
                        "w_wins": sp_res["w_wins"],
                        "b_wins": sp_res["b_wins"],
                        "draws": sp_res["draws"],
                    }
                )

            elif ttype == "play_pair":
                if sp_pool is not None:
                    sp_pool.close()
                    sp_pool = None
                tid = task["task_id"]
                pair_idx = task["pair_idx"]
                op_info = (task["opening_name"], task["eco"], task["opening_moves"])
                sk = task["skill_level"]
                tl = task["time_limit"]
                eng_name = task["engine_name"]
                res1 = play_single_game(
                    task["g1_idx"], server_url, sf_exe, True, op_info, sk, tl, 150, eng_name, worker_id
                )
                res2 = play_single_game(
                    task["g2_idx"], server_url, sf_exe, False, op_info, sk, tl, 150, eng_name, worker_id
                )
                coord.submit_task(
                    {
                        "task_type": "play_pair",
                        "task_id": tid,
                        "skill_level": sk,
                        "pair_idx": pair_idx,
                        "worker_id": worker_id,
                        "g1": res1,
                        "g2": res2,
                    }
                )
    finally:
        if sp_pool is not None:
            sp_pool.close()


def build_mnn6_swa_soup():
    import numpy as np
    models_dir = os.path.dirname(NNUE_V12_PATH)
    p_step4 = os.path.join(models_dir, "mahix_nnue_v14_mnn6_step4.bin")
    p_gen7 = os.path.join(models_dir, "mahix_nnue_v14_mnn6_gen7.bin")
    p_gen8 = os.path.join(models_dir, "mahix_nnue_v15_mnn6_gen8.bin")
    p_soup = os.path.join(models_dir, "mahix_nnue_v15_mnn6_swa_soup.bin")

    if os.path.exists(p_step4) and os.path.exists(p_gen7) and os.path.exists(p_gen8):
        with open(p_step4, "rb") as f4, open(p_gen7, "rb") as f7, open(p_gen8, "rb") as f8:
            hdr = f4.read(12)
            _ = f7.read(12)
            _ = f8.read(12)
            w4 = np.frombuffer(f4.read(), dtype=np.float32)
            w7 = np.frombuffer(f7.read(), dtype=np.float32)
            w8 = np.frombuffer(f8.read(), dtype=np.float32)
        w_soup = (0.55 * w4 + 0.25 * w7 + 0.20 * w8).astype(np.float32)
        raw_bytes = hdr + w_soup.tobytes()
        for dst in (p_soup, NNUE_V12_PATH, NNUE_V12_SP_PATH, os.path.join(models_dir, "mahix_nnue_v13.bin")):
            with open(dst, "wb") as fo:
                fo.write(raw_bytes)
        print(f"[SWA MODEL SOUP] Blended 55% Step-4 + 25% Gen-7 + 20% Gen-8 MNN6 -> {p_soup}", flush=True)


def harvest_fastsearch_pgn_and_train_aligned_gen8():
    import io
    import ctypes
    import chess.pgn
    import numpy as np
    from training.train_nnue_v12_selfplay_rl import train_v12_selfplay

    pgn_file = os.path.join(
        PROJECT_ROOT,
        "experiments",
        "stockfish_benchmark",
        "mahix_nnue_v14_mnn6_gen7_fastsearch_extended_ladder_50g.pgn",
    )
    if os.path.exists(pgn_file) and os.path.exists(SELFPLAY_PARQUET):
        print("\n" + "=" * 95)
        print("[PHASE 1B: MASTER LADDER PGN DISTILLATION] Harvesting 50 New Master Games (17.0/50 Run) with SF Depth-9 Oracle...")
        print("=" * 95, flush=True)
        df_existing = pd.read_parquet(SELFPLAY_PARQUET)
        seen_fens = set(df_existing["fen"].unique())

        dll = ctypes.CDLL(NATIVE_DLL_PATH)
        dll.mahix_load_nnue.argtypes = [ctypes.c_char_p]
        dll.mahix_load_nnue.restype = ctypes.c_int
        dll.mahix_evaluate_nnue.argtypes = [ctypes.c_char_p]
        dll.mahix_evaluate_nnue.restype = ctypes.c_int

        gen7_bin = os.path.join(os.path.dirname(NNUE_V12_PATH), "mahix_nnue_v14_mnn6_gen7.bin")
        dll.mahix_load_nnue(gen7_bin.encode("utf-8"))

        new_candidates = []
        with open(pgn_file, "r", encoding="utf-8", errors="ignore") as pf:
            while True:
                game = chess.pgn.read_game(pf)
                if game is None:
                    break
                res_hdr = game.headers.get("Result", "1/2-1/2")
                if res_hdr == "1-0":
                    g_out = 1.0
                elif res_hdr == "0-1":
                    g_out = 0.0
                else:
                    g_out = 0.5
                board = game.board()
                ply_idx = 0
                for mv in game.mainline_moves():
                    board.push(mv)
                    ply_idx += 1
                    if ply_idx < 10 or board.is_check() or board.is_game_over():
                        continue
                    fen = board.fen()
                    if fen in seen_fens:
                        continue
                    seen_fens.add(fen)
                    st_stm = int(dll.mahix_evaluate_nnue(fen.encode("utf-8")))
                    st_white = st_stm if board.turn == chess.WHITE else -st_stm
                    p_mask = board.pieces(chess.PAWN, chess.WHITE) | board.pieces(chess.PAWN, chess.BLACK)
                    has_adv = any( chess.square_rank(sq) in (1, 2, 5, 6) for sq in p_mask )
                    new_candidates.append(
                        {
                            "fen": fen,
                            "game_outcome": g_out,
                            "static_cp_white": st_white,
                            "has_adv_pawn": has_adv,
                        }
                    )

        if new_candidates:
            t0_sf = time.perf_counter()
            sf_items = [(c["fen"], c["game_outcome"]) for c in new_candidates]
            num_cores = max(2, os.cpu_count() or 8)
            sf_labeler = PersistentSFLabeler(STOCKFISH_EXE, workers=num_cores)
            sf_map = {}
            try:
                batch_sz = 600
                for b_start in range(0, len(sf_items), batch_sz):
                    sub = sf_items[b_start : b_start + batch_sz]
                    labeled = sf_labeler.evaluate_chunk(sub, depth=9)
                    for item in labeled:
                        sf_map[item["fen"]] = (item["target_win_prob"], item["sf_cp"])
            finally:
                sf_labeler.close()

            new_rows = []
            for c in new_candidates:
                f = c["fen"]
                if f in sf_map:
                    sf_prob, sf_cp = sf_map[f]
                    st_prob = cp_to_win_prob(c["static_cp_white"])
                    td_surp = abs(sf_prob - st_prob)
                    new_rows.append(
                        {
                            "fen": f,
                            "target_win_prob": float(0.88 * sf_prob + 0.12 * c["game_outcome"]),
                            "td_surprise": float(max(td_surp, 0.065 if abs(sf_cp - c["static_cp_white"]) >= 85 else td_surp)),
                            "search_cp_white": int(sf_cp),
                            "static_cp_white": int(c["static_cp_white"]),
                            "sf_teacher": True,
                            "has_adv_pawn": bool(c["has_adv_pawn"]),
                        }
                    )

            df_merged = pd.concat([df_existing, pd.DataFrame(new_rows)], ignore_index=True)
            df_merged.to_parquet(SELFPLAY_PARQUET, index=False)
            print(
                f"[PHASE 1B COMPLETE] Distilled {len(new_rows):,d} new Master Ladder positions in {time.perf_counter()-t0_sf:.1f}s "
                f"-> Total Buffer: {len(df_merged):,d} rows ({df_merged['fen'].nunique():,d} unique FENs)!",
                flush=True,
            )

    # Phase 2: Basis-Aligned MNN6 Gen 8 Continual Training initialized directly from Gen 7 MNN6 Champion
    train_v12_selfplay(sp_parquet_path=SELFPLAY_PARQUET, epochs=3)

    # Blend 100% Basis-Aligned SWA Soup (65% Gen-8-Aligned + 35% Gen-7 Champion — identical h2_weight basis!)
    models_dir = os.path.dirname(NNUE_V12_PATH)
    p_gen7 = os.path.join(models_dir, "mahix_nnue_v14_mnn6_gen7.bin")
    p_gen8_al = os.path.join(models_dir, "mahix_nnue_v15_mnn6_gen8_aligned.bin")
    p_soup_al = os.path.join(models_dir, "mahix_nnue_v15_mnn6_gen8_aligned_soup.bin")
    if os.path.exists(p_gen7) and os.path.exists(p_gen8_al):
        with open(p_gen7, "rb") as f7, open(p_gen8_al, "rb") as f8:
            hdr = f7.read(12)
            _ = f8.read(12)
            w7 = np.frombuffer(f7.read(), dtype=np.float32)
            w8 = np.frombuffer(f8.read(), dtype=np.float32)
        w_soup = (0.65 * w8 + 0.35 * w7).astype(np.float32)
        raw_bytes = hdr + w_soup.tobytes()
        for dst in (p_soup_al, NNUE_V12_PATH, NNUE_V12_SP_PATH, os.path.join(models_dir, "mahix_nnue_v13.bin")):
            with open(dst, "wb") as fo:
                fo.write(raw_bytes)
        print(
            f"[BASIS-ALIGNED SWA SOUP] Blended 65% Gen-8-Aligned + 35% Gen-7 Champion -> {p_soup_al}",
            flush=True,
        )


def main():
    models_dir = os.path.dirname(NNUE_V12_PATH)
    p_mnn7_champ = os.path.join(models_dir, "mahix_nnue_v18_mnn7_frozen_backbone.bin")
    p_gen9 = os.path.join(models_dir, "mahix_nnue_v15_mnn6_gen9_clean.bin")
    if os.path.exists(p_gen9):
        shutil.copy2(p_gen9, NNUE_V12_PRE_SP_PATH)
    if os.path.exists(p_mnn7_champ):
        for dst in (NNUE_V12_PATH, NNUE_V12_SP_PATH, os.path.join(models_dir, "mahix_nnue_v13.bin")):
            shutil.copy2(p_mnn7_champ, dst)
        print(f"[CHAMPION RESTORED] Active model set to MNN7 Frozen-Backbone Champion (23.0/50) -> {p_mnn7_champ}", flush=True)

    global coord
    coord = SelfPlayPipelineCoordinatorV12(total_sp_chunks=0, games_per_chunk=16, epochs=0)

    httpd = ThreadedHTTPServer(("0.0.0.0", 8000), CoordinatorHandlerV12SP)
    print("=" * 95)
    print("[MAHIX] MNN7 CHAMPION (23.0/50) + ROOT FAIL-LOW GUARD & HISTORY ROOT LMR SEARCH UPGRADE")
    print("  Active Model    : models/mahix_nnue_v18_mnn7_frozen_backbone.bin (23.0/50 All-Time Champion, 100% Untouched)")
    print("  Search Upgrades : Aborted-Iteration Root Fail-Low Guard + History Root LMR + 0.85 Soft Cutoff")
    print("=" * 95, flush=True)

    t_server = threading.Thread(target=httpd.serve_forever, daemon=True)
    t_server.start()

    t_local = threading.Thread(target=run_local_worker, daemon=True)
    t_local.start()

    while coord.phase != "DONE":
        time.sleep(1.0)
    time.sleep(2.0)
    httpd.shutdown()


if __name__ == "__main__":
    main()
