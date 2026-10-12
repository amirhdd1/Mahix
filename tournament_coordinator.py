#!/usr/bin/env python3
"""
tournament_coordinator.py — Distributed Dual-Laptop Rating Ladder & Match Coordinator.
Runs on Laptop 1 (http://192.168.50.1:8000).
- Supports Multi-Tier Rating Ladder (--ladder 4,6,8,10) to find the exact Elo level of Mahix.
- Distributes games dynamically between Local Worker 1 (Laptop 1) and Remote Worker 2 (Laptop 2).
- Serves worker.py and stockfish.exe directly to Laptop 2.
- Handles centralized C++ neural evaluations, PGN archiving, and live scoreboard.
"""

import os
import sys
import time
import math
import json
import argparse
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler
from typing import Dict, List, Tuple, Any, Optional

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import chess
import chess.engine
import chess.pgn
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from experiments.E018_release_candidate_certification.certification_openings import CERTIFICATION_OPENINGS_50
from engine.search.policy_guided_search import PolicyGuidedSearchEngine
from engine.search.native_search import NativeSearchEngine

STOCKFISH_EXE = os.path.join(
    PROJECT_ROOT, "tools", "stockfish", "stockfish-windows-x86-64-universal.exe"
)

NOMINAL_ELO = {
    0: 925,
    1: 1120,
    2: 1250,
    3: 1380,
    4: 1500,
    5: 1650,
    6: 1800,
    7: 1950,
    8: 2100,
    9: 2250,
    10: 2400,
    12: 2700,
    14: 2950,
    16: 3150,
    18: 3350,
    20: 3500,
}

class TournamentManager:
    def __init__(
        self,
        skill_levels: List[int],
        pairs_per_tier: int = 10,
        time_limit: float = 0.250,
        engine_type: str = "pv_v5"
    ):
        self.lock = threading.Lock()
        self.skill_levels = skill_levels
        self.pairs_per_tier = pairs_per_tier
        self.time_limit = time_limit
        self.engine_type = engine_type
        self.engine_name = f"Mahix-{engine_type.upper()}"
        self.openings = CERTIFICATION_OPENINGS_50[:pairs_per_tier]

        # Total games = tiers * pairs * 2
        self.total_games = len(self.skill_levels) * len(self.openings) * 2

        # Build task queue
        self.task_queue: List[Dict[str, Any]] = []
        global_game_counter = 1
        for s in self.skill_levels:
            for p_idx in range(1, len(self.openings) + 1):
                op_info = self.openings[p_idx - 1]
                task = {
                    "task_id": f"sf{s}_p{p_idx:02d}",
                    "skill_level": s,
                    "pair_idx": p_idx,
                    "opening_name": op_info[0],
                    "eco": op_info[1],
                    "opening_moves": op_info[2],
                    "time_limit": self.time_limit,
                    "engine_name": self.engine_name,
                    "g1_idx": global_game_counter,
                    "g2_idx": global_game_counter + 1,
                }
                global_game_counter += 2
                self.task_queue.append(task)

        self.assigned_tasks: Dict[str, str] = {}
        self.completed_tasks: Dict[str, Dict[str, Any]] = {}

        # Per-tier tracking
        self.tier_stats = {}
        for s in self.skill_levels:
            self.tier_stats[s] = {
                "nominal_elo": NOMINAL_ELO.get(s, 1000 + s * 125),
                "games": 0,
                "wins": 0,
                "draws": 0,
                "losses": 0,
                "score": 0.0,
            }

        # Overall ladder tracking
        self.wins = 0
        self.draws = 0
        self.losses = 0
        self.cum_score = 0.0
        self.start_time = time.perf_counter()

        self.out_dir = os.path.join(PROJECT_ROOT, "experiments", "recreation_match")
        os.makedirs(self.out_dir, exist_ok=True)
        tier_str = "_".join(str(s) for s in self.skill_levels)
        self.pgn_path = os.path.join(self.out_dir, f"mahix_ladder_sf{tier_str}_{self.total_games}g.pgn")
        self.json_path = os.path.join(self.out_dir, f"mahix_ladder_sf{tier_str}_{self.total_games}g_results.json")

        # Clear PGN file
        with open(self.pgn_path, "w", encoding="utf-8") as f:
            f.write("")

        # Initialize dedicated search engine instance for neural queries
        print(f"Initializing central Mahix engine ({self.engine_type})...")
        dll_path = os.path.join(PROJECT_ROOT, "native", "mahix_m18_core.dll")
        if self.engine_type == "pv_v5":
            self.search_engine = PolicyGuidedSearchEngine(
                model_path=os.path.join(PROJECT_ROOT, "models", "fixed_pv_v5.onnx"),
                value_model_path=os.path.join(PROJECT_ROOT, "models", "fixed_t2_v4.onnx"),
                dll_path=dll_path,
                search_policy="tactical_adaptive",
                use_see=True,
            )
        else:
            self.search_engine = NativeSearchEngine(
                model_path=os.path.join(PROJECT_ROOT, "models", "fixed_t2_v4.onnx"),
                dll_path=dll_path,
                search_policy="tactical_adaptive",
                use_see=True,
            )
        self.engine_lock = threading.Lock()

    def claim_task(self, worker_id: str) -> Dict[str, Any]:
        with self.lock:
            if not self.task_queue:
                return {"done": True}
            task = self.task_queue.pop(0)
            self.assigned_tasks[task["task_id"]] = worker_id
            resp = dict(task)
            resp["done"] = False
            return resp

    def compute_move(self, fen: str, time_limit: float) -> str:
        b = chess.Board(fen)
        with self.engine_lock:
            res = self.search_engine.search(b, time_limit=time_limit)
        return res.best_move.uci() if res.best_move else None

    def submit_pair(self, data: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            task_id = data.get("task_id", f"p_{data.get('pair_idx')}")
            skill = data.get("skill_level", 2)
            worker_id = data.get("worker_id", "Unknown")
            g1 = data["g1"]
            g2 = data["g2"]

            self.completed_tasks[task_id] = data

            # Record tier stats
            if skill in self.tier_stats:
                t_stat = self.tier_stats[skill]
                for g in [g1, g2]:
                    sc = g["mahix_score"]
                    t_stat["score"] += sc
                    t_stat["games"] += 1
                    if sc == 1.0: t_stat["wins"] += 1
                    elif sc == 0.5: t_stat["draws"] += 1
                    else: t_stat["losses"] += 1

            # Record overall stats
            for g in [g1, g2]:
                sc = g["mahix_score"]
                self.cum_score += sc
                if sc == 1.0: self.wins += 1
                elif sc == 0.5: self.draws += 1
                else: self.losses += 1

            # Append to PGN
            with open(self.pgn_path, "a", encoding="utf-8") as f_pgn:
                f_pgn.write(g1["pgn_text"] + "\n\n")
                f_pgn.write(g2["pgn_text"] + "\n\n")

            completed_games = len(self.completed_tasks) * 2
            cur_pct = (self.cum_score / completed_games) * 100.0 if completed_games > 0 else 0.0
            elapsed = time.perf_counter() - self.start_time
            rate = completed_games / elapsed if elapsed > 0 else 1
            eta_s = (self.total_games - completed_games) / rate if rate > 0 else 0

            # Tier specific progress
            t_stat = self.tier_stats.get(skill, {})
            t_pct = (t_stat.get("score", 0) / t_stat.get("games", 1)) * 100.0

            print(f"\n[REPORT] [{worker_id}] [{task_id}] (SF{skill}) Finished: "
                  f"G1={g1['result']}, G2={g2['result']} | "
                  f"SF{skill} Score: {t_stat.get('score', 0):.1f}/{t_stat.get('games', 0)} ({t_pct:.1f}%) | "
                  f"Ladder: {self.cum_score:.1f}/{completed_games} ({cur_pct:.1f}%) [+{self.wins} ={self.draws} -{self.losses}] | ETA: {eta_s/60:.1f}m", flush=True)

            scoreboard = {
                "games": completed_games,
                "score": self.cum_score,
                "pct": cur_pct,
                "wins": self.wins,
                "draws": self.draws,
                "losses": self.losses,
                "eta_min": eta_s / 60.0,
                "is_complete": completed_games >= self.total_games,
            }

            if completed_games >= self.total_games:
                self.finalize_tournament()

            return {"success": True, "scoreboard": scoreboard}

    def finalize_tournament(self):
        total_time = time.perf_counter() - self.start_time
        final_pct = (self.cum_score / self.total_games) * 100.0 if self.total_games > 0 else 0.0

        # Calculate tier ratings
        tier_reports = {}
        for s in self.skill_levels:
            t = self.tier_stats[s]
            g = t["games"]
            sc = t["score"]
            if g > 0:
                pct = sc / g
                pct_clamped = max(0.001, min(0.999, pct))
                delta = -400.0 * math.log10((1.0 - pct_clamped) / pct_clamped)
                perf_elo = t["nominal_elo"] + delta
            else:
                pct = 0.0
                perf_elo = t["nominal_elo"]
                delta = 0.0
            tier_reports[f"SF{s}"] = {
                "nominal_elo": t["nominal_elo"],
                "games": g,
                "score": sc,
                "score_pct": pct * 100.0,
                "record": f"+{t['wins']} ={t['draws']} -{t['losses']}",
                "perf_elo": perf_elo,
                "delta": delta,
            }

        # Calculate estimated engine rating level (50% parity point via linear regression/interpolation)
        # Find where score crosses or is closest to 50%
        valid_points = []
        for s in self.skill_levels:
            r = tier_reports[f"SF{s}"]
            if r["games"] > 0:
                valid_points.append((r["nominal_elo"], r["score_pct"]))

        estimated_level_elo = 2000.0
        if len(valid_points) >= 2:
            xs = [p[0] for p in valid_points]
            ys = [p[1] for p in valid_points]
            if min(ys) >= 80.0:
                # Still dominating highest tier
                estimated_level_elo = max(xs) + 400.0 * math.log10(min(ys) / max(1.0, 100.0 - min(ys)))
            elif max(ys) <= 20.0:
                # Below lowest tier
                estimated_level_elo = min(xs) - 400.0 * math.log10(max(1.0, 100.0 - max(ys)) / max(ys))
            else:
                p_fit = np.polyfit(xs, ys, 1)
                slope, intercept = p_fit[0], p_fit[1]
                if slope < -0.001:
                    estimated_level_elo = (50.0 - intercept) / slope
                else:
                    estimated_level_elo = np.mean([tier_reports[f"SF{s}"]["perf_elo"] for s in self.skill_levels])
        elif len(valid_points) == 1:
            estimated_level_elo = tier_reports[f"SF{self.skill_levels[0]}"]["perf_elo"]

        summary = {
            "engine": self.engine_name,
            "engine_type": self.engine_type,
            "skill_tiers_tested": self.skill_levels,
            "pairs_per_tier": self.pairs_per_tier,
            "total_games": self.total_games,
            "overall_score": self.cum_score,
            "overall_pct": final_pct,
            "overall_record": {"wins": self.wins, "draws": self.draws, "losses": self.losses},
            "estimated_engine_level_elo": estimated_level_elo,
            "tier_breakdown": tier_reports,
            "total_elapsed_seconds": total_time,
            "pgn_path": self.pgn_path,
        }

        with open(self.json_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        print("\n" + "=" * 95)
        print("[LADDER COMPLETE] DISTRIBUTED RATING LADDER TOURNAMENT COMPLETED!")
        print(f"  Engine Under Test   : {self.engine_name}")
        print(f"  Total Games Played  : {self.total_games} across {len(self.skill_levels)} Stockfish Tiers")
        print(f"  Overall Score       : {self.cum_score:.1f} / {self.total_games} ({final_pct:.1f}%)")
        print(f"  Overall Record      : +{self.wins} Wins, ={self.draws} Draws, -{self.losses} Losses")
        print(f"  Duration            : {total_time:.1f}s ({total_time/60:.2f} min)")
        print(f"  [*] ESTIMATED ENGINE LEVEL: ~{estimated_level_elo:.1f} ELO (50% Parity Point)")
        print("-" * 95)
        print(f"{'Tier':<10} | {'Nominal Elo':<12} | {'Games':<6} | {'Score':<8} | {'Win %':<8} | {'Record':<14} | {'Perf Elo':<10}")
        print("-" * 95)
        for s in self.skill_levels:
            r = tier_reports[f"SF{s}"]
            print(f"SF-{s:<7} | {r['nominal_elo']:<12} | {r['games']:<6} | {r['score']:<8.1f} | {r['score_pct']:<7.1f}% | {r['record']:<14} | {r['perf_elo']:<10.1f}")
        print("=" * 95)
        print(f"  PGN Saved To        : {self.pgn_path}")
        print(f"  JSON Saved To       : {self.json_path}")
        print("=" * 95, flush=True)

# Global tournament manager instance
tm: Optional[TournamentManager] = None

class CoordinatorHTTPHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass  # Suppress noisy logging

    def do_GET(self):
        if self.path.startswith("/worker.py"):
            worker_path = os.path.join(PROJECT_ROOT, "dist", "worker.py")
            if os.path.exists(worker_path):
                with open(worker_path, "rb") as f:
                    content = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
            else:
                self.send_error(404)

        elif self.path.startswith("/stockfish.exe"):
            if os.path.exists(STOCKFISH_EXE):
                with open(STOCKFISH_EXE, "rb") as f:
                    content = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
            else:
                self.send_error(404)

        elif self.path.startswith("/api/claim_pair"):
            worker_id = "Remote-Worker"
            if "worker=" in self.path:
                try:
                    worker_id = self.path.split("worker=")[1].split("&")[0]
                except Exception:
                    pass
            task = tm.claim_task(worker_id)
            data = json.dumps(task).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        elif self.path.startswith("/api/status"):
            with tm.lock:
                status = {
                    "completed_games": len(tm.completed_tasks) * 2,
                    "total_games": tm.total_games,
                    "score": tm.cum_score,
                    "wins": tm.wins,
                    "draws": tm.draws,
                    "losses": tm.losses,
                    "tier_stats": tm.tier_stats,
                }
            data = json.dumps(status).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        else:
            self.send_error(404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}

        if self.path == "/api/search":
            fen = body.get("fen")
            t_limit = body.get("time", 0.250)
            mv = tm.compute_move(fen, t_limit)
            resp = json.dumps({"move": mv}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        elif self.path == "/api/submit_pair":
            result = tm.submit_pair(body)
            resp = json.dumps(result).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)
        else:
            self.send_error(404)

def run_local_worker(worker_id: str = "Worker-1 (Laptop-1)"):
    """Runs Worker 1 locally on Laptop 1 simultaneously with Laptop 2."""
    time.sleep(1.0)
    print(f"[{worker_id}] Started locally on Laptop 1!")
    from dist.worker import play_single_game, find_stockfish

    sf_exe = find_stockfish()
    server_url = "http://127.0.0.1:8000"

    while True:
        task = tm.claim_task(worker_id)
        if task.get("done"):
            break

        task_id = task.get("task_id", f"p_{task.get('pair_idx')}")
        pair_idx = task["pair_idx"]
        op_info = (task["opening_name"], task["eco"], task["opening_moves"])
        skill_level = task.get("skill_level", 2)
        time_limit = task.get("time_limit", 0.250)
        engine_name = task.get("engine_name", "Mahix-PV-V5")

        # Game A: Mahix is White
        g1_idx = task.get("g1_idx", (pair_idx - 1) * 2 + 1)
        res1 = play_single_game(
            game_idx=g1_idx,
            server_url=server_url,
            sf_exe=sf_exe,
            mahix_is_white=True,
            opening_info=op_info,
            skill_level=skill_level,
            time_limit_s=time_limit,
            engine_name=engine_name,
            worker_id=worker_id,
        )

        # Game B: Mahix is Black
        g2_idx = task.get("g2_idx", (pair_idx - 1) * 2 + 2)
        res2 = play_single_game(
            game_idx=g2_idx,
            server_url=server_url,
            sf_exe=sf_exe,
            mahix_is_white=False,
            opening_info=op_info,
            skill_level=skill_level,
            time_limit_s=time_limit,
            engine_name=engine_name,
            worker_id=worker_id,
        )

        submit_data = {
            "task_id": task_id,
            "skill_level": skill_level,
            "pair_idx": pair_idx,
            "worker_id": worker_id,
            "g1": res1,
            "g2": res2,
        }
        tm.submit_pair(submit_data)

def main():
    global tm
    parser = argparse.ArgumentParser()
    parser.add_argument("--ladder", type=str, default="4,6,8,10", help="Comma-separated Stockfish skill tiers (default: 4,6,8,10)")
    parser.add_argument("--pairs", type=int, default=10, help="Opening pairs per tier (default: 10 -> 20 games/tier)")
    parser.add_argument("--skill", type=int, default=None, help="Single Stockfish Skill Level (overrides ladder)")
    parser.add_argument("--time", type=float, default=0.250, help="Move time in seconds (default: 0.250)")
    parser.add_argument("--engine", type=str, default="pv_v5", choices=["pv_v5", "ta_v4_t2"])
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.skill is not None:
        skill_levels = [args.skill]
    else:
        skill_levels = [int(x.strip()) for x in args.ladder.split(",") if x.strip()]

    tm = TournamentManager(
        skill_levels=skill_levels,
        pairs_per_tier=args.pairs,
        time_limit=args.time,
        engine_type=args.engine,
    )

    # 1. Start Local Worker 1 thread
    t_worker = threading.Thread(target=run_local_worker, args=("Worker-1 (Laptop-1)",), daemon=True)
    t_worker.start()

    # 2. Start HTTP Server
    server_address = ("0.0.0.0", args.port)
    httpd = HTTPServer(server_address, CoordinatorHTTPHandler)
    total_g = len(skill_levels) * args.pairs * 2
    print("=" * 95)
    print(f"[MAHIX] DUAL-LAPTOP RATING LADDER COORDINATOR ACTIVE ON http://192.168.50.1:{args.port}/")
    print(f"  Target Tiers      : {skill_levels} ({args.pairs} pairs / {args.pairs*2} games each -> {total_g} games total)")
    print(f"  Move Clock        : {args.time*1000:.0f} ms fixed budget")
    print(f"  Worker 1 (Local)  : Active on Laptop 1")
    print(f"  Worker 2 (Remote) : Waiting for Laptop 2")
    print(f"  Command for Laptop 2:")
    print(f"    python -c \"import urllib.request; urllib.request.urlretrieve('http://192.168.50.1:{args.port}/worker.py', 'worker.py')\"; python worker.py")
    print("=" * 95, flush=True)

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping tournament server.")

if __name__ == "__main__":
    main()
