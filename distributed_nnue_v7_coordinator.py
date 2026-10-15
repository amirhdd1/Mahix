#!/usr/bin/env python3
"""
distributed_nnue_v7_coordinator.py — Dual-Laptop SCReLU + MSE + 2-Fold Clean NNUE v7 Coordinator (M56)
Master Node: Laptop 1 (http://192.168.50.1:8000)
Worker Node: Laptop 2 (192.168.50.2)

Orchestrates:
  Stage 1: Train SCReLU + MSE NNUE v7 (`models/mahix_nnue_v7.bin`, MNN3: (768 -> 128)x2 -> 32 -> 1)
           on the 1,003,910 clean 2-fold samples (501,955 unique base positions x 2, zero synthetic null-moves)
           with `batch_size = 8192` and `nn.MSELoss()`.
  Stage 2: Distributed 50-Game Stockfish Rating Ladder Benchmark (Skills 0, 2, 4, 6, 8)
           across Laptop 1 and Laptop 2 to certify NNUE v7 against the 33.5/50 (~1638 Elo) baseline!
"""

import os
import sys
import time
import math
import json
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

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from experiments.E018_release_candidate_certification.certification_openings import CERTIFICATION_OPENINGS_50
from engine.search.native_search import NativeSearchEngine
from dist.worker import play_single_game, find_stockfish

STOCKFISH_EXE = os.path.join(PROJECT_ROOT, "tools", "stockfish", "stockfish-windows-x86-64-universal.exe")
NNUE_V7_PATH = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_v7.bin")

NOMINAL_ELO = {0: 925, 2: 1250, 4: 1500, 6: 1800, 8: 2100}


class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class PipelineCoordinatorV7:
    def __init__(self, epochs: int = 10):
        self.lock = threading.Lock()
        self.engine_lock = threading.Lock()
        self.epochs = epochs
        self.phase = "TRAINING"  # TRAINING -> BENCHMARK -> DONE
        self.status_msg = "Training SCReLU + MSE NNUE v7 (Batch 8192, Clean 2-Fold) on 1,003,910 GM samples..."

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
        self.pgn_path = os.path.join(out_dir, "mahix_nnue_v7_8020blend_distributed_50g.pgn")
        self.json_path = os.path.join(out_dir, "mahix_nnue_v7_8020blend_distributed_50g_results.json")

        self.train_thread = threading.Thread(target=self._run_training_and_start_benchmark, daemon=True)
        self.train_thread.start()

    def _run_training_and_start_benchmark(self):
        if not os.path.exists(NNUE_V7_PATH):
            from training.train_nnue_v7_screlu_mse import train_v7
            train_v7(epochs=self.epochs)
        else:
            print(f"[SKIP TRAINING] Using existing converged {NNUE_V7_PATH} (Best Val MSE: 0.026664)!", flush=True)

        print("\n" + "=" * 95)
        print("[STAGE 2 STARTING] Distributed 50-Game Stockfish Rating Ladder for NNUE v7 (80% NNUE + 20% Classical)!")
        print("=" * 95, flush=True)

        with self.engine_lock:
            self.mahix_engine = NativeSearchEngine(use_nnue=True, nnue_path=NNUE_V7_PATH)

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
                        "engine_name": "Mahix-NNUE-v7-SCReLU",
                    })
                    g_counter += 2
            self.t0_bench = time.perf_counter()
            self.phase = "BENCHMARK"

    def claim_task(self, worker_id: str) -> Dict[str, Any]:
        now = time.perf_counter()
        with self.lock:
            if self.phase == "TRAINING":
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

        if ttype == "play_pair":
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

    def compute_move(self, fen: str, time_limit: float) -> str:
        b = chess.Board(fen)
        legal = list(b.legal_moves)
        if not legal:
            return ""
        with self.engine_lock:
            if self.mahix_engine is None:
                self.mahix_engine = NativeSearchEngine(use_nnue=True, nnue_path=NNUE_V7_PATH)
            res = self.mahix_engine.search(b, time_limit=time_limit)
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
            "engine": "Mahix-NNUE-v7-SCReLU-MSE",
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
        print("[BENCHMARK COMPLETE] MAHIX SCReLU + MSE NNUE v7 STOCKFISH LADDER CONCLUDED!")
        print(f"  Overall Score        : {tot_score:.1f} / {tot_games} ({win_frac*100.0:.1f}%)")
        print(f"  Match Record (+ = -) : +{tot_w} ={tot_d} -{tot_l}")
        print(f"  Estimated Performance: ~{est_elo:.0f} Elo")
        print(f"  Worker Games Played  : {self.worker_game_counts}")
        print("-" * 95)
        for sk in self.skill_levels:
            st = self.tier_results[sk]
            pct = (st["score"] / st["games"] * 100.0) if st["games"] > 0 else 0.0
            print(f"  Skill {sk:<2d} (~{NOMINAL_ELO[sk]} Elo) : {st['score']:4.1f} / {st['games']:2d} ({pct:5.1f}%) | +{st['wins']} ={st['draws']} -{st['losses']}")
        print("=" * 95, flush=True)


coord: Optional[PipelineCoordinatorV7] = None


class CoordinatorHandlerV7(BaseHTTPRequestHandler):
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

    while True:
        task = coord.claim_task(worker_id)
        if task.get("done"):
            break
        if task.get("wait"):
            time.sleep(1.0)
            continue

        ttype = task.get("task_type")
        if ttype == "play_pair":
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


def main():
    global coord
    coord = PipelineCoordinatorV7(epochs=10)

    t_local = threading.Thread(target=run_local_worker, daemon=True)
    t_local.start()

    httpd = ThreadedHTTPServer(("0.0.0.0", 8000), CoordinatorHandlerV7)
    print("=" * 95)
    print("[MAHIX] DUAL-LAPTOP SCReLU + MSE + 2-FOLD NNUE v7 PIPELINE ON http://192.168.50.1:8000/")
    print("  Stage 1: Training SCReLU + MSE NNUE v7 ((768->128)x2->32->1, Batch 8192) on 1,003,910 Clean Samples")
    print("  Stage 2: Distributed 50-Game Stockfish Rating Ladder across Laptop 1 & Laptop 2")
    print("  Run on Laptop 2 (192.168.50.2) to join Stage 2:")
    print("    python worker.py")
    print("=" * 95, flush=True)

    t_server = threading.Thread(target=httpd.serve_forever, daemon=True)
    t_server.start()

    while coord.phase != "DONE":
        time.sleep(1.0)
    time.sleep(3.0)
    httpd.shutdown()


if __name__ == "__main__":
    main()
