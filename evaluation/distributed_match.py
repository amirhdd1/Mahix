"""Distributed Match Runner for EvilTwin (Mahix).

Provides a drop-in replacement for ParallelMatchRunner that coordinates tasks
across both local CPU processes and remote workers (such as the second laptop
at 192.168.50.2 over Ethernet).
"""

import os
import sys
import time
import math
import threading
from typing import List, Optional, Tuple, Dict, Any
from concurrent.futures import ProcessPoolExecutor

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from evaluation.parallel_match import MatchStats, compute_elo_diff, EXPANDED_TEST_SUITE, _worker_play_paired_game
from evaluation.distributed_server import GLOBAL_QUEUE, ThreadedHTTPServer, MasterRequestHandler, create_worker_bundle

_SERVER_INSTANCE: Optional[ThreadedHTTPServer] = None
_SERVER_LOCK = threading.Lock()


def ensure_master_server(port: int = 8000) -> ThreadedHTTPServer:
    global _SERVER_INSTANCE
    with _SERVER_LOCK:
        if _SERVER_INSTANCE is None:
            # Ensure bundle exists
            bundle_path = os.path.join(REPO_ROOT, "experiments", "worker_bundle.zip")
            create_worker_bundle(bundle_path)
            _SERVER_INSTANCE = ThreadedHTTPServer(("0.0.0.0", port), MasterRequestHandler)
            t = threading.Thread(target=_SERVER_INSTANCE.serve_forever, daemon=True)
            t.start()
            print(f"[Distributed Match] Coordinator active at http://0.0.0.0:{port}")
            print(f"[Distributed Match] Ethernet Bootstrap URL: http://192.168.50.1:{port}/bootstrap")
        return _SERVER_INSTANCE


class DistributedMatchRunner:
    def __init__(
        self,
        model_path_a: str,
        model_path_b: str,
        fixed_nodes: int = 150,
        max_moves: int = 70,
        local_workers: Optional[int] = None,
        test_positions: Optional[List[str]] = None,
        port: int = 8000,
    ):
        self.model_path_a = model_path_a
        self.model_path_b = model_path_b
        self.fixed_nodes = fixed_nodes
        self.max_moves = max_moves
        self.local_workers = local_workers or min(6, max(1, (os.cpu_count() or 4) - 1))
        self.test_positions = test_positions or EXPANDED_TEST_SUITE
        self.port = port

    def run_match(
        self,
        num_games: int = 100,
        test_positions: Optional[List[str]] = None,
    ) -> MatchStats:
        ensure_master_server(self.port)

        positions_pool = test_positions or self.test_positions
        num_pairs = max(1, num_games // 2)
        total_games_target = num_pairs * 2

        # Reset task queue for this matchup
        GLOBAL_QUEUE.clear()
        task_ids = []
        for i in range(num_pairs):
            fen = positions_pool[i % len(positions_pool)]
            tid = GLOBAL_QUEUE.add_task(
                model_a=self.model_path_a,
                model_b=self.model_path_b,
                fen=fen,
                fixed_nodes=self.fixed_nodes,
                max_moves=self.max_moves,
            )
            task_ids.append(tid)

        print(
            f"[Distributed Match] Queued {total_games_target} games ({num_pairs} pairs, {self.fixed_nodes} nodes/move).\n"
            f"  Local Workers: {self.local_workers} | Listening on port {self.port} for remote nodes..."
        )

        # Worker loop for local executor
        stop_event = threading.Event()

        def local_worker_loop():
            with ProcessPoolExecutor(max_workers=self.local_workers) as executor:
                local_futs = {}
                while not stop_event.is_set():
                    # Keep local pool full
                    while len(local_futs) < self.local_workers and not stop_event.is_set():
                        task = GLOBAL_QUEUE.get_task("local_laptop")
                        if task is None:
                            break
                        tid = task["task_id"]
                        args = (
                            task["model_a"],
                            task["model_b"],
                            task["fen"],
                            task["fixed_nodes"],
                            task["max_moves"],
                        )
                        fut = executor.submit(_worker_play_paired_game, args)
                        local_futs[fut] = (tid, task)

                    if not local_futs:
                        if GLOBAL_QUEUE.get_status()["pending"] == 0 and GLOBAL_QUEUE.get_status()["in_flight"] == 0:
                            break
                        time.sleep(0.1)
                        continue

                    done = [f for f in local_futs if f.done()]
                    if not done:
                        time.sleep(0.05)
                        continue

                    for f in done:
                        tid, tinfo = local_futs.pop(f)
                        try:
                            o1, o2, pgn1, pgn2, pl1, pl2 = f.result()
                            GLOBAL_QUEUE.submit_result({
                                "task_id": tid,
                                "worker_id": "local_laptop",
                                "out1": o1,
                                "out2": o2,
                                "plies1": pl1,
                                "plies2": pl2,
                                "pgn1": pgn1,
                                "pgn2": pgn2,
                            })
                        except Exception as e:
                            print(f"[Local Worker] Task #{tid} failed: {e}")

        local_thread = threading.Thread(target=local_worker_loop, daemon=True)
        local_thread.start()

        # Monitoring loop
        last_reported = 0
        while True:
            st = GLOBAL_QUEUE.get_status()
            completed = st["completed"] * 2
            total_stats = st["stats"]
            workers_info = st["workers"]

            if completed >= total_games_target:
                break

            if completed > last_reported and (completed % 10 == 0 or completed >= total_games_target):
                last_reported = completed
                w_str = ", ".join([f"{wid}: {w['games']}g" for wid, w in workers_info.items()])
                sc_a = total_stats["wins_a"] + 0.5 * total_stats["draws"]
                sc_b = total_stats["wins_b"] + 0.5 * total_stats["draws"]
                print(
                    f"  [{completed:03d}/{total_games_target} games] "
                    f"A: {total_stats['wins_a']}W ({sc_a:.1f}) | B: {total_stats['wins_b']}W ({sc_b:.1f}) | D: {total_stats['draws']} "
                    f"[{w_str}]"
                )

            time.sleep(0.5)

        stop_event.set()
        local_thread.join(timeout=2.0)

        final_st = GLOBAL_QUEUE.get_status()
        stats = final_st["stats"]
        wins_a = stats["wins_a"]
        wins_b = stats["wins_b"]
        draws = stats["draws"]
        total_games = stats["total_games"]

        score_a = wins_a + 0.5 * draws
        score_b = wins_b + 0.5 * draws
        elo, ci = compute_elo_diff(wins_a, wins_b, draws)

        workers_summary = {wid: w["games"] for wid, w in final_st["workers"].items()}
        print(f"[Distributed Match] Match Complete ({total_games} games). Contributions: {workers_summary}")

        return MatchStats(
            total_games=total_games,
            wins_a=wins_a,
            wins_b=wins_b,
            draws=draws,
            score_a=score_a,
            score_b=score_b,
            elo_diff_b_vs_a=elo,
            elo_ci_95=ci,
        )
