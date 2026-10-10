"""Distributed Worker Client for EvilTwin / Mahix.

Can run on any machine connected to the local network (e.g. 192.168.50.2).
Continuously fetches game pairs from the master coordinator, evaluates them
using local CPU cores, and reports game results back to the master.
"""

import os
import sys
import time
import socket
import json
import urllib.request
import urllib.error
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, Any, Optional

# Ensure repository root is in sys.path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from evaluation.parallel_match import _worker_play_paired_game


def post_json(url: str, data: dict, timeout: float = 10.0) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(data).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_json(url: str, timeout: float = 10.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_worker_daemon(server_url: str, num_workers: int = 4, worker_prefix: Optional[str] = None):
    hostname = socket.gethostname()
    client_id = f"{worker_prefix or hostname}"

    print("=" * 60)
    print(f"EvilTwin Distributed Worker: {client_id}")
    print(f"Connecting to Master Coordinator: {server_url}")
    print(f"Local Worker Processes: {num_workers}")
    print("=" * 60)

    # 1. Test connection
    connected = False
    for attempt in range(10):
        try:
            status = get_json(f"{server_url}/health", timeout=3.0)
            print(f"[Worker] Connected! Master status: {status.get('status')}")
            connected = True
            break
        except Exception as e:
            print(f"[Worker] Waiting for Master at {server_url}... (attempt {attempt+1}/10: {e})")
            time.sleep(2.0)

    if not connected:
        print("[Worker ERROR] Could not connect to Master coordinator. Exiting.")
        sys.exit(1)

    games_processed = 0

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        pending_futures = {}
        empty_polls = 0

        while True:
            # Keep worker pool saturated
            while len(pending_futures) < num_workers:
                try:
                    resp = get_json(f"{server_url}/get_task?worker_id={client_id}", timeout=5.0)
                    task = resp.get("task")
                except Exception as e:
                    time.sleep(1.0)
                    break

                if task is None:
                    # Queue currently empty
                    empty_polls += 1
                    break
                else:
                    empty_polls = 0
                    tid = task["task_id"]
                    # Task tuple expected by _worker_play_paired_game:
                    # (model_path_a, model_path_b, fen, fixed_nodes, max_moves)
                    args = (
                        task["model_a"],
                        task["model_b"],
                        task["fen"],
                        task["fixed_nodes"],
                        task["max_moves"],
                    )
                    fut = executor.submit(_worker_play_paired_game, args)
                    pending_futures[fut] = (tid, task)

            if not pending_futures:
                if empty_polls > 60:
                    print("[Worker] Master task queue has been idle for 60s. Standing by...")
                    time.sleep(5.0)
                else:
                    time.sleep(1.0)
                continue

            # Wait for at least one game pair to finish
            done_futs = []
            for fut in pending_futures:
                if fut.done():
                    done_futs.append(fut)

            if not done_futs:
                time.sleep(0.1)
                continue

            for fut in done_futs:
                tid, task_info = pending_futures.pop(fut)
                try:
                    out1, out2, pgn1, pgn2, plies1, plies2 = fut.result()
                    payload = {
                        "task_id": tid,
                        "worker_id": client_id,
                        "out1": out1,
                        "out2": out2,
                        "plies1": plies1,
                        "plies2": plies2,
                        "pgn1": pgn1,
                        "pgn2": pgn2,
                    }
                    post_json(f"{server_url}/submit_result", payload)
                    games_processed += 2
                    print(
                        f"[{client_id}] Finished Task #{tid} ({task_info['fixed_nodes']} nodes) | "
                        f"Pair Result: {out1}/{out2} | Total: {games_processed} games reported."
                    )
                except Exception as e:
                    print(f"[{client_id}] Error executing Task #{tid}: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EvilTwin Distributed Worker")
    parser.add_argument("--server", type=str, default="http://192.168.50.1:8000")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    parser.add_argument("--prefix", type=str, default=None)
    args = parser.parse_args()

    run_worker_daemon(
        server_url=args.server,
        num_workers=args.workers,
        worker_prefix=args.prefix,
    )
