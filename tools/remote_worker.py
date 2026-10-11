"""
tools/remote_worker.py — Remote tournament worker script
Run on Laptop 2 (192.168.50.2) or any machine connected to Ethernet/LAN.
Connects to Master at --server (default: 192.168.50.1:5555), pulls opening pairs,
runs them across local CPU cores, and streams game PGNs & scores back to Master.

Usage on Laptop 2:
    python tools/remote_worker.py --server 192.168.50.1 --port 5555 --workers 8
"""

import os
import sys
import time
import json
import socket
import argparse
from typing import Optional, Tuple
from concurrent.futures import ProcessPoolExecutor

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

def dispatch_pair(pair_idx, cand_var, base_var, opening_name, eco, moves, time_limit_s=0.250):
    c_clean = cand_var.lower().replace("-", "_")
    b_clean = base_var.lower().replace("-", "_")
    if c_clean in ["ta_v2", "egs_v2", "d_baseline"] or b_clean in ["ta_v2", "egs_v2", "d_baseline"]:
        from experiments.E018_release_candidate_certification.run_preregistered_tournament import load_candidate_config, play_pair_worker
        c_cfg = load_candidate_config(c_clean)
        b_cfg = load_candidate_config(b_clean)
        return play_pair_worker(pair_idx, c_cfg, b_cfg, (opening_name, eco, moves), time_limit_s)
    
    from experiments.E017_egs_ta_native_revival.run_revival_tournament import VARIANTS, play_pair_worker
    if cand_var in VARIANTS or base_var in VARIANTS:
        return play_pair_worker(pair_idx, cand_var, base_var, opening_name, eco, moves, time_limit_s)
    else:
        from experiments.M11.run_tournament_m11 import play_pair
        return play_pair(pair_idx, cand_var, base_var, opening_name, eco, moves, time_limit_s)

def send_msg(sock: socket.socket, obj: dict):
    payload = (json.dumps(obj) + "\n").encode("utf-8")
    sock.sendall(payload)

def recv_msg(sock: socket.socket, buffer: str) -> Tuple[Optional[dict], str]:
    while "\n" not in buffer:
        chunk = sock.recv(4096)
        if not chunk:
            return None, buffer
        buffer += chunk.decode("utf-8")
    line, rest = buffer.split("\n", 1)
    try:
        return json.loads(line.strip()), rest
    except Exception:
        return None, rest

def run_worker_loop(server_host: str, server_port: int, max_workers: int = 4):
    print("=" * 80)
    print("MAHIX DISTRIBUTED TOURNAMENT WORKER")
    print(f"Connecting to Coordinator at: {server_host}:{server_port}")
    print(f"Local Worker Processes: {max_workers}")
    print("=" * 80)

    while True:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.connect((server_host, server_port))
            print(f"[Worker] Connected successfully to Master coordinator at {server_host}:{server_port}!")
            buf = ""

            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                pending_futures = {}

                while True:
                    # Fill up process pool with tasks
                    while len(pending_futures) < max_workers:
                        send_msg(s, {"type": "GET_TASK"})
                        resp, buf = recv_msg(s, buf)
                        if not resp:
                            raise ConnectionError("Disconnected from coordinator.")
                        
                        if resp.get("type") == "TASK":
                            t_data = resp["data"]
                            fut = executor.submit(
                                dispatch_pair,
                                t_data["pair_idx"],
                                t_data["cand_var"],
                                t_data["base_var"],
                                t_data["opening_name"],
                                t_data["eco"],
                                t_data["moves"],
                                t_data.get("time_limit_s", 0.250)
                            )
                            pending_futures[fut] = t_data["pair_idx"]
                            print(f"[Worker] Accepted Pair {t_data['pair_idx']:03d} ({t_data['cand_var']} vs {t_data['base_var']})", flush=True)
                        elif resp.get("type") == "WAIT":
                            break

                    # Check for completed tasks
                    completed_futs = [f for f in pending_futures if f.done()]
                    if not completed_futs and len(pending_futures) >= max_workers:
                        time.sleep(0.05)
                        continue
                    elif not completed_futs and not pending_futures:
                        time.sleep(0.5)
                        continue

                    for fut in completed_futs:
                        pidx = pending_futures.pop(fut)
                        try:
                            res = fut.result()
                            send_msg(s, {"type": "RESULT", "data": res})
                            ack, buf = recv_msg(s, buf)
                            print(f"[Worker] Finished Pair {pidx:03d}: Cand={res['candidate_points']:.1f}, Base={res['baseline_points']:.1f}", flush=True)
                        except Exception as e:
                            print(f"[Worker] Error in Pair {pidx:03d}: {e}")
                            try:
                                send_msg(s, {"type": "ERROR", "pair_index": pidx, "error": str(e)})
                                ack, buf = recv_msg(s, buf)
                            except Exception:
                                pass

        except (ConnectionRefusedError, ConnectionError, socket.error) as e:
            print(f"[Worker] Coordinator not ready ({e}). Retrying in 2 seconds...")
            time.sleep(2.0)
        except KeyboardInterrupt:
            print("[Worker] Stopping worker.")
            break

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Mahix Distributed Remote Worker")
    parser.add_argument("--server", type=str, default="192.168.50.1", help="Master coordinator IP")
    parser.add_argument("--port", type=int, default=5555, help="Coordinator port")
    parser.add_argument("--workers", type=int, default=4, help="Local worker processes")
    args = parser.parse_args()

    run_worker_loop(args.server, args.port, args.workers)
