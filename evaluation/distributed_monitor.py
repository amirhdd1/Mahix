"""Live CLI Dashboard for EvilTwin Distributed Tournament."""

import time
import json
import urllib.request
import sys


def run_monitor(server_url: str = "http://127.0.0.1:8000"):
    print(f"Connecting to EvilTwin Master Monitor at {server_url}...\n")
    while True:
        try:
            req = urllib.request.Request(f"{server_url}/health")
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))

            queue = data.get("queue", {})
            stats = queue.get("stats", {})
            workers = queue.get("workers", {})
            pending = queue.get("pending", 0)
            in_flight = queue.get("in_flight", 0)
            completed_tasks = queue.get("completed", 0)
            total_games = stats.get("total_games", 0)
            wins_a = stats.get("wins_a", 0)
            wins_b = stats.get("wins_b", 0)
            draws = stats.get("draws", 0)

            # Build worker summary
            w_lines = []
            for wid, winfo in workers.items():
                g = winfo.get("games", 0)
                seen_ago = int(time.time() - winfo.get("last_seen", time.time()))
                status = "ACTIVE" if seen_ago < 15 else f"IDLE ({seen_ago}s)"
                w_lines.append(f"    - [{status}] {wid:20s}: {g:4d} games computed")

            w_block = "\n".join(w_lines) if w_lines else "    - No workers registered yet."

            output = (
                f"\r============================================================\n"
                f"   EVILTWIN DISTRIBUTED MATCH DASHBOARD                     \n"
                f"============================================================\n"
                f"  Queue State     : {pending} pending | {in_flight} in flight | {completed_tasks} completed pairs\n"
                f"  Games Completed : {total_games} total\n"
                f"  Score           : Opponent: {wins_a}W | EGS Champion: {wins_b}W | Draws: {draws}\n"
                f"------------------------------------------------------------\n"
                f"  Connected Nodes:\n{w_block}\n"
                f"============================================================\n"
            )
            print(output, flush=True)
        except Exception as e:
            print(f"Waiting for server... ({e})", flush=True)

        time.sleep(3.0)


if __name__ == "__main__":
    url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
    run_monitor(url)
