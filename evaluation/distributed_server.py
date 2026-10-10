"""Distributed Match Server for EvilTwin / Mahix.

Coordinates distributed tournament matches across multiple machines over
local Ethernet / LAN (e.g. Primary 192.168.50.1 + Remote 192.168.50.2).
Provides:
  - HTTP Task Queue (dispatch paired games, collect results)
  - Auto-bundler (/bootstrap/bundle.zip) serving engine + model weights
  - One-line PowerShell bootstrapper (/bootstrap/bootstrap.ps1)
  - Live multi-node progress aggregation
"""

import os
import sys
import json
import time
import zipfile
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler
from socketserver import ThreadingMixIn
from typing import Dict, List, Optional, Tuple, Any

# Root repo directory
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class TaskQueue:
    """Thread-safe queue managing distributed game tasks with lease timeouts."""

    def __init__(self, task_timeout_sec: float = 300.0):
        self.lock = threading.Lock()
        self.task_timeout_sec = task_timeout_sec
        self.pending_tasks: Dict[int, Dict[str, Any]] = {}
        self.in_flight_tasks: Dict[int, Dict[str, Any]] = {}
        self.completed_tasks: Dict[int, Dict[str, Any]] = {}
        self.worker_stats: Dict[str, Dict[str, Any]] = {}
        self.next_task_id = 1
        self.stats = {"wins_a": 0, "wins_b": 0, "draws": 0, "total_games": 0}

    def clear(self):
        with self.lock:
            self.pending_tasks.clear()
            self.in_flight_tasks.clear()
            self.completed_tasks.clear()
            self.next_task_id = 1
            self.stats = {"wins_a": 0, "wins_b": 0, "draws": 0, "total_games": 0}

    def add_task(self, model_a: str, model_b: str, fen: str, fixed_nodes: int, max_moves: int = 70) -> int:
        with self.lock:
            tid = self.next_task_id
            self.next_task_id += 1
            self.pending_tasks[tid] = {
                "task_id": tid,
                "model_a": model_a,
                "model_b": model_b,
                "fen": fen,
                "fixed_nodes": fixed_nodes,
                "max_moves": max_moves,
            }
            return tid

    def get_task(self, worker_id: str) -> Optional[Dict[str, Any]]:
        now = time.time()
        with self.lock:
            # Check for timed out in-flight tasks
            expired = []
            for tid, tinfo in self.in_flight_tasks.items():
                if now - tinfo["assigned_time"] > self.task_timeout_sec:
                    expired.append(tid)
            for tid in expired:
                item = self.in_flight_tasks.pop(tid)
                print(f"[Master Queue] Task {tid} timed out from worker {item.get('worker_id')}, re-queueing.")
                self.pending_tasks[tid] = item["task"]

            # Register worker heartbeat
            if worker_id not in self.worker_stats:
                self.worker_stats[worker_id] = {"games": 0, "last_seen": now, "host": worker_id}
            else:
                self.worker_stats[worker_id]["last_seen"] = now

            if not self.pending_tasks:
                return None

            # Pop next pending task
            tid, task = self.pending_tasks.popitem()
            self.in_flight_tasks[tid] = {
                "task": task,
                "assigned_time": now,
                "worker_id": worker_id,
            }
            return task

    def submit_result(self, result_data: Dict[str, Any]) -> bool:
        tid = result_data.get("task_id")
        worker_id = result_data.get("worker_id", "unknown")
        out1 = result_data.get("out1", 0)
        out2 = result_data.get("out2", 0)

        with self.lock:
            if tid in self.in_flight_tasks:
                self.in_flight_tasks.pop(tid)
            self.completed_tasks[tid] = result_data

            # Update stats
            for out in (out1, out2):
                self.stats["total_games"] += 1
                if out == 1:
                    self.stats["wins_a"] += 1
                elif out == 2:
                    self.stats["wins_b"] += 1
                else:
                    self.stats["draws"] += 1

            if worker_id in self.worker_stats:
                self.worker_stats[worker_id]["games"] += 2
                self.worker_stats[worker_id]["last_seen"] = time.time()
            return True

    def get_status(self) -> Dict[str, Any]:
        with self.lock:
            return {
                "pending": len(self.pending_tasks),
                "in_flight": len(self.in_flight_tasks),
                "completed": len(self.completed_tasks),
                "stats": dict(self.stats),
                "workers": dict(self.worker_stats),
            }


# Global queue
GLOBAL_QUEUE = TaskQueue()


def create_worker_bundle(output_zip: str) -> str:
    """Creates a standalone zip archive of engine, models, and worker scripts."""
    os.makedirs(os.path.dirname(os.path.abspath(output_zip)), exist_ok=True)
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # Include engine, neural, forger, evaluation folders
        for folder in ["engine", "neural", "forger", "evaluation"]:
            target_dir = os.path.join(REPO_ROOT, folder)
            if not os.path.exists(target_dir):
                continue
            for root, _, files in os.walk(target_dir):
                for f in files:
                    if f.endswith(".py") or f.endswith(".json"):
                        full = os.path.join(root, f)
                        rel = os.path.relpath(full, REPO_ROOT)
                        zf.write(full, rel)

        # Include all essential models
        for mpath in [
            "experiments/E002_dlr_and_evolutionary/dlr_model.pt",
            "experiments/E002_dlr_and_evolutionary/ff_baseline.pt",
            "experiments/E001_baseline_vs_adversarial/model_b_adversarial.pt",
        ]:
            full = os.path.join(REPO_ROOT, mpath)
            if os.path.exists(full):
                rel = os.path.relpath(full, REPO_ROOT)
                zf.write(full, rel)

    return output_zip


class MasterRequestHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        # Silence default HTTP access logs to keep terminal clean
        pass

    def do_GET(self):
        if self.path == "/" or self.path == "/health":
            status = GLOBAL_QUEUE.get_status()
            self._send_json(200, {"status": "ok", "queue": status})

        elif self.path.startswith("/get_task"):
            # Parse worker_id
            worker_id = "worker_unknown"
            if "?" in self.path:
                query = self.path.split("?", 1)[1]
                for part in query.split("&"):
                    if part.startswith("worker_id="):
                        worker_id = part.split("=", 1)[1]
            task = GLOBAL_QUEUE.get_task(worker_id)
            self._send_json(200, {"task": task})

        elif self.path == "/bootstrap/bundle.zip":
            zip_path = os.path.join(REPO_ROOT, "experiments", "worker_bundle.zip")
            if not os.path.exists(zip_path):
                create_worker_bundle(zip_path)
            try:
                with open(zip_path, "rb") as f:
                    data = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except Exception as e:
                self._send_json(500, {"error": str(e)})

        elif self.path == "/bootstrap" or self.path == "/bootstrap/bootstrap.ps1":
            ps1_code = f"""# EvilTwin / Mahix Remote Worker Bootstrapper
$ErrorActionPreference = 'Stop'
$ServerUrl = 'http://192.168.50.1:8000'
$WorkDir = Join-Path $env:TEMP 'mahix_worker'

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "   EvilTwin (Mahix) Distributed Match Worker Bootstrapper  " -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "Connecting to Master at $ServerUrl..." -ForegroundColor Yellow

if (-not (Test-Path $WorkDir)) {{ New-Item -ItemType Directory -Path $WorkDir -Force | Out-Null }}
Set-Location $WorkDir

Write-Host "Downloading worker bundle from Master..." -ForegroundColor Green
$ZipFile = Join-Path $WorkDir 'bundle.zip'
Invoke-WebRequest -Uri "$ServerUrl/bootstrap/bundle.zip" -OutFile $ZipFile -UseBasicParsing

Write-Host "Extracting worker bundle..." -ForegroundColor Green
Expand-Archive -Path $ZipFile -DestinationPath $WorkDir -Force

Write-Host "Checking Python environment..." -ForegroundColor Yellow
$PythonCmd = (Get-Command python -ErrorAction SilentlyContinue).Source
if (-not $PythonCmd) {{
    Write-Host "ERROR: Python is not in PATH! Please ensure Python 3.9+ is installed." -ForegroundColor Red
    exit 1
}}

Write-Host "Verifying torch and python-chess..." -ForegroundColor Yellow
python -c "import chess, torch" 2>$null
if ($LASTEXITCODE -ne 0) {{
    Write-Host "Installing dependencies (torch, python-chess)..." -ForegroundColor Yellow
    pip install torch python-chess numpy --quiet
}}

Write-Host "Launching distributed worker daemon..." -ForegroundColor Green
python evaluation/distributed_worker.py --server $ServerUrl
"""
            data = ps1_code.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        elif self.path == "/bootstrap/bootstrap.bat":
            bat_code = f"""@echo off
set SERVER_URL=http://192.168.50.1:8000
set WORKDIR=%TEMP%\\mahix_worker
if not exist "%WORKDIR%" mkdir "%WORKDIR%"
cd /d "%WORKDIR%"
echo [EvilTwin] Downloading bundle from Master (%SERVER_URL%)...
curl -s "%SERVER_URL%/bootstrap/bundle.zip" -o bundle.zip
tar -xf bundle.zip
python -c "import chess, torch" >nul 2>&1
if %errorlevel% neq 0 (
    echo [EvilTwin] Installing dependencies...
    pip install torch python-chess numpy
)
echo [EvilTwin] Starting worker...
python evaluation/distributed_worker.py --server %SERVER_URL%
pause
"""
            data = bat_code.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        else:
            self._send_json(404, {"error": "Not found"})

    def do_POST(self):
        if self.path == "/submit_result":
            content_len = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_len).decode("utf-8")
            try:
                res_data = json.loads(body)
                GLOBAL_QUEUE.submit_result(res_data)
                self._send_json(200, {"status": "accepted"})
            except Exception as e:
                self._send_json(400, {"error": str(e)})
        else:
            self._send_json(404, {"error": "Not found"})

    def _send_json(self, status: int, data: dict):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def start_server_daemon(host: str = "0.0.0.0", port: int = 8000) -> ThreadedHTTPServer:
    """Starts the task server in a background thread."""
    server = ThreadedHTTPServer((host, port), MasterRequestHandler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    print(f"[Master Server] Coordinator running on http://{host}:{port}")
    print(f"[Master Server] Remote worker bootstrap endpoint: http://192.168.50.1:{port}/bootstrap")
    return server


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    args = parser.parse_args()

    # Pre-generate bundle
    bundle_path = os.path.join(REPO_ROOT, "experiments", "worker_bundle.zip")
    print(f"Creating worker bundle at {bundle_path}...")
    create_worker_bundle(bundle_path)
    print("Bundle created.")

    server = ThreadedHTTPServer((args.host, args.port), MasterRequestHandler)
    print(f"Serving EvilTwin Master on http://{args.host}:{args.port}")
    print(f"Remote command for second laptop: irm http://192.168.50.1:{args.port}/bootstrap | iex")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server.")
        server.shutdown()
