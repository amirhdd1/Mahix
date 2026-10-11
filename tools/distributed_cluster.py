"""
tools/distributed_cluster.py — Fault-tolerant TCP cluster coordinator and worker
Allows multiple laptops (e.g. 192.168.50.1 and 192.168.50.2) to collaboratively
execute chess tournament pairs and Stockfish benchmarks in parallel.
"""

import os
import sys
import time
import json
import socket
import select
import threading
from typing import Dict, List, Any, Optional, Tuple
from queue import Queue, Empty
from concurrent.futures import ProcessPoolExecutor

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

DEFAULT_PORT = 5555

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

class ClusterCoordinator:
    """
    Runs on Master Laptop (192.168.50.1).
    Accepts incoming TCP connections from remote worker nodes and local workers.
    """
    def __init__(self, host: str = "0.0.0.0", port: int = DEFAULT_PORT):
        self.host = host
        self.port = port
        self.task_queue: Queue = Queue()
        self.results_queue: Queue = Queue()
        self.pending_tasks: Dict[int, dict] = {}
        self.active = True
        self.server_sock: Optional[socket.socket] = None
        self._lock = threading.Lock()
        self.total_completed = 0
        self.connected_workers = 0

    def start(self):
        self.server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_sock.bind((self.host, self.port))
        self.server_sock.listen(16)
        self.server_sock.settimeout(1.0)
        t = threading.Thread(target=self._accept_loop, daemon=True)
        t.start()
        print(f"[Coordinator] Listening for worker nodes on {self.host}:{self.port}...")

    def _accept_loop(self):
        while self.active:
            try:
                conn, addr = self.server_sock.accept()
                with self._lock:
                    self.connected_workers += 1
                print(f"[Coordinator] Remote worker connected from {addr[0]}:{addr[1]} (Total workers: {self.connected_workers})")
                threading.Thread(target=self._client_handler, args=(conn, addr), daemon=True).start()
            except socket.timeout:
                continue
            except Exception:
                break

    def _client_handler(self, conn: socket.socket, addr):
        conn.settimeout(300.0)
        buf = ""
        assigned_task_ids = set()
        try:
            while self.active:
                msg, buf = recv_msg(conn, buf)
                if not msg:
                    break
                mtype = msg.get("type")
                if mtype == "GET_TASK":
                    try:
                        task = self.task_queue.get_nowait()
                        t_id = task["pair_idx"]
                        with self._lock:
                            self.pending_tasks[t_id] = task
                            assigned_task_ids.add(t_id)
                        send_msg(conn, {"type": "TASK", "data": task})
                    except Empty:
                        send_msg(conn, {"type": "WAIT"})
                elif mtype == "RESULT":
                    res = msg.get("data")
                    pidx = res.get("pair_index")
                    with self._lock:
                        if pidx in self.pending_tasks:
                            del self.pending_tasks[pidx]
                        assigned_task_ids.discard(pidx)
                        self.total_completed += 1
                    self.results_queue.put(res)
                    send_msg(conn, {"type": "ACK"})
                elif mtype == "ERROR":
                    pidx = msg.get("pair_index")
                    print(f"[Coordinator] Worker reported task error for pair {pidx}: {msg.get('error')}")
                    with self._lock:
                        if pidx in self.pending_tasks:
                            assigned_task_ids.discard(pidx)
                            self.task_queue.put(self.pending_tasks.pop(pidx))
                    send_msg(conn, {"type": "ACK"})
        except Exception as e:
            print(f"[Coordinator] Worker {addr} disconnected: {e}")
        finally:
            with self._lock:
                self.connected_workers = max(0, self.connected_workers - 1)
                # Re-queue all unfinished tasks assigned to this worker
                for t_id in list(assigned_task_ids):
                    if t_id in self.pending_tasks:
                        print(f"[Coordinator] Re-queuing unfinished task {t_id} from dropped worker.")
                        self.task_queue.put(self.pending_tasks.pop(t_id))
            try:
                conn.close()
            except Exception:
                pass

    def stop(self):
        self.active = False
        if self.server_sock:
            try:
                self.server_sock.close()
            except Exception:
                pass
