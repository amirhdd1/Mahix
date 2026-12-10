# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""Zero-dependency managed local LLM folder scanner, picker, and llama-server lifecycle."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional


_SKIP_WALK_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv"}


def default_llm_folder_candidates() -> List[str]:
    """Returns existing default local LLM folder locations on the host machine."""
    candidates: List[str] = []
    if os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
        for rel in ("MahixLLM", os.path.join("Programs", "MahixLLM")):
            p = os.path.abspath(os.path.join(local_app, rel))
            if os.path.isdir(p) and p not in candidates:
                candidates.append(p)
    home_p = os.path.abspath(os.path.join(os.path.expanduser("~"), "MahixLLM"))
    if os.path.isdir(home_p) and home_p not in candidates:
        candidates.append(home_p)
    return candidates


def _clean_model_alias(filename: str) -> str:
    stem = os.path.splitext(os.path.basename(filename))[0]
    lower = stem.lower()
    for suffix in (
        "-q4_k_m",
        "-q4_k_s",
        "-q5_k_m",
        "-q6_k",
        "-q8_0",
        ".q4_k_m",
        ".q5_k_m",
        ".q8_0",
    ):
        if lower.endswith(suffix):
            stem = stem[: len(stem) - len(suffix)]
            break
    return stem or os.path.basename(filename)


def scan_llm_folder(folder: str) -> Dict[str, Any]:
    """
    Recursively scans `folder` (up to depth 3) for `llama-server` binaries and `.gguf` models.
    Also inspects sibling `bin/` and `%LOCALAPPDATA%\\MahixLLM\\bin` + PATH for `llama-server`
    so users can point either at a root folder (`MahixLLM/`) or a `models/` subfolder.
    """
    raw = (folder or "").strip().strip('"').strip("'")
    if not raw:
        return {
            "ok": False,
            "folder": "",
            "server_path": None,
            "models": [],
            "error": "No LLM folder specified.",
        }

    # Block UNC/network paths before any filesystem walk or process launch.
    if (
        "\x00" in raw
        or raw.startswith("\\\\")
        or raw.startswith("//")
        or raw.lower().startswith("\\\\?\\unc\\")
        or "://" in raw
    ):
        return {
            "ok": False,
            "folder": raw,
            "server_path": None,
            "models": [],
            "error": "UNC/network paths are not allowed for managed LLM folders.",
        }

    abs_folder = os.path.abspath(os.path.expanduser(raw))
    if abs_folder.startswith("\\\\") or abs_folder.startswith("//"):
        return {
            "ok": False,
            "folder": abs_folder,
            "server_path": None,
            "models": [],
            "error": "UNC/network paths are not allowed for managed LLM folders.",
        }
    if not os.path.isdir(abs_folder):
        return {
            "ok": False,
            "folder": abs_folder,
            "server_path": None,
            "models": [],
            "error": f"Folder does not exist: {abs_folder}",
        }

    server_names = ("llama-server.exe", "llama-server") if os.name == "nt" else ("llama-server", "llama-server.exe")
    server_path: Optional[str] = None
    models: List[Dict[str, Any]] = []
    seen_model_paths = set()

    base_depth = abs_folder.rstrip(os.sep).count(os.sep)
    for root, dirs, files in os.walk(abs_folder):
        cur_depth = root.rstrip(os.sep).count(os.sep) - base_depth
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_WALK_DIRS and cur_depth < 3)

        for fname in sorted(files):
            lower = fname.lower()
            full = os.path.join(root, fname)
            if server_path is None and lower in server_names and os.path.isfile(full):
                server_path = full
            elif lower.endswith(".gguf") and not lower.startswith("mmproj") and os.path.isfile(full):
                norm = os.path.normcase(os.path.abspath(full))
                if norm not in seen_model_paths:
                    seen_model_paths.add(norm)
                    try:
                        size_mb = round(os.path.getsize(full) / (1024.0 * 1024.0), 1)
                    except OSError:
                        size_mb = 0.0
                    models.append(
                        {
                            "name": fname,
                            "path": os.path.abspath(full),
                            "alias": _clean_model_alias(fname),
                            "size_mb": size_mb,
                        }
                    )

    # Check sibling bin/ (e.g., if user selected .../MahixLLM/models) and standard install paths
    if server_path is None:
        parent_bin = os.path.join(os.path.dirname(abs_folder), "bin")
        extra_dirs = [parent_bin]
        if os.name == "nt":
            local_app = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
            extra_dirs.append(os.path.join(local_app, "MahixLLM", "bin"))
        else:
            extra_dirs.append(os.path.join(os.path.expanduser("~"), "MahixLLM", "bin"))

        for d in extra_dirs:
            for sname in server_names:
                cand = os.path.join(d, sname)
                if os.path.isfile(cand):
                    server_path = os.path.abspath(cand)
                    break
            if server_path is not None:
                break

    if server_path is None:
        for sname in server_names:
            found = shutil.which(sname)
            if found:
                server_path = found
                break

    models.sort(key=lambda m: (m["name"].lower(), m["path"].lower()))

    err: Optional[str] = None
    if not models and not server_path:
        err = "No .gguf model files or llama-server binary found in this folder."
    elif not models:
        err = "No .gguf model files found in this folder (found llama-server)."
    elif not server_path:
        err = "Found .gguf model(s), but llama-server was not found in this folder, sibling bin/, or PATH."

    return {
        "ok": bool(server_path and models),
        "folder": abs_folder,
        "server_path": server_path,
        "models": models,
        "error": err,
    }


def browse_for_llm_folder(initial_dir: Optional[str] = None, timeout_sec: float = 120.0) -> Optional[str]:
    """
    Opens a native OS folder picker inside an isolated subprocess so Tk's mainloop
    runs safely on its own main thread without blocking/crashing ThreadingHTTPServer.
    """
    start_dir = ""
    if initial_dir and os.path.isdir(initial_dir):
        start_dir = os.path.abspath(initial_dir)
    else:
        cands = default_llm_folder_candidates()
        if cands:
            start_dir = cands[0]
        else:
            start_dir = os.path.expanduser("~")

    script = (
        "import tkinter as tk\n"
        "from tkinter import filedialog\n"
        "root = tk.Tk()\n"
        "root.withdraw()\n"
        "try:\n"
        "    root.attributes('-topmost', True)\n"
        "except Exception:\n"
        "    pass\n"
        "root.update()\n"
        "path = filedialog.askdirectory(initialdir=r" + repr(start_dir) + ", title='Select Local LLM Folder (containing llama-server / .gguf)')\n"
        "root.destroy()\n"
        "if path:\n"
        "    print(path)\n"
    )
    try:
        res = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        if res.returncode == 0:
            chosen = (res.stdout or "").strip()
            if chosen and os.path.isdir(chosen):
                return os.path.abspath(chosen)
    except Exception:
        return None
    return None


def _find_free_port(preferred: int = 8081, max_attempts: int = 15) -> int:
    for p in range(int(preferred), int(preferred) + max_attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", p)) != 0:
                return p
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class LocalLLMRuntimeManager:
    """Starts, monitors, and stops a managed background llama-server process."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._gen = 0
        self._proc: Optional[subprocess.Popen] = None
        self._state = "idle"
        self._folder = ""
        self._server_path: Optional[str] = None
        self._model_path: Optional[str] = None
        self._model_alias = ""
        self._port: Optional[int] = None
        self._base_url = ""
        self._models: List[Dict[str, Any]] = []
        self._error: Optional[str] = None

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "state": self._state,
                "managed": self._proc is not None and self._proc.poll() is None,
                "folder": self._folder,
                "server_path": self._server_path,
                "model_path": self._model_path,
                "model_alias": self._model_alias,
                "port": self._port,
                "base_url": self._base_url,
                "models": list(self._models),
                "error": self._error,
            }

    def _terminate_locked(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)
        except Exception:
            pass
        finally:
            if proc.stderr is not None:
                try:
                    proc.stderr.close()
                except Exception:
                    pass

    def stop(self) -> Dict[str, Any]:
        with self._lock:
            self._gen += 1
            self._terminate_locked()
            self._state = "idle"
            self._port = None
            self._base_url = ""
            self._error = None
            return self.get_status()

    def shutdown(self) -> None:
        self.stop()

    def start_from_folder(
        self,
        folder: str,
        model_path: Optional[str] = None,
        preferred_port: int = 8081,
        on_ready: Optional[Callable[[str, str], None]] = None,
    ) -> Dict[str, Any]:
        scan = scan_llm_folder(folder)
        if not scan["ok"]:
            with self._lock:
                self._gen += 1
                self._terminate_locked()
                self._folder = scan["folder"]
                self._server_path = scan["server_path"]
                self._models = list(scan["models"])
                self._model_path = None
                self._model_alias = ""
                self._port = None
                self._base_url = ""
                self._state = "error"
                self._error = scan["error"]
                return self.get_status()

        models = scan["models"]
        chosen = models[0]
        if model_path:
            req_norm = os.path.normcase(os.path.abspath(model_path)) if os.path.isabs(model_path) else ""
            req_raw = model_path.strip().lower()
            for m in models:
                if (
                    (req_norm and os.path.normcase(m["path"]) == req_norm)
                    or m["name"].lower() == req_raw
                    or m["alias"].lower() == req_raw
                ):
                    chosen = m
                    break

        with self._lock:
            if (
                self._proc is not None
                and self._proc.poll() is None
                and self._state in ("starting", "running")
                and self._server_path == scan["server_path"]
                and self._model_path == chosen["path"]
            ):
                self._folder = scan["folder"]
                self._models = list(models)
                return self.get_status()

            self._gen += 1
            gen = self._gen
            self._terminate_locked()

            port = _find_free_port(preferred_port)
            base_url = f"http://127.0.0.1:{port}/v1"
            threads = str(max(2, min(8, (os.cpu_count() or 4) // 2 or 2)))
            cmd = [
                scan["server_path"],
                "-m",
                chosen["path"],
                "--alias",
                chosen["alias"],
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "-c",
                "4096",
                "-t",
                threads,
            ]

            creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=os.path.dirname(scan["server_path"]) or scan["folder"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    creationflags=creation_flags,
                )
            except Exception as exc:
                self._folder = scan["folder"]
                self._server_path = scan["server_path"]
                self._models = list(models)
                self._model_path = chosen["path"]
                self._model_alias = chosen["alias"]
                self._port = None
                self._base_url = ""
                self._state = "error"
                self._error = f"Failed to start llama-server: {exc}"
                return self.get_status()

            self._proc = proc
            self._state = "starting"
            self._folder = scan["folder"]
            self._server_path = scan["server_path"]
            self._model_path = chosen["path"]
            self._model_alias = chosen["alias"]
            self._port = port
            self._base_url = base_url
            self._models = list(models)
            self._error = None

            t = threading.Thread(
                target=self._wait_until_ready,
                args=(gen, proc, base_url, chosen["alias"], on_ready),
                daemon=True,
            )
            t.start()
            return self.get_status()

    def _wait_until_ready(
        self,
        gen: int,
        proc: subprocess.Popen,
        base_url: str,
        alias: str,
        on_ready: Optional[Callable[[str, str], None]],
    ) -> None:
        models_url = f"{base_url.rstrip('/')}/models"
        deadline = time.monotonic() + 45.0

        while time.monotonic() < deadline:
            with self._lock:
                if self._gen != gen:
                    return
            rc = proc.poll()
            if rc is not None:
                err_tail = ""
                if proc.stderr is not None:
                    try:
                        err_tail = proc.stderr.read().decode("utf-8", errors="replace")[-280:].strip()
                    except Exception:
                        pass
                with self._lock:
                    if self._gen == gen:
                        self._proc = None
                        self._state = "error"
                        self._error = f"llama-server exited early (code {rc}){': ' + err_tail if err_tail else '.'}"
                return

            try:
                req = urllib.request.Request(models_url, headers={"Accept": "application/json"}, method="GET")
                with urllib.request.urlopen(req, timeout=1.2) as resp:
                    if resp.status == 200:
                        body = json.loads(resp.read().decode("utf-8", errors="replace") or "{}")
                        if isinstance(body, dict) and "data" in body:
                            with self._lock:
                                if self._gen != gen:
                                    return
                                self._state = "running"
                                self._error = None
                            if on_ready is not None:
                                try:
                                    on_ready(base_url, alias)
                                except Exception:
                                    pass
                            return
            except urllib.error.HTTPError:
                # llama-server returns 503 while loading weights into RAM
                pass
            except Exception:
                pass
            time.sleep(0.25)

        with self._lock:
            if self._gen == gen:
                self._state = "error"
                self._error = "Timed out waiting for managed llama-server to finish loading the model."
