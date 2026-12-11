# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""Optional Local-LLM Chess Coach & Game Review module for Mahix 2.4."""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Dict, Iterator, Optional

import chess

from .config import (
    BACKEND_PRESETS,
    RECOMMENDED_OPEN_MODELS,
    REVIEW_PRESETS,
    CoachConfig,
    is_loopback_base_url,
    is_safe_local_folder,
    is_unc_or_network_path,
    save_user_coach_settings,
)
from .evidence import CoachEngineWorker, build_move_evidence, build_position_evidence
from .explainer import CoachExplainer
from .llm_client import LocalLLMClient
from .reviewer import GameReviewer
from .runtime import LocalLLMRuntimeManager, browse_for_llm_folder, scan_llm_folder


class CoachService:
    """High-level facade combining GameReviewer, Evidence extraction, and LocalLLM explanation."""

    def __init__(self, config: Optional[CoachConfig] = None):
        self.config = config or CoachConfig.from_env()
        self.llm_client = LocalLLMClient(self.config)
        self.probe_worker = CoachEngineWorker(threads=1, hash_mb=64)
        self.review_worker = CoachEngineWorker(threads=1, hash_mb=64)
        self.reviewer = GameReviewer(worker=self.review_worker)
        self.explainer = CoachExplainer(self.llm_client)
        self.runtime = LocalLLMRuntimeManager()

        self._health_lock = threading.Lock()
        self._last_health: Optional[Dict[str, Any]] = None
        self._last_health_ts: float = 0.0
        self._url_explicitly_set: bool = bool((os.environ.get("MAHIX_COACH_URL") or "").strip())
        self._model_explicitly_set: bool = bool((os.environ.get("MAHIX_COACH_MODEL") or "").strip())

    def set_enabled(self, enabled: bool) -> None:
        self.config.enabled = bool(enabled)

    def update_config(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        url_error: Optional[str] = None
        folder_error: Optional[str] = None
        if "enabled" in updates:
            self.config.enabled = bool(updates["enabled"])
        if "backend_preset" in updates and updates["backend_preset"] in BACKEND_PRESETS:
            preset_key = str(updates["backend_preset"])
            self.config.backend_preset = preset_key
            self._url_explicitly_set = True
            if "base_url" not in updates:
                self.config.base_url = BACKEND_PRESETS[preset_key]["base_url"]
            if "model" not in updates and not updates.get("preserve_model"):
                self.config.model = BACKEND_PRESETS[preset_key]["default_model"]
        if "base_url" in updates and str(updates["base_url"]).strip():
            new_url = str(updates["base_url"]).strip()
            if not is_loopback_base_url(new_url):
                url_error = "Coach LLM URL must target loopback (127.0.0.1 / localhost / ::1)."
            else:
                prev_url = (self.config.base_url or "").rstrip("/")
                self.config.base_url = new_url
                self._url_explicitly_set = True
                # Never reuse a prior API key against a newly configured endpoint.
                if prev_url != new_url.rstrip("/") and "api_key" not in updates:
                    self.config.api_key = ""
        if "model" in updates and str(updates["model"]).strip():
            self.config.model = str(updates["model"]).strip()
            self._model_explicitly_set = True
        if "api_key" in updates:
            self.config.api_key = str(updates["api_key"] or "").strip()
        if "review_preset" in updates and updates["review_preset"] in REVIEW_PRESETS:
            self.config.review_preset = str(updates["review_preset"])
        if "include_nnue_attribution" in updates:
            self.config.include_nnue_attribution = bool(updates["include_nnue_attribution"])
        if "temperature" in updates:
            self.config.temperature = max(0.0, min(1.5, float(updates["temperature"])))
        if "max_tokens" in updates:
            self.config.max_tokens = max(80, min(1024, int(updates["max_tokens"])))
        if "llm_folder" in updates and updates["llm_folder"] is not None:
            folder = str(updates["llm_folder"]).strip()
            if not folder:
                self.config.llm_folder = ""
            elif is_unc_or_network_path(folder):
                folder_error = "LLM folder must be a local directory (UNC/network paths are blocked)."
            elif not is_safe_local_folder(folder):
                folder_error = f"LLM folder does not exist: {folder}"
            else:
                self.config.llm_folder = os.path.abspath(os.path.expanduser(folder.strip('"').strip("'")))
        if "llm_model_file" in updates and updates["llm_model_file"] is not None:
            self.config.llm_model_file = str(updates["llm_model_file"]).strip()

        # Invalidate cached health check whenever connection config changes
        with self._health_lock:
            self._last_health = None
            self._last_health_ts = 0.0

        if updates.get("auto_start_managed") and self.config.enabled and not folder_error:
            self.maybe_autostart_managed_llm()

        check_llm = bool(updates.get("check_llm", False)) and url_error is None
        status = self.get_status(check_llm=check_llm)
        if url_error:
            status["error"] = url_error
            status["ok"] = False
        if folder_error:
            status["error"] = folder_error
            status["ok"] = False
        return status

    def _on_managed_llm_ready(self, base_url: str, alias: str) -> None:
        self.config.backend_preset = "llamacpp"
        self.config.base_url = base_url
        self.config.model = alias
        self._url_explicitly_set = True
        self._model_explicitly_set = True
        with self._health_lock:
            self._last_health = None
            self._last_health_ts = 0.0

    def configure_llm_folder(
        self,
        folder: str,
        model_path: Optional[str] = None,
        auto_start: bool = True,
        persist: bool = True,
    ) -> Dict[str, Any]:
        raw = folder.strip().strip('"').strip("'") if folder and folder.strip() else ""
        if raw and is_unc_or_network_path(raw):
            status = self.get_status(check_llm=False)
            status["ok"] = False
            status["error"] = "LLM folder must be a local directory (UNC/network paths are blocked)."
            return status

        cleaned = os.path.abspath(os.path.expanduser(raw)) if raw else ""
        if cleaned and not os.path.isdir(cleaned):
            status = self.get_status(check_llm=False)
            status["ok"] = False
            status["error"] = f"LLM folder does not exist: {cleaned}"
            return status

        next_model_file: Optional[str] = None
        if model_path is not None:
            candidate = str(model_path).strip()
            if candidate:
                abs_model = os.path.abspath(os.path.expanduser(candidate))
                inside = False
                if cleaned:
                    try:
                        inside = os.path.commonpath([os.path.normcase(abs_model), os.path.normcase(cleaned)]) == os.path.normcase(cleaned)
                    except ValueError:
                        inside = False
                if cleaned and not inside:
                    status = self.get_status(check_llm=False)
                    status["ok"] = False
                    status["error"] = "Model path must be inside the selected LLM folder."
                    return status
                next_model_file = abs_model
            else:
                next_model_file = ""

        self.config.llm_folder = cleaned
        if next_model_file is not None:
            self.config.llm_model_file = next_model_file
        if persist and cleaned:
            save_user_coach_settings(
                {
                    "llm_folder": self.config.llm_folder,
                    "llm_model_file": self.config.llm_model_file,
                }
            )
        if auto_start and cleaned:
            rt = self.runtime.start_from_folder(
                cleaned,
                model_path=self.config.llm_model_file or None,
                on_ready=self._on_managed_llm_ready,
            )
            if rt.get("model_path"):
                self.config.llm_model_file = str(rt["model_path"])
                if persist:
                    save_user_coach_settings({"llm_model_file": self.config.llm_model_file})
            if rt.get("state") == "running" and rt.get("base_url") and rt.get("model_alias"):
                self._on_managed_llm_ready(str(rt["base_url"]), str(rt["model_alias"]))
        with self._health_lock:
            self._last_health = None
            self._last_health_ts = 0.0
        return self.get_status(check_llm=False)

    def stop_managed_llm(self) -> Dict[str, Any]:
        self.runtime.stop()
        with self._health_lock:
            self._last_health = None
            self._last_health_ts = 0.0
        return self.get_status(check_llm=False)

    def maybe_autostart_managed_llm(self) -> None:
        health = self.get_llm_health(force=True)
        if health.get("connected"):
            return
        rt_status = self.runtime.get_status()
        if (
            rt_status.get("state") == "idle"
            and self.config.llm_folder
            and os.path.isdir(self.config.llm_folder)
        ):
            self.runtime.start_from_folder(
                self.config.llm_folder,
                model_path=self.config.llm_model_file or None,
                on_ready=self._on_managed_llm_ready,
            )

    def get_llm_health(self, force: bool = False) -> Dict[str, Any]:
        with self._health_lock:
            now = time.monotonic()
            if not force and self._last_health is not None and (now - self._last_health_ts) < 15.0:
                return dict(self._last_health)
        health = self.llm_client.check_health(timeout_sec=2.5)
        if (
            not health.get("connected")
            and not self._url_explicitly_set
            and (self.config.base_url or "").rstrip("/") == "http://127.0.0.1:11434/v1"
        ):
            llama_url = BACKEND_PRESETS["llamacpp"]["base_url"]
            probe_cfg = CoachConfig(
                enabled=self.config.enabled,
                backend_preset="llamacpp",
                base_url=llama_url,
                model=self.config.model,
                api_key=self.config.api_key,
            )
            llama_health = LocalLLMClient(probe_cfg).check_health(timeout_sec=1.5)
            if llama_health.get("connected"):
                self.config.backend_preset = "llamacpp"
                self.config.base_url = llama_url
                health = llama_health

        avail = health.get("available_models") or []
        if (
            health.get("connected")
            and not health.get("model_found")
            and avail
            and not self._model_explicitly_set
        ):
            rec_ids = [m["id"].lower() for m in RECOMMENDED_OPEN_MODELS]
            chosen = None
            for rid in rec_ids:
                for cand in avail:
                    cl = cand.lower()
                    if cl == rid or cl.startswith(rid + ":") or cl.startswith(rid + "-") or (":" in rid and cl.startswith(rid)):
                        chosen = cand
                        break
                if chosen:
                    break
            if not chosen:
                chosen = avail[0]
            self.config.model = chosen
            health["model"] = chosen
            health["model_found"] = True
            health["setup_hint"] = f"Ready with {chosen}."
        with self._health_lock:
            self._last_health = dict(health)
            self._last_health_ts = time.monotonic()
        return health

    def get_status(self, game_token: Any = None, check_llm: bool = False) -> Dict[str, Any]:
        llm_health: Optional[Dict[str, Any]] = None
        if check_llm:
            llm_health = self.get_llm_health(force=True)
        elif self.config.enabled:
            with self._health_lock:
                if self._last_health is not None:
                    llm_health = dict(self._last_health)

        return {
            "available": True,
            "config": self.config.to_public_dict(),
            "backend_presets": BACKEND_PRESETS,
            "review_presets": REVIEW_PRESETS,
            "recommended_models": RECOMMENDED_OPEN_MODELS,
            "llm_health": llm_health,
            "runtime": self.runtime.get_status(),
            "review": self.reviewer.get_status(game_token=game_token),
        }

    def start_review(self, controller: Any, preset: Optional[str] = None) -> Dict[str, Any]:
        snap = controller.get_game_snapshot()
        chosen = preset if preset in REVIEW_PRESETS else self.config.review_preset
        return self.reviewer.start_review(
            root_fen=snap["root_fen"],
            moves_uci=snap["moves_uci"],
            model_path=snap["model_path"],
            preset=chosen,
            book=getattr(controller, "book", None),
            game_token=snap["game_token"],
        )

    def cancel_review(self) -> Dict[str, Any]:
        self.reviewer.cancel()
        return self.reviewer.get_status()

    def explain(
        self,
        controller: Any,
        mode: str = "move",
        use_llm: bool = True,
        ply_override: Optional[int] = None,
    ) -> Dict[str, Any]:
        snap = controller.get_game_snapshot()
        model_path = snap["model_path"]
        game_token = snap["game_token"]

        if mode == "game":
            rev = self.reviewer.get_status(game_token=game_token)
            if rev.get("status") != "completed" or not rev.get("summary"):
                return {
                    "ok": False,
                    "source": "deterministic",
                    "text": "Run Game Review first so Mahix can summarize the full game.",
                    "arrows": [],
                }
            return self.explainer.summarize_game(rev, snap["headers"], use_llm=use_llm)

        if mode == "move":
            target_ply = snap["view_ply"] if ply_override is None else int(ply_override)
            # `view_ply` represents number of moves played so far; move leading to view_ply is index view_ply - 1
            move_idx = target_ply - 1
            if move_idx < 0 or move_idx >= len(snap["moves_uci"]):
                return {
                    "ok": False,
                    "source": "deterministic",
                    "text": "No played move is selected yet. Make a move or step forward in the move list first.",
                    "arrows": [],
                }
            board_before = chess.Board(snap["root_fen"])
            for u in snap["moves_uci"][:move_idx]:
                board_before.push(chess.Move.from_uci(u))
            played_mv = chess.Move.from_uci(snap["moves_uci"][move_idx])
            rev_item = self.reviewer.get_move_review(move_idx, game_token=game_token)
            evidence = build_move_evidence(
                worker=self.probe_worker,
                board_before=board_before,
                played_move=played_mv,
                ply=move_idx,
                model_path=model_path,
                review_item=rev_item,
                include_nnue=self.config.include_nnue_attribution,
                root_fen=snap["root_fen"],
                moves_uci=snap["moves_uci"][: move_idx + 1],
                book=getattr(controller, "book", None),
            )
            pv_before_uci: list[str] = list((evidence.get("best_move") or {}).get("pv_uci") or [])
            pv_after_uci: list[str] = list((evidence.get("refutation") or {}).get("pv_uci") or [])
            return self.explainer.explain_move(
                evidence=evidence,
                board_before=board_before,
                pv_before_uci=pv_before_uci,
                pv_after_uci=pv_after_uci,
                use_llm=use_llm,
            )

        # Default: explain best move for the currently viewed position
        view_board = controller.get_view_board()
        cached_telem = getattr(controller, "last_telemetry", None)
        view_ply = int(snap.get("view_ply", 0) or 0)
        evidence = build_position_evidence(
            worker=self.probe_worker,
            board=view_board,
            model_path=model_path,
            cached_telemetry=cached_telem,
            include_nnue=self.config.include_nnue_attribution,
            root_fen=snap["root_fen"],
            moves_uci=snap["moves_uci"][:view_ply],
            book=getattr(controller, "book", None),
        )
        return self.explainer.explain_position(
            evidence=evidence,
            board=view_board,
            use_llm=use_llm,
        )

    def explain_stream(
        self,
        controller: Any,
        mode: str = "move",
        use_llm: bool = True,
        ply_override: Optional[int] = None,
    ) -> Iterator[Dict[str, Any]]:
        """Streams Coach explain events (meta, delta tokens, done) for live UI typing."""
        snap = controller.get_game_snapshot()
        model_path = snap["model_path"]
        game_token = snap["game_token"]

        if mode == "game":
            rev = self.reviewer.get_status(game_token=game_token)
            yield from self.explainer.stream_game(rev, snap["headers"], use_llm=use_llm)
            return

        if mode == "move":
            target_ply = snap["view_ply"] if ply_override is None else int(ply_override)
            move_idx = target_ply - 1
            if move_idx < 0 or move_idx >= len(snap["moves_uci"]):
                yield {
                    "event": "done",
                    "ok": False,
                    "source": "deterministic",
                    "text": "No played move is selected yet. Make a move or step forward in the move list first.",
                    "arrows": [],
                }
                return
            board_before = chess.Board(snap["root_fen"])
            for u in snap["moves_uci"][:move_idx]:
                board_before.push(chess.Move.from_uci(u))
            played_mv = chess.Move.from_uci(snap["moves_uci"][move_idx])
            rev_item = self.reviewer.get_move_review(move_idx, game_token=game_token)
            evidence = build_move_evidence(
                worker=self.probe_worker,
                board_before=board_before,
                played_move=played_mv,
                ply=move_idx,
                model_path=model_path,
                review_item=rev_item,
                include_nnue=self.config.include_nnue_attribution,
                root_fen=snap["root_fen"],
                moves_uci=snap["moves_uci"][: move_idx + 1],
                book=getattr(controller, "book", None),
            )
            pv_before_uci: list[str] = list((evidence.get("best_move") or {}).get("pv_uci") or [])
            pv_after_uci: list[str] = list((evidence.get("refutation") or {}).get("pv_uci") or [])
            yield from self.explainer.stream_move(
                evidence=evidence,
                board_before=board_before,
                pv_before_uci=pv_before_uci,
                pv_after_uci=pv_after_uci,
                use_llm=use_llm,
            )
            return

        view_board = controller.get_view_board()
        cached_telem = getattr(controller, "last_telemetry", None)
        view_ply = int(snap.get("view_ply", 0) or 0)
        evidence = build_position_evidence(
            worker=self.probe_worker,
            board=view_board,
            model_path=model_path,
            cached_telemetry=cached_telem,
            include_nnue=self.config.include_nnue_attribution,
            root_fen=snap["root_fen"],
            moves_uci=snap["moves_uci"][:view_ply],
            book=getattr(controller, "book", None),
        )
        yield from self.explainer.stream_position(
            evidence=evidence,
            board=view_board,
            use_llm=use_llm,
        )

    def shutdown(self) -> None:
        self.runtime.shutdown()
        self.reviewer.shutdown()
        self.probe_worker.shutdown()


__all__ = [
    "BACKEND_PRESETS",
    "CoachConfig",
    "CoachService",
    "RECOMMENDED_OPEN_MODELS",
    "REVIEW_PRESETS",
]
