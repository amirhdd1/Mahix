# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""Configuration, presets, and OSI open-weight model catalog for the optional Mahix Coach."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

REVIEW_PRESETS: Dict[str, Dict[str, Any]] = {
    "fast": {"label": "Fast", "depth": 11, "time_sec": 0.06},
    "balanced": {"label": "Balanced", "depth": 14, "time_sec": 0.15},
    "deep": {"label": "Deep", "depth": 18, "time_sec": 0.40},
}

BACKEND_PRESETS: Dict[str, Dict[str, str]] = {
    "ollama": {
        "label": "Ollama (Local)",
        "base_url": "http://127.0.0.1:11434/v1",
        "default_model": "qwen3:8b",
    },
    "llamacpp": {
        "label": "llama.cpp server (Local)",
        "base_url": "http://127.0.0.1:8081/v1",
        "default_model": "qwen3-8b",
    },
    "lmstudio": {
        "label": "LM Studio (Local)",
        "base_url": "http://127.0.0.1:1234/v1",
        "default_model": "qwen3-8b",
    },
    "custom": {
        "label": "Custom OpenAI-Compatible",
        "base_url": "http://127.0.0.1:11434/v1",
        "default_model": "qwen3:8b",
    },
}

# Strictly OSI-approved permissive open-weight models compatible with GPL-3.0 workflows (last 3 reference options).
RECOMMENDED_OPEN_MODELS: List[Dict[str, str]] = [
    {
        "id": "qwen3:8b",
        "name": "Qwen3 8B",
        "license": "Apache-2.0",
        "size": "~5.2 GB (Q4)",
        "note": "Best local prose and tactical synthesis.",
        "ollama_cmd": "ollama pull qwen3:8b",
    },
    {
        "id": "qwen3:4b",
        "name": "Qwen3 4B",
        "license": "Apache-2.0",
        "size": "~2.6 GB (Q4)",
        "note": "Lightweight option for laptops or CPU inference.",
        "ollama_cmd": "ollama pull qwen3:4b",
    },
    {
        "id": "phi4-mini",
        "name": "Phi-4 Mini",
        "license": "MIT",
        "size": "~2.5 GB (Q4)",
        "note": "Compact MIT-licensed reasoning model.",
        "ollama_cmd": "ollama pull phi4-mini",
    },
]


def _parse_bool_env(val: Optional[str], default: bool = False) -> bool:
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def get_user_settings_path() -> str:
    """Returns the per-user JSON file path storing remembered Coach LLM settings."""
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
        return os.path.join(base, "Mahix", "coach_settings.json")
    cfg_root = os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    return os.path.join(cfg_root, "mahix", "coach_settings.json")


def load_user_coach_settings() -> Dict[str, Any]:
    path = get_user_settings_path()
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as fp:
            data = json.load(fp)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_user_coach_settings(data: Dict[str, Any]) -> None:
    path = get_user_settings_path()
    try:
        existing = load_user_coach_settings()
        existing.update({k: v for k, v in data.items() if v is not None})
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fp:
            json.dump(existing, fp, indent=2)
    except Exception:
        pass


def is_loopback_base_url(url: str) -> bool:
    """Returns True when URL host is loopback-only (127.0.0.1 / localhost / ::1)."""
    from urllib.parse import urlparse

    raw = (url or "").strip()
    if not raw:
        return False
    try:
        parsed = urlparse(raw if "://" in raw else f"http://{raw}")
    except Exception:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


def is_unc_or_network_path(folder: str) -> bool:
    """Returns True if folder is empty, contains NUL, or looks like a UNC/network path."""
    raw = (folder or "").strip().strip('"').strip("'")
    if not raw or "\x00" in raw:
        return True
    if raw.startswith("\\\\") or raw.startswith("//") or raw.lower().startswith("\\\\?\\unc\\"):
        return True
    if "://" in raw:
        return True
    abs_folder = os.path.abspath(os.path.expanduser(raw))
    return abs_folder.startswith("\\\\") or abs_folder.startswith("//")


def is_safe_local_folder(folder: str) -> bool:
    """Rejects empty/UNC/remote-looking/nonexistent paths before managed llama-server launch."""
    if is_unc_or_network_path(folder):
        return False
    raw = folder.strip().strip('"').strip("'")
    abs_folder = os.path.abspath(os.path.expanduser(raw))
    return os.path.isdir(abs_folder)


@dataclass
class CoachConfig:
    enabled: bool = False
    backend_preset: str = "ollama"
    base_url: str = "http://127.0.0.1:11434/v1"
    model: str = "qwen3:8b"
    api_key: str = ""
    temperature: float = 0.3
    max_tokens: int = 300
    timeout_sec: float = 45.0
    review_preset: str = "balanced"
    include_nnue_attribution: bool = True
    llm_folder: str = ""
    llm_model_file: str = ""

    @classmethod
    def from_env(cls) -> "CoachConfig":
        from .runtime import default_llm_folder_candidates

        cfg = cls()
        saved = load_user_coach_settings()
        if isinstance(saved.get("llm_folder"), str) and is_safe_local_folder(saved["llm_folder"]):
            cfg.llm_folder = os.path.abspath(os.path.expanduser(saved["llm_folder"].strip().strip('"').strip("'")))
        if isinstance(saved.get("llm_model_file"), str):
            cfg.llm_model_file = saved["llm_model_file"]

        cfg.enabled = _parse_bool_env(os.environ.get("MAHIX_COACH_ENABLED"), default=False)
        env_folder = os.environ.get("MAHIX_COACH_LLM_FOLDER")
        if env_folder and env_folder.strip() and is_safe_local_folder(env_folder):
            cfg.llm_folder = os.path.abspath(os.path.expanduser(env_folder.strip().strip('"').strip("'")))
        if not cfg.llm_folder:
            cands = default_llm_folder_candidates()
            if cands:
                cfg.llm_folder = cands[0]

        env_url = os.environ.get("MAHIX_COACH_URL")
        if env_url and env_url.strip() and is_loopback_base_url(env_url):
            cfg.base_url = env_url.strip()
        env_model = os.environ.get("MAHIX_COACH_MODEL")
        if env_model and env_model.strip():
            cfg.model = env_model.strip()
        env_key = os.environ.get("MAHIX_COACH_API_KEY")
        if env_key is not None:
            cfg.api_key = env_key.strip()
        env_preset = os.environ.get("MAHIX_COACH_REVIEW_PRESET")
        if env_preset and env_preset.strip().lower() in REVIEW_PRESETS:
            cfg.review_preset = env_preset.strip().lower()
        return cfg

    def to_public_dict(self) -> Dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "backend_preset": self.backend_preset,
            "base_url": self.base_url,
            "model": self.model,
            "has_api_key": bool(self.api_key),
            "temperature": float(self.temperature),
            "max_tokens": int(self.max_tokens),
            "timeout_sec": float(self.timeout_sec),
            "review_preset": self.review_preset if self.review_preset in REVIEW_PRESETS else "balanced",
            "include_nnue_attribution": bool(self.include_nnue_attribution),
            "llm_folder": self.llm_folder,
            "llm_model_file": self.llm_model_file,
        }
