#!/usr/bin/env python3
# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""
infra_config.py — Load private local/VPS/cloud infrastructure settings from
`configs/local_infra.json` (gitignored) with environment-variable overrides.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INFRA_PATH = PROJECT_ROOT / "configs" / "local_infra.json"


def load_infra() -> dict[str, Any]:
    """Read `configs/local_infra.json` if present, returning {} if missing."""
    if not DEFAULT_INFRA_PATH.exists():
        return {}
    try:
        data = json.loads(DEFAULT_INFRA_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def get_primary_vps() -> str:
    """Return primary VPS SSH target (env `MAHIX_VPS_PRIMARY` or config `vps_primary`).

    Legacy helper kept for Gen-9/10/11 compatibility; VPS is retired from active
    Gen-12/Gen-13 pipelines.
    """
    env_val = os.environ.get("MAHIX_VPS_PRIMARY", "").strip()
    if env_val:
        return env_val
    val = load_infra().get("vps_primary", "")
    return val.strip() if isinstance(val, str) else ""


def get_single_core_vps_hosts() -> list[str]:
    """Return list of single-core VPS host tokens from env or config.

    Legacy helper kept for Gen-9/10/11 compatibility; VPS is retired from active
    Gen-12/Gen-13 pipelines.
    """
    env_val = os.environ.get("MAHIX_VPS_SINGLE_CORE", "").strip()
    if env_val:
        return [tok.strip() for tok in env_val.split(",") if tok.strip()]
    raw = load_infra().get("vps_single_core_hosts", [])
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    if isinstance(raw, str):
        return [tok.strip() for tok in raw.split(",") if tok.strip()]
    return []


def is_single_core_host(host: str) -> bool:
    """Return True if any configured single-core VPS token is contained in `host`.

    Legacy helper kept for Gen-9/10/11 compatibility; VPS is retired from active
    Gen-12/Gen-13 pipelines.
    """
    if not host:
        return False
    return any(tok in host for tok in get_single_core_vps_hosts() if tok)


def is_primary_vps(host: str) -> bool:
    """Return True if the configured primary VPS host part is contained in `host`.

    Legacy helper kept for Gen-9/10/11 compatibility; VPS is retired from active
    Gen-12/Gen-13 pipelines.
    """
    primary = get_primary_vps()
    if not primary or not host:
        return False
    host_part = primary.split("@")[-1].strip()
    return bool(host_part) and (host_part in host)


def get_ux305_config() -> tuple[str, str]:
    """Return `(user, host)` for secondary LAN worker from env or config.

    Legacy helper kept for Gen-9/10/11 compatibility; UX305 is retired from active
    Gen-12/Gen-13 pipelines.
    """
    cfg = load_infra()
    user = os.environ.get("MAHIX_UX305_USER", "").strip()
    if not user:
        raw_u = cfg.get("ux305_user", "")
        user = raw_u.strip() if isinstance(raw_u, str) else ""
    host = os.environ.get("MAHIX_UX305_HOST", "").strip()
    if not host:
        raw_h = cfg.get("ux305_host", "")
        host = raw_h.strip() if isinstance(raw_h, str) else ""
    return user, host


def get_surface_pro4_config() -> tuple[str, str]:
    """Return `(user, host)` for Surface Pro 4 LAN worker from env or config.

    Legacy helper kept for compatibility; Surface Pro 4 is retired from active
    Gen-12/Gen-13 pipelines.
    """
    cfg = load_infra()
    user = os.environ.get("MAHIX_SURFACE_PRO4_USER", "").strip()
    if not user:
        raw_u = cfg.get("surface_pro4_user", "")
        user = raw_u.strip() if isinstance(raw_u, str) else ""
    host = os.environ.get("MAHIX_SURFACE_PRO4_HOST", "").strip()
    if not host:
        raw_h = cfg.get("surface_pro4_host", "")
        host = raw_h.strip() if isinstance(raw_h, str) else ""
    return user, host


def get_gdrive_folder_id(gen: str) -> str:
    """Return Google Drive folder ID for `gen` from env or config."""
    env_key = f"MAHIX_GDRIVE_{gen.upper()}_ID"
    env_val = os.environ.get(env_key, "").strip()
    if env_val:
        return env_val
    folders = load_infra().get("gdrive_folders", {})
    if isinstance(folders, dict):
        val = folders.get(gen, "")
        return val.strip() if isinstance(val, str) else ""
    return ""


def get_rclone_remote(gen: str) -> str:
    """Return optional rclone remote path for `gen` from env or config."""
    env_key = f"MAHIX_RCLONE_{gen.upper()}_REMOTE"
    env_val = os.environ.get(env_key, "").strip()
    if env_val:
        return env_val
    remotes = load_infra().get("rclone_remotes", {})
    if isinstance(remotes, dict):
        val = remotes.get(gen, "")
        return val.strip() if isinstance(val, str) else ""
    return ""
