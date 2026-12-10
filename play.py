#!/usr/bin/env python3
# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""
Mahix 2.4 — Web Chess Arena & Analysis Board.
Single-entry browser GUI powered by native C++20 Mahix 2.4 NNUE with
real-time evaluation bar, PV arrows, and optional local-LLM Coach.
Usage:
  python play.py [--port 8080] [--no-browser]
"""

import argparse
import atexit
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import secrets
import socket
import sys
from urllib.parse import parse_qs, urlparse
import webbrowser

import chess
import chess.svg

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from gui.engine_controller import EngineGameController

try:
    from coach import CoachConfig, CoachService
    from coach.runtime import browse_for_llm_folder, scan_llm_folder
except Exception:
    CoachConfig = None  # type: ignore
    CoachService = None  # type: ignore
    browse_for_llm_folder = None  # type: ignore
    scan_llm_folder = None  # type: ignore

# Global controller & optional coach service for HTTP handlers
controller = EngineGameController()
controller.game_mode = "analysis"
coach_service = CoachService(CoachConfig.from_env()) if CoachService is not None else None

# Per-process CSRF token for localhost POST APIs (mitigates cross-site request forgery).
MAHIX_CSRF_TOKEN = secrets.token_urlsafe(32)
CSRF_HEADER = "X-Mahix-CSRF"
CSRF_PLACEHOLDER = "__MAHIX_CSRF_TOKEN__"


def _cleanup_coach():
    if coach_service is not None:
        try:
            coach_service.shutdown()
        except Exception:
            pass


atexit.register(_cleanup_coach)


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Mahix Chess Arena • Bauhaus Edition</title>
  <link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 36 36'%3E%3Crect width='36' height='36' fill='%23141414'/%3E%3Crect x='2' y='2' width='32' height='32' fill='%23FFFDF9'/%3E%3Crect x='4' y='4' width='13' height='13' fill='%23D9381E'/%3E%3Ccircle cx='25.5' cy='10.5' r='6.5' fill='%23F0B400'/%3E%3Cpolygon points='4,32 17,19 17,32' fill='%231B4FA0'/%3E%3Crect x='19' y='19' width='13' height='13' fill='%23141414'/%3E%3C/svg%3E">
  <style>
    :root {
      --bg-dark: #F4F1EA;
      --bg-surface: #EFECE3;
      --card-bg: #FFFDF9;
      --card-border: #141414;
      --accent: #1B4FA0;
      --accent-hover: #143B7A;
      --accent-green: #16794B;
      --accent-green-hover: #115E3A;
      --bau-red: #D9381E;
      --bau-red-hover: #B22A14;
      --bau-blue: #1B4FA0;
      --bau-yellow: #F0B400;
      --bau-green: #16794B;
      --text: #141414;
      --text-dim: #52514C;
      --sq-light: #F3EFE6;
      --sq-dark: #6D849B;
      --sq-highlight: rgba(240, 180, 0, 0.56);
      --sq-selected: rgba(27, 79, 160, 0.44);
      --sq-check: rgba(217, 56, 30, 0.80);
      --sq-annotated: rgba(240, 180, 0, 0.52);
      --shadow-sm: 2px 2px 0 #141414;
      --shadow-md: 4px 4px 0 #141414;
      --shadow-lg: 6px 6px 0 #141414;
      --grid-line: rgba(20, 20, 20, 0.045);
      --hover-bg: #E4DFD3;
      --code-bg: #141414;
      --code-fg: #FFFDF9;
      --graph-white-fill: rgba(240, 180, 0, 0.24);
      --graph-black-fill: rgba(20, 20, 20, 0.22);
      --graph-line: #141414;
      --graph-grid: rgba(20, 20, 20, 0.14);
    }
    html[data-theme="dark"] {
      --bg-dark: #121316;
      --bg-surface: #181A20;
      --card-bg: #20232B;
      --card-border: #E8E3D8;
      --accent: #4D8BF0;
      --accent-hover: #3570D4;
      --accent-green: #22A06B;
      --accent-green-hover: #198256;
      --bau-red: #E8452C;
      --bau-red-hover: #C9351F;
      --bau-blue: #4D8BF0;
      --bau-yellow: #F5C228;
      --bau-green: #22A06B;
      --text: #F4F1EA;
      --text-dim: #ABA69B;
      --sq-light: #DDD7C8;
      --sq-dark: #53697E;
      --shadow-sm: 2px 2px 0 #000000;
      --shadow-md: 4px 4px 0 #000000;
      --shadow-lg: 6px 6px 0 #000000;
      --grid-line: rgba(244, 241, 234, 0.045);
      --hover-bg: #2B303B;
      --code-bg: #F4F1EA;
      --code-fg: #141414;
      --graph-white-fill: rgba(243, 241, 234, 0.24);
      --graph-black-fill: rgba(77, 139, 240, 0.30);
      --graph-line: #F3F1EA;
      --graph-grid: rgba(243, 241, 234, 0.16);
    }
    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
      font-family: "Futura", "Century Gothic", "Jost", "Segoe UI", system-ui, -apple-system, sans-serif;
    }
    body {
      background-color: var(--bg-dark);
      background-image:
        linear-gradient(to right, var(--grid-line) 1px, transparent 1px),
        linear-gradient(to bottom, var(--grid-line) 1px, transparent 1px);
      background-size: 24px 24px;
      color: var(--text);
      min-height: 100vh;
      display: flex;
      flex-direction: column;
    }

    .bau-icon { width: 14px; height: 14px; flex-shrink: 0; display: inline-block; vertical-align: middle; }
    .bau-logo-sm { width: 18px; height: 18px; flex-shrink: 0; display: inline-block; vertical-align: middle; }

    /* Header */
    header {
      background: var(--card-bg);
      border-bottom: 3px solid var(--card-border);
      padding: 10px 24px 12px 24px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 14px;
      flex-wrap: wrap;
      position: relative;
    }
    header::after {
      content: "";
      position: absolute;
      left: 0;
      right: 0;
      bottom: -7px;
      height: 4px;
      background: linear-gradient(90deg, var(--bau-red) 0 33.33%, var(--bau-yellow) 33.33% 66.66%, var(--bau-blue) 66.66% 100%);
    }
    .brand { display: flex; align-items: center; gap: 12px; }
    .brand-mark {
      width: 38px;
      height: 38px;
      border: 2px solid var(--card-border);
      box-shadow: 3px 3px 0 var(--card-border);
      background: var(--card-bg);
      flex-shrink: 0;
      display: block;
    }
    .brand-title-col { display: flex; flex-direction: column; gap: 2px; }
    .brand h1 {
      font-size: 1.24rem;
      font-weight: 900;
      color: var(--text);
      letter-spacing: 0.06em;
      text-transform: uppercase;
      line-height: 1.05;
    }
    .brand-tag {
      font-size: 0.68rem;
      background: var(--bg-surface);
      border: 1.5px solid var(--card-border);
      color: var(--text);
      padding: 2px 8px;
      border-radius: 0;
      font-weight: 800;
      letter-spacing: 0.05em;
      text-transform: uppercase;
      width: fit-content;
    }
    .header-modes { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
    .mode-pill {
      background: var(--card-bg);
      color: var(--text);
      border: 2px solid var(--card-border);
      padding: 6px 13px;
      border-radius: 0;
      font-weight: 800;
      font-size: 0.77rem;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      cursor: pointer;
      transition: transform 0.1s, box-shadow 0.1s, background-color 0.15s;
      display: inline-flex;
      align-items: center;
      gap: 7px;
      box-shadow: var(--shadow-sm);
    }
    .mode-pill:hover { background: var(--bg-surface); transform: translate(-1px, -1px); box-shadow: 3px 3px 0 var(--card-border); }
    .mode-pill.active-analysis { background: var(--bau-blue); color: #FFFDF9; border-color: var(--card-border); }
    .mode-pill.active-play { background: var(--bau-red); color: #FFFDF9; border-color: var(--card-border); }
    .mode-pill.active-coach { background: var(--bau-yellow); color: #141414; border-color: var(--card-border); }

    /* Main Container */
    main {
      display: flex;
      flex: 1;
      padding: 16px 20px;
      gap: 20px;
      max-width: 1440px;
      margin: 0 auto;
      width: 100%;
      justify-content: center;
      align-items: flex-start;
    }

    /* Left Arena: Eval Bar + Board Column */
    .arena { display: flex; gap: 14px; align-items: flex-start; }

    /* Mahix Eval Bar Column */
    .dual-eval-col {
      display: flex;
      flex-direction: column;
      gap: 6px;
      user-select: none;
    }
    .dual-eval-row {
      display: flex;
      gap: 8px;
      align-items: center;
      justify-content: center;
    }
    .dual-eval-headers { height: 34px; }
    .dual-eval-footers { height: 26px; }
    .eval-col-label {
      width: 34px;
      text-align: center;
      font-size: 0.69rem;
      font-weight: 900;
      letter-spacing: 0.06em;
      padding: 3px 0;
      border-radius: 0;
      border: 2px solid var(--card-border);
    }
    .eval-label-mhx {
      color: #FFFDF9;
      background: var(--bau-red);
    }
    .eval-bar-readout {
      width: 34px;
      text-align: center;
      font-size: 0.68rem;
      font-weight: 800;
      color: var(--text-dim);
      font-variant-numeric: tabular-nums;
      white-space: nowrap;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }

    .eval-container {
      width: 34px;
      height: 560px;
      background: var(--bg-surface);
      border-radius: 0;
      overflow: hidden;
      position: relative;
      display: flex;
      flex-direction: column;
      border: 2px solid var(--card-border);
      box-shadow: 3px 3px 0 var(--card-border);
      transition: opacity 0.2s ease;
    }
    .eval-container.mhx-bar { border-top: 4px solid var(--bau-red); }
    .eval-container.flipped { flex-direction: column-reverse; }
    .eval-container.disabled { opacity: 0.35; filter: grayscale(0.75); }

    .eval-midline {
      position: absolute;
      top: 50%;
      left: 0;
      width: 100%;
      height: 2px;
      background: rgba(217, 56, 30, 0.7);
      z-index: 3;
      pointer-events: none;
    }
    .eval-fill-black {
      background: #141414;
      width: 100%;
      height: 50%;
    }
    .eval-fill-white {
      background: #FFFDF9;
      width: 100%;
      flex: 1;
    }
    .eval-score-text {
      position: absolute;
      width: 100%;
      text-align: center;
      font-size: 0.64rem;
      font-weight: 900;
      z-index: 4;
      user-select: none;
      letter-spacing: -0.02em;
      pointer-events: none;
      font-variant-numeric: tabular-nums;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }
    .eval-text-top { top: 6px; color: #FFFDF9; }
    .eval-text-bottom { bottom: 6px; color: #141414; }
    .eval-container.flipped .eval-text-top { color: #141414; }
    .eval-container.flipped .eval-text-bottom { color: #FFFDF9; }

    /* Chessboard Column */
    .board-wrapper { display: flex; flex-direction: column; gap: 8px; width: 560px; }
    .player-plate {
      height: 34px;
      background: var(--card-bg);
      border: 2px solid var(--card-border);
      border-radius: 0;
      padding: 0 10px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 0.78rem;
      box-shadow: var(--shadow-sm);
    }
    .player-plate.active-turn {
      border-color: var(--card-border);
      box-shadow: inset 6px 0 0 var(--bau-red), var(--shadow-sm);
    }
    .player-name { font-weight: 800; display: flex; align-items: center; gap: 7px; text-transform: uppercase; letter-spacing: 0.03em; font-size: 0.74rem; }
    .player-color-swatch {
      width: 11px;
      height: 11px;
      border-radius: 0;
      border: 2px solid var(--card-border);
      display: inline-block;
    }
    .swatch-white { background: #FFFDF9; }
    .swatch-black { background: #141414; }
    .player-captured {
      display: flex;
      align-items: center;
      gap: 6px;
      color: var(--text);
    }
    .cap-group {
      display: inline-flex;
      align-items: center;
    }
    .cap-piece {
      width: 22px;
      height: 22px;
      object-fit: contain;
      display: block;
      user-select: none;
      -webkit-user-drag: none;
      filter: drop-shadow(0 1px 1px rgba(20, 20, 20, 0.25));
    }
    .cap-group .cap-piece + .cap-piece {
      margin-left: -9px;
    }
    html[data-theme="dark"] .cap-piece.cap-black {
      filter: drop-shadow(0 0 1.2px rgba(244, 241, 234, 0.75));
    }
    .mat-adv {
      color: #141414;
      font-size: 0.74rem;
      font-weight: 900;
      letter-spacing: 0;
      background: var(--bau-yellow);
      border: 1.5px solid #141414;
      padding: 1px 6px;
      margin-left: 2px;
      border-radius: 0;
    }

    #boardContainer {
      position: relative;
      width: 566px;
      height: 566px;
      border: 3px solid var(--card-border);
      border-radius: 0;
      overflow: hidden;
      box-shadow: var(--shadow-lg);
      user-select: none;
      background: #141414;
    }
    #board {
      width: 560px;
      height: 560px;
      display: grid;
      grid-template-columns: repeat(8, 70px);
      grid-template-rows: repeat(8, 70px);
      position: relative;
    }
    .square {
      width: 70px;
      height: 70px;
      position: relative;
      display: flex;
      justify-content: center;
      align-items: center;
      cursor: pointer;
      user-select: none;
      touch-action: none;
      box-sizing: border-box;
    }
    .square.light { background-color: var(--sq-light); }
    .square.dark { background-color: var(--sq-dark); }
    .square.highlight { background-color: var(--sq-highlight) !important; }
    .square.selected { background-color: var(--sq-selected) !important; }
    .square.check { background-color: var(--sq-check) !important; }
    .square.annotated { background-color: var(--sq-annotated) !important; }
    .square.dragging-origin .piece { opacity: 0.25; }
    .square.drag-hover { background-color: rgba(56, 189, 248, 0.45) !important; }

    .coord { position: absolute; font-size: 10px; font-weight: 700; pointer-events: none; }
    .coord-rank { top: 4px; left: 4px; }
    .coord-file { bottom: 2px; right: 4px; }
    .square.light .coord { color: var(--sq-dark); }
    .square.dark .coord { color: var(--sq-light); }

    .piece {
      position: absolute;
      top: 50%;
      left: 50%;
      transform: translate(-50%, -50%);
      width: 88%;
      height: 88%;
      object-fit: contain;
      pointer-events: none;
      z-index: 2;
      user-select: none;
      -webkit-user-drag: none;
      transition: opacity 0.12s ease;
    }
    .dot-dest {
      position: absolute;
      top: 50%;
      left: 50%;
      transform: translate(-50%, -50%);
      width: 20px;
      height: 20px;
      min-width: 20px;
      min-height: 20px;
      aspect-ratio: 1 / 1;
      background: rgba(20, 20, 20, 0.42);
      border-radius: 50%;
      pointer-events: none;
      z-index: 4;
      box-sizing: border-box;
      flex-shrink: 0;
    }
    .ring-capture {
      position: absolute;
      top: 50%;
      left: 50%;
      transform: translate(-50%, -50%);
      width: 56px;
      height: 56px;
      min-width: 56px;
      min-height: 56px;
      max-width: 56px;
      max-height: 56px;
      aspect-ratio: 1 / 1;
      box-sizing: border-box;
      border: 5px solid rgba(217, 56, 30, 0.9);
      border-radius: 50%;
      pointer-events: none;
      z-index: 4;
      flex-shrink: 0;
    }
    .drag-ghost {
      position: fixed;
      top: 0;
      left: 0;
      width: 62px;
      height: 62px;
      object-fit: contain;
      pointer-events: none;
      z-index: 10000;
      transform: translate(-50%, -50%);
      cursor: grabbing;
      display: none;
      filter: drop-shadow(3px 5px 0 rgba(20, 20, 20, 0.35));
      user-select: none;
      -webkit-user-drag: none;
    }

    /* Vector SVG Suggestion Arrow Overlay */
    #arrowOverlay {
      position: absolute;
      top: 0;
      left: 0;
      width: 100%;
      height: 100%;
      pointer-events: none;
      z-index: 5;
    }

    /* Promotion Modal */
    #promoModal { position: absolute; inset: 0; background: rgba(20, 20, 20, 0.65); display: none; justify-content: center; align-items: center; z-index: 30; border-radius: 0; }
    .promo-card { background: var(--card-bg); border: 3px solid var(--card-border); padding: 16px; border-radius: 0; text-align: center; box-shadow: var(--shadow-md); color: var(--text); }
    .promo-pieces { display: flex; gap: 12px; margin-top: 12px; }
    .promo-btn { width: 64px; height: 64px; background: var(--bg-surface); border: 2px solid var(--card-border); border-radius: 0; cursor: pointer; padding: 6px; box-shadow: var(--shadow-sm); }
    .promo-btn:hover { background: var(--bau-yellow); }

    /* History Navigation & Status */
    .nav-bar {
      background: var(--card-bg);
      border: 2px solid var(--card-border);
      padding: 6px 10px;
      border-radius: 0;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      box-shadow: var(--shadow-sm);
    }
    .nav-btn-group { display: flex; gap: 4px; }
    .nav-btn {
      background: var(--bg-surface);
      color: var(--text);
      border: 2px solid var(--card-border);
      padding: 4px 10px;
      border-radius: 0;
      font-size: 0.82rem;
      font-weight: 800;
      cursor: pointer;
      box-shadow: none;
    }
    .nav-btn:hover { background: var(--bau-yellow); }
    .nav-info { font-size: 0.76rem; font-weight: 900; color: var(--bau-blue); text-transform: uppercase; letter-spacing: 0.04em; }
    .nav-actions { display: flex; gap: 6px; }

    .status-strip {
      background: var(--card-bg);
      border: 2px solid var(--card-border);
      padding: 7px 12px;
      border-radius: 0;
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 0.8rem;
      font-weight: 700;
      color: var(--text);
      gap: 10px;
      box-shadow: var(--shadow-sm);
    }
    .pulse-dot { display: inline-block; width: 10px; height: 10px; background: var(--bau-green); border: 1.5px solid var(--card-border); border-radius: 50%; margin-right: 7px; }
    .pulse-dot.thinking { background: var(--bau-yellow); animation: pulse 1s infinite; }
    .pulse-dot.paused { background: #9B988F; }
    @keyframes pulse { 0% { transform: scale(0.95); opacity: 0.7; } 50% { transform: scale(1.2); opacity: 1; } 100% { transform: scale(0.95); opacity: 0.7; } }
    .status-right { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    .toggle-label { font-size: 0.74rem; color: var(--text); font-weight: 700; display: flex; align-items: center; gap: 5px; cursor: pointer; user-select: none; }
    .toggle-label input[type=checkbox] { accent-color: var(--bau-blue); width: 14px; height: 14px; }

    /* Right Sidebar */
    .sidebar { width: 465px; display: flex; flex-direction: column; gap: 12px; }
    .card {
      background: var(--card-bg);
      border: 2px solid var(--card-border);
      border-radius: 0;
      padding: 12px 14px;
      box-shadow: var(--shadow-md);
    }
    .card-title {
      font-size: 0.74rem;
      text-transform: uppercase;
      font-weight: 900;
      color: var(--text);
      margin-bottom: 8px;
      padding-bottom: 5px;
      border-bottom: 2px solid var(--card-border);
      letter-spacing: 0.08em;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }

    /* Buttons */
    .btn-row { display: flex; gap: 6px; flex-wrap: wrap; }
    button {
      background: var(--bg-surface);
      color: var(--text);
      border: 2px solid var(--card-border);
      padding: 6px 10px;
      border-radius: 0;
      font-weight: 800;
      font-size: 0.76rem;
      letter-spacing: 0.02em;
      cursor: pointer;
      transition: transform 0.1s, box-shadow 0.1s, background-color 0.15s;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      box-shadow: var(--shadow-sm);
    }
    button:hover { background: var(--hover-bg); transform: translate(-1px, -1px); box-shadow: 3px 3px 0 var(--card-border); }
    button:active { transform: translate(1px, 1px); box-shadow: 1px 1px 0 var(--card-border); }
    button.primary { background: var(--bau-blue); color: #FFFDF9; }
    button.primary:hover { background: var(--accent-hover); }
    button.success { background: var(--bau-red); color: #FFFDF9; }
    button.success:hover { background: var(--bau-red-hover); }
    button.warning { background: var(--bau-yellow); color: #141414; }
    button.warning:hover { background: #D9A200; }

    /* Mahix Engine Analysis HUD */
    .hud-card {
      background: var(--card-bg);
      border: 2px solid var(--card-border);
      border-radius: 0;
      padding: 12px 14px;
      display: flex;
      flex-direction: column;
      gap: 9px;
      box-shadow: var(--shadow-md);
    }
    .engine-panel {
      background: var(--bg-surface);
      border: 2px solid var(--card-border);
      border-radius: 0;
      padding: 8px 10px;
      display: flex;
      flex-direction: column;
      gap: 6px;
    }
    .engine-panel.mahix-panel { border-left: 6px solid var(--bau-red); }
    .engine-panel.disabled-panel { opacity: 0.55; }

    .hud-header { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
    .engine-title-wrap { display: flex; align-items: center; gap: 7px; font-size: 0.8rem; font-weight: 900; color: var(--text); text-transform: uppercase; letter-spacing: 0.04em; }
    .engine-dot { width: 8px; height: 8px; border-radius: 50%; background: #9B988F; border: 1.5px solid #141414; display: inline-block; }
    .engine-dot.active-mhx { background: var(--bau-red); }
    .engine-dot.busy { animation: pulse 0.9s infinite; }

    .engine-badge {
      background: var(--bau-red);
      border: 1.5px solid var(--card-border);
      color: #FFFDF9;
      font-size: 0.67rem;
      font-weight: 800;
      padding: 2px 7px;
      border-radius: 0;
      white-space: nowrap;
      text-transform: uppercase;
      letter-spacing: 0.03em;
    }

    .hud-main {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }
    .hud-score-col { display: flex; align-items: center; gap: 8px; }
    .hud-eval {
      font-size: 1.35rem;
      font-weight: 900;
      color: var(--text);
      font-variant-numeric: tabular-nums;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      line-height: 1;
      min-width: 62px;
    }
    .hud-winprob {
      font-size: 0.7rem;
      font-weight: 800;
      color: #FFFDF9;
      background: #141414;
      padding: 2px 6px;
      border-radius: 0;
      font-variant-numeric: tabular-nums;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }
    .hud-metrics { display: flex; gap: 5px; font-size: 0.69rem; font-weight: 800; flex-wrap: wrap; justify-content: flex-end; }
    .hud-metric-pill {
      background: var(--card-bg);
      border: 1.5px solid var(--card-border);
      padding: 2px 6px;
      border-radius: 0;
      color: var(--text);
      font-variant-numeric: tabular-nums;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }
    .hud-line {
      display: flex;
      align-items: flex-start;
      gap: 7px;
      font-size: 0.79rem;
      min-height: 24px;
    }
    .hud-line-best {
      color: #FFFDF9;
      font-weight: 800;
      white-space: nowrap;
      background: var(--bau-red);
      border: 1.5px solid var(--card-border);
      padding: 1px 6px;
      border-radius: 0;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 0.79rem;
      cursor: pointer;
    }
    .hud-line-best:hover { background: var(--bau-red-hover); }
    .hud-line-pv {
      color: var(--text-dim);
      word-break: break-word;
      line-height: 1.35;
      flex: 1;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 0.76rem;
    }

    /* Move History Table */
    .history-box { height: 120px; overflow-y: auto; background: var(--bg-surface); border: 2px solid var(--card-border); border-radius: 0; padding: 2px; font-size: 0.8rem; }
    table { width: 100%; border-collapse: collapse; }
    th { text-align: left; padding: 4px 8px; color: var(--text); font-size: 0.7rem; font-weight: 900; text-transform: uppercase; letter-spacing: 0.06em; background: var(--card-bg); border-bottom: 2px solid var(--card-border); }
    td { padding: 3px 8px; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
    .history-ply { cursor: pointer; border-radius: 0; padding: 2px 5px; display: inline-flex; align-items: center; justify-content: space-between; gap: 4px; width: 96%; font-weight: 700; }
    .history-ply:hover { background: var(--bau-yellow); color: #141414; }
    .active-ply { background: var(--bau-blue) !important; color: #FFFDF9 !important; font-weight: 900; }
    .ply-badge {
      font-size: 0.66rem;
      font-weight: 900;
      padding: 0 4px;
      border-radius: 0;
      line-height: 1.35;
      background: #141414;
      border: 1px solid #141414;
    }
    .move-quality-badge {
      position: absolute;
      top: 2px;
      right: 2px;
      width: 26px;
      height: 26px;
      border-radius: 50%;
      font-size: 0.78rem;
      font-weight: 900;
      letter-spacing: -0.04em;
      line-height: 1;
      color: #FFFDF9;
      display: flex;
      align-items: center;
      justify-content: center;
      z-index: 6;
      pointer-events: none;
      box-shadow: 0 2px 5px rgba(0, 0, 0, 0.38);
      border: 2px solid #FFFDF9;
    }
    tr:nth-child(even) { background: rgba(20, 20, 20, 0.035); }

    /* Coach & Game Review Card */
    .coach-card {
      border: 2px solid var(--card-border);
      border-top: 6px solid var(--bau-yellow);
      display: flex;
      flex-direction: column;
      gap: 9px;
    }
    .coach-status-row {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 6px;
      background: var(--bg-surface);
      border: 2px solid var(--card-border);
      border-radius: 0;
      padding: 6px 8px;
      font-size: 0.75rem;
      font-weight: 700;
    }
    .coach-dot { width: 9px; height: 9px; border-radius: 50%; border: 1.5px solid #141414; display: inline-block; background: #9B988F; }
    .coach-dot.ok { background: var(--bau-green); }
    .coach-dot.warn { background: var(--bau-yellow); }
    .coach-dot.off { background: #9B988F; }
    .coach-grid { display: grid; grid-template-columns: 76px 1fr; gap: 6px; align-items: center; font-size: 0.75rem; font-weight: 700; }
    .coach-grid input[type=text], .coach-grid select {
      width: 100%;
      background: var(--card-bg);
      color: var(--text);
      border: 2px solid var(--card-border);
      padding: 4px 7px;
      border-radius: 0;
      font-size: 0.75rem;
      font-weight: 700;
      outline: none;
    }
    .coach-progress-wrap { background: var(--bg-surface); border: 2px solid var(--card-border); border-radius: 0; height: 10px; overflow: hidden; }
    .coach-progress-bar { height: 100%; width: 0%; background: repeating-linear-gradient(90deg, var(--bau-blue) 0 18px, var(--bau-yellow) 18px 36px, var(--bau-red) 36px 54px); transition: width 0.2s ease; }
    .acc-row { display: flex; gap: 8px; }
    .acc-pill {
      flex: 1;
      background: var(--bg-surface);
      border: 2px solid var(--card-border);
      border-radius: 0;
      padding: 5px 8px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 0.75rem;
      font-weight: 800;
    }
    .eval-graph-box {
      background: var(--card-bg);
      border: 2px solid var(--card-border);
      border-radius: 0;
      padding: 0;
      position: relative;
      overflow: hidden;
      cursor: pointer;
      user-select: none;
    }
    .eval-graph-hover-label {
      position: absolute;
      top: 3px;
      right: 6px;
      font-size: 0.65rem;
      font-weight: 800;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      color: var(--text);
      background: var(--card-bg);
      border: 1px solid var(--card-border);
      padding: 0 4px;
      pointer-events: none;
      display: none;
    }
    .critical-list { display: flex; flex-direction: column; gap: 4px; max-height: 98px; overflow-y: auto; }
    .critical-item {
      display: flex;
      justify-content: space-between;
      align-items: center;
      background: var(--bg-surface);
      border: 1.5px solid var(--card-border);
      border-radius: 0;
      padding: 4px 7px;
      font-size: 0.74rem;
      font-weight: 700;
      cursor: pointer;
    }
    .critical-item:hover { background: var(--bau-yellow); color: #141414; }
    .coach-output {
      background: var(--card-bg);
      border: 2px solid var(--card-border);
      border-left: 6px solid var(--bau-yellow);
      border-radius: 0;
      padding: 10px 12px;
      font-size: 0.83rem;
      line-height: 1.6;
      color: var(--text);
      white-space: pre-wrap;
      max-height: 240px;
      overflow-y: auto;
    }
    .evidence-chips { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 2px; }
    .ev-chip {
      font-size: 0.69rem;
      font-weight: 700;
      background: var(--bg-surface);
      border: 1.5px solid var(--card-border);
      color: var(--text);
      padding: 2px 7px;
      border-radius: 0;
    }
    .coach-guide { font-size: 0.73rem; color: var(--text-dim); background: var(--bg-surface); border: 1.5px solid var(--card-border); border-radius: 0; padding: 7px 9px; line-height: 1.45; }
    .coach-guide code { color: var(--code-fg); background: var(--code-bg); padding: 1px 5px; border-radius: 0; font-size: 0.7rem; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
    .coach-loader {
      display: flex;
      flex-direction: column;
      gap: 8px;
      padding: 2px 0;
      white-space: normal;
    }
    .coach-loader-top {
      display: flex;
      align-items: center;
      gap: 9px;
      font-size: 0.74rem;
      font-weight: 800;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--text-dim);
    }
    .coach-loader-shapes {
      display: inline-flex;
      align-items: center;
      gap: 5px;
    }
    .bau-shape {
      display: inline-block;
      animation: bauBounce 1.05s infinite ease-in-out;
    }
    .bau-shape.s1 {
      width: 10px;
      height: 10px;
      border-radius: 50%;
      background: var(--bau-red);
      border: 1.5px solid var(--card-border);
      animation-delay: 0s;
    }
    .bau-shape.s2 {
      width: 10px;
      height: 10px;
      background: var(--bau-yellow);
      border: 1.5px solid var(--card-border);
      animation-delay: 0.16s;
    }
    .bau-shape.s3 {
      width: 0;
      height: 0;
      border-left: 6px solid transparent;
      border-right: 6px solid transparent;
      border-bottom: 10px solid var(--bau-blue);
      animation-delay: 0.32s;
    }
    .coach-skel-lines {
      display: flex;
      flex-direction: column;
      gap: 6px;
    }
    .coach-skel-line {
      height: 8px;
      background: linear-gradient(90deg, var(--bg-surface) 25%, var(--hover-bg) 50%, var(--bg-surface) 75%);
      background-size: 200% 100%;
      animation: bauSkel 1.25s infinite linear;
    }
    @keyframes bauBounce {
      0%, 80%, 100% { transform: translateY(0); opacity: 0.55; }
      40% { transform: translateY(-4px); opacity: 1; }
    }
    @keyframes bauSkel {
      0% { background-position: 200% 0; }
      100% { background-position: -200% 0; }
    }
    .coach-cursor {
      display: inline-block;
      width: 7px;
      height: 0.95em;
      background: var(--bau-red);
      vertical-align: -0.12em;
      margin-left: 2px;
      animation: bauBlink 0.8s steps(2, start) infinite;
    }
    @keyframes bauBlink {
      0%, 100% { opacity: 1; }
      50% { opacity: 0; }
    }

    /* Import FEN / PGN Modal */
    .modal-backdrop {
      position: fixed;
      inset: 0;
      background: rgba(20, 20, 20, 0.62);
      display: none;
      justify-content: center;
      align-items: center;
      z-index: 9500;
      padding: 16px;
    }
    .modal-card {
      width: 560px;
      max-width: 100%;
      background: var(--card-bg);
      border: 3px solid var(--card-border);
      border-radius: 0;
      padding: 16px;
      box-shadow: var(--shadow-lg);
      display: flex;
      flex-direction: column;
      gap: 10px;
    }
    .modal-tabs { display: flex; gap: 6px; border-bottom: 2px solid var(--card-border); padding-bottom: 8px; }
    .modal-tab { background: var(--bg-surface); color: var(--text); border: 2px solid var(--card-border); padding: 5px 12px; border-radius: 0; font-size: 0.76rem; font-weight: 800; text-transform: uppercase; cursor: pointer; box-shadow: none; }
    .modal-tab.active { background: var(--bau-blue); color: #FFFDF9; }
    .modal-textarea {
      width: 100%;
      min-height: 150px;
      background: var(--bg-surface);
      color: var(--text);
      border: 2px solid var(--card-border);
      border-radius: 0;
      padding: 8px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 0.78rem;
      resize: vertical;
      outline: none;
    }
    .modal-input {
      width: 100%;
      background: var(--bg-surface);
      color: var(--text);
      border: 2px solid var(--card-border);
      border-radius: 0;
      padding: 7px 9px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 0.78rem;
      outline: none;
    }

    /* Settings Form */
    .settings-grid { display: grid; grid-template-columns: 92px 1fr; gap: 7px; align-items: center; font-size: 0.77rem; font-weight: 700; }
    select, input[type=range] { width: 100%; background: var(--bg-surface); color: var(--text); border: 2px solid var(--card-border); padding: 5px 8px; border-radius: 0; outline: none; font-size: 0.77rem; font-weight: 700; }
    input[type=range] { padding: 0; border: none; accent-color: var(--bau-red); background: transparent; }
    .slider-container { display: flex; align-items: center; gap: 8px; }
    .settings-checks { display: flex; gap: 14px; align-items: center; margin-top: 8px; padding-top: 8px; border-top: 2px solid var(--card-border); }

    /* Toast */
    #toastBanner {
      position: fixed;
      bottom: 20px;
      right: 20px;
      background: #141414;
      border: 2px solid var(--bau-yellow);
      color: #FFFDF9;
      padding: 8px 14px;
      border-radius: 0;
      font-size: 0.8rem;
      font-weight: 800;
      letter-spacing: 0.03em;
      box-shadow: 4px 4px 0 var(--bau-red);
      display: none;
      z-index: 9999;
    }

    @media (max-width: 1120px) {
      main { flex-direction: column; align-items: center; }
      .sidebar { width: 646px; max-width: 100%; }
    }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <!-- Bauhaus Mahix Chess Emblem -->
      <svg class="brand-mark" viewBox="0 0 38 38" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
        <rect width="38" height="38" fill="#FFFDF9"/>
        <rect x="2" y="2" width="16" height="16" fill="#D9381E"/>
        <circle cx="27.5" cy="10" r="7.5" fill="#F0B400"/>
        <polygon points="2,36 18,20 18,36" fill="#1B4FA0"/>
        <path d="M21 20 H36 V36 H27 V27 H21 Z" fill="#141414"/>
      </svg>
      <div class="brand-title-col">
        <h1>Mahix Chess Arena</h1>
        <span class="brand-tag" id="headerModelBadge">Mahix 2.4 / Latest NNUE</span>
      </div>
    </div>
    <div class="header-modes">
      <button id="pillAnalysis" class="mode-pill active-analysis" onclick="switchMode('analysis')">
        <svg class="bau-icon" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="2"><circle cx="7" cy="7" r="4.5"/><line x1="10.5" y1="10.5" x2="14.5" y2="14.5"/></svg>
        <span>Analysis Board</span>
      </button>
      <button id="pillPlay" class="mode-pill" onclick="switchMode('human_vs_engine')">
        <svg class="bau-icon" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="2"><polygon points="8,1 14,8 8,15 2,8"/></svg>
        <span>Play vs Mahix</span>
      </button>
      <button id="pillCoach" class="mode-pill" onclick="toggleCoachPanel()" title="Toggle Optional Local-LLM Coach &amp; Game Review">
        <svg class="bau-icon" viewBox="0 0 16 16" xmlns="http://www.w3.org/2000/svg"><circle cx="4.5" cy="4.5" r="3" fill="#D9381E"/><rect x="9" y="2" width="5" height="5" fill="#1B4FA0"/><polygon points="2,14 8,8 14,14" fill="#141414"/></svg>
        <span>Coach</span>
      </button>
      <button id="btnThemeToggle" class="mode-pill" onclick="toggleTheme()" title="Switch Light / Dark Bauhaus Theme">
        <svg class="bau-icon" viewBox="0 0 16 16" xmlns="http://www.w3.org/2000/svg"><circle cx="8" cy="8" r="6" fill="none" stroke="currentColor" stroke-width="2"/><path d="M8,2 A6,6 0 0,1 8,14 Z" fill="currentColor"/></svg>
        <span id="themeToggleText">Dark</span>
      </button>
    </div>
  </header>

  <main>
    <div class="arena">
      <!-- Mahix Eval Bar -->
      <div class="dual-eval-col">
        <div class="dual-eval-row dual-eval-headers">
          <div class="eval-col-label eval-label-mhx" title="Mahix 2.4 Evaluation">MHX</div>
        </div>

        <div class="dual-eval-row">
          <!-- Mahix 2.4 Eval Bar -->
          <div class="eval-container mhx-bar" id="evalContainer" title="Mahix 2.4 Evaluation">
            <div class="eval-midline"></div>
            <div class="eval-score-text eval-text-top" id="evalScoreTop"></div>
            <div class="eval-fill-black" id="evalBlack"></div>
            <div class="eval-fill-white" id="evalWhite"></div>
            <div class="eval-score-text eval-text-bottom" id="evalScoreBottom">+0.0</div>
          </div>
        </div>

        <div class="dual-eval-row dual-eval-footers">
          <div class="eval-bar-readout" id="mhxBarReadout">d0</div>
        </div>
      </div>

      <!-- Chessboard + Player Plates + Nav -->
      <div class="board-wrapper">
        <div class="player-plate" id="topPlayerBar">
          <div class="player-name">
            <span class="player-color-swatch swatch-black" id="topSwatch"></span>
            <span id="topPlayerName">Black</span>
          </div>
          <div class="player-captured" id="topCaptured"></div>
        </div>

        <div id="boardContainer">
          <div id="board">
            <div id="promoModal">
              <div class="promo-card">
                <div style="font-weight:700;">Select Promotion:</div>
                <div class="promo-pieces" id="promoButtons"></div>
              </div>
            </div>
          </div>
          <svg id="arrowOverlay" viewBox="0 0 560 560" width="560" height="560">
            <defs>
              <marker id="arrow-best" markerWidth="6" markerHeight="6" refX="4" refY="3" orient="auto" markerUnits="strokeWidth">
                <path d="M0,0 L0,6 L6,3 z" fill="#D9381E" />
              </marker>
              <marker id="arrow-user" markerWidth="6" markerHeight="6" refX="4" refY="3" orient="auto" markerUnits="strokeWidth">
                <path d="M0,0 L0,6 L6,3 z" fill="#E09F00" />
              </marker>
              <marker id="arrow-coach-best" markerWidth="6" markerHeight="6" refX="4" refY="3" orient="auto" markerUnits="strokeWidth">
                <path d="M0,0 L0,6 L6,3 z" fill="#141414" />
              </marker>
              <marker id="arrow-coach-threat" markerWidth="6" markerHeight="6" refX="4" refY="3" orient="auto" markerUnits="strokeWidth">
                <path d="M0,0 L0,6 L6,3 z" fill="#D9381E" />
              </marker>
            </defs>
            <g id="userArrowsGroup"></g>
            <g id="engineArrowsGroup"></g>
            <g id="coachArrowsGroup"></g>
          </svg>
          <img id="dragGhost" class="drag-ghost" alt="drag-piece" src="" />
        </div>

        <div class="player-plate active-turn" id="bottomPlayerBar">
          <div class="player-name">
            <span class="player-color-swatch swatch-white" id="bottomSwatch"></span>
            <span id="bottomPlayerName">White</span>
          </div>
          <div class="player-captured" id="bottomCaptured"></div>
        </div>

        <!-- History Navigation Bar -->
        <div class="nav-bar">
          <div class="nav-btn-group">
            <button class="nav-btn" onclick="navMove('first')" title="Start of Game (Up / Home)">|&lt;</button>
            <button class="nav-btn" onclick="navMove('prev')" title="Previous Move (Left Arrow)">&lt;</button>
            <button class="nav-btn" onclick="navMove('next')" title="Next Move (Right Arrow)">&gt;</button>
            <button class="nav-btn" onclick="navMove('latest')" title="Latest Move (Down / End)">&gt;|</button>
          </div>
          <div class="nav-info" id="navPlyText">Live Position</div>
          <div class="nav-actions">
            <button class="success" id="btnPlayBest" onclick="applyBestMove('mahix')" title="Play Mahix best move (Space)">
              <svg class="bau-icon" viewBox="0 0 16 16" fill="currentColor"><polygon points="3,2 14,8 3,14"/></svg>
              <span>Play Best</span>
            </button>
            <button id="btnPauseResume" onclick="toggleAnalysisPause()">Pause</button>
          </div>
        </div>

        <!-- Status & Arrow Toggle Strip -->
        <div class="status-strip">
          <div><span class="pulse-dot" id="pulseDot"></span><span id="statusText">Initializing Mahix...</span></div>
          <div class="status-right">
            <label class="toggle-label" id="mahixArrowToggleLabel"><input type="checkbox" id="showArrowsCheck" checked onchange="renderArrows()"> Mahix Arrow</label>
            <button id="soundToggleBtn" onclick="toggleSound()">Sound: ON</button>
          </div>
        </div>
      </div>
    </div>

    <!-- Right Sidebar -->
    <div class="sidebar">
      <!-- 1. Opt-In Coach & Move Explainer Card (Top for Immediate Visibility) -->
      <div class="card coach-card" id="coachCard" style="display:none;">
        <div class="card-title">
          <span style="display:inline-flex; align-items:center; gap:7px;">
            <svg class="bau-logo-sm" viewBox="0 0 18 18" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
              <rect x="1" y="1" width="16" height="16" fill="#FFFDF9" stroke="#141414" stroke-width="1.5"/>
              <circle cx="6" cy="6" r="3" fill="#D9381E"/>
              <rect x="10" y="3" width="5" height="5" fill="#1B4FA0"/>
              <polygon points="3,15 9,9 15,15" fill="#F0B400" stroke="#141414" stroke-width="1"/>
            </svg>
            <span>Mahix Coach &amp; Game Review</span>
          </span>
          <button onclick="toggleCoachPanel(false)" style="padding:2px 7px; font-size:0.68rem;">Hide</button>
        </div>

        <div class="coach-status-row">
          <div style="display:flex; align-items:center; gap:6px;">
            <span class="coach-dot off" id="coachLlmDot"></span>
            <span id="coachLlmStatusText">Offline Engine Facts</span>
          </div>
          <div style="display:flex; gap:5px; flex-wrap:wrap;">
            <button onclick="browseCoachLlmFolder()" style="padding:3px 7px; font-size:0.7rem;" title="Select your LLM folder (llama-server + .gguf)">Browse LLM</button>
            <button id="btnStopManagedLlm" onclick="stopCoachManagedLlm()" style="display:none; padding:3px 7px; font-size:0.7rem;" title="Stop managed background LLM server">Stop LLM</button>
            <button onclick="testCoachLlm()" style="padding:3px 7px; font-size:0.7rem;">Test</button>
          </div>
        </div>

        <!-- Coach Explain Controls (Top Section - Defaults to Played Move) -->
        <div class="btn-row">
          <button class="primary" id="btnExplainPlayed" onclick="askCoachExplain('move')" style="flex:1; justify-content:center; font-size:0.74rem; padding:5px 6px;">Played Move</button>
          <button class="success" id="btnExplainBest" onclick="askCoachExplain('position')" style="flex:1; justify-content:center; font-size:0.74rem; padding:5px 6px;">Best Move</button>
          <button id="btnExplainSummary" onclick="askCoachExplain('game')" style="font-size:0.74rem; padding:5px 8px;">Summary</button>
        </div>
        <div style="display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; font-size:0.72rem; color:var(--text-dim); font-weight:700;">
          <div style="display:flex; align-items:center; gap:10px;">
            <label class="toggle-label"><input type="checkbox" id="coachAutoExplainCheck" checked> Auto Played Move</label>
            <label class="toggle-label"><input type="checkbox" id="coachUseLlmCheck" checked> Local LLM</label>
          </div>
          <span id="coachExplainMeta"></span>
        </div>
        <div class="coach-output" id="coachExplainText">Play a move or step forward to automatically explain the played move, or click "Best Move" to analyze this position.</div>
        <div class="evidence-chips" id="coachEvidenceChips"></div>

        <!-- Game Review Controls & Summary -->
        <div style="display:flex; gap:6px; align-items:center;">
          <select id="reviewPresetSelect" style="width:116px; font-size:0.74rem; padding:4px 6px;" onchange="saveCoachConfig(false)">
            <option value="fast">Fast (d11)</option>
            <option value="balanced" selected>Balanced (d14)</option>
            <option value="deep">Deep (d18)</option>
          </select>
          <button class="primary" id="btnStartReview" onclick="startGameReview()" style="flex:1; justify-content:center; padding:5px 8px; font-size:0.75rem;">Review Game</button>
          <button id="btnCancelReview" onclick="cancelGameReview()" style="display:none; padding:5px 8px; font-size:0.75rem;">Cancel</button>
        </div>

        <div id="reviewProgressWrap" style="display:none;">
          <div style="display:flex; justify-content:space-between; font-size:0.7rem; color:var(--text-dim); font-weight:700; margin-bottom:3px;">
            <span id="reviewProgressLabel">Reviewing...</span>
            <span id="reviewProgressPct">0%</span>
          </div>
          <div class="coach-progress-wrap"><div class="coach-progress-bar" id="reviewProgressBar"></div></div>
        </div>

        <div id="reviewSummaryBox" style="display:none; flex-direction:column; gap:6px;">
          <div class="acc-row">
            <div class="acc-pill"><span>WHITE</span><span id="whiteAccText" style="color:var(--text);">—</span></div>
            <div class="acc-pill"><span>BLACK</span><span id="blackAccText" style="color:var(--bau-blue);">—</span></div>
          </div>
          <div class="eval-graph-box" id="evalGraphBox"></div>
          <div class="critical-list" id="criticalMomentsList"></div>
        </div>

        <details id="coachSettingsDetails">
          <summary style="cursor:pointer; font-size:0.74rem; color:var(--text-dim); font-weight:800; text-transform:uppercase; letter-spacing:0.03em;">Local Open-Weight LLM Settings &amp; Setup Guide</summary>
          <div style="margin-top:7px; display:flex; flex-direction:column; gap:6px;">
            <div style="font-size:0.71rem; font-weight:800; text-transform:uppercase; color:var(--text-dim);">One-Click Managed LLM Folder</div>
            <div style="display:flex; gap:5px; align-items:center;">
              <input type="text" id="coachLlmFolderInput" placeholder="C:\\Users\\...\\MahixLLM" style="flex:1; background:var(--bg-surface); color:var(--text); border:2px solid var(--card-border); padding:4px 6px; font-size:0.73rem; font-weight:700;" />
              <button onclick="browseCoachLlmFolder()" style="padding:4px 8px; font-size:0.71rem;">Browse</button>
              <button class="primary" onclick="startCoachLlmFolder()" style="padding:4px 8px; font-size:0.71rem;">Start</button>
            </div>
            <div class="coach-grid">
              <div>GGUF Model:</div>
              <select id="coachGgufSelect" onchange="onCoachGgufChange()">
                <option value="">(Browse or set folder to auto-detect .gguf)</option>
              </select>
            </div>
            <div id="coachRuntimeNote" style="font-size:0.71rem; color:var(--text-dim);">Pick a folder containing <code>llama-server</code> and any <code>.gguf</code> model; Mahix starts and stops it automatically.</div>
            <div class="coach-grid">
              <div>Backend:</div>
              <select id="coachBackendSelect" onchange="onCoachBackendChange()">
                <option value="ollama">Ollama (Local :11434)</option>
                <option value="llamacpp">llama.cpp server (:8081)</option>
                <option value="lmstudio">LM Studio (:1234)</option>
                <option value="custom">Custom OpenAI-Compatible</option>
              </select>
              <div>Endpoint:</div>
              <input type="text" id="coachUrlInput" value="http://127.0.0.1:11434/v1" onchange="saveCoachConfig(true)" />
              <div>Model:</div>
              <input type="text" id="coachModelInput" list="coachModelDatalist" value="qwen3:8b" onchange="saveCoachConfig(true)" />
            </div>
            <datalist id="coachModelDatalist">
              <option value="qwen3:8b"></option>
              <option value="qwen3:4b"></option>
              <option value="phi4-mini"></option>
            </datalist>
            <div class="coach-guide">
              <b>Apache-2.0 / MIT Local Open-Weight Models:</b><br>
              Managed: point to any folder with <code>llama-server</code> + <code>.gguf</code> (auto-starts in background).<br>
              Or external: <code>ollama pull qwen3:8b</code> / <code>llama-server -m model.gguf --port 8081</code>.<br>
              <span>Local LLM servers run externally over localhost HTTP and are never bundled with Mahix.</span>
            </div>
          </div>
        </details>
      </div>

      <!-- 2. Mahix 2.4 Engine Analysis HUD -->
      <div class="card hud-card">
        <div class="engine-panel mahix-panel">
          <div class="hud-header">
            <div class="engine-title-wrap">
              <span class="engine-dot active-mhx" id="mhxDot"></span>
              <svg class="bau-logo-sm" viewBox="0 0 18 18" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
                <rect x="1" y="1" width="16" height="16" fill="#FFFDF9" stroke="#141414" stroke-width="1.5"/>
                <rect x="3" y="3" width="4" height="4" fill="#D9381E"/>
                <rect x="11" y="3" width="4" height="4" fill="#141414"/>
                <rect x="3" y="9" width="12" height="6" fill="#D9381E"/>
              </svg>
              <span>Mahix 2.4</span>
            </div>
            <span class="engine-badge" id="engineBadge">Gen-9 MNN7</span>
          </div>
          <div class="hud-main">
            <div class="hud-score-col">
              <div class="hud-eval" id="telemEval">+0.00</div>
              <div class="hud-winprob" id="telemWinProb">50.0% W</div>
            </div>
            <div class="hud-metrics">
              <span class="hud-metric-pill" id="telemDepth">d0</span>
              <span class="hud-metric-pill" id="telemNps">0 kN/s</span>
            </div>
          </div>
          <div class="hud-line">
            <span class="hud-line-best" id="telemBestMove" title="Click to play Mahix best move" onclick="applyBestMove('mahix')">—</span>
            <span class="hud-line-pv" id="telemPv">—</span>
          </div>
        </div>
      </div>

      <!-- 3. Move History -->
      <div class="card" style="display:flex; flex-direction:column; height: 158px;">
        <div class="card-title">Move History</div>
        <div class="history-box" id="historyBox" style="flex:1;">
          <table>
            <thead><tr><th style="width:36px;">#</th><th>White</th><th>Black</th></tr></thead>
            <tbody id="historyTbody"></tbody>
          </table>
        </div>
      </div>

      <!-- 4. Actions & Tools -->
      <div class="card">
        <div class="btn-row" style="margin-bottom:6px;">
          <button class="primary" onclick="newGame()">
            <svg class="bau-icon" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="2.2"><line x1="8" y1="2" x2="8" y2="14"/><line x1="2" y1="8" x2="14" y2="8"/></svg>
            <span>New Game</span>
          </button>
          <button onclick="undoMove()">
            <svg class="bau-icon" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="2"><polyline points="7,3 2,8 7,13"/><line x1="2" y1="8" x2="14" y2="8"/></svg>
            <span>Takeback</span>
          </button>
          <button onclick="flipBoard()">
            <svg class="bau-icon" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="2"><polyline points="4,6 4,2 8,2"/><polyline points="12,10 12,14 8,14"/><line x1="4" y1="2" x2="12" y2="14"/></svg>
            <span>Flip Board</span>
          </button>
          <button class="warning" onclick="forceMove()">
            <svg class="bau-icon" viewBox="0 0 16 16" fill="currentColor"><polygon points="9,1 3,9 8,9 7,15 13,7 8,7"/></svg>
            <span>Move Now</span>
          </button>
        </div>
        <div class="btn-row">
          <button onclick="openImportModal('pgn')" style="font-size:0.72rem; padding:4px 8px;">
            <svg class="bau-icon" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="2"><polyline points="4,7 8,11 12,7"/><line x1="8" y1="2" x2="8" y2="11"/><polyline points="2,12 2,14 14,14 14,12"/></svg>
            <span>Import FEN / PGN</span>
          </button>
          <button onclick="copyFen()" style="font-size:0.72rem; padding:4px 8px;">Copy FEN</button>
          <button onclick="promptLoadFen()" style="font-size:0.72rem; padding:4px 8px;">Load FEN</button>
          <button onclick="copyPgn()" style="font-size:0.72rem; padding:4px 8px;">Copy PGN</button>
        </div>
      </div>

      <!-- 5. Engine & Match Settings -->
      <div class="card">
        <div class="card-title">Engine &amp; Match Settings</div>
        <div class="settings-grid">
          <div>Model:</div>
          <select id="evaluatorSelect" onchange="updateSettings()">
            <option value="frontier_nnue" selected>Gen-11 MN11 k=512 (Latest • 2829 Elo SF19)</option>
          </select>

          <div>Mode:</div>
          <select id="modeSelect" onchange="onModeSelectChange()">
            <option value="analysis" selected>Analysis Board (Interactive)</option>
            <option value="human_vs_engine">Human (White) vs Mahix</option>
            <option value="engine_vs_human">Mahix vs Human (Black)</option>
            <option value="human_vs_human">Human vs Human</option>
            <option value="engine_vs_engine">Mahix vs Mahix (Self-Play)</option>
          </select>

          <div>Time / Move:</div>
          <div class="slider-container">
            <input type="range" id="timeSlider" min="0.1" max="5.0" step="0.05" value="0.5" onchange="updateSettings()" oninput="timeVal.innerText = parseFloat(this.value).toFixed(2) + 's'">
            <span id="timeVal" style="width:44px; font-weight:700;">0.50s</span>
          </div>

          <div>Max Depth:</div>
          <div class="slider-container">
            <input type="range" id="depthSlider" min="1" max="32" step="1" value="32" onchange="updateSettings()" oninput="depthVal.innerText = this.value">
            <span id="depthVal" style="width:44px; font-weight:700;">32</span>
          </div>
        </div>
        <div class="settings-checks">
          <label class="toggle-label"><input type="checkbox" id="useBookCheck" checked onchange="updateSettings()"> Opening Book</label>
          <label class="toggle-label"><input type="checkbox" id="infiniteAnalysisCheck" onchange="updateSettings()"> Infinite Analysis</label>
        </div>
      </div>
    </div>
  </main>

  <div id="toastBanner"></div>

  <!-- Import FEN / PGN Modal -->
  <div class="modal-backdrop" id="importModal" onclick="if(event.target===this) closeImportModal()">
    <div class="modal-card">
      <div style="display:flex; justify-content:space-between; align-items:center; border-bottom:2px solid var(--card-border); padding-bottom:8px;">
        <div style="font-weight:900; font-size:0.9rem; text-transform:uppercase; letter-spacing:0.05em;">Import Position or Game (FEN / PGN)</div>
        <button onclick="closeImportModal()" style="padding:3px 8px; font-size:0.74rem;">X</button>
      </div>
      <div class="modal-tabs">
        <button class="modal-tab active" id="tabBtnPgn" onclick="switchImportTab('pgn')">PGN Game</button>
        <button class="modal-tab" id="tabBtnFen" onclick="switchImportTab('fen')">FEN Position</button>
      </div>
      <div id="tabBodyPgn" style="display:flex; flex-direction:column; gap:8px;">
        <div style="display:flex; justify-content:space-between; align-items:center; font-size:0.74rem; color:var(--text-dim); font-weight:700;">
          <span>Paste PGN text or choose a .pgn file:</span>
          <input type="file" id="pgnFileInput" accept=".pgn,.txt" style="font-size:0.72rem; color:var(--text);" onchange="handlePgnFileUpload(event)" />
        </div>
        <textarea class="modal-textarea" id="pgnImportTextarea" placeholder="[Event &quot;Sample&quot;]&#10;1. e4 e5 2. Nf3 Nc6 3. Bb5 a6"></textarea>
        <label class="toggle-label"><input type="checkbox" id="autoReviewAfterImport"> Automatically open Coach &amp; run Game Review after import</label>
        <div id="importPgnError" style="color:#B91C1C; font-weight:800; font-size:0.75rem; display:none;"></div>
        <div style="display:flex; justify-content:flex-end; gap:8px;">
          <button onclick="closeImportModal()">Cancel</button>
          <button class="primary" onclick="submitImportPgn()">Import PGN</button>
        </div>
      </div>
      <div id="tabBodyFen" style="display:none; flex-direction:column; gap:8px;">
        <div style="font-size:0.74rem; color:var(--text-dim); font-weight:700;">Paste a FEN string:</div>
        <input type="text" class="modal-input" id="fenImportInput" />
        <div id="importFenError" style="color:#B91C1C; font-weight:800; font-size:0.75rem; display:none;"></div>
        <div style="display:flex; justify-content:flex-end; gap:8px;">
          <button onclick="closeImportModal()">Cancel</button>
          <button class="primary" onclick="submitImportFen()">Load FEN</button>
        </div>
      </div>
    </div>
  </div>

  <script>
    const MAHIX_CSRF = "__MAHIX_CSRF_TOKEN__";
    (function hardenApiFetch() {
      const rawFetch = window.fetch.bind(window);
      window.fetch = function(input, init) {
        init = init ? Object.assign({}, init) : {};
        const method = String(init.method || "GET").toUpperCase();
        let url = "";
        if (typeof input === "string") url = input;
        else if (input && typeof input.url === "string") url = input.url;
        if (method !== "GET" && method !== "HEAD" && String(url).startsWith("/api/")) {
          const headers = new Headers(init.headers || {});
          if (!headers.has("X-Mahix-CSRF")) headers.set("X-Mahix-CSRF", MAHIX_CSRF);
          if (!headers.has("Content-Type") && method === "POST") {
            headers.set("Content-Type", "application/json");
          }
          if (init.body === undefined && method === "POST") init.body = "{}";
          init.headers = headers;
        }
        return rawFetch(input, init);
      };
    })();

    let isFlipped = false;
    let selectedSquare = null;
    let legalMoves = [];
    let currentFen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    let isSearching = false;
    let isAnalyzing = true;
    let currentMode = "analysis";
    let soundEnabled = true;
    let pendingPromo = null;
    let lastTelemetry = null;
    let presetsLoadedKey = "";
    let lastHistoryKey = "";
    let userAnnotations = [];
    let userSquareHighlights = new Set();
    let rightClickStart = null;
    let toastTimer = null;

    function showToast(msg) {
      const el = document.getElementById("toastBanner");
      if (!el) return;
      el.innerText = msg;
      el.style.display = "block";
      if (toastTimer) clearTimeout(toastTimer);
      toastTimer = setTimeout(() => { el.style.display = "none"; }, 2200);
    }

    // Web Audio Synthesizer for Chess Sounds
    const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    function playTone(freq, duration, type="sine", gainVal=0.15) {
      if (!soundEnabled || audioCtx.state === 'suspended') return;
      try {
        const osc = audioCtx.createOscillator();
        const gain = audioCtx.createGain();
        osc.type = type;
        osc.frequency.setValueAtTime(freq, audioCtx.currentTime);
        gain.gain.setValueAtTime(gainVal, audioCtx.currentTime);
        gain.gain.exponentialRampToValueAtTime(0.0001, audioCtx.currentTime + duration);
        osc.connect(gain);
        gain.connect(audioCtx.destination);
        osc.start();
        osc.stop(audioCtx.currentTime + duration);
      } catch (e) {}
    }
    function soundMove() { playTone(320, 0.08, "triangle", 0.2); }
    function soundCapture() { playTone(480, 0.12, "sawtooth", 0.25); }
    function soundCheck() { playTone(660, 0.1, "sine", 0.2); setTimeout(() => playTone(880, 0.15, "sine", 0.2), 80); }

    function toggleSound() {
      soundEnabled = !soundEnabled;
      if (audioCtx.state === 'suspended') audioCtx.resume();
      document.getElementById("soundToggleBtn").innerText = soundEnabled ? "Sound: ON" : "Sound: OFF";
    }

    // ----------------- 60 FPS Mahix Eval Bar -----------------
    const evalBars = {
      mahix: {
        currentWhitePct: 50.0,
        targetWhitePct: 50.0,
        evalWhite: 0.0,
        isMate: false,
        mateMoves: 0,
        enabled: true,
        containerId: "evalContainer",
        blackId: "evalBlack",
        topId: "evalScoreTop",
        botId: "evalScoreBottom",
      }
    };

    function computeWinPct(evalW, isMate, mateMoves) {
      if (isMate) {
        if (mateMoves > 0) return 0.99;
        if (mateMoves < 0) return 0.01;
        return evalW >= 0 ? 0.99 : 0.01;
      }
      const cp = evalW * 100.0;
      const pct = 1.0 / (1.0 + Math.exp(-0.00368208 * cp));
      return Math.max(0.03, Math.min(0.97, pct));
    }

    function updateBarTarget(key, evalW, isMate, mateMoves, enabled=true) {
      const b = evalBars[key];
      b.evalWhite = evalW;
      b.isMate = !!isMate;
      b.mateMoves = mateMoves || 0;
      b.enabled = enabled;
      if (!enabled) {
        b.targetWhitePct = 50.0;
        return;
      }
      b.targetWhitePct = computeWinPct(b.evalWhite, b.isMate, b.mateMoves) * 100.0;
    }

    function formatBarText(evalW, isMate, mateMoves) {
      if (isMate) {
        const absM = Math.abs(mateMoves || 0);
        const prefix = (mateMoves > 0 || (mateMoves === 0 && evalW >= 0)) ? "M" : "-M";
        return absM > 0 ? `${prefix}${absM}` : prefix;
      }
      if (Math.abs(evalW) >= 10) {
        return (evalW > 0 ? "+" : "") + evalW.toFixed(0);
      }
      return (evalW > 0 ? "+" : "") + evalW.toFixed(1);
    }

    function evalBarLerpLoop() {
      const b = evalBars.mahix;
      b.currentWhitePct += (b.targetWhitePct - b.currentWhitePct) * 0.16;

      const containerEl = document.getElementById(b.containerId);
      const blackEl = document.getElementById(b.blackId);
      const topEl = document.getElementById(b.topId);
      const botEl = document.getElementById(b.botId);

      if (containerEl) {
        containerEl.classList.toggle("flipped", isFlipped);
        containerEl.classList.toggle("disabled", !b.enabled);
      }
      if (blackEl) {
        const blackHeightPct = Math.max(1.0, Math.min(99.0, 100.0 - b.currentWhitePct));
        blackEl.style.height = `${blackHeightPct.toFixed(2)}%`;
      }
      if (topEl && botEl) {
        if (!b.enabled) {
          topEl.innerText = "OFF";
          botEl.innerText = "";
        } else {
          const label = formatBarText(b.evalWhite, b.isMate, b.mateMoves);
          const whiteLarger = b.currentWhitePct >= 50.0;
          // Normal: White at bottom; Flipped: White at top
          const showAtBottom = isFlipped ? !whiteLarger : whiteLarger;
          if (showAtBottom) {
            topEl.innerText = "";
            botEl.innerText = label;
          } else {
            botEl.innerText = "";
            topEl.innerText = label;
          }
        }
      }
      requestAnimationFrame(evalBarLerpLoop);
    }
    requestAnimationFrame(evalBarLerpLoop);

    // ----------------- Board Initialization -----------------
    const boardEl = document.getElementById("board");
    const boardContainer = document.getElementById("boardContainer");
    const files = ['a','b','c','d','e','f','g','h'];
    const ranks = ['8','7','6','5','4','3','2','1'];

    function initBoard() {
      boardEl.querySelectorAll(".square").forEach(el => el.remove());
      const rList = isFlipped ? [...ranks].reverse() : ranks;
      const fList = isFlipped ? [...files].reverse() : files;

      for (let r = 0; r < 8; r++) {
        for (let f = 0; f < 8; f++) {
          const rank = rList[r];
          const file = fList[f];
          const sqId = file + rank;
          const isLight = (fList.indexOf(file) + rList.indexOf(rank)) % 2 === 0;

          const sq = document.createElement("div");
          sq.className = `square ${isLight ? "light" : "dark"}`;
          sq.dataset.square = sqId;

          if (f === 0) {
            const cr = document.createElement("span");
            cr.className = "coord coord-rank";
            cr.innerText = rank;
            sq.appendChild(cr);
          }
          if (r === 7) {
            const cf = document.createElement("span");
            cf.className = "coord coord-file";
            cf.innerText = file;
            sq.appendChild(cf);
          }
          boardEl.appendChild(sq);
        }
      }
      renderArrows();
    }

    function getSquareUnderCursor(e) {
      const rect = boardContainer.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;
      if (x < 0 || x >= rect.width || y < 0 || y >= rect.height) return null;
      const col = Math.floor((x / rect.width) * 8);
      const row = Math.floor((y / rect.height) * 8);
      if (col < 0 || col > 7 || row < 0 || row > 7) return null;
      const fList = isFlipped ? [...files].reverse() : files;
      const rList = isFlipped ? [...ranks].reverse() : ranks;
      return fList[col] + rList[row];
    }

    // ----------------- Drag and Drop & User Annotations -----------------
    const dragGhost = document.getElementById("dragGhost");
    let dragStartSq = null;
    let dragStartX = 0;
    let dragStartY = 0;
    let isDragging = false;
    let currentHoverSq = null;

    boardContainer.oncontextmenu = (e) => e.preventDefault();
    boardContainer.ondragstart = (e) => e.preventDefault();

    boardContainer.addEventListener("pointerdown", (e) => {
      if (pendingPromo) return;
      if (e.button === 2) {
        const sq = getSquareUnderCursor(e);
        if (sq) rightClickStart = sq;
        return;
      }
      if (e.button !== 0) return;

      if (audioCtx.state === 'suspended') audioCtx.resume();
      clearUserAnnotations();

      const sqId = getSquareUnderCursor(e);
      if (!sqId) return;

      const pieces = parseFen(currentFen);
      const p = pieces[sqId];
      const isWhiteTurn = currentFen.split(" ")[1] === "w";
      const isFriendly = p && (
        (isWhiteTurn && p === p.toUpperCase()) ||
        (!isWhiteTurn && p === p.toLowerCase())
      );

      if (selectedSquare && selectedSquare !== sqId) {
        const uciPrefix = selectedSquare + sqId;
        const candidates = legalMoves.filter(m => m.startsWith(uciPrefix));
        if (candidates.length > 0) {
          if (candidates.some(m => m.length === 5)) {
            showPromoModal(selectedSquare, sqId);
            selectedSquare = null;
            return;
          }
          const fromSq = selectedSquare;
          selectedSquare = null;
          dragStartSq = null;
          sendMove(fromSq, sqId);
          return;
        }
      }

      if (isFriendly) {
        dragStartSq = sqId;
        dragStartX = e.clientX;
        dragStartY = e.clientY;
        isDragging = false;
        selectedSquare = sqId;
        try { boardContainer.setPointerCapture(e.pointerId); } catch (err) {}

        dragGhost.src = `/api/pieces/${p}.svg`;
        renderSelectionHighlights();
      } else {
        selectedSquare = null;
        dragStartSq = null;
        renderSelectionHighlights();
      }
    });

    function renderSelectionHighlights() {
      const pieces = parseFen(currentFen);
      document.querySelectorAll(".square").forEach(sq => {
        const sqId = sq.dataset.square;
        sq.querySelectorAll(".dot-dest, .ring-capture").forEach(el => el.remove());
        if (sqId === selectedSquare) {
          sq.classList.add("selected");
        } else {
          sq.classList.remove("selected");
        }
        if (selectedSquare) {
          const matches = legalMoves.filter(m => m.startsWith(selectedSquare));
          const destMatch = matches.find(m => m.slice(2, 4) === sqId);
          if (destMatch) {
            const pSel = pieces[selectedSquare];
            const isPawn = pSel && pSel.toLowerCase() === 'p';
            const isEnPassant = isPawn && selectedSquare[0] !== sqId[0] && !pieces[sqId];
            const isCap = !!pieces[sqId] || isEnPassant;
            const marker = document.createElement("div");
            marker.className = isCap ? "ring-capture" : "dot-dest";
            sq.appendChild(marker);
          }
        }
      });
    }

    window.addEventListener("pointermove", (e) => {
      if (!dragStartSq) return;

      const dx = e.clientX - dragStartX;
      const dy = e.clientY - dragStartY;
      const dist = Math.hypot(dx, dy);

      if (dist > 4) {
        if (!isDragging) {
          isDragging = true;
          dragGhost.style.display = "block";
          const originEl = boardEl.querySelector(`[data-square="${dragStartSq}"]`);
          if (originEl) originEl.classList.add("dragging-origin");
        }

        dragGhost.style.left = `${e.clientX}px`;
        dragGhost.style.top = `${e.clientY}px`;

        const hoverSq = getSquareUnderCursor(e);
        if (hoverSq !== currentHoverSq) {
          if (currentHoverSq) {
            const prev = boardEl.querySelector(`[data-square="${currentHoverSq}"]`);
            if (prev) prev.classList.remove("drag-hover");
          }
          currentHoverSq = hoverSq;
          if (currentHoverSq && currentHoverSq !== dragStartSq) {
            if (legalMoves.some(m => m.startsWith(dragStartSq + currentHoverSq))) {
              const nextEl = boardEl.querySelector(`[data-square="${currentHoverSq}"]`);
              if (nextEl) nextEl.classList.add("drag-hover");
            }
          }
        }
      }
    });

    window.addEventListener("pointerup", async (e) => {
      try { boardContainer.releasePointerCapture(e.pointerId); } catch (err) {}
      if (e.button === 2) {
        if (rightClickStart) {
          const sqEnd = getSquareUnderCursor(e);
          if (sqEnd) {
            if (sqEnd === rightClickStart) {
              if (userSquareHighlights.has(sqEnd)) userSquareHighlights.delete(sqEnd);
              else userSquareHighlights.add(sqEnd);
            } else {
              const existingIdx = userAnnotations.findIndex(a => a.from === rightClickStart && a.to === sqEnd);
              if (existingIdx >= 0) userAnnotations.splice(existingIdx, 1);
              else userAnnotations.push({ from: rightClickStart, to: sqEnd });
            }
            renderArrows();
            renderSquareHighlights();
          }
          rightClickStart = null;
        }
        return;
      }

      if (e.button !== 0 || !dragStartSq) return;

      dragGhost.style.display = "none";
      if (currentHoverSq) {
        const prev = boardEl.querySelector(`[data-square="${currentHoverSq}"]`);
        if (prev) prev.classList.remove("drag-hover");
        currentHoverSq = null;
      }
      const originEl = boardEl.querySelector(`[data-square="${dragStartSq}"]`);
      if (originEl) originEl.classList.remove("dragging-origin");

      const targetSq = getSquareUnderCursor(e);
      const fromSq = dragStartSq;
      const wasDragging = isDragging;
      isDragging = false;
      dragStartSq = null;

      if (wasDragging) {
        if (targetSq && targetSq !== fromSq) {
          const uciPrefix = fromSq + targetSq;
          const candidates = legalMoves.filter(m => m.startsWith(uciPrefix));
          if (candidates.length > 0) {
            if (candidates.some(m => m.length === 5)) {
              showPromoModal(fromSq, targetSq);
              selectedSquare = null;
              renderSelectionHighlights();
            } else {
              selectedSquare = null;
              renderSelectionHighlights();
              await sendMove(fromSq, targetSq);
            }
          } else {
            selectedSquare = null;
            renderSelectionHighlights();
          }
        } else {
          if (!targetSq || targetSq !== fromSq) {
            selectedSquare = null;
          }
          renderSelectionHighlights();
        }
      }
    });

    window.addEventListener("pointercancel", () => {
      if (dragStartSq) {
        dragGhost.style.display = "none";
        if (currentHoverSq) {
          const prev = boardEl.querySelector(`[data-square="${currentHoverSq}"]`);
          if (prev) prev.classList.remove("drag-hover");
          currentHoverSq = null;
        }
        const originEl = boardEl.querySelector(`[data-square="${dragStartSq}"]`);
        if (originEl) originEl.classList.remove("dragging-origin");
        isDragging = false;
        dragStartSq = null;
        renderSelectionHighlights();
      }
    });

    function renderSquareHighlights() {
      document.querySelectorAll(".square").forEach(sq => {
        const sqId = sq.dataset.square;
        if (userSquareHighlights.has(sqId)) sq.classList.add("annotated");
        else sq.classList.remove("annotated");
      });
    }

    function clearUserAnnotations() {
      userAnnotations = [];
      userSquareHighlights.clear();
      renderSquareHighlights();
      renderArrows();
    }

    // ----------------- Player Plates & Captured Material -----------------
    const PIECE_VALUES = { p: 1, n: 3, b: 3, r: 5, q: 9 };
    const START_COUNTS = { P: 8, N: 2, B: 2, R: 2, Q: 1, p: 8, n: 2, b: 2, r: 2, q: 1 };

    function renderCapturedPiecesHtml(piecesOrder, counts, isBlackPiece) {
      let html = "";
      const cls = isBlackPiece ? "cap-black" : "cap-white";
      for (const p of piecesOrder) {
        const miss = Math.max(0, (START_COUNTS[p] || 0) - (counts[p] || 0));
        if (miss > 0) {
          let imgs = "";
          for (let i = 0; i < miss; i++) {
            imgs += `<img class="cap-piece ${cls}" src="/api/pieces/${p}.svg" alt="${p}" />`;
          }
          html += `<span class="cap-group">${imgs}</span>`;
        }
      }
      return html;
    }

    function renderPlayerPlates(data) {
      const pieces = parseFen(data.fen);
      const counts = {};
      let whiteMat = 0;
      let blackMat = 0;

      for (const sym of Object.values(pieces)) {
        counts[sym] = (counts[sym] || 0) + 1;
        const lower = sym.toLowerCase();
        const val = PIECE_VALUES[lower] || 0;
        if (sym === sym.toUpperCase()) whiteMat += val;
        else blackMat += val;
      }

      // Pieces captured BY White = missing black pieces; BY Black = missing white pieces
      let whiteCapturedHtml = renderCapturedPiecesHtml(["q", "r", "b", "n", "p"], counts, true);
      let blackCapturedHtml = renderCapturedPiecesHtml(["Q", "R", "B", "N", "P"], counts, false);

      const matDiff = whiteMat - blackMat;
      if (matDiff > 0) whiteCapturedHtml += `<span class="mat-adv">+${matDiff}</span>`;
      else if (matDiff < 0) blackCapturedHtml += `<span class="mat-adv">+${Math.abs(matDiff)}</span>`;

      const modelTag = data.model_label || "Gen-9 MNN7";
      let whiteName = "White";
      let blackName = "Black";
      if (data.game_mode === "human_vs_engine") {
        whiteName = "You (White)";
        blackName = `Mahix 2.4 (${modelTag})`;
      } else if (data.game_mode === "engine_vs_human") {
        whiteName = `Mahix 2.4 (${modelTag})`;
        blackName = "You (Black)";
      } else if (data.game_mode === "engine_vs_engine") {
        whiteName = `Mahix 2.4 (${modelTag})`;
        blackName = `Mahix 2.4 (${modelTag})`;
      } else if (data.game_mode === "human_vs_human") {
        whiteName = "Player White";
        blackName = "Player Black";
      }

      const topIsWhite = isFlipped;
      const topName = topIsWhite ? whiteName : blackName;
      const botName = topIsWhite ? blackName : whiteName;
      const topCaps = topIsWhite ? whiteCapturedHtml : blackCapturedHtml;
      const botCaps = topIsWhite ? blackCapturedHtml : whiteCapturedHtml;

      document.getElementById("topPlayerName").innerText = topName;
      document.getElementById("bottomPlayerName").innerText = botName;
      document.getElementById("topCaptured").innerHTML = topCaps;
      document.getElementById("bottomCaptured").innerHTML = botCaps;

      document.getElementById("topSwatch").className = "player-color-swatch " + (topIsWhite ? "swatch-white" : "swatch-black");
      document.getElementById("bottomSwatch").className = "player-color-swatch " + (topIsWhite ? "swatch-black" : "swatch-white");

      const isWhiteTurn = data.turn === "white";
      const topActive = !data.is_game_over && ((topIsWhite && isWhiteTurn) || (!topIsWhite && !isWhiteTurn));
      const botActive = !data.is_game_over && !topActive;
      document.getElementById("topPlayerBar").classList.toggle("active-turn", topActive);
      document.getElementById("bottomPlayerBar").classList.toggle("active-turn", botActive);
    }

    function applyTheme(theme) {
      const t = (theme === "dark") ? "dark" : "light";
      document.documentElement.setAttribute("data-theme", t);
      try { localStorage.setItem("mahix_bauhaus_theme", t); } catch (e) {}
      const lbl = document.getElementById("themeToggleText");
      if (lbl) lbl.innerText = (t === "dark") ? "Light" : "Dark";
    }

    function toggleTheme() {
      const cur = document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
      applyTheme(cur === "dark" ? "light" : "dark");
    }

    (function initTheme() {
      let saved = "light";
      try { saved = localStorage.getItem("mahix_bauhaus_theme") || "light"; } catch (e) {}
      applyTheme(saved);
    })();

    // ----------------- State Polling & Rendering -----------------
    const CLIENT_UI_VERSION = "v12";
    let isFetchingState = false;
    async function fetchState(force=false) {
      if (isFetchingState && !force) return;
      isFetchingState = true;
      const ctrl = new AbortController();
      const timer = setTimeout(() => ctrl.abort(), 1500);
      try {
        const res = await fetch("/api/state", { signal: ctrl.signal, cache: "no-store" });
        const data = await res.json();
        if (data.ui_version && data.ui_version !== CLIENT_UI_VERSION) {
          window.location.reload();
          return;
        }
        renderState(data);
      } catch (e) {
        // Ignore transient poll timeouts
      } finally {
        clearTimeout(timer);
        isFetchingState = false;
      }
    }

    function formatEvalPanel(telem) {
      if (!telem) return { evalText: "+0.00", winProb: 50.0, depthText: "d0", npsText: "0 kN/s", bestUci: "", pvText: "—" };
      const evalW = telem.eval_white !== undefined ? telem.eval_white : 0.0;
      const isMate = !!telem.is_mate;
      const mateMoves = telem.mate_moves || 0;

      let evalText = (evalW > 0 ? "+" : "") + evalW.toFixed(2);
      if (isMate) {
        const absM = Math.abs(mateMoves);
        const signM = (mateMoves > 0 || (mateMoves === 0 && evalW >= 0)) ? "+M" : "-M";
        evalText = absM > 0 ? `${signM}${absM}` : signM;
      }

      let winProb = 50.0;
      if (isMate) {
        winProb = (mateMoves > 0 || (mateMoves === 0 && evalW >= 0)) ? 100.0 : 0.0;
      } else {
        winProb = 100.0 / (1.0 + Math.exp(-0.00368208 * (evalW * 100.0)));
      }

      const depthVal = telem.depth || 0;
      const selVal = telem.seldepth || depthVal;
      const depthText = selVal > depthVal ? `d${depthVal}/${selVal}` : `d${depthVal}`;

      const nps = telem.nps || 0;
      const npsText = nps >= 1000000
        ? `${(nps / 1000000).toFixed(2)} MN/s`
        : `${Math.round(nps / 1000).toLocaleString()} kN/s`;

      const bestUci = telem.best_move_uci || (telem.pv && telem.pv.length > 0 ? telem.pv[0] : "");
      const pvText = telem.pv_san ? telem.pv_san : (telem.pv && telem.pv.length > 0 ? telem.pv.join(" ") : "—");
      return { evalW, isMate, mateMoves, evalText, winProb, depthVal, depthText, npsText, bestUci, pvText };
    }

    function renderState(data) {
      currentFen = data.fen;
      isSearching = !!data.is_searching;
      isAnalyzing = !!data.is_analyzing;
      currentMode = data.game_mode;
      legalMoves = data.legal_moves || [];
      lastTelemetry = data.telemetry || {};

      // Header Model Tag & Mode Sync
      const modelTag = data.model_label || "Gen-9 MNN7";
      const headerTag = document.getElementById("headerModelBadge");
      if (headerTag) {
        headerTag.innerText = `Mahix 2.4 / ${modelTag}`;
      }

      updateModeUI(data.game_mode);
      const modeSel = document.getElementById("modeSelect");
      if (modeSel && modeSel.value !== data.game_mode && document.activeElement !== modeSel) {
        modeSel.value = data.game_mode;
      }

      // Sync Presets Dropdown dynamically
      if (Array.isArray(data.available_presets) && data.available_presets.length > 0) {
        const evalSelect = document.getElementById("evaluatorSelect");
        const newKey = data.available_presets.map(p => `${p.id}:${p.label}`).join("|");
        if (evalSelect && presetsLoadedKey !== newKey) {
          evalSelect.innerHTML = "";
          data.available_presets.forEach(p => {
            const opt = document.createElement("option");
            opt.value = p.id;
            opt.innerText = p.label;
            evalSelect.appendChild(opt);
          });
          presetsLoadedKey = newKey;
        }
        if (evalSelect && data.evaluator && evalSelect.value !== data.evaluator && document.activeElement !== evalSelect) {
          evalSelect.value = data.evaluator;
        }
      }

      const badge = document.getElementById("engineBadge");
      if (badge) badge.innerText = modelTag;

      // Sync Settings Sliders & Checkboxes safely without fighting user input
      const timeSlider = document.getElementById("timeSlider");
      if (timeSlider && data.time_limit !== undefined && document.activeElement !== timeSlider) {
        timeSlider.value = data.time_limit;
        document.getElementById("timeVal").innerText = parseFloat(data.time_limit).toFixed(2) + "s";
      }
      const depthSlider = document.getElementById("depthSlider");
      if (depthSlider && data.max_depth !== undefined && document.activeElement !== depthSlider) {
        depthSlider.value = data.max_depth;
        document.getElementById("depthVal").innerText = data.max_depth;
      }
      const bookChk = document.getElementById("useBookCheck");
      if (bookChk && data.use_book !== undefined) bookChk.checked = !!data.use_book;
      const infChk = document.getElementById("infiniteAnalysisCheck");
      if (infChk && data.infinite_analysis !== undefined) infChk.checked = !!data.infinite_analysis;

      // Status & Thinking Dots
      const pulseDot = document.getElementById("pulseDot");
      const statusText = document.getElementById("statusText");
      if (isSearching) {
        pulseDot.className = "pulse-dot thinking";
        statusText.innerText = currentMode === "analysis" ? "Analyzing with Mahix..." : "Mahix is thinking...";
      } else if (currentMode === "analysis" && !isAnalyzing) {
        pulseDot.className = "pulse-dot paused";
        statusText.innerText = "Analysis Paused";
      } else {
        pulseDot.className = "pulse-dot";
        statusText.innerText = data.status_text;
      }

      const btnPause = document.getElementById("btnPauseResume");
      if (btnPause) btnPause.innerText = isAnalyzing ? "Pause" : "Resume";

      document.getElementById("mhxDot").className = "engine-dot active-mhx" + (isSearching ? " busy" : "");

      // Render Mahix 2.4 HUD & Eval Bar
      const mhx = formatEvalPanel(lastTelemetry);
      document.getElementById("telemEval").innerText = mhx.evalText;
      document.getElementById("telemWinProb").innerText = `${mhx.winProb.toFixed(1)}% W`;
      document.getElementById("telemDepth").innerText = mhx.depthText;
      document.getElementById("telemNps").innerText = mhx.npsText;
      document.getElementById("telemBestMove").innerText = mhx.bestUci || "—";
      document.getElementById("telemPv").innerText = mhx.pvText;
      document.getElementById("mhxBarReadout").innerText = formatBarText(mhx.evalW, mhx.isMate, mhx.mateMoves);
      updateBarTarget("mahix", mhx.evalW, mhx.isMate, mhx.mateMoves, true);

      // Render Player Plates
      renderPlayerPlates(data);

      // Render Squares & Pieces
      const pieces = parseFen(data.fen);
      document.querySelectorAll(".square").forEach(sq => {
        const sqId = sq.dataset.square;
        sq.querySelectorAll(".dot-dest, .ring-capture").forEach(el => el.remove());
        sq.classList.remove("highlight", "selected", "check", "dragging-origin", "drag-hover");

        if (data.last_move && (sqId === data.last_move.from || sqId === data.last_move.to)) {
          sq.classList.add("highlight");
        }
        if (sqId === selectedSquare) {
          sq.classList.add("selected");
        }
        if (data.is_check && data.king_square === sqId) {
          sq.classList.add("check");
        }
        if (isDragging && sqId === dragStartSq) {
          sq.classList.add("dragging-origin");
        }
        if (isDragging && sqId === currentHoverSq) {
          sq.classList.add("drag-hover");
        }

        const p = pieces[sqId] || "";
        const curP = sq.dataset.piece || "";
        if (curP !== p) {
          sq.dataset.piece = p;
          const oldPiece = sq.querySelector(".piece");
          if (oldPiece) oldPiece.remove();
          if (p) {
            const img = document.createElement("img");
            img.className = "piece";
            img.src = `/api/pieces/${p}.svg`;
            img.alt = p;
            sq.appendChild(img);
          }
        }

        if (selectedSquare) {
          const matches = legalMoves.filter(m => m.startsWith(selectedSquare));
          const destMatch = matches.find(m => m.slice(2, 4) === sqId);
          if (destMatch) {
            const pSel = pieces[selectedSquare];
            const isPawn = pSel && pSel.toLowerCase() === 'p';
            const isEnPassant = isPawn && selectedSquare[0] !== sqId[0] && !pieces[sqId];
            const isCap = !!pieces[sqId] || isEnPassant;
            const marker = document.createElement("div");
            marker.className = isCap ? "ring-capture" : "dot-dest";
            sq.appendChild(marker);
          }
        }
      });

      // Render History only when ply or history changes
      const history = data.history || [];
      const activePly = (data.view_ply === null || data.view_ply === undefined) ? history.length : data.view_ply;
      const fenChanged = (data.fen !== lastRenderedFen);
      const plyChanged = (activePly !== currentActivePly);
      if (fenChanged) {
        lastRenderedFen = data.fen;
        clearCoachArrows(false);
      }
      if (plyChanged) {
        currentActivePly = activePly;
        if (lastEvalCurve.length >= 2) renderEvalGraph(lastEvalCurve);
      }

      const hKey = `${history.length}:${data.view_ply}:${history.length ? history[history.length - 1].move : ""}:${coachReviewSig}`;
      if (hKey !== lastHistoryKey) {
        lastHistoryKey = hKey;
        renderHistory(history, data.view_ply, data.history_len);
      }

      syncMoveQualityBoardBadge(data);

      if (data.coach_enabled !== undefined) {
        syncCoachToggleUi(!!data.coach_enabled);
      }
      if (fenChanged || plyChanged) {
        scheduleAutoExplainPlayedMove(activePly, data.fen);
      }

      // Render Vector Suggestion Arrows (strictly single-side only!)
      renderArrows();
    }

    function renderHistory(history, viewPly, totalPlies) {
      const tbody = document.getElementById("historyTbody");
      tbody.innerHTML = "";
      for (let i = 0; i < history.length; i += 2) {
        const tr = document.createElement("tr");
        const moveNum = (i / 2) + 1;
        const wPly = i + 1;
        const bPly = i + 2;

        const wRecord = history[i];
        const bRecord = history[i + 1];
        const wRev = coachReviewMap[i];
        const bRev = coachReviewMap[i + 1];

        const wActive = (viewPly === wPly) || (viewPly === null && i === history.length - 1 && history.length % 2 === 1);
        const bActive = (viewPly === bPly) || (viewPly === null && i + 1 === history.length - 1);

        const wBadge = wRev ? `<span class="ply-badge" style="color:${wRev.color_hex};" title="${wRev.label} (${wRev.cp_loss} cp loss)">${wRev.glyph}</span>` : "";
        const bBadge = bRev ? `<span class="ply-badge" style="color:${bRev.color_hex};" title="${bRev.label} (${bRev.cp_loss} cp loss)">${bRev.glyph}</span>` : "";

        tr.innerHTML = `
          <td style="color:var(--text-dim); font-weight:700;">${moveNum}.</td>
          <td><span class="history-ply ${wActive ? 'active-ply' : ''}" onclick="navMove('ply', ${wPly})"><span>${wRecord ? wRecord.san : ''}</span>${wBadge}</span></td>
          <td><span class="history-ply ${bActive ? 'active-ply' : ''}" onclick="${bRecord ? `navMove('ply', ${bPly})` : ''}"><span>${bRecord ? bRecord.san : ''}</span>${bBadge}</span></td>
        `;
        tbody.appendChild(tr);
      }

      const navInfo = document.getElementById("navPlyText");
      if (viewPly === null || viewPly >= totalPlies) {
        navInfo.innerText = "Live Position";
        navInfo.style.color = "var(--bau-blue)";
      } else {
        navInfo.innerText = `Move ${viewPly} / ${totalPlies}`;
        navInfo.style.color = "var(--bau-red)";
      }

      const historyBox = document.getElementById("historyBox");
      const activeEl = historyBox.querySelector(".active-ply");
      if (activeEl) {
        activeEl.scrollIntoView({ block: "nearest" });
      }
    }

    function parseFen(fen) {
      const parts = fen.split(" ");
      const rows = parts[0].split("/");
      const pieces = {};
      for (let r = 0; r < 8; r++) {
        let f = 0;
        const row = rows[r];
        const rank = 8 - r;
        for (let ch of row) {
          if (ch >= '1' && ch <= '8') {
            f += parseInt(ch);
          } else {
            const file = files[f];
            pieces[file + rank] = ch;
            f++;
          }
        }
      }
      return pieces;
    }

    // ----------------- Suggestion Arrows Rendering -----------------
    function getSquareCenter(sqId) {
      if (!sqId || sqId.length < 2) return null;
      const file = sqId[0];
      const rank = sqId[1];
      let col = files.indexOf(file);
      let row = ranks.indexOf(rank);
      if (col < 0 || row < 0) return null;

      if (isFlipped) {
        col = 7 - col;
        row = 7 - row;
      }
      return { x: (col + 0.5) * 70, y: (row + 0.5) * 70 };
    }

    function isValidArrowMove(telem, uciStr) {
      if (!telem || telem.fen !== currentFen) return false;
      if (!uciStr || uciStr.length < 4) return false;
      if (!legalMoves.includes(uciStr)) return false;
      const fromSq = uciStr.slice(0, 2);
      const pieces = parseFen(currentFen);
      const p = pieces[fromSq];
      if (!p) return false;
      const isWhiteTurn = currentFen.split(" ")[1] === "w";
      return (isWhiteTurn && p === p.toUpperCase()) || (!isWhiteTurn && p === p.toLowerCase());
    }

    function renderArrows() {
      const engineGroup = document.getElementById("engineArrowsGroup");
      const userGroup = document.getElementById("userArrowsGroup");
      engineGroup.innerHTML = "";
      userGroup.innerHTML = "";

      // 1. User right-click annotations
      userAnnotations.forEach(annot => {
        const arrow = createArrowElement(annot.from, annot.to, "#E09F00", "url(#arrow-user)", 7.5, 0.85);
        if (arrow) userGroup.appendChild(arrow);
      });

      const showMhx = document.getElementById("showArrowsCheck").checked;
      const allowEngineArrow = (currentMode === "analysis" || currentMode === "engine_vs_engine");

      // 2. Mahix best move arrow (only in analysis / engine-vs-engine modes)
      const mhxBest = lastTelemetry ? (lastTelemetry.best_move_uci || (lastTelemetry.pv && lastTelemetry.pv[0])) : null;
      if (allowEngineArrow && showMhx && isValidArrowMove(lastTelemetry, mhxBest)) {
        const arrow = createArrowElement(mhxBest.slice(0, 2), mhxBest.slice(2, 4), "#D9381E", "url(#arrow-best)", 9.0, 0.86);
        if (arrow) engineGroup.appendChild(arrow);
      }

      // 3. Coach diagnostic arrows (threat / refutation / missed best move)
      const coachGroup = document.getElementById("coachArrowsGroup");
      if (coachGroup) {
        coachGroup.innerHTML = "";
        if (coachEnabled && coachArrowsFen === currentFen && Array.isArray(coachArrows)) {
          coachArrows.forEach(a => {
            if (!a.from || !a.to) return;
            const isThreat = a.kind === "threat" || a.kind === "refutation";
            const color = isThreat ? "#D9381E" : "#141414";
            const marker = isThreat ? "url(#arrow-coach-threat)" : "url(#arrow-coach-best)";
            const dash = isThreat ? "8,5" : null;
            const arrow = createArrowElement(a.from, a.to, color, marker, 7.5, 0.88, dash);
            if (arrow) coachGroup.appendChild(arrow);
          });
        }
      }
    }

    function createArrowElement(fromSq, toSq, strokeColor, markerUrl, strokeWidth, opacity, dashArray=null) {
      const p1 = getSquareCenter(fromSq);
      const p2 = getSquareCenter(toSq);
      if (!p1 || !p2) return null;

      const dx = p2.x - p1.x;
      const dy = p2.y - p1.y;
      const dist = Math.hypot(dx, dy);
      if (dist === 0) return null;

      const ux = dx / dist;
      const uy = dy / dist;
      const x1 = p1.x + ux * 14;
      const y1 = p1.y + uy * 14;
      const x2 = p2.x - ux * 22;
      const y2 = p2.y - uy * 22;

      const line = document.createElementNS("http://www.w3.org/2000/svg", "line");
      line.setAttribute("x1", x1.toFixed(1));
      line.setAttribute("y1", y1.toFixed(1));
      line.setAttribute("x2", x2.toFixed(1));
      line.setAttribute("y2", y2.toFixed(1));
      line.setAttribute("stroke", strokeColor);
      line.setAttribute("stroke-width", strokeWidth);
      line.setAttribute("stroke-linecap", "round");
      line.setAttribute("stroke-opacity", opacity);
      line.setAttribute("marker-end", markerUrl);
      if (dashArray) line.setAttribute("stroke-dasharray", dashArray);
      return line;
    }

    // ----------------- Promotion Modal & Actions -----------------
    function cancelPromoModal() {
      pendingPromo = null;
      document.getElementById("promoModal").style.display = "none";
    }

    document.getElementById("promoModal").addEventListener("click", (e) => {
      if (e.target.id === "promoModal") cancelPromoModal();
    });

    function showPromoModal(from, to) {
      pendingPromo = { from, to };
      const modal = document.getElementById("promoModal");
      const btnContainer = document.getElementById("promoButtons");
      btnContainer.innerHTML = "";
      const isWhite = currentFen.split(" ")[1] === "w";
      const pieces = [
        { type: "q", label: isWhite ? "Q" : "q" },
        { type: "r", label: isWhite ? "R" : "r" },
        { type: "b", label: isWhite ? "B" : "b" },
        { type: "n", label: isWhite ? "N" : "n" },
      ];
      pieces.forEach(p => {
        const btn = document.createElement("button");
        btn.className = "promo-btn";
        btn.innerHTML = `<img src="/api/pieces/${p.label}.svg" style="width:100%;height:100%;">`;
        btn.onclick = () => {
          modal.style.display = "none";
          const pFrom = pendingPromo.from;
          const pTo = pendingPromo.to;
          pendingPromo = null;
          sendMove(pFrom, pTo, p.type);
          selectedSquare = null;
        };
        btnContainer.appendChild(btn);
      });
      modal.style.display = "flex";
    }

    async function sendMove(from, to, promotion=null) {
      clearCoachArrows();
      try {
        const res = await fetch("/api/move", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ from, to, promotion })
        });
        const data = await res.json();
        if (data.success) {
          if (data.is_capture) soundCapture();
          else if (data.is_check) soundCheck();
          else soundMove();
        }
      } catch (e) {}
      await fetchState(true);
    }

    async function navMove(action, ply=null) {
      clearUserAnnotations();
      clearCoachArrows();
      selectedSquare = null;
      cancelPromoModal();
      await fetch("/api/nav", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action, ply })
      });
      await fetchState(true);
    }

    async function applyBestMove(engine="mahix") {
      const res = await fetch("/api/apply_best_move", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ engine })
      });
      const data = await res.json();
      if (data.success) {
        soundMove();
        selectedSquare = null;
        cancelPromoModal();
        clearCoachArrows();
        await fetchState(true);
      }
    }

    async function toggleAnalysisPause() {
      const res = await fetch("/api/toggle_analysis", { method: "POST" });
      const data = await res.json();
      document.getElementById("btnPauseResume").innerText = data.is_analyzing ? "Pause" : "Resume";
      await fetchState(true);
    }

    async function newGame() {
      clearUserAnnotations();
      clearCoachArrows();
      cancelPromoModal();
      await fetch("/api/new_game", { method: "POST" });
      selectedSquare = null;
      await fetchState(true);
    }

    async function undoMove() {
      clearUserAnnotations();
      clearCoachArrows();
      cancelPromoModal();
      await fetch("/api/undo", { method: "POST" });
      selectedSquare = null;
      await fetchState(true);
    }

    async function forceMove() {
      await fetch("/api/force_move", { method: "POST" });
      await fetchState(true);
    }

    function flipBoard() {
      isFlipped = !isFlipped;
      initBoard();
      fetchState(true);
    }

    // ----------------- Mode & Settings Control -----------------
    async function switchMode(mode) {
      clearUserAnnotations();
      clearCoachArrows();
      cancelPromoModal();
      await fetch("/api/set_mode", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode })
      });
      document.getElementById("modeSelect").value = mode;
      updateModeUI(mode);
      await fetchState(true);
    }

    function onModeSelectChange() {
      const mode = document.getElementById("modeSelect").value;
      switchMode(mode);
    }

    function updateModeUI(mode) {
      const pillAnalysis = document.getElementById("pillAnalysis");
      const pillPlay = document.getElementById("pillPlay");
      const btnPlayBest = document.getElementById("btnPlayBest");
      const btnPauseResume = document.getElementById("btnPauseResume");
      const mhxArrowLbl = document.getElementById("mahixArrowToggleLabel");
      const showEngineArrowControls = (mode === "analysis" || mode === "engine_vs_engine");

      if (mode === "analysis") {
        pillAnalysis.className = "mode-pill active-analysis";
        pillPlay.className = "mode-pill";
        btnPlayBest.style.display = "inline-flex";
        btnPauseResume.style.display = "inline-flex";
      } else {
        pillPlay.className = "mode-pill active-play";
        pillAnalysis.className = "mode-pill";
        btnPlayBest.style.display = "none";
        btnPauseResume.style.display = "none";
      }
      if (mhxArrowLbl) {
        mhxArrowLbl.style.display = showEngineArrowControls ? "inline-flex" : "none";
      }
      renderArrows();
    }

    async function updateSettings() {
      const evaluator = document.getElementById("evaluatorSelect").value;
      const timeLimit = parseFloat(document.getElementById("timeSlider").value);
      const depthLimit = parseInt(document.getElementById("depthSlider").value);
      const useBook = document.getElementById("useBookCheck").checked;
      const infiniteAnalysis = document.getElementById("infiniteAnalysisCheck").checked;

      await fetch("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          evaluator,
          time_limit: timeLimit,
          depth_limit: depthLimit,
          use_book: useBook,
          infinite_analysis: infiniteAnalysis,
        })
      });
      fetchState(true);
    }

    function copyFen() {
      if (navigator.clipboard) navigator.clipboard.writeText(currentFen);
      showToast("FEN copied to clipboard!");
    }

    async function promptLoadFen() {
      const fen = prompt("Paste FEN string:", currentFen);
      if (fen) {
        clearUserAnnotations();
        selectedSquare = null;
        cancelPromoModal();
        const res = await fetch("/api/set_fen", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ fen })
        });
        const data = await res.json();
        if (data.success) {
          showToast("Position loaded!");
          fetchState(true);
        } else {
          showToast("Invalid FEN string!");
        }
      }
    }

    async function copyPgn() {
      const res = await fetch("/api/pgn");
      const data = await res.json();
      if (navigator.clipboard) navigator.clipboard.writeText(data.pgn);
      showToast("Match PGN copied to clipboard!");
    }

    // ----------------- Coach, Game Review & Import Modal -----------------
    let coachEnabled = false;
    let coachReviewMap = {};
    let coachReviewSig = "";
    let coachArrows = [];
    let coachArrowsFen = "";
    let lastRenderedFen = "";
    let currentActivePly = 0;
    let lastAutoExplainedKey = "";
    let coachExplainSeq = 0;
    let coachExplainAbort = null;
    let coachAutoTimer = null;
    let lastEvalCurve = [];
    let evalGraphPts = [];
    let lastRuntimeState = "";
    let coachPollTimer = null;

    function clearCoachArrows(shouldRender=true) {
      coachArrows = [];
      coachArrowsFen = "";
      if (shouldRender) renderArrows();
    }

    function scheduleAutoExplainPlayedMove(activePly, fen) {
      if (!coachEnabled) return;
      const autoChk = document.getElementById("coachAutoExplainCheck");
      if (!autoChk || !autoChk.checked) return;
      const key = `${activePly}:${fen}`;
      if (key === lastAutoExplainedKey) return;
      lastAutoExplainedKey = key;

      if (coachAutoTimer) {
        clearTimeout(coachAutoTimer);
        coachAutoTimer = null;
      }

      if (activePly <= 0) {
        if (coachExplainAbort) {
          try { coachExplainAbort.abort(); } catch (e) {}
          coachExplainAbort = null;
        }
        coachExplainSeq += 1;
        const outEl = document.getElementById("coachExplainText");
        const metaEl = document.getElementById("coachExplainMeta");
        const chipsEl = document.getElementById("coachEvidenceChips");
        if (outEl) outEl.innerText = 'Starting position ready. Play a move or step forward to automatically explain the played move, or click "Best Move" to analyze this position.';
        if (metaEl) metaEl.innerText = "";
        if (chipsEl) chipsEl.innerHTML = "";
        return;
      }

      coachAutoTimer = setTimeout(() => {
        coachAutoTimer = null;
        if (coachEnabled) askCoachExplain("move");
      }, 260);
    }

    function syncCoachToggleUi(enabled) {
      coachEnabled = !!enabled;
      const pill = document.getElementById("pillCoach");
      const card = document.getElementById("coachCard");
      if (pill) pill.className = coachEnabled ? "mode-pill active-coach" : "mode-pill";
      if (card) card.style.display = coachEnabled ? "flex" : "none";
      if (coachEnabled && !coachPollTimer) {
        refreshCoachStatus(true);
        coachPollTimer = setInterval(() => { if (coachEnabled) refreshCoachStatus(false); }, 1000);
      } else if (!coachEnabled && coachPollTimer) {
        clearInterval(coachPollTimer);
        coachPollTimer = null;
      }
    }

    async function toggleCoachPanel(forceState=null) {
      const target = forceState === null ? !coachEnabled : !!forceState;
      await fetch("/api/coach/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enabled: target, check_llm: target, auto_start_managed: target })
      });
      syncCoachToggleUi(target);
      if (target) {
        refreshCoachStatus(true);
        lastAutoExplainedKey = "";
        scheduleAutoExplainPlayedMove(currentActivePly, currentFen);
      } else {
        if (coachAutoTimer) {
          clearTimeout(coachAutoTimer);
          coachAutoTimer = null;
        }
        if (coachExplainAbort) {
          try { coachExplainAbort.abort(); } catch (e) {}
          coachExplainAbort = null;
        }
        clearCoachArrows();
      }
      fetchState(true);
    }

    function onCoachBackendChange() {
      const preset = document.getElementById("coachBackendSelect").value;
      const defaults = {
        ollama: { url: "http://127.0.0.1:11434/v1", model: "qwen3:8b" },
        llamacpp: { url: "http://127.0.0.1:8081/v1", model: "qwen3-8b" },
        lmstudio: { url: "http://127.0.0.1:1234/v1", model: "qwen3-8b" },
        custom: { url: document.getElementById("coachUrlInput").value, model: document.getElementById("coachModelInput").value }
      };
      const d = defaults[preset];
      if (d && preset !== "custom") {
        document.getElementById("coachUrlInput").value = d.url;
        document.getElementById("coachModelInput").value = d.model;
      }
      saveCoachConfig(true);
    }

    async function saveCoachConfig(checkLlm=false) {
      const payload = {
        backend_preset: document.getElementById("coachBackendSelect").value,
        base_url: document.getElementById("coachUrlInput").value.trim(),
        model: document.getElementById("coachModelInput").value.trim(),
        review_preset: document.getElementById("reviewPresetSelect").value,
        check_llm: checkLlm
      };
      const res = await fetch("/api/coach/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      const data = await res.json();
      applyCoachStatus(data);
    }

    async function testCoachLlm() {
      document.getElementById("coachLlmStatusText").innerText = "Checking local LLM...";
      await saveCoachConfig(true);
    }

    async function browseCoachLlmFolder() {
      const noteEl = document.getElementById("coachRuntimeNote");
      if (noteEl) noteEl.innerText = "Opening folder picker...";
      try {
        const res = await fetch("/api/coach/llm/browse", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({})
        });
        const data = await res.json();
        if (data && data.cancelled) {
          if (noteEl) noteEl.innerText = "Folder selection cancelled.";
          return;
        }
        applyCoachStatus(data);
        if (data && data.runtime && data.runtime.state === "starting") {
          showToast("Starting managed local LLM in background...");
        } else if (data && data.runtime && data.runtime.error) {
          showToast(data.runtime.error);
        }
      } catch (e) {
        if (noteEl) noteEl.innerText = "Folder picker unavailable; paste folder path and click Start.";
      }
    }

    async function startCoachLlmFolder(modelPathOverride=null) {
      const folderEl = document.getElementById("coachLlmFolderInput");
      const folder = folderEl ? folderEl.value.trim() : "";
      if (!folder) {
        showToast("Enter or browse to a folder containing llama-server and a .gguf model.");
        return;
      }
      const res = await fetch("/api/coach/llm/folder", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action: "start",
          folder,
          model_path: modelPathOverride
        })
      });
      const data = await res.json();
      applyCoachStatus(data);
      if (data && data.runtime && data.runtime.error) {
        showToast(data.runtime.error);
      } else {
        showToast("Starting local LLM server...");
      }
    }

    async function onCoachGgufChange() {
      const sel = document.getElementById("coachGgufSelect");
      if (!sel || !sel.value) return;
      await startCoachLlmFolder(sel.value);
    }

    async function stopCoachManagedLlm() {
      const res = await fetch("/api/coach/llm/folder", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action: "stop" })
      });
      const data = await res.json();
      applyCoachStatus(data);
      showToast("Managed local LLM stopped.");
    }

    async function refreshCoachStatus(checkLlm=false) {
      try {
        const res = await fetch(`/api/coach/status?check_llm=${checkLlm ? 1 : 0}`, { cache: "no-store" });
        const data = await res.json();
        if (data && data.available) applyCoachStatus(data);
      } catch (e) {}
    }

    function applyCoachStatus(data) {
      if (!data || !data.config) return;
      const cfg = data.config;
      const urlEl = document.getElementById("coachUrlInput");
      const modEl = document.getElementById("coachModelInput");
      const bkEl = document.getElementById("coachBackendSelect");
      const rpEl = document.getElementById("reviewPresetSelect");
      if (urlEl && document.activeElement !== urlEl) urlEl.value = cfg.base_url || "";
      if (modEl && document.activeElement !== modEl) modEl.value = cfg.model || "";
      if (bkEl && document.activeElement !== bkEl && cfg.backend_preset) bkEl.value = cfg.backend_preset;
      if (rpEl && document.activeElement !== rpEl && cfg.review_preset) rpEl.value = cfg.review_preset;

      const rt = data.runtime || {};
      const folderInput = document.getElementById("coachLlmFolderInput");
      if (folderInput && document.activeElement !== folderInput) {
        const chosenFolder = rt.folder || cfg.llm_folder || "";
        if (chosenFolder) folderInput.value = chosenFolder;
      }
      const ggufSel = document.getElementById("coachGgufSelect");
      if (ggufSel && document.activeElement !== ggufSel) {
        const models = Array.isArray(rt.models) ? rt.models : [];
        if (models.length > 0) {
          const sig = models.map(m => m.path).join("|");
          if (ggufSel.dataset.sig !== sig) {
            ggufSel.innerHTML = "";
            models.forEach(m => {
              const opt = document.createElement("option");
              opt.value = m.path;
              opt.innerText = `${m.name} (${m.size_mb} MB)`;
              ggufSel.appendChild(opt);
            });
            ggufSel.dataset.sig = sig;
          }
          if (rt.model_path) ggufSel.value = rt.model_path;
        } else {
          ggufSel.dataset.sig = "";
          ggufSel.innerHTML = '<option value="">(Browse or set folder to auto-detect .gguf)</option>';
        }
      }
      const stopBtn = document.getElementById("btnStopManagedLlm");
      if (stopBtn) {
        stopBtn.style.display = (rt.state === "starting" || rt.state === "running") ? "inline-flex" : "none";
      }
      const noteEl = document.getElementById("coachRuntimeNote");
      if (noteEl) {
        if (rt.state === "starting") {
          noteEl.innerText = `Loading ${rt.model_alias || "model"} on :${rt.port || 8081}...`;
        } else if (rt.state === "running") {
          noteEl.innerText = `Managed server running (${rt.model_alias} on :${rt.port}). Stops automatically when Mahix closes.`;
        } else if (rt.state === "error" && rt.error) {
          noteEl.innerText = rt.error;
        } else if (cfg.llm_folder) {
          noteEl.innerText = `Saved folder ready: ${cfg.llm_folder}`;
        }
      }

      const prevRtState = lastRuntimeState;
      lastRuntimeState = rt.state || "";
      if (prevRtState === "starting" && lastRuntimeState === "running") {
        refreshCoachStatus(true);
      }

      const health = data.llm_health;
      const dot = document.getElementById("coachLlmDot");
      const txt = document.getElementById("coachLlmStatusText");
      if (rt.state === "starting") {
        dot.className = "coach-dot warn";
        txt.innerText = `Starting Local LLM (${rt.model_alias || "loading"})...`;
      } else if (health && health.connected) {
        if (health.model_found) {
          dot.className = "coach-dot ok";
          txt.innerText = `Local LLM Ready • ${cfg.model}`;
        } else {
          dot.className = "coach-dot warn";
          txt.innerText = `Connected (model '${cfg.model}' not pulled)`;
        }
        if (Array.isArray(health.available_models) && health.available_models.length > 0) {
          const dl = document.getElementById("coachModelDatalist");
          if (dl) {
            dl.replaceChildren();
            health.available_models.forEach(m => {
              const opt = document.createElement("option");
              opt.value = String(m);
              dl.appendChild(opt);
            });
          }
        }
      } else if (health) {
        dot.className = "coach-dot off";
        txt.innerText = rt.state === "error" && rt.error ? rt.error : "Offline Engine Facts (No local LLM detected)";
      }

      const rev = data.review || {};
      const newMap = {};
      if (rev.matches_current_game && Array.isArray(rev.moves)) {
        rev.moves.forEach(m => { newMap[m.ply] = m; });
      }
      coachReviewMap = newMap;
      const sig = `${rev.status || "idle"}:${rev.progress_ply || 0}:${rev.matches_current_game ? 1 : 0}`;
      if (sig !== coachReviewSig) {
        coachReviewSig = sig;
        lastHistoryKey = "";
      }

      const btnStart = document.getElementById("btnStartReview");
      const btnCancel = document.getElementById("btnCancelReview");
      const progWrap = document.getElementById("reviewProgressWrap");
      const sumBox = document.getElementById("reviewSummaryBox");

      if (rev.status === "running") {
        btnStart.style.display = "none";
        btnCancel.style.display = "inline-flex";
        progWrap.style.display = "block";
        const pct = rev.total_plies > 0 ? Math.round((rev.progress_ply / rev.total_plies) * 100) : 0;
        document.getElementById("reviewProgressLabel").innerText = `Analyzing move ${rev.progress_ply} / ${rev.total_plies}`;
        document.getElementById("reviewProgressPct").innerText = `${pct}%`;
        document.getElementById("reviewProgressBar").style.width = `${pct}%`;
      } else {
        btnStart.style.display = "inline-flex";
        btnCancel.style.display = "none";
        progWrap.style.display = "none";
      }

      if (rev.matches_current_game && rev.summary) {
        sumBox.style.display = "flex";
        const w = rev.summary.white || {};
        const b = rev.summary.black || {};
        document.getElementById("whiteAccText").innerText = w.accuracy !== null && w.accuracy !== undefined ? `${w.accuracy}% (${w.acpl} cp)` : "—";
        document.getElementById("blackAccText").innerText = b.accuracy !== null && b.accuracy !== undefined ? `${b.accuracy}% (${b.acpl} cp)` : "—";
        lastEvalCurve = rev.summary.eval_curve || [];
        renderEvalGraph(lastEvalCurve);
        renderCriticalMoments(rev.summary.critical_moments || []);
      } else {
        lastEvalCurve = [];
        sumBox.style.display = "none";
      }
    }

    function _nearestGraphPoint(event, svgEl) {
      if (!svgEl || !evalGraphPts.length) return null;
      const rect = svgEl.getBoundingClientRect();
      if (!rect || rect.width <= 0) return null;
      const relX = Math.max(0, Math.min(400, ((event.clientX - rect.left) / rect.width) * 400));
      let best = evalGraphPts[0];
      let bestDist = Math.abs(best.x - relX);
      for (let i = 1; i < evalGraphPts.length; i++) {
        const d = Math.abs(evalGraphPts[i].x - relX);
        if (d < bestDist) {
          best = evalGraphPts[i];
          bestDist = d;
        }
      }
      return best;
    }

    function onEvalGraphClick(event) {
      const pt = _nearestGraphPoint(event, event.currentTarget);
      if (pt) navMove("ply", pt.ply);
    }

    function onEvalGraphHover(event) {
      const pt = _nearestGraphPoint(event, event.currentTarget);
      const lbl = document.getElementById("evalGraphHoverLabel");
      if (!lbl || !pt) return;
      lbl.innerText = `Ply ${pt.ply} • ${pt.text || "0.00"}`;
      lbl.style.display = "block";
    }

    function onEvalGraphLeave() {
      const lbl = document.getElementById("evalGraphHoverLabel");
      if (lbl) lbl.style.display = "none";
    }

    function renderEvalGraph(curve) {
      const box = document.getElementById("evalGraphBox");
      if (!box) return;
      if (!Array.isArray(curve) || curve.length < 2) {
        evalGraphPts = [];
        box.innerHTML = "";
        return;
      }
      const w = 400, h = 76, mid = h / 2, pad = 6;
      const pts = curve.map((pt, idx) => {
        const x = (idx / (curve.length - 1)) * w;
        let cp = pt.cp_white || 0;
        if (pt.is_mate) cp = (pt.mate_moves >= 0 ? 1000 : -1000);
        const clamped = Math.max(-700, Math.min(700, cp));
        const y = mid - (clamped / 700.0) * (mid - pad);
        return { x, y, ply: pt.ply, text: pt.eval_text || "" };
      });
      evalGraphPts = pts;

      const yPlus3 = (mid - (300 / 700.0) * (mid - pad)).toFixed(1);
      const yMinus3 = (mid + (300 / 700.0) * (mid - pad)).toFixed(1);
      const polyPts = pts.map(p => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
      const areaPts = `0,${mid} ${polyPts} ${w},${mid}`;

      const keyDots = pts.map(p => {
        if (!p.ply || p.ply <= 0) return "";
        const rev = coachReviewMap[p.ply - 1];
        if (!rev) return "";
        const cls = String(rev.classification || "").toLowerCase();
        if (cls === "blunder") {
          return `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="3.2" fill="#D9381E" stroke="var(--card-bg)" stroke-width="1" />`;
        }
        if (cls === "mistake") {
          return `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="2.8" fill="#E09F00" stroke="var(--card-bg)" stroke-width="1" />`;
        }
        if (cls === "brilliant") {
          return `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="3.0" fill="#1B4FA0" stroke="var(--card-bg)" stroke-width="1" />`;
        }
        return "";
      }).join("");

      const activePt = pts.find(p => p.ply === currentActivePly) || pts[0];
      const playhead = activePt
        ? `<line x1="${activePt.x.toFixed(1)}" y1="0" x2="${activePt.x.toFixed(1)}" y2="${h}" stroke="var(--bau-red)" stroke-width="1.5" opacity="0.85" />` +
          `<circle cx="${activePt.x.toFixed(1)}" cy="${activePt.y.toFixed(1)}" r="3.4" fill="var(--bau-red)" stroke="var(--card-bg)" stroke-width="1.2" />`
        : "";

      box.innerHTML = `<svg viewBox="0 0 ${w} ${h}" width="100%" height="${h}" style="display:block;" onclick="onEvalGraphClick(event)" onmousemove="onEvalGraphHover(event)" onmouseleave="onEvalGraphLeave()">
        <defs>
          <clipPath id="evalClipTop"><rect x="0" y="0" width="${w}" height="${mid}" /></clipPath>
          <clipPath id="evalClipBot"><rect x="0" y="${mid}" width="${w}" height="${mid}" /></clipPath>
        </defs>
        <line x1="0" y1="${yPlus3}" x2="${w}" y2="${yPlus3}" stroke="var(--graph-grid)" stroke-width="1" stroke-dasharray="2,3" />
        <line x1="0" y1="${mid}" x2="${w}" y2="${mid}" stroke="var(--text-dim)" stroke-width="1" stroke-dasharray="3,3" />
        <line x1="0" y1="${yMinus3}" x2="${w}" y2="${yMinus3}" stroke="var(--graph-grid)" stroke-width="1" stroke-dasharray="2,3" />
        <polygon points="${areaPts}" fill="var(--graph-white-fill)" clip-path="url(#evalClipTop)" />
        <polygon points="${areaPts}" fill="var(--graph-black-fill)" clip-path="url(#evalClipBot)" />
        <polyline points="${polyPts}" fill="none" stroke="var(--graph-line)" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" />
        ${keyDots}
        ${playhead}
      </svg><div id="evalGraphHoverLabel" class="eval-graph-hover-label"></div>`;
    }

    function renderCriticalMoments(items) {
      const el = document.getElementById("criticalMomentsList");
      if (!el) return;
      if (!items || items.length === 0) {
        el.innerHTML = `<div style="font-size:0.72rem; color:var(--text-dim);">No major turning points detected.</div>`;
        return;
      }
      el.innerHTML = items.map(m => {
        const dot = m.color === "white" ? "." : "...";
        const bestNote = m.best_move_san ? ` • Best: ${m.best_move_san}` : "";
        return `<div class="critical-item" onclick="navMove('ply', ${m.ply + 1})">
          <span><b style="color:${m.color_hex};">${m.glyph}</b> ${m.move_number}${dot} ${m.san}${bestNote}</span>
          <span style="color:var(--text-dim);">-${m.cp_loss} cp</span>
        </div>`;
      }).join("");
    }

    function getMoveQualityBadgeStyle(rev) {
      const cls = String((rev && rev.classification) || "").toLowerCase();
      if (cls === "best") {
        return {
          bg: "#16794B",
          fg: "#FFFDF9",
          html: `<svg width="14" height="14" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><polygon points="8,1.2 10.1,5.6 14.9,6.2 11.4,9.6 12.3,14.4 8,12 3.7,14.4 4.6,9.6 1.1,6.2 5.9,5.6"/></svg>`
        };
      }
      if (cls === "excellent" || cls === "good") {
        return {
          bg: cls === "excellent" ? "#22A06B" : "#4A7C59",
          fg: "#FFFDF9",
          html: `<svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="square" stroke-linejoin="miter" aria-hidden="true"><polyline points="3,8.5 6.5,12 13,4.5"/></svg>`
        };
      }
      if (cls === "book") {
        return {
          bg: "#8A6D3B",
          fg: "#FFFDF9",
          html: `<svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2 3.5h4.5c1 0 1.5.7 1.5 1.5v8c-.5-.6-1.2-1-2-1H2V3.5z"/><path d="M14 3.5H9.5c-1 0-1.5.7-1.5 1.5v8c.5-.6 1.2-1 2-1H14V3.5z"/></svg>`
        };
      }
      if (cls === "brilliant") return { bg: "#0EA5E9", fg: "#FFFDF9", html: "!!" };
      if (cls === "great") return { bg: "#1B4FA0", fg: "#FFFDF9", html: "!" };
      if (cls === "inaccuracy") return { bg: "#F0B400", fg: "#141414", html: "?!" };
      if (cls === "mistake") return { bg: "#E07A16", fg: "#FFFDF9", html: "?" };
      if (cls === "blunder") return { bg: "#D9381E", fg: "#FFFDF9", html: "??" };
      return { bg: (rev && rev.color_hex) || "#16794B", fg: "#FFFDF9", html: (rev && rev.glyph) || "!" };
    }

    function syncMoveQualityBoardBadge(data) {
      document.querySelectorAll(".move-quality-badge").forEach(el => el.remove());
      if (!data || !data.last_move || !data.last_move.to) return;
      const total = data.history_len || 0;
      const activePly = (data.view_ply === null || data.view_ply === undefined) ? total : data.view_ply;
      const moveIdx = activePly - 1;
      const rev = coachReviewMap[moveIdx];
      if (!rev) return;
      const sqEl = document.querySelector(`.square[data-square="${data.last_move.to}"]`);
      if (!sqEl) return;
      const st = getMoveQualityBadgeStyle(rev);
      const badge = document.createElement("div");
      badge.className = "move-quality-badge";
      badge.style.background = st.bg;
      badge.style.color = st.fg;
      badge.innerHTML = st.html;
      badge.title = `${rev.label} (${rev.cp_loss} cp loss)`;
      sqEl.appendChild(badge);
    }

    async function startGameReview() {
      const preset = document.getElementById("reviewPresetSelect").value;
      const res = await fetch("/api/coach/review", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action: "start", preset })
      });
      const rev = await res.json();
      refreshCoachStatus(false);
      if (rev && rev.status === "error") showToast(rev.error || "Review failed");
    }

    async function cancelGameReview() {
      await fetch("/api/coach/review", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action: "cancel" })
      });
      refreshCoachStatus(false);
    }

    function renderCoachEvidenceChips(ev) {
      const chipsEl = document.getElementById("coachEvidenceChips");
      if (!chipsEl) return;
      ev = ev || {};
      const chips = [];
      if (ev.opening_context && ev.opening_context.name) {
        const ecoTag = ev.opening_context.eco ? `${ev.opening_context.eco} ` : "";
        chips.push(`Opening: ${ecoTag}${ev.opening_context.name}`);
      }
      if (ev.opponent_threat && ev.opponent_threat.move_san) chips.push(`Threat: ${ev.opponent_threat.move_san}`);
      const cls = ((ev.played_move && ev.played_move.classification) || "").toLowerCase();
      if (ev.refutation && ev.refutation.top_reply && ev.refutation.top_reply.san) {
        const isMistake = cls === "blunder" || cls === "mistake" || cls === "inaccuracy";
        chips.push(`${isMistake ? "Refutation" : "Best reply"}: ${ev.refutation.top_reply.san}`);
      }
      if (Array.isArray(ev.classical_deltas)) ev.classical_deltas.slice(0, 2).forEach(d => chips.push(d));
      if (ev.nnue_attribution && Array.isArray(ev.nnue_attribution.top_piece_drivers) && ev.nnue_attribution.top_piece_drivers.length) {
        const drivers = ev.nnue_attribution.top_piece_drivers;
        if (ev.kind === "move") {
          const best = drivers.reduce((acc, cur) =>
            Math.abs(cur.delta_cp || 0) > Math.abs(acc.delta_cp || 0) ? cur : acc, drivers[0]);
          const deltaVal = best.delta_cp || 0;
          if (Math.abs(deltaVal) >= 15) {
            chips.push(`NNUE Δ ${best.piece} ${best.square}: ${deltaVal >= 0 ? "+" : ""}${deltaVal} cp`);
          }
        } else {
          const t = drivers[0];
          chips.push(`NNUE ${t.piece} ${t.square}: ${t.contrib_cp >= 0 ? "+" : ""}${t.contrib_cp} cp`);
        }
      }
      chipsEl.innerHTML = chips.map(c => `<span class="ev-chip">${c}</span>`).join("");
    }

    async function askCoachExplain(mode) {
      if (coachExplainAbort) {
        try { coachExplainAbort.abort(); } catch (e) {}
      }
      coachExplainAbort = new AbortController();
      const mySeq = ++coachExplainSeq;
      const reqFen = currentFen;

      const outEl = document.getElementById("coachExplainText");
      const metaEl = document.getElementById("coachExplainMeta");
      const chipsEl = document.getElementById("coachEvidenceChips");
      const useLlm = document.getElementById("coachUseLlmCheck").checked;
      outEl.innerHTML = `<div class="coach-loader" aria-busy="true">
        <div class="coach-loader-top">
          <span class="coach-loader-shapes"><span class="bau-shape s1"></span><span class="bau-shape s2"></span><span class="bau-shape s3"></span></span>
          <span>Analyzing position...</span>
        </div>
        <div class="coach-skel-lines">
          <div class="coach-skel-line" style="width:94%;"></div>
          <div class="coach-skel-line" style="width:86%;"></div>
          <div class="coach-skel-line" style="width:62%;"></div>
        </div>
      </div>`;
      metaEl.innerText = "";
      chipsEl.innerHTML = "";

      let streamStarted = false;
      let streamTextNode = null;
      let sawDone = false;

      function applyCoachFinal(data) {
        sawDone = true;
        outEl.innerText = data.text || "No explanation available.";
        const srcLabel = data.source === "local_llm" ? `Local LLM • ${data.model || ""}` : "Offline Engine Facts";
        const latLabel = data.latency_ms ? ` • ${(data.latency_ms / 1000).toFixed(1)}s` : "";
        const ver = data.verification && data.verification.verified === false ? " • Check SAN" : "";
        metaEl.innerText = srcLabel + latLabel + ver;
        coachArrows = data.arrows || [];
        coachArrowsFen = (mode !== "game" && coachArrows.length > 0) ? reqFen : "";
        renderArrows();
        renderCoachEvidenceChips(data.evidence || {});
      }

      try {
        const res = await fetch("/api/coach/explain_stream", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          signal: coachExplainAbort.signal,
          body: JSON.stringify({ mode, use_llm: useLlm })
        });
        if (!res.ok || !res.body) {
          throw new Error("Stream unavailable");
        }
        const reader = res.body.getReader();
        const decoder = new TextDecoder("utf-8");
        let sseBuf = "";

        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          if (mySeq !== coachExplainSeq) return;
          if (mode !== "game" && reqFen !== currentFen) return;

          sseBuf += decoder.decode(value, { stream: true }).replace(/\\r\\n/g, "\\n");
          let sepIdx;
          while ((sepIdx = sseBuf.indexOf("\\n\\n")) !== -1) {
            const rawEvent = sseBuf.slice(0, sepIdx);
            sseBuf = sseBuf.slice(sepIdx + 2);
            const dataLines = rawEvent
              .split("\\n")
              .filter(line => line.startsWith("data:"))
              .map(line => line.slice(5).trim());
            if (!dataLines.length) continue;
            let ev;
            try { ev = JSON.parse(dataLines.join("\\n")); } catch (err) { continue; }
            if (mySeq !== coachExplainSeq) return;
            if (mode !== "game" && reqFen !== currentFen) return;

            if (ev.event === "meta") {
              coachArrows = ev.arrows || [];
              coachArrowsFen = (mode !== "game" && coachArrows.length > 0) ? reqFen : "";
              renderArrows();
              renderCoachEvidenceChips(ev.evidence || {});
              if (useLlm && !streamStarted) metaEl.innerText = "Local LLM • Preparing...";
            } else if (ev.event === "delta" && ev.token) {
              if (!streamStarted) {
                streamStarted = true;
                outEl.innerHTML = "";
                streamTextNode = document.createTextNode("");
                const cursorEl = document.createElement("span");
                cursorEl.className = "coach-cursor";
                outEl.appendChild(streamTextNode);
                outEl.appendChild(cursorEl);
                metaEl.innerText = "Local LLM • Typing...";
              }
              streamTextNode.nodeValue += ev.token;
              outEl.scrollTop = outEl.scrollHeight;
            } else if (ev.event === "done") {
              applyCoachFinal(ev);
            }
          }
        }
        if (!sawDone && mySeq === coachExplainSeq && (mode === "game" || reqFen === currentFen)) {
          if (streamTextNode && streamTextNode.nodeValue) {
            outEl.innerText = streamTextNode.nodeValue;
          }
        }
      } catch (e) {
        if (e && e.name === "AbortError") return;
        if (mySeq !== coachExplainSeq) return;
        outEl.innerText = "Failed to query Coach endpoint.";
      }
    }

    function openImportModal(tab="pgn") {
      document.getElementById("importModal").style.display = "flex";
      document.getElementById("fenImportInput").value = currentFen;
      document.getElementById("importPgnError").style.display = "none";
      document.getElementById("importFenError").style.display = "none";
      switchImportTab(tab);
    }

    function closeImportModal() {
      document.getElementById("importModal").style.display = "none";
    }

    function switchImportTab(tab) {
      const isPgn = tab === "pgn";
      document.getElementById("tabBtnPgn").className = isPgn ? "modal-tab active" : "modal-tab";
      document.getElementById("tabBtnFen").className = isPgn ? "modal-tab" : "modal-tab active";
      document.getElementById("tabBodyPgn").style.display = isPgn ? "flex" : "none";
      document.getElementById("tabBodyFen").style.display = isPgn ? "none" : "flex";
    }

    function handlePgnFileUpload(event) {
      const file = event.target.files && event.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = (e) => {
        document.getElementById("pgnImportTextarea").value = e.target.result || "";
      };
      reader.readAsText(file);
    }

    async function submitImportPgn() {
      const pgn = document.getElementById("pgnImportTextarea").value;
      const autoReview = document.getElementById("autoReviewAfterImport").checked;
      const errEl = document.getElementById("importPgnError");
      errEl.style.display = "none";
      const res = await fetch("/api/load_pgn", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ pgn, auto_review: autoReview })
      });
      const data = await res.json();
      if (data.success) {
        clearUserAnnotations();
        selectedSquare = null;
        cancelPromoModal();
        clearCoachArrows();
        closeImportModal();
        showToast(`Imported PGN (${data.moves_count} plies)`);
        if (autoReview) syncCoachToggleUi(true);
        fetchState(true);
      } else {
        errEl.innerText = data.error || "Invalid PGN.";
        errEl.style.display = "block";
      }
    }

    async function submitImportFen() {
      const fen = document.getElementById("fenImportInput").value.trim();
      const errEl = document.getElementById("importFenError");
      errEl.style.display = "none";
      const res = await fetch("/api/set_fen", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ fen })
      });
      const data = await res.json();
      if (data.success) {
        clearUserAnnotations();
        selectedSquare = null;
        cancelPromoModal();
        clearCoachArrows();
        closeImportModal();
        showToast("FEN position loaded!");
        fetchState(true);
      } else {
        errEl.innerText = "Invalid FEN string.";
        errEl.style.display = "block";
      }
    }

    // ----------------- Keyboard Shortcuts -----------------
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        if (pendingPromo) { cancelPromoModal(); return; }
        if (document.getElementById("importModal").style.display === "flex") { closeImportModal(); return; }
      }
      if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT" || e.target.tagName === "TEXTAREA") return;
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        navMove("prev");
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        navMove("next");
      } else if (e.key === "ArrowUp" || e.key === "Home") {
        e.preventDefault();
        navMove("first");
      } else if (e.key === "ArrowDown" || e.key === "End") {
        e.preventDefault();
        navMove("latest");
      } else if (e.key === " " || e.code === "Space") {
        if (currentMode === "analysis") {
          e.preventDefault();
          applyBestMove("mahix");
        }
      } else if (e.key === "f" || e.key === "F") {
        flipBoard();
      }
    });

    initBoard();
    fetchState(true);
    setInterval(() => fetchState(false), 200);
  </script>
</body>
</html>
"""

HTML_PAGE_BYTES = HTML_PAGE.replace(CSRF_PLACEHOLDER, MAHIX_CSRF_TOKEN).encode("utf-8")
PIECE_SVGS = {
    sym: chess.svg.piece(chess.Piece.from_symbol(sym), size=60).encode("utf-8")
    for sym in "PNBRQKpnbrqk"
}


def _sanitize_telemetry(raw: dict) -> dict:
    telem = dict(raw or {})
    if "best_move" in telem and telem["best_move"] is not None:
        bm = telem["best_move"]
        telem["best_move"] = bm.uci() if hasattr(bm, "uci") else str(bm)
    return telem


class ThreadedChessServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def finish_request(self, request, client_address):
        try:
            super().finish_request(request, client_address)
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, ConnectionError):
            pass

    def handle_error(self, request, client_address):
        exc_type, _, _ = sys.exc_info()
        if exc_type in (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, ConnectionError):
            return
        super().handle_error(request, client_address)


class ChessWebHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, format, *args):
        pass

    def handle(self):
        try:
            super().handle()
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, ConnectionError):
            pass

    def finish(self):
        try:
            super().finish()
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, ConnectionError):
            pass

    def _request_host_allowed(self) -> bool:
        host = (self.headers.get("Host") or "").strip().lower()
        if not host:
            return False
        hostname = host.split("%")[0]
        if hostname.startswith("["):
            end = hostname.find("]")
            name = hostname[1:end] if end != -1 else hostname
            port = ""
        elif ":" in hostname:
            name, port = hostname.rsplit(":", 1)
        else:
            name, port = hostname, ""
        if name not in ("127.0.0.1", "localhost", "::1"):
            return False
        if port and not port.isdigit():
            return False
        return True

    def _origin_allowed(self) -> bool:
        origin = (self.headers.get("Origin") or "").strip()
        if not origin:
            # Same-origin navigations / non-browser clients may omit Origin.
            # Require CSRF token instead for state-changing requests.
            return True
        try:
            parsed = urlparse(origin)
        except Exception:
            return False
        host = (parsed.hostname or "").lower()
        return host in ("127.0.0.1", "localhost", "::1")

    def _csrf_ok(self) -> bool:
        token = (self.headers.get(CSRF_HEADER) or "").strip()
        if not token:
            token = (self.headers.get("X-CSRF-Token") or "").strip()
        return bool(token) and secrets.compare_digest(token, MAHIX_CSRF_TOKEN)

    def _reject(self, code: int, message: str):
        try:
            payload = json.dumps({"success": False, "error": message}).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(payload)
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, ConnectionError):
            pass

    def _guard_request(self, *, require_csrf: bool) -> bool:
        if not self._request_host_allowed():
            self._reject(403, "Invalid Host header.")
            return False
        if not self._origin_allowed():
            self._reject(403, "Origin not allowed.")
            return False
        if require_csrf and not self._csrf_ok():
            self._reject(403, "Missing or invalid CSRF token.")
            return False
        return True

    def do_GET(self):
        try:
            if not self._guard_request(require_csrf=False):
                return
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/" or path == "/index.html":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(HTML_PAGE_BYTES)))
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(HTML_PAGE_BYTES)

            elif path.startswith("/api/pieces/"):
                piece_sym = path.split("/")[-1].replace(".svg", "")
                if piece_sym in PIECE_SVGS:
                    svg_data = PIECE_SVGS[piece_sym]
                    self.send_response(200)
                    self.send_header("Content-Type", "image/svg+xml")
                    self.send_header("Content-Length", str(len(svg_data)))
                    self.send_header("Cache-Control", "public, max-age=31536000, immutable")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(svg_data)
                else:
                    self.send_response(404)
                    self.end_headers()

            elif path == "/api/state":
                with controller.state_lock:
                    view_board = controller.get_view_board()
                    live_fen = controller.board.fen()
                    king_sq = view_board.king(view_board.turn)
                    king_str = chess.square_name(king_sq) if king_sq is not None else None
                    last_mv = controller.get_view_last_move()
                    history_snapshot = [
                        {"san": r.san, "move": r.move.uci(), "eval": r.eval_score}
                        for r in controller.history
                    ]
                    view_ply = controller.view_ply
                    status_text = controller.get_game_status_text()

                telem = _sanitize_telemetry(controller.last_telemetry)

                payload = {
                    "ui_version": "v12",
                    "fen": view_board.fen(),
                    "live_fen": live_fen,
                    "turn": "white" if view_board.turn == chess.WHITE else "black",
                    "is_searching": controller.is_searching,
                    "is_analyzing": controller.is_analyzing,
                    "game_mode": controller.game_mode,
                    "human_color": "white" if controller.human_color == chess.WHITE else "black",
                    "evaluator": controller.evaluator_type,
                    "engine_name": controller.mahix_runner.engine_id_name or "Mahix 2.4 (MN11 Native)",
                    "model_label": controller.get_model_label(),
                    "available_presets": controller.get_available_presets(),
                    "time_limit": controller.time_limit,
                    "max_depth": controller.max_depth,
                    "use_book": controller.use_book,
                    "infinite_analysis": controller.infinite_analysis,
                    "is_check": view_board.is_check(),
                    "king_square": king_str,
                    "is_game_over": view_board.is_game_over(),
                    "status_text": status_text,
                    "legal_moves": [m.uci() for m in view_board.legal_moves],
                    "last_move": {
                        "from": chess.square_name(last_mv.from_square),
                        "to": chess.square_name(last_mv.to_square),
                    } if last_mv else None,
                    "view_ply": view_ply,
                    "history_len": len(history_snapshot),
                    "history": history_snapshot,
                    "telemetry": telem,
                    "pgn_headers": controller.pgn_headers,
                    "coach_available": coach_service is not None,
                    "coach_enabled": bool(coach_service and coach_service.config.enabled),
                }
                self._send_json(payload)

            elif path == "/api/pgn":
                self._send_json({"pgn": controller.export_pgn()})

            elif path == "/api/coach/status":
                if coach_service is None:
                    self._send_json({"available": False})
                else:
                    qs = parse_qs(parsed.query)
                    check_llm = qs.get("check_llm", ["0"])[0] in ("1", "true", "yes")
                    self._send_json(
                        coach_service.get_status(
                            game_token=controller._game_token,
                            check_llm=check_llm,
                        )
                    )

            else:
                self.send_response(404)
                self.end_headers()
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, ConnectionError):
            pass

    def do_POST(self):
        try:
            if not self._guard_request(require_csrf=True):
                return
            parsed = urlparse(self.path)
            path = parsed.path
            body = self._read_json_body()
            if body is None:
                self._reject(415, "Content-Type must be application/json.")
                return

            if path == "/api/move":
                from_sq = body.get("from")
                to_sq = body.get("to")
                promo = body.get("promotion")
                uci_str = f"{from_sq}{to_sq}{promo if promo else ''}"

                try:
                    move = chess.Move.from_uci(uci_str)
                    target_board = controller.get_view_board()
                    is_cap = target_board.is_capture(move)
                    success = controller.make_human_move(move)
                    is_chk = controller.board.is_check()
                    self._send_json({"success": success, "is_capture": is_cap, "is_check": is_chk})
                except Exception as e:
                    self._send_json({"success": False, "error": str(e)})

            elif path == "/api/nav":
                action = body.get("action", "")
                ply = body.get("ply")
                if action == "first":
                    controller.goto_start()
                elif action == "prev":
                    controller.step_backward()
                elif action == "next":
                    controller.step_forward()
                elif action == "latest":
                    controller.goto_end()
                elif action == "ply" and ply is not None:
                    controller.goto_ply(int(ply))
                self._send_json({"success": True, "view_ply": controller.view_ply})

            elif path == "/api/apply_best_move":
                mv = controller.apply_best_move()
                self._send_json({"success": mv is not None, "move": mv.uci() if mv else None})

            elif path == "/api/toggle_analysis":
                paused = body.get("paused")
                if paused is not None:
                    controller.is_analyzing = not bool(paused)
                else:
                    controller.is_analyzing = not controller.is_analyzing
                if controller.is_analyzing:
                    controller.start_analysis()
                else:
                    controller.stop_search()
                self._send_json({"success": True, "is_analyzing": controller.is_analyzing})

            elif path == "/api/set_mode":
                mode = body.get("mode", "analysis")
                controller.set_mode(mode)
                self._send_json({"success": True, "game_mode": controller.game_mode})

            elif path == "/api/undo":
                success = controller.undo_move()
                self._send_json({"success": success})

            elif path == "/api/new_game":
                controller.new_game()
                self._send_json({"success": True})

            elif path == "/api/force_move":
                controller.trigger_engine_move()
                self._send_json({"success": True})

            elif path == "/api/set_fen":
                fen = body.get("fen", "")
                success = controller.set_fen(fen)
                self._send_json({"success": success})

            elif path == "/api/load_pgn":
                pgn_text = body.get("pgn", "")
                res = controller.load_pgn(pgn_text)
                if res.get("success") and body.get("auto_review") and coach_service is not None:
                    coach_service.set_enabled(True)
                    res["review"] = coach_service.start_review(controller)
                self._send_json(res)

            elif path == "/api/coach/config":
                if coach_service is None:
                    self._send_json({"available": False, "error": "Coach module is not installed."})
                else:
                    self._send_json(coach_service.update_config(body))

            elif path == "/api/coach/llm/browse":
                if coach_service is None or browse_for_llm_folder is None:
                    self._send_json({"available": False, "cancelled": True, "error": "Managed LLM runtime unavailable."})
                else:
                    chosen = browse_for_llm_folder(initial_dir=coach_service.config.llm_folder or None)
                    if not chosen:
                        self._send_json({"cancelled": True, **coach_service.get_status(check_llm=False)})
                    else:
                        status = coach_service.configure_llm_folder(chosen, auto_start=True, persist=True)
                        self._send_json({"cancelled": False, **status})

            elif path == "/api/coach/llm/folder":
                if coach_service is None:
                    self._send_json({"available": False, "error": "Coach module is not installed."})
                else:
                    action = str(body.get("action", "start")).lower()
                    if action == "stop":
                        self._send_json(coach_service.stop_managed_llm())
                    elif action == "scan":
                        folder = str(body.get("folder") or coach_service.config.llm_folder or "")
                        scan = scan_llm_folder(folder) if scan_llm_folder is not None else {"ok": False, "error": "Scanner unavailable."}
                        self._send_json({"scan": scan, **coach_service.get_status(check_llm=False)})
                    else:
                        folder = str(body.get("folder") or coach_service.config.llm_folder or "")
                        model_path = body.get("model_path")
                        self._send_json(
                            coach_service.configure_llm_folder(
                                folder,
                                model_path=model_path,
                                auto_start=True,
                                persist=True,
                            )
                        )

            elif path == "/api/coach/review":
                if coach_service is None:
                    self._send_json({"available": False, "error": "Coach module is not installed."})
                else:
                    action = body.get("action", "start")
                    if action == "cancel":
                        self._send_json(coach_service.cancel_review())
                    else:
                        self._send_json(coach_service.start_review(controller, preset=body.get("preset")))

            elif path == "/api/coach/explain":
                if coach_service is None:
                    self._send_json({"available": False, "ok": False, "text": "Coach module is not installed."})
                else:
                    mode = body.get("mode", "move")
                    use_llm = bool(body.get("use_llm", True))
                    ply_override = body.get("ply")
                    self._send_json(
                        coach_service.explain(
                            controller,
                            mode=mode,
                            use_llm=use_llm,
                            ply_override=ply_override,
                        )
                    )

            elif path == "/api/coach/explain_stream":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache, no-store")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("Connection", "close")
                self.end_headers()
                if coach_service is None:
                    err_ev = {"event": "done", "ok": False, "text": "Coach module is not installed.", "arrows": []}
                    self.wfile.write(f"data: {json.dumps(err_ev)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                else:
                    mode = body.get("mode", "move")
                    use_llm = bool(body.get("use_llm", True))
                    ply_override = body.get("ply")
                    try:
                        for ev in coach_service.explain_stream(
                            controller,
                            mode=mode,
                            use_llm=use_llm,
                            ply_override=ply_override,
                        ):
                            frame = f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8")
                            self.wfile.write(frame)
                            self.wfile.flush()
                    except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, ConnectionError, OSError):
                        pass

            elif path == "/api/settings":
                if "use_book" in body:
                    controller.use_book = bool(body["use_book"])
                if "time_limit" in body:
                    controller.time_limit = max(0.05, float(body["time_limit"]))
                if "depth_limit" in body:
                    d_lim = max(1, min(64, int(body["depth_limit"])))
                    controller.max_depth = d_lim
                if "infinite_analysis" in body:
                    controller.set_infinite_analysis(bool(body["infinite_analysis"]))

                mode = body.get("mode")
                if mode:
                    controller.set_mode(mode)

                evaluator = body.get("evaluator")
                if evaluator and evaluator != controller.evaluator_type:
                    controller.set_evaluator_config(evaluator)

                self._send_json({"success": True})

            else:
                self.send_response(404)
                self.end_headers()
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, ConnectionError):
            pass

    def _read_json_body(self):
        """Reads a JSON body. Returns None when Content-Type is missing/invalid (POST CSRF hardening)."""
        content_type = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        content_len = int(self.headers.get("Content-Length", 0) or 0)
        if content_len <= 0:
            # Allow empty JSON object only when Content-Type is explicitly JSON.
            if content_type == "application/json":
                return {}
            return None
        if content_type != "application/json":
            # Drain body to keep the connection usable, then reject.
            try:
                if content_len > 0:
                    self.rfile.read(content_len)
            except Exception:
                pass
            return None
        raw = self.rfile.read(content_len).decode("utf-8")
        try:
            parsed = json.loads(raw) if raw.strip() else {}
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}

    def _send_json(self, data: dict):
        try:
            resp = json.dumps(data).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(resp)
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, ConnectionError):
            pass


def find_available_port(start_port=8080, max_attempts=20):
    for port in range(start_port, start_port + max_attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return start_port


def main():
    parser = argparse.ArgumentParser(description="Mahix 2.4 Web Chess Arena & Analysis Board")
    parser.add_argument("--web", action="store_true", help="Launch Web GUI (default)")
    parser.add_argument("--port", type=int, default=8080, help="Local HTTP server port")
    parser.add_argument("--no-browser", action="store_true", help="Don't automatically open web browser")
    parser.add_argument("--coach", action="store_true", help="Enable optional Local-LLM Coach & Game Review panel")
    parser.add_argument("--coach-url", type=str, default=None, help="OpenAI-compatible local LLM base URL")
    parser.add_argument("--coach-model", type=str, default=None, help="Local open-weight LLM model name")
    parser.add_argument("--llm-folder", type=str, default=None, help="Folder containing llama-server and .gguf model to auto-start")
    args, _ = parser.parse_known_args()

    if coach_service is not None:
        updates = {}
        if args.coach:
            updates["enabled"] = True
        if args.coach_url:
            updates["base_url"] = args.coach_url
        if args.coach_model:
            updates["model"] = args.coach_model
        if updates:
            coach_service.update_config(updates)
        if args.llm_folder:
            coach_service.configure_llm_folder(args.llm_folder, auto_start=True, persist=True)

    port = find_available_port(args.port)
    server_address = ("127.0.0.1", port)
    httpd = ThreadedChessServer(server_address, ChessWebHandler)

    url = f"http://127.0.0.1:{port}"
    print("=" * 68)
    print(" Mahix 2.4 - Web Chess Arena & Analysis Board")
    print(f" -> {url}")
    print("=" * 68)
    print(f" * Engine : {os.path.basename(controller.mahix_runner.binary_path or 'mahix_uci.exe')} ({controller.get_model_label()})")
    print(" * Eval Bar: Mahix 2.4 (MHX) live 60 FPS")
    if coach_service is not None:
        print(f" * Coach  : Optional module ready (enabled={coach_service.config.enabled}, model={coach_service.config.model})")
    print("Press Ctrl+C to stop the server.")

    def on_eval_ready():
        controller._sync_evaluators(force_mahix=True)

    controller.load_evaluator_async(on_complete=on_eval_ready)

    if not args.no_browser:
        webbrowser.open(url)

    try:
        httpd.serve_forever()
    except (KeyboardInterrupt, SystemExit):
        print("\nShutting down Mahix Web Server...")
    finally:
        if coach_service is not None:
            coach_service.shutdown()
        controller.shutdown()
        try:
            httpd.shutdown()
        except Exception:
            pass
        httpd.server_close()


if __name__ == "__main__":
    main()
