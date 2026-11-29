#!/usr/bin/env python3
"""
Mahix 2.0 — Web Chess Arena & Dual-Eval Analysis Board.
Single-entry browser GUI powered by native C++20 Mahix 2.0 NNUE alongside
live Stockfish 19 analysis for dual evaluation bars and calibration telemetry.
Usage:
  python play.py [--port 8080] [--no-browser]
"""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import socket
import sys
from urllib.parse import urlparse
import webbrowser

import chess
import chess.svg

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from gui.engine_controller import EngineGameController

# Global controller instance for HTTP handlers
controller = EngineGameController()
controller.game_mode = "analysis"


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Mahix Chess Arena • Dual Eval (SF + Mahix)</title>
  <style>
    :root {
      --bg-dark: #0b1120;
      --bg-surface: #0f172a;
      --card-bg: #1e293b;
      --card-border: #334155;
      --accent: #38bdf8;
      --accent-hover: #0284c7;
      --accent-green: #10b981;
      --accent-green-hover: #059669;
      --text: #f8fafc;
      --text-dim: #94a3b8;
      --sq-light: #eeeed2;
      --sq-dark: #769656;
      --sq-highlight: rgba(247, 236, 114, 0.65);
      --sq-selected: rgba(56, 189, 248, 0.65);
      --sq-check: rgba(239, 68, 68, 0.8);
      --sq-annotated: rgba(245, 158, 11, 0.45);
    }
    * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
    body { background-color: var(--bg-dark); color: var(--text); min-height: 100vh; display: flex; flex-direction: column; }

    /* Header */
    header {
      background: #060a14;
      border-bottom: 1px solid var(--card-border);
      padding: 10px 24px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      flex-wrap: wrap;
    }
    .brand { display: flex; align-items: center; gap: 12px; }
    .brand h1 { font-size: 1.22rem; font-weight: 800; color: #fff; letter-spacing: -0.01em; }
    .brand-tag {
      font-size: 0.74rem;
      background: rgba(16, 185, 129, 0.16);
      border: 1px solid rgba(16, 185, 129, 0.45);
      color: #6ee7b7;
      padding: 3px 10px;
      border-radius: 9999px;
      font-weight: 700;
    }
    .header-modes { display: flex; gap: 8px; align-items: center; }
    .mode-pill {
      background: #1e293b;
      color: var(--text);
      border: 1px solid #334155;
      padding: 6px 14px;
      border-radius: 9999px;
      font-weight: 600;
      font-size: 0.82rem;
      cursor: pointer;
      transition: all 0.2s;
      display: inline-flex;
      align-items: center;
      gap: 6px;
    }
    .mode-pill:hover { background: #334155; }
    .mode-pill.active-analysis { background: #059669; color: #fff; border-color: #34d399; box-shadow: 0 0 12px rgba(16, 185, 129, 0.35); }
    .mode-pill.active-play { background: #0284c7; color: #fff; border-color: #38bdf8; box-shadow: 0 0 12px rgba(56, 189, 248, 0.35); }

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

    /* Left Arena: Dual Eval Bars + Board Column */
    .arena { display: flex; gap: 14px; align-items: flex-start; }

    /* Dual Eval Bar Column (SF + Mahix) */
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
    .dual-eval-headers { height: 26px; }
    .dual-eval-footers { height: 26px; }
    .eval-col-label {
      width: 34px;
      text-align: center;
      font-size: 0.7rem;
      font-weight: 800;
      letter-spacing: 0.04em;
      padding: 3px 0;
      border-radius: 5px;
      border: 1px solid transparent;
    }
    .eval-label-sf {
      color: #7dd3fc;
      background: rgba(56, 189, 248, 0.14);
      border-color: rgba(56, 189, 248, 0.4);
    }
    .eval-label-mhx {
      color: #6ee7b7;
      background: rgba(16, 185, 129, 0.14);
      border-color: rgba(16, 185, 129, 0.4);
    }
    .eval-bar-readout {
      width: 34px;
      text-align: center;
      font-size: 0.68rem;
      font-weight: 700;
      color: var(--text-dim);
      font-variant-numeric: tabular-nums;
      white-space: nowrap;
    }

    .eval-container {
      width: 34px;
      height: 560px;
      background: #1e293b;
      border-radius: 8px;
      overflow: hidden;
      position: relative;
      display: flex;
      flex-direction: column;
      border: 1px solid var(--card-border);
      box-shadow: 0 6px 16px rgba(0, 0, 0, 0.45);
      transition: opacity 0.2s ease, border-color 0.2s ease;
    }
    .eval-container.sf-bar { border-color: rgba(56, 189, 248, 0.5); }
    .eval-container.mhx-bar { border-color: rgba(16, 185, 129, 0.5); }
    .eval-container.flipped { flex-direction: column-reverse; }
    .eval-container.disabled { opacity: 0.35; filter: grayscale(0.6); }

    .eval-midline {
      position: absolute;
      top: 50%;
      left: 0;
      width: 100%;
      height: 1px;
      background: rgba(148, 163, 184, 0.55);
      z-index: 3;
      pointer-events: none;
    }
    .eval-fill-black {
      background: #090d16;
      width: 100%;
      height: 50%;
    }
    .eval-fill-white {
      background: #f1f5f9;
      width: 100%;
      flex: 1;
    }
    .eval-score-text {
      position: absolute;
      width: 100%;
      text-align: center;
      font-size: 0.66rem;
      font-weight: 800;
      z-index: 4;
      user-select: none;
      letter-spacing: -0.02em;
      pointer-events: none;
      font-variant-numeric: tabular-nums;
    }
    .eval-text-top { top: 6px; color: #f8fafc; }
    .eval-text-bottom { bottom: 6px; color: #090d16; }
    .eval-container.flipped .eval-text-top { color: #090d16; }
    .eval-container.flipped .eval-text-bottom { color: #f8fafc; }

    /* Chessboard Column */
    .board-wrapper { display: flex; flex-direction: column; gap: 6px; width: 560px; }
    .player-plate {
      height: 26px;
      background: var(--card-bg);
      border: 1px solid var(--card-border);
      border-radius: 6px;
      padding: 0 10px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 0.79rem;
    }
    .player-plate.active-turn {
      border-color: rgba(16, 185, 129, 0.55);
      box-shadow: inset 3px 0 0 #10b981;
    }
    .player-name { font-weight: 700; display: flex; align-items: center; gap: 6px; }
    .player-color-swatch {
      width: 10px;
      height: 10px;
      border-radius: 3px;
      border: 1px solid #64748b;
      display: inline-block;
    }
    .swatch-white { background: #f8fafc; }
    .swatch-black { background: #090d16; }
    .player-captured {
      display: flex;
      align-items: center;
      gap: 6px;
      color: var(--text-dim);
      font-size: 0.84rem;
      letter-spacing: -0.04em;
    }
    .mat-adv {
      color: #6ee7b7;
      font-size: 0.72rem;
      font-weight: 800;
      letter-spacing: 0;
      background: rgba(16, 185, 129, 0.14);
      padding: 1px 5px;
      border-radius: 4px;
    }

    #boardContainer {
      position: relative;
      width: 560px;
      height: 560px;
      border-radius: 8px;
      overflow: hidden;
      box-shadow: 0 10px 30px -5px rgba(0, 0, 0, 0.65);
      user-select: none;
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
      width: 22px;
      height: 22px;
      min-width: 22px;
      min-height: 22px;
      aspect-ratio: 1 / 1;
      background: rgba(15, 23, 42, 0.38);
      border-radius: 50%;
      pointer-events: none;
      z-index: 4;
      box-sizing: border-box;
      flex-shrink: 0;
      box-shadow: 0 1px 3px rgba(0, 0, 0, 0.25);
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
      border: 5px solid rgba(239, 68, 68, 0.85);
      border-radius: 50%;
      pointer-events: none;
      z-index: 4;
      flex-shrink: 0;
      box-shadow: 0 0 10px rgba(239, 68, 68, 0.35);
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
      filter: drop-shadow(0 8px 16px rgba(0, 0, 0, 0.65));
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
    #promoModal { position: absolute; inset: 0; background: rgba(15, 23, 42, 0.85); display: none; justify-content: center; align-items: center; z-index: 30; border-radius: 8px; }
    .promo-card { background: #1e293b; border: 1px solid var(--card-border); padding: 16px; border-radius: 10px; text-align: center; }
    .promo-pieces { display: flex; gap: 12px; margin-top: 12px; }
    .promo-btn { width: 64px; height: 64px; background: #0f172a; border: 1px solid #334155; border-radius: 8px; cursor: pointer; padding: 6px; }
    .promo-btn:hover { background: #0284c7; }

    /* History Navigation & Status */
    .nav-bar {
      background: var(--card-bg);
      border: 1px solid var(--card-border);
      padding: 6px 10px;
      border-radius: 6px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
    }
    .nav-btn-group { display: flex; gap: 4px; }
    .nav-btn {
      background: #334155;
      color: #fff;
      border: none;
      padding: 5px 11px;
      border-radius: 5px;
      font-size: 0.84rem;
      font-weight: 700;
      cursor: pointer;
      transition: background 0.15s;
    }
    .nav-btn:hover { background: #475569; }
    .nav-info { font-size: 0.8rem; font-weight: 600; color: var(--accent); }
    .nav-actions { display: flex; gap: 6px; }

    .status-strip {
      background: var(--card-bg);
      border: 1px solid var(--card-border);
      padding: 7px 12px;
      border-radius: 6px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 0.84rem;
      font-weight: 600;
      color: var(--text);
      gap: 10px;
    }
    .pulse-dot { display: inline-block; width: 9px; height: 9px; background: #10b981; border-radius: 50%; margin-right: 7px; }
    .pulse-dot.thinking { background: #f59e0b; animation: pulse 1s infinite; }
    .pulse-dot.paused { background: #64748b; }
    @keyframes pulse { 0% { transform: scale(0.95); opacity: 0.7; } 50% { transform: scale(1.25); opacity: 1; } 100% { transform: scale(0.95); opacity: 0.7; } }
    .status-right { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    .toggle-label { font-size: 0.76rem; color: var(--text-dim); display: flex; align-items: center; gap: 4px; cursor: pointer; user-select: none; }

    /* Right Sidebar */
    .sidebar { width: 455px; display: flex; flex-direction: column; gap: 10px; }
    .card { background: var(--card-bg); border: 1px solid var(--card-border); border-radius: 8px; padding: 11px 13px; }
    .card-title { font-size: 0.76rem; text-transform: uppercase; font-weight: 700; color: var(--accent); margin-bottom: 7px; letter-spacing: 0.05em; display: flex; justify-content: space-between; align-items: center; }

    /* Buttons */
    .btn-row { display: flex; gap: 6px; flex-wrap: wrap; }
    button { background: #334155; color: var(--text); border: none; padding: 6px 11px; border-radius: 6px; font-weight: 600; font-size: 0.8rem; cursor: pointer; transition: background 0.15s; display: inline-flex; align-items: center; gap: 5px; }
    button:hover { background: #475569; }
    button.primary { background: #0284c7; }
    button.primary:hover { background: #0369a1; }
    button.success { background: #059669; }
    button.success:hover { background: #047857; }
    button.warning { background: #d97706; }
    button.warning:hover { background: #b45309; }

    /* Dual Engine Analysis HUD */
    .hud-card { background: var(--card-bg); border: 1px solid var(--card-border); border-radius: 8px; padding: 11px 13px; display: flex; flex-direction: column; gap: 8px; }
    .engine-panel {
      background: #0f172a;
      border: 1px solid #1e293b;
      border-radius: 6px;
      padding: 8px 10px;
      display: flex;
      flex-direction: column;
      gap: 5px;
    }
    .engine-panel.mahix-panel { border-left: 3px solid #10b981; }
    .engine-panel.sf-panel { border-left: 3px solid #38bdf8; }
    .engine-panel.disabled-panel { opacity: 0.55; }

    .hud-header { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
    .engine-title-wrap { display: flex; align-items: center; gap: 6px; font-size: 0.78rem; font-weight: 800; color: #f8fafc; }
    .engine-dot { width: 7px; height: 7px; border-radius: 50%; background: #475569; display: inline-block; }
    .engine-dot.active-mhx { background: #10b981; box-shadow: 0 0 6px #10b981; }
    .engine-dot.active-sf { background: #38bdf8; box-shadow: 0 0 6px #38bdf8; }
    .engine-dot.busy { animation: pulse 0.9s infinite; }

    .engine-badge {
      background: rgba(16, 185, 129, 0.16);
      border: 1px solid rgba(16, 185, 129, 0.35);
      color: #6ee7b7;
      font-size: 0.69rem;
      font-weight: 700;
      padding: 2px 7px;
      border-radius: 9999px;
      white-space: nowrap;
    }
    .sf-badge {
      background: rgba(56, 189, 248, 0.16);
      border: 1px solid rgba(56, 189, 248, 0.35);
      color: #7dd3fc;
      font-size: 0.69rem;
      font-weight: 700;
      padding: 2px 7px;
      border-radius: 9999px;
      white-space: nowrap;
    }
    .sf-toggle-btn {
      font-size: 0.68rem;
      padding: 2px 7px;
      border-radius: 9999px;
      background: rgba(56, 189, 248, 0.22);
      border: 1px solid rgba(56, 189, 248, 0.5);
      color: #e0f2fe;
      font-weight: 700;
    }
    .sf-toggle-btn.off {
      background: #1e293b;
      border-color: #475569;
      color: var(--text-dim);
    }

    .hud-main {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }
    .hud-score-col { display: flex; align-items: center; gap: 7px; }
    .hud-eval {
      font-size: 1.32rem;
      font-weight: 800;
      color: #fff;
      font-variant-numeric: tabular-nums;
      line-height: 1;
      min-width: 58px;
    }
    .hud-winprob {
      font-size: 0.71rem;
      font-weight: 700;
      color: #6ee7b7;
      background: rgba(16, 185, 129, 0.14);
      padding: 2px 6px;
      border-radius: 4px;
      font-variant-numeric: tabular-nums;
    }
    .hud-winprob.sf-wp {
      color: #7dd3fc;
      background: rgba(56, 189, 248, 0.14);
    }
    .hud-metrics { display: flex; gap: 5px; font-size: 0.7rem; font-weight: 600; flex-wrap: wrap; justify-content: flex-end; }
    .hud-metric-pill {
      background: #1e293b;
      padding: 2px 6px;
      border-radius: 4px;
      color: var(--text-dim);
      font-variant-numeric: tabular-nums;
    }
    .hud-line {
      display: flex;
      align-items: flex-start;
      gap: 7px;
      font-size: 0.79rem;
      min-height: 24px;
    }
    .hud-line-best {
      color: #6ee7b7;
      font-weight: 700;
      white-space: nowrap;
      background: rgba(16, 185, 129, 0.14);
      padding: 1px 6px;
      border-radius: 4px;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 0.8rem;
      cursor: pointer;
    }
    .hud-line-best:hover { background: rgba(16, 185, 129, 0.28); }
    .hud-line-best.sf-best {
      color: #7dd3fc;
      background: rgba(56, 189, 248, 0.14);
    }
    .hud-line-best.sf-best:hover { background: rgba(56, 189, 248, 0.28); }
    .hud-line-pv {
      color: var(--text-dim);
      word-break: break-word;
      line-height: 1.32;
      flex: 1;
    }

    /* Calibration Delta Strip */
    .eval-delta-bar {
      display: flex;
      justify-content: space-between;
      align-items: center;
      background: #0f172a;
      border: 1px solid #1e293b;
      border-radius: 6px;
      padding: 5px 10px;
      font-size: 0.74rem;
      font-weight: 600;
      color: var(--text-dim);
    }
    .delta-pill {
      padding: 1px 7px;
      border-radius: 9999px;
      font-weight: 700;
      font-variant-numeric: tabular-nums;
    }
    .delta-aligned { background: rgba(16, 185, 129, 0.18); color: #6ee7b7; }
    .delta-moderate { background: rgba(245, 158, 11, 0.18); color: #fcd34d; }
    .delta-divergent { background: rgba(239, 68, 68, 0.18); color: #fca5a5; }
    .delta-muted { background: #1e293b; color: #94a3b8; }

    /* Move History Table */
    .history-box { height: 120px; overflow-y: auto; background: #0f172a; border-radius: 6px; padding: 2px; font-size: 0.8rem; }
    table { width: 100%; border-collapse: collapse; }
    th { text-align: left; padding: 4px 8px; color: var(--text-dim); font-size: 0.71rem; border-bottom: 1px solid var(--card-border); }
    td { padding: 3px 8px; }
    .history-ply { cursor: pointer; border-radius: 4px; padding: 2px 5px; display: inline-block; width: 88%; }
    .history-ply:hover { background: #334155; }
    .active-ply { background: #0284c7 !important; color: #fff !important; font-weight: 700; }
    tr:nth-child(even) { background: rgba(255,255,255,0.015); }

    /* Settings Form */
    .settings-grid { display: grid; grid-template-columns: 88px 1fr; gap: 7px; align-items: center; font-size: 0.8rem; }
    select, input[type=range] { width: 100%; background: #0f172a; color: #fff; border: 1px solid var(--card-border); padding: 5px 8px; border-radius: 6px; outline: none; font-size: 0.8rem; }
    .slider-container { display: flex; align-items: center; gap: 8px; }
    .settings-checks { display: flex; gap: 14px; align-items: center; margin-top: 8px; padding-top: 6px; border-top: 1px solid #334155; }

    /* Toast */
    #toastBanner {
      position: fixed;
      bottom: 20px;
      right: 20px;
      background: #0f172a;
      border: 1px solid #38bdf8;
      color: #f8fafc;
      padding: 8px 14px;
      border-radius: 8px;
      font-size: 0.82rem;
      font-weight: 600;
      box-shadow: 0 8px 24px rgba(0, 0, 0, 0.55);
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
      <h1>Mahix Chess Arena</h1>
      <span class="brand-tag" id="headerModelBadge">Mahix 2.0 • Latest NNUE • Dual SF 19</span>
    </div>
    <div class="header-modes">
      <button id="pillAnalysis" class="mode-pill active-analysis" onclick="switchMode('analysis')">🔍 Analysis Board</button>
      <button id="pillPlay" class="mode-pill" onclick="switchMode('human_vs_engine')">⚔️ Play vs Mahix</button>
    </div>
  </header>

  <main>
    <div class="arena">
      <!-- Side-by-Side Dual Eval Bars: SF + Mahix -->
      <div class="dual-eval-col">
        <div class="dual-eval-row dual-eval-headers">
          <div class="eval-col-label eval-label-sf" title="Stockfish 19 Reference Evaluation">SF</div>
          <div class="eval-col-label eval-label-mhx" title="Mahix 2.0 Evaluation">MHX</div>
        </div>

        <div class="dual-eval-row">
          <!-- Stockfish 19 Eval Bar -->
          <div class="eval-container sf-bar" id="sfEvalContainer" title="Stockfish 19 Evaluation">
            <div class="eval-midline"></div>
            <div class="eval-score-text eval-text-top" id="sfEvalScoreTop"></div>
            <div class="eval-fill-black" id="sfEvalBlack"></div>
            <div class="eval-fill-white" id="sfEvalWhite"></div>
            <div class="eval-score-text eval-text-bottom" id="sfEvalScoreBottom">+0.0</div>
          </div>

          <!-- Mahix 2.0 Eval Bar -->
          <div class="eval-container mhx-bar" id="evalContainer" title="Mahix 2.0 Evaluation">
            <div class="eval-midline"></div>
            <div class="eval-score-text eval-text-top" id="evalScoreTop"></div>
            <div class="eval-fill-black" id="evalBlack"></div>
            <div class="eval-fill-white" id="evalWhite"></div>
            <div class="eval-score-text eval-text-bottom" id="evalScoreBottom">+0.0</div>
          </div>
        </div>

        <div class="dual-eval-row dual-eval-footers">
          <div class="eval-bar-readout" id="sfBarReadout">d0</div>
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
                <path d="M0,0 L0,6 L6,3 z" fill="#10b981" />
              </marker>
              <marker id="arrow-sf" markerWidth="6" markerHeight="6" refX="4" refY="3" orient="auto" markerUnits="strokeWidth">
                <path d="M0,0 L0,6 L6,3 z" fill="#38bdf8" />
              </marker>
              <marker id="arrow-user" markerWidth="6" markerHeight="6" refX="4" refY="3" orient="auto" markerUnits="strokeWidth">
                <path d="M0,0 L0,6 L6,3 z" fill="#f59e0b" />
              </marker>
            </defs>
            <g id="userArrowsGroup"></g>
            <g id="sfArrowsGroup"></g>
            <g id="engineArrowsGroup"></g>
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
            <button class="nav-btn" onclick="navMove('first')" title="Start of Game (Up / Home)">|◀</button>
            <button class="nav-btn" onclick="navMove('prev')" title="Previous Move (Left Arrow)">◀</button>
            <button class="nav-btn" onclick="navMove('next')" title="Next Move (Right Arrow)">▶</button>
            <button class="nav-btn" onclick="navMove('latest')" title="Latest Move (Down / End)">▶|</button>
          </div>
          <div class="nav-info" id="navPlyText">Live Position</div>
          <div class="nav-actions">
            <button class="success" id="btnPlayBest" onclick="applyBestMove('mahix')" title="Play Mahix best move (Space)">▶ Play Best</button>
            <button id="btnPauseResume" onclick="toggleAnalysisPause()">⏸ Pause</button>
          </div>
        </div>

        <!-- Status & Arrow Toggle Strip -->
        <div class="status-strip">
          <div><span class="pulse-dot" id="pulseDot"></span><span id="statusText">Initializing Mahix &amp; Stockfish...</span></div>
          <div class="status-right">
            <label class="toggle-label"><input type="checkbox" id="showArrowsCheck" checked onchange="renderArrows()"> Mahix Arrow</label>
            <label class="toggle-label"><input type="checkbox" id="showSfArrowCheck" onchange="renderArrows()"> SF Arrow</label>
            <button id="soundToggleBtn" onclick="toggleSound()">🔊 Sound</button>
          </div>
        </div>
      </div>
    </div>

    <!-- Right Sidebar -->
    <div class="sidebar">
      <!-- 1. Dual Engine Analysis HUD -->
      <div class="card hud-card">
        <!-- Mahix 2.0 Panel -->
        <div class="engine-panel mahix-panel">
          <div class="hud-header">
            <div class="engine-title-wrap">
              <span class="engine-dot active-mhx" id="mhxDot"></span>
              <span>Mahix 2.0</span>
            </div>
            <span class="engine-badge" id="engineBadge">⭐ Gen-9 MNN7</span>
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

        <!-- Stockfish 19 Panel -->
        <div class="engine-panel sf-panel" id="sfPanel">
          <div class="hud-header">
            <div class="engine-title-wrap">
              <span class="engine-dot active-sf" id="sfDot"></span>
              <span>Stockfish 19</span>
            </div>
            <div style="display:flex; align-items:center; gap:6px;">
              <span class="sf-badge" id="sfBadge">Reference</span>
              <button class="sf-toggle-btn" id="btnToggleSf" onclick="toggleSf()">ON</button>
            </div>
          </div>
          <div class="hud-main">
            <div class="hud-score-col">
              <div class="hud-eval" id="sfEval">+0.00</div>
              <div class="hud-winprob sf-wp" id="sfWinProb">50.0% W</div>
            </div>
            <div class="hud-metrics">
              <span class="hud-metric-pill" id="sfDepth">d0</span>
              <span class="hud-metric-pill" id="sfNps">0 kN/s</span>
            </div>
          </div>
          <div class="hud-line">
            <span class="hud-line-best sf-best" id="sfBestMove" title="Click to play Stockfish best move" onclick="applyBestMove('sf')">—</span>
            <span class="hud-line-pv" id="sfPv">—</span>
          </div>
        </div>

        <!-- Calibration Delta Strip -->
        <div class="eval-delta-bar" id="evalDeltaBar">
          <span>Calibration: <span class="delta-pill delta-muted" id="evalDeltaPill">Δ —</span></span>
          <span id="moveAgreePill" style="color:var(--text-dim);">—</span>
        </div>
      </div>

      <!-- 2. Move History -->
      <div class="card" style="display:flex; flex-direction:column; height: 158px;">
        <div class="card-title">Move History</div>
        <div class="history-box" id="historyBox" style="flex:1;">
          <table>
            <thead><tr><th style="width:36px;">#</th><th>White</th><th>Black</th></tr></thead>
            <tbody id="historyTbody"></tbody>
          </table>
        </div>
      </div>

      <!-- 3. Actions & Tools -->
      <div class="card">
        <div class="btn-row" style="margin-bottom:6px;">
          <button class="primary" onclick="newGame()">★ New Game</button>
          <button onclick="undoMove()">⟲ Takeback</button>
          <button onclick="flipBoard()">⇄ Flip Board</button>
          <button class="warning" onclick="forceMove()">⚡ Move Now</button>
        </div>
        <div class="btn-row">
          <button onclick="copyFen()" style="background:#0f172a; font-size:0.74rem; padding:4px 8px;">📋 Copy FEN</button>
          <button onclick="promptLoadFen()" style="background:#0f172a; font-size:0.74rem; padding:4px 8px;">📥 Load FEN</button>
          <button onclick="copyPgn()" style="background:#0f172a; font-size:0.74rem; padding:4px 8px;">📜 Copy PGN</button>
        </div>
      </div>

      <!-- 4. Engine & Match Settings -->
      <div class="card">
        <div class="card-title">Engine &amp; Match Settings</div>
        <div class="settings-grid">
          <div>Model:</div>
          <select id="evaluatorSelect" onchange="updateSettings()">
            <option value="frontier_nnue" selected>⭐ Gen-9 MNN7 (Latest • 2792 Elo)</option>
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

  <script>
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
    let lastSfTelemetry = null;
    let sfEnabled = true;
    let sfAvailable = true;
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
      document.getElementById("soundToggleBtn").innerText = soundEnabled ? "🔊 Sound" : "🔇 Muted";
    }

    // ----------------- Dual 60 FPS Eval Bars (SF + Mahix) -----------------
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
      },
      sf: {
        currentWhitePct: 50.0,
        targetWhitePct: 50.0,
        evalWhite: 0.0,
        isMate: false,
        mateMoves: 0,
        enabled: true,
        containerId: "sfEvalContainer",
        blackId: "sfEvalBlack",
        topId: "sfEvalScoreTop",
        botId: "sfEvalScoreBottom",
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

    function dualEvalBarLerpLoop() {
      for (const key of ["sf", "mahix"]) {
        const b = evalBars[key];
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
      }
      requestAnimationFrame(dualEvalBarLerpLoop);
    }
    requestAnimationFrame(dualEvalBarLerpLoop);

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
    const CAP_SYMBOLS_WHITE = { Q: "♕", R: "♖", B: "♗", N: "♘", P: "♙" };
    const CAP_SYMBOLS_BLACK = { q: "♛", r: "♜", b: "♝", n: "♞", p: "♟" };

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
      let whiteCapturedHtml = "";
      for (const p of ["q", "r", "b", "n", "p"]) {
        const miss = Math.max(0, (START_COUNTS[p] || 0) - (counts[p] || 0));
        if (miss > 0) whiteCapturedHtml += CAP_SYMBOLS_BLACK[p].repeat(miss) + " ";
      }
      let blackCapturedHtml = "";
      for (const p of ["Q", "R", "B", "N", "P"]) {
        const miss = Math.max(0, (START_COUNTS[p] || 0) - (counts[p] || 0));
        if (miss > 0) blackCapturedHtml += CAP_SYMBOLS_WHITE[p].repeat(miss) + " ";
      }

      const matDiff = whiteMat - blackMat;
      if (matDiff > 0) whiteCapturedHtml += `<span class="mat-adv">+${matDiff}</span>`;
      else if (matDiff < 0) blackCapturedHtml += `<span class="mat-adv">+${Math.abs(matDiff)}</span>`;

      const modelTag = data.model_label || "Gen-9 MNN7";
      let whiteName = "White";
      let blackName = "Black";
      if (data.game_mode === "human_vs_engine") {
        whiteName = "You (White)";
        blackName = `Mahix 2.0 (${modelTag})`;
      } else if (data.game_mode === "engine_vs_human") {
        whiteName = `Mahix 2.0 (${modelTag})`;
        blackName = "You (Black)";
      } else if (data.game_mode === "engine_vs_engine") {
        whiteName = `Mahix 2.0 (${modelTag})`;
        blackName = `Mahix 2.0 (${modelTag})`;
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

    // ----------------- State Polling & Rendering -----------------
    const CLIENT_UI_VERSION = "v3";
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
      sfEnabled = !!data.sf_enabled;
      sfAvailable = data.sf_available !== false;
      legalMoves = data.legal_moves || [];
      lastTelemetry = data.telemetry || {};
      lastSfTelemetry = data.sf_telemetry || {};

      // Header Model Tag & Mode Sync
      const modelTag = data.model_label || "Gen-9 MNN7";
      const headerTag = document.getElementById("headerModelBadge");
      if (headerTag) {
        headerTag.innerText = `Mahix 2.0 • ${modelTag} • Dual SF 19`;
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
            opt.innerText = (p.id === "frontier_nnue" ? "⭐ " : "") + p.label;
            evalSelect.appendChild(opt);
          });
          presetsLoadedKey = newKey;
        }
        if (evalSelect && data.evaluator && evalSelect.value !== data.evaluator && document.activeElement !== evalSelect) {
          evalSelect.value = data.evaluator;
        }
      }

      const badge = document.getElementById("engineBadge");
      if (badge) badge.innerText = `⭐ ${modelTag}`;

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
      if (btnPause) btnPause.innerText = isAnalyzing ? "⏸ Pause" : "▶ Resume";

      document.getElementById("mhxDot").className = "engine-dot active-mhx" + (isSearching ? " busy" : "");
      document.getElementById("sfDot").className = "engine-dot" + (sfEnabled ? " active-sf" + (data.is_sf_searching ? " busy" : "") : "");

      // Render Mahix 2.0 HUD & Eval Bar
      const mhx = formatEvalPanel(lastTelemetry);
      document.getElementById("telemEval").innerText = mhx.evalText;
      document.getElementById("telemWinProb").innerText = `${mhx.winProb.toFixed(1)}% W`;
      document.getElementById("telemDepth").innerText = mhx.depthText;
      document.getElementById("telemNps").innerText = mhx.npsText;
      document.getElementById("telemBestMove").innerText = mhx.bestUci || "—";
      document.getElementById("telemPv").innerText = mhx.pvText;
      document.getElementById("mhxBarReadout").innerText = formatBarText(mhx.evalW, mhx.isMate, mhx.mateMoves);
      updateBarTarget("mahix", mhx.evalW, mhx.isMate, mhx.mateMoves, true);

      // Render Stockfish 19 HUD & Eval Bar
      const sfActive = sfAvailable && sfEnabled;
      const sfPanel = document.getElementById("sfPanel");
      const sfToggleBtn = document.getElementById("btnToggleSf");
      if (sfPanel) sfPanel.classList.toggle("disabled-panel", !sfActive);
      if (sfToggleBtn) {
        sfToggleBtn.innerText = !sfAvailable ? "N/A" : (sfEnabled ? "ON" : "OFF");
        sfToggleBtn.classList.toggle("off", !sfActive);
      }

      if (sfActive) {
        const sf = formatEvalPanel(lastSfTelemetry);
        document.getElementById("sfEval").innerText = sf.evalText;
        document.getElementById("sfWinProb").innerText = `${sf.winProb.toFixed(1)}% W`;
        document.getElementById("sfDepth").innerText = sf.depthText;
        document.getElementById("sfNps").innerText = sf.npsText;
        document.getElementById("sfBestMove").innerText = sf.bestUci || "—";
        document.getElementById("sfPv").innerText = sf.pvText;
        document.getElementById("sfBarReadout").innerText = formatBarText(sf.evalW, sf.isMate, sf.mateMoves);
        updateBarTarget("sf", sf.evalW, sf.isMate, sf.mateMoves, true);
      } else {
        document.getElementById("sfEval").innerText = "OFF";
        document.getElementById("sfWinProb").innerText = "—";
        document.getElementById("sfDepth").innerText = "d0";
        document.getElementById("sfNps").innerText = "—";
        document.getElementById("sfBestMove").innerText = "—";
        document.getElementById("sfPv").innerText = sfAvailable ? "Stockfish paused" : "Stockfish binary not found";
        document.getElementById("sfBarReadout").innerText = "OFF";
        updateBarTarget("sf", 0.0, false, 0, false);
      }

      // Calibration Delta & Move Agreement
      const deltaPill = document.getElementById("evalDeltaPill");
      const agreePill = document.getElementById("moveAgreePill");
      if (!sfActive) {
        deltaPill.className = "delta-pill delta-muted";
        deltaPill.innerText = "SF OFF";
        agreePill.innerText = "";
      } else if (data.eval_diff !== null && data.eval_diff !== undefined) {
        const d = data.eval_diff;
        const absD = Math.abs(d);
        deltaPill.innerText = `Δ ${(d > 0 ? "+" : "")}${d.toFixed(2)}`;
        if (absD <= 0.40) deltaPill.className = "delta-pill delta-aligned";
        else if (absD <= 1.25) deltaPill.className = "delta-pill delta-moderate";
        else deltaPill.className = "delta-pill delta-divergent";

        const mBest = lastTelemetry.fen === currentFen ? (lastTelemetry.best_move_uci || "") : "";
        const sBest = lastSfTelemetry.fen === currentFen ? (lastSfTelemetry.best_move_uci || "") : "";
        if (mBest && sBest) {
          if (mBest === sBest) {
            agreePill.innerText = `✓ Agree (${mBest})`;
            agreePill.style.color = "#6ee7b7";
          } else {
            agreePill.innerText = `≠ ${mBest} vs ${sBest}`;
            agreePill.style.color = "#fbbf24";
          }
        } else {
          agreePill.innerText = "Evaluating...";
          agreePill.style.color = "var(--text-dim)";
        }
      } else {
        deltaPill.className = "delta-pill delta-muted";
        deltaPill.innerText = "Δ —";
        agreePill.innerText = data.is_game_over ? "Game Over" : "Syncing...";
        agreePill.style.color = "var(--text-dim)";
      }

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
      const hKey = `${history.length}:${data.view_ply}:${history.length ? history[history.length - 1].move : ""}`;
      if (hKey !== lastHistoryKey) {
        lastHistoryKey = hKey;
        renderHistory(history, data.view_ply, data.history_len);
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

        const wActive = (viewPly === wPly) || (viewPly === null && i === history.length - 1 && history.length % 2 === 1);
        const bActive = (viewPly === bPly) || (viewPly === null && i + 1 === history.length - 1);

        tr.innerHTML = `
          <td style="color:var(--text-dim); font-weight:700;">${moveNum}.</td>
          <td><span class="history-ply ${wActive ? 'active-ply' : ''}" onclick="navMove('ply', ${wPly})">${wRecord ? wRecord.san : ''}</span></td>
          <td><span class="history-ply ${bActive ? 'active-ply' : ''}" onclick="${bRecord ? `navMove('ply', ${bPly})` : ''}">${bRecord ? bRecord.san : ''}</span></td>
        `;
        tbody.appendChild(tr);
      }

      const navInfo = document.getElementById("navPlyText");
      if (viewPly === null || viewPly >= totalPlies) {
        navInfo.innerText = "Live Position";
        navInfo.style.color = "var(--accent)";
      } else {
        navInfo.innerText = `Move ${viewPly} / ${totalPlies}`;
        navInfo.style.color = "var(--accent-green)";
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
      const sfGroup = document.getElementById("sfArrowsGroup");
      const userGroup = document.getElementById("userArrowsGroup");
      engineGroup.innerHTML = "";
      sfGroup.innerHTML = "";
      userGroup.innerHTML = "";

      // 1. User right-click annotations
      userAnnotations.forEach(annot => {
        const arrow = createArrowElement(annot.from, annot.to, "#f59e0b", "url(#arrow-user)", 7.5, 0.85);
        if (arrow) userGroup.appendChild(arrow);
      });

      const showMhx = document.getElementById("showArrowsCheck").checked;
      const showSf = document.getElementById("showSfArrowCheck").checked;

      // 2. Stockfish best move arrow (only for current side to move)
      const sfBest = lastSfTelemetry ? (lastSfTelemetry.best_move_uci || (lastSfTelemetry.pv && lastSfTelemetry.pv[0])) : null;
      if (showSf && sfEnabled && isValidArrowMove(lastSfTelemetry, sfBest)) {
        const arrow = createArrowElement(sfBest.slice(0, 2), sfBest.slice(2, 4), "#38bdf8", "url(#arrow-sf)", 7.0, 0.82, "10,6");
        if (arrow) sfGroup.appendChild(arrow);
      }

      // 3. Mahix best move arrow (only for current side to move)
      const mhxBest = lastTelemetry ? (lastTelemetry.best_move_uci || (lastTelemetry.pv && lastTelemetry.pv[0])) : null;
      if (showMhx && isValidArrowMove(lastTelemetry, mhxBest)) {
        const arrow = createArrowElement(mhxBest.slice(0, 2), mhxBest.slice(2, 4), "#10b981", "url(#arrow-best)", 9.0, 0.85);
        if (arrow) engineGroup.appendChild(arrow);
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
        await fetchState(true);
      }
    }

    async function toggleAnalysisPause() {
      const res = await fetch("/api/toggle_analysis", { method: "POST" });
      const data = await res.json();
      document.getElementById("btnPauseResume").innerText = data.is_analyzing ? "⏸ Pause" : "▶ Resume";
      await fetchState(true);
    }

    async function toggleSf() {
      if (!sfAvailable) {
        showToast("Stockfish binary not found.");
        return;
      }
      const res = await fetch("/api/toggle_sf", { method: "POST" });
      const data = await res.json();
      sfEnabled = !!data.sf_enabled;
      await fetchState(true);
    }

    async function newGame() {
      clearUserAnnotations();
      cancelPromoModal();
      await fetch("/api/new_game", { method: "POST" });
      selectedSquare = null;
      await fetchState(true);
    }

    async function undoMove() {
      clearUserAnnotations();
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

    // ----------------- Keyboard Shortcuts -----------------
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && pendingPromo) {
        cancelPromoModal();
        return;
      }
      if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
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

HTML_PAGE_BYTES = HTML_PAGE.encode("utf-8")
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

    def do_GET(self):
        try:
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
                sf_telem = _sanitize_telemetry(controller.sf_telemetry)

                payload = {
                    "ui_version": "v3",
                    "fen": view_board.fen(),
                    "live_fen": live_fen,
                    "turn": "white" if view_board.turn == chess.WHITE else "black",
                    "is_searching": controller.is_searching,
                    "is_analyzing": controller.is_analyzing,
                    "is_sf_searching": controller.is_sf_searching,
                    "sf_available": controller.sf_available,
                    "sf_enabled": controller.sf_enabled,
                    "game_mode": controller.game_mode,
                    "human_color": "white" if controller.human_color == chess.WHITE else "black",
                    "evaluator": controller.evaluator_type,
                    "engine_name": controller.mahix_runner.engine_id_name or "Mahix 2.0 (MNN7 Native)",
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
                    "sf_telemetry": sf_telem,
                    "eval_diff": controller.get_eval_diff(),
                }
                self._send_json(payload)

            elif path == "/api/pgn":
                self._send_json({"pgn": controller.export_pgn()})

            else:
                self.send_response(404)
                self.end_headers()
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, ConnectionError):
            pass

    def do_POST(self):
        try:
            parsed = urlparse(self.path)
            path = parsed.path
            body = self._read_json_body()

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
                engine_sel = body.get("engine", "mahix")
                mv = controller.apply_best_move(engine=engine_sel)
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

            elif path == "/api/toggle_sf":
                enabled = body.get("enabled")
                target = (not controller.sf_enabled) if enabled is None else bool(enabled)
                controller.set_sf_enabled(target)
                self._send_json({
                    "success": True,
                    "sf_enabled": controller.sf_enabled,
                    "sf_available": controller.sf_available,
                })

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

            elif path == "/api/settings":
                if "use_book" in body:
                    controller.use_book = bool(body["use_book"])
                if "time_limit" in body:
                    controller.time_limit = max(0.05, float(body["time_limit"]))
                if "depth_limit" in body:
                    d_lim = max(1, min(64, int(body["depth_limit"])))
                    controller.max_depth = d_lim
                if "sf_enabled" in body:
                    controller.set_sf_enabled(bool(body["sf_enabled"]))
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
        content_len = int(self.headers.get("Content-Length", 0))
        if content_len > 0:
            raw = self.rfile.read(content_len).decode("utf-8")
            try:
                return json.loads(raw)
            except Exception:
                return {}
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
    parser = argparse.ArgumentParser(description="Mahix 2.0 Web Chess Arena & Dual-Eval Analysis Board")
    parser.add_argument("--web", action="store_true", help="Launch Web GUI (default)")
    parser.add_argument("--port", type=int, default=8080, help="Local HTTP server port")
    parser.add_argument("--no-browser", action="store_true", help="Don't automatically open web browser")
    args, _ = parser.parse_known_args()

    port = find_available_port(args.port)
    server_address = ("127.0.0.1", port)
    httpd = ThreadedChessServer(server_address, ChessWebHandler)

    url = f"http://127.0.0.1:{port}"
    print("=" * 68)
    print(" Mahix 2.0 - Dual-Eval Web Chess Arena & Analysis Board")
    print(f" -> {url}")
    print("=" * 68)
    print(f" * Engine : {os.path.basename(controller.mahix_runner.binary_path or 'mahix_uci.exe')} ({controller.get_model_label()})")
    print(f" * Ref SF : {os.path.basename(controller.sf_runner.binary_path or 'Not found')}")
    print(" * Dual Bars: Stockfish 19 (SF) + Mahix 2.0 (MHX) live 60 FPS")
    print("Press Ctrl+C to stop the server.")

    def on_eval_ready():
        controller._sync_evaluators(force_mahix=True, force_sf=True)

    controller.load_evaluator_async(on_complete=on_eval_ready)

    if not args.no_browser:
        webbrowser.open(url)

    try:
        httpd.serve_forever()
    except (KeyboardInterrupt, SystemExit):
        print("\nShutting down Mahix Web Server...")
    finally:
        controller.shutdown()
        try:
            httpd.shutdown()
        except Exception:
            pass
        httpd.server_close()


if __name__ == "__main__":
    main()
