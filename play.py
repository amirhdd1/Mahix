#!/usr/bin/env python3
"""
EvilTwin (Mahix 1.0) — Modern Web Chess Arena & Analysis Board.
Zero-dependency browser interface with vector SVG pieces,
live smooth 60 FPS evaluation bar, suggestion arrows,
move history navigation, and telemetry HUD.
Usage:
  python play_web.py [--port 8080] [--no-browser]
"""

import os
import sys
import json
import time
import socket
import argparse
import webbrowser
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse
import chess
import chess.svg

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from gui.engine_controller import EngineGameController

# Global controller instance for HTTP handlers
controller = EngineGameController()
# Default to Analysis Board mode per user request
controller.game_mode = "analysis"


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Mahix Chess Arena & Analysis Board (2500+ Elo)</title>
  <style>
    :root {
      --bg-dark: #0f172a;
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
    header { background: #0b1120; border-bottom: 1px solid var(--card-border); padding: 10px 24px; display: flex; justify-content: space-between; align-items: center; }
    .brand { display: flex; align-items: center; gap: 12px; }
    .brand h1 { font-size: 1.25rem; font-weight: 700; color: #fff; }
    .brand span { font-size: 0.75rem; background: #0284c7; color: #fff; padding: 2px 8px; border-radius: 9999px; font-weight: 600; }
    .header-modes { display: flex; gap: 8px; align-items: center; }
    .mode-pill { background: #334155; color: var(--text); border: 1px solid transparent; padding: 6px 14px; border-radius: 9999px; font-weight: 600; font-size: 0.82rem; cursor: pointer; transition: all 0.2s; display: inline-flex; align-items: center; gap: 6px; }
    .mode-pill:hover { background: #475569; }
    .mode-pill.active-analysis { background: #059669; color: #fff; border-color: #34d399; box-shadow: 0 0 12px rgba(16, 185, 129, 0.35); }
    .mode-pill.active-play { background: #0284c7; color: #fff; border-color: #38bdf8; box-shadow: 0 0 12px rgba(56, 189, 248, 0.35); }

    /* Main Container */
    main { display: flex; flex: 1; padding: 18px 20px; gap: 20px; max-width: 1440px; margin: 0 auto; width: 100%; justify-content: center; }

    /* Left Arena: Eval Bar + Board */
    .arena { display: flex; gap: 14px; align-items: flex-start; }
    
    /* Smooth 60 FPS Eval Bar */
    .eval-container {
      width: 28px;
      height: 560px;
      background: #1e293b;
      border-radius: 8px;
      overflow: hidden;
      position: relative;
      display: flex;
      flex-direction: column;
      border: 1px solid var(--card-border);
      box-shadow: 0 4px 14px rgba(0,0,0,0.4);
    }
    .eval-fill-black {
      background: #090d16;
      width: 100%;
      height: 50%;
      /* Controlled smoothly via requestAnimationFrame lerp loop */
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
      font-size: 0.72rem;
      font-weight: 800;
      z-index: 2;
      user-select: none;
      letter-spacing: -0.02em;
    }
    .eval-text-top { top: 6px; color: #f8fafc; }
    .eval-text-bottom { bottom: 6px; color: #090d16; }

    /* Chessboard */
    .board-wrapper { display: flex; flex-direction: column; gap: 8px; width: 560px; }
    #boardContainer {
      position: relative;
      width: 560px;
      height: 560px;
      border-radius: 8px;
      overflow: hidden;
      box-shadow: 0 10px 30px -5px rgba(0,0,0,0.6);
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

    /* Move History Navigation Bar below board */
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
      padding: 6px 12px;
      border-radius: 5px;
      font-size: 0.85rem;
      font-weight: 700;
      cursor: pointer;
      transition: background 0.15s;
    }
    .nav-btn:hover { background: #475569; }
    .nav-info { font-size: 0.82rem; font-weight: 600; color: var(--accent); }
    .nav-actions { display: flex; gap: 6px; }

    /* Status Strip */
    .status-strip {
      background: var(--card-bg);
      border: 1px solid var(--card-border);
      padding: 8px 14px;
      border-radius: 6px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 0.88rem;
      font-weight: 600;
      color: var(--text);
    }
    .pulse-dot { display: inline-block; width: 9px; height: 9px; background: #10b981; border-radius: 50%; margin-right: 8px; }
    .pulse-dot.thinking { background: #f59e0b; animation: pulse 1s infinite; }
    .pulse-dot.paused { background: #64748b; }
    @keyframes pulse { 0% { transform: scale(0.95); opacity: 0.7; } 50% { transform: scale(1.25); opacity: 1; } 100% { transform: scale(0.95); opacity: 0.7; } }
    .status-right { display: flex; align-items: center; gap: 12px; }
    .toggle-label { font-size: 0.8rem; color: var(--text-dim); display: flex; align-items: center; gap: 5px; cursor: pointer; user-select: none; }

    /* Right Sidebar */
    .sidebar { width: 440px; display: flex; flex-direction: column; gap: 12px; }
    .card { background: var(--card-bg); border: 1px solid var(--card-border); border-radius: 8px; padding: 12px 14px; }
    .card-title { font-size: 0.8rem; text-transform: uppercase; font-weight: 700; color: var(--accent); margin-bottom: 8px; letter-spacing: 0.05em; display: flex; justify-content: space-between; align-items: center; }

    /* Buttons */
    .btn-row { display: flex; gap: 6px; flex-wrap: wrap; }
    button { background: #334155; color: var(--text); border: none; padding: 7px 12px; border-radius: 6px; font-weight: 600; font-size: 0.82rem; cursor: pointer; transition: background 0.15s; display: inline-flex; align-items: center; gap: 6px; }
    button:hover { background: #475569; }
    button.primary { background: #0284c7; }
    button.primary:hover { background: #0369a1; }
    button.success { background: #059669; }
    button.success:hover { background: #047857; }
    button.warning { background: #d97706; }
    button.warning:hover { background: #b45309; }

    /* Sleek Engine HUD */
    .hud-card { background: var(--card-bg); border: 1px solid var(--card-border); border-radius: 8px; padding: 10px 14px; }
    .hud-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 7px; }
    .engine-badge {
      background: rgba(2, 132, 199, 0.2);
      border: 1px solid rgba(56, 189, 248, 0.35);
      color: #38bdf8;
      font-size: 0.72rem;
      font-weight: 700;
      padding: 2px 8px;
      border-radius: 9999px;
      letter-spacing: 0.03em;
    }
    .hud-main {
      display: flex;
      align-items: center;
      justify-content: space-between;
      background: #0f172a;
      border: 1px solid #1e293b;
      padding: 8px 12px;
      border-radius: 6px;
      margin-bottom: 7px;
    }
    .hud-score-col { display: flex; align-items: center; gap: 8px; }
    .hud-eval {
      font-size: 1.45rem;
      font-weight: 800;
      color: #fff;
      font-variant-numeric: tabular-nums;
      line-height: 1;
    }
    .hud-winprob {
      font-size: 0.76rem;
      font-weight: 600;
      color: var(--accent-green);
      background: rgba(16, 185, 129, 0.15);
      padding: 2px 6px;
      border-radius: 4px;
    }
    .hud-metrics { display: flex; gap: 6px; font-size: 0.74rem; font-weight: 600; }
    .hud-metric-pill {
      background: #1e293b;
      padding: 3px 7px;
      border-radius: 4px;
      color: var(--text-dim);
    }
    .hud-line {
      background: #0f172a;
      border: 1px solid #1e293b;
      padding: 7px 10px;
      border-radius: 6px;
      display: flex;
      align-items: flex-start;
      gap: 8px;
      font-size: 0.82rem;
      min-height: 32px;
      box-sizing: border-box;
    }
    .hud-line-best {
      color: var(--accent-green);
      font-weight: 700;
      white-space: nowrap;
      background: rgba(16, 185, 129, 0.15);
      padding: 1px 6px;
      border-radius: 4px;
      font-family: monospace;
      font-size: 0.85rem;
    }
    .hud-line-pv {
      color: var(--text-dim);
      font-family: 'Segoe UI', system-ui, sans-serif;
      word-break: break-word;
      line-height: 1.35;
      flex: 1;
    }

    /* Move History Table */
    .history-box { height: 135px; overflow-y: auto; background: #0f172a; border-radius: 6px; padding: 2px; font-size: 0.82rem; }
    table { width: 100%; border-collapse: collapse; }
    th { text-align: left; padding: 4px 8px; color: var(--text-dim); font-size: 0.72rem; border-bottom: 1px solid var(--card-border); }
    td { padding: 3px 8px; }
    .history-ply { cursor: pointer; border-radius: 4px; padding: 2px 4px; display: inline-block; width: 85%; }
    .history-ply:hover { background: #334155; }
    .active-ply { background: #0284c7 !important; color: #fff !important; font-weight: 700; }
    tr:nth-child(even) { background: rgba(255,255,255,0.015); }

    /* Settings Form */
    .settings-grid { display: grid; grid-template-columns: 85px 1fr; gap: 7px; align-items: center; font-size: 0.82rem; }
    select, input[type=range] { width: 100%; background: #0f172a; color: #fff; border: 1px solid var(--card-border); padding: 5px 8px; border-radius: 6px; outline: none; font-size: 0.82rem; }
    .slider-container { display: flex; align-items: center; gap: 8px; }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <h1>Mahix Chess Arena</h1>
      <span>Frontier Neural Engine • Active Master</span>
    </div>
    <div class="header-modes">
      <button id="pillAnalysis" class="mode-pill active-analysis" onclick="switchMode('analysis')">🔍 Analysis Board</button>
      <button id="pillPlay" class="mode-pill" onclick="switchMode('human_vs_engine')">⚔️ Play vs Mahix</button>
    </div>
  </header>

  <main>
    <div class="arena">
      <!-- 60 FPS Smooth Evaluation Bar -->
      <div class="eval-container" id="evalContainer">
        <div class="eval-score-text eval-text-top" id="evalScoreTop"></div>
        <div class="eval-fill-black" id="evalBlack"></div>
        <div class="eval-fill-white" id="evalWhite"></div>
        <div class="eval-score-text eval-text-bottom" id="evalScoreBottom">+0.0</div>
      </div>

      <!-- Chessboard with Vector SVG Arrow Overlay -->
      <div class="board-wrapper">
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
              <!-- Arrowhead for Best Move (Emerald Green) -->
              <marker id="arrow-best" markerWidth="6" markerHeight="6" refX="4" refY="3" orient="auto" markerUnits="strokeWidth">
                <path d="M0,0 L0,6 L6,3 z" fill="#10b981" />
              </marker>
              <!-- Arrowhead for Continuation Move (Sky Blue) -->
              <marker id="arrow-pv" markerWidth="6" markerHeight="6" refX="4" refY="3" orient="auto" markerUnits="strokeWidth">
                <path d="M0,0 L0,6 L6,3 z" fill="#38bdf8" />
              </marker>
              <!-- Arrowhead for User Annotations (Amber Gold) -->
              <marker id="arrow-user" markerWidth="6" markerHeight="6" refX="4" refY="3" orient="auto" markerUnits="strokeWidth">
                <path d="M0,0 L0,6 L6,3 z" fill="#f59e0b" />
              </marker>
            </defs>
            <g id="userArrowsGroup"></g>
            <g id="engineArrowsGroup"></g>
          </svg>
          <img id="dragGhost" class="drag-ghost" alt="drag-piece" src="" />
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
            <button class="success" id="btnPlayBest" onclick="applyBestMove()" title="Play engine's suggested move (Space)">▶ Play Best</button>
            <button id="btnPauseResume" onclick="toggleAnalysisPause()">⏸ Pause</button>
          </div>
        </div>

        <!-- Status & Arrow Toggle Strip -->
        <div class="status-strip">
          <div><span class="pulse-dot" id="pulseDot"></span><span id="statusText">Initializing Mahix...</span></div>
          <div class="status-right">
            <label class="toggle-label"><input type="checkbox" id="showArrowsCheck" checked onchange="renderArrows()"> Suggestion Arrows</label>
            <button id="soundToggleBtn" onclick="toggleSound()">🔊 Sound</button>
          </div>
        </div>
      </div>
    </div>

    <!-- Right Sidebar -->
    <div class="sidebar">
      <!-- 1. Sleek Engine Analysis HUD -->
      <div class="card hud-card">
        <div class="hud-header">
          <div class="card-title" style="margin-bottom:0;">Engine Analysis</div>
          <span class="engine-badge" id="engineBadge">⭐ Pure NNUE v13 (MNN5 + Lazy SMP)</span>
        </div>
        <div class="hud-main">
          <div class="hud-score-col">
            <div class="hud-eval" id="telemEval">+0.00</div>
            <div class="hud-winprob" id="telemWinProb">50.0% Win</div>
          </div>
          <div class="hud-metrics">
            <span class="hud-metric-pill" id="telemDepth">Depth 0</span>
            <span class="hud-metric-pill" id="telemNps">0 NPS</span>
          </div>
        </div>
        <div class="hud-line">
          <span class="hud-line-best" id="telemBestMove">—</span>
          <span class="hud-line-pv" id="telemPv">—</span>
        </div>
      </div>

      <!-- 2. Move History -->
      <div class="card" style="display:flex; flex-direction:column; height: 160px;">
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
          <button onclick="copyFen()" style="background:#1e293b; font-size:0.75rem; padding:4px 8px;">📋 Copy FEN</button>
          <button onclick="promptLoadFen()" style="background:#1e293b; font-size:0.75rem; padding:4px 8px;">📥 Load FEN</button>
          <button onclick="copyPgn()" style="background:#1e293b; font-size:0.75rem; padding:4px 8px;">📜 Copy PGN</button>
        </div>
      </div>

      <!-- 4. Engine & Match Settings -->
      <div class="card">
        <div class="card-title">Engine & Match Settings</div>
        <div class="settings-grid">
          <div>Engine:</div>
          <select id="evaluatorSelect" onchange="updateSettings()">
            <option value="frontier_nnue" selected>⭐ Mahix Pure NNUE v13 (MNN5 + Lazy SMP, 1816 Elo)</option>
            <option value="nnue_v11">🔥 Mahix Pure NNUE v11 (Wide-256 4-Bucket)</option>
            <option value="nnue_v10">⚡ Mahix Pure NNUE v10 (MNN4 4-Bucket)</option>
            <option value="champion_pv_v5">🧠 Mahix Frontier (Dual-Head Policy+Value)</option>
            <option value="champion_ta_v4_t2">⚡ Mahix Tactical (TA-V4-T2 Recurrent C++)</option>
            <option value="hce">♟️ Mahix Classical (HCE Zero Overhead)</option>
          </select>

          <div>Mode:</div>
          <select id="modeSelect" onchange="onModeSelectChange()">
            <option value="human_vs_engine" selected>Human (White) vs Mahix</option>
            <option value="analysis">Analysis Board (Interactive)</option>
            <option value="engine_vs_human">Mahix vs Human (Black)</option>
            <option value="human_vs_human">Human vs Human</option>
            <option value="engine_vs_engine">Mahix vs Mahix (Self-Play)</option>
          </select>

          <div>Time / Move:</div>
          <div class="slider-container">
            <input type="range" id="timeSlider" min="0.1" max="3.0" step="0.05" value="0.25" onchange="updateSettings()" oninput="timeVal.innerText = this.value + 's'">
            <span id="timeVal" style="width:40px; font-weight:700;">0.25s</span>
          </div>

          <div>Max Depth:</div>
          <div class="slider-container">
            <input type="range" id="depthSlider" min="1" max="32" step="1" value="32" onchange="updateSettings()" oninput="depthVal.innerText = this.value">
            <span id="depthVal" style="width:40px; font-weight:700;">32</span>
          </div>
        </div>
      </div>
    </div>
  </main>

  <script>
    let isFlipped = false;
    let selectedSquare = null;
    let legalMoves = [];
    let currentFen = "";
    let isSearching = false;
    let isAnalyzing = true;
    let currentMode = "analysis";
    let soundEnabled = true;
    let pendingPromo = null;
    let lastTelemetry = null;
    let userAnnotations = []; // [{ from: 'e2', to: 'e4' }, ...]
    let userSquareHighlights = new Set();
    let rightClickStart = null;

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
    function soundEnd() { playTone(440, 0.15, "sine"); setTimeout(() => playTone(554, 0.15, "sine"), 120); setTimeout(() => playTone(659, 0.3, "sine"), 240); }

    function toggleSound() {
      soundEnabled = !soundEnabled;
      if (audioCtx.state === 'suspended') audioCtx.resume();
      document.getElementById("soundToggleBtn").innerText = soundEnabled ? "🔊 Sound" : "🔇 Muted";
    }

    // ----------------- Smooth 60 FPS Eval Bar (Lerp Loop) -----------------
    let currentWhitePct = 50.0;
    let targetWhitePct = 50.0;
    let currentEvalWhite = 0.0;
    let currentIsMate = false;
    let currentMateMoves = 0;

    function setEvalTarget(evalW, isMate, mateMoves) {
      currentEvalWhite = evalW;
      currentIsMate = isMate;
      currentMateMoves = mateMoves;

      let whitePct = 0.5;
      if (isMate) {
        whitePct = mateMoves > 0 ? 0.98 : 0.02;
      } else {
        const cp = evalW * 100.0;
        // Sigmoid mapping centered at 0 cp, smooth slope
        whitePct = 1.0 / (1.0 + Math.exp(-0.004 * cp));
      }
      whitePct = Math.max(0.04, Math.min(0.96, whitePct));
      if (isFlipped) whitePct = 1.0 - whitePct;
      targetWhitePct = whitePct * 100.0;
    }

    function evalBarLerpLoop() {
      // Smooth interpolation factor 0.14
      currentWhitePct += (targetWhitePct - currentWhitePct) * 0.14;
      const blackHeightPct = 100.0 - currentWhitePct;
      const evalBlackEl = document.getElementById("evalBlack");
      if (evalBlackEl) {
        evalBlackEl.style.height = `${blackHeightPct.toFixed(2)}%`;
      }

      const topEl = document.getElementById("evalScoreTop");
      const botEl = document.getElementById("evalScoreBottom");
      if (topEl && botEl) {
        const scoreStr = (currentEvalWhite > 0 ? "+" : "") + currentEvalWhite.toFixed(1);
        const mateStr = (currentMateMoves > 0 ? "+M" : "-M") + Math.abs(currentMateMoves);
        const textToDisplay = currentIsMate ? mateStr : scoreStr;

        const isWhiteAdvantage = (!isFlipped && currentWhitePct >= 50.0) || (isFlipped && currentWhitePct < 50.0);
        if (isWhiteAdvantage) {
          topEl.innerText = "";
          botEl.innerText = textToDisplay;
        } else {
          botEl.innerText = "";
          topEl.innerText = textToDisplay;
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

          // Coordinates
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
        // Right-click user arrow start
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

      // If a piece is already selected, and user clicks on a destination square for that piece:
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

      // If pressed on a friendly piece, initiate drag & selection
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
      // Right-click annotation release
      if (e.button === 2) {
        if (rightClickStart) {
          const sqEnd = getSquareUnderCursor(e);
          if (sqEnd) {
            if (sqEnd === rightClickStart) {
              if (userSquareHighlights.has(sqEnd)) {
                userSquareHighlights.delete(sqEnd);
              } else {
                userSquareHighlights.add(sqEnd);
              }
            } else {
              const existingIdx = userAnnotations.findIndex(a => a.from === rightClickStart && a.to === sqEnd);
              if (existingIdx >= 0) {
                userAnnotations.splice(existingIdx, 1);
              } else {
                userAnnotations.push({ from: rightClickStart, to: sqEnd });
              }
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
        if (userSquareHighlights.has(sqId)) {
          sq.classList.add("annotated");
        } else {
          sq.classList.remove("annotated");
        }
      });
    }

    function clearUserAnnotations() {
      userAnnotations = [];
      userSquareHighlights.clear();
      renderSquareHighlights();
      renderArrows();
    }

    // ----------------- State Polling & Rendering -----------------
    const CLIENT_UI_VERSION = "v2";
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

    function renderState(data) {
      currentFen = data.fen;
      isSearching = data.is_searching;
      isAnalyzing = data.is_analyzing;
      currentMode = data.game_mode;
      legalMoves = data.legal_moves || [];
      lastTelemetry = data.telemetry || {};

      // Sync Mode UI
      updateModeUI(data.game_mode);
      const modeSel = document.getElementById("modeSelect");
      if (modeSel && modeSel.value !== data.game_mode && document.activeElement !== modeSel) {
        modeSel.value = data.game_mode;
      }

      // Sync Engine Badge & Evaluator Select
      if (data.evaluator) {
        const badge = document.getElementById("engineBadge");
        if (badge) {
          if (data.evaluator === "nnue_v11") {
            badge.innerText = "🔥 Pure NNUE v11 (Wide-256)";
          } else if (data.evaluator === "nnue_v10") {
            badge.innerText = "⚡ Pure NNUE v10 (MNN4)";
          } else if (data.evaluator.includes("nnue") || data.evaluator === "frontier") {
            badge.innerText = "⭐ Pure NNUE v13 (MNN5)";
          } else if (data.evaluator.includes("pv_v5")) {
            badge.innerText = "🧠 Frontier Dual-Head";
          } else if (data.evaluator.includes("ta_v4")) {
            badge.innerText = "⚡ Tactical TA-V4";
          } else if (data.evaluator === "hce" || data.evaluator === "classical") {
            badge.innerText = "♟️ Classical HCE";
          } else {
            badge.innerText = data.evaluator;
          }
        }
        const evalSelect = document.getElementById("evaluatorSelect");
        if (evalSelect && evalSelect.value !== data.evaluator) {
          for (let opt of evalSelect.options) {
            if (opt.value === data.evaluator) {
              evalSelect.value = data.evaluator;
              break;
            }
          }
        }
      }

      // Status & Pulse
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

      // Telemetry
      const telem = lastTelemetry;
      const evalW = telem.eval_white !== undefined ? telem.eval_white : 0.0;
      const isMate = telem.is_mate;
      const mateMoves = telem.mate_moves;

      let evalText = (evalW > 0 ? "+" : "") + evalW.toFixed(2);
      if (isMate) evalText = (mateMoves > 0 ? "+M" : "-M") + Math.abs(mateMoves);

      document.getElementById("telemEval").innerText = evalText;
      
      // Win Probability calculation (Logistic Win Probability)
      let winProb = 50.0;
      if (isMate) {
        winProb = mateMoves > 0 ? 100.0 : 0.0;
      } else {
        winProb = 100.0 / (1.0 + Math.pow(10, -evalW / 4.0));
      }
      document.getElementById("telemWinProb").innerText = `${winProb.toFixed(1)}% Win`;

      document.getElementById("telemDepth").innerText = "Depth " + (telem.depth || 0);
      document.getElementById("telemNps").innerText = `${(telem.nps || 0).toLocaleString()} NPS (${(telem.nodes || 0).toLocaleString()} nodes)`;

      const bestUci = telem.best_move_uci || (telem.pv && telem.pv.length > 0 ? telem.pv[0] : "");
      document.getElementById("telemBestMove").innerText = bestUci ? `${bestUci}` : "—";
      document.getElementById("telemPv").innerText = telem.pv_san ? telem.pv_san : (telem.pv ? telem.pv.join(" ") : "—");

      // Evaluation Bar Update Target
      setEvalTarget(evalW, isMate, mateMoves);

      // Render Squares & Pieces
      const pieces = parseFen(data.fen);
      document.querySelectorAll(".square").forEach(sq => {
        const sqId = sq.dataset.square;
        // Remove only dots and rings
        sq.querySelectorAll(".dot-dest, .ring-capture").forEach(el => el.remove());
        sq.classList.remove("highlight", "selected", "check", "dragging-origin", "drag-hover");

        // Highlights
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

        // Place / Update Piece only when piece identity on this square changes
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

        // Show Legal Destinations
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

      // Move History Table & Navigation Info
      renderHistory(data.history || [], data.view_ply, data.history_len);

      // Render Vector Suggestion Arrows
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

      // Update Navigation indicator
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
      return {
        x: (col + 0.5) * 70,
        y: (row + 0.5) * 70,
      };
    }

    function renderArrows() {
      const engineGroup = document.getElementById("engineArrowsGroup");
      const userGroup = document.getElementById("userArrowsGroup");
      engineGroup.innerHTML = "";
      userGroup.innerHTML = "";

      // 1. Render User Annotations
      userAnnotations.forEach(annot => {
        const arrow = createArrowElement(annot.from, annot.to, "#f59e0b", "url(#arrow-user)", 7.5, 0.85);
        if (arrow) userGroup.appendChild(arrow);
      });

      // 2. Render Engine Suggestion Arrow (only for the side to move, never for both sides)
      const showArrows = document.getElementById("showArrowsCheck").checked;
      if (!showArrows || !lastTelemetry) return;

      const bestUci = lastTelemetry.best_move_uci || (lastTelemetry.pv && lastTelemetry.pv.length > 0 ? lastTelemetry.pv[0] : null);

      // Best Move Arrow (Emerald Green) — only show if bestUci belongs to a piece of the current side to move
      if (bestUci && bestUci.length >= 4) {
        const fromSq = bestUci.slice(0, 2);
        const toSq = bestUci.slice(2, 4);
        const pieces = parseFen(currentFen);
        const p = pieces[fromSq];
        const isWhiteTurn = currentFen.split(" ")[1] === "w";
        const isMoverSide = p && ((isWhiteTurn && p === p.toUpperCase()) || (!isWhiteTurn && p === p.toLowerCase()));
        if (isMoverSide) {
          const arrow = createArrowElement(fromSq, toSq, "#10b981", "url(#arrow-best)", 9.0, 0.85);
          if (arrow) engineGroup.appendChild(arrow);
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

      // Offsets so arrow starts near edge of origin square and terminates just before target center
      const startOffset = 14;
      const endOffset = 22;

      const x1 = p1.x + ux * startOffset;
      const y1 = p1.y + uy * startOffset;
      const x2 = p2.x - ux * endOffset;
      const y2 = p2.y - uy * endOffset;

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
      if (dashArray) {
        line.setAttribute("stroke-dasharray", dashArray);
      }
      return line;
    }

    // ----------------- Interaction & Move Execution -----------------
    async function onSquareClick(sqId) {
      if (audioCtx.state === 'suspended') audioCtx.resume();
      clearUserAnnotations();

      if (selectedSquare) {
        const uciPrefix = selectedSquare + sqId;
        const candidates = legalMoves.filter(m => m.startsWith(uciPrefix));
        if (candidates.length > 0) {
          if (candidates.some(m => m.length === 5)) {
            showPromoModal(selectedSquare, sqId);
            return;
          }
          await sendMove(selectedSquare, sqId);
          selectedSquare = null;
          return;
        }
      }

      // Check if clicked square has friendly piece
      const pieces = parseFen(currentFen);
      const p = pieces[sqId];
      const isWhiteTurn = currentFen.split(" ")[1] === "w";
      if (p && ((isWhiteTurn && p === p.toUpperCase()) || (!isWhiteTurn && p === p.toLowerCase()))) {
        selectedSquare = sqId;
      } else {
        selectedSquare = null;
      }
      fetchState();
    }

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

    // ----------------- History Navigation -----------------
    async function navMove(action, ply=null) {
      clearUserAnnotations();
      selectedSquare = null;
      pendingPromo = null;
      await fetch("/api/nav", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action, ply })
      });
      await fetchState(true);
    }

    async function applyBestMove() {
      const res = await fetch("/api/apply_best_move", { method: "POST" });
      const data = await res.json();
      if (data.success) {
        soundMove();
        selectedSquare = null;
        pendingPromo = null;
        await fetchState(true);
      }
    }

    async function toggleAnalysisPause() {
      const res = await fetch("/api/toggle_analysis", { method: "POST" });
      const data = await res.json();
      document.getElementById("btnPauseResume").innerText = data.is_analyzing ? "⏸ Pause" : "▶ Resume";
      await fetchState(true);
    }

    async function newGame() {
      clearUserAnnotations();
      pendingPromo = null;
      await fetch("/api/new_game", { method: "POST" });
      selectedSquare = null;
      await fetchState(true);
    }

    async function undoMove() {
      clearUserAnnotations();
      pendingPromo = null;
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

      const badge = document.getElementById("engineBadge");
      if (badge) {
        if (evaluator === "nnue_v11") {
          badge.innerText = "🔥 Pure NNUE v11 (Wide-256)";
        } else if (evaluator === "nnue_v10") {
          badge.innerText = "⚡ Pure NNUE v10 (MNN4)";
        } else if (evaluator.includes("nnue") || evaluator === "frontier") {
          badge.innerText = "⭐ Pure NNUE v13 (MNN5 + Lazy SMP)";
        } else if (evaluator.includes("pv_v5")) {
          badge.innerText = "🧠 Frontier Dual-Head";
        } else if (evaluator.includes("ta_v4")) {
          badge.innerText = "⚡ Tactical TA-V4";
        } else if (evaluator === "hce" || evaluator === "classical") {
          badge.innerText = "♟️ Classical HCE";
        }
      }

      await fetch("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ evaluator, time_limit: timeLimit, depth_limit: depthLimit })
      });
      fetchState();
    }

    function copyFen() {
      navigator.clipboard.writeText(currentFen);
      alert("Position FEN copied to clipboard:\\n" + currentFen);
    }

    async function promptLoadFen() {
      const fen = prompt("Paste FEN string:", currentFen);
      if (fen) {
        clearUserAnnotations();
        const res = await fetch("/api/set_fen", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ fen })
        });
        const data = await res.json();
        if (data.success) fetchState();
        else alert("Invalid FEN string!");
      }
    }

    async function copyPgn() {
      const res = await fetch("/api/pgn");
      const data = await res.json();
      navigator.clipboard.writeText(data.pgn);
      alert("Match PGN copied to clipboard!");
    }

    // ----------------- Keyboard Shortcuts -----------------
    document.addEventListener("keydown", (e) => {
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
          applyBestMove();
        }
      } else if (e.key === "f" || e.key === "F") {
        flipBoard();
      }
    });

    // Auto-polling loop
    initBoard();
    fetchState();
    setInterval(fetchState, 350);
  </script>
</body>
</html>
"""

HTML_PAGE_BYTES = HTML_PAGE.encode("utf-8")
PIECE_SVGS = {
    sym: chess.svg.piece(chess.Piece.from_symbol(sym), size=60).encode("utf-8")
    for sym in "PNBRQKpnbrqk"
}


class ThreadedChessServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def finish_request(self, request, client_address):
        try:
            super().finish_request(request, client_address)
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, ConnectionError):
            pass

    def handle_error(self, request, client_address):
        # Ignore client disconnects/aborts gracefully without dumping console tracebacks
        exc_type, _, _ = sys.exc_info()
        if exc_type in (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, ConnectionError):
            return
        super().handle_error(request, client_address)


class ChessWebHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, format, *args):
        # Suppress noisy HTTP polling request logging in console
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
                # Render vector SVG chess piece: /api/pieces/N.svg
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
                view_board = controller.get_view_board()
                king_sq = view_board.king(view_board.turn)
                king_str = chess.square_name(king_sq) if king_sq is not None else None
                last_mv = controller.get_view_last_move()

                telem = dict(controller.last_telemetry)
                if "best_move" in telem and telem["best_move"] is not None:
                    if hasattr(telem["best_move"], "uci"):
                        telem["best_move"] = telem["best_move"].uci()
                    else:
                        telem["best_move"] = str(telem["best_move"])

                payload = {
                    "ui_version": "v2",
                    "fen": view_board.fen(),
                    "live_fen": controller.board.fen(),
                    "turn": "white" if view_board.turn == chess.WHITE else "black",
                    "is_searching": controller.is_searching,
                    "is_analyzing": controller.is_analyzing,
                    "game_mode": controller.game_mode,
                    "evaluator": controller.evaluator_type,
                    "is_check": view_board.is_check(),
                    "king_square": king_str,
                    "is_game_over": view_board.is_game_over(),
                    "status_text": controller.get_game_status_text(),
                    "legal_moves": [m.uci() for m in view_board.legal_moves],
                    "last_move": {
                        "from": chess.square_name(last_mv.from_square),
                        "to": chess.square_name(last_mv.to_square),
                    } if last_mv else None,
                    "view_ply": controller.view_ply,
                    "history_len": len(controller.history),
                    "history": [
                        {"san": r.san, "move": r.move.uci(), "eval": r.eval_score}
                        for r in controller.history
                    ],
                    "telemetry": telem,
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
                mv = controller.apply_best_move()
                self._send_json({"success": mv is not None, "move": mv.uci() if mv else None})

            elif path == "/api/toggle_analysis":
                paused = body.get("paused")
                if paused is not None:
                    controller.is_analyzing = not paused
                else:
                    controller.is_analyzing = not controller.is_analyzing
                if controller.is_analyzing:
                    controller.start_analysis()
                else:
                    controller.stop_search()
                self._send_json({"success": True, "is_analyzing": controller.is_analyzing})

            elif path == "/api/set_mode":
                mode = body.get("mode", "analysis")
                controller.stop_search()
                controller.game_mode = mode
                if mode == "analysis":
                    if controller.is_analyzing:
                        controller.start_analysis()
                elif mode == "human_vs_engine":
                    controller.human_color = chess.WHITE
                    controller._check_engine_turn()
                elif mode == "engine_vs_human":
                    controller.human_color = chess.BLACK
                    controller._check_engine_turn()
                elif mode == "engine_vs_engine":
                    controller._check_engine_turn()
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
                mode = body.get("mode")
                if mode:
                    controller.stop_search()
                    controller.game_mode = mode
                    if mode == "analysis":
                        if controller.is_analyzing:
                            controller.start_analysis()
                    elif mode == "human_vs_engine":
                        controller.human_color = chess.WHITE
                        controller._check_engine_turn()
                    elif mode == "engine_vs_human":
                        controller.human_color = chess.BLACK
                        controller._check_engine_turn()
                    elif mode == "engine_vs_engine":
                        controller._check_engine_turn()

                evaluator = body.get("evaluator")
                if evaluator and evaluator != controller.evaluator_type:
                    controller.set_evaluator_config(evaluator)

                if "time_limit" in body:
                    controller.time_limit = float(body["time_limit"])
                if "depth_limit" in body:
                    controller.max_depth = int(body["depth_limit"])
                    controller.analysis_depth = int(body["depth_limit"])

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
    parser = argparse.ArgumentParser(description="EvilTwin Web Chess Arena & Analysis Board")
    parser.add_argument("--web", action="store_true", help="Launch Web GUI (default)")
    parser.add_argument("--port", type=int, default=8080, help="Local HTTP server port")
    parser.add_argument("--no-browser", action="store_true", help="Don't automatically open web browser")
    args, _ = parser.parse_known_args()

    port = find_available_port(args.port)
    server_address = ("127.0.0.1", port)
    httpd = ThreadedChessServer(server_address, ChessWebHandler)

    url = f"http://127.0.0.1:{port}"
    print("=" * 64)
    print(" EvilTwin / Mahix 1.0 - Analysis Board & Web Chess Arena")
    print(f" -> {url}")
    print("=" * 64)
    print(" * Mode: Analysis Board (Interactive with Mahix Engine)")
    print(" * Visual Suggestion Arrows: Emerald Best Move & Sky Blue PV")
    print(" * 60 FPS Smooth Evaluation Bar (Lerp Loop)")
    print(" * History Navigation: |< < > >| and Keyboard Shortcuts")
    print("Press Ctrl+C to stop the server.")

    # Preload engine evaluator asynchronously and begin initial analysis
    def on_eval_ready():
        if controller.is_engine_turn():
            controller._check_engine_turn()
        elif controller.is_analyzing:
            controller.start_analysis()

    controller.load_evaluator_async(on_complete=on_eval_ready)

    if not args.no_browser:
        webbrowser.open(url)

    try:
        httpd.serve_forever()
    except (KeyboardInterrupt, SystemExit):
        print("\nShutting down Mahix Web Server...")
        controller.stop_search()
        try:
            httpd.shutdown()
        except Exception:
            pass
        httpd.server_close()


if __name__ == "__main__":
    main()
