#!/usr/bin/env python3
"""
EvilTwin (Mahix 1.0) — Modern Web Chess GUI.
Zero-dependency browser interface with vector SVG pieces,
live evaluation bar, audio effects, telemetry HUD, and move history.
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
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
import chess
import chess.svg

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from gui.engine_controller import EngineGameController

# Global controller instance for HTTP handlers
controller = EngineGameController()


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>EvilTwin (Mahix 1.0) — Chess Arena</title>
  <style>
    :root {
      --bg-dark: #0f172a;
      --card-bg: #1e293b;
      --card-border: #334155;
      --accent: #38bdf8;
      --accent-hover: #0284c7;
      --text: #f8fafc;
      --text-dim: #94a3b8;
      --sq-light: #eeeed2;
      --sq-dark: #769656;
      --sq-highlight: rgba(247, 236, 114, 0.65);
      --sq-selected: rgba(56, 189, 248, 0.65);
      --sq-check: rgba(239, 68, 68, 0.75);
    }
    * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
    body { background-color: var(--bg-dark); color: var(--text); min-height: 100vh; display: flex; flex-direction: column; }
    
    /* Header */
    header { background: #0b1120; border-bottom: 1px solid var(--card-border); padding: 12px 24px; display: flex; justify-content: space-between; align-items: center; }
    .brand { display: flex; align-items: center; gap: 12px; }
    .brand h1 { font-size: 1.25rem; font-weight: 700; color: #fff; }
    .brand span { font-size: 0.8rem; background: #0284c7; color: #fff; padding: 2px 8px; border-radius: 9999px; }
    .header-info { font-size: 0.85rem; color: var(--text-dim); }

    /* Main Container */
    main { display: flex; flex: 1; padding: 20px; gap: 24px; max-width: 1400px; margin: 0 auto; width: 100%; justify-content: center; }

    /* Left Arena: Eval Bar + Board */
    .arena { display: flex; gap: 14px; align-items: flex-start; }
    .eval-container { width: 28px; height: 560px; background: #1e293b; border-radius: 6px; overflow: hidden; position: relative; display: flex; flex-direction: column; border: 1px solid var(--card-border); }
    .eval-fill-black { background: #0f172a; width: 100%; transition: height 0.3s ease; }
    .eval-fill-white { background: #f8fafc; width: 100%; flex: 1; }
    .eval-score-text { position: absolute; width: 100%; text-align: center; font-size: 0.75rem; font-weight: 700; z-index: 2; }
    .eval-text-top { top: 6px; color: #f8fafc; }
    .eval-text-bottom { bottom: 6px; color: #0f172a; }

    /* Chessboard */
    .board-wrapper { display: flex; flex-direction: column; gap: 10px; }
    #board { width: 560px; height: 560px; display: grid; grid-template-columns: repeat(8, 1fr); grid-template-rows: repeat(8, 1fr); border-radius: 6px; overflow: hidden; box-shadow: 0 10px 25px -5px rgba(0,0,0,0.5); position: relative; user-select: none; }
    .square { position: relative; display: flex; justify-content: center; align-items: center; cursor: pointer; }
    .square.light { background-color: var(--sq-light); }
    .square.dark { background-color: var(--sq-dark); }
    .square.highlight { background-color: var(--sq-highlight) !important; }
    .square.selected { background-color: var(--sq-selected) !important; }
    .square.check { background-color: var(--sq-check) !important; }
    
    .coord { position: absolute; font-size: 10px; font-weight: 700; pointer-events: none; }
    .coord-rank { top: 4px; left: 4px; }
    .coord-file { bottom: 2px; right: 4px; }
    .square.light .coord { color: var(--sq-dark); }
    .square.dark .coord { color: var(--sq-light); }

    .piece { width: 88%; height: 88%; object-fit: contain; pointer-events: none; z-index: 2; transition: transform 0.1s ease; }
    .dot-dest { width: 22px; height: 22px; background: rgba(15, 23, 42, 0.35); border-radius: 50%; pointer-events: none; z-index: 3; }
    .ring-capture { width: 54px; height: 54px; border: 4px solid rgba(225, 29, 72, 0.75); border-radius: 50%; pointer-events: none; z-index: 3; }

    /* Promotion Modal */
    #promoModal { position: absolute; inset: 0; background: rgba(15, 23, 42, 0.85); display: none; justify-content: center; align-items: center; z-index: 20; border-radius: 6px; }
    .promo-card { background: #1e293b; border: 1px solid var(--card-border); padding: 16px; border-radius: 10px; text-align: center; }
    .promo-pieces { display: flex; gap: 12px; margin-top: 12px; }
    .promo-btn { width: 64px; height: 64px; background: #0f172a; border: 1px solid #334155; border-radius: 8px; cursor: pointer; padding: 6px; }
    .promo-btn:hover { background: #0284c7; }

    /* Status Strip */
    .status-strip { background: var(--card-bg); border: 1px solid var(--card-border); padding: 10px 16px; border-radius: 6px; display: flex; justify-content: space-between; align-items: center; font-size: 0.95rem; font-weight: 600; color: var(--accent); }
    .pulse-dot { display: inline-block; width: 10px; height: 10px; background: #10b981; border-radius: 50%; margin-right: 8px; }
    .pulse-dot.thinking { background: #f59e0b; animation: pulse 1s infinite; }
    @keyframes pulse { 0% { transform: scale(0.95); opacity: 0.7; } 50% { transform: scale(1.25); opacity: 1; } 100% { transform: scale(0.95); opacity: 0.7; } }

    /* Right Sidebar */
    .sidebar { width: 440px; display: flex; flex-direction: column; gap: 14px; }
    .card { background: var(--card-bg); border: 1px solid var(--card-border); border-radius: 8px; padding: 14px; }
    .card-title { font-size: 0.85rem; text-transform: uppercase; font-weight: 700; color: var(--accent); margin-bottom: 10px; letter-spacing: 0.05em; display: flex; justify-content: space-between; }

    /* Buttons */
    .btn-row { display: flex; gap: 8px; flex-wrap: wrap; }
    button { background: #334155; color: var(--text); border: none; padding: 8px 14px; border-radius: 6px; font-weight: 600; font-size: 0.85rem; cursor: pointer; transition: background 0.15s; display: inline-flex; align-items: center; gap: 6px; }
    button:hover { background: #475569; }
    button.primary { background: #0284c7; }
    button.primary:hover { background: #0369a1; }
    button.success { background: #059669; }
    button.success:hover { background: #047857; }

    /* Telemetry Grid */
    .telemetry-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; font-size: 0.85rem; }
    .telem-item { background: #0f172a; padding: 8px; border-radius: 6px; }
    .telem-label { color: var(--text-dim); font-size: 0.75rem; }
    .telem-val { font-weight: 700; color: #fff; margin-top: 2px; }
    .pv-row { grid-column: span 2; background: #0f172a; padding: 8px; border-radius: 6px; font-family: monospace; font-size: 0.8rem; color: var(--accent); }

    /* Move History Table */
    .history-box { height: 140px; overflow-y: auto; background: #0f172a; border-radius: 6px; padding: 4px; font-size: 0.85rem; }
    table { width: 100%; border-collapse: collapse; }
    th { text-align: left; padding: 4px 8px; color: var(--text-dim); font-size: 0.75rem; border-bottom: 1px solid var(--card-border); }
    td { padding: 4px 8px; }
    tr:nth-child(even) { background: rgba(255,255,255,0.02); }

    /* Settings Form */
    .settings-grid { display: grid; grid-template-columns: 100px 1fr; gap: 8px; align-items: center; font-size: 0.85rem; }
    select, input[type=range] { width: 100%; background: #0f172a; color: #fff; border: 1px solid var(--card-border); padding: 6px; border-radius: 6px; outline: none; }
    .slider-container { display: flex; align-items: center; gap: 10px; }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <h1>EvilTwin / Mahix 1.0</h1>
      <span>DLR Neural Engine</span>
    </div>
    <div class="header-info">Adversarial Recurrent Chess Interface</div>
  </header>

  <main>
    <div class="arena">
      <div class="eval-container" id="evalContainer">
        <div class="eval-score-text eval-text-top" id="evalScoreTop"></div>
        <div class="eval-fill-black" id="evalBlack" style="height: 50%;"></div>
        <div class="eval-fill-white" id="evalWhite"></div>
        <div class="eval-score-text eval-text-bottom" id="evalScoreBottom">+0.0</div>
      </div>

      <div class="board-wrapper">
        <div id="board">
          <div id="promoModal">
            <div class="promo-card">
              <div style="font-weight:700;">Select Promotion:</div>
              <div class="promo-pieces" id="promoButtons"></div>
            </div>
          </div>
        </div>
        <div class="status-strip">
          <div><span class="pulse-dot" id="pulseDot"></span><span id="statusText">Ready</span></div>
          <button id="soundToggleBtn" onclick="toggleSound()">🔊 Sound On</button>
        </div>
      </div>
    </div>

    <div class="sidebar">
      <div class="card">
        <div class="card-title">Quick Actions</div>
        <div class="btn-row">
          <button class="primary" onclick="newGame()">★ New Game</button>
          <button onclick="undoMove()">⟲ Takeback</button>
          <button onclick="flipBoard()">⇄ Flip Board</button>
          <button class="success" onclick="forceMove()">⚡ Move Now</button>
        </div>
      </div>

      <div class="card">
        <div class="card-title">Engine Telemetry</div>
        <div class="telemetry-grid">
          <div class="telem-item"><div class="telem-label">EVALUATION</div><div class="telem-val" id="telemEval">0.00</div></div>
          <div class="telem-item"><div class="telem-label">DEPTH</div><div class="telem-val" id="telemDepth">Depth 0</div></div>
          <div class="telem-item"><div class="telem-label">NODES</div><div class="telem-val" id="telemNodes">0</div></div>
          <div class="telem-item"><div class="telem-label">SPEED</div><div class="telem-val" id="telemNps">0 NPS</div></div>
          <div class="pv-row" id="telemPv">—</div>
        </div>
      </div>

      <div class="card">
        <div class="card-title">Move History</div>
        <div class="history-box" id="historyBox">
          <table>
            <thead><tr><th>#</th><th>White</th><th>Black</th></tr></thead>
            <tbody id="historyTbody"></tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <div class="card-title">Match & Engine Settings</div>
        <div class="settings-grid">
          <div>Mode:</div>
          <select id="modeSelect" onchange="updateSettings()">
            <option value="human_vs_engine">Human (White) vs Mahix</option>
            <option value="engine_vs_human">Mahix vs Human (Black)</option>
            <option value="human_vs_human">Human vs Human</option>
            <option value="engine_vs_engine">Mahix vs Mahix (Self-Play)</option>
          </select>

          <div>Evaluator:</div>
          <select id="evaluatorSelect" onchange="updateSettings()">
            <option value="egs_full">egs_full (Adaptive Verifier)</option>
            <option value="dlr_t4">dlr_t4 (DLR 4-step)</option>
            <option value="dlr_t1">dlr_t1 (DLR 1-step)</option>
            <option value="tactical_adaptive">tactical_adaptive</option>
            <option value="baseline">baseline (SmallValueNet)</option>
          </select>

          <div>Time / Move:</div>
          <div class="slider-container">
            <input type="range" id="timeSlider" min="0.2" max="10.0" step="0.1" value="1.5" onchange="updateSettings()" oninput="timeVal.innerText = this.value + 's'">
            <span id="timeVal" style="width:36px; font-weight:700;">1.5s</span>
          </div>

          <div>Max Depth:</div>
          <div class="slider-container">
            <input type="range" id="depthSlider" min="1" max="20" step="1" value="10" onchange="updateSettings()" oninput="depthVal.innerText = this.value">
            <span id="depthVal" style="width:36px; font-weight:700;">10</span>
          </div>
        </div>

        <div class="btn-row" style="margin-top:12px;">
          <button onclick="copyFen()">📋 Copy FEN</button>
          <button onclick="promptLoadFen()">📥 Load FEN</button>
          <button onclick="copyPgn()">📜 Copy PGN</button>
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
    let soundEnabled = true;
    let pendingPromo = null;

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
      document.getElementById("soundToggleBtn").innerText = soundEnabled ? "🔊 Sound On" : "🔇 Sound Off";
    }

    // Board Generation
    const boardEl = document.getElementById("board");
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

          sq.onclick = () => onSquareClick(sqId);
          boardEl.appendChild(sq);
        }
      }
    }

    async function fetchState() {
      try {
        const res = await fetch("/api/state");
        const data = await res.json();
        renderState(data);
      } catch (e) {
        console.error("Failed to fetch state:", e);
      }
    }

    function renderState(data) {
      currentFen = data.fen;
      isSearching = data.is_searching;
      legalMoves = data.legal_moves || [];

      // Status & Pulse
      const pulseDot = document.getElementById("pulseDot");
      const statusText = document.getElementById("statusText");
      if (isSearching) {
        pulseDot.className = "pulse-dot thinking";
        statusText.innerText = "Mahix is thinking...";
      } else {
        pulseDot.className = "pulse-dot";
        statusText.innerText = data.status_text;
      }

      // Telemetry
      const telem = data.telemetry || {};
      const evalW = telem.eval_white !== undefined ? telem.eval_white : 0;
      const isMate = telem.is_mate;
      const mateMoves = telem.mate_moves;

      let evalText = (evalW > 0 ? "+" : "") + evalW.toFixed(2);
      if (isMate) evalText = (mateMoves > 0 ? "+M" : "-M") + Math.abs(mateMoves);

      document.getElementById("telemEval").innerText = evalText;
      document.getElementById("telemDepth").innerText = "Depth " + (telem.depth || 0);
      document.getElementById("telemNodes").innerText = (telem.nodes || 0).toLocaleString();
      document.getElementById("telemNps").innerText = (telem.nps || 0).toLocaleString() + " NPS";
      document.getElementById("telemPv").innerText = telem.pv_san ? telem.pv_san : (telem.pv ? telem.pv.join(" ") : "—");

      // Evaluation Bar Fill
      updateEvalBar(evalW, isMate, mateMoves);

      // Render Pieces on Squares
      const pieces = parseFen(data.fen);
      document.querySelectorAll(".square").forEach(sq => {
        const sqId = sq.dataset.square;
        // Clear piece images & markers
        sq.querySelectorAll(".piece, .dot-dest, .ring-capture").forEach(el => el.remove());
        sq.classList.remove("highlight", "selected", "check");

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

        // Place Piece
        const p = pieces[sqId];
        if (p) {
          const img = document.createElement("img");
          img.className = "piece";
          img.src = `/api/pieces/${p}.svg`;
          sq.appendChild(img);
        }

        // Show Legal Destinations
        if (selectedSquare) {
          const matches = legalMoves.filter(m => m.startsWith(selectedSquare));
          const destMatch = matches.find(m => m.slice(2, 4) === sqId);
          if (destMatch) {
            const isCap = !!pieces[sqId];
            const marker = document.createElement("div");
            marker.className = isCap ? "ring-capture" : "dot-dest";
            sq.appendChild(marker);
          }
        }
      });

      // Move History Table
      const tbody = document.getElementById("historyTbody");
      tbody.innerHTML = "";
      const history = data.history || [];
      for (let i = 0; i < history.length; i += 2) {
        const tr = document.createElement("tr");
        const num = (i / 2) + 1;
        const w = history[i] ? history[i].san : "";
        const b = history[i + 1] ? history[i + 1].san : "";
        tr.innerHTML = `<td style="color:var(--text-dim);">${num}.</td><td><b>${w}</b></td><td><b>${b}</b></td>`;
        tbody.appendChild(tr);
      }
      const historyBox = document.getElementById("historyBox");
      historyBox.scrollTop = historyBox.scrollHeight;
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

    function updateEvalBar(evalW, isMate, mateMoves) {
      let whitePct = 0.5;
      if (isMate) {
        whitePct = mateMoves > 0 ? 1.0 : 0.0;
      } else {
        const cp = evalW * 100.0;
        whitePct = 1.0 / (1.0 + Math.exp(-0.0035 * cp));
      }
      whitePct = Math.max(0.04, Math.min(0.96, whitePct));
      if (isFlipped) whitePct = 1.0 - whitePct;

      const blackHeightPct = (1.0 - whitePct) * 100;
      document.getElementById("evalBlack").style.height = `${blackHeightPct}%`;

      const scoreText = (evalW > 0 ? "+" : "") + evalW.toFixed(1);
      const topEl = document.getElementById("evalScoreTop");
      const botEl = document.getElementById("evalScoreBottom");

      if (whitePct >= 0.5) {
        topEl.innerText = "";
        botEl.innerText = isMate ? (mateMoves > 0 ? "+M" : "-M") + Math.abs(mateMoves) : scoreText;
      } else {
        botEl.innerText = "";
        topEl.innerText = isMate ? (mateMoves > 0 ? "+M" : "-M") + Math.abs(mateMoves) : scoreText;
      }
    }

    async function onSquareClick(sqId) {
      if (isSearching) return;
      if (audioCtx.state === 'suspended') audioCtx.resume();

      if (selectedSquare) {
        const uciPrefix = selectedSquare + sqId;
        const candidates = legalMoves.filter(m => m.startsWith(uciPrefix));
        if (candidates.length > 0) {
          if (candidates.some(m => m.length === 5)) {
            // Pawn promotion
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
          sendMove(pendingPromo.from, pendingPromo.to, p.type);
          selectedSquare = null;
        };
        btnContainer.appendChild(btn);
      });
      modal.style.display = "flex";
    }

    async function sendMove(from, to, promotion=null) {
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
      fetchState();
    }

    async function newGame() {
      await fetch("/api/new_game", { method: "POST" });
      selectedSquare = null;
      fetchState();
    }

    async function undoMove() {
      await fetch("/api/undo", { method: "POST" });
      selectedSquare = null;
      fetchState();
    }

    async function forceMove() {
      await fetch("/api/force_move", { method: "POST" });
      fetchState();
    }

    function flipBoard() {
      isFlipped = !isFlipped;
      initBoard();
      fetchState();
    }

    async function updateSettings() {
      const mode = document.getElementById("modeSelect").value;
      const evaluator = document.getElementById("evaluatorSelect").value;
      const timeLimit = parseFloat(document.getElementById("timeSlider").value);
      const depthLimit = parseInt(document.getElementById("depthSlider").value);

      await fetch("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode, evaluator, time_limit: timeLimit, depth_limit: depthLimit })
      });
      fetchState();
    }

    function copyFen() {
      navigator.clipboard.writeText(currentFen);
      alert("FEN copied to clipboard:\\n" + currentFen);
    }

    async function promptLoadFen() {
      const fen = prompt("Paste FEN string:", currentFen);
      if (fen) {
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
      alert("PGN copied to clipboard!");
    }

    // Auto-polling loop
    initBoard();
    fetchState();
    setInterval(fetchState, 350);
  </script>
</body>
</html>
"""


class ChessWebHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        # Suppress noisy HTTP request logging in terminal
        pass

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/" or path == "/index.html":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode("utf-8"))

        elif path.startswith("/api/pieces/"):
            # /api/pieces/N.svg
            piece_sym = path.split("/")[-1].replace(".svg", "")
            if len(piece_sym) == 1:
                piece = chess.Piece.from_symbol(piece_sym)
                svg_data = chess.svg.piece(piece, size=60)
                self.send_response(200)
                self.send_header("Content-Type", "image/svg+xml")
                self.end_headers()
                self.wfile.write(svg_data.encode("utf-8"))
            else:
                self.send_response(404)
                self.end_headers()

        elif path == "/api/state":
            king_sq = controller.board.king(controller.board.turn)
            king_str = chess.square_name(king_sq) if king_sq is not None else None
            last_mv = controller.history[-1].move if controller.history else None

            payload = {
                "fen": controller.board.fen(),
                "turn": "white" if controller.board.turn == chess.WHITE else "black",
                "is_searching": controller.is_searching,
                "is_check": controller.board.is_check(),
                "king_square": king_str,
                "is_game_over": controller.board.is_game_over(),
                "status_text": controller.get_game_status_text(),
                "legal_moves": [m.uci() for m in controller.board.legal_moves],
                "last_move": {
                    "from": chess.square_name(last_mv.from_square),
                    "to": chess.square_name(last_mv.to_square),
                } if last_mv else None,
                "telemetry": controller.last_telemetry,
                "history": [
                    {"san": r.san, "move": r.move.uci()} for r in controller.history
                ],
            }
            self._send_json(payload)

        elif path == "/api/pgn":
            self._send_json({"pgn": controller.export_pgn()})

        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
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
                is_cap = controller.board.is_capture(move)
                success = controller.make_human_move(move)
                is_chk = controller.board.is_check()
                self._send_json({"success": success, "is_capture": is_cap, "is_check": is_chk})
            except Exception as e:
                self._send_json({"success": False, "error": str(e)})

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
                controller.game_mode = mode
                if mode == "human_vs_engine":
                    controller.human_color = chess.WHITE
                elif mode == "engine_vs_human":
                    controller.human_color = chess.BLACK
                controller._check_engine_turn()

            evaluator = body.get("evaluator")
            if evaluator and evaluator != controller.evaluator_type:
                controller.set_evaluator_config(evaluator)

            if "time_limit" in body:
                controller.time_limit = float(body["time_limit"])
            if "depth_limit" in body:
                controller.max_depth = int(body["depth_limit"])

            self._send_json({"success": True})

        else:
            self.send_response(404)
            self.end_headers()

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
        resp = json.dumps(data).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(resp)))
        self.end_headers()
        self.wfile.write(resp)


def find_available_port(start_port=8080, max_attempts=20):
    for port in range(start_port, start_port + max_attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return start_port


def main():
    parser = argparse.ArgumentParser(description="EvilTwin Web Chess GUI")
    parser.add_argument("--port", type=int, default=8080, help="Local HTTP server port")
    parser.add_argument("--no-browser", action="store_true", help="Don't automatically open web browser")
    args = parser.parse_args()

    port = find_available_port(args.port)
    server_address = ("127.0.0.1", port)
    httpd = HTTPServer(server_address, ChessWebHandler)

    url = f"http://127.0.0.1:{port}"
    print("=" * 64)
    print(f" EvilTwin / Mahix 1.0 — Web Chess GUI running at:")
    print(f" -> {url}")
    print("=" * 64)
    print("Press Ctrl+C to stop the server.")

    # Preload engine evaluator asynchronously
    controller.load_evaluator_async()

    if not args.no_browser:
        webbrowser.open(url)

    try:
        httpd.serve_forever()
    except (KeyboardInterrupt, SystemExit):
        print("\nShutting down Mahix Web Server...")
        httpd.server_close()


if __name__ == "__main__":
    main()
