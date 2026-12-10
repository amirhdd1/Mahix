import { MahixSceneCore } from './scene_core.js';
import { Board3D } from './board_3d.js';
import { NNUE3D } from './nnue_3d.js';
import { Tree3D } from './tree_3d.js';
import { Particles3D } from './particles_3d.js';
import { HudController } from './hud.js';

const CAMERA_NAMES = ['overview', 'board', 'nnue', 'tree', 'fusion'];
const MAX_NNUE_CACHE = 200;

class MahixObservatoryApp {
  constructor() {
    this.hud = new HudController();
    this.nnueCache = new Map();

    this.state = {
      meta: null,
      modelPath: '',
      rootFen: '',
      fen: '',
      depth: 3,
      lastMove: null,
      undoStack: [],
      legalMoves: [],
      analysis: null,
      activeNnue: null,
      selectedNodeId: 0,
      selectedCandidateUci: null,
      highlightSq: null,
      stepIndex: 0,
      isPlaying: false,
      speed: 1,
      cameraPreset: 'overview',
      activeTab: 'decision',
      layers: {
        heatmap: true,
        synapses: true,
        pruned: true,
        qsearch: true,
        pulses: false,
      },
    };

    this._analyzeSeq = 0;
    this._inspectSeq = 0;
    this._playAccum = 0;
    this._mediaRecorder = null;
    this._recChunks = [];
    this._recAutoStartedPlay = false;

    this._initScene();
    this._bindUi();
    this._exposeDebugApi();
  }

  _initScene() {
    const viewport = document.getElementById('viewport');
    this.sceneCore = new MahixSceneCore(viewport, {
      onHover: (meta, clientX, clientY) => {
        if (meta) {
          this.hud.showTooltip(meta, clientX, clientY);
        } else {
          this.hud.hideTooltip();
        }
      },
      onClick: (meta) => {
        if (!meta) {
          this.board3d.setSelectedSquare(null, []);
          return;
        }
        if (meta.kind === 'piece' || meta.kind === 'square') {
          this.board3d.handleSquareClick(meta.sq, this.state.legalMoves);
        } else if (meta.kind === 'tree_node') {
          const nid = meta.node_id ?? meta.node?.id;
          if (nid !== undefined && nid !== null) {
            this.selectNode(nid, { pausePlayback: true });
          }
        } else if (meta.kind === 'bucket' && meta.bucket_type === 'phase') {
          this.switchTab('nnue');
        } else if (meta.kind === 'neuron') {
          this.nnue3d.update(this.state.activeNnue, {
            showSynapses: this.state.layers.synapses,
            selectedNeuron: meta,
          });
          this.switchTab('nnue');
        }
      },
    });

    this.board3d = new Board3D(this.sceneCore, {
      onUserMove: (_fromSq, _toSq, uci) => {
        if (uci) this.makeMove(uci);
      },
    });

    this.nnue3d = new NNUE3D(this.sceneCore);
    this.tree3d = new Tree3D(this.sceneCore, {
      onSelectNode: (nodeId) => this.selectNode(nodeId, { pausePlayback: true }),
    });
    this.particles3d = new Particles3D(this.sceneCore);

    this.sceneCore.setUpdateHook((dt) => {
      if (this.state.isPlaying) {
        this._advancePlayback(dt);
      }
      if (this.state.layers.pulses) {
        this.particles3d.update(dt);
      }
    });
  }

  _bindUi() {
    // Dynamically keep left/right floating panels below the top bar
    const topBar = document.getElementById('topBar');
    const syncTopClear = () => {
      if (!topBar) return;
      const clearPx = Math.ceil(topBar.offsetTop + topBar.offsetHeight + 10);
      document.documentElement.style.setProperty('--top-clear', `${clearPx}px`);
    };
    syncTopClear();
    if (topBar && typeof ResizeObserver !== 'undefined') {
      new ResizeObserver(syncTopClear).observe(topBar);
    }
    window.addEventListener('resize', syncTopClear);

    // Top bar controls
    const modelSelect = document.getElementById('modelSelect');
    const presetSelect = document.getElementById('presetSelect');
    const fenInput = document.getElementById('fenInput');
    const loadFenBtn = document.getElementById('loadFenBtn');
    const depthSelect = document.getElementById('depthSelect');
    const playBestBtn = document.getElementById('playBestBtn');
    const undoBtn = document.getElementById('undoBtn');
    const resetBtn = document.getElementById('resetBtn');

    modelSelect.addEventListener('change', (e) => {
      this.selectModel(e.target.value);
    });

    presetSelect.addEventListener('change', (e) => {
      if (e.target.value) this.loadPreset(e.target.value);
    });

    loadFenBtn.addEventListener('click', () => {
      const fen = fenInput.value.trim();
      if (fen) {
        this.state.undoStack = [];
        this.analyzePosition(fen, { lastMove: null });
      }
    });

    fenInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        loadFenBtn.click();
      }
    });

    depthSelect.addEventListener('change', (e) => {
      this.state.depth = parseInt(e.target.value, 10) || 3;
      if (this.state.rootFen) {
        this.analyzePosition(this.state.rootFen, { lastMove: this.state.lastMove });
      }
    });

    playBestBtn.addEventListener('click', () => this.playBestMove());
    undoBtn.addEventListener('click', () => this.undoMove());
    resetBtn.addEventListener('click', () => this.resetAll());

    // Camera preset pills
    document.querySelectorAll('.cam-pill').forEach((btn) => {
      btn.addEventListener('click', () => this.setCamera(btn.dataset.cam));
    });

    // Left panel collapse & layer toggles
    const leftPanel = document.getElementById('leftPanel');
    const leftToggle = document.getElementById('leftToggle');
    leftToggle.addEventListener('click', () => {
      const collapsed = leftPanel.classList.toggle('collapsed');
      leftToggle.textContent = collapsed ? '▸' : '▾';
      leftToggle.setAttribute('aria-expanded', String(!collapsed));
    });

    document.querySelectorAll('.layer-pill').forEach((btn) => {
      btn.addEventListener('click', () => {
        const layer = btn.dataset.layer;
        const nextVal = !this.state.layers[layer];
        this.state.layers[layer] = nextVal;
        btn.classList.toggle('active', nextVal);
        this._applyLayerVisibility();
      });
    });

    // Right inspector collapse & tabs
    const inspectorPanel = document.getElementById('inspectorPanel');
    const inspectorToggle = document.getElementById('inspectorToggle');
    inspectorToggle.addEventListener('click', () => {
      const collapsed = inspectorPanel.classList.toggle('collapsed');
      document.body.classList.toggle('inspector-collapsed', collapsed);
      inspectorToggle.textContent = collapsed ? '❮' : '❯';
      inspectorToggle.setAttribute('aria-expanded', String(!collapsed));
    });

    document.querySelectorAll('.tab-btn').forEach((btn) => {
      btn.addEventListener('click', () => this.switchTab(btn.dataset.tab));
    });

    // Timeline controls
    document.getElementById('playPauseBtn').addEventListener('click', () => this.togglePlay());
    document.getElementById('stepBackBtn').addEventListener('click', () => {
      this.pause();
      this.setStep(this.state.stepIndex - 1);
    });
    document.getElementById('stepFwdBtn').addEventListener('click', () => {
      this.pause();
      this.setStep(this.state.stepIndex + 1);
    });
    document.getElementById('jumpStartBtn').addEventListener('click', () => {
      this.pause();
      this.setStep(0);
    });
    document.getElementById('jumpEndBtn').addEventListener('click', () => {
      this.pause();
      const events = this.state.analysis?.search?.events || [];
      this.setStep(Math.max(0, events.length - 1));
    });

    document.querySelectorAll('.speed-pill').forEach((btn) => {
      btn.addEventListener('click', () => {
        const spd = parseFloat(btn.dataset.speed) || 1;
        this.state.speed = spd;
        document.querySelectorAll('.speed-pill').forEach((b) => b.classList.toggle('active', b === btn));
      });
    });

    const recordClipBtn = document.getElementById('recordClipBtn');
    if (recordClipBtn) {
      recordClipBtn.addEventListener('click', () => this.toggleRecording());
    }

    const slider = document.getElementById('timelineSlider');
    slider.addEventListener('input', (e) => {
      this.pause();
      this.setStep(parseInt(e.target.value, 10) || 0);
    });

    // Keyboard shortcuts
    window.addEventListener('keydown', (e) => {
      const el = document.activeElement;
      if (el && (el.tagName === 'INPUT' || el.tagName === 'SELECT' || el.tagName === 'TEXTAREA' || el.isContentEditable)) {
        return;
      }
      if (e.key >= '1' && e.key <= '5') {
        const idx = parseInt(e.key, 10) - 1;
        this.setCamera(CAMERA_NAMES[idx]);
      } else if (e.code === 'Space') {
        e.preventDefault();
        this.togglePlay();
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault();
        this.pause();
        this.setStep(this.state.stepIndex - 1);
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        this.pause();
        this.setStep(this.state.stepIndex + 1);
      } else if (e.key === 'r' || e.key === 'R') {
        this.setCamera('overview');
      }
    });
  }

  async init() {
    this.hud.showToast('Loading models & presets...', 0);
    try {
      const resp = await fetch('/api/meta');
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const meta = await resp.json();
      this.state.meta = meta;
      this._populateMetaSelectors(meta);

      const defaultModel = meta.default_model || meta.models?.[0]?.path || '';
      const defaultFen = meta.default_fen || meta.presets?.[0]?.fen || 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';

      this.state.modelPath = defaultModel;
      document.getElementById('modelSelect').value = defaultModel;
      document.getElementById('fenInput').value = defaultFen;

      await this.analyzePosition(defaultFen, { lastMove: null });
    } catch (err) {
      console.error('Initialization failed:', err);
      this.hud.showToast(`Startup failed: ${err.message}`, 5000);
    }
  }

  _populateMetaSelectors(meta) {
    const modelSel = document.getElementById('modelSelect');
    modelSel.innerHTML = '';
    for (const m of meta.models || []) {
      const opt = document.createElement('option');
      opt.value = m.path;
      opt.textContent = m.label || m.name || m.id || m.path;
      modelSel.appendChild(opt);
    }

    const presetSel = document.getElementById('presetSelect');
    presetSel.innerHTML = '';
    for (const p of meta.presets || []) {
      const opt = document.createElement('option');
      opt.value = p.id;
      opt.textContent = p.name || p.id;
      opt.title = p.description || '';
      presetSel.appendChild(opt);
    }
  }

  async analyzePosition(fen, { lastMove = null } = {}) {
    const seq = ++this._analyzeSeq;
    this.pause();
    this.state.highlightSq = null;
    this.state.selectedCandidateUci = null;
    this.hud.showToast(`Analyzing depth D${this.state.depth}...`, 0);

    try {
      const resp = await fetch('/api/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          fen,
          model_path: this.state.modelPath,
          depth: this.state.depth,
        }),
      });
      if (!resp.ok) throw new Error(`Analyze HTTP ${resp.status}`);
      const data = await resp.json();
      if (seq !== this._analyzeSeq) return null;
      if (data.ok === false) throw new Error(data.error || 'Analysis failed');

      this.state.analysis = data;
      this.state.rootFen = data.fen || fen;
      this.state.fen = this.state.rootFen;
      this.state.lastMove = lastMove;
      this.state.legalMoves = data.legal_moves || [];
      this.state.activeNnue = data.nnue || null;
      this.state.selectedNodeId = data.search?.root_id ?? 0;

      if (data.nnue) {
        const rootKey = `${this.state.rootFen}|${this.state.modelPath}||`;
        this.nnueCache.set(rootKey, data.nnue);
      }

      document.getElementById('fenInput').value = this.state.rootFen;

      // Sync preset dropdown if FEN matches one
      const matchedPreset = (this.state.meta?.presets || []).find((p) => p.fen === this.state.rootFen);
      if (matchedPreset) {
        document.getElementById('presetSelect').value = matchedPreset.id;
      }

      const events = data.search?.events || [];
      this.state.stepIndex = Math.max(0, events.length - 1);

      // Update 3D scene
      this.board3d.setPosition(
        this.state.rootFen,
        this.state.activeNnue,
        data.root_candidates || [],
        {
          showHeatmap: this.state.layers.heatmap,
          lastMove: this.state.lastMove,
          legalMoves: [],
          highlightSq: null,
          selectedSq: null,
        }
      );

      this.nnue3d.update(this.state.activeNnue, {
        showSynapses: this.state.layers.synapses,
      });

      this.tree3d.buildTree(data.search || {}, {
        showPruned: this.state.layers.pruned,
        showQSearch: this.state.layers.qsearch,
      });
      this.tree3d.setPlaybackStep(this.state.stepIndex, events, this.state.selectedNodeId);

      this._syncParticleAnchors();
      this._renderAllHud();
      this.hud.renderDepthMarkers(events);
      this.hud.renderTimeline(events, this.state.stepIndex);
      this.hud.hideToast();
      return data;
    } catch (err) {
      if (seq === this._analyzeSeq) {
        console.error('Analyze failed:', err);
        this.hud.showToast(`Analyze error: ${err.message}`, 4000);
      }
      return null;
    }
  }

  async selectNode(nodeId, { pausePlayback = true } = {}) {
    if (pausePlayback) this.pause();
    const search = this.state.analysis?.search;
    const nodes = search?.nodes_list || [];
    const node = nodes.find((n) => n.id === nodeId) || nodes[0];
    if (!node) return;

    this.state.selectedNodeId = node.id;
    const events = search?.events || [];

    // Also sync stepIndex to the event corresponding to this node if found
    const evIdx = events.findIndex((ev) => ev.node_id === node.id);
    if (evIdx >= 0) {
      this.state.stepIndex = evIdx;
      this.hud.renderTimeline(events, evIdx);
    }

    this.tree3d.setPlaybackStep(this.state.stepIndex, events, node.id);
    this.hud.renderSearchTab(search, node);

    const parentNode = node.parent_id !== null && node.parent_id !== undefined
      ? nodes.find((n) => n.id === node.parent_id)
      : null;
    const targetFen = node.fen || this.state.rootFen;
    const prevFen = parentNode?.fen || '';
    const moveUci = node.move_uci || '';

    const nnueData = await this._inspectNnueCached(targetFen, prevFen, moveUci);
    if (!nnueData) return;

    // Guard against stale selection if user clicked another node meanwhile
    if (this.state.selectedNodeId !== node.id) return;

    this.state.fen = targetFen;
    this.state.activeNnue = nnueData;

    const isRoot = node.id === (search?.root_id ?? 0);
    const cands = isRoot ? (this.state.analysis?.root_candidates || []) : [];

    this.board3d.setPosition(targetFen, nnueData, cands, {
      showHeatmap: this.state.layers.heatmap,
      lastMove: isRoot ? this.state.lastMove : (moveUci || null),
      legalMoves: [],
      highlightSq: this.state.highlightSq,
      selectedSq: null,
    });

    this.nnue3d.update(nnueData, {
      showSynapses: this.state.layers.synapses,
    });

    this._syncParticleAnchors();
    this.hud.renderNnueTab(nnueData, this.state.highlightSq, (feat) => this._onSelectPieceContrib(feat));
  }

  async _inspectNnueCached(fen, prevFen = '', moveUci = '') {
    const key = `${fen}|${this.state.modelPath}|${prevFen}|${moveUci}`;
    if (this.nnueCache.has(key)) {
      const cached = this.nnueCache.get(key);
      // Refresh LRU order
      this.nnueCache.delete(key);
      this.nnueCache.set(key, cached);
      return cached;
    }

    const seq = ++this._inspectSeq;
    try {
      const payload = {
        fen,
        model_path: this.state.modelPath,
      };
      if (prevFen && moveUci) {
        payload.prev_fen = prevFen;
        payload.move_uci = moveUci;
      }
      const resp = await fetch('/api/nnue_inspect', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (!resp.ok) throw new Error(`NNUE inspect HTTP ${resp.status}`);
      const data = await resp.json();
      if (data.ok === false || !data.nnue) throw new Error(data.error || 'Invalid nnue payload');

      if (this.nnueCache.size >= MAX_NNUE_CACHE) {
        const oldestKey = this.nnueCache.keys().next().value;
        this.nnueCache.delete(oldestKey);
      }
      this.nnueCache.set(key, data.nnue);
      if (data.legal_moves && fen === this.state.fen) {
        this.state.legalMoves = data.legal_moves;
      }
      if (seq !== this._inspectSeq) {
        // Still return data so cache stays valid, caller checks selectedNodeId
      }
      return data.nnue;
    } catch (err) {
      console.error('NNUE inspect error:', err);
      this.hud.showToast(`NNUE inspect error: ${err.message}`, 3000);
      return null;
    }
  }

  async makeMove(moveUci, fenOverride = null) {
    if (!moveUci) return null;
    const baseFen = fenOverride || this.state.fen || this.state.rootFen;
    try {
      const resp = await fetch('/api/move', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          fen: baseFen,
          move_uci: moveUci,
        }),
      });
      if (!resp.ok) throw new Error(`Move HTTP ${resp.status}`);
      const data = await resp.json();
      if (!data.valid || data.ok === false) {
        this.hud.showToast(`Illegal move: ${moveUci}`, 2200);
        return null;
      }

      this.state.undoStack.push({
        fen: baseFen,
        lastMove: this.state.lastMove,
      });
      await this.analyzePosition(data.fen, { lastMove: data.move_uci || moveUci });
      return data;
    } catch (err) {
      console.error('Move failed:', err);
      this.hud.showToast(`Move failed: ${err.message}`, 3000);
      return null;
    }
  }

  async playBestMove() {
    const bestUci = this.state.analysis?.search?.best_move_uci
      || this.state.analysis?.native_verdict?.best_move_uci;
    if (!bestUci) {
      this.hud.showToast('No best move available', 2000);
      return;
    }
    await this.makeMove(bestUci, this.state.rootFen);
  }

  async undoMove() {
    if (this.state.undoStack.length === 0) {
      this.hud.showToast('Nothing to undo', 1500);
      return;
    }
    const prev = this.state.undoStack.pop();
    await this.analyzePosition(prev.fen, { lastMove: prev.lastMove });
  }

  async resetAll() {
    this.state.undoStack = [];
    this.setCamera('overview');
    const defaultFen = this.state.meta?.default_fen
      || this.state.meta?.presets?.[0]?.fen
      || 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';
    await this.analyzePosition(defaultFen, { lastMove: null });
  }

  _onSelectPieceContrib(feat) {
    const nextSq = this.state.highlightSq === feat.sq_name ? null : feat.sq_name;
    this.state.highlightSq = nextSq;
    this.board3d.highlightSquare(nextSq);
    this.hud.renderNnueTab(this.state.activeNnue, this.state.highlightSq, (f) => this._onSelectPieceContrib(f));
  }

  _onSelectCandidate(cand) {
    this.state.selectedCandidateUci = cand.uci;
    const nodes = this.state.analysis?.search?.nodes_list || [];
    const match = nodes.find((n) => n.ply === 1 && n.move_uci === cand.uci);
    this._renderDecision();
    if (match) {
      this.selectNode(match.id, { pausePlayback: true });
    } else if (cand.uci) {
      this.board3d.highlightSquare(cand.uci.slice(2, 4));
    }
  }

  _renderAllHud() {
    this._renderDecision();
    this.hud.renderNnueTab(this.state.activeNnue, this.state.highlightSq, (f) => this._onSelectPieceContrib(f));
    const nodes = this.state.analysis?.search?.nodes_list || [];
    const selNode = nodes.find((n) => n.id === this.state.selectedNodeId) || nodes[0];
    this.hud.renderSearchTab(this.state.analysis?.search, selNode);
  }

  _renderDecision() {
    this.hud.renderDecisionTab(
      this.state.analysis,
      this.state.selectedCandidateUci,
      (cand) => this._onSelectCandidate(cand)
    );
  }

  _applyLayerVisibility() {
    const l = this.state.layers;
    this.board3d.setHeatmapVisible(l.heatmap);
    this.nnue3d.setSynapsesVisible(l.synapses);
    this.tree3d.setLayerVisibility({ showPruned: l.pruned, showQSearch: l.qsearch });
    this.particles3d.setEnabled(l.pulses);
  }

  _syncParticleAnchors() {
    const nnueAnchors = this.nnue3d.getAnchors ? this.nnue3d.getAnchors() : {};
    this.particles3d.setAnchors({
      ...nnueAnchors,
      boardPos: this.board3d.getActiveAnchorWorldPos(),
      outputPos: this.nnue3d.getOutputPrismWorldPos(),
      treePos: this.tree3d.getActiveNodeWorldPos(),
    });
  }

  setCamera(name) {
    if (!CAMERA_NAMES.includes(name)) return;
    this.state.cameraPreset = name;
    this.sceneCore.setCameraPreset(name);
    document.querySelectorAll('.cam-pill').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.cam === name);
    });
  }

  switchTab(tabName) {
    if (!['decision', 'nnue', 'search'].includes(tabName)) return;
    this.state.activeTab = tabName;
    document.querySelectorAll('.tab-btn').forEach((btn) => {
      const active = btn.dataset.tab === tabName;
      btn.classList.toggle('active', active);
      btn.setAttribute('aria-selected', String(active));
    });
    document.querySelectorAll('.tab-pane').forEach((pane) => {
      pane.classList.toggle('active', pane.id === `tab-${tabName}`);
    });
  }

  setStep(idx) {
    const events = this.state.analysis?.search?.events || [];
    if (events.length === 0) {
      this.state.stepIndex = 0;
      this.hud.renderTimeline([], 0);
      return;
    }
    const clamped = Math.max(0, Math.min(idx, events.length - 1));
    this.state.stepIndex = clamped;

    const ev = events[clamped];
    if (ev && ev.node_id !== undefined && ev.node_id !== null) {
      this.state.selectedNodeId = ev.node_id;
      const nodes = this.state.analysis?.search?.nodes_list || [];
      const node = nodes.find((n) => n.id === ev.node_id);
      if (node) {
        this.hud.renderSearchTab(this.state.analysis.search, node);
      }
    }

    this.tree3d.setPlaybackStep(clamped, events, this.state.selectedNodeId);
    this._syncParticleAnchors();
    this.hud.renderTimeline(events, clamped);
  }

  togglePlay() {
    if (this.state.isPlaying) {
      this.pause();
    } else {
      this.play();
    }
  }

  play() {
    const events = this.state.analysis?.search?.events || [];
    if (events.length <= 1) return;
    if (this.state.stepIndex >= events.length - 1) {
      this.setStep(0);
    }
    this.state.isPlaying = true;
    this._playAccum = 0;
    document.getElementById('playPauseBtn').textContent = '⏸ Pause';
  }

  pause() {
    this.state.isPlaying = false;
    this._playAccum = 0;
    const btn = document.getElementById('playPauseBtn');
    if (btn) btn.textContent = '▶ Play';
  }

  _advancePlayback(dt) {
    const events = this.state.analysis?.search?.events || [];
    if (events.length === 0) {
      this.pause();
      return;
    }
    const interval = 0.16 / Math.max(0.25, this.state.speed);
    this._playAccum += dt;
    while (this._playAccum >= interval) {
      this._playAccum -= interval;
      if (this.state.stepIndex >= events.length - 1) {
        this.pause();
        if (this._mediaRecorder && this._mediaRecorder.state === 'recording' && this._recAutoStartedPlay) {
          this.stopRecording();
        }
        return;
      }
      this.setStep(this.state.stepIndex + 1);
    }
  }

  toggleRecording() {
    if (this._mediaRecorder && this._mediaRecorder.state === 'recording') {
      this.stopRecording();
    } else {
      this.startRecording();
    }
  }

  startRecording() {
    const canvas = this.sceneCore?.renderer?.domElement;
    if (!canvas || typeof canvas.captureStream !== 'function' || typeof MediaRecorder === 'undefined') {
      this.hud.showToast('WebGL MediaRecorder is not supported in this browser.', 4000);
      return;
    }

    const candidates = [
      'video/mp4;codecs=avc1.42E01E',
      'video/mp4',
      'video/webm;codecs=vp9',
      'video/webm;codecs=vp8',
      'video/webm',
    ];
    let mimeType = '';
    for (const cand of candidates) {
      if (MediaRecorder.isTypeSupported(cand)) {
        mimeType = cand;
        break;
      }
    }

    const stream = canvas.captureStream(30);
    const opts = mimeType ? { mimeType, videoBitsPerSecond: 3500000 } : { videoBitsPerSecond: 3500000 };
    this._recChunks = [];
    const recorder = new MediaRecorder(stream, opts);
    const chosenMime = recorder.mimeType || mimeType || 'video/webm';

    recorder.ondataavailable = (ev) => {
      if (ev.data && ev.data.size > 0) this._recChunks.push(ev.data);
    };
    recorder.onstop = () => {
      const ext = chosenMime.includes('mp4') ? 'mp4' : 'webm';
      const filename = `visualizer_3d_demo.${ext}`;
      const blob = new Blob(this._recChunks, { type: chosenMime });
      this._recChunks = [];
      this._mediaRecorder = null;
      this._recAutoStartedPlay = false;

      const btn = document.getElementById('recordClipBtn');
      if (btn) {
        btn.textContent = '● Rec';
        btn.classList.remove('recording');
      }

      if (blob.size > 0) {
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = filename;
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 4000);
        this.hud.showToast(`Saved ${filename} (${(blob.size / (1024 * 1024)).toFixed(2)} MB)`, 4000);
      } else {
        this.hud.showToast('Recording produced an empty file.', 4000);
      }
    };

    this._mediaRecorder = recorder;
    recorder.start(250);

    const btn = document.getElementById('recordClipBtn');
    if (btn) {
      btn.textContent = '■ Stop';
      btn.classList.add('recording');
    }

    if (!this.state.isPlaying) {
      const events = this.state.analysis?.search?.events || [];
      if (events.length > 1) {
        if (this.state.stepIndex >= events.length - 1) {
          this.setStep(0);
        }
        this._recAutoStartedPlay = true;
        this.play();
      }
    }
    this.hud.showToast('Recording WebGL clip...', 2500);
  }

  stopRecording() {
    if (this._mediaRecorder && this._mediaRecorder.state === 'recording') {
      this._mediaRecorder.stop();
    }
  }

  async selectModel(modelIdOrPath) {
    const models = this.state.meta?.models || [];
    const q = String(modelIdOrPath || '').toLowerCase();
    const found = models.find(
      (m) => m.path === modelIdOrPath
        || m.id === modelIdOrPath
        || m.name === modelIdOrPath
        || (q && (m.path.toLowerCase().includes(q) || (m.label || '').toLowerCase().includes(q)))
    );
    const targetPath = found ? found.path : modelIdOrPath;
    if (!targetPath) return null;

    this.state.modelPath = targetPath;
    document.getElementById('modelSelect').value = targetPath;
    this.nnueCache.clear();
    return await this.analyzePosition(this.state.rootFen || this.state.fen, { lastMove: this.state.lastMove });
  }

  async loadPreset(presetIdOrName) {
    const presets = this.state.meta?.presets || [];
    const q = String(presetIdOrName || '').toLowerCase();
    const found = presets.find(
      (p) => p.id === presetIdOrName
        || p.name === presetIdOrName
        || (q && (p.id.toLowerCase().includes(q) || p.name.toLowerCase().includes(q)))
    );
    const targetFen = found ? found.fen : (String(presetIdOrName).includes('/') ? presetIdOrName : null);
    if (!targetFen) return null;

    this.state.undoStack = [];
    if (found) {
      document.getElementById('presetSelect').value = found.id;
    }
    return await this.analyzePosition(targetFen, { lastMove: null });
  }

  _exposeDebugApi() {
    window.__MAHIX_3D__ = {
      getState: () => ({
        fen: this.state.fen,
        rootFen: this.state.rootFen,
        modelPath: this.state.modelPath,
        depth: this.state.depth,
        cameraPreset: this.state.cameraPreset,
        activeTab: this.state.activeTab,
        selectedNodeId: this.state.selectedNodeId,
        stepIndex: this.state.stepIndex,
        totalSteps: this.state.analysis?.search?.events?.length || 0,
        isPlaying: this.state.isPlaying,
        speed: this.state.speed,
        layers: { ...this.state.layers },
        analysis: this.state.analysis,
        activeNnue: this.state.activeNnue,
      }),
      setCamera: (name) => this.setCamera(name),
      selectNode: (nodeId) => this.selectNode(nodeId, { pausePlayback: true }),
      setStep: (idx) => {
        this.pause();
        this.setStep(idx);
      },
      selectModel: (idOrPath) => this.selectModel(idOrPath),
      loadPreset: (idOrName) => this.loadPreset(idOrName),
      switchTab: (tab) => this.switchTab(tab),
    };
  }
}

const app = new MahixObservatoryApp();
window.addEventListener('DOMContentLoaded', () => {
  app.init();
});
