/**
 * HUD & SVG Chart Renderer for Mahix 3D Observatory.
 * Renders Decision, NNUE, and Search inspector tabs, timeline markers, and 3D hover tooltips.
 */

const PIECE_UNICODE = {
  P: '♙', N: '♘', B: '♗', R: '♖', Q: '♕', K: '♔',
  p: '♟', n: '♞', b: '♝', r: '♜', q: '♛', k: '♚',
};

const NODE_TYPE_BADGE = {
  root: ['badge-gold', 'ROOT'],
  pv: ['badge-gold', 'PV'],
  normal: ['badge-cyan', 'NORMAL'],
  tt_hit: ['badge-gold', 'TT HIT'],
  beta_cut: ['badge-crimson', 'BETA CUT'],
  pruned: ['badge-violet', 'PRUNED'],
  lmr: ['badge-cyan', 'LMR'],
  check_ext: ['badge-emerald', 'CHECK EXT'],
  qsearch: ['badge-emerald', 'QSEARCH'],
};

const PRUNING_FORMULAS = {
  MDP: 'Mate Distance Pruning (ply > 0): tighten [α, β] to [−MATE+ply, MATE−ply−1]; if α ≥ β ⇒ prune',
  TT: 'TT probe exact/bound cutoff: tt_depth ≥ depth & bound satisfies [α, β] (+quiet TT history bonus)',
  RAZOR: 'Razoring (d ≤ 2, !pv, !in_check): eval + 256·d ≤ α ⇒ QSearch confirm',
  RFP: 'Reverse Futility Pruning (d ≤ 6, !pv, !in_check, ply ≠ nmp_verif): eval − (57|80)·d ≥ β',
  NMP: 'Null Move Pruning (d ≥ 3, !pv, non-pawn mat, eval ≥ β): R = 3 + d/4 + min(3, (eval−β)/161) + !imp',
  PROBCUT: 'ProbCut (d ≥ 5, !pv): beta_pc = β + 200; SEE-filtered captures via QSearch + shallow(d−4)',
  LMP: 'Late Move Pruning (!pv, !in_check, d ≤ 4): quiet moves ≥ (2|4) + 2d² (+skip remaining quiets)',
  HIST: 'History Pruning (!pv, lmr_d ≤ 2): main + pawn + cont hist < −6175 · lmr_d',
  FP: 'Futility Pruning (!pv, !in_check, lmr_d ≤ 4): eval + 72 + (76|93)·lmr_d + hist/128 ≤ α',
  SEE: 'SEE Pruning (!pv): quiet lmr_d ≤ 5 (−72·lmr_d − hist/128), cap d ≤ 4 (−33·d² − capH/64)',
  DELTA: 'QSearch Delta Pruning (α < TB_WIN): stand_pat + 900 (+800 if 7th-rank pawn) < α',
  BETA_CUT: 'Fail-High Beta Cutoff: score ≥ β ⇒ store TT_LOWER + Killers/Countermove + Linear Hist/PawnHist/ContHist',
};

export function escapeHtml(str) {
  if (str === null || str === undefined) return '';
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

export function formatCp(cp, withUnit = true) {
  if (cp === null || cp === undefined || Number.isNaN(Number(cp))) return '—';
  const n = Math.round(Number(cp));
  if (Math.abs(n) >= 29000) {
    const matePly = 30000 - Math.abs(n);
    const mateMoves = Math.max(1, Math.ceil(matePly / 2));
    return `${n > 0 ? '+' : '-'}M${mateMoves}`;
  }
  const sign = n > 0 ? '+' : '';
  return withUnit ? `${sign}${n} cp` : `${sign}${n}`;
}

export function scoreClass(cp) {
  const n = Number(cp || 0);
  if (n > 15) return 'score-pos';
  if (n < -15) return 'score-neg';
  return 'score-eq';
}

export function formatArchLabel(nnue) {
  if (!nnue) return 'NNUE';
  const arch = nnue.arch || 'NNUE';
  const k = nnue.k ?? '';
  if (nnue.is_pairwise) return `${arch} Pairwise k=${k}`;
  if (nnue.is_wide) return `${arch} Wide k=${k}`;
  if ((nnue.num_king_buckets || 0) >= 8) return `${arch} ${nnue.num_king_buckets}-Bucket k=${k}`;
  return `${arch} k=${k}`;
}

export class HudController {
  constructor() {
    this.els = {
      bestMoveCard: document.getElementById('bestMoveCard'),
      nativeVerdictCard: document.getElementById('nativeVerdictCard'),
      rootCandCount: document.getElementById('rootCandCount'),
      rootCandidatesBody: document.querySelector('#rootCandidatesTable tbody'),
      idChartWrap: document.getElementById('idChartWrap'),

      nnueArchHeader: document.getElementById('nnueArchHeader'),
      activePhaseBadge: document.getElementById('activePhaseBadge'),
      phaseChartWrap: document.getElementById('phaseChartWrap'),
      headContribCard: document.getElementById('headContribCard'),
      pieceContribList: document.getElementById('pieceContribList'),
      accDeltaCard: document.getElementById('accDeltaCard'),

      selectedNodeCard: document.getElementById('selectedNodeCard'),
      moveOrderCount: document.getElementById('moveOrderCount'),
      moveOrderBody: document.querySelector('#moveOrderTable tbody'),
      totalNodesBadge: document.getElementById('totalNodesBadge'),
      pruningTelemetryGrid: document.getElementById('pruningTelemetryGrid'),

      timelineSlider: document.getElementById('timelineSlider'),
      depthMarkers: document.getElementById('depthMarkers'),
      stepCounter: document.getElementById('stepCounter'),
      timelineCaption: document.getElementById('timelineCaption'),
      tooltip: document.getElementById('tooltip'),
      statusToast: document.getElementById('statusToast'),
    };
    this._toastTimer = null;
  }

  showToast(msg, durationMs = 2400) {
    const el = this.els.statusToast;
    if (!el) return;
    el.textContent = msg;
    el.classList.remove('hidden');
    if (this._toastTimer) clearTimeout(this._toastTimer);
    if (durationMs > 0) {
      this._toastTimer = setTimeout(() => el.classList.add('hidden'), durationMs);
    }
  }

  hideToast() {
    if (this._toastTimer) clearTimeout(this._toastTimer);
    this.els.statusToast?.classList.add('hidden');
  }

  renderDecisionTab(analysis, selectedCandidateUci, onSelectCandidate) {
    if (!analysis) return;
    const search = analysis.search || {};
    const bestSan = search.best_move_san || analysis.best_move_san || '—';
    const bestUci = search.best_move_uci || analysis.best_move_uci || '';
    const bestScore = search.score ?? search.best_score ?? analysis.nnue?.heads?.damped_cp ?? 0;
    const pvArr = search.pv_san || analysis.pv_san || [];
    const pvText = Array.isArray(pvArr) ? pvArr.join(' ') : String(pvArr || '');
    const depth = search.depth ?? analysis.depth ?? 3;
    const nodes = search.nodes ?? search.nodes_list?.length ?? 0;
    const elapsedMs = search.elapsed_ms ?? analysis.elapsed_ms ?? null;

    this.els.bestMoveCard.innerHTML = `
      <div class="card-header">
        <span>Traced Best Move</span>
        <span class="badge-gold">Depth ${escapeHtml(depth)}</span>
      </div>
      <div class="hero-top">
        <span class="hero-move">${escapeHtml(bestSan)}</span>
        <span class="hero-score ${scoreClass(bestScore)}">${escapeHtml(formatCp(bestScore))}</span>
      </div>
      <div class="mono-pv">${escapeHtml(pvText || bestUci || 'No PV')}</div>
      <div class="meta-row">
        <span class="badge-muted">Nodes: ${escapeHtml(nodes)}</span>
        ${elapsedMs !== null ? `<span class="badge-muted">${escapeHtml(Math.round(elapsedMs))} ms</span>` : ''}
        ${search.search_version ? `<span class="badge-muted">${escapeHtml(search.search_version)}</span>` : ''}
        ${bestUci ? `<span class="badge-cyan">${escapeHtml(bestUci)}</span>` : ''}
      </div>
    `;

    const nv = analysis.native_verdict || {};
    if (nv.available) {
      const diff = nv.parity_diff_cp ?? 0;
      const diffBadge = Math.abs(diff) <= 1 ? 'badge-emerald' : 'badge-crimson';
      const nvPv = Array.isArray(nv.pv_san) ? nv.pv_san.join(' ') : (nv.pv_san || '');
      this.els.nativeVerdictCard.innerHTML = `
        <div class="card-header">
          <span>Native C++ DLL Verdict</span>
          <span class="${diffBadge}">NNUE Parity Δ = ${escapeHtml(diff)} cp</span>
        </div>
        <div class="hero-top">
          <span style="font-size:16px;font-weight:800;color:#1f5699;">${escapeHtml(nv.best_move_san || nv.best_move_uci || '—')}</span>
          <span class="hero-score ${scoreClass(nv.score)}">${escapeHtml(formatCp(nv.score))}</span>
        </div>
        <div class="mono-pv">${escapeHtml(nvPv || '—')}</div>
        <div class="meta-row">
          <span class="badge-muted">Depth ${escapeHtml(nv.depth ?? '—')}</span>
          <span class="badge-muted">Nodes ${escapeHtml(Number(nv.nodes || 0).toLocaleString())}</span>
          <span class="badge-muted">C++ ${escapeHtml(formatCp(nv.nnue_cpp_cp))} / Py ${escapeHtml(formatCp(nv.nnue_py_cp))}</span>
        </div>
      `;
    } else {
      this.els.nativeVerdictCard.innerHTML = `
        <div class="card-header">
          <span>Native C++ DLL Verdict</span>
          <span class="badge-muted">Unavailable</span>
        </div>
        <div style="color:var(--text-muted);font-size:11px;">Native DLL verdict not active for this session.</div>
      `;
    }

    const candidates = analysis.root_candidates || search.root_candidates || [];
    this.els.rootCandCount.textContent = `${candidates.length} moves`;
    const tbody = this.els.rootCandidatesBody;
    tbody.innerHTML = '';
    for (const c of candidates) {
      const tr = document.createElement('tr');
      tr.className = 'clickable-row' + (selectedCandidateUci && c.uci === selectedCandidateUci ? ' selected-row' : '');
      const san = c.san || c.move_san || c.uci || '—';
      const stage = String(c.stage || c.order_stage || '—').replace('PICK_', '');
      const staticNnue = c.static_nnue_cp ?? c.static_nnue ?? c.raw_nnue;
      const searchScore = c.score ?? c.search_score;
      const cNodes = c.nodes ?? '—';
      const lmr = c.lmr_r ? `R${c.lmr_r}${c.lmr_researched ? '*' : ''}` : '—';
      tr.innerHTML = `
        <td><strong>${escapeHtml(san)}</strong></td>
        <td><span class="badge-muted">${escapeHtml(stage)}</span></td>
        <td class="num">${escapeHtml(formatCp(staticNnue, false))}</td>
        <td class="num ${scoreClass(searchScore)}"><strong>${escapeHtml(formatCp(searchScore, false))}</strong></td>
        <td class="num">${escapeHtml(cNodes)}</td>
        <td class="num">${escapeHtml(lmr)}</td>
      `;
      tr.addEventListener('click', () => onSelectCandidate?.(c));
      tbody.appendChild(tr);
    }

    const idHistory = search.iter_history || search.iterative_deepening || this._deriveIdHistory(search.events || []);
    this._renderIdChart(idHistory);
  }

  _deriveIdHistory(events) {
    const byDepth = new Map();
    for (const ev of events) {
      if (ev.iter_depth && ev.score !== null && ev.score !== undefined && ev.event_type === 'iter_complete') {
        byDepth.set(ev.iter_depth, { depth: ev.iter_depth, score: ev.score, move_san: ev.move_san || '' });
      }
    }
    if (byDepth.size === 0) {
      for (const ev of events) {
        if (ev.iter_depth && ev.score !== null && ev.score !== undefined && (ev.gate === null || ev.event_type === 'pv_update')) {
          byDepth.set(ev.iter_depth, { depth: ev.iter_depth, score: ev.score, move_san: ev.move_san || '' });
        }
      }
    }
    return Array.from(byDepth.values()).sort((a, b) => a.depth - b.depth);
  }

  _renderIdChart(points) {
    const wrap = this.els.idChartWrap;
    if (!points || points.length === 0) {
      wrap.innerHTML = '<div style="color:var(--text-muted);font-size:11px;padding:12px 0;">No iterative deepening samples yet.</div>';
      return;
    }
    const w = 310;
    const h = 96;
    const padL = 36;
    const padR = 14;
    const padT = 14;
    const padB = 20;
    const scores = points.map((p) => Number(p.score ?? 0));
    const minS = Math.min(0, ...scores) - 20;
    const maxS = Math.max(0, ...scores) + 20;
    const spanS = Math.max(40, maxS - minS);

    const xAt = (i) => (points.length === 1 ? (padL + w - padR) / 2 : padL + (i / (points.length - 1)) * (w - padL - padR));
    const yAt = (s) => padT + ((maxS - s) / spanS) * (h - padT - padB);

    const zeroY = yAt(0);
    const polyPts = points.map((p, i) => `${xAt(i).toFixed(1)},${yAt(Number(p.score ?? 0)).toFixed(1)}`).join(' ');

    const circles = points.map((p, i) => {
      const cx = xAt(i).toFixed(1);
      const cy = yAt(Number(p.score ?? 0)).toFixed(1);
      return `
        <rect x="${cx - 3.5}" y="${cy - 3.5}" width="7" height="7" fill="#e2a414" stroke="#181816" stroke-width="1.2" />
        <text x="${cx}" y="${(h - 5).toFixed(1)}" text-anchor="middle" fill="#6b6760" font-size="9">D${escapeHtml(p.depth)}</text>
        <text x="${cx}" y="${Math.max(10, Number(cy) - 7).toFixed(1)}" text-anchor="middle" fill="#181816" font-size="8.5" font-weight="700">${escapeHtml(formatCp(p.score, false))}</text>
      `;
    }).join('');

    wrap.innerHTML = `
      <svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Iterative Deepening Convergence">
        <line x1="${padL}" y1="${zeroY.toFixed(1)}" x2="${w - padR}" y2="${zeroY.toFixed(1)}" stroke="#ccc6b8" stroke-dasharray="3,3" stroke-width="1" />
        <text x="4" y="${(zeroY + 3).toFixed(1)}" fill="#6b6760" font-size="8.5">0 cp</text>
        <polyline fill="none" stroke="#1f5699" stroke-width="2" points="${polyPts}" />
        ${circles}
      </svg>
    `;
  }

  renderNnueTab(nnue, highlightSq, onSelectSquare) {
    if (!nnue) return;
    const archLabel = formatArchLabel(nnue);
    const wFlip = nnue.white_hm_flipped ? 'HM Flip' : 'No Flip';
    const bFlip = nnue.black_hm_flipped ? 'HM Flip' : 'No Flip';
    const refreshedBadge = nnue.king_bucket_refreshed
      ? '<span class="badge-gold">FinnyTable Refreshed</span>'
      : '<span class="badge-emerald">Incremental Δ</span>';

    this.els.nnueArchHeader.innerHTML = `
      <div class="card-header">
        <span>NNUE Architecture</span>
        <span class="badge-cyan">${escapeHtml(archLabel)}</span>
      </div>
      <div class="meta-row" style="margin-top:2px;">
        <span class="badge-muted">W KB #${escapeHtml(nnue.white_king_bucket ?? 0)} (${wFlip})</span>
        <span class="badge-muted">B KB #${escapeHtml(nnue.black_king_bucket ?? 0)} (${bFlip})</span>
        ${refreshedBadge}
      </div>
      <div class="kv-grid" style="margin-top:7px;">
        <div class="kv-item"><span class="kv-label">Turn</span><span class="kv-val">${nnue.turn === true || String(nnue.turn || '').toLowerCase().startsWith('w') ? 'White' : 'Black'}</span></div>
        <div class="kv-item"><span class="kv-label">Pieces</span><span class="kv-val">${escapeHtml(nnue.piece_count ?? '—')}</span></div>
        <div class="kv-item"><span class="kv-label">Dense1 NZ</span><span class="kv-val">${escapeHtml(nnue.dense1?.nonzero_chunks ?? '—')}/${escapeHtml(nnue.dense1?.total_chunks ?? nnue.m ?? '—')}</span></div>
        <div class="kv-item"><span class="kv-label">Win Prob</span><span class="kv-val">${nnue.heads?.win_prob !== undefined ? `${(nnue.heads.win_prob * 100).toFixed(1)}%` : '—'}</span></div>
      </div>
    `;

    const activePhase = nnue.active_phase_bucket ?? 0;
    this.els.activePhaseBadge.textContent = `Active Phase ${activePhase}`;
    this._renderPhaseChart(nnue.phase_bucket_scores || [], activePhase);

    const h = nnue.heads || {};
    const psqt = Number(h.psqt_skip_cp ?? 0);
    const d2 = Number(h.dense2_skip_cp ?? 0);
    const d3 = Number(h.deep_h2_cp ?? 0);
    const bias = Number(h.bias_cp ?? 0);
    const absSum = Math.max(1, Math.abs(psqt) + Math.abs(d2) + Math.abs(d3) + Math.abs(bias));
    const pct = (v) => ((Math.abs(v) / absSum) * 100).toFixed(1);
    const totalCp = h.damped_cp ?? h.raw_cp ?? 0;
    const winPct = h.win_prob !== undefined ? `${(h.win_prob * 100).toFixed(1)}%` : '—';

    this.els.headContribCard.innerHTML = `
      <div class="card-header">
        <span>Head Contributions</span>
        <span class="${scoreClass(totalCp)}">${escapeHtml(formatCp(totalCp))} · ${escapeHtml(winPct)}</span>
      </div>
      <div class="stacked-bar" title="Magnitude share of NNUE output heads">
        <div class="stacked-seg" style="width:${pct(psqt)}%;background:#e2a414;" title="PSQT-Skip ${formatCp(psqt)}"></div>
        <div class="stacked-seg" style="width:${pct(d2)}%;background:#1f5699;" title="Dense2 ${formatCp(d2)}"></div>
        <div class="stacked-seg" style="width:${pct(d3)}%;background:#181816;" title="Hidden2→Dense3 ${formatCp(d3)}"></div>
        <div class="stacked-seg" style="width:${pct(bias)}%;background:#8a847a;" title="Bias ${formatCp(bias)}"></div>
      </div>
      <div class="kv-grid">
        <div class="kv-item"><span class="kv-label" style="color:#8f6400;">PSQT-Skip</span><span class="kv-val">${escapeHtml(formatCp(psqt))}</span></div>
        <div class="kv-item"><span class="kv-label" style="color:#1f5699;">Dense2</span><span class="kv-val">${escapeHtml(formatCp(d2))}</span></div>
        <div class="kv-item"><span class="kv-label" style="color:#181816;">H2→Dense3</span><span class="kv-val">${escapeHtml(formatCp(d3))}</span></div>
        <div class="kv-item"><span class="kv-label">Bias</span><span class="kv-val">${escapeHtml(formatCp(bias))}</span></div>
      </div>
    `;

    const features = [...(nnue.active_features || [])]
      .sort((a, b) => Math.abs(b.piece_cp_contrib || 0) - Math.abs(a.piece_cp_contrib || 0))
      .slice(0, 12);
    const maxContrib = Math.max(10, ...features.map((f) => Math.abs(f.piece_cp_contrib || 0)));
    const listEl = this.els.pieceContribList;
    listEl.innerHTML = '';

    for (const f of features) {
      const contrib = Number(f.piece_cp_contrib ?? 0);
      const barW = Math.min(100, (Math.abs(contrib) / maxContrib) * 100).toFixed(1);
      const isPos = contrib >= 0;
      const row = document.createElement('div');
      row.className = 'piece-contrib-row' + (highlightSq === f.sq || highlightSq === f.sq_name ? ' active' : '');
      const glyph = PIECE_UNICODE[f.piece] || f.piece || '?';
      row.innerHTML = `
        <span style="min-width:44px;font-weight:700;">${escapeHtml(glyph)} ${escapeHtml(f.sq_name || '')}</span>
        <div class="contrib-bar-track">
          <div class="contrib-bar-fill" style="width:${barW}%;background:${isPos ? '#1f5699' : '#d13426'};"></div>
        </div>
        <span class="${scoreClass(contrib)}" style="min-width:52px;text-align:right;font-weight:700;">${escapeHtml(formatCp(contrib, false))} cp</span>
      `;
      row.addEventListener('click', () => onSelectSquare?.(f));
      listEl.appendChild(row);
    }

    const acc = nnue.accumulators || {};
    const ops = acc.move_delta_ops || [];
    const changed = acc.changed_count ?? 0;
    const opsHtml = ops.length
      ? ops.map((op) => {
          const isAdd = op.op === 'add' || op.op === '+' || op.sign === '+';
          const cls = isAdd ? 'badge-emerald' : 'badge-crimson';
          const prefix = isAdd ? '+W' : '-W';
          const persp = op.perspective ? `${op.perspective.toUpperCase()}:` : '';
          const label = op.sq_name ? `${prefix}[${persp}${op.piece || ''}@${op.sq_name}]` : `${prefix}[${op.feat_idx ?? ''}]`;
          return `<span class="${cls}">${escapeHtml(label)}</span>`;
        }).join(' ')
      : '<span class="badge-muted">Full scratch eval (root position)</span>';

    this.els.accDeltaCard.innerHTML = `
      <div class="card-header">
        <span>Incremental Accumulator Delta</span>
        <span class="badge-cyan">${escapeHtml(changed)} neurons Δ</span>
      </div>
      <div class="meta-row" style="margin-top:2px;">${opsHtml}</div>
      <div style="margin-top:6px;font-size:11px;color:var(--text-secondary);">
        FinnyTable Status: <strong>${nnue.king_bucket_refreshed ? 'King Bucket Refreshed' : 'Cached / Incremental Update'}</strong>
      </div>
    `;
  }

  _renderPhaseChart(scores, activePhase) {
    const wrap = this.els.phaseChartWrap;
    if (!scores || scores.length === 0) {
      wrap.innerHTML = '<div style="color:var(--text-muted);font-size:11px;">No phase bucket data.</div>';
      return;
    }
    const w = 310;
    const h = 92;
    const padL = 10;
    const padR = 10;
    const padT = 14;
    const padB = 18;
    const maxAbs = Math.max(30, ...scores.map((s) => Math.abs(Number(s || 0))));
    const midY = padT + (h - padT - padB) / 2;
    const halfH = (h - padT - padB) / 2;
    const slotW = (w - padL - padR) / scores.length;
    const barW = slotW * 0.62;

    const bars = scores.map((raw, i) => {
      const val = Number(raw || 0);
      const barH = Math.max(2, (Math.abs(val) / maxAbs) * (halfH - 4));
      const x = padL + i * slotW + (slotW - barW) / 2;
      const y = val >= 0 ? midY - barH : midY;
      const isActive = i === activePhase;
      const fill = isActive ? '#e2a414' : (val >= 0 ? '#1f5699' : '#d13426');
      const stroke = isActive ? 'stroke="#181816" stroke-width="1.5"' : '';
      return `
        <rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${barH.toFixed(1)}" rx="0" fill="${fill}" opacity="${isActive ? 1 : 0.78}" ${stroke} />
        <text x="${(x + barW / 2).toFixed(1)}" y="${(h - 4).toFixed(1)}" text-anchor="middle" fill="${isActive ? '#181816' : '#6b6760'}" font-size="9" font-weight="${isActive ? '800' : '500'}">P${i}</text>
      `;
    }).join('');

    wrap.innerHTML = `
      <svg viewBox="0 0 ${w} ${h}" role="img" aria-label="8-Phase Bucket Scores">
        <line x1="${padL}" y1="${midY.toFixed(1)}" x2="${w - padR}" y2="${midY.toFixed(1)}" stroke="#ccc6b8" stroke-width="1" />
        ${bars}
      </svg>
    `;
  }

  renderSearchTab(searchData, selectedNode) {
    const node = selectedNode || searchData?.nodes_list?.[0] || null;
    if (!node) {
      this.els.selectedNodeCard.innerHTML = '<div style="color:var(--text-muted);">No node selected.</div>';
      this.els.moveOrderBody.innerHTML = '';
      this.els.pruningTelemetryGrid.innerHTML = '';
      return;
    }

    const [badgeCls, badgeTxt] = NODE_TYPE_BADGE[node.node_type] || ['badge-muted', node.node_type || 'NODE'];
    const gate = node.pruning_gate;
    const formula = gate ? (PRUNING_FORMULAS[gate] || node.pruning_detail || gate) : 'No pruning gate triggered on this node.';

    this.els.selectedNodeCard.innerHTML = `
      <div class="card-header">
        <span>Node #${escapeHtml(node.id)} · ${escapeHtml(node.move_san || 'ROOT')}</span>
        <span class="${badgeCls}">${escapeHtml(badgeTxt)}</span>
      </div>
      <div class="kv-grid">
        <div class="kv-item"><span class="kv-label">Ply / Depth</span><span class="kv-val">${escapeHtml(node.ply ?? 0)} / D${escapeHtml(node.depth ?? 0)}</span></div>
        <div class="kv-item"><span class="kv-label">[α, β]</span><span class="kv-val">[${escapeHtml(formatCp(node.alpha, false))}, ${escapeHtml(formatCp(node.beta, false))}]</span></div>
        <div class="kv-item"><span class="kv-label">Search Score</span><span class="kv-val ${scoreClass(node.score)}">${escapeHtml(formatCp(node.score))}</span></div>
        <div class="kv-item"><span class="kv-label">Raw NNUE</span><span class="kv-val">${escapeHtml(formatCp(node.raw_nnue_eval))}</span></div>
        <div class="kv-item" title="6-table CorrHist: Pawn, Non-Pawn W/B, Minor, Major, Continuation (±256 cp)"><span class="kv-label">CorrHist Δ (6T)</span><span class="kv-val">${escapeHtml(formatCp(node.corrhist_delta))}</span></div>
        <div class="kv-item"><span class="kv-label">Improving</span><span class="kv-val">${node.improving ? 'Yes' : 'No'}</span></div>
      </div>
      <div class="formula-box">
        <strong>${gate ? `Gate [${escapeHtml(gate)}]` : 'Evaluation'}:</strong> ${escapeHtml(formula)}
        ${node.pruning_detail && gate ? `<div style="margin-top:3px;color:#1f5699;">${escapeHtml(node.pruning_detail)}</div>` : ''}
      </div>
    `;

    const mot = node.move_order_table || [];
    this.els.moveOrderCount.textContent = `${mot.length}`;
    this.els.moveOrderBody.innerHTML = '';
    for (const m of mot.slice(0, 24)) {
      const tr = document.createElement('tr');
      const stage = String(m.stage || '—').replace('PICK_', '');
      const seeTag = m.see_ok === true ? '<span class="badge-emerald">SEE≥0</span>'
        : m.see_ok === false ? '<span class="badge-crimson">SEE&lt;0</span>' : '—';
      tr.innerHTML = `
        <td><strong>${escapeHtml(m.san || m.uci || '—')}</strong></td>
        <td><span class="badge-muted">${escapeHtml(stage)}</span></td>
        <td class="num">${escapeHtml(m.score ?? '—')}</td>
        <td class="num">${seeTag}</td>
      `;
      this.els.moveOrderBody.appendChild(tr);
    }

    const tel = searchData?.telemetry || {};
    const totalNodes = searchData?.nodes ?? searchData?.nodes_list?.length ?? 0;
    this.els.totalNodesBadge.textContent = `${totalNodes} nodes`;

    const metrics = [
      ['TT Hits', tel.tt_hits ?? 0],
      ['MDP', tel.mdp ?? 0],
      ['RFP', tel.rfp ?? 0],
      ['NMP', tel.nmp ?? 0],
      ['Razor', tel.razor ?? 0],
      ['ProbCut', tel.probcut ?? 0],
      ['LMP', tel.lmp ?? 0],
      ['FP', tel.fp ?? 0],
      ['Hist', tel.hist ?? 0],
      ['SEE', tel.see ?? 0],
      ['LMR', tel.lmr ?? 0],
      ['Beta Cut', tel.beta_cut ?? tel.beta_cutoffs ?? 0],
      ['Check Ext', tel.check_ext ?? 0],
      ['QSearch', tel.qsearch_nodes ?? tel.qsearch ?? 0],
    ];

    this.els.pruningTelemetryGrid.innerHTML = metrics.map(([k, v]) => `
      <div class="telemetry-cell">
        <span class="telemetry-key">${escapeHtml(k)}</span>
        <span class="telemetry-val">${escapeHtml(v)}</span>
      </div>
    `).join('');
  }

  renderTimeline(events, stepIndex) {
    const total = events?.length || 0;
    const maxIdx = Math.max(0, total - 1);
    const clamped = Math.max(0, Math.min(stepIndex, maxIdx));
    this.els.timelineSlider.max = String(maxIdx);
    this.els.timelineSlider.value = String(clamped);
    this.els.stepCounter.textContent = total > 0 ? `${clamped + 1} / ${total}` : '0 / 0';
    const ev = events?.[clamped];
    this.els.timelineCaption.textContent = ev?.caption || (total > 0 ? `Step ${clamped + 1}` : 'Ready');
  }

  renderDepthMarkers(events) {
    const wrap = this.els.depthMarkers;
    wrap.innerHTML = '';
    const total = events?.length || 0;
    if (total <= 1) return;
    let lastDepth = null;
    events.forEach((ev, idx) => {
      if (ev.iter_depth && ev.iter_depth !== lastDepth) {
        lastDepth = ev.iter_depth;
        const pct = (idx / (total - 1)) * 100;
        const m = document.createElement('div');
        m.className = 'depth-marker';
        m.style.left = `${pct.toFixed(2)}%`;
        m.title = `Iteration Depth ${ev.iter_depth}`;
        wrap.appendChild(m);
      }
    });
  }

  showTooltip(meta, clientX, clientY) {
    const tip = this.els.tooltip;
    if (!meta || !tip) {
      this.hideTooltip();
      return;
    }

    let html = '';
    if (meta.kind === 'piece') {
      const glyph = PIECE_UNICODE[meta.piece] || meta.piece || '';
      html = `
        <div class="tooltip-title">${escapeHtml(glyph)} ${escapeHtml(meta.sq_name || '')}</div>
        <div class="tooltip-row"><span>Piece Contrib</span><strong class="${scoreClass(meta.piece_cp_contrib)}">${escapeHtml(formatCp(meta.piece_cp_contrib))}</strong></div>
        <div class="tooltip-row"><span>PSQT Skip</span><span>${escapeHtml(formatCp(meta.psqt_cp_contrib))}</span></div>
      `;
    } else if (meta.kind === 'square') {
      html = `
        <div class="tooltip-title">Square ${escapeHtml(meta.sq_name || meta.sq)}</div>
        <div class="tooltip-row"><span>Piece</span><span>${escapeHtml(meta.piece || 'Empty')}</span></div>
      `;
    } else if (meta.kind === 'neuron') {
      html = `
        <div class="tooltip-title">${escapeHtml((meta.layer || 'neuron').toUpperCase())} #${escapeHtml(meta.index)}</div>
        <div class="tooltip-row"><span>Activation</span><strong>${escapeHtml(Number(meta.act ?? 0).toFixed(3))}</strong></div>
        <div class="tooltip-row"><span>Raw</span><span>${escapeHtml(Number(meta.raw ?? 0).toFixed(1))}</span></div>
        ${meta.delta !== undefined && meta.delta !== null ? `<div class="tooltip-row"><span>Delta</span><span>${escapeHtml(Number(meta.delta).toFixed(1))}</span></div>` : ''}
      `;
    } else if (meta.kind === 'bucket') {
      html = `
        <div class="tooltip-title">${escapeHtml(meta.label || `${meta.bucket_type} Bucket #${meta.index}`)}</div>
        <div class="tooltip-row"><span>Status</span><span>${meta.active ? 'Active' : 'Inactive'}</span></div>
        ${meta.score !== undefined && meta.score !== null ? `<div class="tooltip-row"><span>Eval</span><strong>${escapeHtml(formatCp(meta.score))}</strong></div>` : ''}
      `;
    } else if (meta.kind === 'tree_node') {
      const n = meta.node || {};
      html = `
        <div class="tooltip-title">Node #${escapeHtml(meta.node_id ?? n.id)} · ${escapeHtml(n.move_san || 'ROOT')}</div>
        <div class="tooltip-row"><span>Type</span><span>${escapeHtml(n.node_type || '—')}</span></div>
        <div class="tooltip-row"><span>Score</span><strong class="${scoreClass(n.score)}">${escapeHtml(formatCp(n.score))}</strong></div>
        <div class="tooltip-row"><span>[α, β]</span><span>[${escapeHtml(formatCp(n.alpha, false))}, ${escapeHtml(formatCp(n.beta, false))}]</span></div>
        ${n.pruning_gate ? `<div class="tooltip-row"><span>Gate</span><span style="color:#d13426;font-weight:700;">${escapeHtml(n.pruning_gate)}</span></div>` : ''}
      `;
    } else {
      this.hideTooltip();
      return;
    }

    tip.innerHTML = html;
    tip.classList.remove('hidden');
    const pad = 14;
    const maxX = window.innerWidth - tip.offsetWidth - 10;
    const maxY = window.innerHeight - tip.offsetHeight - 10;
    tip.style.left = `${Math.max(10, Math.min(clientX + pad, maxX))}px`;
    tip.style.top = `${Math.max(10, Math.min(clientY + pad, maxY))}px`;
  }

  hideTooltip() {
    this.els.tooltip?.classList.add('hidden');
  }
}
