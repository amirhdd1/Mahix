import * as THREE from 'three';
import { createTextSprite, disposeObject3D } from './scene_core.js';

const FILES = 'abcdefgh';
const RANKS = '12345678';

export function sqIndexToName(sq) {
    const file = sq & 7;
    const rank = sq >> 3;
    return FILES[file] + RANKS[rank];
}

export function sqNameToIndex(name) {
    if (typeof name === 'number') return name;
    if (!name || name.length < 2) return -1;
    const f = FILES.indexOf(name[0].toLowerCase());
    const r = RANKS.indexOf(name[1]);
    if (f < 0 || r < 0) return -1;
    return r * 8 + f;
}

export function squareCenterWorld(sq) {
    const idx = typeof sq === 'number' ? sq : sqNameToIndex(sq);
    if (idx < 0 || idx > 63) return new THREE.Vector3(-9.0, 0.0, 2.0);
    const file = idx & 7;
    const rank = idx >> 3;
    return new THREE.Vector3(-12.5 + file, 0.0, 5.5 - rank);
}

function parseFenBoard(fen) {
    const map = new Map();
    if (!fen || typeof fen !== 'string') return map;
    const placement = fen.trim().split(/\s+/)[0] || '';
    const rows = placement.split('/');
    for (let r = 0; r < 8 && r < rows.length; r++) {
        const rank = 7 - r;
        let file = 0;
        for (const ch of rows[r]) {
            if (ch >= '1' && ch <= '8') {
                file += parseInt(ch, 10);
            } else {
                const sq = rank * 8 + file;
                map.set(sq, ch);
                file += 1;
            }
        }
    }
    return map;
}

function buildPieceGeometries() {
    const geos = {};

    // Helper: LatheGeometry from [radius, y] profile
    const makeLathe = (pts, segs = 22) => {
        const v2 = pts.map(([r, y]) => new THREE.Vector2(r, y));
        const g = new THREE.LatheGeometry(v2, segs);
        g.computeVertexNormals();
        return g;
    };

    // Pawn
    geos.p = makeLathe([
        [0.0, 0.0],
        [0.27, 0.0],
        [0.27, 0.06],
        [0.22, 0.10],
        [0.20, 0.14],
        [0.14, 0.20],
        [0.10, 0.36],
        [0.085, 0.48],
        [0.15, 0.51],
        [0.10, 0.55],
        [0.145, 0.63],
        [0.14, 0.72],
        [0.08, 0.79],
        [0.0, 0.81],
    ]);

    // Rook body + crenelations
    const rookGroup = [];
    rookGroup.push(
        makeLathe([
            [0.0, 0.0],
            [0.31, 0.0],
            [0.31, 0.07],
            [0.25, 0.12],
            [0.22, 0.18],
            [0.18, 0.45],
            [0.17, 0.62],
            [0.24, 0.68],
            [0.24, 0.80],
            [0.17, 0.80],
            [0.17, 0.74],
            [0.0, 0.74],
        ])
    );
    for (let i = 0; i < 6; i++) {
        const ang = (i / 6) * Math.PI * 2;
        const m2 = new THREE.BoxGeometry(0.085, 0.095, 0.07);
        m2.rotateY(-ang);
        m2.translate(Math.cos(ang) * 0.20, 0.845, Math.sin(ang) * 0.20);
        rookGroup.push(m2);
    }
    geos.r = rookGroup;

    // Bishop
    const bishopGroup = [];
    bishopGroup.push(
        makeLathe([
            [0.0, 0.0],
            [0.30, 0.0],
            [0.30, 0.07],
            [0.24, 0.12],
            [0.21, 0.17],
            [0.14, 0.28],
            [0.11, 0.50],
            [0.16, 0.56],
            [0.11, 0.60],
            [0.17, 0.72],
            [0.15, 0.84],
            [0.08, 0.94],
            [0.0, 0.98],
        ])
    );
    const bFinial = new THREE.SphereGeometry(0.052, 14, 10);
    bFinial.translate(0, 1.02, 0);
    bishopGroup.push(bFinial);
    geos.b = bishopGroup;

    // Queen
    const queenGroup = [];
    queenGroup.push(
        makeLathe([
            [0.0, 0.0],
            [0.33, 0.0],
            [0.33, 0.07],
            [0.27, 0.13],
            [0.23, 0.19],
            [0.15, 0.34],
            [0.12, 0.62],
            [0.18, 0.70],
            [0.13, 0.75],
            [0.21, 0.92],
            [0.24, 1.03],
            [0.14, 1.06],
            [0.0, 1.06],
        ])
    );
    for (let i = 0; i < 8; i++) {
        const ang = (i / 8) * Math.PI * 2;
        const tip = new THREE.SphereGeometry(0.036, 10, 8);
        tip.translate(Math.cos(ang) * 0.22, 1.07, Math.sin(ang) * 0.22);
        queenGroup.push(tip);
    }
    const qOrb = new THREE.SphereGeometry(0.075, 14, 10);
    qOrb.translate(0, 1.13, 0);
    queenGroup.push(qOrb);
    geos.q = queenGroup;

    // King
    const kingGroup = [];
    kingGroup.push(
        makeLathe([
            [0.0, 0.0],
            [0.34, 0.0],
            [0.34, 0.08],
            [0.28, 0.14],
            [0.24, 0.21],
            [0.16, 0.38],
            [0.13, 0.68],
            [0.19, 0.76],
            [0.14, 0.82],
            [0.22, 1.02],
            [0.20, 1.10],
            [0.08, 1.14],
            [0.0, 1.15],
        ])
    );
    const kCrossV = new THREE.BoxGeometry(0.055, 0.21, 0.055);
    kCrossV.translate(0, 1.25, 0);
    const kCrossH = new THREE.BoxGeometry(0.16, 0.055, 0.055);
    kCrossH.translate(0, 1.27, 0);
    kingGroup.push(kCrossV, kCrossH);
    geos.k = kingGroup;

    // Knight (pedestal + sculpted extruded horse silhouette facing -Z)
    const knightGroup = [];
    knightGroup.push(
        makeLathe([
            [0.0, 0.0],
            [0.31, 0.0],
            [0.31, 0.07],
            [0.24, 0.13],
            [0.22, 0.19],
            [0.19, 0.24],
            [0.0, 0.24],
        ])
    );
    const shape = new THREE.Shape();
    // Side silhouette in X-Y plane (nose pointing +X, then rotated to face -Z)
    shape.moveTo(-0.15, 0.22);
    shape.lineTo(0.14, 0.22);
    shape.quadraticCurveTo(0.15, 0.38, 0.09, 0.50);
    shape.lineTo(0.24, 0.56);
    shape.quadraticCurveTo(0.28, 0.61, 0.22, 0.67);
    shape.lineTo(0.10, 0.75);
    shape.lineTo(0.11, 0.89); // ear tip
    shape.lineTo(0.02, 0.82);
    shape.quadraticCurveTo(-0.14, 0.84, -0.20, 0.66);
    shape.quadraticCurveTo(-0.24, 0.44, -0.15, 0.22);
    const extrude = new THREE.ExtrudeGeometry(shape, {
        depth: 0.16,
        bevelEnabled: true,
        bevelThickness: 0.035,
        bevelSize: 0.025,
        bevelSegments: 2,
    });
    extrude.translate(0, 0, -0.08);
    extrude.rotateY(Math.PI / 2); // +X nose now points toward -Z
    extrude.computeVertexNormals();
    knightGroup.push(extrude);
    geos.n = knightGroup;

    return geos;
}

function makeLabelPlane(text, color = '#5c5852') {
    const canvas = document.createElement('canvas');
    canvas.width = 64;
    canvas.height = 64;
    const ctx = canvas.getContext('2d');
    ctx.font = '700 40px "Inter", "Segoe UI", monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = color;
    ctx.fillText(text, 32, 34);
    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    const mat = new THREE.MeshBasicMaterial({
        map: tex,
        transparent: true,
        opacity: 0.72,
        depthWrite: false,
    });
    const geo = new THREE.PlaneGeometry(0.38, 0.38);
    geo.rotateX(-Math.PI / 2);
    return new THREE.Mesh(geo, mat);
}

export class Board3D {
    constructor(sceneCore, { onUserMove = null } = {}) {
        this.sceneCore = sceneCore;
        this.onUserMove = onUserMove;

        this.rootGroup = new THREE.Group();
        this.rootGroup.name = 'zone-a-board';
        this.sceneCore.getScene().add(this.rootGroup);

        this.squareMeshes = new Array(64);
        this.squareMeta = new Array(64);

        this.piecesGroup = new THREE.Group();
        this.overlaysGroup = new THREE.Group();
        this.pillarsGroup = new THREE.Group();
        this.arcsGroup = new THREE.Group();
        this.bucketGroup = new THREE.Group();

        this.rootGroup.add(
            this.piecesGroup,
            this.overlaysGroup,
            this.pillarsGroup,
            this.arcsGroup,
            this.bucketGroup
        );

        this._pieceGeos = buildPieceGeometries();
        this._whiteMat = new THREE.MeshStandardMaterial({
            color: 0xfaf8f3,
            roughness: 0.52,
            metalness: 0.02,
        });
        this._blackMat = new THREE.MeshStandardMaterial({
            color: 0x242320,
            roughness: 0.56,
            metalness: 0.04,
        });

        this._currentFen = '';
        this._currentNnue = null;
        this._currentCandidates = [];
        this._opts = {
            showHeatmap: true,
            lastMove: null,
            legalMoves: [],
            highlightSq: null,
            selectedSq: null,
        };
        this._pieceBySq = new Map();
        this._activeAnchorSq = null;

        this._buildBoardBase();
    }

    _buildBoardBase() {
        // Beveled matte charcoal architectural plinth
        const frameGeo = new THREE.BoxGeometry(8.85, 0.24, 8.85);
        const frameMat = new THREE.MeshStandardMaterial({
            color: 0x1e1d1b,
            roughness: 0.78,
            metalness: 0.05,
        });
        const frame = new THREE.Mesh(frameGeo, frameMat);
        frame.position.set(-9.0, -0.15, 2.0);
        frame.receiveShadow = true;
        this.rootGroup.add(frame);

        // Crisp dark border around board edge
        const rimPts = [
            new THREE.Vector3(-13.43, -0.02, -2.43),
            new THREE.Vector3(-4.57, -0.02, -2.43),
            new THREE.Vector3(-4.57, -0.02, 6.43),
            new THREE.Vector3(-13.43, -0.02, 6.43),
        ];
        const rimGeo = new THREE.BufferGeometry().setFromPoints(rimPts);
        const rimMat = new THREE.LineBasicMaterial({
            color: 0x181816,
            transparent: true,
            opacity: 0.6,
        });
        this.rootGroup.add(new THREE.LineLoop(rimGeo, rimMat));

        const sqGeo = new THREE.BoxGeometry(0.985, 0.06, 0.985);
        const lightMat = new THREE.MeshStandardMaterial({
            color: 0xeae4d6,
            roughness: 0.80,
            metalness: 0.02,
        });
        const darkMat = new THREE.MeshStandardMaterial({
            color: 0xb5aea0,
            roughness: 0.82,
            metalness: 0.02,
        });

        for (let sq = 0; sq < 64; sq++) {
            const file = sq & 7;
            const rank = sq >> 3;
            const isLight = ((file + rank) & 1) === 1;
            const tile = new THREE.Mesh(sqGeo, isLight ? lightMat : darkMat);
            const pos = squareCenterWorld(sq);
            tile.position.set(pos.x, -0.03, pos.z);
            tile.receiveShadow = true;
            this.rootGroup.add(tile);
            this.squareMeshes[sq] = tile;

            this.sceneCore.registerPickable(tile, () => {
                const info = this.squareMeta[sq];
                if (info && info.piece) {
                    return {
                        kind: 'piece',
                        sq,
                        sq_name: sqIndexToName(sq),
                        piece: info.piece,
                        color: info.color,
                        piece_cp_contrib: info.piece_cp_contrib ?? 0,
                        psqt_cp_contrib: info.psqt_cp_contrib ?? 0,
                    };
                }
                return {
                    kind: 'square',
                    sq,
                    sq_name: sqIndexToName(sq),
                    piece: null,
                };
            });
        }

        // Algebraic coordinate labels
        for (let i = 0; i < 8; i++) {
            const fLabel = makeLabelPlane(FILES[i]);
            fLabel.position.set(-12.5 + i, -0.02, 6.22);
            this.rootGroup.add(fLabel);

            const rLabel = makeLabelPlane(RANKS[i]);
            rLabel.position.set(-13.22, -0.02, 5.5 - i);
            this.rootGroup.add(rLabel);
        }
    }

    setPosition(fen, nnueData = null, rootCandidates = [], opts = {}) {
        this._currentFen = fen || '';
        this._currentNnue = nnueData || null;
        this._currentCandidates = Array.isArray(rootCandidates) ? rootCandidates : [];
        this._opts = {
            showHeatmap: opts.showHeatmap !== undefined ? opts.showHeatmap : this._opts.showHeatmap,
            lastMove: opts.lastMove !== undefined ? opts.lastMove : null,
            legalMoves: opts.legalMoves !== undefined ? opts.legalMoves : [],
            highlightSq: opts.highlightSq !== undefined ? opts.highlightSq : null,
            selectedSq: opts.selectedSq !== undefined ? opts.selectedSq : null,
        };

        this._rebuildPieces();
        this._rebuildBucketOverlay();
        this._rebuildPillars();
        this._rebuildCandidateArcs();
        this._rebuildSquareOverlays();
    }

    setHeatmapVisible(visible) {
        this._opts.showHeatmap = Boolean(visible);
        this.pillarsGroup.visible = this._opts.showHeatmap;
    }

    setSelectedSquare(sq, legalMoves = []) {
        this._opts.selectedSq = sq;
        this._opts.legalMoves = legalMoves || [];
        this._rebuildSquareOverlays();
    }

    highlightSquare(sq) {
        this._opts.highlightSq = sq;
        this._rebuildSquareOverlays();
    }

    /**
     * Convenience helper for click-to-move: returns true if handled as a move or selection.
     */
    handleSquareClick(sq, legalMovesForPosition = []) {
        const idx = sqNameToIndex(sq);
        if (idx < 0) return false;
        const sqName = sqIndexToName(idx);

        // Check if clicking a legal target from currently selected square
        if (this._opts.selectedSq !== null && this._opts.selectedSq !== undefined) {
            const fromName = sqIndexToName(this._opts.selectedSq);
            const matches = (legalMovesForPosition || this._opts.legalMoves || []).filter((m) => {
                if (typeof m === 'string') {
                    return m.startsWith(fromName + sqName);
                }
                const uciMatch = m.uci && m.uci.startsWith(fromName + sqName);
                const sqMatch = (m.from === fromName || m.from_sq === this._opts.selectedSq) &&
                    (m.to === sqName || m.to_sq === idx);
                return uciMatch || sqMatch;
            });
            const matchingMove = matches.find((m) => {
                const u = typeof m === 'string' ? m : m.uci;
                return (typeof m === 'object' && m.promotion === 'q') || (u && u.endsWith('q'));
            }) || matches[0];
            if (matchingMove) {
                const uci = typeof matchingMove === 'string' ? matchingMove : matchingMove.uci;
                this._opts.selectedSq = null;
                this._opts.legalMoves = [];
                this._rebuildSquareOverlays();
                if (this.onUserMove) {
                    this.onUserMove(fromName, sqName, uci);
                }
                return true;
            }
        }

        // Otherwise select piece on sq if present
        const info = this.squareMeta[idx];
        if (info && info.piece) {
            const targets = (legalMovesForPosition || []).filter((m) => {
                const uci = typeof m === 'string' ? m : m.uci;
                return uci && uci.startsWith(sqName);
            });
            this._opts.selectedSq = idx;
            this._opts.legalMoves = targets;
            this._rebuildSquareOverlays();
            return true;
        }

        this._opts.selectedSq = null;
        this._opts.legalMoves = [];
        this._rebuildSquareOverlays();
        return false;
    }

    _rebuildPieces() {
        for (const child of [...this.piecesGroup.children]) {
            this.sceneCore.unregisterPickable(child);
        }
        disposeObject3D(this.piecesGroup);
        this.piecesGroup.clear();
        this._pieceBySq.clear();
        for (let i = 0; i < 64; i++) this.squareMeta[i] = null;

        const boardMap = parseFenBoard(this._currentFen);

        // Index active features by square for rich hover metadata
        const featBySq = new Map();
        const activeFeatures = this._currentNnue?.active_features || [];
        for (const f of activeFeatures) {
            const sq = typeof f.sq === 'number' ? f.sq : sqNameToIndex(f.sq_name);
            if (sq >= 0) featBySq.set(sq, f);
        }

        for (const [sq, pieceChar] of boardMap.entries()) {
            const isWhite = pieceChar === pieceChar.toUpperCase();
            const type = pieceChar.toLowerCase();
            const geoDef = this._pieceGeos[type];
            if (!geoDef) continue;

            const pieceObj = new THREE.Group();
            const mat = isWhite ? this._whiteMat : this._blackMat;
            const geos = Array.isArray(geoDef) ? geoDef : [geoDef];
            for (const g of geos) {
                const m = new THREE.Mesh(g, mat);
                m.castShadow = true;
                m.receiveShadow = true;
                pieceObj.add(m);
            }

            if (type === 'n' && !isWhite) {
                pieceObj.rotation.y = Math.PI;
            }

            const center = squareCenterWorld(sq);
            pieceObj.position.set(center.x, 0.0, center.z);
            this.piecesGroup.add(pieceObj);
            this._pieceBySq.set(sq, pieceObj);

            const feat = featBySq.get(sq);
            const metaInfo = {
                sq,
                sq_name: sqIndexToName(sq),
                piece: pieceChar,
                color: isWhite ? 'white' : 'black',
                piece_cp_contrib: feat?.piece_cp_contrib ?? 0,
                psqt_cp_contrib: feat?.psqt_cp_contrib ?? 0,
            };
            this.squareMeta[sq] = metaInfo;

            this.sceneCore.registerPickable(pieceObj, () => ({
                kind: 'piece',
                ...metaInfo,
            }));
        }
    }

    _rebuildBucketOverlay() {
        disposeObject3D(this.bucketGroup);
        this.bucketGroup.clear();

        const nnue = this._currentNnue;
        if (!nnue) return;

        // Crisp square frame under White & Black King indicating King Bucket
        const addKingHalo = (ksq, kb, flipped, color, hexCss) => {
            if (typeof ksq !== 'number' || ksq < 0 || ksq > 63) return;
            const pos = squareCenterWorld(ksq);
            const h = 0.44;
            const pts = [
                new THREE.Vector3(pos.x - h, 0.015, pos.z - h),
                new THREE.Vector3(pos.x + h, 0.015, pos.z - h),
                new THREE.Vector3(pos.x + h, 0.015, pos.z + h),
                new THREE.Vector3(pos.x - h, 0.015, pos.z + h),
            ];
            const frameGeo = new THREE.BufferGeometry().setFromPoints(pts);
            const frameMat = new THREE.LineBasicMaterial({
                color,
                transparent: true,
                opacity: 0.92,
            });
            this.bucketGroup.add(new THREE.LineLoop(frameGeo, frameMat));

            const label = createTextSprite(`KB${kb ?? 0}${flipped ? '·HM' : ''}`, {
                font: '700 18px "Inter", monospace',
                color: '#181816',
                bgColor: '#faf8f3',
                borderColor: hexCss,
                borderRadius: 0,
                paddingX: 10,
                paddingY: 5,
                scale: 0.0085,
            });
            label.position.set(pos.x, 1.55, pos.z);
            this.bucketGroup.add(label);
        };

        addKingHalo(nnue.white_king_sq, nnue.white_king_bucket, nnue.white_hm_flipped, 0x1f5699, '#1f5699');
        addKingHalo(nnue.black_king_sq, nnue.black_king_bucket, nnue.black_hm_flipped, 0xd13426, '#d13426');

        // HM Flip Axis indicator along d/e file boundary (x = -9.0)
        if (nnue.uses_hm) {
            const pts = [
                new THREE.Vector3(-9.0, 0.02, -2.02),
                new THREE.Vector3(-9.0, 0.02, 6.02),
            ];
            const axisGeo = new THREE.BufferGeometry().setFromPoints(pts);
            const anyFlipped = Boolean(nnue.white_hm_flipped || nnue.black_hm_flipped);
            const axisMat = new THREE.LineDashedMaterial({
                color: 0x181816,
                dashSize: 0.22,
                gapSize: 0.14,
                transparent: true,
                opacity: anyFlipped ? 0.8 : 0.32,
            });
            const line = new THREE.Line(axisGeo, axisMat);
            line.computeLineDistances();
            this.bucketGroup.add(line);
        }
    }

    _rebuildPillars() {
        disposeObject3D(this.pillarsGroup);
        this.pillarsGroup.clear();
        this.pillarsGroup.visible = this._opts.showHeatmap;

        const features = this._currentNnue?.active_features || [];
        if (!features.length) return;

        for (const f of features) {
            const sq = typeof f.sq === 'number' ? f.sq : sqNameToIndex(f.sq_name);
            if (sq < 0 || sq > 63) continue;
            const contrib = Number(f.piece_cp_contrib ?? 0);
            const absCp = Math.abs(contrib);
            const norm = Math.pow(Math.min(1.0, absCp / 650.0), 0.72);
            const height = 0.12 + norm * 1.63; // strictly 0.12..1.75
            const color = contrib >= 0 ? 0x1f5699 : 0xd13426;

            const center = squareCenterWorld(sq);

            // Neat matte square vertical bar at corner of square
            const barGeo = new THREE.BoxGeometry(0.11, height, 0.11);
            const barMat = new THREE.MeshStandardMaterial({
                color,
                roughness: 0.68,
                metalness: 0.02,
            });
            const bar = new THREE.Mesh(barGeo, barMat);
            bar.position.set(center.x + 0.35, height * 0.5 + 0.01, center.z - 0.35);
            bar.castShadow = true;
            this.pillarsGroup.add(bar);
        }
    }

    _rebuildCandidateArcs() {
        disposeObject3D(this.arcsGroup);
        this.arcsGroup.clear();
        this._activeAnchorSq = null;

        const cands = this._currentCandidates;
        if (!cands || cands.length === 0) return;

        const top = cands.slice(0, 3);
        const bestScore = Number(top[0]?.score ?? top[0]?.search_score ?? 0);

        top.forEach((cand, idx) => {
            const uci = cand.uci || cand.move_uci || '';
            if (uci.length < 4) return;
            const fromSq = sqNameToIndex(uci.slice(0, 2));
            const toSq = sqNameToIndex(uci.slice(2, 4));
            if (fromSq < 0 || toSq < 0) return;

            if (idx === 0) this._activeAnchorSq = toSq;

            const p0 = squareCenterWorld(fromSq).setY(0.45);
            const p2 = squareCenterWorld(toSq).setY(0.38);
            const dist = p0.distanceTo(p2);
            const score = Number(cand.score ?? cand.search_score ?? 0);

            let color = 0x1f5699;
            let borderCss = '#1f5699';
            let radius = 0.028;
            let apex = 1.60 + dist * 0.15;
            if (idx === 0) {
                color = 0xe2a414;
                borderCss = '#e2a414';
                radius = 0.044;
                apex = 2.10 + dist * 0.17;
            } else if (score < bestScore - 110) {
                color = 0xd13426;
                borderCss = '#d13426';
                radius = 0.022;
                apex = 1.25 + dist * 0.12;
            } else if (idx === 2) {
                color = 0x4a4844;
                borderCss = '#4a4844';
                radius = 0.022;
                apex = 1.30 + dist * 0.12;
            }

            const mid = p0.clone().lerp(p2, 0.5);
            mid.y = apex;

            const curve = new THREE.QuadraticBezierCurve3(p0, mid, p2);
            const tubeGeo = new THREE.TubeGeometry(curve, 28, radius, 8, false);
            const tubeMat = new THREE.MeshStandardMaterial({
                color,
                roughness: 0.55,
                metalness: 0.04,
            });
            const tube = new THREE.Mesh(tubeGeo, tubeMat);
            this.arcsGroup.add(tube);

            // Arrowhead cone at destination tangent
            const tangent = curve.getTangent(0.98).normalize();
            const coneGeo = new THREE.ConeGeometry(radius * 2.4, radius * 5.0, 10);
            const cone = new THREE.Mesh(coneGeo, tubeMat);
            cone.position.copy(p2);
            cone.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), tangent);
            this.arcsGroup.add(cone);

            // Sharp Bauhaus rectangular sprite labels on top 3
            const san = cand.san || cand.move_san || uci;
            const cpTxt = score >= 0 ? `+${score}` : `${score}`;
            const sprite = createTextSprite(`${san} ${cpTxt}`, {
                font: '700 20px "Inter", monospace',
                color: '#181816',
                borderColor: borderCss,
                bgColor: '#faf8f3',
                borderRadius: 0,
                paddingX: 11,
                paddingY: 6,
                scale: idx === 0 ? 0.0092 : 0.0080,
                depthTest: false,
                renderOrder: 10 + (3 - idx),
            });
            const labelPos = curve.getPoint(0.5);
            sprite.position.set(labelPos.x, labelPos.y + 0.28, labelPos.z);
            this.arcsGroup.add(sprite);
        });
    }

    _rebuildSquareOverlays() {
        disposeObject3D(this.overlaysGroup);
        this.overlaysGroup.clear();

        const addTileGlow = (sqIdx, color, opacity = 0.32) => {
            const idx = sqNameToIndex(sqIdx);
            if (idx < 0 || idx > 63) return;
            const pos = squareCenterWorld(idx);
            const geo = new THREE.PlaneGeometry(0.92, 0.92);
            geo.rotateX(-Math.PI / 2);
            const mat = new THREE.MeshBasicMaterial({
                color,
                transparent: true,
                opacity,
                depthWrite: false,
            });
            const m = new THREE.Mesh(geo, mat);
            m.position.set(pos.x, 0.006, pos.z);
            this.overlaysGroup.add(m);
        };

        // Last move highlight (Bauhaus Yellow)
        const lm = this._opts.lastMove;
        if (lm && typeof lm === 'string' && lm.length >= 4) {
            addTileGlow(lm.slice(0, 2), 0xe2a414, 0.26);
            addTileGlow(lm.slice(2, 4), 0xe2a414, 0.36);
        } else if (lm && typeof lm === 'object') {
            if (lm.from !== undefined) addTileGlow(lm.from, 0xe2a414, 0.26);
            if (lm.to !== undefined) addTileGlow(lm.to, 0xe2a414, 0.36);
        }

        // Selected square & highlighted square
        if (this._opts.selectedSq !== null && this._opts.selectedSq !== undefined) {
            addTileGlow(this._opts.selectedSq, 0x1f5699, 0.35);
        }
        if (this._opts.highlightSq !== null && this._opts.highlightSq !== undefined) {
            addTileGlow(this._opts.highlightSq, 0xe2a414, 0.42);
        }

        // Legal move rings (Bauhaus Blue quiet / Red capture)
        for (const m of this._opts.legalMoves || []) {
            const uci = typeof m === 'string' ? m : m.uci;
            const toSq = uci && uci.length >= 4 ? sqNameToIndex(uci.slice(2, 4)) : sqNameToIndex(m.to ?? m.to_sq);
            if (toSq < 0 || toSq > 63) continue;
            const pos = squareCenterWorld(toSq);
            const occupied = Boolean(this.squareMeta[toSq]?.piece);
            const ringGeo = occupied
                ? new THREE.RingGeometry(0.34, 0.44, 24)
                : new THREE.RingGeometry(0.14, 0.23, 24);
            ringGeo.rotateX(-Math.PI / 2);
            const ringMat = new THREE.MeshBasicMaterial({
                color: occupied ? 0xd13426 : 0x1f5699,
                transparent: true,
                opacity: 0.85,
                side: THREE.DoubleSide,
                depthWrite: false,
            });
            const ring = new THREE.Mesh(ringGeo, ringMat);
            ring.position.set(pos.x, 0.012, pos.z);
            this.overlaysGroup.add(ring);
        }
    }

    getActiveAnchorWorldPos() {
        if (this._activeAnchorSq !== null) {
            const p = squareCenterWorld(this._activeAnchorSq);
            p.y = 0.6;
            return p;
        }
        return new THREE.Vector3(-9.0, 0.6, 2.0);
    }
}
