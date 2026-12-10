import * as THREE from 'three';
import { createTextSprite, disposeObject3D } from './scene_core.js';
import { squareCenterWorld, sqNameToIndex } from './board_3d.js';

const COLOR_POS = new THREE.Color(0x1f5699);
const COLOR_NEG = new THREE.Color(0xd13426);
const COLOR_YELLOW = new THREE.Color(0xe2a414);
const COLOR_INK = new THREE.Color(0x181816);
const COLOR_DORMANT = new THREE.Color(0xdcd7cc);

export class NNUE3D {
    constructor(sceneCore) {
        this.sceneCore = sceneCore;

        this.rootGroup = new THREE.Group();
        this.rootGroup.name = 'zone-b-nnue';
        this.sceneCore.getScene().add(this.rootGroup);

        this.gatesGroup = new THREE.Group();
        this.beamsGroup = new THREE.Group();
        this.accGroup = new THREE.Group();
        this.phaseGroup = new THREE.Group();
        this.denseGroup = new THREE.Group();
        this.synapsesGroup = new THREE.Group();
        this.psqtGroup = new THREE.Group();
        this.outputGroup = new THREE.Group();

        this.rootGroup.add(
            this.gatesGroup,
            this.beamsGroup,
            this.accGroup,
            this.phaseGroup,
            this.denseGroup,
            this.synapsesGroup,
            this.psqtGroup,
            this.outputGroup
        );

        this._nnueData = null;
        this._showSynapses = true;
        this._selectedNeuron = null;
        this._prismMesh = null;
        this._prismWire = null;
        this._refreshPulse = 0;
        this._refreshRings = [];

        this._stmPositions = [];
        this._oppPositions = [];
        this._dense1Positions = [];
        this._hidden2Positions = [];
        this._phasePositions = [];

        this._pickableObjects = [];

        this._onTick = (dt, elapsed) => this._tick(dt, elapsed);
        this.sceneCore.addUpdateHook(this._onTick);
    }

    setSynapsesVisible(visible) {
        this._showSynapses = Boolean(visible);
        this.synapsesGroup.visible = this._showSynapses;
    }

    update(nnueData, opts = {}) {
        if (opts.showSynapses !== undefined) {
            this._showSynapses = Boolean(opts.showSynapses);
        }
        if (opts.selectedNeuron !== undefined) {
            this._selectedNeuron = opts.selectedNeuron;
        }
        this._nnueData = nnueData || null;

        // Unregister previous pickables
        for (const obj of this._pickableObjects) {
            this.sceneCore.unregisterPickable(obj);
        }
        this._pickableObjects = [];
        this._refreshRings = [];

        for (const grp of [
            this.gatesGroup,
            this.beamsGroup,
            this.accGroup,
            this.phaseGroup,
            this.denseGroup,
            this.synapsesGroup,
            this.psqtGroup,
            this.outputGroup,
        ]) {
            disposeObject3D(grp);
            grp.clear();
        }

        if (!this._nnueData) return;

        if (this._nnueData.king_bucket_refreshed) {
            this._refreshPulse = 1.0;
        }

        this._buildKingGates();
        this._buildAccumulators();
        this._buildPhaseBuckets();
        this._buildDenseLayers();
        this._buildBoardBeams();
        this._buildSynapses();
        this._buildSkipPsqtRibbon();
        this._buildOutputPrism();
        this._buildSelectedNeuronHighlight();

        this.synapsesGroup.visible = this._showSynapses;
    }

    _buildSelectedNeuronHighlight() {
        const sel = this._selectedNeuron;
        if (!sel || sel.kind !== 'neuron') return;
        let pos = null;
        if (sel.layer === 'stm') pos = this._stmPositions[sel.index];
        else if (sel.layer === 'opp') pos = this._oppPositions[sel.index];
        else if (sel.layer === 'dense1') pos = this._dense1Positions[sel.index];
        else if (sel.layer === 'hidden2') pos = this._hidden2Positions[sel.index];
        if (!pos) return;

        const ringGeo = new THREE.SphereGeometry(0.19, 14, 10);
        const ringMat = new THREE.MeshBasicMaterial({
            color: 0x181816,
            wireframe: true,
            transparent: true,
            opacity: 0.9,
        });
        const halo = new THREE.Mesh(ringGeo, ringMat);
        halo.position.copy(pos);
        this.denseGroup.add(halo);
    }

    _register(obj, resolver) {
        this._pickableObjects.push(obj);
        this.sceneCore.registerPickable(obj, resolver);
    }

    _buildKingGates() {
        const nnue = this._nnueData;
        const numBuckets = Math.max(1, nnue.num_king_buckets || 4);
        const wKb = nnue.white_king_bucket ?? 0;
        const bKb = nnue.black_king_bucket ?? 0;

        const makeStack = (side, activeKb, baseY, colorActive) => {
            const totalH = 2.2;
            const step = totalH / numBuckets;
            const slabH = Math.min(0.42, step * 0.72);
            for (let kb = 0; kb < numBuckets; kb++) {
                const active = kb === activeKb;
                const y = baseY + (kb - (numBuckets - 1) / 2) * step;
                const geo = new THREE.BoxGeometry(0.46, slabH, 1.35);
                const mat = new THREE.MeshStandardMaterial({
                    color: active ? colorActive : 0xd8d2c6,
                    roughness: 0.72,
                    metalness: 0.04,
                    transparent: true,
                    opacity: active ? 0.96 : 0.55,
                });
                const mesh = new THREE.Mesh(geo, mat);
                mesh.position.set(-2.2, y, 2.0);
                this.gatesGroup.add(mesh);

                if (active && nnue.king_bucket_refreshed) {
                    const ringGeo = new THREE.RingGeometry(0.32, 0.42, 24);
                    const ringMat = new THREE.MeshBasicMaterial({
                        color: 0xe2a414,
                        transparent: true,
                        opacity: 0.9,
                        side: THREE.DoubleSide,
                    });
                    const ring = new THREE.Mesh(ringGeo, ringMat);
                    ring.position.set(-2.2, y, 2.0);
                    ring.rotation.y = Math.PI / 2;
                    this.gatesGroup.add(ring);
                    this._refreshRings.push(ring);
                }

                this._register(mesh, () => ({
                    kind: 'bucket',
                    bucket_type: 'king',
                    index: kb,
                    active,
                    score: active ? 1 : 0,
                    label: `${side === 'w' ? 'White' : 'Black'} King Bucket ${kb}/${numBuckets}${active ? ' (Active)' : ''}`,
                }));
            }
        };

        makeStack('w', wKb, 5.4, 0x1f5699);
        makeStack('b', bKb, 2.0, 0xd13426);

        const title = createTextSprite(
            nnue.king_bucket_refreshed ? 'KING GATES · REFRESH' : `KING GATES (${numBuckets}B)`,
            {
                font: '700 18px "Inter", sans-serif',
                color: '#181816',
                bgColor: '#faf8f3',
                borderColor: nnue.king_bucket_refreshed ? '#e2a414' : '#181816',
                borderRadius: 0,
                scale: 0.0085,
            }
        );
        title.position.set(-2.2, 7.15, 2.0);
        this.gatesGroup.add(title);
    }

    _buildAccumulators() {
        const nnue = this._nnueData;
        const acc = nnue.accumulators || {};
        const stmAct = acc.stm_act || [];
        const oppAct = acc.opp_act || [];
        const stmRaw = acc.stm_raw || [];
        const oppRaw = acc.opp_raw || [];
        const deltaStm = acc.delta_stm || [];
        const deltaOpp = acc.delta_opp || [];

        const k = Math.max(stmAct.length, oppAct.length, nnue.k || 256);

        const buildPersp = (layerName, centerY, actArr, rawArr, deltaArr, outPositions) => {
            outPositions.length = 0;
            const rows = k <= 256 ? 8 : 16;
            const cols = Math.ceil(k / rows);
            const height = 1.9;
            const radius = 0.72;
            const geo = new THREE.BoxGeometry(0.085, 0.085, 0.085);
            const mat = new THREE.MeshStandardMaterial({
                color: 0xffffff,
                roughness: 0.72,
                metalness: 0.02,
            });
            const inst = new THREE.InstancedMesh(geo, mat, k);
            inst.instanceMatrix.setUsage(THREE.StaticDrawUsage);

            const dummy = new THREE.Object3D();
            const color = new THREE.Color();

            for (let i = 0; i < k; i++) {
                const r = Math.floor(i / cols);
                const c = i % cols;
                const u = cols > 1 ? c / (cols - 1) : 0.5;
                const v = rows > 1 ? r / (rows - 1) : 0.5;

                // Semi-cylindrical arc facing +Z so every neuron is clearly visible from front/overview
                const ang = (u - 0.5) * Math.PI * 1.15; // -103 deg .. +103 deg around Y
                const x = 2.0 + Math.sin(ang) * radius * 0.78;
                const z = 2.0 + (Math.cos(ang) - 0.35) * radius * 0.85;
                const y = centerY + (v - 0.5) * height;

                const actVal = Number(actArr[i] ?? 0);
                const dVal = Number(deltaArr[i] ?? 0);
                const normAct = Math.max(0, Math.min(1, actVal));
                const s = 0.62 + normAct * 0.88 + (Math.abs(dVal) > 1e-4 ? 0.2 : 0);

                dummy.position.set(x, y, z);
                dummy.rotation.set(0, ang, 0);
                dummy.scale.set(s, s, s);
                dummy.updateMatrix();
                inst.setMatrixAt(i, dummy.matrix);

                if (Math.abs(dVal) > 1e-4) {
                    color.copy(dVal > 0 ? COLOR_POS : COLOR_NEG);
                } else if (normAct > 0.04) {
                    color.copy(COLOR_POS).lerp(COLOR_YELLOW, Math.pow(normAct, 1.3));
                } else {
                    color.copy(COLOR_DORMANT);
                }
                inst.setColorAt(i, color);
                outPositions.push(new THREE.Vector3(x, y, z));
            }

            inst.instanceMatrix.needsUpdate = true;
            if (inst.instanceColor) inst.instanceColor.needsUpdate = true;
            inst.computeBoundingSphere();
            this.accGroup.add(inst);

            this._register(inst, (hit) => {
                const idx = hit?.instanceId;
                if (idx === undefined || idx < 0 || idx >= k) return null;
                return {
                    kind: 'neuron',
                    layer: layerName,
                    index: idx,
                    raw: Number(rawArr[idx] ?? 0),
                    act: Number(actArr[idx] ?? 0),
                    delta: Number(deltaArr[idx] ?? 0),
                };
            });
        };

        buildPersp('stm', 5.4, stmAct, stmRaw, deltaStm, this._stmPositions);
        buildPersp('opp', 2.0, oppAct, oppRaw, deltaOpp, this._oppPositions);

        const badge = nnue.is_pairwise ? `PAIRWISE k=${k}` : nnue.is_wide ? `WIDE k=${k}` : `ACCUMULATOR k=${k}`;
        const stmLabel = createTextSprite(`STM · ${badge}`, {
            font: '700 18px "Inter", sans-serif',
            color: '#181816',
            bgColor: '#faf8f3',
            borderColor: '#1f5699',
            borderRadius: 0,
            scale: 0.0085,
        });
        stmLabel.position.set(2.0, 6.72, 2.0);
        this.accGroup.add(stmLabel);

        const oppLabel = createTextSprite('OPP PERSPECTIVE', {
            font: '700 17px "Inter", sans-serif',
            color: '#181816',
            bgColor: '#faf8f3',
            borderColor: '#181816',
            borderRadius: 0,
            scale: 0.008,
        });
        oppLabel.position.set(2.0, 3.42, 2.15);
        this.accGroup.add(oppLabel);
    }

    _buildPhaseBuckets() {
        const nnue = this._nnueData;
        const scores = nnue.phase_bucket_scores || [];
        const count = Math.max(1, nnue.num_phase_buckets || scores.length || 8);
        const activePb = nnue.active_phase_bucket ?? 0;

        this._phasePositions = [];
        let maxAbs = 50;
        for (const s of scores) {
            maxAbs = Math.max(maxAbs, Math.abs(Number(s || 0)));
        }

        for (let pb = 0; pb < count; pb++) {
            const u = count > 1 ? pb / (count - 1) : 0.5;
            const z = 2.0 + (u - 0.5) * 2.5;
            const yBase = 1.6 + Math.sin(u * Math.PI) * 0.45;
            const score = Number(scores[pb] ?? 0);
            const h = 0.55 + (Math.abs(score) / maxAbs) * 1.95;
            const active = pb === activePb;

            const geo = new THREE.BoxGeometry(0.32, h, 0.22);
            const color = active ? 0xe2a414 : 0xcfc9bc;
            const mat = new THREE.MeshStandardMaterial({
                color,
                roughness: 0.72,
                metalness: 0.03,
                transparent: true,
                opacity: active ? 1.0 : 0.70,
            });
            const bar = new THREE.Mesh(geo, mat);
            bar.position.set(6.2, yBase + h * 0.5, z);
            this.phaseGroup.add(bar);

            if (active) {
                const topY = yBase + h + 0.06;
                const pts = [
                    new THREE.Vector3(6.2 - 0.20, topY, z - 0.15),
                    new THREE.Vector3(6.2 + 0.20, topY, z - 0.15),
                    new THREE.Vector3(6.2 + 0.20, topY, z + 0.15),
                    new THREE.Vector3(6.2 - 0.20, topY, z + 0.15),
                ];
                const frameGeo = new THREE.BufferGeometry().setFromPoints(pts);
                const frameMat = new THREE.LineBasicMaterial({ color: 0x181816 });
                this.phaseGroup.add(new THREE.LineLoop(frameGeo, frameMat));
            }

            this._phasePositions.push(new THREE.Vector3(6.2, yBase + h * 0.5, z));

            this._register(bar, () => ({
                kind: 'bucket',
                bucket_type: 'phase',
                index: pb,
                active,
                score,
                label: `Phase Bucket ${pb}/${count}${active ? ' (Active)' : ''}`,
            }));
        }

        const label = createTextSprite(`PHASE ROUTER · PB${activePb}`, {
            font: '700 18px "Inter", sans-serif',
            color: '#181816',
            bgColor: '#faf8f3',
            borderColor: '#e2a414',
            borderRadius: 0,
            scale: 0.0085,
        });
        label.position.set(6.2, 5.2, 2.0);
        this.phaseGroup.add(label);
    }

    _buildDenseLayers() {
        const nnue = this._nnueData;
        this._dense1Positions = [];
        this._hidden2Positions = [];

        if (nnue.is_wide) {
            // Wide SCReLU (e.g., MN10): hide Dense1 & Hidden2 and draw direct crisp rails
            const stmAnchor = new THREE.Vector3(2.5, 5.1, 2.0);
            const oppAnchor = new THREE.Vector3(2.5, 2.3, 2.0);
            const phaseCenter = new THREE.Vector3(6.2, 3.3, 2.0);
            const outAnchor = new THREE.Vector3(14.3, 3.8, 2.0);

            this._addGlowLine(stmAnchor, phaseCenter, 0x1f5699, 0.7);
            this._addGlowLine(oppAnchor, phaseCenter, 0x6b6760, 0.55);
            this._addGlowLine(phaseCenter, outAnchor, 0xe2a414, 0.85);

            const badge = createTextSprite('DIRECT WIDE SCReLU → OUTPUT', {
                font: '700 17px "Inter", sans-serif',
                color: '#181816',
                bgColor: '#faf8f3',
                borderColor: '#1f5699',
                borderRadius: 0,
                scale: 0.0085,
            });
            badge.position.set(10.3, 4.15, 2.0);
            this.denseGroup.add(badge);
            return;
        }

        const buildNeuronColumn = (layerName, xPos, acts, outPositions, titleText) => {
            const count = acts.length || 32;
            const rows = 8;
            const cols = Math.ceil(count / rows);
            const geo = new THREE.SphereGeometry(0.115, 14, 10);

            for (let i = 0; i < count; i++) {
                const r = i % rows;
                const c = Math.floor(i / rows);
                const u = cols > 1 ? c / (cols - 1) - 0.5 : 0;
                const v = rows > 1 ? r / (rows - 1) - 0.5 : 0;

                const x = xPos + u * 0.45;
                const y = 3.7 + v * 3.1;
                const z = 2.0 + (c % 2 === 0 ? -0.35 : 0.35) + u * 0.5;

                const act = Number(acts[i] ?? 0);
                const norm = Math.max(0, Math.min(1, act));
                const col = new THREE.Color().copy(COLOR_DORMANT).lerp(
                    layerName === 'dense1' ? COLOR_POS : COLOR_YELLOW,
                    0.18 + norm * 0.82
                );
                const mat = new THREE.MeshStandardMaterial({
                    color: col,
                    roughness: 0.68,
                    metalness: 0.02,
                });
                const mesh = new THREE.Mesh(geo, mat);
                const s = 0.75 + norm * 0.65;
                mesh.scale.set(s, s, s);
                mesh.position.set(x, y, z);
                this.denseGroup.add(mesh);
                outPositions.push(new THREE.Vector3(x, y, z));

                this._register(mesh, () => ({
                    kind: 'neuron',
                    layer: layerName,
                    index: i,
                    raw: act,
                    act,
                    delta: 0,
                }));
            }

            const label = createTextSprite(titleText, {
                font: '700 17px "Inter", sans-serif',
                color: '#181816',
                bgColor: '#faf8f3',
                borderColor: '#181816',
                borderRadius: 0,
                scale: 0.008,
            });
            label.position.set(xPos, 5.85, 2.0);
            this.denseGroup.add(label);
        };

        const d1Acts = nnue.dense1?.activations || [];
        buildNeuronColumn('dense1', 8.8, d1Acts, this._dense1Positions, `DENSE1 (${d1Acts.length || 32})`);

        if (nnue.has_hidden2 && nnue.hidden2?.activations?.length) {
            const h2Acts = nnue.hidden2.activations;
            buildNeuronColumn('hidden2', 11.8, h2Acts, this._hidden2Positions, `HIDDEN2 (${h2Acts.length})`);
        }
    }

    _addGlowLine(p1, p2, color, opacity = 0.6) {
        const geo = new THREE.BufferGeometry().setFromPoints([p1, p2]);
        const mat = new THREE.LineBasicMaterial({ color, transparent: true, opacity });
        this.denseGroup.add(new THREE.Line(geo, mat));
    }

    _buildBoardBeams() {
        const nnue = this._nnueData;
        const features = nnue.active_features || [];
        const wGate = new THREE.Vector3(-2.45, 5.4, 2.0);
        const bGate = new THREE.Vector3(-2.45, 2.0, 2.0);

        // Connect top active piece features to King-Bucket Gates via smooth low curves
        const sorted = [...features]
            .sort((a, b) => Math.abs(b.piece_cp_contrib || 0) - Math.abs(a.piece_cp_contrib || 0))
            .slice(0, 14);

        for (const f of sorted) {
            const sq = typeof f.sq === 'number' ? f.sq : sqNameToIndex(f.sq_name);
            if (sq < 0) continue;
            const start = squareCenterWorld(sq).setY(0.55);
            const isWhite = f.color === 'white' || (f.piece && f.piece === f.piece.toUpperCase());
            const end = isWhite ? wGate : bGate;
            const mid = start.clone().lerp(end, 0.5);
            mid.y = Math.max(start.y, end.y) * 0.65 + 0.7;

            const curve = new THREE.QuadraticBezierCurve3(start, mid, end);
            const pts = curve.getPoints(16);
            const geo = new THREE.BufferGeometry().setFromPoints(pts);
            const contrib = Number(f.piece_cp_contrib || 0);
            const color = contrib >= 0 ? 0x1f5699 : 0xd13426;
            const mat = new THREE.LineBasicMaterial({
                color,
                transparent: true,
                opacity: 0.22,
            });
            this.beamsGroup.add(new THREE.Line(geo, mat));
        }

        // Incremental Move Delta Ops (-W[from] Bauhaus Red / +W[to] Bauhaus Blue)
        const ops = nnue.accumulators?.move_delta_ops || [];
        for (const op of ops) {
            const sq = typeof op.sq === 'number' ? op.sq : sqNameToIndex(op.sq_name);
            if (sq < 0) continue;
            const start = squareCenterWorld(sq).setY(0.65);
            const isStm = op.perspective === 'stm';
            const gateTarget = op.side === 'w' ? wGate : bGate;
            const accTarget = new THREE.Vector3(1.5, isStm ? 5.4 : 2.0, 2.0);
            const mid = start.clone().lerp(gateTarget, 0.5);
            mid.y += 1.2;

            const curve = new THREE.CatmullRomCurve3([start, mid, gateTarget, accTarget]);
            const tubeGeo = new THREE.TubeGeometry(curve, 24, 0.024, 6, false);
            const color = op.op === 'sub' ? 0xd13426 : 0x1f5699;
            const tubeMat = new THREE.MeshStandardMaterial({
                color,
                roughness: 0.65,
                metalness: 0.02,
                transparent: true,
                opacity: 0.85,
            });
            this.beamsGroup.add(new THREE.Mesh(tubeGeo, tubeMat));
        }
    }

    _buildSynapses() {
        const nnue = this._nnueData;
        const positions = [];
        const colors = [];

        const pushEdge = (p1, p2, weight) => {
            if (!p1 || !p2) return;
            positions.push(p1.x, p1.y, p1.z, p2.x, p2.y, p2.z);
            const c = weight >= 0 ? COLOR_POS : COLOR_NEG;
            colors.push(c.r, c.g, c.b, c.r, c.g, c.b);
        };

        // Gates -> Accumulators subtle structural strands
        const wGate = new THREE.Vector3(-1.95, 5.4, 2.0);
        const bGate = new THREE.Vector3(-1.95, 2.0, 2.0);
        for (let i = 0; i < Math.min(16, this._stmPositions.length); i++) {
            const idx = Math.floor((i / 16) * this._stmPositions.length);
            pushEdge(wGate, this._stmPositions[idx], 1);
        }
        for (let i = 0; i < Math.min(16, this._oppPositions.length); i++) {
            const idx = Math.floor((i / 16) * this._oppPositions.length);
            pushEdge(bGate, this._oppPositions[idx], 1);
        }

        if (nnue.is_wide) {
            // Wide architecture: Accumulator -> Phase Router -> Output
            const pbPos = this._phasePositions[nnue.active_phase_bucket ?? 0] || new THREE.Vector3(6.2, 3.5, 2.0);
            const outPos = new THREE.Vector3(14.4, 3.8, 2.0);
            for (let i = 0; i < Math.min(24, this._stmPositions.length); i++) {
                const idx = Math.floor((i / 24) * this._stmPositions.length);
                pushEdge(this._stmPositions[idx], pbPos, 1);
            }
            for (let i = 0; i < Math.min(24, this._oppPositions.length); i++) {
                const idx = Math.floor((i / 24) * this._oppPositions.length);
                pushEdge(this._oppPositions[idx], pbPos, -1);
            }
            for (const p of this._phasePositions) {
                pushEdge(p, outPos, 1);
            }
        } else {
            // Dense1 top_synapses (top 60 for architectural clarity)
            const d1Syn = (nnue.dense1?.top_synapses || []).slice(0, 60);
            for (const syn of d1Syn) {
                const srcArr = syn.src_side === 'opp' ? this._oppPositions : this._stmPositions;
                const srcIdx = syn.src_neuron ?? syn.src ?? 0;
                const p1 = srcArr[srcIdx % Math.max(1, srcArr.length)];
                const p2 = this._dense1Positions[syn.dst ?? 0];
                pushEdge(p1, p2, syn.signal ?? syn.weight ?? 1);
            }

            // Hidden2 top_synapses (top 60 for architectural clarity)
            const h2Syn = (nnue.hidden2?.top_synapses || []).slice(0, 60);
            if (this._hidden2Positions.length > 0 && h2Syn.length > 0) {
                for (const syn of h2Syn) {
                    const p1 = this._dense1Positions[syn.src ?? 0];
                    const p2 = this._hidden2Positions[syn.dst ?? 0];
                    pushEdge(p1, p2, syn.signal ?? syn.weight ?? 1);
                }
            }

            // Last hidden -> Output Prism
            const lastHidden = this._hidden2Positions.length > 0 ? this._hidden2Positions : this._dense1Positions;
            const outPos = new THREE.Vector3(14.4, 3.8, 2.0);
            for (let i = 0; i < lastHidden.length; i += 2) {
                pushEdge(lastHidden[i], outPos, 1);
            }
        }

        if (positions.length === 0) return;

        const geo = new THREE.BufferGeometry();
        geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
        geo.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
        const mat = new THREE.LineBasicMaterial({
            vertexColors: true,
            transparent: true,
            opacity: 0.24,
        });
        this.synapsesGroup.add(new THREE.LineSegments(geo, mat));
    }

    _buildSkipPsqtRibbon() {
        const nnue = this._nnueData;
        if (nnue.has_psqt_skip === false) return;

        const psqtCp = Number(nnue.heads?.psqt_skip_cp ?? 0);
        const color = psqtCp >= 0 ? 0xe2a414 : 0xd13426;

        const curve = new THREE.CatmullRomCurve3([
            new THREE.Vector3(2.0, 6.2, 2.0),
            new THREE.Vector3(5.2, 7.35, 2.0),
            new THREE.Vector3(8.5, 7.65, 2.0),
            new THREE.Vector3(11.8, 7.15, 2.0),
            new THREE.Vector3(15.0, 4.55, 2.0),
        ]);
        const tubeGeo = new THREE.TubeGeometry(curve, 40, 0.055, 10, false);
        const tubeMat = new THREE.MeshStandardMaterial({
            color,
            roughness: 0.60,
            metalness: 0.04,
        });
        this.psqtGroup.add(new THREE.Mesh(tubeGeo, tubeMat));

        const sign = psqtCp >= 0 ? '+' : '';
        const label = createTextSprite(`SKIP-PSQT: ${sign}${Math.round(psqtCp)} cp`, {
            font: '700 18px "Inter", monospace',
            color: '#181816',
            bgColor: '#faf8f3',
            borderColor: psqtCp >= 0 ? '#e2a414' : '#d13426',
            borderRadius: 0,
            scale: 0.0085,
        });
        label.position.set(8.5, 8.12, 2.0);
        this.psqtGroup.add(label);
    }

    _buildOutputPrism() {
        const heads = this._nnueData.heads || {};
        const cp = Number(heads.damped_cp ?? heads.raw_cp ?? 0);
        const winProb = Number(heads.win_prob ?? 0.5);

        let color = 0x4a4844;
        let borderCss = '#181816';
        if (cp >= 35) {
            color = 0x1f5699;
            borderCss = '#1f5699';
        } else if (cp <= -35) {
            color = 0xd13426;
            borderCss = '#d13426';
        }

        const coreGeo = new THREE.OctahedronGeometry(0.62, 0);
        const coreMat = new THREE.MeshStandardMaterial({
            color,
            roughness: 0.65,
            metalness: 0.05,
        });
        this._prismMesh = new THREE.Mesh(coreGeo, coreMat);
        this._prismMesh.position.set(15.0, 3.8, 2.0);
        this.outputGroup.add(this._prismMesh);

        const wireGeo = new THREE.OctahedronGeometry(0.84, 0);
        const wireMat = new THREE.MeshBasicMaterial({
            color: 0x181816,
            wireframe: true,
            transparent: true,
            opacity: 0.45,
        });
        this._prismWire = new THREE.Mesh(wireGeo, wireMat);
        this._prismWire.position.set(15.0, 3.8, 2.0);
        this.outputGroup.add(this._prismWire);

        const cpStr = `${cp >= 0 ? '+' : ''}${Math.round(cp)} cp`;
        const winStr = `${(winProb * 100).toFixed(1)}%`;
        const badge = createTextSprite(`${cpStr} · ${winStr}`, {
            font: '700 22px "Inter", monospace',
            color: '#181816',
            borderColor: borderCss,
            bgColor: '#faf8f3',
            borderRadius: 0,
            scale: 0.01,
            depthTest: false,
            renderOrder: 12,
        });
        badge.position.set(15.0, 5.05, 2.0);
        this.outputGroup.add(badge);
    }

    _tick(dt, elapsed) {
        if (this._prismMesh) {
            this._prismMesh.rotation.y += dt * 0.85;
            this._prismMesh.position.y = 3.8 + Math.sin(elapsed * 1.8) * 0.08;
        }
        if (this._prismWire) {
            this._prismWire.rotation.y -= dt * 0.5;
            this._prismWire.rotation.x = Math.sin(elapsed * 0.9) * 0.18;
            this._prismWire.position.y = 3.8 + Math.sin(elapsed * 1.8) * 0.08;
        }
        if (this._refreshPulse > 0 && this._refreshRings.length > 0) {
            this._refreshPulse = Math.max(0, this._refreshPulse - dt * 0.8);
            const scale = 1.0 + (1.0 - this._refreshPulse) * 1.8;
            for (const ring of this._refreshRings) {
                ring.scale.set(scale, scale, 1);
                ring.material.opacity = this._refreshPulse;
            }
        }
    }

    getOutputPrismWorldPos() {
        return new THREE.Vector3(15.0, 3.8, 2.0);
    }

    getBoardAnchorWorldPos() {
        return new THREE.Vector3(-2.2, 3.7, 2.0);
    }

    getAnchors() {
        const nnue = this._nnueData;
        const activePb = nnue?.active_phase_bucket ?? 0;
        const phasePos = this._phasePositions[activePb]
            ? this._phasePositions[activePb].clone()
            : new THREE.Vector3(6.2, 3.4, 2.0);
        return {
            gatePos: new THREE.Vector3(-2.2, 3.7, 2.0),
            accStmPos: new THREE.Vector3(2.0, 5.4, 2.0),
            accOppPos: new THREE.Vector3(2.0, 2.0, 2.0),
            phasePos,
            dense1Pos: new THREE.Vector3(8.8, 3.7, 2.0),
            hidden2Pos: new THREE.Vector3(11.8, 3.7, 2.0),
            outputPos: new THREE.Vector3(15.0, 3.8, 2.0),
            isWide: Boolean(nnue?.is_wide),
            hasHidden2: Boolean(nnue?.has_hidden2),
        };
    }
}
