import * as THREE from 'three';
import { createTextSprite, disposeObject3D } from './scene_core.js';
import { squareCenterWorld, sqNameToIndex } from './board_3d.js';

const NODE_COLORS = {
    root: 0xe2a414,
    pv: 0xe2a414,
    normal: 0x1f5699,
    tt_hit: 0xe2a414,
    beta_cut: 0xd13426,
    pruned: 0xd13426,
    lmr: 0x4e79a7,
    check_ext: 0x181816,
    qsearch: 0x4a4844,
};

export class Tree3D {
    constructor(sceneCore, { onSelectNode = null } = {}) {
        this.sceneCore = sceneCore;
        this.onSelectNode = onSelectNode;

        this.rootGroup = new THREE.Group();
        this.rootGroup.name = 'zone-c-tree';
        this.sceneCore.getScene().add(this.rootGroup);

        this.nodesGroup = new THREE.Group();
        this.edgesGroup = new THREE.Group();
        this.labelsGroup = new THREE.Group();
        this.reticleGroup = new THREE.Group();
        this.bridgeGroup = new THREE.Group();

        this.rootGroup.add(
            this.edgesGroup,
            this.nodesGroup,
            this.labelsGroup,
            this.reticleGroup,
            this.bridgeGroup
        );

        this._searchData = null;
        this._showPruned = true;
        this._showQSearch = true;

        this._nodeMap = new Map();       // id -> node
        this._nodePos = new Map();       // id -> Vector3
        this._nodeMesh = new Map();      // id -> Object3D (mesh or group)
        this._nodeMats = new Map();      // id -> Material[]
        this._nodeEdges = new Map();     // id -> { line, mat, isPv, isPruned, isQSearch }
        this._nodeFirstSeq = new Map();  // id -> earliest event seq
        this._pickables = [];

        this._activeNodeId = null;
        this._selectedNodeId = null;
        this._stepIndex = -1;
        this._events = [];

        this._buildReticle();

        this._onTick = (dt, elapsed) => this._tick(dt, elapsed);
        this.sceneCore.addUpdateHook(this._onTick);
    }

    _buildReticle() {
        const outerGeo = new THREE.TorusGeometry(0.38, 0.022, 10, 32);
        const outerMat = new THREE.MeshBasicMaterial({
            color: 0x181816,
            transparent: true,
            opacity: 0.92,
        });
        this._reticleOuter = new THREE.Mesh(outerGeo, outerMat);
        this.reticleGroup.add(this._reticleOuter);
        this.reticleGroup.visible = false;
    }

    buildTree(searchData, opts = {}) {
        if (opts.showPruned !== undefined) this._showPruned = Boolean(opts.showPruned);
        if (opts.showQSearch !== undefined) this._showQSearch = Boolean(opts.showQSearch);
        this._searchData = searchData || null;

        for (const obj of this._pickables) {
            this.sceneCore.unregisterPickable(obj);
        }
        this._pickables = [];
        this._nodeMap.clear();
        this._nodePos.clear();
        this._nodeMesh.clear();
        this._nodeMats.clear();
        this._nodeEdges.clear();
        this._nodeFirstSeq.clear();

        disposeObject3D(this.nodesGroup);
        disposeObject3D(this.edgesGroup);
        disposeObject3D(this.labelsGroup);
        disposeObject3D(this.bridgeGroup);
        this.nodesGroup.clear();
        this.edgesGroup.clear();
        this.labelsGroup.clear();
        this.bridgeGroup.clear();
        this.reticleGroup.visible = false;

        const rawNodes = searchData?.nodes_list || searchData?.nodes || [];
        if (!Array.isArray(rawNodes) || rawNodes.length === 0) return;

        for (const n of rawNodes) {
            this._nodeMap.set(n.id, n);
        }

        const rootId = searchData?.root_id ?? rawNodes.find((n) => n.parent_id === null || n.parent_id === undefined)?.id ?? rawNodes[0].id;
        this._activeNodeId = rootId;

        // Index earliest event sequence per node for playback illumination
        const events = searchData?.events || searchData?.timeline_events || [];
        this._events = events;
        events.forEach((ev, idx) => {
            if (ev && ev.node_id !== undefined && ev.node_id !== null) {
                if (!this._nodeFirstSeq.has(ev.node_id)) {
                    this._nodeFirstSeq.set(ev.node_id, idx);
                }
            }
        });

        this._computeChandelierLayout(rawNodes, rootId);
        this._createGeometry(rawNodes, rootId);
        this.setLayerVisibility({ showPruned: this._showPruned, showQSearch: this._showQSearch });
        this.setPlaybackStep(Math.max(0, events.length - 1), events, rootId);
    }

    _computeChandelierLayout(rawNodes, rootId) {
        const childrenByParent = new Map();
        for (const n of rawNodes) {
            childrenByParent.set(n.id, []);
        }
        for (const n of rawNodes) {
            if (n.parent_id !== null && n.parent_id !== undefined && childrenByParent.has(n.parent_id) && n.id !== n.parent_id) {
                childrenByParent.get(n.parent_id).push(n.id);
            }
        }

        // Subtree leaf-width weights (bottom-up with cycle guard)
        const weights = new Map();
        const visited = new Set();
        const computeWeight = (id) => {
            if (visited.has(id)) return 1.0;
            visited.add(id);
            const kids = childrenByParent.get(id) || [];
            if (kids.length === 0) {
                const node = this._nodeMap.get(id);
                const w = node?.node_type === 'pruned' ? 0.65 : 1.0;
                weights.set(id, w);
                return w;
            }
            let sum = 0;
            for (const c of kids) {
                sum += computeWeight(c);
            }
            const total = Math.max(1.0, sum);
            weights.set(id, total);
            return total;
        };
        computeWeight(rootId);

        // Tier parameters strictly within z in [-15.8, -6.8] centered at x = 1.5
        const tierConfig = (ply) => {
            if (ply === 0) return { y: 11.5, rx: 0, rz: 0 };
            if (ply === 1) return { y: 8.6, rx: 6.8, rz: 2.5 };
            if (ply === 2) return { y: 5.8, rx: 9.8, rz: 4.5 };
            if (ply === 3) return { y: 3.2, rx: 11.8, rz: 6.6 };
            const extra = ply - 4;
            return {
                y: Math.max(0.82, 1.35 - extra * 0.22),
                rx: Math.min(13.0, 12.6 + extra * 0.25),
                rz: Math.min(8.7, 8.2 + extra * 0.2),
            };
        };

        const placed = new Set();
        const assignPos = (id, ply, thetaStart, thetaEnd, siblingIdx = 0) => {
            if (placed.has(id)) return;
            placed.add(id);

            const theta = 0.5 * (thetaStart + thetaEnd);
            const cfg = tierConfig(ply);

            if (ply === 0) {
                this._nodePos.set(id, new THREE.Vector3(1.5, 11.5, -7.0));
            } else {
                // Slight radial stagger at dense levels so adjacent leaves have clean 3D separation
                const jitter = ply >= 2 ? (siblingIdx % 2 === 0 ? -0.22 : 0.22) : 0;
                const x = 1.5 + Math.sin(theta) * cfg.rx;
                const z = Math.max(-15.75, Math.min(-5.4, -6.9 - Math.cos(theta) * (cfg.rz + jitter)));
                const y = cfg.y + (ply >= 3 ? (siblingIdx % 3 - 1) * 0.14 : 0);
                this._nodePos.set(id, new THREE.Vector3(x, y, z));
            }

            const kids = childrenByParent.get(id) || [];
            if (kids.length === 0) return;

            let totalW = 0;
            for (const c of kids) totalW += weights.get(c) || 1.0;

            let cursor = thetaStart;
            const span = thetaEnd - thetaStart;
            kids.forEach((cid, idx) => {
                const cw = weights.get(cid) || 1.0;
                const cSpan = span * (cw / totalW);
                assignPos(cid, ply + 1, cursor, cursor + cSpan, idx);
                cursor += cSpan;
            });
        };

        const halfArc = Math.PI * 0.44;
        assignPos(rootId, 0, -halfArc, halfArc, 0);

        // Safety fallback for any disconnected nodes
        let orphanIdx = 0;
        for (const n of rawNodes) {
            if (!this._nodePos.has(n.id)) {
                const ply = Math.max(1, n.ply ?? n.depth ?? 1);
                const cfg = tierConfig(ply);
                const ang = ((orphanIdx++ % 16) / 15 - 0.5) * Math.PI * 0.7;
                this._nodePos.set(
                    n.id,
                    new THREE.Vector3(
                        1.5 + Math.sin(ang) * cfg.rx,
                        cfg.y,
                        -6.9 - Math.cos(ang) * cfg.rz
                    )
                );
            }
        }
    }

    _createGeometry(rawNodes, rootId) {
        for (const node of rawNodes) {
            const pos = this._nodePos.get(node.id);
            if (!pos) continue;

            const nType = node.id === rootId ? 'root' : (node.is_pv ? 'pv' : (node.node_type || 'normal'));
            const color = NODE_COLORS[nType] ?? NODE_COLORS.normal;
            const mats = [];
            let nodeObj;

            const makeMat = (hex, _unused = 0, opacity = 0.95) => {
                const m = new THREE.MeshStandardMaterial({
                    color: hex,
                    roughness: 0.70,
                    metalness: 0.04,
                    transparent: true,
                    opacity,
                });
                mats.push(m);
                return m;
            };

            if (nType === 'root' || nType === 'pv') {
                const r = nType === 'root' ? 0.32 : 0.21;
                nodeObj = new THREE.Mesh(new THREE.OctahedronGeometry(r, 0), makeMat(color));
            } else if (nType === 'tt_hit') {
                const g = new THREE.OctahedronGeometry(0.16, 0);
                g.scale(0.85, 1.35, 0.85);
                nodeObj = new THREE.Mesh(g, makeMat(color));
            } else if (nType === 'beta_cut') {
                nodeObj = new THREE.Group();
                nodeObj.add(new THREE.Mesh(new THREE.IcosahedronGeometry(0.16, 0), makeMat(color)));
                const ringGeo = new THREE.RingGeometry(0.22, 0.28, 18);
                ringGeo.rotateX(Math.PI / 2);
                const ringMat = new THREE.MeshBasicMaterial({
                    color,
                    side: THREE.DoubleSide,
                    transparent: true,
                    opacity: 0.85,
                });
                mats.push(ringMat);
                nodeObj.add(new THREE.Mesh(ringGeo, ringMat));
            } else if (nType === 'pruned') {
                const g = new THREE.CylinderGeometry(0.10, 0.10, 0.22, 3);
                nodeObj = new THREE.Mesh(g, makeMat(color, 0, 0.85));
            } else if (nType === 'lmr') {
                const g = new THREE.OctahedronGeometry(0.15, 0);
                g.scale(0.75, 1.45, 0.75);
                nodeObj = new THREE.Mesh(g, makeMat(color));
            } else if (nType === 'check_ext') {
                nodeObj = new THREE.Group();
                nodeObj.add(new THREE.Mesh(new THREE.SphereGeometry(0.155, 14, 10), makeMat(color)));
                const haloGeo = new THREE.TorusGeometry(0.23, 0.022, 8, 22);
                const haloMat = new THREE.MeshBasicMaterial({
                    color: 0x181816,
                    transparent: true,
                    opacity: 0.85,
                });
                mats.push(haloMat);
                nodeObj.add(new THREE.Mesh(haloGeo, haloMat));
            } else if (nType === 'qsearch') {
                nodeObj = new THREE.Mesh(new THREE.BoxGeometry(0.18, 0.18, 0.18), makeMat(color));
            } else {
                nodeObj = new THREE.Mesh(new THREE.SphereGeometry(0.145, 14, 10), makeMat(color));
            }

            nodeObj.position.copy(pos);
            nodeObj.userData = { nodeId: node.id, nodeType: nType };
            this.nodesGroup.add(nodeObj);
            this._nodeMesh.set(node.id, nodeObj);
            this._nodeMats.set(node.id, mats);

            this._pickables.push(nodeObj);
            this.sceneCore.registerPickable(nodeObj, () => ({
                kind: 'tree_node',
                node_id: node.id,
                node,
            }));

            // Ply-1 labels for quick readability
            if (node.ply === 1 && (node.move_san || node.move_uci)) {
                const lbl = createTextSprite(node.move_san || node.move_uci, {
                    font: '700 16px "Inter", monospace',
                    color: '#181816',
                    borderColor: nType === 'pv' ? '#e2a414' : '#181816',
                    bgColor: '#faf8f3',
                    borderRadius: 0,
                    paddingX: 8,
                    paddingY: 4,
                    scale: 0.0075,
                });
                lbl.position.set(pos.x, pos.y + 0.36, pos.z);
                this.labelsGroup.add(lbl);
            }

            // Edge from parent -> node
            if (node.parent_id !== null && node.parent_id !== undefined && this._nodePos.has(node.parent_id)) {
                const pPos = this._nodePos.get(node.parent_id);
                const isPv = Boolean(node.is_pv);
                const isPruned = nType === 'pruned';
                const isQSearch = nType === 'qsearch';
                let edgeObj;
                let edgeMat;

                if (isPv) {
                    const mid = pPos.clone().lerp(pos, 0.5);
                    mid.y += 0.25;
                    const curve = new THREE.QuadraticBezierCurve3(pPos, mid, pos);
                    const tubeGeo = new THREE.TubeGeometry(curve, 16, 0.036, 7, false);
                    edgeMat = new THREE.MeshStandardMaterial({
                        color: 0xe2a414,
                        roughness: 0.62,
                        metalness: 0.04,
                        transparent: true,
                        opacity: 0.96,
                    });
                    edgeObj = new THREE.Mesh(tubeGeo, edgeMat);
                } else if (isPruned) {
                    const lineGeo = new THREE.BufferGeometry().setFromPoints([pPos, pos]);
                    edgeMat = new THREE.LineDashedMaterial({
                        color: 0xd13426,
                        dashSize: 0.18,
                        gapSize: 0.14,
                        transparent: true,
                        opacity: 0.42,
                    });
                    edgeObj = new THREE.Line(lineGeo, edgeMat);
                    edgeObj.computeLineDistances();
                } else if (nType === 'lmr' && node.lmr_researched) {
                    const mid = pPos.clone().lerp(pos, 0.5);
                    mid.z += 0.45;
                    const curve = new THREE.QuadraticBezierCurve3(pPos, mid, pos);
                    const pts = curve.getPoints(14);
                    const lineGeo = new THREE.BufferGeometry().setFromPoints(pts);
                    edgeMat = new THREE.LineBasicMaterial({
                        color: 0x1f5699,
                        transparent: true,
                        opacity: 0.65,
                    });
                    edgeObj = new THREE.Line(lineGeo, edgeMat);
                } else {
                    const lineGeo = new THREE.BufferGeometry().setFromPoints([pPos, pos]);
                    edgeMat = new THREE.LineBasicMaterial({
                        color: 0x8a847a,
                        transparent: true,
                        opacity: 0.34,
                    });
                    edgeObj = new THREE.Line(lineGeo, edgeMat);
                }

                this.edgesGroup.add(edgeObj);
                this._nodeEdges.set(node.id, {
                    obj: edgeObj,
                    mat: edgeMat,
                    isPv,
                    isPruned,
                    isQSearch,
                });
            }
        }
    }

    setLayerVisibility({ showPruned, showQSearch }) {
        if (showPruned !== undefined) this._showPruned = Boolean(showPruned);
        if (showQSearch !== undefined) this._showQSearch = Boolean(showQSearch);

        for (const [id, node] of this._nodeMap.entries()) {
            const isPruned = node.node_type === 'pruned';
            const isQSearch = node.node_type === 'qsearch';
            const visible = (!isPruned || this._showPruned) && (!isQSearch || this._showQSearch);
            const mesh = this._nodeMesh.get(id);
            if (mesh) mesh.visible = visible;
            const edge = this._nodeEdges.get(id);
            if (edge) edge.obj.visible = visible;
        }
    }

    setPlaybackStep(stepIndex, events = null, selectedNodeId = null) {
        this._stepIndex = typeof stepIndex === 'number' ? stepIndex : 0;
        if (Array.isArray(events)) {
            this._events = events;
        }

        let activeId = selectedNodeId;
        if ((activeId === null || activeId === undefined) && this._events.length > 0) {
            const clamped = Math.max(0, Math.min(this._events.length - 1, this._stepIndex));
            activeId = this._events[clamped]?.node_id ?? null;
        }
        if (activeId !== null && activeId !== undefined && this._nodeMap.has(activeId)) {
            this._activeNodeId = activeId;
            this._selectedNodeId = selectedNodeId;
        }

        const hasTimeline = this._events.length > 0 && this._nodeFirstSeq.size > 0;
        for (const [id, mats] of this._nodeMats.entries()) {
            const node = this._nodeMap.get(id);
            const firstSeq = this._nodeFirstSeq.get(id);
            const explored = !hasTimeline || firstSeq === undefined || firstSeq <= this._stepIndex || id === this._activeNodeId;
            const isPruned = node?.node_type === 'pruned';
            const targetOpacity = explored ? (isPruned ? 0.78 : 0.96) : 0.10;

            for (const m of mats) {
                m.opacity = targetOpacity;
                if (m.emissiveIntensity !== undefined) {
                    m.emissiveIntensity = explored ? (node?.is_pv ? 0.85 : 0.55) : 0.06;
                }
            }

            const edge = this._nodeEdges.get(id);
            if (edge) {
                edge.mat.opacity = explored ? (edge.isPv ? 0.94 : edge.isPruned ? 0.55 : 0.45) : 0.08;
            }
        }

        const activePos = this._nodePos.get(this._activeNodeId);
        if (activePos) {
            this.reticleGroup.position.copy(activePos);
            this.reticleGroup.visible = true;
            this._rebuildDecisionBridge(this._activeNodeId, activePos);
        } else {
            this.reticleGroup.visible = false;
        }
    }

    _rebuildDecisionBridge(nodeId, nodePos) {
        disposeObject3D(this.bridgeGroup);
        this.bridgeGroup.clear();

        const node = this._nodeMap.get(nodeId);
        let boardTarget = new THREE.Vector3(-9.0, 0.7, 2.0);
        if (node?.move_uci && node.move_uci.length >= 4) {
            const toSq = sqNameToIndex(node.move_uci.slice(2, 4));
            if (toSq >= 0) {
                boardTarget = squareCenterWorld(toSq).setY(0.7);
            }
        }

        const prismPos = new THREE.Vector3(15.0, 4.35, 2.0);

        // Segment 1: Active Tree Node (Zone C) -> Board Target (Zone A)
        const mid1 = nodePos.clone().lerp(boardTarget, 0.5);
        mid1.y = Math.max(nodePos.y, 4.2) + 1.6;
        const c1 = new THREE.QuadraticBezierCurve3(nodePos, mid1, boardTarget);

        // Segment 2: Board Target (Zone A) -> NNUE Output Prism (Zone B), arching above NNUE tower
        const mid2 = new THREE.Vector3(3.0, 9.2, 3.2);
        const c2 = new THREE.QuadraticBezierCurve3(boardTarget, mid2, prismPos);

        // Segment 3: NNUE Output Prism (Zone B) -> Active Tree Node (Zone C)
        const mid3 = prismPos.clone().lerp(nodePos, 0.5);
        mid3.y = Math.max(nodePos.y, 6.0) + 2.2;
        mid3.z -= 1.0;
        const c3 = new THREE.QuadraticBezierCurve3(prismPos, mid3, nodePos);

        const segments = [
            { curve: c1, color: 0xe2a414, opacity: 0.85 },
            { curve: c2, color: 0x181816, opacity: 0.35 },
            { curve: c3, color: 0x181816, opacity: 0.35 },
        ];

        for (const seg of segments) {
            const pts = seg.curve.getPoints(36);
            const lineGeo = new THREE.BufferGeometry().setFromPoints(pts);
            const lineMat = new THREE.LineBasicMaterial({
                color: seg.color,
                transparent: true,
                opacity: seg.opacity,
            });
            this.bridgeGroup.add(new THREE.Line(lineGeo, lineMat));
        }
    }

    _tick(dt, _elapsed) {
        if (this.reticleGroup.visible) {
            this._reticleOuter.rotation.z += dt * 0.8;
            this._reticleOuter.rotation.y += dt * 0.4;
        }
    }

    getActiveNodeWorldPos() {
        const pos = this._nodePos.get(this._activeNodeId);
        return pos ? pos.clone() : new THREE.Vector3(1.5, 11.5, -7.0);
    }
}
