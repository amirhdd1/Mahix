import * as THREE from 'three';

function createGlowPointTexture() {
    const canvas = document.createElement('canvas');
    canvas.width = 64;
    canvas.height = 64;
    const ctx = canvas.getContext('2d');
    ctx.beginPath();
    ctx.arc(32, 32, 24, 0, Math.PI * 2);
    ctx.fillStyle = '#ffffff';
    ctx.fill();
    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    return tex;
}

export class Particles3D {
    constructor(sceneCore) {
        this.sceneCore = sceneCore;
        this._enabled = false;

        this._anchors = {
            boardPos: new THREE.Vector3(-9.0, 0.6, 2.0),
            gatePos: new THREE.Vector3(-2.2, 3.7, 2.0),
            accStmPos: new THREE.Vector3(2.0, 5.4, 2.0),
            accOppPos: new THREE.Vector3(2.0, 2.0, 2.0),
            phasePos: new THREE.Vector3(6.2, 3.4, 2.0),
            dense1Pos: new THREE.Vector3(8.8, 3.7, 2.0),
            hidden2Pos: new THREE.Vector3(11.8, 3.7, 2.0),
            outputPos: new THREE.Vector3(15.0, 3.8, 2.0),
            treePos: new THREE.Vector3(1.5, 11.5, -7.0),
            isWide: false,
            hasHidden2: true,
        };

        this._count = 90;
        this._particles = new Array(this._count);
        this._positions = new Float32Array(this._count * 3);
        this._colors = new Float32Array(this._count * 3);

        const palette = [
            new THREE.Color(0x1f5699), // Bauhaus Blue: board -> gate -> stm
            new THREE.Color(0x181816), // Charcoal: opp -> phase -> dense
            new THREE.Color(0xe2a414), // Bauhaus Yellow: skip-psqt & output
            new THREE.Color(0x181816), // Charcoal: decision bridge tree <-> output
            new THREE.Color(0x1f5699), // Bauhaus Blue: tree -> board
        ];

        for (let i = 0; i < this._count; i++) {
            const stream = i % 5;
            const c = palette[stream];
            this._particles[i] = {
                stream,
                t: (i / this._count + Math.random() * 0.15) % 1.0,
                speed: 0.14 + (i % 6) * 0.018,
                jitterY: ((i % 5) - 2) * 0.05,
                jitterZ: (((i * 3) % 5) - 2) * 0.05,
            };
            this._colors[i * 3] = c.r;
            this._colors[i * 3 + 1] = c.g;
            this._colors[i * 3 + 2] = c.b;
        }

        const geo = new THREE.BufferGeometry();
        geo.setAttribute('position', new THREE.BufferAttribute(this._positions, 3));
        geo.setAttribute('color', new THREE.BufferAttribute(this._colors, 3));

        const mat = new THREE.PointsMaterial({
            size: 0.14,
            map: createGlowPointTexture(),
            vertexColors: true,
            transparent: true,
            opacity: 0.72,
            blending: THREE.NormalBlending,
            depthWrite: false,
            sizeAttenuation: true,
        });

        this.points = new THREE.Points(geo, mat);
        this.points.name = 'neural-pulses';
        this.points.frustumCulled = false;
        this.points.visible = false;
        this.sceneCore.getScene().add(this.points);

        this._tmp = new THREE.Vector3();
        this._mid = new THREE.Vector3();
        this._psqtStart = new THREE.Vector3(2.0, 6.2, 2.0);
        this._psqtApex = new THREE.Vector3(8.5, 7.65, 2.0);
        this._psqtEnd = new THREE.Vector3(15.0, 4.55, 2.0);
        this._bridgeMid = new THREE.Vector3();
        this.update(0.016);
    }

    setEnabled(enabled) {
        this._enabled = Boolean(enabled);
        this.points.visible = this._enabled;
    }

    setAnchors(anchors = {}) {
        const a = this._anchors;
        if (anchors.boardPos) a.boardPos.copy(anchors.boardPos);
        if (anchors.gatePos) a.gatePos.copy(anchors.gatePos);
        if (anchors.accStmPos) a.accStmPos.copy(anchors.accStmPos);
        if (anchors.accOppPos) a.accOppPos.copy(anchors.accOppPos);
        if (anchors.phasePos) a.phasePos.copy(anchors.phasePos);
        if (anchors.dense1Pos) a.dense1Pos.copy(anchors.dense1Pos);
        if (anchors.hidden2Pos) a.hidden2Pos.copy(anchors.hidden2Pos);
        if (anchors.outputPos) a.outputPos.copy(anchors.outputPos);
        if (anchors.treePos) a.treePos.copy(anchors.treePos);
        if (anchors.isWide !== undefined) a.isWide = Boolean(anchors.isWide);
        if (anchors.hasHidden2 !== undefined) a.hasHidden2 = Boolean(anchors.hasHidden2);
    }

    _evalQuad(p0, p1, p2, t, out) {
        const omt = 1 - t;
        out.set(
            omt * omt * p0.x + 2 * omt * t * p1.x + t * t * p2.x,
            omt * omt * p0.y + 2 * omt * t * p1.y + t * t * p2.y,
            omt * omt * p0.z + 2 * omt * t * p1.z + t * t * p2.z
        );
    }

    _evalPolyline(pts, t, out) {
        const n = pts.length - 1;
        const scaled = Math.min(n - 1e-5, Math.max(0, t * n));
        const seg = Math.floor(scaled);
        const localT = scaled - seg;
        out.lerpVectors(pts[seg], pts[seg + 1], localT);
    }

    update(dt = 0.016) {
        if (!this._enabled) return;

        const step = Math.min(Math.max(dt, 0), 0.08);
        const a = this._anchors;
        const posArr = this._positions;

        // Prebuild waypoints without per-particle allocations
        const deepRoute = a.isWide
            ? [a.gatePos, a.accOppPos, a.phasePos, a.outputPos]
            : a.hasHidden2
                ? [a.gatePos, a.accOppPos, a.phasePos, a.dense1Pos, a.hidden2Pos, a.outputPos]
                : [a.gatePos, a.accOppPos, a.phasePos, a.dense1Pos, a.outputPos];

        const stmRoute = a.isWide
            ? [a.boardPos, a.gatePos, a.accStmPos, a.phasePos, a.outputPos]
            : [a.boardPos, a.gatePos, a.accStmPos, a.phasePos, a.dense1Pos];

        for (let i = 0; i < this._count; i++) {
            const p = this._particles[i];
            p.t = (p.t + step * p.speed) % 1.0;

            if (p.stream === 0) {
                this._evalPolyline(stmRoute, p.t, this._tmp);
                this._tmp.y += p.jitterY;
                this._tmp.z += p.jitterZ;
            } else if (p.stream === 1) {
                this._evalPolyline(deepRoute, p.t, this._tmp);
                this._tmp.y += p.jitterY;
                this._tmp.z += p.jitterZ;
            } else if (p.stream === 2) {
                // Skip-PSQT Overhead Arch
                this._evalQuad(this._psqtStart, this._psqtApex, this._psqtEnd, p.t, this._tmp);
            } else if (p.stream === 3) {
                // Output Prism -> Active Tree Node
                this._bridgeMid.set(
                    (a.outputPos.x + a.treePos.x) * 0.5,
                    Math.max(a.outputPos.y, a.treePos.y, 6.0) + 2.2,
                    (a.outputPos.z + a.treePos.z) * 0.5 - 1.0
                );
                this._evalQuad(a.outputPos, this._bridgeMid, a.treePos, p.t, this._tmp);
            } else {
                // Active Tree Node -> Board Target
                this._bridgeMid.set(
                    (a.treePos.x + a.boardPos.x) * 0.5,
                    Math.max(a.treePos.y, 4.2) + 1.6,
                    (a.treePos.z + a.boardPos.z) * 0.5
                );
                this._evalQuad(a.treePos, this._bridgeMid, a.boardPos, p.t, this._tmp);
            }

            posArr[i * 3] = this._tmp.x;
            posArr[i * 3 + 1] = this._tmp.y;
            posArr[i * 3 + 2] = this._tmp.z;
        }

        this.points.geometry.attributes.position.needsUpdate = true;
    }
}
