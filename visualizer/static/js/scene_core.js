import * as THREE from 'three';
import { OrbitControls } from '/static/vendor/OrbitControls.js';

export const CAMERA_PRESETS = {
    overview: {
        pos: [6.4, 18.2, 27.2],
        target: [4.8, 4.5, -1.8],
    },
    board: {
        pos: [-9.0, 10.5, 12.5],
        target: [-9.0, 0.8, 2.0],
    },
    nnue: {
        pos: [5.4, 6.2, 20.8],
        target: [5.4, 4.1, 2.0],
    },
    tree: {
        pos: [3.0, 16.8, 4.4],
        target: [3.0, 4.8, -10.8],
    },
    fusion: {
        pos: [16.5, 11.2, 14.0],
        target: [3.5, 4.2, -2.0],
    },
};

export function createTextSprite(text, options = {}) {
    const {
        font = '700 24px "Inter", "Helvetica Neue", "Segoe UI", system-ui, sans-serif',
        color = '#181816',
        bgColor = '#faf8f3',
        borderColor = '#181816',
        paddingX = 16,
        paddingY = 9,
        borderRadius = 0,
        scale = 0.0115,
        depthTest = true,
        renderOrder = 5,
    } = options;

    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d');
    ctx.font = font;
    const metrics = ctx.measureText(text);
    const textWidth = Math.ceil(metrics.width);
    const fontSizeMatch = font.match(/(\d+)px/);
    const fontSize = fontSizeMatch ? parseInt(fontSizeMatch[1], 10) : 26;

    const w = Math.max(64, textWidth + paddingX * 2);
    const h = Math.max(32, Math.ceil(fontSize * 1.35) + paddingY * 2);
    canvas.width = w;
    canvas.height = h;

    ctx.font = font;
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'center';

    if (bgColor) {
        ctx.fillStyle = bgColor;
        roundRect(ctx, 1, 1, w - 2, h - 2, borderRadius);
        ctx.fill();
    }
    if (borderColor) {
        ctx.strokeStyle = borderColor;
        ctx.lineWidth = 2;
        roundRect(ctx, 1, 1, w - 2, h - 2, borderRadius);
        ctx.stroke();
    }

    ctx.fillStyle = color;
    ctx.fillText(text, w / 2, h / 2 + 1);

    const texture = new THREE.CanvasTexture(canvas);
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.minFilter = THREE.LinearFilter;
    texture.magFilter = THREE.LinearFilter;
    texture.generateMipmaps = false;

    const material = new THREE.SpriteMaterial({
        map: texture,
        transparent: true,
        depthTest,
        depthWrite: false,
    });
    const sprite = new THREE.Sprite(material);
    sprite.scale.set(w * scale, h * scale, 1);
    sprite.renderOrder = renderOrder;
    return sprite;
}

function roundRect(ctx, x, y, w, h, r) {
    const radius = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + radius, y);
    ctx.lineTo(x + w - radius, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + radius);
    ctx.lineTo(x + w, y + h - radius);
    ctx.quadraticCurveTo(x + w, y + h, x + w - radius, y + h);
    ctx.lineTo(x + radius, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - radius);
    ctx.lineTo(x, y + radius);
    ctx.quadraticCurveTo(x, y, x + radius, y);
    ctx.closePath();
}

export function disposeObject3D(root) {
    if (!root) return;
    root.traverse((obj) => {
        if (obj.geometry) {
            obj.geometry.dispose();
        }
        if (obj.material) {
            const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
            for (const mat of mats) {
                if (!mat) continue;
                if (mat.map) mat.map.dispose();
                mat.dispose();
            }
        }
    });
}

export class MahixSceneCore {
    constructor(containerEl, { onHover = null, onClick = null } = {}) {
        if (!containerEl) {
            throw new Error('MahixSceneCore requires a container element');
        }
        this.container = containerEl;
        this.onHover = onHover;
        this.onClick = onClick;

        this.scene = new THREE.Scene();
        this.scene.background = new THREE.Color(0xf4f1ea);
        this.scene.fog = new THREE.FogExp2(0xf4f1ea, 0.0038);

        const width = Math.max(1, containerEl.clientWidth || window.innerWidth);
        const height = Math.max(1, containerEl.clientHeight || window.innerHeight);

        this.camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 180);
        const initial = CAMERA_PRESETS.overview;
        this.camera.position.set(...initial.pos);

        this.renderer = new THREE.WebGLRenderer({
            antialias: true,
            powerPreference: 'high-performance',
        });
        this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
        this.renderer.setSize(width, height);
        this.renderer.toneMapping = THREE.LinearToneMapping;
        this.renderer.toneMappingExposure = 1.0;
        this.renderer.shadowMap.enabled = true;
        this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
        this.renderer.domElement.style.display = 'block';
        this.renderer.domElement.style.width = '100%';
        this.renderer.domElement.style.height = '100%';
        containerEl.appendChild(this.renderer.domElement);

        this.controls = new OrbitControls(this.camera, this.renderer.domElement);
        this.controls.target.set(...initial.target);
        this.controls.enableDamping = true;
        this.controls.dampingFactor = 0.07;
        this.controls.maxPolarAngle = Math.PI * 0.485;
        this.controls.minDistance = 4.0;
        this.controls.maxDistance = 56.0;
        this.controls.update();

        this._cameraAnim = null;
        this.controls.addEventListener('start', () => {
            this._cameraAnim = null;
        });

        this._pickables = new Map();
        this._raycaster = new THREE.Raycaster();
        this._raycaster.params.Line.threshold = 0.12;
        this._raycaster.params.Points.threshold = 0.25;
        this._pointer = new THREE.Vector2(-999, -999);
        this._pointerInside = false;
        this._lastHoverMeta = null;
        this._downPos = null;

        this._updateHook = null;
        this._extraHooks = new Set();
        this._clock = new THREE.Clock();
        this._rafId = null;
        this._disposed = false;

        this._buildLights();
        this._buildEnvironment();
        this._bindEvents();
        this._startLoop();
    }

    _buildLights() {
        const hemi = new THREE.HemisphereLight(0xffffff, 0xded8cc, 1.05);
        this.scene.add(hemi);

        const key = new THREE.DirectionalLight(0xfffdf8, 1.35);
        key.position.set(12, 26, 18);
        key.castShadow = true;
        key.shadow.mapSize.set(2048, 2048);
        key.shadow.camera.near = 2;
        key.shadow.camera.far = 70;
        key.shadow.camera.left = -22;
        key.shadow.camera.right = 22;
        key.shadow.camera.top = 22;
        key.shadow.camera.bottom = -22;
        key.shadow.bias = -0.0006;
        this.scene.add(key);

        const fill = new THREE.DirectionalLight(0xf2f4f8, 0.45);
        fill.position.set(-16, 14, 12);
        this.scene.add(fill);
    }

    _buildEnvironment() {
        const envGroup = new THREE.Group();
        envGroup.name = 'environment';

        // Matte architectural gallery floor
        const floorGeo = new THREE.CircleGeometry(50, 64);
        floorGeo.rotateX(-Math.PI / 2);
        const floorMat = new THREE.MeshStandardMaterial({
            color: 0xece7dc,
            roughness: 0.94,
            metalness: 0.0,
        });
        const floor = new THREE.Mesh(floorGeo, floorMat);
        floor.position.y = -0.22;
        floor.receiveShadow = true;
        envGroup.add(floor);

        // Orthogonal drafting grid
        const grid = new THREE.GridHelper(54, 54, 0xd1cbc0, 0xe2ddd2);
        grid.position.set(1.5, -0.20, -2.0);
        if (grid.material) {
            grid.material.transparent = true;
            grid.material.opacity = 0.65;
        }
        envGroup.add(grid);

        // Zone A frame: Chessboard centered at (-9, 0, 2)
        envGroup.add(this._makeZoneRect(-9.0, 2.0, 5.2, 5.2, 0x181816, 0.28));
        const labelA = createTextSprite('I · BOARD & FEATURES', {
            color: '#181816',
            borderColor: '#181816',
            bgColor: '#faf8f3',
            borderRadius: 0,
            font: '700 21px "Inter", "Helvetica Neue", sans-serif',
            scale: 0.0105,
        });
        labelA.position.set(-9.0, 0.22, -3.45);
        envGroup.add(labelA);

        // Zone B frame: NNUE Architecture centered at (6.4, 0, 2)
        envGroup.add(this._makeZoneRect(6.4, 2.0, 10.2, 2.8, 0x181816, 0.28));
        const labelB = createTextSprite('II · NNUE ARCHITECTURE', {
            color: '#181816',
            borderColor: '#181816',
            bgColor: '#faf8f3',
            borderRadius: 0,
            font: '700 21px "Inter", "Helvetica Neue", sans-serif',
            scale: 0.0105,
        });
        labelB.position.set(6.4, 0.30, 5.15);
        envGroup.add(labelB);

        // Zone C frame: Alpha-Beta PVS Tree centered at (1.5, 0, -10.5)
        envGroup.add(this._makeZoneRect(1.5, -10.5, 13.0, 5.4, 0x181816, 0.28));
        const labelC = createTextSprite('III · PVS SEARCH TREE', {
            color: '#181816',
            borderColor: '#181816',
            bgColor: '#faf8f3',
            borderRadius: 0,
            font: '700 21px "Inter", "Helvetica Neue", sans-serif',
            scale: 0.0105,
        });
        labelC.position.set(1.5, 12.5, -7.0);
        envGroup.add(labelC);

        this.scene.add(envGroup);
    }

    _makeZoneRect(cx, cz, halfW, halfD, color, opacity) {
        const pts = [
            new THREE.Vector3(cx - halfW, -0.17, cz - halfD),
            new THREE.Vector3(cx + halfW, -0.17, cz - halfD),
            new THREE.Vector3(cx + halfW, -0.17, cz + halfD),
            new THREE.Vector3(cx - halfW, -0.17, cz + halfD),
        ];
        const geo = new THREE.BufferGeometry().setFromPoints(pts);
        const mat = new THREE.LineBasicMaterial({
            color,
            transparent: true,
            opacity,
        });
        return new THREE.LineLoop(geo, mat);
    }

    _bindEvents() {
        const dom = this.renderer.domElement;

        this._onPointerMove = (e) => {
            const rect = dom.getBoundingClientRect();
            this._pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
            this._pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
            this._pointerInside = true;
            this._updateHover(e.clientX, e.clientY);
        };

        this._onPointerLeave = () => {
            this._pointerInside = false;
            if (this._lastHoverMeta !== null) {
                this._lastHoverMeta = null;
                dom.style.cursor = 'grab';
                if (this.onHover) this.onHover(null, 0, 0);
            }
        };

        this._onPointerDown = (e) => {
            if (e.button === 0) {
                this._downPos = { x: e.clientX, y: e.clientY };
            } else {
                this._downPos = null;
            }
        };

        this._onPointerUp = (e) => {
            if (e.button !== 0 || !this._downPos) return;
            const dx = e.clientX - this._downPos.x;
            const dy = e.clientY - this._downPos.y;
            this._downPos = null;
            if (dx * dx + dy * dy > 25) return; // dragged OrbitControls

            const rect = dom.getBoundingClientRect();
            this._pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
            this._pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
            const hit = this._pickAtPointer();
            if (this.onClick) {
                this.onClick(hit ? hit.meta : null, e.clientX, e.clientY);
            }
        };

        this._onResize = () => this._handleResize();

        dom.addEventListener('pointermove', this._onPointerMove);
        dom.addEventListener('pointerleave', this._onPointerLeave);
        dom.addEventListener('pointerdown', this._onPointerDown);
        dom.addEventListener('pointerup', this._onPointerUp);
        window.addEventListener('resize', this._onResize);

        if (typeof ResizeObserver !== 'undefined') {
            this._resizeObserver = new ResizeObserver(() => this._handleResize());
            this._resizeObserver.observe(this.container);
        }
    }

    _handleResize() {
        if (this._disposed) return;
        const w = Math.max(1, this.container.clientWidth || window.innerWidth);
        const h = Math.max(1, this.container.clientHeight || window.innerHeight);
        this.camera.aspect = w / h;
        this.camera.updateProjectionMatrix();
        this.renderer.setSize(w, h);
    }

    registerPickable(object3d, metaResolver) {
        if (!object3d || typeof metaResolver !== 'function') return;
        this._pickables.set(object3d, metaResolver);
    }

    unregisterPickable(object3d) {
        this._pickables.delete(object3d);
    }

    _pickAtPointer() {
        if (this._pickables.size === 0) return null;
        this._raycaster.setFromCamera(this._pointer, this.camera);
        const roots = [];
        for (const obj of this._pickables.keys()) {
            if (obj.visible) roots.push(obj);
        }
        if (roots.length === 0) return null;

        const hits = this._raycaster.intersectObjects(roots, true);
        for (const hit of hits) {
            let cur = hit.object;
            while (cur) {
                if (this._pickables.has(cur)) {
                    const resolver = this._pickables.get(cur);
                    const meta = resolver(hit);
                    if (meta) {
                        return { meta, hit };
                    }
                    break;
                }
                cur = cur.parent;
            }
        }
        return null;
    }

    _updateHover(clientX, clientY) {
        const result = this._pickAtPointer();
        const meta = result ? result.meta : null;
        this._lastHoverMeta = meta;
        this.renderer.domElement.style.cursor = meta ? 'pointer' : 'grab';
        if (this.onHover) {
            this.onHover(meta, clientX, clientY);
        }
    }

    setCameraPreset(name) {
        const preset = CAMERA_PRESETS[name] || CAMERA_PRESETS.overview;
        this._cameraAnim = {
            startPos: this.camera.position.clone(),
            endPos: new THREE.Vector3(...preset.pos),
            startTarget: this.controls.target.clone(),
            endTarget: new THREE.Vector3(...preset.target),
            elapsed: 0,
            duration: 0.65,
        };
    }

    setUpdateHook(fn) {
        this._updateHook = typeof fn === 'function' ? fn : null;
    }

    addUpdateHook(fn) {
        if (typeof fn === 'function') {
            this._extraHooks.add(fn);
        }
    }

    removeUpdateHook(fn) {
        this._extraHooks.delete(fn);
    }

    getScene() {
        return this.scene;
    }

    getCamera() {
        return this.camera;
    }

    getControls() {
        return this.controls;
    }

    _startLoop() {
        const tick = () => {
            if (this._disposed) return;
            this._rafId = requestAnimationFrame(tick);

            const dt = Math.min(this._clock.getDelta(), 0.08);
            const elapsed = this._clock.elapsedTime;

            if (this._cameraAnim) {
                this._cameraAnim.elapsed += dt;
                const rawT = Math.min(1, this._cameraAnim.elapsed / this._cameraAnim.duration);
                // Cubic ease-out
                const t = 1 - Math.pow(1 - rawT, 3);
                this.camera.position.lerpVectors(this._cameraAnim.startPos, this._cameraAnim.endPos, t);
                this.controls.target.lerpVectors(this._cameraAnim.startTarget, this._cameraAnim.endTarget, t);
                if (rawT >= 1) {
                    this._cameraAnim = null;
                }
            }

            this.controls.update();

            if (this._updateHook) {
                this._updateHook(dt, elapsed);
            }
            for (const fn of this._extraHooks) {
                fn(dt, elapsed);
            }

            this.renderer.render(this.scene, this.camera);
        };
        this._rafId = requestAnimationFrame(tick);
    }

    dispose() {
        this._disposed = true;
        if (this._rafId !== null) {
            cancelAnimationFrame(this._rafId);
            this._rafId = null;
        }
        const dom = this.renderer.domElement;
        dom.removeEventListener('pointermove', this._onPointerMove);
        dom.removeEventListener('pointerleave', this._onPointerLeave);
        dom.removeEventListener('pointerdown', this._onPointerDown);
        dom.removeEventListener('pointerup', this._onPointerUp);
        window.removeEventListener('resize', this._onResize);
        if (this._resizeObserver) {
            this._resizeObserver.disconnect();
        }
        this.controls.dispose();
        disposeObject3D(this.scene);
        this.renderer.dispose();
        if (dom.parentNode === this.container) {
            this.container.removeChild(dom);
        }
    }
}
