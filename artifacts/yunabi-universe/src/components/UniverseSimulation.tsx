import { useRef, useEffect, useState, useCallback } from "react";
import * as THREE from "three";

// ===================== CONSTANTS =====================
const S = 6;
const N = S * S * S;
const NUM_OBS = 2;
const POP_SIZE = 4;
const TICKS_PER_GEN = 18;
const MAX_LEGACY = 6;
const MAX_HISTORY = 30;
const LS_KEY = "yunabi_legacy_v2";
const OFFSET = (S - 1) / 2;

// ===================== PHI NODE (Genetic Programming) =====================
type NT = "const" | "input" | "op" | "cond";
type Op = "+" | "-" | "*" | "/" | "tanh" | "sin";

interface PN {
  t: NT; val?: number; op?: Op;
  l?: PN; r?: PN; cond?: PN; tr?: PN; fl?: PN;
}

const OPS: Op[] = ["+", "-", "*", "/", "tanh", "sin"];
const NTS: NT[] = ["const", "input", "op", "cond"];

function mkNode(depth = 0): PN {
  if (depth >= 3) return Math.random() < 0.6 ? { t: "input" } : { t: "const", val: Math.random() * 2 - 1 };
  const t = NTS[Math.floor(Math.random() * NTS.length)];
  if (t === "const") return { t, val: Math.random() * 2 - 1 };
  if (t === "input") return { t };
  if (t === "op") return { t, op: OPS[Math.floor(Math.random() * OPS.length)], l: mkNode(depth + 1), r: mkNode(depth + 1) };
  return { t: "cond", cond: mkNode(depth + 1), tr: mkNode(depth + 1), fl: mkNode(depth + 1) };
}

function evalNode(n: PN, x: number): number {
  if (n.t === "const") return n.val!;
  if (n.t === "input") return x;
  if (n.t === "op") {
    const l = evalNode(n.l!, x), r = evalNode(n.r!, x);
    if (n.op === "+") return l + r;
    if (n.op === "-") return l - r;
    if (n.op === "*") return l * r;
    if (n.op === "/") return l / (Math.abs(r) + 1e-6);
    if (n.op === "tanh") return Math.tanh(l);
    if (n.op === "sin") return Math.sin(l);
  }
  if (n.t === "cond") return evalNode(n.cond!, x) > 0 ? evalNode(n.tr!, x) : evalNode(n.fl!, x);
  return 0;
}

function mutNode(n: PN, rate = 0.2): PN {
  if (Math.random() < rate) return mkNode();
  if (n.t === "op") return { ...n, l: mutNode(n.l!, rate), r: mutNode(n.r!, rate) };
  if (n.t === "cond") return { ...n, cond: mutNode(n.cond!, rate), tr: mutNode(n.tr!, rate), fl: mutNode(n.fl!, rate) };
  return n;
}

function descNode(n: PN, d = 0): string {
  if (d > 2) return "…";
  if (n.t === "const") return n.val!.toFixed(2);
  if (n.t === "input") return "x";
  if (n.t === "op") {
    if (n.op === "tanh" || n.op === "sin") return `${n.op}(${descNode(n.l!, d + 1)})`;
    return `(${descNode(n.l!, d + 1)}${n.op}${descNode(n.r!, d + 1)})`;
  }
  return `[${descNode(n.cond!, d + 1)}>0?${descNode(n.tr!, d + 1)}:${descNode(n.fl!, d + 1)}]`;
}

// ===================== PRESETS =====================
interface Preset { label: string; desc: string; node: PN; }
const PRESETS: Preset[] = [
  { label: "Identity", desc: "φ(x) = x  — amplify with noise", node: { t: "input" } },
  { label: "Oscillator", desc: "φ(x) = sin(x)  — wave cycling", node: { t: "op", op: "sin", l: { t: "input" } } },
  { label: "Sigmoid", desc: "φ(x) = tanh(x)  — smooth bounded", node: { t: "op", op: "tanh", l: { t: "input" } } },
  { label: "Wave·Field", desc: "φ(x) = x·sin(x)  — amplitude-modulated", node: { t: "op", op: "*", l: { t: "input" }, r: { t: "op", op: "sin", l: { t: "input" } } } },
  { label: "Bifurcator", desc: "φ(x) = x>0 ? sin(x) : tanh(x)", node: { t: "cond", cond: { t: "input" }, tr: { t: "op", op: "sin", l: { t: "input" } }, fl: { t: "op", op: "tanh", l: { t: "input" } } } },
  { label: "Double Wave", desc: "φ(x) = sin(x+sin(x))  — self-modulated", node: { t: "op", op: "sin", l: { t: "op", op: "+", l: { t: "input" }, r: { t: "op", op: "sin", l: { t: "input" } } } } },
];

// ===================== SUBLATTICE =====================
interface SubLat {
  alpha: number; beta: number; gamma: number; theta: number;
  obs: Float32Array[]; rules: PN[];
  mass: Float32Array; momentum: Float32Array; prevCombined: Float32Array;
}

interface Metrics {
  SI: number; ESR: number; ED: number;
  Ep: number; Ek: number; Et: number;
  meanSpeed: number; energyRatio: number; complexity: number;
}

function randn(): number {
  let u = 0, v = 0;
  while (!u) u = Math.random();
  while (!v) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function mkSubLat(): SubLat {
  const base = new Float32Array(N);
  for (let i = 0; i < N; i++) base[i] = randn();
  const mass = new Float32Array(N);
  for (let i = 0; i < N; i++) mass[i] = Math.abs(randn()) + 0.1;
  return {
    alpha: 0.05 + Math.random() * 0.25, beta: 0.1 + Math.random() * 0.35,
    gamma: 0.3 + Math.random() * 0.5, theta: 2.0 + Math.random(),
    obs: Array.from({ length: NUM_OBS }, () => {
      const o = new Float32Array(N);
      for (let i = 0; i < N; i++) o[i] = base[i] + 0.1 * randn();
      return o;
    }),
    rules: [mkNode(), mkNode()], mass, momentum: new Float32Array(N), prevCombined: new Float32Array(N),
  };
}

function stepSubLat(sub: SubLat): [Metrics, Float32Array] {
  for (let k = 0; k < NUM_OBS; k++) {
    const rule = sub.rules[Math.floor(Math.random() * sub.rules.length)];
    const obs = sub.obs[k];
    for (let i = 0; i < N; i++) {
      const phi = evalNode(rule, obs[i]);
      obs[i] = Math.max(-20, Math.min(20, obs[i] + sub.alpha * phi + sub.beta * randn()));
    }
  }
  for (let i = 0; i < N; i++) {
    const mean = sub.obs.reduce((s, o) => s + o[i], 0) / NUM_OBS;
    for (let k = 0; k < NUM_OBS; k++) sub.obs[k][i] += sub.gamma * (mean - sub.obs[k][i]);
  }
  const combined = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    combined[i] = sub.obs.reduce((s, o) => s + o[i], 0) / NUM_OBS;
    sub.momentum[i] = 0.97 * sub.momentum[i] + 0.03 * combined[i];
  }
  let stable = 0, excited = 0, Ek = 0, Ep = 0, sumAbs = 0, temporalChange = 0;
  for (let i = 0; i < N; i++) {
    const v = combined[i], m = sub.momentum[i];
    if (Math.abs(v) < 5) stable++;
    if (Math.abs(v) > sub.theta) excited++;
    Ek += 0.5 * sub.mass[i] * m * m;
    Ep += 0.5 * sub.mass[i] * v * v;
    sumAbs += Math.abs(v);
    temporalChange += Math.abs(v - sub.prevCombined[i]);
  }
  const meanAbs = sumAbs / N;
  let variance = 0;
  for (let i = 0; i < N; i++) { const d = Math.abs(combined[i]) - meanAbs; variance += d * d; }
  const spatialVariety = Math.sqrt(variance / N) / 10;
  const temporalRate = Math.min(1, (temporalChange / N) / 4);
  let edgeCells = 0;
  for (let x = 0; x < S; x++) for (let y = 0; y < S; y++) for (let z = 0; z < S; z++) {
    const idx = x * S * S + y * S + z; const v = combined[idx];
    if (x > 0 && Math.abs(v - combined[(x - 1) * S * S + y * S + z]) > 1.5) { edgeCells++; continue; }
    if (y > 0 && Math.abs(v - combined[x * S * S + (y - 1) * S + z]) > 1.5) { edgeCells++; continue; }
    if (z > 0 && Math.abs(v - combined[x * S * S + y * S + (z - 1)]) > 1.5) { edgeCells++; continue; }
  }
  const complexity = Math.min(1, spatialVariety * 0.4 + Math.min(1, temporalRate) * 0.3 + (edgeCells / N) * 0.3);
  sub.prevCombined.set(combined);
  let edSum = 0;
  for (let i = 0; i < N; i++) edSum += Math.abs(sub.obs[0][i] - sub.obs[NUM_OBS - 1][i]);
  const Et = Ek + Ep;
  return [{ SI: (stable / N) * 100, ESR: (excited / N) * 100, ED: edSum / N, Ep, Ek, Et, meanSpeed: sub.momentum.reduce((s, v) => s + Math.abs(v), 0) / N, energyRatio: Et > 0 ? Ek / Et : 0, complexity }, combined];
}

function mutateSub(sub: SubLat): SubLat {
  const n = mkSubLat();
  n.alpha = Math.max(0.01, sub.alpha * (0.85 + Math.random() * 0.3));
  n.beta = Math.max(0.01, sub.beta * (0.85 + Math.random() * 0.3));
  n.gamma = Math.max(0.05, sub.gamma * (0.85 + Math.random() * 0.3));
  n.theta = sub.theta;
  n.rules = sub.rules.map(r => mutNode(r));
  if (Math.random() < 0.3) n.rules.push(mkNode());
  return n;
}

// ===================== LEGACY RULE LIBRARY =====================
interface LegacyRule { rule: PN; score: number; universe: number; }

function mergeLegacy(existing: LegacyRule[], incoming: LegacyRule[]): LegacyRule[] {
  const all = [...existing, ...incoming];
  all.sort((a, b) => b.score - a.score);
  const seen = new Set<string>(); const deduped: LegacyRule[] = [];
  for (const lr of all) { const key = descNode(lr.rule); if (!seen.has(key)) { seen.add(key); deduped.push(lr); } }
  return deduped.slice(0, MAX_LEGACY);
}
function saveLegacy(l: LegacyRule[]) { try { localStorage.setItem(LS_KEY, JSON.stringify(l)); } catch {} }
function loadLegacy(): LegacyRule[] { try { const r = localStorage.getItem(LS_KEY); if (r) return JSON.parse(r); } catch {} return []; }

// ===================== THREE.JS CONTEXT =====================
interface ThreeCtx {
  renderer: THREE.WebGLRenderer;
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  mesh: THREE.InstancedMesh;
  pivot: THREE.Group;
}

const _color = new THREE.Color();
const _mat = new THREE.Matrix4();
const _pos = new THREE.Vector3();
const _quat = new THREE.Quaternion();
const _scale = new THREE.Vector3();

function updateScene(ctx: ThreeCtx, state: Float32Array, rotY: number) {
  const { mesh, pivot, renderer, scene, camera } = ctx;
  for (let i = 0; i < N; i++) {
    const v = state[i];
    const abs = Math.abs(v);
    const intensity = Math.min(1, abs / 8);
    // Scale cells by intensity — low-value cells shrink to near-zero
    const s = 0.05 + intensity * 0.82;
    const xi = Math.floor(i / (S * S));
    const yi = Math.floor((i % (S * S)) / S);
    const zi = i % S;
    _pos.set(xi - OFFSET, yi - OFFSET, zi - OFFSET);
    _scale.set(s, s, s);
    _mat.compose(_pos, _quat, _scale);
    mesh.setMatrixAt(i, _mat);
    if (v > 0) {
      // Bright red-orange for positive — minimum 40% lightness so always visible
      _color.setHSL(0.02 - intensity * 0.02, 1.0, 0.40 + intensity * 0.40);
    } else if (abs > 0.15) {
      // Bright blue-violet for negative
      _color.setHSL(0.62 + intensity * 0.04, 1.0, 0.38 + intensity * 0.40);
    } else {
      // Near-zero: dim grey so it doesn't disappear entirely
      _color.setRGB(0.15, 0.15, 0.22);
    }
    mesh.setColorAt(i, _color);
  }
  mesh.instanceMatrix.needsUpdate = true;
  if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  pivot.rotation.y = rotY;
  pivot.rotation.x = 0.28;
  renderer.render(scene, camera);
}

function buildThreeCtx(canvas: HTMLCanvasElement): ThreeCtx | null {
  try {
  const W = canvas.width, H = canvas.height;
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setSize(W, H, false);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x02020f);

  const camera = new THREE.PerspectiveCamera(52, W / H, 0.1, 100);
  camera.position.set(11, 8, 11);
  camera.lookAt(0, 0, 0);

  // Lighting — bright and even so all cells are clearly visible
  scene.add(new THREE.AmbientLight(0xffffff, 6));
  const sun = new THREE.DirectionalLight(0xfff8f0, 5);
  sun.position.set(8, 12, 6); scene.add(sun);
  const fill = new THREE.DirectionalLight(0x88bbff, 3);
  fill.position.set(-6, -4, -8); scene.add(fill);
  const back = new THREE.DirectionalLight(0xffffff, 2.5);
  back.position.set(0, -10, -10); scene.add(back);
  const rim = new THREE.DirectionalLight(0xff8855, 2);
  rim.position.set(0, -8, 0); scene.add(rim);

  // Grid of cubes
  const geo = new THREE.BoxGeometry(1, 1, 1);
  const mat = new THREE.MeshStandardMaterial({ roughness: 0.55, metalness: 0.1, vertexColors: true });
  const mesh = new THREE.InstancedMesh(geo, mat, N);
  mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  // Initialise all matrices to identity at grid positions
  for (let i = 0; i < N; i++) {
    const xi = Math.floor(i / (S * S)), yi = Math.floor((i % (S * S)) / S), zi = i % S;
    _mat.identity(); _mat.setPosition(xi - OFFSET, yi - OFFSET, zi - OFFSET);
    mesh.setMatrixAt(i, _mat);
  }
  mesh.instanceMatrix.needsUpdate = true;
  mesh.castShadow = true; mesh.receiveShadow = true;

  const pivot = new THREE.Group();
  pivot.add(mesh);
  scene.add(pivot);

  return { renderer, scene, camera, mesh, pivot };
  } catch {
    return null;
  }
}

// ===================== 2D ISOMETRIC FALLBACK =====================
function drawLattice2D(canvas: HTMLCanvasElement, state: Float32Array) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.fillStyle = "#02020f";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  const TW = Math.floor(canvas.width / (S * 2.8));
  const TH = Math.floor(TW * 0.55);
  const cx = canvas.width / 2;
  const cy = canvas.height * 0.56;
  type Cell = { ix: number; iy: number; iz: number; val: number; depth: number };
  const cells: Cell[] = [];
  for (let x = 0; x < S; x++) for (let y = 0; y < S; y++) for (let z = 0; z < S; z++) {
    const val = state[x * S * S + y * S + z];
    if (Math.abs(val) > 0.15) cells.push({ ix: x, iy: y, iz: z, val, depth: x + z - y });
  }
  cells.sort((a, b) => a.depth - b.depth);
  for (const { ix, iy, iz, val } of cells) {
    const px = cx + (ix - iz) * TW;
    const py = cy + (ix + iz) * TH * 0.5 - iy * TH;
    const intensity = Math.min(1, Math.abs(val) / 5);
    const alpha = 0.5 + intensity * 0.5;
    // Minimum brightness of 120 so even low-intensity cells are clearly visible
    const bright = Math.floor(120 + intensity * 135);
    ctx.beginPath();
    ctx.moveTo(px, py - TH * 0.5); ctx.lineTo(px + TW * 0.88, py);
    ctx.lineTo(px, py + TH * 0.5); ctx.lineTo(px - TW * 0.88, py);
    ctx.closePath();
    ctx.fillStyle = val > 0
      ? `rgba(${bright},${Math.floor(bright * 0.22)},${Math.floor(bright * 0.15)},${alpha})`
      : `rgba(${Math.floor(bright * 0.15)},${Math.floor(bright * 0.28)},${bright},${alpha})`;
    ctx.fill();
    ctx.strokeStyle = "rgba(255,255,255,0.08)"; ctx.lineWidth = 0.5; ctx.stroke();
  }
}

// ===================== SPARKLINE =====================
function SparkLine({ data }: { data: number[] }) {
  if (data.length < 2) return <p className="text-[10px] text-gray-600 text-center py-2">Run more universes to see the trend</p>;
  const W = 400, H = 52, pad = 6;
  const min = Math.min(...data), max = Math.max(...data, min + 0.01);
  const xs = data.map((_, i) => pad + (i / (data.length - 1)) * (W - pad * 2));
  const ys = data.map(v => H - pad - ((v - min) / (max - min)) * (H - pad * 2));
  const points = xs.map((x, i) => `${x.toFixed(1)},${ys[i].toFixed(1)}`).join(" ");
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full" style={{ height: H }}>
      <defs>
        <linearGradient id="sg" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="#34d399" stopOpacity="0.25" />
          <stop offset="100%" stopColor="#34d399" stopOpacity="0" />
        </linearGradient>
      </defs>
      <polygon points={`${xs[0]},${H} ${points} ${xs[xs.length-1]},${H}`} fill="url(#sg)" />
      <polyline points={points} fill="none" stroke="#34d399" strokeWidth="1.5" strokeLinejoin="round" />
      {data.map((_, i) => <circle key={i} cx={xs[i]} cy={ys[i]} r="2.5" fill="#34d399" opacity="0.8" />)}
      <text x={pad} y={H - 1} fontSize="8" fill="#6b7280">U1</text>
      <text x={W - pad} y={H - 1} fontSize="8" fill="#6b7280" textAnchor="end">U{data.length}</text>
      <text x={xs[xs.length-1] + 4} y={ys[ys.length-1] + 3} fontSize="8" fill="#34d399">{(data[data.length - 1] * 100).toFixed(0)}%</text>
    </svg>
  );
}

// ===================== UI COMPONENTS =====================
interface VisStats {
  universe: number; generation: number;
  SI: number; ESR: number; ED: number;
  Ep: number; Ek: number; Et: number;
  meanSpeed: number; energyRatio: number; complexity: number;
  phiFormula: string; legacyCount: number; legacySeeded: boolean;
}

function Pill({ label, value, color = "text-gray-100" }: { label: string; value: string; color?: string }) {
  return (
    <div className="flex flex-col items-center bg-gray-900/80 border border-gray-800 rounded-lg px-3 py-2 min-w-0">
      <span className={`text-sm font-mono font-semibold ${color} truncate w-full text-center`}>{value}</span>
      <span className="text-[10px] text-gray-500 mt-0.5 text-center leading-tight">{label}</span>
    </div>
  );
}

// ===================== MAIN COMPONENT =====================
export default function UniverseSimulation() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const threeRef = useRef<ThreeCtx | null>(null);
  const rotYRef = useRef(0);
  // Mouse-drag rotation
  const dragRef = useRef<{ active: boolean; lastX: number; lastY: number }>({ active: false, lastX: 0, lastY: 0 });
  const pitchRef = useRef(0.28);

  const runningRef = useRef(true);
  const tickRef = useRef(0);
  const genRef = useRef(0);
  const universeRef = useRef(0);
  const frameRef = useRef(0);
  const popRef = useRef<SubLat[]>([]);
  const esrScoresRef = useRef<number[]>([]);
  const combinedRef = useRef<Float32Array>(new Float32Array(N));
  const legacyRef = useRef<LegacyRule[]>([]);
  const bestComplexityRef = useRef(0);
  const bestRuleRef = useRef<PN>(mkNode());

  const [running, setRunning] = useState(true);
  const [showLibrary, setShowLibrary] = useState(false);
  const [showPresets, setShowPresets] = useState(false);
  const [librarySnapshot, setLibrarySnapshot] = useState<LegacyRule[]>([]);
  const [universeHistory, setUniverseHistory] = useState<number[]>([]);
  const [stats, setStats] = useState<VisStats>({
    universe: 1, generation: 0, SI: 100, ESR: 0, ED: 0, Ep: 0, Ek: 0, Et: 0,
    meanSpeed: 0, energyRatio: 0, complexity: 0, phiFormula: "initializing…",
    legacyCount: 0, legacySeeded: false,
  });

  const resetSim = useCallback((isFirst = false) => {
    if (!isFirst && bestComplexityRef.current > 0) {
      const incoming: LegacyRule[] = [{ rule: bestRuleRef.current, score: bestComplexityRef.current, universe: universeRef.current }];
      legacyRef.current = mergeLegacy(legacyRef.current, incoming);
      saveLegacy(legacyRef.current);
      setUniverseHistory(h => [...h.slice(-MAX_HISTORY + 1), bestComplexityRef.current]);
    }
    const legacy = legacyRef.current;
    const seeded = legacy.length > 0 && !isFirst;
    const newPop: SubLat[] = [];
    if (seeded) for (let i = 0; i < Math.min(2, legacy.length); i++) {
      const sub = mkSubLat(); sub.rules = [mutNode(legacy[i].rule, 0.1), mkNode()]; newPop.push(sub);
    }
    while (newPop.length < POP_SIZE) newPop.push(mkSubLat());
    popRef.current = newPop;
    esrScoresRef.current = new Array(POP_SIZE).fill(0);
    combinedRef.current = new Float32Array(N);
    tickRef.current = 0; genRef.current = 0;
    bestComplexityRef.current = 0; bestRuleRef.current = mkNode();
    universeRef.current += 1;
    setLibrarySnapshot([...legacyRef.current]);
    setStats(s => ({ ...s, universe: universeRef.current, generation: 0, ESR: 0, complexity: 0, legacyCount: legacy.length, legacySeeded: seeded }));
  }, []);

  // Mount: restore library, build Three.js scene, start sim
  useEffect(() => {
    const saved = loadLegacy();
    if (saved.length > 0) { legacyRef.current = saved; setLibrarySnapshot(saved); }
    resetSim(true);
  }, [resetSim]);

  // Build Three.js scene once canvas exists
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = buildThreeCtx(canvas);
    threeRef.current = ctx;
    return () => { ctx.renderer.dispose(); };
  }, []);

  // Mouse drag handlers for rotation
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const onDown = (e: MouseEvent) => { dragRef.current = { active: true, lastX: e.clientX, lastY: e.clientY }; };
    const onMove = (e: MouseEvent) => {
      if (!dragRef.current.active) return;
      const dx = e.clientX - dragRef.current.lastX;
      const dy = e.clientY - dragRef.current.lastY;
      rotYRef.current += dx * 0.012;
      pitchRef.current = Math.max(-0.8, Math.min(0.8, pitchRef.current + dy * 0.008));
      dragRef.current.lastX = e.clientX; dragRef.current.lastY = e.clientY;
    };
    const onUp = () => { dragRef.current.active = false; };
    canvas.addEventListener("mousedown", onDown);
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
    return () => { canvas.removeEventListener("mousedown", onDown); window.removeEventListener("mousemove", onMove); window.removeEventListener("mouseup", onUp); };
  }, []);

  // Main animation loop
  useEffect(() => {
    const loop = () => {
      if (runningRef.current && popRef.current.length > 0) {
        tickRef.current++;
        let bestC = -1, bestMetrics: Metrics | null = null, bestFormula = "";
        for (let i = 0; i < popRef.current.length; i++) {
          const sub = popRef.current[i];
          const [metrics, combined] = stepSubLat(sub);
          esrScoresRef.current[i] = (esrScoresRef.current[i] ?? 0) * 0.9 + metrics.complexity * 0.1;
          if (metrics.complexity > bestC) { bestC = metrics.complexity; bestMetrics = metrics; combinedRef.current = combined; bestFormula = descNode(sub.rules[0]); }
          if (metrics.complexity > bestComplexityRef.current) { bestComplexityRef.current = metrics.complexity; bestRuleRef.current = sub.rules[0]; }
        }

        // Auto-rotate (slow, unless dragging)
        if (!dragRef.current.active) rotYRef.current += 0.005;

        // Render — 3D if WebGL available, otherwise 2D isometric fallback
        const ctx = threeRef.current;
        if (ctx) {
          ctx.pivot.rotation.x = pitchRef.current;
          updateScene(ctx, combinedRef.current, rotYRef.current);
        } else if (canvasRef.current) {
          drawLattice2D(canvasRef.current, combinedRef.current);
        }

        if (tickRef.current % TICKS_PER_GEN === 0) {
          const scored = popRef.current.map((sub, i) => [sub, esrScoresRef.current[i]] as [SubLat, number]);
          scored.sort((a, b) => b[1] - a[1]);
          const survivors = scored.slice(0, 2).map(s => s[0]);
          const newPop = [...survivors, ...survivors.map(mutateSub)];
          popRef.current = newPop; esrScoresRef.current = new Array(newPop.length).fill(0); genRef.current++;
        }

        if (tickRef.current % 5 === 0 && bestMetrics) {
          const m = bestMetrics;
          setStats(s => ({ ...s, universe: universeRef.current, generation: genRef.current, SI: m.SI, ESR: m.ESR, ED: m.ED, Ep: m.Ep, Ek: m.Ek, Et: m.Et, meanSpeed: m.meanSpeed, energyRatio: m.energyRatio, complexity: m.complexity, phiFormula: bestFormula, legacyCount: legacyRef.current.length }));
        }
      } else {
        // Keep rendering even when paused (allow drag rotation in 3D)
        if (!dragRef.current.active) rotYRef.current += 0.002;
        const ctx = threeRef.current;
        if (ctx) {
          ctx.pivot.rotation.y = rotYRef.current;
          ctx.pivot.rotation.x = pitchRef.current;
          ctx.renderer.render(ctx.scene, ctx.camera);
        }
      }
      frameRef.current = requestAnimationFrame(loop);
    };
    frameRef.current = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(frameRef.current);
  }, []);

  const togglePause = useCallback(() => { runningRef.current = !runningRef.current; setRunning(r => !r); }, []);
  useEffect(() => { const h = (e: KeyboardEvent) => { if (e.key === " ") togglePause(); }; window.addEventListener("keydown", h); return () => window.removeEventListener("keydown", h); }, [togglePause]);

  const injectPreset = useCallback((node: PN) => {
    const sub = mkSubLat(); sub.rules = [node, mkNode()];
    if (popRef.current.length > 0) { popRef.current[0] = sub; esrScoresRef.current[0] = 0; }
    setShowPresets(false);
  }, []);

  const clearLibrary = useCallback(() => {
    legacyRef.current = []; saveLegacy([]); setLibrarySnapshot([]); setUniverseHistory([]);
    setStats(s => ({ ...s, legacyCount: 0, legacySeeded: false }));
  }, []);

  const esrColor = stats.ESR > 60 ? "text-red-400" : stats.ESR > 30 ? "text-yellow-400" : "text-green-400";
  const siColor = stats.SI > 80 ? "text-green-400" : stats.SI > 50 ? "text-yellow-400" : "text-red-400";
  const complexityColor = stats.complexity > 0.6 ? "text-emerald-400" : stats.complexity > 0.3 ? "text-lime-400" : "text-gray-400";

  return (
    <div className="flex flex-col items-center justify-start min-h-screen bg-gray-950 text-white select-none p-4 pb-8">
      <div className="w-full max-w-2xl">
        <div className="mb-3 text-center">
          <h1 className="text-xl font-bold tracking-wide text-gray-100">Yunabi V78+ Hybrid Universe</h1>
          <p className="text-xs text-gray-500 mt-0.5">3D evolving lattice · genetic Φ rules · observer entanglement · emergent physics</p>
        </div>

        {/* 3D Canvas */}
        <div className="relative w-full rounded-xl overflow-hidden border border-gray-800 shadow-2xl" style={{ aspectRatio: "1 / 1" }}>
          <canvas ref={canvasRef} width={600} height={600} className="w-full h-full cursor-grab active:cursor-grabbing" />

          {!running && (
            <div className="absolute inset-0 flex items-center justify-center bg-black/50 pointer-events-none">
              <span className="text-white text-lg font-semibold tracking-widest opacity-80">PAUSED</span>
            </div>
          )}

          <div className="absolute top-3 left-3 flex flex-col gap-1.5">
            <div className="bg-black/60 border border-gray-700 rounded-lg px-3 py-1.5 text-xs font-mono">
              <span className="text-gray-400">Universe </span><span className="text-white font-bold">{stats.universe}</span>
              <span className="text-gray-500 mx-1.5">·</span>
              <span className="text-gray-400">Gen </span><span className="text-white font-bold">{stats.generation}</span>
            </div>
            {stats.legacySeeded && (
              <div className="bg-amber-950/70 border border-amber-700/60 rounded-lg px-3 py-1 text-[10px] font-mono text-amber-300">
                ⚡ {stats.legacyCount} inherited law{stats.legacyCount !== 1 ? "s" : ""} seeded
              </div>
            )}
            {stats.legacyCount > 0 && !stats.legacySeeded && (
              <div className="bg-black/50 border border-gray-700 rounded-lg px-3 py-1 text-[10px] font-mono text-gray-400">
                📚 {stats.legacyCount} law{stats.legacyCount !== 1 ? "s" : ""} in library
              </div>
            )}
          </div>

          <div className="absolute top-3 right-3 bg-black/50 border border-gray-800 rounded-lg px-2 py-1 text-[9px] text-gray-600 font-mono">
            drag to rotate
          </div>

          <div className="absolute bottom-3 left-0 right-0 flex justify-center px-4">
            <div className="bg-black/65 border border-purple-900/60 rounded-lg px-3 py-1 text-xs font-mono text-purple-300 max-w-full truncate">
              φ(x) = {stats.phiFormula}
            </div>
          </div>
        </div>

        {/* Stats */}
        <div className="mt-3 grid grid-cols-3 sm:grid-cols-6 gap-2">
          <Pill label="Complexity" value={`${(stats.complexity * 100).toFixed(1)}%`} color={complexityColor} />
          <Pill label="ESR %" value={`${stats.ESR.toFixed(1)}%`} color={esrColor} />
          <Pill label="SI %" value={`${stats.SI.toFixed(1)}%`} color={siColor} />
          <Pill label="Entangle Δ" value={stats.ED.toFixed(3)} color="text-cyan-400" />
          <Pill label="Ep (pot.)" value={stats.Ep.toFixed(2)} color="text-blue-400" />
          <Pill label="Ek (kin.)" value={stats.Ek.toFixed(2)} color="text-orange-400" />
        </div>

        {/* Controls */}
        <div className="mt-3 flex flex-wrap gap-2 justify-center">
          <button onClick={togglePause} className="px-4 py-2 rounded text-sm font-medium bg-gray-700 hover:bg-gray-600 border border-gray-600 transition-all">
            {running ? "⏸ Pause" : "▶ Resume"}<span className="text-xs text-gray-400 ml-1">[Space]</span>
          </button>
          <button onClick={() => resetSim(false)} className="px-4 py-2 rounded text-sm font-medium bg-amber-900/60 hover:bg-amber-800/60 border border-amber-700/50 text-amber-200 transition-all">
            → Next Universe
          </button>
          <button onClick={() => { setShowPresets(p => !p); setShowLibrary(false); }} className={`px-4 py-2 rounded text-sm font-medium border transition-all ${showPresets ? "bg-violet-800 border-violet-600 text-violet-100" : "bg-gray-800 hover:bg-gray-700 border-gray-600"}`}>
            ⚗ Inject Rule
          </button>
          <button onClick={() => { setShowLibrary(l => !l); setShowPresets(false); }} className={`px-4 py-2 rounded text-sm font-medium border transition-all ${showLibrary ? "bg-blue-900 border-blue-600 text-blue-100" : "bg-gray-800 hover:bg-gray-700 border-gray-600"}`}>
            📚 Library {librarySnapshot.length > 0 ? `(${librarySnapshot.length})` : ""}
          </button>
        </div>

        {/* Preset panel */}
        {showPresets && (
          <div className="mt-3 bg-gray-900 border border-violet-900/50 rounded-xl p-3">
            <p className="text-xs text-gray-400 mb-2 font-mono">Choose a law to inject into the first population slot:</p>
            <div className="flex flex-col gap-1.5">
              {PRESETS.map(p => (
                <button key={p.label} onClick={() => injectPreset(p.node)} className="text-left px-3 py-2 rounded-lg bg-gray-800 hover:bg-violet-900/40 border border-gray-700 hover:border-violet-700 transition-all">
                  <span className="text-xs font-bold text-violet-300">{p.label}</span>
                  <span className="text-[10px] text-gray-500 block mt-0.5 font-mono">{p.desc}</span>
                </button>
              ))}
            </div>
          </div>
        )}

        {/* Library panel */}
        {showLibrary && (
          <div className="mt-3 bg-gray-900 border border-blue-900/50 rounded-xl p-3">
            <div className="flex items-center justify-between mb-2">
              <p className="text-xs text-gray-400 font-mono">Inherited law library — persists across reloads</p>
              {librarySnapshot.length > 0 && (
                <button onClick={clearLibrary} className="text-[10px] text-red-500 hover:text-red-400 border border-red-900/50 rounded px-2 py-0.5 transition-all">Clear</button>
              )}
            </div>
            {librarySnapshot.length === 0 ? (
              <p className="text-[10px] text-gray-600 text-center py-3">No laws saved yet — run a universe and click → Next Universe</p>
            ) : librarySnapshot.map((lr, i) => (
              <div key={i} className="flex items-center justify-between bg-gray-800 rounded-lg px-3 py-2 border border-gray-700 mb-1.5">
                <div>
                  <span className="text-[10px] text-gray-500">#{i + 1} · U{lr.universe} · </span>
                  <span className="text-[10px] text-emerald-400">{(lr.score * 100).toFixed(1)}% complexity</span>
                  <p className="text-xs font-mono text-purple-300 mt-0.5">φ(x) = {descNode(lr.rule)}</p>
                </div>
                <button onClick={() => { injectPreset(lr.rule); setShowLibrary(false); }} className="text-[10px] text-blue-400 hover:text-blue-300 border border-blue-900/50 hover:border-blue-700 rounded px-2 py-1 ml-2 whitespace-nowrap">Inject</button>
              </div>
            ))}
          </div>
        )}

        {/* Complexity history graph */}
        <div className="mt-3 bg-gray-900/60 border border-gray-800 rounded-xl px-3 pt-2 pb-1">
          <p className="text-[10px] text-gray-500 mb-1 font-mono">Complexity trend across universes</p>
          <SparkLine data={universeHistory} />
        </div>

        {/* Legend */}
        <div className="mt-3 grid grid-cols-2 gap-x-4 gap-y-1 text-[10px] text-gray-500 text-center">
          <div><span className="text-red-400">■</span> Positive field · <span className="text-blue-400">■</span> Negative field · size = intensity</div>
          <div><span className="text-emerald-400">Complexity</span> fitness · <span className="text-yellow-400">ESR</span> excitation rate</div>
          <div><span className="text-cyan-400">Δ</span> Observer entanglement distance</div>
          <div><span className="text-purple-400">φ(x)</span> Active evolved physics rule</div>
        </div>
        <div className="text-[10px] text-gray-700 text-center mt-2">
          {S}³={N} cells · {NUM_OBS} observers · {POP_SIZE} pop · evolves every {TICKS_PER_GEN} ticks · drag to rotate
        </div>
      </div>
    </div>
  );
}
