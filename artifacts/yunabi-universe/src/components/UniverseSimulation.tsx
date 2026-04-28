import { useRef, useEffect, useState, useCallback } from "react";
import * as THREE from "three";
import {
  createWorld, tickWorld, worldStats, serializeWorld, reviveWorld,
  unidx as agentUnidx, MAX_AGENTS,
} from "../simulation/agents";
import type { World, SavedWorld } from "../simulation/agents";
import {
  createBarrier, tickBarrier, barrierStats, barrierSignal, barrierXZSlice,
  serializeBarrier, reviveBarrier, BS, BARRIER_A_END, BARRIER_B_START,
} from "../simulation/barrier";
import type { BarrierField, SavedBarrier } from "../simulation/barrier";
import {
  createWeather, tickWeather, weatherStats, serializeWeather, reviveWeather,
} from "../simulation/weather";
import type { WeatherSystem, SavedWeather } from "../simulation/weather";
import {
  createPatterns, detectPatterns, aliveStableCount, noveltyDrought,
  serializePatterns, revivePatterns,
} from "../simulation/patterns";
import type { PatternDetector, SavedPatterns } from "../simulation/patterns";

// ===================== CONSTANTS =====================
const S = 16;
const N = S * S * S;
const NUM_OBS = 2;
const POP_SIZE = 4;
const TICKS_PER_GEN = 20;
const MAX_LEGACY = 8;
const MAX_HISTORY = 30;
const MAX_LAWS = 8;
const LS_KEY = "yunabi_legacy_v3";
const SESSION_KEY = "yunabi_session_v1";
const OFFSET = (S - 1) / 2;

// Physics
const OMEGA_DECAY = 0.88;    // memory field temporal decay rate
const OMEGA_K = 0.25;        // memory → phi input coupling strength
const MAX_DELTA = 2.5;       // causal speed limit (max state change per step)
const NEIGHBOR_K = 0.14;     // spatial Laplacian coupling (field locality)

// Law discovery
const SIG_THRESHOLD = 0.22;  // invariant signature similarity threshold
const LAW_MATCHES = 2;       // universe matches needed to confirm a law

// Precomputed 6-connectivity neighbor list for every cell
const NEIGHBORS: number[][] = Array.from({ length: N }, (_, i) => {
  const x = Math.floor(i / (S * S)), y = Math.floor((i % (S * S)) / S), z = i % S;
  const ns: number[] = [];
  if (x > 0) ns.push((x - 1) * S * S + y * S + z);
  if (x < S - 1) ns.push((x + 1) * S * S + y * S + z);
  if (y > 0) ns.push(x * S * S + (y - 1) * S + z);
  if (y < S - 1) ns.push(x * S * S + (y + 1) * S + z);
  if (z > 0) ns.push(x * S * S + y * S + (z - 1));
  if (z < S - 1) ns.push(x * S * S + y * S + (z + 1));
  return ns;
});

// ===================== PHI NODE (Genetic Programming) =====================
type NT = "const" | "input" | "op" | "cond";
type Op = "+" | "-" | "*" | "/" | "tanh" | "sin";
interface PN { t: NT; val?: number; op?: Op; l?: PN; r?: PN; cond?: PN; tr?: PN; fl?: PN; }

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
  { label: "Identity",    desc: "φ(x) = x  — linear amplification",   node: { t: "input" } },
  { label: "Oscillator",  desc: "φ(x) = sin(x)  — wave cycling",       node: { t: "op", op: "sin", l: { t: "input" } } },
  { label: "Sigmoid",     desc: "φ(x) = tanh(x)  — smooth bounded",    node: { t: "op", op: "tanh", l: { t: "input" } } },
  { label: "Wave·Field",  desc: "φ(x) = x·sin(x)  — amplitude-mod",   node: { t: "op", op: "*", l: { t: "input" }, r: { t: "op", op: "sin", l: { t: "input" } } } },
  { label: "Bifurcator",  desc: "φ(x) = x>0 ? sin(x) : tanh(x)",      node: { t: "cond", cond: { t: "input" }, tr: { t: "op", op: "sin", l: { t: "input" } }, fl: { t: "op", op: "tanh", l: { t: "input" } } } },
  { label: "Double Wave", desc: "φ(x) = sin(x+sin(x))  — self-mod",   node: { t: "op", op: "sin", l: { t: "op", op: "+", l: { t: "input" }, r: { t: "op", op: "sin", l: { t: "input" } } } } },
];

// ===================== INVARIANT SIGNATURES =====================
interface InvariantSig {
  meanAbs: number;      // mean |field| — energy density
  energyRatio: number;  // Ek / Et — kinetic fraction
  spatialOrder: number; // neighbor correlation — structural order [0,1]
  stability: number;    // inverse temporal change rate — persistence [0,1]
}

function sigDistance(a: InvariantSig, b: InvariantSig): number {
  const norm = (v: number, ref: number) => v / (Math.max(ref, 0.1));
  const d1 = norm(a.meanAbs, Math.max(a.meanAbs, b.meanAbs)) - norm(b.meanAbs, Math.max(a.meanAbs, b.meanAbs));
  const d2 = a.energyRatio - b.energyRatio;
  const d3 = a.spatialOrder - b.spatialOrder;
  const d4 = a.stability - b.stability;
  return Math.sqrt(d1 * d1 + d2 * d2 + d3 * d3 + d4 * d4) / 2;
}

function sigLabel(sig: InvariantSig): string {
  if (sig.spatialOrder > 0.65 && sig.stability > 0.65) return "Crystal Law";
  if (sig.spatialOrder < 0.35 && sig.stability > 0.65) return "Plasma Law";
  if (sig.energyRatio > 0.65 && sig.stability < 0.4)  return "Wave Law";
  if (sig.energyRatio < 0.35 && sig.stability > 0.55) return "Static Law";
  if (sig.spatialOrder > 0.5 && sig.energyRatio > 0.5) return "Vortex Law";
  if (sig.meanAbs > 6)                                 return "Dense Law";
  return "Emergent Law";
}

// ===================== SUBLATTICE =====================
interface SigAcc { meanAbs: number; energyRatio: number; spatialOrder: number; stability: number; count: number; }

interface SubLat {
  alpha: number; beta: number; gamma: number; theta: number;
  obs: Float32Array[];
  omega: Float32Array;       // Ω memory field per cell
  rules: PN[];
  weights: number[];         // per-rule blending weights
  mass: Float32Array; momentum: Float32Array; prevCombined: Float32Array;
  sigAcc: SigAcc;
}

interface Metrics {
  SI: number; ESR: number; ED: number;
  Ep: number; Ek: number; Et: number;
  meanSpeed: number; energyRatio: number;
  complexity: number; fitness: number;
  sig: InvariantSig;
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
    alpha: 0.05 + Math.random() * 0.25,
    beta: 0.1 + Math.random() * 0.35,
    gamma: 0.3 + Math.random() * 0.5,
    theta: 2.0 + Math.random(),
    obs: Array.from({ length: NUM_OBS }, () => {
      const o = new Float32Array(N);
      for (let i = 0; i < N; i++) o[i] = base[i] + 0.1 * randn();
      return o;
    }),
    omega: new Float32Array(N),
    rules: [mkNode(), mkNode()],
    weights: [0.7 + Math.random() * 0.3, 0.5 + Math.random() * 0.5],
    mass, momentum: new Float32Array(N), prevCombined: new Float32Array(N),
    sigAcc: { meanAbs: 0, energyRatio: 0, spatialOrder: 0, stability: 0, count: 0 },
  };
}

function stepSubLat(sub: SubLat): [Metrics, Float32Array] {
  // ── Step each observer: locality + memory + multi-rule blend + causality clamp ──
  for (let k = 0; k < NUM_OBS; k++) {
    const obs = sub.obs[k];
    const next = new Float32Array(N);

    // Spatial Laplacian (nearest-neighbor coupling)
    const laplacian = new Float32Array(N);
    for (let i = 0; i < N; i++) {
      let lap = 0;
      for (const ni of NEIGHBORS[i]) lap += obs[ni] - obs[i];
      laplacian[i] = lap / Math.max(NEIGHBORS[i].length, 1);
    }

    for (let i = 0; i < N; i++) {
      // Memory-augmented input: x̃ = x + k·Ω
      const xMem = obs[i] + OMEGA_K * sub.omega[i];

      // Weighted multi-rule blend: φ(x̃) = Σ wᵢ·φᵢ(x̃) / Σ wᵢ
      let phi = 0, wSum = 0;
      for (let r = 0; r < sub.rules.length; r++) {
        const w = Math.max(0.01, sub.weights[r]);
        phi += w * evalNode(sub.rules[r], xMem);
        wSum += w;
      }
      phi /= wSum;

      // Proposed update with spatial coupling and noise
      const proposed = obs[i] + sub.alpha * phi + NEIGHBOR_K * laplacian[i] + sub.beta * randn();

      // Finite propagation: causal clamp δ ∈ [-c, +c]
      const delta = Math.max(-MAX_DELTA, Math.min(MAX_DELTA, proposed - obs[i]));
      next[i] = Math.max(-20, Math.min(20, obs[i] + delta));
    }
    for (let i = 0; i < N; i++) obs[i] = next[i];
  }

  // ── Update Ω memory field: Ω[i] = decay·Ω[i] + (1−decay)·x[i] ──
  for (let i = 0; i < N; i++) {
    const mean = sub.obs.reduce((s, o) => s + o[i], 0) / NUM_OBS;
    sub.omega[i] = OMEGA_DECAY * sub.omega[i] + (1 - OMEGA_DECAY) * mean;
  }

  // ── Observer entanglement (pull toward consensus) ──
  for (let i = 0; i < N; i++) {
    const mean = sub.obs.reduce((s, o) => s + o[i], 0) / NUM_OBS;
    for (let k = 0; k < NUM_OBS; k++) sub.obs[k][i] += sub.gamma * (mean - sub.obs[k][i]);
  }

  // ── Combined field ──
  const combined = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    combined[i] = sub.obs.reduce((s, o) => s + o[i], 0) / NUM_OBS;
    sub.momentum[i] = 0.97 * sub.momentum[i] + 0.03 * combined[i];
  }

  // ── Metrics ──
  let stable = 0, excited = 0, Ek = 0, Ep = 0, sumAbs = 0, temporalChange = 0, spatialCorr = 0;
  for (let i = 0; i < N; i++) {
    const v = combined[i], m = sub.momentum[i];
    if (Math.abs(v) < 5) stable++;
    if (Math.abs(v) > sub.theta) excited++;
    Ek += 0.5 * sub.mass[i] * m * m;
    Ep += 0.5 * sub.mass[i] * v * v;
    sumAbs += Math.abs(v);
    temporalChange += Math.abs(v - sub.prevCombined[i]);
  }
  // Spatial autocorrelation: Σ v[i]·v[j] for all neighbor pairs
  for (let i = 0; i < N; i++)
    for (const ni of NEIGHBORS[i]) spatialCorr += combined[i] * combined[ni];

  const meanAbs = sumAbs / N;
  let variance = 0;
  for (let i = 0; i < N; i++) { const d = Math.abs(combined[i]) - meanAbs; variance += d * d; }
  const spatialVariety = Math.min(1, Math.sqrt(variance / N) / 8);
  const temporalRate = Math.min(1, (temporalChange / N) / 4);

  let edgeCells = 0;
  for (let x = 0; x < S; x++) for (let y = 0; y < S; y++) for (let z = 0; z < S; z++) {
    const idx = x * S * S + y * S + z, v = combined[idx];
    if (x > 0 && Math.abs(v - combined[(x - 1) * S * S + y * S + z]) > 1.5) { edgeCells++; continue; }
    if (y > 0 && Math.abs(v - combined[x * S * S + (y - 1) * S + z]) > 1.5) { edgeCells++; continue; }
    if (z > 0 && Math.abs(v - combined[x * S * S + y * S + (z - 1)]) > 1.5) { edgeCells++; continue; }
  }

  const Et = Ek + Ep;
  const energyRatio = Et > 0 ? Ek / Et : 0;
  // Spatial order: normalized neighbor correlation → [0,1]
  const avgPairs = N * 4.67;
  const spatialOrder = Math.min(1, Math.max(0, spatialCorr / (avgPairs * (meanAbs * meanAbs + 0.1)) * 0.5 + 0.5));
  const stability = Math.exp(-temporalRate * 2);

  // ── Invariant signature ──
  const sig: InvariantSig = { meanAbs, energyRatio, spatialOrder, stability };

  // Update running signature accumulator (EMA)
  const acc = sub.sigAcc;
  acc.meanAbs = acc.meanAbs * 0.95 + meanAbs * 0.05;
  acc.energyRatio = acc.energyRatio * 0.95 + energyRatio * 0.05;
  acc.spatialOrder = acc.spatialOrder * 0.95 + spatialOrder * 0.05;
  acc.stability = acc.stability * 0.95 + stability * 0.05;
  acc.count++;

  // ── Fitness: stability_of_invariants + persistence + structured_complexity ──
  const structuredComplexity = spatialVariety * 0.35 + temporalRate * 0.25 + (edgeCells / N) * 0.25 + spatialOrder * 0.15;
  const invStability = stability * 0.5 + (1 - Math.abs(energyRatio - 0.5)) * 0.5;
  const persistence = Math.min(1, meanAbs / 5);
  const fitness = structuredComplexity * 0.40 + invStability * 0.35 + persistence * 0.25;

  sub.prevCombined.set(combined);
  let edSum = 0;
  for (let i = 0; i < N; i++) edSum += Math.abs(sub.obs[0][i] - sub.obs[NUM_OBS - 1][i]);

  return [
    { SI: (stable / N) * 100, ESR: (excited / N) * 100, ED: edSum / N,
      Ep, Ek, Et, meanSpeed: sub.momentum.reduce((s, v) => s + Math.abs(v), 0) / N,
      energyRatio, complexity: structuredComplexity, fitness, sig },
    combined,
  ];
}

function mutateSub(sub: SubLat): SubLat {
  const n = mkSubLat();
  n.alpha = Math.max(0.01, sub.alpha * (0.85 + Math.random() * 0.3));
  n.beta  = Math.max(0.01, sub.beta  * (0.85 + Math.random() * 0.3));
  n.gamma = Math.max(0.05, sub.gamma * (0.85 + Math.random() * 0.3));
  n.theta = sub.theta;
  n.rules = sub.rules.map(r => mutNode(r));
  n.weights = sub.weights.map(w => Math.max(0.01, w * (0.75 + Math.random() * 0.5)));
  // Occasionally add a new rule or drop to 2
  if (Math.random() < 0.25 && n.rules.length < 3) { n.rules.push(mkNode()); n.weights.push(0.4 + Math.random() * 0.4); }
  if (n.rules.length > 3) { n.rules = n.rules.slice(0, 3); n.weights = n.weights.slice(0, 3); }
  return n;
}

// ===================== LEGACY RULE LIBRARY =====================
interface LegacyRule {
  rule: PN; companions: PN[]; weights: number[];
  score: number; fitness: number; universe: number;
  sig: InvariantSig; isLaw: boolean; lawCount: number;
}

interface SavedSubLat {
  alpha: number; beta: number; gamma: number; theta: number;
  obs: number[][]; omega: number[]; rules: PN[]; weights: number[];
  mass: number[]; momentum: number[]; prevCombined: number[];
  sigAcc: SigAcc;
}

interface SavedSession {
  latticeSize?: number;
  universeRef: number;
  tickRef: number;
  genRef: number;
  running: boolean;
  rotY: number;
  pitch: number;
  pop: SavedSubLat[];
  fitnessScores: number[];
  combined: number[];
  legacy: LegacyRule[];
  laws: DiscoveredLaw[];
  history: number[];
  stats: VisStats;
  world?: SavedWorld;
  barrier?: SavedBarrier;
  weather?: SavedWeather;
  patterns?: SavedPatterns;
}

interface DiscoveredLaw {
  sig: InvariantSig;
  label: string;
  matchCount: number;
  firstUniverse: number;
  lastUniverse: number;
  confirmedRules: string[]; // descNode of rules that produce this invariant
}

function mergeLegacy(existing: LegacyRule[], incoming: LegacyRule[]): LegacyRule[] {
  const all = [...existing, ...incoming];
  all.sort((a, b) => b.fitness - a.fitness);
  const seen = new Set<string>(); const deduped: LegacyRule[] = [];
  for (const lr of all) { const key = descNode(lr.rule); if (!seen.has(key)) { seen.add(key); deduped.push(lr); } }
  return deduped.slice(0, MAX_LEGACY);
}

function detectAndUpdateLaws(laws: DiscoveredLaw[], incoming: LegacyRule, library: LegacyRule[], universeNum: number): [DiscoveredLaw[], boolean] {
  if (!incoming.sig || library.length === 0) return [laws, false];
  let matched = false;
  const updated = [...laws];

  for (const prev of library) {
    if (!prev.sig || prev.universe === universeNum) continue;
    const dist = sigDistance(incoming.sig, prev.sig);
    if (dist < SIG_THRESHOLD) {
      matched = true;
      const existingLaw = updated.find(l => sigDistance(l.sig, incoming.sig) < SIG_THRESHOLD);
      if (existingLaw) {
        existingLaw.matchCount++;
        existingLaw.lastUniverse = universeNum;
        const k = descNode(incoming.rule);
        if (!existingLaw.confirmedRules.includes(k)) existingLaw.confirmedRules.push(k);
      } else if (updated.length < MAX_LAWS) {
        updated.push({
          sig: incoming.sig,
          label: sigLabel(incoming.sig),
          matchCount: 1,
          firstUniverse: Math.min(prev.universe, universeNum),
          lastUniverse: universeNum,
          confirmedRules: [descNode(prev.rule), descNode(incoming.rule)].filter((v, i, a) => a.indexOf(v) === i),
        });
      }
    }
  }
  return [updated.slice(0, MAX_LAWS), matched];
}

function saveLegacy(l: LegacyRule[]) { try { localStorage.setItem(LS_KEY, JSON.stringify(l)); } catch {} }
function loadLegacy(): LegacyRule[] { try { const r = localStorage.getItem(LS_KEY); if (r) return JSON.parse(r); } catch {} return []; }
function saveLaws(l: DiscoveredLaw[]) { try { localStorage.setItem(LS_KEY + "_laws", JSON.stringify(l)); } catch {} }
function loadLaws(): DiscoveredLaw[] { try { const r = localStorage.getItem(LS_KEY + "_laws"); if (r) return JSON.parse(r); } catch {} return []; }
function saveSession(s: SavedSession) { try { localStorage.setItem(SESSION_KEY, JSON.stringify(s)); } catch {} }
function loadSession(): SavedSession | null { try { const r = localStorage.getItem(SESSION_KEY); if (r) return JSON.parse(r); } catch {} return null; }

// ===================== THREE.JS CONTEXT =====================
interface ThreeCtx {
  renderer: THREE.WebGLRenderer;
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  mesh: THREE.InstancedMesh;
  agentMesh: THREE.InstancedMesh;
  pivot: THREE.Group;
}

const _color = new THREE.Color();
const _mat = new THREE.Matrix4();
const _pos = new THREE.Vector3();
const _quat = new THREE.Quaternion();
const _scale = new THREE.Vector3();

function updateScene(ctx: ThreeCtx, state: Float32Array, rotY: number, world: World | null) {
  const { mesh, agentMesh, pivot, renderer, scene, camera } = ctx;
  for (let i = 0; i < N; i++) {
    const v = state[i];
    const abs = Math.abs(v);
    const intensity = Math.min(1, abs / 8);
    // Hide quiescent cells so the cube isn't a solid opaque block at large S.
    const s = intensity < 0.04 ? 0 : 0.18 + intensity * 0.72;
    const xi = Math.floor(i / (S * S));
    const yi = Math.floor((i % (S * S)) / S);
    const zi = i % S;
    _pos.set(xi - OFFSET, yi - OFFSET, zi - OFFSET);
    _scale.set(s, s, s);
    _mat.compose(_pos, _quat, _scale);
    mesh.setMatrixAt(i, _mat);
    // Unique per-cell hue from (x,y,z): each axis contributes via golden-ratio
    // jitter so neighbors differ visibly. Sign biases hue (warm vs cool),
    // magnitude controls saturation + lightness. Even "dead" cells stay
    // visually distinct instead of collapsing to one dark blob.
    const baseHue = ((xi * 0.27 + yi * 0.41 + zi * 0.17) % 1 + 1) % 1;
    const signBias = v > 0 ? 0.02 : 0.62;
    const hue = (baseHue * (1 - intensity * 0.7) + signBias * (intensity * 0.7)) % 1;
    const sat = 0.55 + intensity * 0.45;
    const light = 0.32 + intensity * 0.45;
    _color.setHSL(hue, sat, light);
    mesh.setColorAt(i, _color);
  }
  mesh.instanceMatrix.needsUpdate = true;
  if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;

  // Agent rendering: small spheres above lattice cells, colored by clade
  if (world) {
    const drawn = Math.min(world.agents.length, MAX_AGENTS);
    for (let i = 0; i < drawn; i++) {
      const a = world.agents[i];
      const [ax, ay, az] = agentUnidx(a.pos);
      // Slight per-agent offset within cell for visibility when stacked
      const ox = ((a.id * 0.137) % 1 - 0.5) * 0.35;
      const oy = ((a.id * 0.241) % 1 - 0.5) * 0.35;
      const oz = ((a.id * 0.353) % 1 - 0.5) * 0.35;
      _pos.set(ax - OFFSET + ox, ay - OFFSET + oy + 0.55, az - OFFSET + oz);
      const sz = 0.18 + Math.min(0.32, a.energy * 0.04);
      _scale.set(sz, sz, sz);
      _mat.compose(_pos, _quat, _scale);
      agentMesh.setMatrixAt(i, _mat);
      const col = world.cladeColors.get(a.cladeId) ?? [1, 1, 1];
      _color.setRGB(col[0], col[1], col[2]);
      agentMesh.setColorAt(i, _color);
    }
    // Hide unused instances
    _scale.set(0, 0, 0);
    _pos.set(0, 0, 0);
    _mat.compose(_pos, _quat, _scale);
    for (let i = drawn; i < MAX_AGENTS; i++) agentMesh.setMatrixAt(i, _mat);
    agentMesh.instanceMatrix.needsUpdate = true;
    if (agentMesh.instanceColor) agentMesh.instanceColor.needsUpdate = true;
  }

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
    const camDist = Math.max(11, S * 1.3);
    const camera = new THREE.PerspectiveCamera(52, W / H, 0.1, Math.max(100, S * 6));
    camera.position.set(camDist, camDist * 0.72, camDist);
    camera.lookAt(0, 0, 0);
    scene.add(new THREE.AmbientLight(0xffffff, 6));
    const sun = new THREE.DirectionalLight(0xfff8f0, 5); sun.position.set(8, 12, 6); scene.add(sun);
    const fill = new THREE.DirectionalLight(0x88bbff, 3); fill.position.set(-6, -4, -8); scene.add(fill);
    const back = new THREE.DirectionalLight(0xffffff, 2.5); back.position.set(0, -10, -10); scene.add(back);
    const rim = new THREE.DirectionalLight(0xff8855, 2); rim.position.set(0, -8, 0); scene.add(rim);
    const geo = new THREE.BoxGeometry(1, 1, 1);
    const mat = new THREE.MeshStandardMaterial({ roughness: 0.55, metalness: 0.1, vertexColors: true });
    const mesh = new THREE.InstancedMesh(geo, mat, N);
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    for (let i = 0; i < N; i++) {
      const xi = Math.floor(i / (S * S)), yi = Math.floor((i % (S * S)) / S), zi = i % S;
      _mat.identity(); _mat.setPosition(xi - OFFSET, yi - OFFSET, zi - OFFSET);
      mesh.setMatrixAt(i, _mat);
    }
    mesh.instanceMatrix.needsUpdate = true;
    // Agent layer: small spheres
    const agentGeo = new THREE.SphereGeometry(1, 12, 10);
    const agentMat = new THREE.MeshStandardMaterial({ roughness: 0.45, metalness: 0.15, vertexColors: true, emissive: 0x111111 });
    const agentMesh = new THREE.InstancedMesh(agentGeo, agentMat, MAX_AGENTS);
    agentMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    const pivot = new THREE.Group();
    pivot.add(mesh);
    pivot.add(agentMesh);
    scene.add(pivot);
    return { renderer, scene, camera, mesh, agentMesh, pivot };
  } catch { return null; }
}

// ===================== 2D ISOMETRIC FALLBACK =====================
function drawLattice2D(canvas: HTMLCanvasElement, state: Float32Array, world: World | null) {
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
  // Agents — overlay as colored dots on isometric projection
  if (world) {
    type AgentDraw = { px: number; py: number; depth: number; col: [number, number, number]; r: number };
    const agentDraws: AgentDraw[] = [];
    for (const a of world.agents) {
      const x = Math.floor(a.pos / (S * S));
      const y = Math.floor((a.pos % (S * S)) / S);
      const z = a.pos % S;
      const ox = ((a.id * 0.137) % 1 - 0.5) * TW * 0.4;
      const oy = ((a.id * 0.241) % 1 - 0.5) * TH * 0.4;
      const px = cx + (x - z) * TW + ox;
      const py = cy + (x + z) * TH * 0.5 - y * TH - TH * 0.7 + oy;
      const col = world.cladeColors.get(a.cladeId) ?? [1, 1, 1];
      const r = 3 + Math.min(5, a.energy * 0.6);
      agentDraws.push({ px, py, depth: x + z - y, col, r });
    }
    agentDraws.sort((a, b) => a.depth - b.depth);
    for (const d of agentDraws) {
      ctx.beginPath();
      ctx.arc(d.px, d.py, d.r, 0, Math.PI * 2);
      ctx.fillStyle = `rgb(${Math.floor(d.col[0] * 255)},${Math.floor(d.col[1] * 255)},${Math.floor(d.col[2] * 255)})`;
      ctx.fill();
      ctx.strokeStyle = "rgba(0,0,0,0.5)"; ctx.lineWidth = 0.5; ctx.stroke();
    }
  }
}

function serializeSubLat(sub: SubLat): SavedSubLat {
  return {
    alpha: sub.alpha, beta: sub.beta, gamma: sub.gamma, theta: sub.theta,
    obs: sub.obs.map(o => Array.from(o)),
    omega: Array.from(sub.omega),
    rules: sub.rules,
    weights: [...sub.weights],
    mass: Array.from(sub.mass),
    momentum: Array.from(sub.momentum),
    prevCombined: Array.from(sub.prevCombined),
    sigAcc: { ...sub.sigAcc },
  };
}

function reviveSubLat(saved: SavedSubLat): SubLat {
  return {
    alpha: saved.alpha, beta: saved.beta, gamma: saved.gamma, theta: saved.theta,
    obs: saved.obs.map(o => Float32Array.from(o)),
    omega: Float32Array.from(saved.omega),
    rules: saved.rules,
    weights: saved.weights,
    mass: Float32Array.from(saved.mass),
    momentum: Float32Array.from(saved.momentum),
    prevCombined: Float32Array.from(saved.prevCombined),
    sigAcc: saved.sigAcc,
  };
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
  meanSpeed: number; energyRatio: number; complexity: number; fitness: number;
  phiFormula: string; legacyCount: number; legacySeeded: boolean;
  lawCount: number; sig: InvariantSig;
  revivals?: number;
  // Agent ecology
  pop?: number; speciesAlive?: number; cladesAlive?: number;
  avgEnergy?: number; avgPathogen?: number; avgImmunity?: number;
  avgPredBias?: number; avgBuild?: number; avgAltruism?: number;
  groupRatio?: number; armsRace?: boolean; seasonFactor?: number;
  worldTick?: number;
  events?: { t: number; type: string; description: string }[];
  // Sign-crossing barrier
  barrierAMean?: number; barrierBMean?: number; barrierCross?: number; barrierFlips?: number;
  // Weather + patterns
  weatherActive?: number; weatherKinds?: string[];
  stableCells?: number; oldestAge?: number; longestStreak?: number;
  newBursts?: number; noveltyDrought?: number;
}

function Pill({ label, value, color = "text-gray-100" }: { label: string; value: string; color?: string }) {
  return (
    <div className="flex flex-col items-center bg-gray-900/80 border border-gray-800 rounded-lg px-3 py-2 min-w-0">
      <span className={`text-sm font-mono font-semibold ${color} truncate w-full text-center`}>{value}</span>
      <span className="text-[10px] text-gray-500 mt-0.5 text-center leading-tight">{label}</span>
    </div>
  );
}

function SigBar({ label, value, color }: { label: string; value: number; color: string }) {
  return (
    <div className="flex items-center gap-2">
      <span className="text-[10px] text-gray-500 w-24 shrink-0">{label}</span>
      <div className="flex-1 h-1.5 bg-gray-800 rounded-full overflow-hidden">
        <div className={`h-full rounded-full ${color}`} style={{ width: `${Math.min(100, value * 100).toFixed(0)}%` }} />
      </div>
      <span className="text-[10px] font-mono text-gray-400 w-8 text-right">{(value * 100).toFixed(0)}%</span>
    </div>
  );
}

// ===================== MAIN COMPONENT =====================
export default function UniverseSimulation() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const threeRef = useRef<ThreeCtx | null>(null);
  const rotYRef = useRef(0);
  const dragRef = useRef<{ active: boolean; lastX: number; lastY: number }>({ active: false, lastX: 0, lastY: 0 });
  const pitchRef = useRef(0.28);

  const runningRef = useRef(true);
  const tickRef = useRef(0);
  const genRef = useRef(0);
  const universeRef = useRef(0);
  const frameRef = useRef(0);
  const popRef = useRef<SubLat[]>([]);
  const fitnessScoresRef = useRef<number[]>([]);
  const combinedRef = useRef<Float32Array>(new Float32Array(N));
  const legacyRef = useRef<LegacyRule[]>([]);
  const discoveredLawsRef = useRef<DiscoveredLaw[]>([]);
  const bestFitnessRef = useRef(0);
  const bestRuleRef = useRef<PN>(mkNode());
  const bestWeightsRef = useRef<number[]>([1]);
  const bestSigRef = useRef<InvariantSig>({ meanAbs: 0, energyRatio: 0.5, spatialOrder: 0.5, stability: 0.5 });
  const lowEnergyRef = useRef(0);
  const revivalsRef = useRef(0);
  const worldRef = useRef<World | null>(null);
  const latticeAbsRef = useRef<Float32Array>(new Float32Array(N));
  const barrierRef = useRef<BarrierField | null>(null);
  const barrierCanvasRef = useRef<HTMLCanvasElement>(null);
  const weatherRef = useRef<WeatherSystem | null>(null);
  const patternsRef = useRef<PatternDetector | null>(null);

  const [running, setRunning] = useState(true);
  const [showIntro, setShowIntro] = useState(() => {
    try { return localStorage.getItem("yunabi_seen_intro_v1") !== "1"; } catch { return true; }
  });
  const [copied, setCopied] = useState(false);
  const [showLibrary, setShowLibrary] = useState(false);
  const [showPresets, setShowPresets] = useState(false);
  const [showLaws, setShowLaws] = useState(false);
  const [sessionLoaded, setSessionLoaded] = useState(false);
  const [librarySnapshot, setLibrarySnapshot] = useState<LegacyRule[]>([]);
  const [lawsSnapshot, setLawsSnapshot] = useState<DiscoveredLaw[]>([]);
  const [universeHistory, setUniverseHistory] = useState<number[]>([]);
  const [stats, setStats] = useState<VisStats>({
    universe: 1, generation: 0, SI: 100, ESR: 0, ED: 0, Ep: 0, Ek: 0, Et: 0,
    meanSpeed: 0, energyRatio: 0, complexity: 0, fitness: 0,
    phiFormula: "initializing…", legacyCount: 0, legacySeeded: false,
    lawCount: 0, sig: { meanAbs: 0, energyRatio: 0.5, spatialOrder: 0.5, stability: 0.5 },
    revivals: 0,
  });

  useEffect(() => {
    const rawSaved = loadSession();
    // If the lattice size changed (e.g. user bumped S), the saved arrays are
    // a different shape and would crash restore. Discard mismatched saves.
    const savedSession = (rawSaved && (rawSaved.latticeSize ?? 6) === S && rawSaved.combined?.length === N)
      ? rawSaved
      : null;
    if (rawSaved && !savedSession) {
      try { localStorage.removeItem(SESSION_KEY); } catch {}
    }
    if (savedSession) {
      universeRef.current = savedSession.universeRef;
      tickRef.current = savedSession.tickRef;
      genRef.current = savedSession.genRef;
      rotYRef.current = savedSession.rotY;
      pitchRef.current = savedSession.pitch;
      runningRef.current = savedSession.running;
      setRunning(savedSession.running);
      popRef.current = savedSession.pop.map(reviveSubLat);
      fitnessScoresRef.current = savedSession.fitnessScores;
      combinedRef.current = Float32Array.from(savedSession.combined);
      legacyRef.current = savedSession.legacy;
      discoveredLawsRef.current = savedSession.laws;
      setLibrarySnapshot(savedSession.legacy);
      setLawsSnapshot(savedSession.laws);
      setUniverseHistory(savedSession.history);
      bestFitnessRef.current = savedSession.stats.fitness;
      bestSigRef.current = savedSession.stats.sig;
      revivalsRef.current = savedSession.stats.revivals ?? 0;
      worldRef.current = savedSession.world ? reviveWorld(savedSession.world) : createWorld();
      barrierRef.current = savedSession.barrier ? reviveBarrier(savedSession.barrier) : createBarrier();
      weatherRef.current = savedSession.weather ? reviveWeather(savedSession.weather) : createWeather();
      patternsRef.current = savedSession.patterns ? revivePatterns(savedSession.patterns) : createPatterns(N);
      setStats(savedSession.stats);
    } else {
      const savedLib = loadLegacy();
      if (savedLib.length > 0) { legacyRef.current = savedLib; setLibrarySnapshot(savedLib); }
      const savedLaws = loadLaws();
      if (savedLaws.length > 0) { discoveredLawsRef.current = savedLaws; setLawsSnapshot(savedLaws); }
      const newPop: SubLat[] = [];
      while (newPop.length < POP_SIZE) newPop.push(mkSubLat());
      popRef.current = newPop;
      fitnessScoresRef.current = new Array(POP_SIZE).fill(0);
      combinedRef.current = new Float32Array(N);
      universeRef.current = 1;
      tickRef.current = 0;
      genRef.current = 0;
      worldRef.current = createWorld();
      barrierRef.current = createBarrier();
      weatherRef.current = createWeather();
      patternsRef.current = createPatterns(N);
      setStats(s => ({
        ...s,
        universe: 1,
        generation: 0,
        legacyCount: legacyRef.current.length,
        legacySeeded: false,
        lawCount: discoveredLawsRef.current.filter(l => l.matchCount >= LAW_MATCHES).length,
      }));
    }
    setSessionLoaded(true);
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = buildThreeCtx(canvas);
    threeRef.current = ctx;
    return () => { if (ctx) ctx.renderer.dispose(); };
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const onDown = (e: MouseEvent) => { dragRef.current = { active: true, lastX: e.clientX, lastY: e.clientY }; };
    const onMove = (e: MouseEvent) => {
      if (!dragRef.current.active) return;
      const dx = e.clientX - dragRef.current.lastX, dy = e.clientY - dragRef.current.lastY;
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
        let bestF = -1, bestMetrics: Metrics | null = null, bestFormula = "";

        for (let i = 0; i < popRef.current.length; i++) {
          const sub = popRef.current[i];
          const [metrics, combined] = stepSubLat(sub);
          fitnessScoresRef.current[i] = (fitnessScoresRef.current[i] ?? 0) * 0.9 + metrics.fitness * 0.1;
          if (metrics.fitness > bestF) {
            bestF = metrics.fitness; bestMetrics = metrics; combinedRef.current = combined;
            bestFormula = sub.rules.length > 1
              ? sub.rules.map((r, j) => `${sub.weights[j].toFixed(1)}·${descNode(r)}`).join(" + ")
              : descNode(sub.rules[0]);
          }
          if (metrics.fitness > bestFitnessRef.current) {
            bestFitnessRef.current = metrics.fitness;
            bestRuleRef.current = sub.rules[0];
            bestWeightsRef.current = [...sub.weights];
            bestSigRef.current = { ...sub.sigAcc };
          }
        }

        // ── Extinction guard: if best field is collapsing toward zero, inject energy ──
        const bestMeanAbs = bestMetrics ? bestMetrics.sig.meanAbs : 0;
        if (bestMeanAbs < 0.4) {
          lowEnergyRef.current++;
        } else {
          lowEnergyRef.current = 0;
        }
        if (lowEnergyRef.current >= 60) {
          // Revive every sublattice: re-energize observers, kick momentum, soften memory
          for (const sub of popRef.current) {
            for (let k = 0; k < sub.obs.length; k++) {
              const o = sub.obs[k];
              for (let i = 0; i < N; i++) o[i] += randn() * 1.2;
            }
            for (let i = 0; i < N; i++) {
              sub.omega[i] *= 0.5;
              sub.momentum[i] += randn() * 0.3;
            }
          }
          // Replace the worst-performing sublattice with a fresh one for genetic diversity
          let worstIdx = 0, worstScore = Infinity;
          for (let i = 0; i < popRef.current.length; i++) {
            const s = fitnessScoresRef.current[i] ?? 0;
            if (s < worstScore) { worstScore = s; worstIdx = i; }
          }
          popRef.current[worstIdx] = mkSubLat();
          fitnessScoresRef.current[worstIdx] = 0;
          revivalsRef.current++;
          lowEnergyRef.current = 0;
        }

        // ── Tick agent ecology (Stages 1–16): feed it lattice energy as resource ──
        if (worldRef.current) {
          const lat = latticeAbsRef.current;
          const cf = combinedRef.current;
          for (let i = 0; i < N; i++) lat[i] = Math.abs(cf[i]);
          tickWorld(worldRef.current, lat);
        }

        // ── Weather: transient Gaussian Ψ perturbations ──
        if (weatherRef.current) {
          const wResult = tickWeather(weatherRef.current, combinedRef.current, S, tickRef.current);
          if (wResult.spawned && worldRef.current) {
            const w = worldRef.current;
            w.events.push({ t: w.tick, type: `weather:${wResult.spawned.kind}`, description: wResult.spawned.description });
            if (w.events.length > 60) w.events.shift();
          }
        }

        // ── Pattern detection: voxel age tracking → NEW + IRREDUCIBLE events ──
        if (patternsRef.current) {
          const pEvents = detectPatterns(patternsRef.current, combinedRef.current, tickRef.current);
          if (pEvents.length > 0 && worldRef.current) {
            const w = worldRef.current;
            for (const ev of pEvents) {
              w.events.push({
                t: w.tick,
                type: ev.kind === "NEW" ? "new-cluster" : "irreducible",
                description: ev.description,
              });
            }
            while (w.events.length > 60) w.events.shift();
          }
        }

        // ── Sign-crossing barrier: bidirectional coupling with main Ψ ──
        if (barrierRef.current) {
          const cf = combinedRef.current;
          // Compute main mean for cross modulation
          let mSum = 0;
          for (let i = 0; i < N; i++) mSum += cf[i];
          const mainMean = mSum / N;
          const flipped = tickBarrier(barrierRef.current, mainMean);

          // Inject barrier signal as weak additive bias into the main combined field
          const sig = barrierSignal(barrierRef.current, S);
          const COUPLING = 0.04;
          for (let i = 0; i < N; i++) {
            cf[i] = Math.max(-1, Math.min(1, cf[i] + COUPLING * sig[i]));
          }

          // Polarity-flip events surface in the evolutionary log
          if (flipped && worldRef.current) {
            const w = worldRef.current;
            const desc = barrierRef.current.aHistory[barrierRef.current.aHistory.length - 1] >= 0
              ? "Barrier polarity → A(+) dominant"
              : "Barrier polarity → B(−) dominant";
            w.events.push({ t: w.tick, type: "polarity-flip", description: desc });
            if (w.events.length > 60) w.events.shift();
          }
        }

        if (!dragRef.current.active) rotYRef.current += 0.005;

        const ctx = threeRef.current;
        if (ctx) {
          ctx.pivot.rotation.x = pitchRef.current;
          updateScene(ctx, combinedRef.current, rotYRef.current, worldRef.current);
        } else if (canvasRef.current) {
          drawLattice2D(canvasRef.current, combinedRef.current, worldRef.current);
        }

        // Evolve population every generation
        if (tickRef.current % TICKS_PER_GEN === 0) {
          const scored = popRef.current.map((sub, i) => [sub, fitnessScoresRef.current[i]] as [SubLat, number]);
          scored.sort((a, b) => b[1] - a[1]);
          const survivors = scored.slice(0, 2).map(s => s[0]);
          const newPop = [...survivors, ...survivors.map(mutateSub)];
          popRef.current = newPop; fitnessScoresRef.current = new Array(newPop.length).fill(0); genRef.current++;
        }

        if (tickRef.current % 5 === 0 && bestMetrics) {
          const m = bestMetrics;
          const confirmedLaws = discoveredLawsRef.current.filter(l => l.matchCount >= LAW_MATCHES).length;
          setStats(s => ({
            ...s, universe: universeRef.current, generation: genRef.current,
            SI: m.SI, ESR: m.ESR, ED: m.ED, Ep: m.Ep, Ek: m.Ek, Et: m.Et,
            meanSpeed: m.meanSpeed, energyRatio: m.energyRatio,
            complexity: m.complexity, fitness: m.fitness,
            phiFormula: bestFormula,
            legacyCount: legacyRef.current.length,
            lawCount: confirmedLaws, sig: m.sig,
            revivals: revivalsRef.current,
            ...(worldRef.current ? worldStats(worldRef.current) : {}),
            ...((): Partial<VisStats> => {
              const br = barrierRef.current;
              if (!br) return {};
              const bs = barrierStats(br);
              return {
                barrierAMean: bs.aMean,
                barrierBMean: bs.bMean,
                barrierCross: br.cross,
                barrierFlips: br.flipCount,
              };
            })(),
            ...((): Partial<VisStats> => {
              const ws = weatherRef.current;
              if (!ws) return {};
              const wstats = weatherStats(ws);
              return { weatherActive: wstats.activeCount, weatherKinds: wstats.activeKinds };
            })(),
            ...((): Partial<VisStats> => {
              const pd = patternsRef.current;
              if (!pd) return {};
              return {
                stableCells: aliveStableCount(pd),
                oldestAge: pd.irreducibleAge,
                longestStreak: pd.longestStreak,
                newBursts: pd.newBurstCount,
                noveltyDrought: noveltyDrought(pd, tickRef.current),
              };
            })(),
          }));
        }
        if (sessionLoaded && tickRef.current % 10 === 0) {
          const confirmedLaws = discoveredLawsRef.current.filter(l => l.matchCount >= LAW_MATCHES).length;
          saveSession({
            latticeSize: S,
            universeRef: universeRef.current,
            tickRef: tickRef.current,
            genRef: genRef.current,
            running: runningRef.current,
            rotY: rotYRef.current,
            pitch: pitchRef.current,
            pop: popRef.current.map(serializeSubLat),
            fitnessScores: [...fitnessScoresRef.current],
            combined: Array.from(combinedRef.current),
            legacy: [...legacyRef.current],
            laws: [...discoveredLawsRef.current],
            history: [...universeHistory],
            stats: {
              ...stats,
              fitness: bestFitnessRef.current,
              legacyCount: legacyRef.current.length,
              lawCount: confirmedLaws,
              legacySeeded: false,
              sig: bestSigRef.current,
              revivals: revivalsRef.current,
            },
            world: worldRef.current ? serializeWorld(worldRef.current) : undefined,
            barrier: barrierRef.current ? serializeBarrier(barrierRef.current) : undefined,
            weather: weatherRef.current ? serializeWeather(weatherRef.current) : undefined,
            patterns: patternsRef.current ? serializePatterns(patternsRef.current) : undefined,
          });
        }
      } else {
        if (!dragRef.current.active) rotYRef.current += 0.002;
        const ctx = threeRef.current;
        if (ctx) { ctx.pivot.rotation.y = rotYRef.current; ctx.pivot.rotation.x = pitchRef.current; ctx.renderer.render(ctx.scene, ctx.camera); }
      }
      frameRef.current = requestAnimationFrame(loop);
    };
    frameRef.current = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(frameRef.current);
  }, []);

  // Render the barrier XZ slice into its small overlay canvas
  useEffect(() => {
    let raf = 0;
    const draw = () => {
      const cv = barrierCanvasRef.current;
      const br = barrierRef.current;
      if (cv && br) {
        const cctx = cv.getContext("2d");
        if (cctx) {
          const slice = barrierXZSlice(br); // BS x BS, [-1, +1]
          const W = cv.width, H = cv.height;
          const cellW = W / BS, cellH = H / BS;
          cctx.fillStyle = "#02020f";
          cctx.fillRect(0, 0, W, H);
          for (let x = 0; x < BS; x++) {
            for (let z = 0; z < BS; z++) {
              const v = slice[x * BS + z];
              const intensity = Math.min(1, Math.abs(v));
              const bright = Math.floor(60 + intensity * 195);
              cctx.fillStyle = v >= 0
                ? `rgb(${Math.floor(bright * 0.25)}, ${Math.floor(bright * 0.55)}, ${bright})`
                : `rgb(${bright}, ${Math.floor(bright * 0.3)}, ${Math.floor(bright * 0.35)})`;
              cctx.fillRect(z * cellW, x * cellH, Math.ceil(cellW), Math.ceil(cellH));
            }
          }
          // Yellow dashed barrier band lines
          cctx.strokeStyle = "rgba(250, 204, 21, 0.85)";
          cctx.lineWidth = 1;
          cctx.setLineDash([3, 2]);
          const yTop = BARRIER_A_END * cellH;
          const yBot = BARRIER_B_START * cellH;
          cctx.beginPath();
          cctx.moveTo(0, yTop); cctx.lineTo(W, yTop);
          cctx.moveTo(0, yBot); cctx.lineTo(W, yBot);
          cctx.stroke();
          cctx.setLineDash([]);
        }
      }
      raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, []);

  const togglePause = useCallback(() => { runningRef.current = !runningRef.current; setRunning(r => !r); }, []);
  useEffect(() => {
    const h = (e: KeyboardEvent) => { if (e.key === " ") togglePause(); };
    window.addEventListener("keydown", h); return () => window.removeEventListener("keydown", h);
  }, [togglePause]);

  const injectPreset = useCallback((node: PN) => {
    const sub = mkSubLat(); sub.rules = [node, mkNode()]; sub.weights = [0.8, 0.4];
    if (popRef.current.length > 0) { popRef.current[0] = sub; fitnessScoresRef.current[0] = 0; }
    setShowPresets(false);
  }, []);

  const clearLibrary = useCallback(() => {
    legacyRef.current = []; discoveredLawsRef.current = [];
    saveLegacy([]); saveLaws([]);
    setLibrarySnapshot([]); setLawsSnapshot([]); setUniverseHistory([]);
    setStats(s => ({ ...s, legacyCount: 0, legacySeeded: false, lawCount: 0 }));
  }, []);

  const fitnessColor = stats.fitness > 0.65 ? "text-emerald-400" : stats.fitness > 0.4 ? "text-lime-400" : "text-gray-400";
  const complexityColor = stats.complexity > 0.6 ? "text-violet-400" : stats.complexity > 0.3 ? "text-purple-400" : "text-gray-500";
  const lawsColor = stats.lawCount > 0 ? "text-amber-400" : "text-gray-500";
  const confirmedLaws = lawsSnapshot.filter(l => l.matchCount >= LAW_MATCHES);

  return (
    <div className="flex flex-col items-center justify-start min-h-screen bg-gray-950 text-white select-none p-4 pb-8">
      <div className="w-full max-w-2xl">
        <div className="mb-3 text-center">
          <h1 className="text-xl font-bold tracking-wide text-gray-100">Yunabi Discovery Engine</h1>
          <p className="text-xs text-gray-400 mt-0.5">A tiny universe that <span className="text-emerald-300">evolves its own physics</span>, <span className="text-sky-300">grows life inside itself</span>, and <span className="text-amber-300">never resets</span>.</p>
        </div>

        {showIntro && (
          <div className="mb-3 p-3 bg-gradient-to-br from-violet-950/60 to-emerald-950/40 border border-violet-800/60 rounded-lg text-xs text-gray-300 leading-relaxed relative">
            <button
              onClick={() => { setShowIntro(false); try { localStorage.setItem("yunabi_seen_intro_v1", "1"); } catch {} }}
              className="absolute top-1.5 right-2 text-gray-500 hover:text-gray-200 text-base leading-none"
              aria-label="Dismiss"
            >×</button>
            <div className="font-semibold text-violet-200 mb-1">What am I looking at?</div>
            A {S}×{S}×{S} cube of cells running a self-discovered physics formula (the <span className="font-mono text-purple-300">φ(x)</span> below the canvas).
            The colored dots are autonomous agents with 13-gene genomes — they live, mutate, speciate, and feed on the field.
            Weather, plagues, and a parallel "barrier" universe perturb everything. Nothing here was scripted; it's all emergent. Just watch — or scroll down to see what it's discovered.
          </div>
        )}

        {/* Canvas */}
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
                ⚡ {stats.legacyCount} rule{stats.legacyCount !== 1 ? "s" : ""} seeded from library
              </div>
            )}
            {stats.lawCount > 0 && (
              <div className="bg-emerald-950/80 border border-emerald-700/60 rounded-lg px-3 py-1 text-[10px] font-mono text-emerald-300">
                ⚖ {stats.lawCount} confirmed law{stats.lawCount !== 1 ? "s" : ""} discovered
              </div>
            )}
          </div>

          <div className="absolute top-3 right-3 bg-black/50 border border-gray-800 rounded-lg px-2 py-1 text-[9px] text-gray-600 font-mono">
            drag to rotate
          </div>

          <div className="absolute bottom-3 left-0 right-0 flex justify-center items-center gap-2 px-4">
            <div className="bg-black/65 border border-purple-900/60 rounded-lg px-3 py-1 text-xs font-mono text-purple-300 max-w-full truncate flex-shrink min-w-0">
              φ(x) = {stats.phiFormula}
            </div>
            <button
              onClick={() => {
                const summary =
                  `Yunabi Universe #${stats.universe} · Gen ${stats.generation} · Tick ${tickRef.current}\n` +
                  `φ(x) = ${stats.phiFormula}\n` +
                  `Fitness ${(stats.fitness*100).toFixed(1)}%  ·  Complexity ${(stats.complexity*100).toFixed(1)}%  ·  Stability ${(stats.sig.stability*100).toFixed(1)}%\n` +
                  `Population ${stats.pop ?? 0}  ·  Species ${stats.speciesAlive ?? 0}  ·  Clades ${stats.cladesAlive ?? 0}  ·  Confirmed laws ${stats.lawCount}\n` +
                  `Stable cells ${stats.stableCells ?? 0}  ·  Oldest age ${stats.oldestAge ?? 0}\n` +
                  `→ yunabi.app`;
                try {
                  navigator.clipboard.writeText(summary);
                  setCopied(true);
                  setTimeout(() => setCopied(false), 1800);
                } catch {}
              }}
              className="bg-black/65 border border-purple-900/60 hover:border-purple-600 rounded-lg px-2 py-1 text-xs text-purple-300 hover:text-purple-100 font-mono whitespace-nowrap shrink-0 transition-all"
              title="Copy this universe's signature to clipboard"
            >
              {copied ? "✓ Copied" : "📋 Share"}
            </button>
          </div>
        </div>

        {/* Stats pills */}
        <div className="mt-3 grid grid-cols-3 sm:grid-cols-6 gap-2">
          <Pill label="Fitness"     value={`${(stats.fitness * 100).toFixed(1)}%`}    color={fitnessColor} />
          <Pill label="Complexity"  value={`${(stats.complexity * 100).toFixed(1)}%`}  color={complexityColor} />
          <Pill label="Stability"   value={`${(stats.sig.stability * 100).toFixed(1)}%`} color="text-cyan-400" />
          <Pill label="Spatial Ord" value={`${(stats.sig.spatialOrder * 100).toFixed(1)}%`} color="text-blue-400" />
          <Pill label="Ep (pot.)"   value={stats.Ep.toFixed(1)}                        color="text-indigo-400" />
          <Pill label="Laws ⚖"      value={String(stats.lawCount)}                     color={lawsColor} />
          <Pill label="Revivals ✺"  value={String(stats.revivals ?? 0)}                color={(stats.revivals ?? 0) > 0 ? "text-rose-400" : "text-gray-500"} />
        </div>

        {/* Agent ecology stats */}
        <div className="mt-3 grid grid-cols-3 sm:grid-cols-6 gap-2">
          <Pill label="Population 🧬" value={String(stats.pop ?? 0)}                                              color={(stats.pop ?? 0) > 0 ? "text-emerald-300" : "text-gray-500"} />
          <Pill label="Species 🌿"     value={String(stats.speciesAlive ?? 0)}                                     color={(stats.speciesAlive ?? 0) > 0 ? "text-teal-300" : "text-gray-500"} />
          <Pill label="Clades 🧭"      value={String(stats.cladesAlive ?? 0)}                                      color="text-sky-300" />
          <Pill label="Avg Energy"     value={(stats.avgEnergy ?? 0).toFixed(1)}                                   color="text-yellow-300" />
          <Pill label="Pathogen ☣"     value={(stats.avgPathogen ?? 0).toFixed(2)}                                 color={(stats.avgPathogen ?? 0) > 0.4 ? "text-fuchsia-400" : "text-gray-400"} />
          <Pill label="Season ☀❄"      value={`${((stats.seasonFactor ?? 1) * 100).toFixed(0)}%`}                  color={(stats.seasonFactor ?? 1) > 1 ? "text-amber-300" : "text-blue-300"} />
        </div>

        <div className="mt-2 grid grid-cols-2 sm:grid-cols-4 gap-2">
          <Pill label="Immunity"  value={`${((stats.avgImmunity ?? 0) * 100).toFixed(0)}%`}  color="text-violet-300" />
          <Pill label="Predators" value={`${((stats.avgPredBias ?? 0) * 100).toFixed(0)}%`}  color="text-red-300" />
          <Pill label="Builders"  value={`${((stats.avgBuild ?? 0) * 100).toFixed(0)}%`}     color="text-amber-300" />
          <Pill label={stats.armsRace ? "Red Queen 🔥" : "Group Sel."} value={`${((stats.groupRatio ?? 0) * 100).toFixed(0)}%`} color={stats.armsRace ? "text-rose-400" : "text-cyan-300"} />
        </div>

        {/* Weather + pattern stability */}
        <div className="mt-2 grid grid-cols-2 sm:grid-cols-5 gap-2">
          <Pill
            label={(stats.weatherKinds && stats.weatherKinds.length > 0) ? `Weather · ${stats.weatherKinds.join(", ")}` : "Weather"}
            value={String(stats.weatherActive ?? 0)}
            color={(stats.weatherActive ?? 0) > 0 ? "text-sky-300" : "text-gray-500"}
          />
          <Pill label="Stable cells"   value={String(stats.stableCells ?? 0)}   color={(stats.stableCells ?? 0) > 0 ? "text-emerald-300" : "text-gray-500"} />
          <Pill label="Oldest age"     value={String(stats.oldestAge ?? 0)}     color="text-yellow-300" />
          <Pill label="Longest streak" value={String(stats.longestStreak ?? 0)} color="text-amber-300" />
          <Pill label="NEW bursts"     value={String(stats.newBursts ?? 0)}     color="text-teal-300" />
        </div>

        {/* Sign-crossing barrier */}
        <div className="mt-3 p-3 bg-gray-900/60 border border-gray-800 rounded-lg flex flex-col sm:flex-row items-center gap-3">
          <div className="flex flex-col items-center">
            <div className="text-[10px] text-gray-500 uppercase tracking-wider mb-1">Sign-Crossing Barrier · XZ slice</div>
            <canvas
              ref={barrierCanvasRef}
              width={140} height={140}
              className="rounded border border-gray-800"
            />
            <div className="flex gap-3 text-[9px] font-mono mt-1">
              <span className="text-cyan-400">A(+)</span>
              <span className="text-yellow-400">barrier</span>
              <span className="text-rose-400">B(−)</span>
            </div>
          </div>
          <div className="grid grid-cols-2 gap-2 flex-1 w-full">
            <Pill label="A mean"      value={(stats.barrierAMean ?? 0).toFixed(3)}                          color={(stats.barrierAMean ?? 0) >= 0 ? "text-cyan-300" : "text-rose-300"} />
            <Pill label="B mean"      value={(stats.barrierBMean ?? 0).toFixed(3)}                          color={(stats.barrierBMean ?? 0) >= 0 ? "text-cyan-300" : "text-rose-300"} />
            <Pill label="Cross"       value={(stats.barrierCross ?? 0).toFixed(3)}                          color="text-yellow-300" />
            <Pill label="Polarity ⇋"  value={String(stats.barrierFlips ?? 0)}                                color="text-fuchsia-300" />
          </div>
        </div>

        {/* Event log */}
        {(stats.events?.length ?? 0) > 0 && (
          <div className="mt-3 p-2 bg-gray-900/60 border border-gray-800 rounded-lg max-h-24 overflow-y-auto">
            <div className="text-[10px] text-gray-500 uppercase tracking-wider mb-1">Evolutionary Events</div>
            <div className="space-y-0.5">
              {(stats.events ?? []).slice().reverse().map((e, i) => (
                <div key={i} className="text-[10px] font-mono text-gray-300 flex gap-2">
                  <span className="text-gray-600">t{e.t}</span>
                  <span className={
                    e.type === "speciation" ? "text-emerald-400" :
                    e.type === "extinction" ? "text-rose-400" :
                    e.type === "panspermia" ? "text-cyan-400" :
                    e.type === "plague" ? "text-fuchsia-400" :
                    e.type === "heatwave" ? "text-orange-400" :
                    e.type === "ice-age" ? "text-blue-400" :
                    e.type === "fertility-bloom" ? "text-lime-400" :
                    e.type === "polarity-flip" ? "text-fuchsia-400" :
                    e.type === "new-cluster" ? "text-emerald-300" :
                    e.type === "irreducible" ? "text-yellow-300" :
                    e.type.startsWith("weather:") ? "text-sky-300" :
                    "text-amber-400"
                  }>{e.type}</span>
                  <span className="text-gray-400 truncate">{e.description}</span>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Controls */}
        <div className="mt-3 flex flex-wrap gap-2 justify-center">
          <button onClick={togglePause} className="px-4 py-2 rounded text-sm font-medium bg-gray-700 hover:bg-gray-600 border border-gray-600 transition-all">
            {running ? "⏸ Pause" : "▶ Resume"}<span className="text-xs text-gray-400 ml-1">[Space]</span>
          </button>
          <button onClick={() => { setShowPresets(p => !p); setShowLibrary(false); setShowLaws(false); }} className={`px-4 py-2 rounded text-sm font-medium border transition-all ${showPresets ? "bg-violet-800 border-violet-600 text-violet-100" : "bg-gray-800 hover:bg-gray-700 border-gray-600"}`}>
            ⚗ Inject Rule
          </button>
          <button onClick={() => { setShowLibrary(l => !l); setShowPresets(false); setShowLaws(false); }} className={`px-4 py-2 rounded text-sm font-medium border transition-all ${showLibrary ? "bg-blue-900 border-blue-600 text-blue-100" : "bg-gray-800 hover:bg-gray-700 border-gray-600"}`}>
            📚 Library {librarySnapshot.length > 0 ? `(${librarySnapshot.length})` : ""}
          </button>
          <button onClick={() => { setShowLaws(l => !l); setShowPresets(false); setShowLibrary(false); }} className={`px-4 py-2 rounded text-sm font-medium border transition-all ${showLaws ? "bg-emerald-900 border-emerald-600 text-emerald-100" : "bg-gray-800 hover:bg-gray-700 border-gray-600"}`}>
            ⚖ Laws {confirmedLaws.length > 0 ? `(${confirmedLaws.length})` : ""}
          </button>
        </div>

        {/* Preset panel */}
        {showPresets && (
          <div className="mt-3 bg-gray-900 border border-violet-900/50 rounded-xl p-3">
            <p className="text-xs text-gray-400 mb-2 font-mono">Inject a law into the first population slot:</p>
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
              <p className="text-xs text-gray-400 font-mono">Rule library — best fitness rules across universes</p>
              {librarySnapshot.length > 0 && (
                <button onClick={clearLibrary} className="text-[10px] text-red-500 hover:text-red-400 border border-red-900/50 rounded px-2 py-0.5 transition-all">Clear all</button>
              )}
            </div>
            {librarySnapshot.length === 0 ? (
              <p className="text-[10px] text-gray-600 text-center py-3">No rules saved yet — let it run and save a live law automatically</p>
            ) : librarySnapshot.map((lr, i) => (
              <div key={i} className="bg-gray-800 rounded-lg px-3 py-2 border border-gray-700 mb-1.5">
                <div className="flex items-start justify-between">
                  <div className="flex-1 min-w-0">
                    <div className="flex items-center gap-1.5 mb-0.5">
                      <span className="text-[10px] text-gray-500">#{i + 1} · U{lr.universe}</span>
                      {lr.isLaw && <span className="text-[9px] bg-emerald-900/60 border border-emerald-700/50 text-emerald-300 rounded px-1">⚖ LAW</span>}
                      <span className="text-[10px] text-emerald-400">{(lr.fitness * 100).toFixed(1)}% fit</span>
                    </div>
                    <p className="text-xs font-mono text-purple-300 truncate">φ = {descNode(lr.rule)}</p>
                    {lr.sig && (
                      <div className="mt-1.5 space-y-0.5">
                        <SigBar label="Stability"   value={lr.sig.stability}    color="bg-cyan-500" />
                        <SigBar label="Spatial ord" value={lr.sig.spatialOrder} color="bg-blue-500" />
                        <SigBar label="Energy kin"  value={lr.sig.energyRatio}  color="bg-orange-500" />
                      </div>
                    )}
                  </div>
                  <button onClick={() => { injectPreset(lr.rule); setShowLibrary(false); }} className="text-[10px] text-blue-400 hover:text-blue-300 border border-blue-900/50 hover:border-blue-700 rounded px-2 py-1 ml-2 mt-0.5 whitespace-nowrap shrink-0">Inject</button>
                </div>
              </div>
            ))}
          </div>
        )}

        {/* Discovered Laws panel */}
        {showLaws && (
          <div className="mt-3 bg-gray-900 border border-emerald-900/50 rounded-xl p-3">
            <p className="text-xs text-gray-400 font-mono mb-2">Invariant laws — patterns that persist across multiple universes</p>
            {confirmedLaws.length === 0 ? (
              <div className="text-center py-4">
                <p className="text-[10px] text-gray-600 mb-1">No confirmed laws yet.</p>
                <p className="text-[10px] text-gray-700">Run several universes — rules producing the same invariant signature will be promoted to laws.</p>
              </div>
            ) : confirmedLaws.map((law, i) => (
              <div key={i} className="bg-gray-800 rounded-lg px-3 py-2.5 border border-emerald-900/40 mb-2">
                <div className="flex items-center justify-between mb-1.5">
                  <span className="text-sm font-semibold text-emerald-300">⚖ {law.label}</span>
                  <span className="text-[10px] text-gray-500">×{law.matchCount} matches · U{law.firstUniverse}→U{law.lastUniverse}</span>
                </div>
                <div className="space-y-0.5 mb-2">
                  <SigBar label="Stability"    value={law.sig.stability}    color="bg-cyan-500" />
                  <SigBar label="Spatial ord"  value={law.sig.spatialOrder} color="bg-blue-500" />
                  <SigBar label="Energy kin"   value={law.sig.energyRatio}  color="bg-orange-500" />
                  <SigBar label="Field dense"  value={Math.min(1, law.sig.meanAbs / 8)} color="bg-rose-500" />
                </div>
                {law.confirmedRules.length > 0 && (
                  <div>
                    <p className="text-[9px] text-gray-600 mb-1">Rules that produce this invariant:</p>
                    {law.confirmedRules.slice(0, 3).map((r, j) => (
                      <p key={j} className="text-[10px] font-mono text-purple-400 truncate">φ = {r}</p>
                    ))}
                  </div>
                )}
              </div>
            ))}
            {lawsSnapshot.filter(l => l.matchCount < LAW_MATCHES).length > 0 && (
              <div className="mt-2 pt-2 border-t border-gray-800">
                <p className="text-[10px] text-gray-600 mb-1">Candidate patterns (not yet confirmed):</p>
                {lawsSnapshot.filter(l => l.matchCount < LAW_MATCHES).map((law, i) => (
                  <div key={i} className="flex items-center justify-between py-1 text-[10px]">
                    <span className="text-gray-500">{law.label}</span>
                    <span className="text-gray-600">{law.matchCount}/{LAW_MATCHES} matches</span>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {/* Fitness history graph */}
        <div className="mt-3 bg-gray-900/60 border border-gray-800 rounded-xl px-3 pt-2 pb-1">
          <p className="text-[10px] text-gray-500 mb-1 font-mono">Fitness trend across universes</p>
          <SparkLine data={universeHistory} />
        </div>

        {/* Current invariant signature */}
        {stats.universe > 1 && (
          <div className="mt-3 bg-gray-900/60 border border-gray-800 rounded-xl px-3 py-2">
            <p className="text-[10px] text-gray-500 mb-2 font-mono">Current universe invariant signature</p>
            <div className="space-y-1">
              <SigBar label="Stability"   value={stats.sig.stability}    color="bg-cyan-600" />
              <SigBar label="Spatial ord" value={stats.sig.spatialOrder} color="bg-blue-600" />
              <SigBar label="Energy kin"  value={stats.sig.energyRatio}  color="bg-orange-600" />
              <SigBar label="Field dense" value={Math.min(1, stats.sig.meanAbs / 8)} color="bg-rose-600" />
            </div>
          </div>
        )}

        {/* Legend */}
        <div className="mt-3 grid grid-cols-2 gap-x-4 gap-y-1 text-[10px] text-gray-600 text-center">
          <div><span className="text-red-400">■</span> Positive · <span className="text-blue-400">■</span> Negative · size = intensity</div>
          <div><span className="text-emerald-400">Fitness</span> = complexity + inv.stability + persistence</div>
          <div><span className="text-cyan-400">Ω memory</span> creates inertia · <span className="text-purple-400">Laplacian</span> couples neighbors</div>
          <div><span className="text-amber-400">Laws ⚖</span> = rules whose invariants repeat across universes</div>
        </div>
        <div className="text-[10px] text-gray-700 text-center mt-2">
          {S}³={N} cells · Ω-memory field · spatial locality · causal Δ-clamp · {POP_SIZE} pop · multi-rule blend
        </div>
      </div>
    </div>
  );
}
