import { useRef, useEffect, useState, useCallback } from "react";
import * as THREE from "three";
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
const S = 32;
const N = S * S * S;
const NUM_OBS = 2;
const POP_SIZE = 2;
const TICKS_PER_GEN = 20;
const PARETO_W_NOV = 0.25;  // novelty weight in Pareto front tiebreaking (empirically optimal: benchmark sweep 80 trials × 7 weights)
const PERM_M   = 3;          // embedding dimension for permutation entropy (m=3 → 3!=6 ordinal patterns)
const PERM_BUF = 40;         // rolling buffer of mean-field values for H_p estimation
const XI_DMAX  = 16;         // max axial distance (= S/2) for spatial correlation length ξ
const XI_NSAMP = 150;        // cell pairs sampled per distance level
const QUAD_K     = 4;        // XY quadrants for transfer entropy / effective dimensionality
const TRENT_BUF  = 32;       // quadrant history length (ticks)
const TRENT_K    = 4;        // k nearest neighbours for KNN transfer entropy (Kraskov 2004)
const MAX_LEGACY = 8;
const MAX_HISTORY = 30;
const MAX_LAWS = 8;
const LS_KEY = "yunabi_legacy_v3";
const SESSION_KEY = "yunabi_session_v1";
const OFFSET = (S - 1) / 2;

// Physics — three-timescale Ω memory
const OMEGA_FAST_DECAY = 0.50;  // ~2-3 tick memory
const OMEGA_MID_DECAY  = 0.88;  // ~8 tick memory
const OMEGA_SLOW_DECAY = 0.99;  // ~100 tick memory
const OMEGA_K = 0.25;           // memory → phi coupling strength
const MAX_DELTA = 2.5;          // causal speed limit (max state change per step)
const NEIGHBOR_K = 0.14;        // spatial Laplacian coupling (field locality)

// Law discovery
const SIG_THRESHOLD = 0.22;  // invariant signature similarity threshold
const LYAP_EPSILON  = 1e-3;  // shadow-field perturbation magnitude (Benettin method)
const CHI_WINDOW       = 50;   // susceptibility χ rolling window for phase transition detection
const CHI_SPIKE_FACTOR = 2.5;  // χ must exceed 2.5× rolling baseline to register a transition
const LAW_MATCHES = 2;       // universe matches needed to confirm a law

// Universe lifecycle
const UNIVERSE_LIFETIME = 3000; // ticks per universe epoch before transition
const MAX_CHRONICLE = 50;       // max past universe records to keep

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
// Input vocabulary: x=self+memory(Ψ₁), y=other-species(Ψ₂), Ωf/m/s=memory timescales
type NT = "const" | "input" | "input2" | "input_fast" | "input_mid" | "input_slow" | "op" | "cond";
type Op = "+" | "-" | "*" | "/" | "tanh" | "sin" | "cos";
interface PN { t: NT; val?: number; op?: Op; l?: PN; r?: PN; cond?: PN; tr?: PN; fl?: PN; }

const OPS: Op[] = ["+", "-", "*", "/", "tanh", "sin", "cos"];

function mkNode(depth = 0): PN {
  if (depth >= 3) {
    const r = Math.random();
    if (r < 0.30) return { t: "input" };
    if (r < 0.48) return { t: "input2" };
    if (r < 0.58) return { t: "input_fast" };
    if (r < 0.66) return { t: "input_mid" };
    if (r < 0.71) return { t: "input_slow" };
    return { t: "const", val: Math.random() * 2 - 1 };
  }
  const r = Math.random();
  if (r < 0.12) return { t: "const", val: Math.random() * 2 - 1 };
  if (r < 0.26) return { t: "input" };
  if (r < 0.38) return { t: "input2" };
  if (r < 0.46) return { t: "input_fast" };
  if (r < 0.52) return { t: "input_mid" };
  if (r < 0.56) return { t: "input_slow" };
  if (r < 0.78) return { t: "op", op: OPS[Math.floor(Math.random() * OPS.length)], l: mkNode(depth + 1), r: mkNode(depth + 1) };
  return { t: "cond", cond: mkNode(depth + 1), tr: mkNode(depth + 1), fl: mkNode(depth + 1) };
}

// x1 = self + mid-memory (backward compat), x2 = other species, omFast/Mid/Slow = Ψ₁ timescales
function evalNode(n: PN, x1: number, x2 = 0, omFast = 0, omMid = 0, omSlow = 0): number {
  if (n.t === "const") return n.val!;
  if (n.t === "input") return x1;
  if (n.t === "input2") return x2;
  if (n.t === "input_fast") return omFast;
  if (n.t === "input_mid") return omMid;
  if (n.t === "input_slow") return omSlow;
  if (n.t === "op") {
    const l = evalNode(n.l!, x1, x2, omFast, omMid, omSlow), r = evalNode(n.r!, x1, x2, omFast, omMid, omSlow);
    if (n.op === "+") return l + r;
    if (n.op === "-") return l - r;
    if (n.op === "*") return l * r;
    if (n.op === "/") return l / (Math.abs(r) + 1e-6);
    if (n.op === "tanh") return Math.tanh(l);
    if (n.op === "sin") return Math.sin(l);
    if (n.op === "cos") return Math.cos(l);
  }
  if (n.t === "cond") return evalNode(n.cond!, x1, x2, omFast, omMid, omSlow) > 0 ? evalNode(n.tr!, x1, x2, omFast, omMid, omSlow) : evalNode(n.fl!, x1, x2, omFast, omMid, omSlow);
  return 0;
}

function mutNode(n: PN, rate = 0.2): PN {
  if (Math.random() < rate) return mkNode();
  if (n.t === "op") return { ...n, l: mutNode(n.l!, rate), r: mutNode(n.r!, rate) };
  if (n.t === "cond") return { ...n, cond: mutNode(n.cond!, rate), tr: mutNode(n.tr!, rate), fl: mutNode(n.fl!, rate) };
  return n;
}

// Subtree crossover: randomly blend node trees from two parents
function crossoverNode(a: PN, b: PN): PN {
  if (Math.random() < 0.35) return b;
  const aIsLeaf = a.t !== "op" && a.t !== "cond";
  const bIsLeaf = b.t !== "op" && b.t !== "cond";
  if (aIsLeaf || bIsLeaf) return Math.random() < 0.5 ? a : b;
  if (a.t === "op" && b.t === "op") {
    return { t: "op", op: Math.random() < 0.5 ? a.op : b.op, l: crossoverNode(a.l!, b.l!), r: crossoverNode(a.r!, b.r!) };
  }
  if (a.t === "cond" && b.t === "cond") {
    return { t: "cond", cond: crossoverNode(a.cond!, b.cond!), tr: crossoverNode(a.tr!, b.tr!), fl: crossoverNode(a.fl!, b.fl!) };
  }
  return Math.random() < 0.5 ? a : b;
}

function descNode(n: PN, d = 0): string {
  if (d > 2) return "…";
  if (n.t === "const") return n.val!.toFixed(2);
  if (n.t === "input") return "x";
  if (n.t === "input2") return "y";
  if (n.t === "input_fast") return "Ωf";
  if (n.t === "input_mid") return "Ωm";
  if (n.t === "input_slow") return "Ωs";
  if (n.t === "op") {
    if (n.op === "tanh" || n.op === "sin" || n.op === "cos") return `${n.op}(${descNode(n.l!, d + 1)})`;
    return `(${descNode(n.l!, d + 1)}${n.op}${descNode(n.r!, d + 1)})`;
  }
  return `[${descNode(n.cond!, d + 1)}>0?${descNode(n.tr!, d + 1)}:${descNode(n.fl!, d + 1)}]`;
}

// ── Node count: structural size of a GP formula tree ─────────────────────
function nodeCountPN(n: PN | null | undefined): number {
  if (!n) return 0;
  return 1 + nodeCountPN(n.l) + nodeCountPN(n.r) + nodeCountPN(n.cond) + nodeCountPN(n.tr) + nodeCountPN(n.fl);
}

// ── Minimum Description Length score (lower = better law) ─────────────────
// MDL = model_bits + residual_bits
//   model_bits    ≈ nodeCount × 2.5  (bits to describe the formula structure)
//   residual_bits ≈ (1−fitness) × 40 (bits the formula fails to explain)
// Trades off formula simplicity vs prediction accuracy (Occam's razor formalised).
function mdlScore(formula: PN, fitness: number): number {
  return nodeCountPN(formula) * 2.5 + Math.max(0, 1 - fitness) * 40;
}

// ── Permutation entropy H_p ∈ [0,1]  (Bandt & Pompe, 2002) ───────────────
// Measures ordinal complexity of a scalar time series.
// H_p ≈ 0: perfectly regular/periodic.   H_p ≈ 1: maximally complex/noise-like.
// Together with λ₁ (Lyapunov) it produces a full 2-D dynamical portrait:
//   λ₁>0, H_p high  → fully chaotic (noisy)
//   λ₁>0, H_p low   → deterministic strange attractor  ← GP works best here
//   λ₁<0, H_p low   → regular / periodic
//   λ₁<0, H_p high  → stochastic noise
function permEntropyHP(hist: number[], m: number): number {
  if (hist.length < m) return 0;
  const counts = new Map<string, number>();
  let total = 0;
  for (let i = 0; i <= hist.length - m; i++) {
    const win = hist.slice(i, i + m);
    const pat = Array.from({ length: m }, (_, k) => k)
      .sort((a, b) => win[a] - win[b])
      .join('');
    counts.set(pat, (counts.get(pat) ?? 0) + 1);
    total++;
  }
  if (total === 0) return 0;
  let H = 0;
  for (const count of counts.values()) {
    const p = count / total;
    if (p > 0) H -= p * Math.log2(p);
  }
  // Normalise by max entropy log₂(m!): m=3 → log₂(6) ≈ 2.585
  const factorials = [1, 1, 2, 6, 24, 120];
  const maxH = Math.log2(factorials[m] ?? 120);
  return maxH > 0 ? Math.min(1, H / maxH) : 0;
}

// ── Spatial correlation length ξ  (Pearson C(r) decay, axial sampling) ──────
// For each distance r = 1..XI_DMAX, samples XI_NSAMP random cell pairs displaced
// by exactly r cells along a random lattice axis (periodic boundary).
// Normalised correlation ρ(r) = C(r)/C(0) decays from 1→0 as r grows.
// ξ = distance where ρ first crosses 1/e ≈ 0.368 (exponential-decay convention).
// Interpretation:
//   ξ < 2 cells  → LOCAL physics — cells barely talk to neighbours
//   ξ 2–5 cells  → MID-RANGE — structured but bounded influence
//   ξ > 5 cells  → LONG-RANGE order — correlated across the whole lattice
// Near a phase transition (χ spike), ξ should diverge — confirming criticality.
function spatialCorrLength(field: Float32Array, size: number): number {
  const Nf = size * size * size;
  const S2 = size * size;
  let mean = 0;
  for (let i = 0; i < Nf; i++) mean += field[i];
  mean /= Nf;
  let c0 = 0;
  for (let i = 0; i < Nf; i++) c0 += (field[i] - mean) ** 2;
  c0 /= Nf;
  if (c0 < 1e-8) return 0; // flat field — no structure
  const corr: number[] = [];
  for (let r = 1; r <= XI_DMAX; r++) {
    let cr = 0;
    for (let s = 0; s < XI_NSAMP; s++) {
      const ix = Math.floor(Math.random() * size);
      const iy = Math.floor(Math.random() * size);
      const iz = Math.floor(Math.random() * size);
      const axis = s % 3;
      const jx = axis === 0 ? (ix + r) % size : ix;
      const jy = axis === 1 ? (iy + r) % size : iy;
      const jz = axis === 2 ? (iz + r) % size : iz;
      cr += (field[ix * S2 + iy * size + iz] - mean) * (field[jx * S2 + jy * size + jz] - mean);
    }
    corr.push(cr / XI_NSAMP / c0);
  }
  const threshold = 1 / Math.E; // ≈ 0.368
  for (let r = 0; r < corr.length - 1; r++) {
    if (corr[r] >= threshold && corr[r + 1] < threshold) {
      const t = (threshold - corr[r]) / (corr[r + 1] - corr[r]);
      return (r + 1) + t; // interpolated crossing in cells
    }
  }
  return corr[corr.length - 1] >= threshold ? XI_DMAX + 1 : 0.5;
}

// Quadrant names (XY halves; index = 2*(x≥H)|(y≥H))
const QUAD_LABELS: readonly string[] = ['NW', 'SW', 'NE', 'SE'];

// ── Quadrant means helper ─────────────────────────────────────────────────
// Returns mean field value in each of the 4 XY quadrants (full Z depth).
function quadrantMeans(field: Float32Array, size: number): number[] {
  const H = size >> 1, S2 = size * size;
  const sums = [0, 0, 0, 0], cnts = [0, 0, 0, 0];
  for (let x = 0; x < size; x++) for (let y = 0; y < size; y++) for (let z = 0; z < size; z++) {
    const q = ((x >= H) ? 2 : 0) | ((y >= H) ? 1 : 0);
    sums[q] += field[x * S2 + y * size + z]; cnts[q]++;
  }
  return [sums[0]/cnts[0], sums[1]/cnts[1], sums[2]/cnts[2], sums[3]/cnts[3]];
}

// ── Digamma function ψ(x) for positive real x ────────────────────────────
// Uses recurrence ψ(x) = ψ(x+1) − 1/x until x ≥ 6, then asymptotic series.
function digamma(x: number): number {
  if (x < 6) return digamma(x + 1) - 1 / x;
  const z = 1 / (x * x);
  return Math.log(x) - 0.5 / x - z * (1 / 12 - z * (1 / 120 - z / 252));
}

// ── Transfer entropy T(A→B) — KNN conditional-MI estimator ───────────────
// T(A→B) = I(B_t ; A_{t−1} | B_{t−1}) via Kraskov (2004) algorithm.
// Unbiased at any sample count; far more accurate than histogram for n ≤ 50.
// k = number of nearest neighbours (typically 4).
function computeTransferEntropy(
  hist: number[][], k: number
): { maxSrc: number; maxDst: number; maxBits: number; asymm: number } {
  const K = QUAD_K, T = hist.length;
  if (T < k + 2) return { maxSrc: 0, maxDst: 1, maxBits: 0, asymm: 0 };
  const n = T - 1;
  // Normalise each quadrant to [0,1] for equal-weight distance computation
  const ranges = Array.from({ length: K }, (_, q) => {
    const vals = hist.map(r => r[q]);
    const mn = Math.min(...vals), mx = Math.max(...vals);
    return { mn, span: (mx - mn) || 1e-10 };
  });
  const nrm = (v: number, q: number) => (v - ranges[q].mn) / ranges[q].span;
  const teArr: number[] = new Array(K * K).fill(0);
  for (let a = 0; a < K; a++) for (let b = 0; b < K; b++) {
    if (a === b) continue;
    // Joint sample points: X = B_future, Y = A_past, Z = B_past
    const X: number[] = [], Y: number[] = [], Z: number[] = [];
    for (let t = 1; t <= n; t++) {
      X.push(nrm(hist[t][b],     b));
      Y.push(nrm(hist[t - 1][a], a));
      Z.push(nrm(hist[t - 1][b], b));
    }
    const m = X.length;
    let sumXZ = 0, sumYZ = 0, sumZ = 0;
    for (let i = 0; i < m; i++) {
      // k-th NN distance in joint (X,Y,Z) max-norm space
      const dists: number[] = [];
      for (let j = 0; j < m; j++) {
        if (i === j) continue;
        dists.push(Math.max(Math.abs(X[i]-X[j]), Math.abs(Y[i]-Y[j]), Math.abs(Z[i]-Z[j])));
      }
      dists.sort((u, v) => u - v);
      const eps = dists[k - 1];
      // Count neighbours in marginal subspaces (strict < ε per Kraskov)
      let nXZ = 0, nYZ = 0, nZ = 0;
      for (let j = 0; j < m; j++) {
        if (i === j) continue;
        if (Math.max(Math.abs(X[i]-X[j]), Math.abs(Z[i]-Z[j])) < eps) nXZ++;
        if (Math.max(Math.abs(Y[i]-Y[j]), Math.abs(Z[i]-Z[j])) < eps) nYZ++;
        if (Math.abs(Z[i]-Z[j]) < eps) nZ++;
      }
      sumXZ += digamma(nXZ + 1);
      sumYZ += digamma(nYZ + 1);
      sumZ  += digamma(nZ  + 1);
    }
    // T(A→B) in nats → bits
    teArr[a * K + b] = Math.max(0, digamma(k) - sumXZ/m - sumYZ/m + sumZ/m) / Math.LN2;
  }
  const totalOut = new Array(K).fill(0);
  let maxBits = 0, maxSrc = 0, maxDst = 1;
  for (let a = 0; a < K; a++) for (let b = 0; b < K; b++) if (a !== b) {
    totalOut[a] += teArr[a * K + b];
    if (teArr[a * K + b] > maxBits) { maxBits = teArr[a * K + b]; maxSrc = a; maxDst = b; }
  }
  return { maxSrc, maxDst, maxBits, asymm: Math.max(...totalOut) - Math.min(...totalOut) };
}

// ── Effective dimensionality — covariance participation ratio ─────────────
// d_eff = Tr(C)² / Tr(C²)  where C is the QUAD_K×QUAD_K quadrant covariance.
// Equals 1 when a single mode dominates; equals QUAD_K when all modes equal.
function effectiveDim(hist: number[][]): number {
  const T = hist.length;
  if (T < 4) return 1;
  const K = QUAD_K;
  const means = Array.from({ length: K }, (_, k) => hist.reduce((s, r) => s + r[k], 0) / T);
  const C: number[][] = Array.from({ length: K }, () => new Array(K).fill(0));
  for (let i = 0; i < K; i++) for (let j = 0; j < K; j++)
    for (let t = 0; t < T; t++) C[i][j] += (hist[t][i] - means[i]) * (hist[t][j] - means[j]);
  const trC  = C.reduce((s, row, i) => s + row[i], 0);
  let frob2  = 0;
  for (let i = 0; i < K; i++) for (let j = 0; j < K; j++) frob2 += C[i][j] ** 2;
  if (frob2 < 1e-14 || trC <= 0) return 1;
  return Math.max(1, Math.min(K, (trC * trC) / frob2));
}

// ── Criticality Index — composite proximity-to-phase-transition score ─────
// Inspired by Langton (1990) and Prokopenko et al. (2011).
// Each sub-score is normalised to [0,1]:
//   λ₁ → 1 near edge-of-chaos (|λ|≈0), 0 for strong chaos/order
//   H_p → 1 near maximum complexity (H≈0.75), falls off at extremes
//   ξ   → scales with long-range correlation (ξ / XI_DMAX)
//   χ   → 1 when susceptibility ≈ 1.0 (near-critical peak)
// Weights: λ₁ 35%, H_p 25%, ξ 25%, χ 15%
function criticalityIndex(
  lyap: number | null, hp: number | null, xi: number | null, chi: number
): number {
  const sL = lyap !== null ? Math.max(0, 1 - Math.abs(lyap) / 0.3) : 0.5;
  const sH = hp   !== null ? Math.max(0, 1 - Math.abs(hp - 0.75) / 0.75) : 0.5;
  const sX = xi   !== null ? Math.min(1, xi / XI_DMAX) : 0.5;
  const sC = Math.max(0, 1 - Math.abs(chi - 1.0) / 2.0);
  return 0.35 * sL + 0.25 * sH + 0.25 * sX + 0.15 * sC;
}

// ===================== NEURAL NETWORK RULES (Step 1) =====================
// Small MLP: 6 inputs → 5 hidden (tanh) → 1 output (tanh)
// Inputs: [self+memory, cross-species, omega_fast, omega_mid, omega_slow, laplacian/5]
interface NNWeights {
  w1: number[][]; // [5][6]
  b1: number[];   // [5]
  w2: number[];   // [5]
  b2: number;
}

function mkNN(): NNWeights {
  return {
    w1: Array.from({ length: 5 }, () => Array.from({ length: 6 }, () => randn() * 0.4)),
    b1: Array.from({ length: 5 }, () => randn() * 0.1),
    w2: Array.from({ length: 5 }, () => randn() * 0.4),
    b2: randn() * 0.1,
  };
}

function evalNN(nn: NNWeights, inputs: number[]): number {
  const h = nn.w1.map((row, j) =>
    Math.tanh(row.reduce((s, w, k) => s + w * (inputs[k] ?? 0), 0) + nn.b1[j])
  );
  return Math.tanh(nn.w2.reduce((s, w, j) => s + w * h[j], 0) + nn.b2);
}

function mutNN(nn: NNWeights, rate = 0.18): NNWeights {
  const g = (v: number) => v + (Math.random() < rate ? randn() * 0.25 : 0);
  return {
    w1: nn.w1.map(row => row.map(g)),
    b1: nn.b1.map(g),
    w2: nn.w2.map(g),
    b2: g(nn.b2),
  };
}

// ===================== AGENT (Step 4) =====================
// Discrete entities that live on the lattice, evolve brains, and co-evolve with the field
// Brain: 4 inputs → 4 hidden → 3 outputs
// Inputs: [local_psi1, local_psi2, energy/10, age/100]
// Outputs: [move_bias (-1=random,+1=gradient), inject_psi1, inject_psi2]
interface Agent {
  id: number;
  x: number; y: number; z: number;
  energy: number;
  age: number;
  lineage: number;
  brain: NNWeights; // reuse NNWeights but dims are different (4→4→3, padded to same struct)
}

const AGENT_BRAIN_IN = 4;
const AGENT_BRAIN_H  = 4;
const AGENT_BRAIN_OUT = 3;
const MAX_AGENTS = 24;
const AGENT_INIT = 4;
const AGENT_REPRODUCE_ENERGY = 9;
const AGENT_DIE_ENERGY = -1;
const AGENT_MAX_AGE = 250;
let _agentIdCounter = 0;

function mkAgentBrain(): NNWeights {
  return {
    w1: Array.from({ length: AGENT_BRAIN_H }, () => Array.from({ length: AGENT_BRAIN_IN }, () => randn() * 0.5)),
    b1: Array.from({ length: AGENT_BRAIN_H }, () => 0),
    w2: Array.from({ length: AGENT_BRAIN_OUT }, () => randn() * 0.5),
    b2: 0,
  };
}

function evalAgentBrain(brain: NNWeights, inputs: number[]): number[] {
  const h = brain.w1.map((row, j) =>
    Math.tanh(row.reduce((s, w, k) => s + w * (inputs[k] ?? 0), 0) + brain.b1[j])
  );
  // 3 separate output neurons reading the hidden layer
  const outs: number[] = [];
  for (let o = 0; o < AGENT_BRAIN_OUT; o++) {
    let sum = 0;
    for (let j = 0; j < AGENT_BRAIN_H; j++) sum += (brain.w2[o * AGENT_BRAIN_H + j] ?? brain.w2[j] ?? 0) * h[j];
    outs.push(Math.tanh(sum + brain.b2));
  }
  return outs;
}

function mutAgentBrain(brain: NNWeights): NNWeights {
  return mutNN(brain, 0.25);
}

function mkAgent(x: number, y: number, z: number, lineage: number): Agent {
  return { id: _agentIdCounter++, x, y, z, energy: 4, age: 0, lineage, brain: mkAgentBrain() };
}

// ===================== PREDICTOR NN =====================
// Watches 7 simulation metrics and learns to forecast the next 80-tick state online.
// Architecture: 7 → 16 → 7  (tanh hidden, linear output, mini-batch online SGD)
const PRED_IN         = 7;
const PRED_H          = 16;
const PRED_OUT        = 7;
const PRED_MAX_BUFFER = 200;
const PRED_MIN_TRAIN  = 8;
const PRED_STEPS      = 20;
const PRED_LR         = 0.015;
const PRED_INTERVAL   = 80;

interface PredNN {
  w1: number[][];  // [PRED_H][PRED_IN]
  b1: number[];    // [PRED_H]
  w2: number[][];  // [PRED_OUT][PRED_H]
  b2: number[];    // [PRED_OUT]
}

function initPredNN(): PredNN {
  const r = () => (Math.random() - 0.5) * 0.4;
  return {
    w1: Array.from({ length: PRED_H   }, () => Array.from({ length: PRED_IN  }, r)),
    b1: Array(PRED_H).fill(0),
    w2: Array.from({ length: PRED_OUT }, () => Array.from({ length: PRED_H   }, r)),
    b2: Array(PRED_OUT).fill(0),
  };
}

const sig = (z: number) => 1 / (1 + Math.exp(-z));

function predNNForward(nn: PredNN, x: number[]): { h: number[], pre2: number[], out: number[] } {
  const h    = nn.b1.map((b, j) =>
    Math.tanh(nn.w1[j].reduce((s, w, i) => s + w * x[i], b))
  );
  const pre2 = nn.b2.map((b, k) =>
    nn.w2[k].reduce((s, w, j) => s + w * h[j], b)
  );
  const out = pre2.map(sig);   // sigmoid output → always in (0, 1)
  return { h, pre2, out };
}

function predNNStep(nn: PredNN, sample: [number[], number[]], lr: number): number {
  const [x, y] = sample;
  const { h, out } = predNNForward(nn, x);
  let loss = 0;
  // dL/d(pre2) = (out - y) * sig' = (out - y) * out * (1 - out)
  const dPre2 = out.map((o, k) => {
    const e = o - y[k];
    loss += e * e;
    return e * o * (1 - o);
  });
  loss /= PRED_OUT;
  const dH = Array(PRED_H).fill(0);
  for (let k = 0; k < PRED_OUT; k++) {
    for (let j = 0; j < PRED_H;  j++) {
      dH[j] += nn.w2[k][j] * dPre2[k];
      nn.w2[k][j] -= lr * dPre2[k] * h[j];
    }
    nn.b2[k] -= lr * dPre2[k];
  }
  for (let j = 0; j < PRED_H; j++) {
    const g = dH[j] * (1 - h[j] * h[j]);
    for (let i = 0; i < PRED_IN; i++) nn.w1[j][i] -= lr * g * x[i];
    nn.b1[j] -= lr * g;
  }
  return loss;
}

function metricsToVec(
  m: { fitness: number; complexity: number; phaseSeparation?: number; predScore?: number; homeostasisScore?: number },
  agentCount: number,
  laws: number
): number[] {
  return [
    m.fitness,
    m.complexity,
    m.phaseSeparation   ?? 0,
    m.predScore         ?? 0,
    m.homeostasisScore  ?? 0,
    agentCount / MAX_AGENTS,
    Math.min(laws / 10, 1),
  ];
}

// ===================== LEVEL-2 BENCHMARK — known-answer symbolic regression =====================
// Tests whether cross-epoch law memory helps the GP find known equations faster.
// Two parallel streams compete: Memory ON (law library seeds each epoch) vs Memory OFF (pure random init).
const BENCH_POP    = 8;   // GP candidates per benchmark epoch
const BENCH_EPOCHS = 30;  // max epochs per run
const BENCH_TRAJ   = 80;  // trajectory length (steps to fit)

type BenchTargetKey = "logistic" | "dampedSin" | "cubic";

const BENCH_TARGETS: Record<BenchTargetKey, { name: string; equation: string; generate(): number[] }> = {
  logistic: {
    name: "Logistic map",
    equation: "xₙ₊₁ = 3.7·xₙ·(1−xₙ)",
    generate() {
      const t = [0.3];
      for (let i = 1; i < BENCH_TRAJ; i++) t.push(3.7 * t[i-1] * (1 - t[i-1]));
      return t;
    },
  },
  dampedSin: {
    name: "Damped sine",
    equation: "xₙ₊₁ = 0.9·sin(xₙ + 0.2)",
    generate() {
      const t = [1.0];
      for (let i = 1; i < BENCH_TRAJ; i++) t.push(0.9 * Math.sin(t[i-1] + 0.2));
      return t;
    },
  },
  cubic: {
    name: "Cubic attractor",
    equation: "xₙ₊₁ = 1.25·xₙ·(1−xₙ²)",
    generate() {
      const t = [0.5];
      for (let i = 1; i < BENCH_TRAJ; i++)
        t.push(Math.max(-1, Math.min(1, 1.25 * t[i-1] * (1 - t[i-1] ** 2))));
      return t;
    },
  },
};

/** Prediction accuracy on a 1-D trajectory: 1 − RMSE/1.5, clamped to [0,1] */
function benchFitness(formula: PN, traj: number[]): number {
  let mse = 0;
  for (let t = 0; t < traj.length - 1; t++) {
    let pred = evalNode(formula, traj[t], 0, 0, 0, 0);
    if (!isFinite(pred) || isNaN(pred)) pred = 0;
    pred = Math.max(-5, Math.min(5, pred));
    mse += (pred - traj[t + 1]) ** 2;
  }
  return Math.max(0, 1 - Math.sqrt(mse / (traj.length - 1)) / 1.5);
}

/** Run one GP epoch on the trajectory; optionally seed one slot from the law library. */
function runBenchEpoch(
  pop: PN[], traj: number[], library: PN[]
): { newPop: PN[]; bestFit: number; bestNode: PN } {
  const scored = pop.map(f => ({ f, fit: benchFitness(f, traj) }));
  scored.sort((a, b) => b.fit - a.fit);
  const e1 = scored[0].f, e2 = scored[1]?.f ?? mkNode();
  const newPop: PN[] = [
    e1, e2,
    crossoverNode(e1, e2),
    mutNode(e1, 0.25), mutNode(e2, 0.25),
    mutNode(Math.random() < 0.5 ? e1 : e2, 0.35),
    library.length > 0
      ? mutNode(library[Math.floor(Math.random() * library.length)], 0.15)
      : mkNode(),
    mkNode(),
  ];
  return { newPop: newPop.slice(0, BENCH_POP), bestFit: scored[0].fit, bestNode: scored[0].f };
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
  if (sig.stability > 0.85 && sig.energyRatio < 0.15)              return "Ice Law";
  if (sig.spatialOrder > 0.70 && sig.stability > 0.65)             return "Crystal Law";
  if (sig.spatialOrder < 0.30 && sig.stability > 0.70)             return "Plasma Law";
  if (sig.energyRatio > 0.70 && sig.stability < 0.35)              return "Wave Law";
  if (sig.energyRatio < 0.30 && sig.stability > 0.60)              return "Static Law";
  if (sig.spatialOrder > 0.55 && sig.energyRatio > 0.55)           return "Vortex Law";
  if (sig.stability < 0.20 && sig.spatialOrder > 0.45)             return "Chaos Law";
  if (sig.energyRatio > 0.45 && sig.spatialOrder < 0.45)           return "Fluid Law";
  if (sig.meanAbs > 7)                                              return "Dense Law";
  if (sig.spatialOrder > 0.60 && sig.stability < 0.40)             return "Turbulent Law";
  if (sig.stability > 0.70 && sig.spatialOrder > 0.40 && sig.spatialOrder < 0.60) return "Laminar Law";
  return "Emergent Law";
}

// ===================== SUBLATTICE =====================
interface SigAcc { meanAbs: number; energyRatio: number; spatialOrder: number; stability: number; count: number; }

interface SubLat {
  alpha: number; beta: number; gamma: number; theta: number;
  // Ψ₁ — primary species
  obs: Float32Array[];
  omegaFast: Float32Array;   // fast (~2-3 tick) memory
  omegaMid:  Float32Array;   // mid  (~8 tick)   memory
  omegaSlow: Float32Array;   // slow (~100 tick)  memory
  rules: PN[];
  weights: number[];
  nnWeights: NNWeights;      // Step 1: neural network physics rule for Ψ₁
  // Ψ₂ — second coupled species
  obs2: Float32Array[];
  omega2Fast: Float32Array;
  omega2Mid:  Float32Array;
  omega2Slow: Float32Array;
  rules2: PN[];
  weights2: number[];
  nnWeights2: NNWeights;     // Step 1: neural network physics rule for Ψ₂
  // Shared dynamics
  mass: Float32Array; momentum: Float32Array; momentum2: Float32Array;
  prevCombined: Float32Array; prevCombined2: Float32Array;
  sigAcc: SigAcc;
  meanAbsHistory: number[];  // Step 2: rolling window for homeostasis tracking
}

interface Metrics {
  SI: number; ESR: number; ED: number;
  Ep: number; Ek: number; Et: number;
  meanSpeed: number; energyRatio: number;
  complexity: number; fitness: number;
  sig: InvariantSig;
  phaseSeparation: number;   // fraction of cells where Ψ₁·Ψ₂ < 0 (proto-compartments)
  crossCoupling: number;     // normalized |crossCorr(Ψ₁,Ψ₂)| (autocatalytic coupling strength)
  predScore: number;         // Step 2: how well omegaSlow predicts current field
  homeostasisScore: number;  // Step 2: stability of field energy over time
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
  const base2 = new Float32Array(N);
  for (let i = 0; i < N; i++) base2[i] = randn() * 0.6;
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
    omegaFast: new Float32Array(N),
    omegaMid:  new Float32Array(N),
    omegaSlow: new Float32Array(N),
    rules: [mkNode(), mkNode()],
    weights: [0.7 + Math.random() * 0.3, 0.5 + Math.random() * 0.5],
    nnWeights: mkNN(),
    obs2: Array.from({ length: NUM_OBS }, () => {
      const o = new Float32Array(N);
      for (let i = 0; i < N; i++) o[i] = base2[i] + 0.1 * randn();
      return o;
    }),
    omega2Fast: new Float32Array(N),
    omega2Mid:  new Float32Array(N),
    omega2Slow: new Float32Array(N),
    rules2: [mkNode(), mkNode()],
    weights2: [0.7 + Math.random() * 0.3, 0.5 + Math.random() * 0.5],
    nnWeights2: mkNN(),
    mass, momentum: new Float32Array(N), momentum2: new Float32Array(N),
    prevCombined: new Float32Array(N), prevCombined2: new Float32Array(N),
    sigAcc: { meanAbs: 0, energyRatio: 0, spatialOrder: 0, stability: 0, count: 0 },
    meanAbsHistory: [],
  };
}

function stepSubLat(sub: SubLat): [Metrics, Float32Array, Float32Array] {
  // Precompute current species means for cross-species coupling inputs
  const psi1Mean = new Float32Array(N);
  // Lazy-init NN and history fields for SubLats loaded from old saves or hot-reload
  if (!sub.nnWeights)      sub.nnWeights  = mkNN();
  if (!sub.nnWeights2)     sub.nnWeights2 = mkNN();
  if (!sub.meanAbsHistory) sub.meanAbsHistory = [];
  if (!sub.obs2)  sub.obs2  = Array.from({ length: NUM_OBS }, () => new Float32Array(N));
  if (!sub.omega2Fast) sub.omega2Fast = new Float32Array(N);
  if (!sub.omega2Mid)  sub.omega2Mid  = new Float32Array(N);
  if (!sub.omega2Slow) sub.omega2Slow = new Float32Array(N);

  const psi2Mean = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    psi1Mean[i] = sub.obs.reduce((s, o) => s + o[i], 0) / NUM_OBS;
    psi2Mean[i] = sub.obs2.reduce((s, o) => s + o[i], 0) / NUM_OBS;
  }

  // ── Step Ψ₁ observers: φ₁ = blend(GP tree, NN) (Step 1) ──
  for (let k = 0; k < NUM_OBS; k++) {
    const obs = sub.obs[k];
    const next = new Float32Array(N);
    const laplacian = new Float32Array(N);
    for (let i = 0; i < N; i++) {
      let lap = 0;
      for (const ni of NEIGHBORS[i]) lap += obs[ni] - obs[i];
      laplacian[i] = lap / Math.max(NEIGHBORS[i].length, 1);
    }
    for (let i = 0; i < N; i++) {
      const x1 = obs[i] + OMEGA_K * sub.omegaMid[i];
      // GP tree contribution
      let gpPhi = 0, wSum = 0;
      for (let r = 0; r < sub.rules.length; r++) {
        const w = Math.max(0.01, sub.weights[r]);
        gpPhi += w * evalNode(sub.rules[r], x1, psi2Mean[i], sub.omegaFast[i], sub.omegaMid[i], sub.omegaSlow[i]);
        wSum += w;
      }
      gpPhi /= wSum;
      // NN contribution (Step 1): inputs = [self+mem, cross, omFast, omMid, omSlow, lap/4]
      const nnPhi = evalNN(sub.nnWeights, [x1, psi2Mean[i], sub.omegaFast[i], sub.omegaMid[i], sub.omegaSlow[i], laplacian[i] / 4]);
      const phi = 0.5 * gpPhi + 0.5 * nnPhi;
      const proposed = obs[i] + sub.alpha * phi + NEIGHBOR_K * laplacian[i] + sub.beta * randn();
      const delta = Math.max(-MAX_DELTA, Math.min(MAX_DELTA, proposed - obs[i]));
      next[i] = Math.max(-20, Math.min(20, obs[i] + delta));
    }
    for (let i = 0; i < N; i++) obs[i] = next[i];
  }

  // ── Step Ψ₂ observers: φ₂ = blend(GP tree, NN) (Step 1) ──
  for (let k = 0; k < NUM_OBS; k++) {
    const obs2 = sub.obs2[k];
    const next2 = new Float32Array(N);
    const laplacian2 = new Float32Array(N);
    for (let i = 0; i < N; i++) {
      let lap = 0;
      for (const ni of NEIGHBORS[i]) lap += obs2[ni] - obs2[i];
      laplacian2[i] = lap / Math.max(NEIGHBORS[i].length, 1);
    }
    for (let i = 0; i < N; i++) {
      const x2 = obs2[i] + OMEGA_K * sub.omega2Mid[i];
      let gpPhi2 = 0, wSum2 = 0;
      for (let r = 0; r < sub.rules2.length; r++) {
        const w = Math.max(0.01, sub.weights2[r]);
        gpPhi2 += w * evalNode(sub.rules2[r], x2, psi1Mean[i], sub.omega2Fast[i], sub.omega2Mid[i], sub.omega2Slow[i]);
        wSum2 += w;
      }
      gpPhi2 /= wSum2;
      const nnPhi2 = evalNN(sub.nnWeights2, [x2, psi1Mean[i], sub.omega2Fast[i], sub.omega2Mid[i], sub.omega2Slow[i], laplacian2[i] / 4]);
      const phi2 = 0.5 * gpPhi2 + 0.5 * nnPhi2;
      const proposed2 = obs2[i] + sub.alpha * phi2 + NEIGHBOR_K * laplacian2[i] + sub.beta * randn();
      const delta2 = Math.max(-MAX_DELTA, Math.min(MAX_DELTA, proposed2 - obs2[i]));
      next2[i] = Math.max(-20, Math.min(20, obs2[i] + delta2));
    }
    for (let i = 0; i < N; i++) obs2[i] = next2[i];
  }

  // ── Update Ω memory — three timescales for both species ──
  for (let i = 0; i < N; i++) {
    const m1 = sub.obs.reduce((s, o) => s + o[i], 0) / NUM_OBS;
    sub.omegaFast[i] = OMEGA_FAST_DECAY * sub.omegaFast[i] + (1 - OMEGA_FAST_DECAY) * m1;
    sub.omegaMid[i]  = OMEGA_MID_DECAY  * sub.omegaMid[i]  + (1 - OMEGA_MID_DECAY)  * m1;
    sub.omegaSlow[i] = OMEGA_SLOW_DECAY * sub.omegaSlow[i] + (1 - OMEGA_SLOW_DECAY) * m1;
    const m2 = sub.obs2.reduce((s, o) => s + o[i], 0) / NUM_OBS;
    sub.omega2Fast[i] = OMEGA_FAST_DECAY * sub.omega2Fast[i] + (1 - OMEGA_FAST_DECAY) * m2;
    sub.omega2Mid[i]  = OMEGA_MID_DECAY  * sub.omega2Mid[i]  + (1 - OMEGA_MID_DECAY)  * m2;
    sub.omega2Slow[i] = OMEGA_SLOW_DECAY * sub.omega2Slow[i] + (1 - OMEGA_SLOW_DECAY) * m2;
  }

  // ── Observer entanglement (pull toward consensus) ──
  for (let i = 0; i < N; i++) {
    const mean1 = sub.obs.reduce((s, o) => s + o[i], 0) / NUM_OBS;
    for (let k = 0; k < NUM_OBS; k++) sub.obs[k][i] += sub.gamma * (mean1 - sub.obs[k][i]);
    const mean2 = sub.obs2.reduce((s, o) => s + o[i], 0) / NUM_OBS;
    for (let k = 0; k < NUM_OBS; k++) sub.obs2[k][i] += sub.gamma * (mean2 - sub.obs2[k][i]);
  }

  // ── Combined fields ──
  const combined = new Float32Array(N);
  const combined2 = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    combined[i]  = sub.obs.reduce((s, o) => s + o[i], 0) / NUM_OBS;
    combined2[i] = sub.obs2.reduce((s, o) => s + o[i], 0) / NUM_OBS;
    sub.momentum[i]  = 0.97 * sub.momentum[i]  + 0.03 * combined[i];
    sub.momentum2[i] = 0.97 * sub.momentum2[i] + 0.03 * combined2[i];
  }

  // ── Metrics (Ψ₁ primary + cross-species coupling) ──
  let stable = 0, excited = 0, Ek = 0, Ep = 0, sumAbs = 0, temporalChange = 0, spatialCorr = 0;
  let phaseSepCount = 0, crossCorr = 0;
  for (let i = 0; i < N; i++) {
    const v = combined[i], m = sub.momentum[i];
    if (Math.abs(v) < 5) stable++;
    if (Math.abs(v) > sub.theta) excited++;
    Ek += 0.5 * sub.mass[i] * m * m;
    Ep += 0.5 * sub.mass[i] * v * v;
    sumAbs += Math.abs(v);
    temporalChange += Math.abs(v - sub.prevCombined[i]);
    if (combined[i] * combined2[i] < 0) phaseSepCount++;
    crossCorr += combined[i] * combined2[i];
  }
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
  const avgPairs = N * 4.67;
  const spatialOrder = Math.min(1, Math.max(0, spatialCorr / (avgPairs * (meanAbs * meanAbs + 0.1)) * 0.5 + 0.5));
  const stability = Math.exp(-temporalRate * 2);
  const sig: InvariantSig = { meanAbs, energyRatio, spatialOrder, stability };

  const acc = sub.sigAcc;
  acc.meanAbs = acc.meanAbs * 0.95 + meanAbs * 0.05;
  acc.energyRatio = acc.energyRatio * 0.95 + energyRatio * 0.05;
  acc.spatialOrder = acc.spatialOrder * 0.95 + spatialOrder * 0.05;
  acc.stability = acc.stability * 0.95 + stability * 0.05;
  acc.count++;

  const structuredComplexity = spatialVariety * 0.35 + temporalRate * 0.25 + (edgeCells / N) * 0.25 + spatialOrder * 0.15;
  const invStability = stability * 0.5 + (1 - Math.abs(energyRatio - 0.5)) * 0.5;
  const persistence = Math.min(1, meanAbs / 5);

  // Cross-species coupling bonus: reward phase separation and non-trivial interactions
  const phaseSeparation = phaseSepCount / N;
  const crossCoupling = Math.min(1, Math.abs(crossCorr / N) / Math.max(meanAbs * meanAbs + 0.1, 0.1));
  const crossBonus = Math.min(0.07, Math.max(phaseSeparation * 0.12, crossCoupling * 0.09));

  // Step 2 — Intelligence metrics
  // predScore: how well slow memory tracks the current field (reward predictive accuracy)
  let predErr = 0;
  for (let i = 0; i < N; i++) predErr += Math.abs(combined[i] - sub.omegaSlow[i]);
  const predScore = Math.exp(-(predErr / N) / (meanAbs + 0.1));

  // homeostasisScore: reward stable field energy over time (anti-drift, set-point maintenance)
  sub.meanAbsHistory.push(meanAbs);
  if (sub.meanAbsHistory.length > 24) sub.meanAbsHistory.shift();
  let hmVar = 0;
  if (sub.meanAbsHistory.length >= 6) {
    const hmMean = sub.meanAbsHistory.reduce((a, b) => a + b, 0) / sub.meanAbsHistory.length;
    hmVar = sub.meanAbsHistory.reduce((s, v) => s + (v - hmMean) ** 2, 0) / sub.meanAbsHistory.length;
  }
  const homeostasisScore = Math.exp(-hmVar * 8);

  // Fitness: blend all dimensions (complexity + stability + persistence + coupling + intelligence)
  const fitness = structuredComplexity * 0.30 + invStability * 0.26 + persistence * 0.18
    + crossBonus + predScore * 0.13 + homeostasisScore * 0.09;

  sub.prevCombined.set(combined);
  sub.prevCombined2.set(combined2);
  let edSum = 0;
  for (let i = 0; i < N; i++) edSum += Math.abs(sub.obs[0][i] - sub.obs[NUM_OBS - 1][i]);

  return [
    { SI: (stable / N) * 100, ESR: (excited / N) * 100, ED: edSum / N,
      Ep, Ek, Et, meanSpeed: sub.momentum.reduce((s, v) => s + Math.abs(v), 0) / N,
      energyRatio, complexity: structuredComplexity, fitness, sig,
      phaseSeparation, crossCoupling, predScore, homeostasisScore },
    combined,
    combined2,
  ];
}

// ── Deterministic shadow step for Lyapunov exponent estimation (Benettin, 1980) ──
// Applies GP+NN physics WITHOUT stochastic noise to measure deterministic divergence.
// The real field's omega memory is shared (read-only) to keep the linearisation consistent.
function shadowStepField(shadow: Float32Array, psi2Mean: Float32Array, sub: SubLat): Float32Array {
  const next = new Float32Array(N);
  const lap  = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    let s = 0;
    for (const ni of NEIGHBORS[i]) s += shadow[ni] - shadow[i];
    lap[i] = s / Math.max(NEIGHBORS[i].length, 1);
  }
  for (let i = 0; i < N; i++) {
    const x1 = shadow[i] + OMEGA_K * sub.omegaMid[i];
    let gpPhi = 0, wSum = 0;
    for (let r = 0; r < sub.rules.length; r++) {
      const w = Math.max(0.01, sub.weights[r]);
      gpPhi += w * evalNode(sub.rules[r], x1, psi2Mean[i], sub.omegaFast[i], sub.omegaMid[i], sub.omegaSlow[i]);
      wSum += w;
    }
    gpPhi /= wSum;
    const nnPhi = evalNN(sub.nnWeights, [x1, psi2Mean[i], sub.omegaFast[i], sub.omegaMid[i], sub.omegaSlow[i], lap[i] / 4]);
    const phi      = 0.5 * gpPhi + 0.5 * nnPhi;
    const proposed = shadow[i] + sub.alpha * phi + NEIGHBOR_K * lap[i]; // no β·ξ noise
    const delta    = Math.max(-MAX_DELTA, Math.min(MAX_DELTA, proposed - shadow[i]));
    next[i] = Math.max(-20, Math.min(20, shadow[i] + delta));
  }
  return next;
}

function mutateSub(sub: SubLat): SubLat {
  const n = mkSubLat();
  n.alpha = Math.max(0.01, sub.alpha * (0.85 + Math.random() * 0.3));
  n.beta  = Math.max(0.01, sub.beta  * (0.85 + Math.random() * 0.3));
  n.gamma = Math.max(0.05, sub.gamma * (0.85 + Math.random() * 0.3));
  n.theta = sub.theta;
  n.rules = sub.rules.map(r => mutNode(r));
  n.weights = sub.weights.map(w => Math.max(0.01, w * (0.75 + Math.random() * 0.5)));
  if (Math.random() < 0.25 && n.rules.length < 3) { n.rules.push(mkNode()); n.weights.push(0.4 + Math.random() * 0.4); }
  if (n.rules.length > 3) { n.rules = n.rules.slice(0, 3); n.weights = n.weights.slice(0, 3); }
  n.rules2 = sub.rules2.map(r => mutNode(r));
  n.weights2 = sub.weights2.map(w => Math.max(0.01, w * (0.75 + Math.random() * 0.5)));
  if (Math.random() < 0.25 && n.rules2.length < 3) { n.rules2.push(mkNode()); n.weights2.push(0.4 + Math.random() * 0.4); }
  if (n.rules2.length > 3) { n.rules2 = n.rules2.slice(0, 3); n.weights2 = n.weights2.slice(0, 3); }
  // Step 1: mutate NN weights alongside GP trees
  n.nnWeights  = mutNN(sub.nnWeights);
  n.nnWeights2 = mutNN(sub.nnWeights2);
  return n;
}

// GP crossover: splice genes from two parents to produce a novel offspring
function crossoverSub(a: SubLat, b: SubLat): SubLat {
  const n = mkSubLat();
  n.alpha = Math.random() < 0.5 ? a.alpha : b.alpha;
  n.beta  = Math.random() < 0.5 ? a.beta  : b.beta;
  n.gamma = Math.random() < 0.5 ? a.gamma : b.gamma;
  n.theta = Math.random() < 0.5 ? a.theta : b.theta;
  const lenR = Math.max(a.rules.length, b.rules.length);
  n.rules   = Array.from({ length: lenR }, (_, i) => crossoverNode(a.rules[i] ?? mkNode(), b.rules[i] ?? mkNode()));
  n.weights = Array.from({ length: lenR }, (_, i) => Math.random() < 0.5 ? (a.weights[i] ?? 0.5) : (b.weights[i] ?? 0.5));
  const lenR2 = Math.max(a.rules2.length, b.rules2.length);
  n.rules2   = Array.from({ length: lenR2 }, (_, i) => crossoverNode(a.rules2[i] ?? mkNode(), b.rules2[i] ?? mkNode()));
  n.weights2 = Array.from({ length: lenR2 }, (_, i) => Math.random() < 0.5 ? (a.weights2[i] ?? 0.5) : (b.weights2[i] ?? 0.5));
  n.nnWeights  = mutNN(Math.random() < 0.5 ? a.nnWeights  : b.nnWeights);
  n.nnWeights2 = mutNN(Math.random() < 0.5 ? a.nnWeights2 : b.nnWeights2);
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
  obs: number[][];
  omega?: number[];          // legacy single omega (backward compat)
  omegaFast?: number[]; omegaMid?: number[]; omegaSlow?: number[];
  rules: PN[]; weights: number[];
  nnWeights?: NNWeights;
  obs2?: number[][];
  omega2Fast?: number[]; omega2Mid?: number[]; omega2Slow?: number[];
  rules2?: PN[]; weights2?: number[];
  nnWeights2?: NNWeights;
  mass: number[]; momentum: number[]; momentum2?: number[];
  prevCombined: number[]; prevCombined2?: number[];
  sigAcc: SigAcc;
  meanAbsHistory?: number[];
}

interface SavedSession {
  latticeSize?: number;
  universeRef: number;
  tickRef: number;
  lastObserveTick?: number;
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
  barrier?: SavedBarrier;
  weather?: SavedWeather;
  patterns?: SavedPatterns;
  chronicle?: UniverseRecord[];
  seenFormulas?: [string, number][];
}

interface DiscoveredLaw {
  sig: InvariantSig;
  label: string;
  matchCount: number;
  confidence: number;          // statistical confidence 0–1
  sigSamples: InvariantSig[];  // all matching signatures for variance tracking
  firstUniverse: number;
  lastUniverse: number;
  confirmedRules: string[]; // descNode of rules that produce this invariant
}

interface UniverseRecord {
  num: number;
  lifetimeTicks: number;
  generations: number;
  peakFitness: number;
  peakComplexity: number;
  bestFormula: string;
  peakLaws: number;
  revivals: number;
  totalEvents: number;
  endedAt: number; // wall clock ms
  phaseTransitions?: number;  // χ-spike phase transitions detected this epoch
  peakLyapunov?: number;      // most extreme λ₁ value seen (signed; >0 = chaotic)
}

function mergeLegacy(existing: LegacyRule[], incoming: LegacyRule[]): LegacyRule[] {
  const all = [...existing, ...incoming];
  all.sort((a, b) => b.fitness - a.fitness);
  const seen = new Set<string>(); const deduped: LegacyRule[] = [];
  for (const lr of all) { const key = descNode(lr.rule); if (!seen.has(key)) { seen.add(key); deduped.push(lr); } }
  return deduped.slice(0, MAX_LEGACY);
}

// Statistical confidence: match count × cluster tightness (fraction within threshold)
function lawConfidence(samples: InvariantSig[], centroid: InvariantSig, matchCount: number): number {
  if (matchCount < 1 || samples.length === 0) return 0;
  const meanDist = samples.reduce((s, x) => s + sigDistance(x, centroid), 0) / samples.length;
  const tightness = Math.max(0, 1 - meanDist / SIG_THRESHOLD);
  const matchFactor = 1 - Math.exp(-0.7 * matchCount);
  return Math.min(0.999, matchFactor * (0.35 + 0.65 * tightness));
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
        if (!existingLaw.sigSamples) existingLaw.sigSamples = [];
        existingLaw.sigSamples.push(incoming.sig);
        existingLaw.confidence = lawConfidence(existingLaw.sigSamples, existingLaw.sig, existingLaw.matchCount);
        const k = descNode(incoming.rule);
        if (!existingLaw.confirmedRules.includes(k)) existingLaw.confirmedRules.push(k);
      } else if (updated.length < MAX_LAWS) {
        const initSamples: InvariantSig[] = [prev.sig, incoming.sig];
        updated.push({
          sig: incoming.sig,
          label: sigLabel(incoming.sig),
          matchCount: 1,
          confidence: lawConfidence(initSamples, incoming.sig, 1),
          sigSamples: initSamples,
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
  pivot: THREE.Group;
}

const _color = new THREE.Color();
const _mat = new THREE.Matrix4();
const _pos = new THREE.Vector3();
const _quat = new THREE.Quaternion();
const _scale = new THREE.Vector3();

function updateScene(ctx: ThreeCtx, state: Float32Array, state2: Float32Array, rotY: number, agents?: Agent[]) {
  const { mesh, pivot, renderer, scene, camera } = ctx;
  for (let i = 0; i < N; i++) {
    const v  = state[i];
    const v2 = state2[i];
    const intensity  = Math.min(1, Math.abs(v)  / 8);
    const intensity2 = Math.min(1, Math.abs(v2) / 8);
    const totalInt = Math.max(intensity, intensity2);
    const s = totalInt < 0.04 ? 0 : 0.18 + totalInt * 0.72;
    const xi = Math.floor(i / (S * S));
    const yi = Math.floor((i % (S * S)) / S);
    const zi = i % S;
    _pos.set(xi - OFFSET, yi - OFFSET, zi - OFFSET);
    _scale.set(s, s, s);
    _mat.compose(_pos, _quat, _scale);
    mesh.setMatrixAt(i, _mat);
    const baseHue = ((xi * 0.27 + yi * 0.41 + zi * 0.17) % 1 + 1) % 1;
    // Ψ₁: warm (orange/red) vs cool (cyan/blue) by sign
    const psi1Bias = v  > 0 ? 0.04 : 0.60;
    // Ψ₂: green vs purple — distinct palette so two-species regions show as mixed color
    const psi2Bias = v2 > 0 ? 0.33 : 0.78;
    const denom = intensity + intensity2 + 1e-6;
    const mixedBias = (psi1Bias * intensity + psi2Bias * intensity2) / denom;
    const hue = (baseHue * (1 - totalInt * 0.72) + mixedBias * (totalInt * 0.72)) % 1;
    const sat = 0.55 + totalInt * 0.45;
    const light = 0.32 + totalInt * 0.45;
    _color.setHSL(hue, sat, light);
    mesh.setColorAt(i, _color);
  }
  mesh.instanceMatrix.needsUpdate = true;
  if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  // Step 4: highlight agent cells with bright white-yellow (overwrite their cube color)
  if (agents && agents.length > 0) {
    for (const ag of agents) {
      const idx = ag.x * S * S + ag.y * S + ag.z;
      if (idx >= 0 && idx < N) {
        _color.setHSL(0.14, 1.0, 0.75 + Math.min(0.2, ag.energy / 50));
        mesh.setColorAt(idx, _color);
        // Scale slightly larger so agents are visually distinct
        mesh.getMatrixAt(idx, _mat);
        _mat.decompose(_pos, _quat, _scale);
        _scale.set(0.92, 0.92, 0.92);
        _mat.compose(_pos, _quat, _scale);
        mesh.setMatrixAt(idx, _mat);
      }
    }
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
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
    const pivot = new THREE.Group();
    pivot.add(mesh);
    scene.add(pivot);
    return { renderer, scene, camera, mesh, pivot };
  } catch { return null; }
}

// ===================== 2D ISOMETRIC FALLBACK =====================
function drawLattice2D(canvas: HTMLCanvasElement, state: Float32Array, state2: Float32Array, agents?: Agent[]) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.fillStyle = "#02020f";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  const DISP_STEP = S > 20 ? 2 : 1; // subsample large grids to keep visual density of 16³
  const dispS = Math.ceil(S / DISP_STEP);
  const TW = Math.floor(canvas.width / (dispS * 2.8));
  const TH = Math.floor(TW * 0.55);
  const cx = canvas.width / 2;
  const cy = canvas.height * 0.56;
  type Cell = { ix: number; iy: number; iz: number; val: number; val2: number; depth: number };
  const cells: Cell[] = [];
  for (let x = 0; x < S; x += DISP_STEP) for (let y = 0; y < S; y += DISP_STEP) for (let z = 0; z < S; z += DISP_STEP) {
    const idx = x * S * S + y * S + z;
    const val = state[idx], val2 = state2[idx];
    if (Math.abs(val) > 0.15 || Math.abs(val2) > 0.15)
      cells.push({ ix: x / DISP_STEP, iy: y / DISP_STEP, iz: z / DISP_STEP, val, val2, depth: x + z - y });
  }
  cells.sort((a, b) => a.depth - b.depth);
  for (const { ix, iy, iz, val, val2 } of cells) {
    const px = cx + (ix - iz) * TW;
    const py = cy + (ix + iz) * TH * 0.5 - iy * TH;
    const int1 = Math.min(1, Math.abs(val)  / 5);
    const int2 = Math.min(1, Math.abs(val2) / 5);
    const intensity = Math.max(int1, int2);
    const alpha = 0.5 + intensity * 0.5;
    const bright = Math.floor(120 + intensity * 135);
    const baseHue = ((ix * 0.27 + iy * 0.41 + iz * 0.17) % 1 + 1) % 1;
    const psi1H = (val  > 0 ? 15  : 200) / 360;
    const psi2H = (val2 > 0 ? 120 : 280) / 360;
    const denom = int1 + int2 + 1e-6;
    const mixedH = (psi1H * int1 + psi2H * int2) / denom;
    const h = Math.floor((baseHue * (1 - intensity * 0.7) + mixedH * (intensity * 0.7)) * 360) % 360;
    ctx.beginPath();
    ctx.moveTo(px, py - TH * 0.5); ctx.lineTo(px + TW * 0.88, py);
    ctx.lineTo(px, py + TH * 0.5); ctx.lineTo(px - TW * 0.88, py);
    ctx.closePath();
    ctx.fillStyle = `hsla(${h},${Math.floor(55 + intensity * 45)}%,${Math.floor(32 + intensity * 45)}%,${alpha})`;
    ctx.fill();
    ctx.strokeStyle = `rgba(${bright},${bright},${bright},0.06)`; ctx.lineWidth = 0.5; ctx.stroke();
  }
  // Step 4: draw agents as bright dots on the 2D view
  if (agents && agents.length > 0) {
    const cx2 = canvas.width / 2, cy2 = canvas.height / 2;
    const TW2 = 14, TH2 = 8;
    for (const ag of agents) {
      const px = cx2 + (ag.x - ag.z) * TW2;
      const py = cy2 + (ag.x + ag.z) * TH2 * 0.5 - ag.y * TH2;
      ctx.beginPath();
      ctx.arc(px, py, 3.5, 0, Math.PI * 2);
      ctx.fillStyle = `hsla(50,100%,70%,0.9)`;
      ctx.fill();
      ctx.strokeStyle = "#fff"; ctx.lineWidth = 1; ctx.stroke();
    }
  }
}

function serializeSubLat(sub: SubLat): SavedSubLat {
  return {
    alpha: sub.alpha, beta: sub.beta, gamma: sub.gamma, theta: sub.theta,
    obs: sub.obs.map(o => Array.from(o)),
    omegaFast: Array.from(sub.omegaFast),
    omegaMid:  Array.from(sub.omegaMid),
    omegaSlow: Array.from(sub.omegaSlow),
    rules: sub.rules, weights: [...sub.weights],
    nnWeights: sub.nnWeights,
    obs2: sub.obs2.map(o => Array.from(o)),
    omega2Fast: Array.from(sub.omega2Fast),
    omega2Mid:  Array.from(sub.omega2Mid),
    omega2Slow: Array.from(sub.omega2Slow),
    rules2: sub.rules2, weights2: [...sub.weights2],
    nnWeights2: sub.nnWeights2,
    mass: Array.from(sub.mass),
    momentum: Array.from(sub.momentum),
    momentum2: Array.from(sub.momentum2),
    prevCombined: Array.from(sub.prevCombined),
    prevCombined2: Array.from(sub.prevCombined2),
    sigAcc: { ...sub.sigAcc },
    meanAbsHistory: [...sub.meanAbsHistory],
  };
}

function reviveSubLat(saved: SavedSubLat): SubLat {
  const sz = saved.obs[0].length;
  const legacy = (saved as { omega?: number[] }).omega;
  const omegaFast = saved.omegaFast ? Float32Array.from(saved.omegaFast) : new Float32Array(sz);
  const omegaMid  = saved.omegaMid  ? Float32Array.from(saved.omegaMid)  : (legacy ? Float32Array.from(legacy) : new Float32Array(sz));
  const omegaSlow = saved.omegaSlow ? Float32Array.from(saved.omegaSlow) : (legacy ? Float32Array.from(legacy) : new Float32Array(sz));
  const obs2 = saved.obs2
    ? saved.obs2.map(o => Float32Array.from(o))
    : Array.from({ length: NUM_OBS }, () => { const a = new Float32Array(sz); for (let i = 0; i < sz; i++) a[i] = (Math.random() * 2 - 1) * 0.5; return a; });
  return {
    alpha: saved.alpha, beta: saved.beta, gamma: saved.gamma, theta: saved.theta,
    obs: saved.obs.map(o => Float32Array.from(o)),
    omegaFast, omegaMid, omegaSlow,
    rules: saved.rules, weights: saved.weights,
    nnWeights:  saved.nnWeights  ?? mkNN(),
    obs2,
    omega2Fast: saved.omega2Fast ? Float32Array.from(saved.omega2Fast) : new Float32Array(sz),
    omega2Mid:  saved.omega2Mid  ? Float32Array.from(saved.omega2Mid)  : new Float32Array(sz),
    omega2Slow: saved.omega2Slow ? Float32Array.from(saved.omega2Slow) : new Float32Array(sz),
    rules2:   saved.rules2   ?? [mkNode(), mkNode()],
    weights2: saved.weights2 ?? [0.8, 0.5],
    nnWeights2: saved.nnWeights2 ?? mkNN(),
    mass: Float32Array.from(saved.mass),
    momentum:  Float32Array.from(saved.momentum),
    momentum2: saved.momentum2 ? Float32Array.from(saved.momentum2) : new Float32Array(sz),
    prevCombined:  Float32Array.from(saved.prevCombined),
    prevCombined2: saved.prevCombined2 ? Float32Array.from(saved.prevCombined2) : new Float32Array(sz),
    sigAcc: saved.sigAcc,
    meanAbsHistory: saved.meanAbsHistory ?? [],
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

// ===================== MULTI-METRIC SPARKLINE =====================
function MultiSparkLine({ fitness, complexity, stability }: {
  fitness: number[]; complexity: number[]; stability: number[];
}) {
  const all = [...fitness, ...complexity, ...stability];
  if (all.length < 3) return (
    <p className="text-[10px] text-gray-600 text-center py-2">Run more universes to see the trend</p>
  );
  const W = 400, H = 60, pad = 6;
  const gMin = Math.min(...all);
  const gMax = Math.max(...all, gMin + 0.01);
  const n = Math.max(fitness.length, complexity.length, stability.length);

  const toXY = (arr: number[], i: number): [number, number] => {
    const x = pad + (arr.length <= 1 ? 0 : (i / (arr.length - 1))) * (W - pad * 2);
    const y = H - pad - 12 - ((arr[i] - gMin) / (gMax - gMin)) * (H - pad * 2 - 12);
    return [x, y];
  };
  const mkPts = (arr: number[]) =>
    arr.map((_, i) => toXY(arr, i).map(v => v.toFixed(1)).join(",")).join(" ");
  const lastLabel = (arr: number[], color: string, dy = 0) => {
    if (!arr.length) return null;
    const [lx, ly] = toXY(arr, arr.length - 1);
    return (
      <text x={Math.min(lx + 4, W - 26)} y={ly + dy} fontSize="7" fill={color}>
        {(arr[arr.length - 1] * 100).toFixed(0)}%
      </text>
    );
  };

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full" style={{ height: H }}>
      {/* Legend */}
      <text x={pad}      y={pad + 6} fontSize="7" fill="#34d399">■ fitness</text>
      <text x={pad + 44} y={pad + 6} fontSize="7" fill="#a78bfa">■ complexity</text>
      <text x={pad + 102} y={pad + 6} fontSize="7" fill="#67e8f9">■ stability</text>
      <text x={W - pad}  y={pad + 6} fontSize="7" fill="#4b5563" textAnchor="end">U{n}</text>
      {/* Series */}
      {fitness.length    >= 2 && <polyline points={mkPts(fitness)}    fill="none" stroke="#34d399" strokeWidth="1.5" strokeLinejoin="round" />}
      {complexity.length >= 2 && <polyline points={mkPts(complexity)} fill="none" stroke="#a78bfa" strokeWidth="1.5" strokeLinejoin="round" />}
      {stability.length  >= 2 && <polyline points={mkPts(stability)}  fill="none" stroke="#67e8f9" strokeWidth="1.5" strokeLinejoin="round" />}
      {/* End-point dots */}
      {fitness.length    > 0 && (() => { const [x, y] = toXY(fitness,    fitness.length - 1);    return <circle cx={x} cy={y} r="2.5" fill="#34d399" />; })()}
      {complexity.length > 0 && (() => { const [x, y] = toXY(complexity, complexity.length - 1); return <circle cx={x} cy={y} r="2.5" fill="#a78bfa" />; })()}
      {stability.length  > 0 && (() => { const [x, y] = toXY(stability,  stability.length - 1);  return <circle cx={x} cy={y} r="2.5" fill="#67e8f9" />; })()}
      {lastLabel(fitness,    "#34d399",  0)}
      {lastLabel(complexity, "#a78bfa",  8)}
      {lastLabel(stability,  "#67e8f9", -6)}
      <text x={pad} y={H - 1} fontSize="7" fill="#4b5563">U1</text>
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
  events?: { t: number; type: string; description: string }[];
  // Sign-crossing barrier
  barrierAMean?: number; barrierBMean?: number; barrierCross?: number; barrierFlips?: number;
  // Weather + patterns
  weatherActive?: number; weatherKinds?: string[];
  stableCells?: number; oldestAge?: number; longestStreak?: number;
  newBursts?: number; noveltyDrought?: number;
  // Multi-rule blend
  ruleFormulas?: string[]; ruleFitnesses?: number[]; ruleWeights?: number[][];
  // Cross-species coupling (Ψ₂)
  psi2Phase?: number;   // phase separation fraction (0=mixed, 1=fully separated)
  psi2Cross?: number;   // cross-species coupling strength
  // Universe progress
  ticksRemaining?: number;
  universeProgress?: number; // 0–1
  // Step 1: NN Physics
  nnBlend?: number;     // always 0.5 (for display)
  // Step 2: Intelligence fitness
  predScore?: number;
  homeostasisScore?: number;
  // Step 4: Agents
  agentCount?: number;
  agentOldest?: number;
  agentLineages?: number;
  chiValue?: number;  // current susceptibility χ = Var(|field|) / Mean|field|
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

// ===================== TRAINING DATASET PANEL =====================
function LawScatterPlot({ confirmed, candidates }: { confirmed: DiscoveredLaw[]; candidates: DiscoveredLaw[] }) {
  const W = 320, H = 200, pad = 30;
  const all = [...confirmed, ...candidates];
  if (all.length === 0) return null;
  const toX = (v: number) => pad + v * (W - pad * 2);
  const toY = (v: number) => H - pad - v * (H - pad * 2);
  const erColor = (er: number) => `hsl(${Math.round((0.65 - er * 0.57) * 360)},80%,60%)`;
  return (
    <div className="mt-3 bg-gray-950/80 border border-emerald-900/40 rounded-xl p-2">
      <p className="text-[10px] text-gray-500 font-mono mb-1 pl-1">Law map · stability × spatial order · color = energy ratio</p>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" style={{ height: H }}>
        {[0, 0.25, 0.5, 0.75, 1].map(v => (
          <g key={v}>
            <line x1={pad} y1={toY(v)} x2={W - pad} y2={toY(v)} stroke="#1f2937" strokeWidth="1" />
            <line x1={toX(v)} y1={pad} x2={toX(v)} y2={H - pad} stroke="#1f2937" strokeWidth="1" />
          </g>
        ))}
        <text x={W / 2} y={H - 2} textAnchor="middle" fontSize="8" fill="#4b5563">stability →</text>
        <text x={8} y={H / 2} textAnchor="middle" fontSize="8" fill="#4b5563" transform={`rotate(-90,8,${H / 2})`}>spatial order →</text>
        {[0, 0.5, 1].map(v => (
          <g key={v}>
            <text x={toX(v)} y={H - pad + 10} textAnchor="middle" fontSize="7" fill="#6b7280">{v.toFixed(1)}</text>
            <text x={pad - 4} y={toY(v) + 3} textAnchor="end" fontSize="7" fill="#6b7280">{v.toFixed(1)}</text>
          </g>
        ))}
        <text x={toX(0.87)} y={toY(0.87) - 6} textAnchor="middle" fontSize="7" fill="#34d399" opacity="0.4">Crystal</text>
        <text x={toX(0.87)} y={toY(0.18) - 6} textAnchor="middle" fontSize="7" fill="#f97316" opacity="0.4">Wave</text>
        <text x={toX(0.13)} y={toY(0.87) - 6} textAnchor="middle" fontSize="7" fill="#818cf8" opacity="0.4">Plasma</text>
        <text x={toX(0.13)} y={toY(0.18) - 6} textAnchor="middle" fontSize="7" fill="#f87171" opacity="0.4">Chaos</text>
        {candidates.map((law, i) => (
          <circle key={`c${i}`} cx={toX(law.sig.stability)} cy={toY(law.sig.spatialOrder)}
            r={3 + law.matchCount} fill={erColor(law.sig.energyRatio)} opacity="0.35"
            stroke="#6b7280" strokeWidth="1" />
        ))}
        {confirmed.map((law, i) => (
          <g key={`l${i}`}>
            <circle cx={toX(law.sig.stability)} cy={toY(law.sig.spatialOrder)}
              r={5 + Math.min(law.matchCount * 1.2, 10)}
              fill={erColor(law.sig.energyRatio)} opacity="0.9"
              stroke="#34d399" strokeWidth="1.5" />
            <text x={toX(law.sig.stability)} y={toY(law.sig.spatialOrder) - 7 - Math.min(law.matchCount * 1.2, 10)}
              textAnchor="middle" fontSize="7" fill="#6ee7b7">{law.label.replace(" Law", "")}</text>
          </g>
        ))}
        <defs>
          <linearGradient id="erGrad2" x1="0" y1="0" x2="1" y2="0">
            <stop offset="0%" stopColor="hsl(234,80%,60%)" />
            <stop offset="100%" stopColor="hsl(29,80%,60%)" />
          </linearGradient>
        </defs>
        <rect x={W - pad - 56} y={pad - 8} width={56} height={5} rx="2" fill="url(#erGrad2)" />
        <text x={W - pad - 56} y={pad - 10} fontSize="6" fill="#6b7280">kin. low</text>
        <text x={W - pad} y={pad - 10} fontSize="6" fill="#6b7280" textAnchor="end">kin. high</text>
      </svg>
    </div>
  );
}

function TrainingDatasetPanel() {
  const [stats, setStats] = useState<{
    total: number; universes: number; avgFitness: number;
    avgComplexity: number; maxLaws: number; maxAgents: number;
    avgPhaseSep?: number; avgPredScore?: number; avgHomeostasis?: number; approxTokens?: number;
  } | null>(null);
  const [error, setError] = useState(false);

  useEffect(() => {
    const load = () =>
      fetch("/api/observations/stats")
        .then(r => r.json())
        .then(setStats)
        .catch(() => setError(true));
    load();
    const id = setInterval(load, 30_000);
    return () => clearInterval(id);
  }, []);

  return (
    <div className="mt-3 p-3 bg-gray-900/60 border border-fuchsia-900/50 rounded-lg">
      <div className="text-[10px] text-fuchsia-400 uppercase tracking-wider mb-2 font-semibold flex items-center justify-between">
        <span>⬡ Training Dataset · logged observations</span>
        {stats && stats.total > 0 && (
          <div className="flex gap-1">
            <button
              onClick={() => window.open("/api/observations/export?format=jsonl", "_blank")}
              className="text-[9px] px-2 py-0.5 bg-fuchsia-950/60 border border-fuchsia-700/60 hover:border-fuchsia-400 text-fuchsia-300 rounded transition-all normal-case font-normal"
            >↓ JSONL</button>
            <button
              onClick={() => window.open("/api/observations/export?format=csv", "_blank")}
              className="text-[9px] px-2 py-0.5 bg-violet-950/60 border border-violet-700/60 hover:border-violet-400 text-violet-300 rounded transition-all normal-case font-normal"
            >↓ CSV</button>
          </div>
        )}
      </div>
      {error ? (
        <p className="text-[10px] text-gray-600">Could not reach API</p>
      ) : !stats ? (
        <p className="text-[10px] text-gray-600">Loading…</p>
      ) : stats.total === 0 ? (
        <p className="text-[10px] text-gray-600">No observations yet — first entry logs after 80 ticks</p>
      ) : (
        <>
          <div className="grid grid-cols-3 gap-2 mb-2">
            <Pill label="Observations" value={String(stats.total)}       color="text-fuchsia-300" />
            <Pill label="Universes"    value={String(stats.universes)}   color="text-violet-300" />
            <Pill label="Max laws"     value={String(stats.maxLaws)}     color="text-amber-300" />
          </div>
          <div className="grid grid-cols-3 gap-2 mb-2">
            <Pill label="Avg fitness"    value={`${(stats.avgFitness * 100).toFixed(1)}%`}    color="text-teal-300" />
            <Pill label="Avg complexity" value={`${(stats.avgComplexity * 100).toFixed(1)}%`} color="text-sky-300" />
            {stats.approxTokens != null && (
              <Pill label="~Tokens" value={stats.approxTokens > 1000 ? `${(stats.approxTokens / 1000).toFixed(1)}k` : String(stats.approxTokens)} color="text-gray-400" />
            )}
          </div>
          {(stats.avgPhaseSep != null || stats.avgPredScore != null) && (
            <div className="grid grid-cols-3 gap-2 mb-2">
              {stats.avgPhaseSep != null && <Pill label="Avg phase sep" value={`${(stats.avgPhaseSep * 100).toFixed(1)}%`} color="text-indigo-300" />}
              {stats.avgPredScore != null && <Pill label="Avg pred score" value={`${(stats.avgPredScore * 100).toFixed(1)}%`} color="text-cyan-300" />}
              {stats.avgHomeostasis != null && <Pill label="Avg homeo" value={`${(stats.avgHomeostasis * 100).toFixed(1)}%`} color="text-rose-300" />}
            </div>
          )}
          <div className="text-[9px] text-gray-600 leading-relaxed">
            Every LLM observation is stored with its full metric context.
            Export as JSONL (fine-tune format) or CSV (analysis) to build a model on this universe.
            {stats.total >= 100 && (
              <span className="text-fuchsia-400 ml-1">
                ◈ {stats.total} samples — enough for a first fine-tune run.
              </span>
            )}
          </div>
        </>
      )}
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════════════
// ENSEMBLE CALIBRATION — 8 independent seeds, mean ± std for every metric
// ═══════════════════════════════════════════════════════════════════════════
const ENS_SEEDS  = 8;
const ENS_TICKS  = 150; // ticks per seed
const ENS_WARMUP = 50;  // initial ticks discarded as transient

interface EnsembleResult {
  n: number; ticks: number;
  lambda1: [number, number];
  xi:      [number, number];
  hp:      [number, number];
  ccrit:   [number, number];
  dEff:    [number, number];
}

function runOneSeed(seed: number): { lambda1: number; xi: number; hp: number; ccrit: number; dEff: number } {
  // Reproducible LCG RNG — avoids Math.random() cross-seed correlation
  let rng = (seed + 1) * 1664525 + 1013904223;
  const rand = () => { rng = ((rng * 1664525 + 1013904223) | 0) >>> 0; return rng / 0x100000000; };
  const siz = S, S2 = siz * siz;
  const field = new Float32Array(N);
  const omega = new Float32Array(N);
  const shadow = new Float32Array(N);
  const shadowOmega = new Float32Array(N);
  for (let i = 0; i < N; i++) field[i]  = (rand() - 0.5) * 2;
  for (let i = 0; i < N; i++) shadow[i] = field[i] + LYAP_EPSILON * (rand() * 2 - 1);

  // Canonical tanh field step (no GP, no agents) — captures baseline dynamics
  const step = (f: Float32Array, om: Float32Array): Float32Array => {
    const nxt = new Float32Array(N);
    for (let x = 0; x < siz; x++) for (let y = 0; y < siz; y++) for (let z = 0; z < siz; z++) {
      const i = x * S2 + y * siz + z, v = f[i];
      const lap = (
        f[((x+1)%siz)*S2+y*siz+z] + f[((x-1+siz)%siz)*S2+y*siz+z] +
        f[x*S2+((y+1)%siz)*siz+z] + f[x*S2+((y-1+siz)%siz)*siz+z] +
        f[x*S2+y*siz+(z+1)%siz]   + f[x*S2+y*siz+(z-1+siz)%siz]
      ) / 6 - v;
      nxt[i] = Math.tanh(0.9 * v + 0.3 * lap + 0.15 * om[i]);
    }
    for (let i = 0; i < N; i++) om[i] = 0.75 * om[i] + 0.25 * nxt[i];
    return nxt;
  };

  let lyapSum = 0, lyapCnt = 0;
  const meanHist: number[] = [];
  const quadHist: number[][] = [];

  for (let t = 0; t < ENS_TICKS; t++) {
    const nxtField  = step(field,  omega);
    const nxtShadow = step(shadow, shadowOmega);
    field.set(nxtField); shadow.set(nxtShadow);

    if (t >= ENS_WARMUP) {
      let d2 = 0;
      for (let i = 0; i < N; i++) { const dv = shadow[i] - field[i]; d2 += dv * dv; }
      const d = Math.sqrt(d2 / N);
      if (d > 1e-12 && isFinite(d) && d < 1e3) {
        lyapSum += Math.log(d / LYAP_EPSILON); lyapCnt++;
        const sc = LYAP_EPSILON / d;
        for (let i = 0; i < N; i++) shadow[i] = field[i] + (shadow[i] - field[i]) * sc;
      } else {
        for (let i = 0; i < N; i++) shadow[i] = field[i] + LYAP_EPSILON * (rand() * 2 - 1);
      }
      let sum = 0; for (let i = 0; i < N; i++) sum += field[i];
      meanHist.push(sum / N); if (meanHist.length > PERM_BUF) meanHist.shift();
      quadHist.push(quadrantMeans(field, siz)); if (quadHist.length > TRENT_BUF) quadHist.shift();
    }
  }

  const l1 = lyapCnt > 0 ? lyapSum / lyapCnt : 0;
  const hp = meanHist.length >= PERM_M ? permEntropyHP(meanHist, PERM_M) : 0.5;
  const xi = spatialCorrLength(field, siz);
  const de = quadHist.length >= 4 ? effectiveDim(quadHist) : 1;
  const cc = criticalityIndex(l1, hp, xi, 1.0);
  return { lambda1: l1, xi, hp, ccrit: cc, dEff: de };
}

function aggregateEnsemble(
  results: { lambda1: number; xi: number; hp: number; ccrit: number; dEff: number }[]
): EnsembleResult {
  const n = results.length;
  const ms = (key: 'lambda1' | 'xi' | 'hp' | 'ccrit' | 'dEff'): [number, number] => {
    const vals = results.map(r => r[key]);
    const mean = vals.reduce((a, b) => a + b, 0) / n;
    const std  = Math.sqrt(vals.reduce((s, v) => s + (v - mean) ** 2, 0) / Math.max(1, n - 1));
    return [mean, std];
  };
  return {
    n, ticks: ENS_TICKS - ENS_WARMUP,
    lambda1: ms('lambda1'), xi: ms('xi'), hp: ms('hp'), ccrit: ms('ccrit'), dEff: ms('dEff'),
  };
}

// ===================== MAIN COMPONENT =====================
export default function UniverseSimulation() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const threeRef = useRef<ThreeCtx | null>(null);
  const rotYRef = useRef(0);
  const dragRef = useRef<{ active: boolean; lastX: number; lastY: number }>({ active: false, lastX: 0, lastY: 0 });
  const pitchRef = useRef(0.28);

  const runningRef = useRef(true);
  const speedRef = useRef(1);
  const [speed, setSpeed] = useState(1);
  const tickRef = useRef(0);
  const genRef = useRef(0);
  const universeRef = useRef(0);
  const frameRef = useRef(0);
  const popRef = useRef<SubLat[]>([]);
  const fitnessScoresRef = useRef<number[]>([]);
  const combinedRef = useRef<Float32Array>(new Float32Array(N));
  const combined2Ref = useRef<Float32Array>(new Float32Array(N));
  const legacyRef = useRef<LegacyRule[]>([]);
  const discoveredLawsRef = useRef<DiscoveredLaw[]>([]);
  const bestFitnessRef = useRef(0);
  const bestRuleRef = useRef<PN>(mkNode());
  const bestWeightsRef = useRef<number[]>([1]);
  const bestSigRef = useRef<InvariantSig>({ meanAbs: 0, energyRatio: 0.5, spatialOrder: 0.5, stability: 0.5 });
  const lowEnergyRef = useRef(0);
  const revivalsRef = useRef(0);
  const eventsRef = useRef<{ t: number; type: string; description: string }[]>([]);
  const chronicleRef = useRef<UniverseRecord[]>([]);
  const seenFormulasRef = useRef<Map<string, number>>(new Map());
  const universePeakFitnessRef = useRef(0);
  const universePeakComplexityRef = useRef(0);
  const universePeakStabilityRef = useRef(0);
  const universeBestFormulaRef = useRef("");
  const barrierRef = useRef<BarrierField | null>(null);
  const barrierCanvasRef = useRef<HTMLCanvasElement>(null);
  const weatherRef = useRef<WeatherSystem | null>(null);
  const patternsRef = useRef<PatternDetector | null>(null);
  // Step 4: Agents
  const agentsRef = useRef<Agent[]>([]);
  // Step 3: LLM Observer
  const lastObserveTickRef = useRef(0);
  const observerLoadingRef = useRef(false); // ref so animation loop always sees current value
  // Predictor NN
  const predNNRef       = useRef<PredNN>(initPredNN());
  const predBufferRef   = useRef<Array<[number[], number[]]>>([]);
  const predLastVecRef  = useRef<number[] | null>(null);
  const predLastTickRef = useRef(0);
  const predLossHistRef = useRef<number[]>([]);
  // ── Lyapunov exponent estimation ──
  const lyapShadowRef  = useRef<Float32Array | null>(null);
  const lyapSumRef     = useRef(0);
  const lyapCountRef   = useRef(0);
  const lyapBestIdxRef = useRef(-1);
  const [lyapunov, setLyapunov] = useState<number | null>(null);
  // ── Pareto GP: per-sublat EMA objectives (fitness tracked separately in fitnessScoresRef) ──
  const complexityScoresRef = useRef<number[]>(new Array(POP_SIZE).fill(0));
  const noveltyScoresRef    = useRef<number[]>(new Array(POP_SIZE).fill(0));
  // ── Phase transition detector ──
  const chiHistRef         = useRef<number[]>([]);
  const phaseTransCountRef = useRef(0);
  const lyapPeakRef        = useRef(0); // most extreme λ₁ seen this epoch (signed)
  // ── Permutation entropy H_p (Bandt-Pompe 2002) ──
  const fieldMeanHistRef   = useRef<number[]>([]);
  const [permEnt, setPermEnt] = useState<number | null>(null);
  // ── Spatial correlation length ξ ──
  const [corrLength, setCorrLength] = useState<number | null>(null);
  // Mirror refs for criticality index (avoid stale closure in tick loop)
  const corrLengthRef  = useRef<number | null>(null);
  const permEntRef     = useRef<number | null>(null);
  // ── Quadrant history (transfer entropy + effective dimensionality) ──
  const quadHistRef    = useRef<number[][]>([]);
  // ── Lyapunov spectrum (λ₂, λ₃ — Benettin GSO vectors) ──
  const lyapS2Ref      = useRef<Float32Array | null>(null);
  const lyapS3Ref      = useRef<Float32Array | null>(null);
  const lyapSum2Ref    = useRef(0);
  const lyapSum3Ref    = useRef(0);
  const lyapCnt2Ref    = useRef(0);
  // ── Derived composite observables ──
  const [critIdx,   setCritIdx]   = useState<number | null>(null);
  const [transfEnt, setTransfEnt] = useState<{ src: number; dst: number; bits: number; asymm: number } | null>(null);
  const [dEff,      setDEff]      = useState<number | null>(null);
  const [ksEntropy, setKsEntropy] = useState<number | null>(null);
  const [ensResult,  setEnsResult]  = useState<EnsembleResult | null>(null);
  const [ensRunning, setEnsRunning] = useState(false);
  const [ensProgress, setEnsProgress] = useState(0);

  const [running, setRunning] = useState(true);
  const [observerText, setObserverText] = useState<string>("");
  const [observerPrediction, setObserverPrediction] = useState<string>("");
  const lastLLMPredictionRef = useRef<string>("");
  const lastPredTickRef = useRef<number>(0);
  const [observerLoading, setObserverLoading] = useState(false);
  const [predStats, setPredStats] = useState<{
    loss: number; samples: number; prediction: number[]; current: number[];
  } | null>(null);
  const [showIntro, setShowIntro] = useState(() => {
    try { return localStorage.getItem("yunabi_seen_intro_v1") !== "1"; } catch { return true; }
  });
  const [copied, setCopied] = useState(false);
  const [showLibrary, setShowLibrary] = useState(false);
  const [showPresets, setShowPresets] = useState(false);
  const [showLaws, setShowLaws] = useState(false);
  const [injectFlash, setInjectFlash] = useState(false);
  const [showChronicle, setShowChronicle] = useState(false);
  const [showAbout, setShowAbout] = useState(false);
  const [showBenchmark, setShowBenchmark] = useState(false);
  // Benchmark state
  const [benchTarget, setBenchTarget]           = useState<BenchTargetKey>("logistic");
  const [benchRunning, setBenchRunning]         = useState(false);
  const [benchEpoch, setBenchEpoch]             = useState(0);
  const [benchCurveMemOn, setBenchCurveMemOn]   = useState<number[]>([]);
  const [benchCurveMemOff, setBenchCurveMemOff] = useState<number[]>([]);
  const [benchFmlMemOn, setBenchFmlMemOn]       = useState("—");
  const [benchFmlMemOff, setBenchFmlMemOff]     = useState("—");
  const [benchDoneMemOn, setBenchDoneMemOn]     = useState<number | null>(null);
  const [benchDoneMemOff, setBenchDoneMemOff]   = useState<number | null>(null);
  // Benchmark GP refs (mutated inside interval, no re-render needed per tick)
  const benchPopOnRef    = useRef<PN[]>([]);
  const benchPopOffRef   = useRef<PN[]>([]);
  const benchLibraryRef  = useRef<PN[]>([]);
  const benchEpochRef    = useRef(0);
  const benchIntervalRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const benchDoneRef     = useRef({ memOn: false, memOff: false });
  const [chronicleSnapshot, setChronicleSnapshot] = useState<UniverseRecord[]>([]);
  const [sessionLoaded, setSessionLoaded] = useState(false);
  const [librarySnapshot, setLibrarySnapshot] = useState<LegacyRule[]>([]);
  const [lawsSnapshot, setLawsSnapshot] = useState<DiscoveredLaw[]>([]);
  const [universeHistory, setUniverseHistory] = useState<number[]>([]);
  const [complexityHistory, setComplexityHistory] = useState<number[]>([]);
  const [stabilityHistory, setStabilityHistory] = useState<number[]>([]);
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
      lastObserveTickRef.current = savedSession.lastObserveTick ?? savedSession.tickRef;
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
      if (savedSession.chronicle) {
        chronicleRef.current = savedSession.chronicle;
        setChronicleSnapshot(savedSession.chronicle);
      }
      if (savedSession.seenFormulas) {
        seenFormulasRef.current = new Map(savedSession.seenFormulas);
      }
      bestFitnessRef.current = savedSession.stats.fitness;
      bestSigRef.current = savedSession.stats.sig;
      revivalsRef.current = savedSession.stats.revivals ?? 0;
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
      barrierRef.current = createBarrier();
      weatherRef.current = createWeather();
      patternsRef.current = createPatterns(N);
      // Step 4: spawn initial agents
      agentsRef.current = Array.from({ length: AGENT_INIT }, (_, i) =>
        mkAgent(Math.floor(Math.random() * S), Math.floor(Math.random() * S), Math.floor(Math.random() * S), i)
      );
      setStats(s => ({
        ...s,
        universe: 1,
        generation: 0,
        legacyCount: legacyRef.current.length,
        legacySeeded: false,
        lawCount: discoveredLawsRef.current.filter(l => l.matchCount >= LAW_MATCHES).length,
        agentCount: AGENT_INIT,
        agentOldest: 0,
        agentLineages: AGENT_INIT,
        nnBlend: 0.5,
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
      const _steps = speedRef.current;
      for (let _s = 0; _s < _steps; _s++) {
      if (runningRef.current && popRef.current.length > 0) {
        tickRef.current++;
        let bestF = -1, bestMetrics: Metrics | null = null, bestFormula = "", bestIdx = 0;

        for (let i = 0; i < popRef.current.length; i++) {
          const sub = popRef.current[i];
          const [metrics, combined, combined2] = stepSubLat(sub);
          // Novelty pressure: reward formulas that are new to the gene pool
          const formulaKey = descNode(sub.rules[0]);
          const seenCount = seenFormulasRef.current.get(formulaKey) ?? 0;
          const noveltyBonus = seenCount === 0 ? 0.08 : Math.max(0, 0.05 * Math.exp(-seenCount * 0.08));
          const effectiveFitness = Math.min(1, metrics.fitness + noveltyBonus);
          fitnessScoresRef.current[i]   = (fitnessScoresRef.current[i]   ?? 0) * 0.9 + effectiveFitness    * 0.1;
          complexityScoresRef.current[i] = (complexityScoresRef.current[i] ?? 0) * 0.9 + metrics.complexity * 0.1;
          noveltyScoresRef.current[i]    = (noveltyScoresRef.current[i]    ?? 0) * 0.9 + noveltyBonus       * 0.1;
          if (metrics.fitness > bestF) {
            bestF = metrics.fitness; bestMetrics = metrics; bestIdx = i;
            combinedRef.current = combined; combined2Ref.current = combined2;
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
          // Track per-universe peaks
          if (metrics.fitness > universePeakFitnessRef.current) universePeakFitnessRef.current = metrics.fitness;
          if (metrics.complexity > universePeakComplexityRef.current) universePeakComplexityRef.current = metrics.complexity;
          if (metrics.sig.stability > universePeakStabilityRef.current) universePeakStabilityRef.current = metrics.sig.stability;
          if (bestFormula) universeBestFormulaRef.current = bestFormula;
        }

        // ── Lyapunov exponent (Benettin shadow-field) ──────────────────────────────
        if (popRef.current.length > 0) {
          const bestSub = popRef.current[bestIdx];
          // Re-initialise shadow if best sublat changed or shadow collapsed
          if (lyapBestIdxRef.current !== bestIdx || lyapShadowRef.current === null) {
            const ref = bestSub.obs[0];
            const shadow = new Float32Array(N);
            for (let i = 0; i < N; i++) shadow[i] = ref[i] + LYAP_EPSILON * (Math.random() * 2 - 1);
            lyapShadowRef.current = shadow;
            lyapSumRef.current    = 0;
            lyapCountRef.current  = 0;
            lyapBestIdxRef.current = bestIdx;
          }
          // Compute Ψ₂ mean for cross-species input (same as stepSubLat)
          const psi2Mean = new Float32Array(N);
          for (let i = 0; i < N; i++) psi2Mean[i] = bestSub.obs2.reduce((s, o) => s + o[i], 0) / NUM_OBS;
          // Step shadow deterministically (no noise)
          const newShadow = shadowStepField(lyapShadowRef.current, psi2Mean, bestSub);
          // Measure RMS separation from real obs[0] mean
          const refField = bestSub.obs[0];
          let d2 = 0;
          for (let i = 0; i < N; i++) { const diff = newShadow[i] - refField[i]; d2 += diff * diff; }
          const d = Math.sqrt(d2 / N);
          if (d > 1e-12 && isFinite(d) && d < 1e3) {
            lyapSumRef.current  += Math.log(d / LYAP_EPSILON);
            lyapCountRef.current++;
            // Renormalise shadow back to distance LYAP_EPSILON from real field
            const scale = LYAP_EPSILON / d;
            for (let i = 0; i < N; i++) lyapShadowRef.current![i] = refField[i] + (newShadow[i] - refField[i]) * scale;
            // Publish every 20 ticks (enough samples to smooth transient)
            if (lyapCountRef.current % 20 === 0) setLyapunov(lyapSumRef.current / lyapCountRef.current);
          } else {
            lyapShadowRef.current = null; // diverged/collapsed — reinit next tick
          }
        }

        // ── Phase transition detector (susceptibility χ = Var(|field|) / Mean|field|) ──────────
        {
          const field = combinedRef.current;
          let sumAbs = 0, sumSq = 0;
          for (let i = 0; i < N; i++) { const a = Math.abs(field[i]); sumAbs += a; sumSq += a * a; }
          const meanAbs = sumAbs / N;
          const chi = meanAbs > 0.01 ? (sumSq / N - meanAbs * meanAbs) / meanAbs : 0;
          chiHistRef.current.push(chi);
          if (chiHistRef.current.length > CHI_WINDOW) chiHistRef.current.shift();
          // Spike detection: compare current χ to first-half mean of the rolling window
          if (chiHistRef.current.length >= 10) {
            const half = Math.floor(chiHistRef.current.length / 2);
            const baseline = chiHistRef.current.slice(0, half).reduce((s, v) => s + v, 0) / half;
            if (baseline > 0.01 && chi > baseline * CHI_SPIKE_FACTOR) {
              phaseTransCountRef.current++;
              const pct = ((chi / baseline - 1) * 100).toFixed(0);
              eventsRef.current.push({ t: tickRef.current, type: "phase_transition",
                description: `Phase transition · χ = ${chi.toFixed(2)} (+${pct}% above baseline)` });
            }
          }
          // Track most extreme λ₁ (signed) seen this epoch
          if (lyapunov !== null) {
            if (Math.abs(lyapunov) > Math.abs(lyapPeakRef.current)) lyapPeakRef.current = lyapunov;
          }
        }

        // ── Permutation entropy H_p (Bandt-Pompe 2002) ──────────────────────────────
        {
          const field = combinedRef.current;
          let sum = 0;
          for (let i = 0; i < N; i++) sum += field[i];
          fieldMeanHistRef.current.push(sum / N);
          if (fieldMeanHistRef.current.length > PERM_BUF) fieldMeanHistRef.current.shift();
          if (tickRef.current % 10 === 0 && fieldMeanHistRef.current.length >= PERM_M) {
            const hp = permEntropyHP(fieldMeanHistRef.current, PERM_M);
            permEntRef.current = hp;
            setPermEnt(hp);
          }
        }

        // ── Spatial correlation length ξ (every 20 ticks — O(XI_DMAX × XI_NSAMP)) ──────
        if (tickRef.current % 20 === 0) {
          const xi = spatialCorrLength(combinedRef.current, S);
          corrLengthRef.current = xi;
          setCorrLength(xi);
        }

        // ── Quadrant means → history for TE + d_eff (every tick) ─────────────────────
        {
          const qm = quadrantMeans(combinedRef.current, S);
          quadHistRef.current.push(qm);
          if (quadHistRef.current.length > TRENT_BUF) quadHistRef.current.shift();
        }

        // ── Lyapunov spectrum λ₂, λ₃ (Benettin GSO, every 2 ticks to budget 32³ cost) ──
        if (tickRef.current % 2 === 0 && popRef.current.length > 0 && lyapShadowRef.current !== null) {
          const bestSub = popRef.current[bestIdx];
          const refField = bestSub.obs[0];
          const psi2Mean = new Float32Array(N);
          for (let i = 0; i < N; i++) psi2Mean[i] = bestSub.obs2.reduce((s, o) => s + o[i], 0) / NUM_OBS;
          if (lyapS2Ref.current === null) {
            lyapS2Ref.current = new Float32Array(N);
            lyapS3Ref.current = new Float32Array(N);
            for (let i = 0; i < N; i++) {
              lyapS2Ref.current[i] = refField[i] + LYAP_EPSILON * (Math.random() * 2 - 1);
              lyapS3Ref.current[i] = refField[i] + LYAP_EPSILON * (Math.random() * 2 - 1);
            }
            lyapSum2Ref.current = 0; lyapSum3Ref.current = 0; lyapCnt2Ref.current = 0;
          }
          if (lyapS2Ref.current !== null && lyapS3Ref.current !== null) {
            const ns2 = shadowStepField(lyapS2Ref.current, psi2Mean, bestSub);
            const ns3 = shadowStepField(lyapS3Ref.current, psi2Mean, bestSub);
            const d1 = new Float32Array(N), d2 = new Float32Array(N), d3 = new Float32Array(N);
            let n1sq = 0, n2sq = 0;
            for (let i = 0; i < N; i++) {
              d1[i] = lyapShadowRef.current![i] - refField[i];
              d2[i] = ns2[i] - refField[i];
              d3[i] = ns3[i] - refField[i];
              n1sq += d1[i] * d1[i]; n2sq += d2[i] * d2[i];
            }
            // GSO: remove d1 component from d2
            if (n1sq > 1e-20) {
              let p12 = 0; for (let i = 0; i < N; i++) p12 += d1[i] * d2[i];
              const r12 = p12 / n1sq; n2sq = 0;
              for (let i = 0; i < N; i++) { d2[i] -= r12 * d1[i]; n2sq += d2[i] * d2[i]; }
            }
            // GSO: remove d1 and d2 components from d3
            if (n1sq > 1e-20) { let p = 0; for (let i = 0; i < N; i++) p += d1[i] * d3[i]; const r = p/n1sq; for (let i = 0; i < N; i++) d3[i] -= r * d1[i]; }
            if (n2sq > 1e-20) { let p = 0; for (let i = 0; i < N; i++) p += d2[i] * d3[i]; const r = p/n2sq; for (let i = 0; i < N; i++) d3[i] -= r * d2[i]; }
            let n3sq = 0; for (let i = 0; i < N; i++) n3sq += d3[i] * d3[i];
            const m2 = Math.sqrt(n2sq / N), m3 = Math.sqrt(n3sq / N);
            if (m2 > 1e-12 && isFinite(m2)) {
              lyapSum2Ref.current += Math.log(m2 / LYAP_EPSILON);
              lyapCnt2Ref.current++;
              const sc2 = LYAP_EPSILON / m2;
              const ns2r = new Float32Array(N);
              for (let i = 0; i < N; i++) ns2r[i] = refField[i] + d2[i] * sc2;
              lyapS2Ref.current = ns2r;
            } else { lyapS2Ref.current = null; }
            if (m3 > 1e-12 && isFinite(m3)) {
              lyapSum3Ref.current += Math.log(m3 / LYAP_EPSILON);
              const sc3 = LYAP_EPSILON / m3;
              const ns3r = new Float32Array(N);
              for (let i = 0; i < N; i++) ns3r[i] = refField[i] + d3[i] * sc3;
              lyapS3Ref.current = ns3r;
            } else { lyapS3Ref.current = null; }
          }
        }

        // ── Transfer entropy, d_eff, KS entropy, criticality (every 40 ticks) ─────────
        if (tickRef.current % 40 === 0 && quadHistRef.current.length >= 6) {
          const te = computeTransferEntropy(quadHistRef.current, TRENT_K);
          setTransfEnt({ src: te.maxSrc, dst: te.maxDst, bits: te.maxBits, asymm: te.asymm });
          setDEff(effectiveDim(quadHistRef.current));
          const l1 = lyapCountRef.current  > 0 ? lyapSumRef.current  / lyapCountRef.current  : 0;
          const l2 = lyapCnt2Ref.current   > 0 ? lyapSum2Ref.current / lyapCnt2Ref.current   : 0;
          const l3 = lyapCnt2Ref.current   > 0 ? lyapSum3Ref.current / lyapCnt2Ref.current   : 0;
          setKsEntropy(Math.max(0, l1) + Math.max(0, l2) + Math.max(0, l3));
          const chiArr = chiHistRef.current;
          const chiMean = chiArr.length > 0 ? chiArr.reduce((s, v) => s + v, 0) / chiArr.length : 0;
          setCritIdx(criticalityIndex(
            lyapCountRef.current > 0 ? l1 : null,
            permEntRef.current,
            corrLengthRef.current,
            chiMean
          ));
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
            for (let k = 0; k < sub.obs2.length; k++) {
              const o = sub.obs2[k];
              for (let i = 0; i < N; i++) o[i] += randn() * 1.2;
            }
            for (let i = 0; i < N; i++) {
              sub.omegaFast[i] *= 0.5; sub.omegaMid[i] *= 0.5; sub.omegaSlow[i] *= 0.5;
              sub.omega2Fast[i] *= 0.5; sub.omega2Mid[i] *= 0.5; sub.omega2Slow[i] *= 0.5;
              sub.momentum[i]  += randn() * 0.3;
              sub.momentum2[i] += randn() * 0.3;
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

        // ── Weather: transient Gaussian Ψ perturbations ──
        if (weatherRef.current) {
          const wResult = tickWeather(weatherRef.current, combinedRef.current, S, tickRef.current);
          if (wResult.spawned) {
            eventsRef.current.push({ t: tickRef.current, type: `weather:${wResult.spawned.kind}`, description: wResult.spawned.description });
            if (eventsRef.current.length > 60) eventsRef.current.shift();
          }
        }

        // ── Pattern detection: voxel age tracking → NEW + IRREDUCIBLE events ──
        if (patternsRef.current) {
          const pEvents = detectPatterns(patternsRef.current, combinedRef.current, tickRef.current);
          for (const ev of pEvents) {
            eventsRef.current.push({
              t: tickRef.current,
              type: ev.kind === "NEW" ? "new-cluster" : "irreducible",
              description: ev.description,
            });
          }
          if (pEvents.length > 0) while (eventsRef.current.length > 60) eventsRef.current.shift();
        }

        // ── Sign-crossing barrier: bidirectional coupling with main Ψ ──
        if (barrierRef.current) {
          const cf = combinedRef.current;
          let mSum = 0;
          for (let i = 0; i < N; i++) mSum += cf[i];
          const mainMean = mSum / N;
          const flipped = tickBarrier(barrierRef.current, mainMean);
          const sig = barrierSignal(barrierRef.current, S);
          const COUPLING = 0.04;
          for (let i = 0; i < N; i++) {
            cf[i] = Math.max(-1, Math.min(1, cf[i] + COUPLING * sig[i]));
          }
          if (flipped) {
            const desc = barrierRef.current.aHistory[barrierRef.current.aHistory.length - 1] >= 0
              ? "Barrier polarity → A(+) dominant"
              : "Barrier polarity → B(−) dominant";
            eventsRef.current.push({ t: tickRef.current, type: "polarity-flip", description: desc });
            if (eventsRef.current.length > 60) eventsRef.current.shift();
          }
        }

        // ── Step 4: Agent tick ──
        if (agentsRef.current.length > 0) {
          const cf = combinedRef.current;
          const cf2 = combined2Ref.current;
          const nextAgents: Agent[] = [];
          for (const ag of agentsRef.current) {
            const idx = ag.x * S * S + ag.y * S + ag.z;
            const localPsi1 = cf[idx] ?? 0;
            const localPsi2 = cf2[idx] ?? 0;
            const outs = evalAgentBrain(ag.brain, [localPsi1, localPsi2, ag.energy / 10, ag.age / 100]);
            // Move: outs[0] > 0 → move toward gradient, else random
            const moveBias = outs[0];
            let dx = 0, dy = 0, dz = 0;
            if (moveBias > 0.4) {
              // Gradient ascent on |combined|
              let bestVal = Math.abs(localPsi1), bx = ag.x, by = ag.y, bz = ag.z;
              const nb: [number,number,number][] = [[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]];
              for (const [nx, ny, nz] of nb) {
                const nx2 = (ag.x + nx + S) % S, ny2 = (ag.y + ny + S) % S, nz2 = (ag.z + nz + S) % S;
                const v = Math.abs(cf[nx2 * S * S + ny2 * S + nz2] ?? 0);
                if (v > bestVal) { bestVal = v; bx = nx2; by = ny2; bz = nz2; }
              }
              dx = bx - ag.x; dy = by - ag.y; dz = bz - ag.z;
            } else {
              const dirs = [[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1],[0,0,0]];
              const pick = dirs[Math.floor(Math.random() * dirs.length)];
              dx = pick[0]; dy = pick[1]; dz = pick[2];
            }
            const nx = (ag.x + dx + S) % S;
            const ny = (ag.y + dy + S) % S;
            const nz = (ag.z + dz + S) % S;
            const nIdx = nx * S * S + ny * S + nz;
            // Inject influence into field (small)
            cf[nIdx] = Math.max(-20, Math.min(20, (cf[nIdx] ?? 0) + outs[1] * 0.15));
            cf2[nIdx] = Math.max(-20, Math.min(20, (cf2[nIdx] ?? 0) + outs[2] * 0.10));
            // Energy from field
            const energyGain = Math.abs(cf[nIdx] ?? 0) * 0.15 - 0.08;
            const newEnergy = ag.energy + energyGain;
            const newAge = ag.age + 1;
            // Death conditions
            if (newEnergy <= AGENT_DIE_ENERGY || newAge >= AGENT_MAX_AGE) continue;
            const updatedAg: Agent = { ...ag, x: nx, y: ny, z: nz, energy: newEnergy, age: newAge };
            nextAgents.push(updatedAg);
            // Reproduction
            if (newEnergy >= AGENT_REPRODUCE_ENERGY && nextAgents.length + agentsRef.current.length < MAX_AGENTS * 2) {
              const child: Agent = mkAgent(nx, ny, nz, ag.lineage);
              child.brain = mutAgentBrain(ag.brain);
              child.energy = newEnergy / 2;
              nextAgents.push(child);
              updatedAg.energy = newEnergy / 2;
            }
          }
          // Spawn new agents if population collapsed
          while (nextAgents.length < 2) {
            nextAgents.push(mkAgent(Math.floor(Math.random() * S), Math.floor(Math.random() * S), Math.floor(Math.random() * S), _agentIdCounter));
          }
          agentsRef.current = nextAgents.slice(0, MAX_AGENTS);
        }

        // ── Step 3: LLM Observer call (every ~80 ticks, non-blocking) ──
        const OBSERVE_INTERVAL = 80;
        if (tickRef.current - lastObserveTickRef.current >= OBSERVE_INTERVAL && bestMetrics && !observerLoadingRef.current) {
          lastObserveTickRef.current = tickRef.current;
          observerLoadingRef.current = true;
          setObserverLoading(true);
          const snapshot = {
            universe: universeRef.current,
            tick: tickRef.current,
            fitness: Math.round(bestMetrics.fitness * 1000) / 1000,
            complexity: Math.round(bestMetrics.complexity * 1000) / 1000,
            phaseSep: Math.round((bestMetrics.phaseSeparation ?? 0) * 100),
            predScore: Math.round((bestMetrics.predScore ?? 0) * 1000) / 1000,
            homeostasis: Math.round((bestMetrics.homeostasisScore ?? 0) * 1000) / 1000,
            agentCount: agentsRef.current.length,
            laws: discoveredLawsRef.current.filter(l => l.matchCount >= LAW_MATCHES).length,
            formula: bestFormula.slice(0, 80),
            // Richer invariant metrics
            stability:    Math.round(bestMetrics.sig.stability    * 1000) / 1000,
            spatialOrder: Math.round(bestMetrics.sig.spatialOrder * 1000) / 1000,
            energyRatio:  Math.round(bestMetrics.energyRatio      * 1000) / 1000,
            stableCells:  patternsRef.current ? aliveStableCount(patternsRef.current) : 0,
            weatherActive: weatherRef.current ? weatherStats(weatherRef.current).activeCount : 0,
            barrierCross:  barrierRef.current ? Math.round(barrierRef.current.cross * 1000) / 1000 : 0,
            // LLM hypothesis-testing: carry forward the previous prediction for scoring
            prevPrediction: lastLLMPredictionRef.current || undefined,
            prevPredTick:   lastPredTickRef.current || undefined,
          };
          fetch("/api/observe", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(snapshot),
          })
            .then(r => r.json())
            .then((d: { observation?: string; prediction?: string | null }) => {
              if (d.observation) setObserverText(d.observation);
              if (d.prediction) {
                lastLLMPredictionRef.current = d.prediction;
                lastPredTickRef.current = tickRef.current;
                setObserverPrediction(d.prediction);
              }
            })
            .catch(() => {})
            .finally(() => {
              observerLoadingRef.current = false;
              setObserverLoading(false);
            });
        }

        // ── Predictor NN: collect sample + train every 80 ticks ──────────────
        if (bestMetrics && tickRef.current - predLastTickRef.current >= PRED_INTERVAL) {
          predLastTickRef.current = tickRef.current;
          const lawCount = discoveredLawsRef.current.filter(l => l.matchCount >= LAW_MATCHES).length;
          const vec = metricsToVec(bestMetrics, agentsRef.current.length, lawCount);
          if (predLastVecRef.current) {
            predBufferRef.current.push([predLastVecRef.current, vec]);
            if (predBufferRef.current.length > PRED_MAX_BUFFER) predBufferRef.current.shift();
            if (predBufferRef.current.length >= PRED_MIN_TRAIN) {
              let totalLoss = 0;
              for (let step = 0; step < PRED_STEPS; step++) {
                const idx = Math.floor(Math.random() * predBufferRef.current.length);
                totalLoss += predNNStep(predNNRef.current, predBufferRef.current[idx], PRED_LR);
              }
              predLossHistRef.current.push(totalLoss / PRED_STEPS);
              if (predLossHistRef.current.length > 30) predLossHistRef.current.shift();
              const { out } = predNNForward(predNNRef.current, vec);
              const avgLoss = predLossHistRef.current.reduce((a, b) => a + b, 0) / predLossHistRef.current.length;
              setPredStats({ loss: avgLoss, samples: predBufferRef.current.length, prediction: out, current: vec });
            }
          }
          predLastVecRef.current = vec;
        }

        if (_s === _steps - 1) {
          if (!dragRef.current.active) rotYRef.current += 0.005;
          const ctx = threeRef.current;
          if (ctx) {
            ctx.pivot.rotation.x = pitchRef.current;
            updateScene(ctx, combinedRef.current, combined2Ref.current, rotYRef.current, agentsRef.current);
          } else if (canvasRef.current) {
            drawLattice2D(canvasRef.current, combinedRef.current, combined2Ref.current, agentsRef.current);
          }
        }

        // Evolve population every generation
        if (tickRef.current % TICKS_PER_GEN === 0) {
          // ── Pareto multi-objective selection: (fitness, complexity, novelty) ──────────────────
          // Builds a Pareto front: a candidate is "non-dominated" if no other candidate beats it
          // on ALL three objectives simultaneously. This prevents premature convergence to any
          // single axis (e.g. high fitness but zero complexity growth, as in Universe 5).
          const candidates = popRef.current.map((sub, i) => ({
            sub,
            f: fitnessScoresRef.current[i]   ?? 0,
            c: complexityScoresRef.current[i] ?? 0,
            n: noveltyScoresRef.current[i]    ?? 0,
          }));
          const dominated = new Set<number>();
          for (let a = 0; a < candidates.length; a++) {
            for (let b = 0; b < candidates.length; b++) {
              if (a === b) continue;
              const ca = candidates[a], cb = candidates[b];
              if (ca.f >= cb.f && ca.c >= cb.c && ca.n >= cb.n && (ca.f > cb.f || ca.c > cb.c || ca.n > cb.n))
                dominated.add(b);
            }
          }
          const front = candidates.filter((_, i) => !dominated.has(i));
          // Tiebreak within front by weighted composite: fitness + PARETO_W_NOV × novelty.
          // w_nov=0.25 empirically maximises success rate (95% vs 90% at w=1.0) across 80-trial sweep.
          front.sort((a, b) => (b.f + PARETO_W_NOV * b.n) - (a.f + PARETO_W_NOV * a.n));
          const allByFitness = [...candidates].sort((a, b) => b.f - a.f);
          const survivors = [
            front[0]?.sub ?? allByFitness[0].sub,
            front[1]?.sub ?? allByFitness[1].sub,
          ];
          // Update seen-formula counts for surviving rules
          for (const sub of survivors) {
            const key = descNode(sub.rules[0]);
            seenFormulasRef.current.set(key, (seenFormulasRef.current.get(key) ?? 0) + 1);
          }
          const [eliteA, eliteB] = survivors;
          const newPop = [
            eliteA,                                                 // Pareto elite A
            eliteB,                                                 // Pareto elite B
            crossoverSub(eliteA, eliteB),                          // crossover offspring (novel gene splice)
            mutateSub(Math.random() < 0.5 ? eliteA : eliteB),     // roulette-selected mutant
          ];
          popRef.current = newPop;
          fitnessScoresRef.current   = new Array(newPop.length).fill(0);
          complexityScoresRef.current = new Array(newPop.length).fill(0);
          noveltyScoresRef.current   = new Array(newPop.length).fill(0);
          genRef.current++;
        }

        // ── Universe epoch transition ──
        if (tickRef.current > 0 && tickRef.current % UNIVERSE_LIFETIME === 0) {
          // Record this universe in the chronicle
          const confirmedNow = discoveredLawsRef.current.filter(l => l.matchCount >= LAW_MATCHES).length;
          const record: UniverseRecord = {
            num: universeRef.current,
            lifetimeTicks: UNIVERSE_LIFETIME,
            generations: genRef.current,
            peakFitness: universePeakFitnessRef.current,
            peakComplexity: universePeakComplexityRef.current,
            bestFormula: universeBestFormulaRef.current,
            peakLaws: confirmedNow,
            revivals: revivalsRef.current,
            totalEvents: eventsRef.current.length,
            endedAt: Date.now(),
            phaseTransitions: phaseTransCountRef.current,
            peakLyapunov: lyapPeakRef.current,
          };
          const newChronicle = [...chronicleRef.current, record].slice(-MAX_CHRONICLE);
          chronicleRef.current = newChronicle;
          setChronicleSnapshot([...newChronicle]);

          // Save best rule to legacy and check for laws
          const legacyEntry: LegacyRule = {
            rule: bestRuleRef.current,
            companions: popRef.current.map(s => s.rules[0]).filter(r => r !== bestRuleRef.current),
            weights: [...bestWeightsRef.current],
            score: bestFitnessRef.current * 100,
            fitness: bestFitnessRef.current,
            universe: universeRef.current,
            sig: { ...bestSigRef.current },
            isLaw: false,
            lawCount: confirmedNow,
          };
          const merged = mergeLegacy(legacyRef.current, [legacyEntry]);
          const [newLaws] = detectAndUpdateLaws(discoveredLawsRef.current, legacyEntry, legacyRef.current, universeRef.current);
          legacyRef.current = merged;
          discoveredLawsRef.current = newLaws;
          saveLegacy(merged);
          saveLaws(newLaws);
          setLibrarySnapshot([...merged]);
          setLawsSnapshot([...newLaws]);

          // Push peak fitness to sparkline history
          setUniverseHistory(h => [...h, universePeakFitnessRef.current].slice(-MAX_HISTORY));
          setComplexityHistory(h => [...h, universePeakComplexityRef.current].slice(-MAX_HISTORY));
          setStabilityHistory(h => [...h, universePeakStabilityRef.current].slice(-MAX_HISTORY));

          // Advance to next universe
          universeRef.current++;
          tickRef.current = 0;
          genRef.current = 0;
          revivalsRef.current = 0;
          // Reset per-universe peak trackers
          universePeakFitnessRef.current = 0;
          universePeakComplexityRef.current = 0;
          universePeakStabilityRef.current = 0;
          universeBestFormulaRef.current = "";
          phaseTransCountRef.current = 0; // reset phase transition counter
          lyapPeakRef.current = 0;        // reset peak Lyapunov tracker
          fieldMeanHistRef.current = [];  // reset H_p field-mean buffer
          quadHistRef.current  = [];      // reset quadrant history (TE + d_eff)
          lyapS2Ref.current    = null;    // reset Lyapunov spectrum vectors
          lyapS3Ref.current    = null;
          lyapSum2Ref.current  = 0;
          lyapSum3Ref.current  = 0;
          lyapCnt2Ref.current  = 0;
          // Re-seed population: top survivor stays, others are fresh + one legacy injection
          const topSub = popRef.current[0];
          const newPop2: SubLat[] = [topSub];
          if (merged.length > 0) {
            const lr = merged[Math.floor(Math.random() * Math.min(3, merged.length))];
            const injected = mkSubLat(); injected.rules = [lr.rule, mkNode()]; injected.weights = [0.8, 0.4];
            newPop2.push(injected);
          } else {
            newPop2.push(mkSubLat());
          }
          while (newPop2.length < POP_SIZE) newPop2.push(mkSubLat());
          popRef.current = newPop2;
          fitnessScoresRef.current    = new Array(POP_SIZE).fill(0);
          complexityScoresRef.current  = new Array(POP_SIZE).fill(0);
          noveltyScoresRef.current    = new Array(POP_SIZE).fill(0);
          eventsRef.current = [];
          // Reset predictor NN buffer on universe transition — dynamics change
          predBufferRef.current   = [];
          predLastVecRef.current  = null;
          predLossHistRef.current = [];
          setPredStats(null);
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
            psi2Phase: m.phaseSeparation,
            psi2Cross: m.crossCoupling,
            predScore: m.predScore,
            homeostasisScore: m.homeostasisScore,
            nnBlend: 0.5,
            agentCount: agentsRef.current.length,
            agentOldest: agentsRef.current.reduce((mx, a) => Math.max(mx, a.age), 0),
            agentLineages: new Set(agentsRef.current.map(a => a.lineage)).size,
            events: eventsRef.current.slice(-20),
            ruleFormulas: popRef.current.map(sub =>
              sub.rules.length > 1
                ? sub.rules.map((r, j) => `${sub.weights[j].toFixed(1)}·${descNode(r)}`).join(" + ")
                : descNode(sub.rules[0])
            ),
            ruleFitnesses: [...fitnessScoresRef.current],
            ruleWeights: popRef.current.map(sub => [...sub.weights]),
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
            chiValue: chiHistRef.current.at(-1) ?? 0,
            ticksRemaining: UNIVERSE_LIFETIME - (tickRef.current % UNIVERSE_LIFETIME),
            universeProgress: (tickRef.current % UNIVERSE_LIFETIME) / UNIVERSE_LIFETIME,
          }));
        }
        if (sessionLoaded && tickRef.current % 10 === 0) {
          const confirmedLaws = discoveredLawsRef.current.filter(l => l.matchCount >= LAW_MATCHES).length;
          saveSession({
            latticeSize: S,
            universeRef: universeRef.current,
            tickRef: tickRef.current,
            lastObserveTick: lastObserveTickRef.current,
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
            barrier: barrierRef.current ? serializeBarrier(barrierRef.current) : undefined,
            weather: weatherRef.current ? serializeWeather(weatherRef.current) : undefined,
            patterns: patternsRef.current ? serializePatterns(patternsRef.current) : undefined,
            chronicle: [...chronicleRef.current],
            seenFormulas: [...seenFormulasRef.current.entries()],
          });
        }
      } else {
        if (_s === _steps - 1) {
          if (!dragRef.current.active) rotYRef.current += 0.002;
          const ctx = threeRef.current;
          if (ctx) { ctx.pivot.rotation.y = rotYRef.current; ctx.pivot.rotation.x = pitchRef.current; ctx.renderer.render(ctx.scene, ctx.camera); }
        }
        break;
      }
      } // end speed loop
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

  const runEnsemble = useCallback(async () => {
    if (ensRunning) return;
    setEnsRunning(true); setEnsProgress(0);
    const results: ReturnType<typeof runOneSeed>[] = [];
    for (let s = 0; s < ENS_SEEDS; s++) {
      await new Promise<void>(resolve => setTimeout(resolve, 0)); // yield one frame
      results.push(runOneSeed(s));
      setEnsProgress(s + 1);
    }
    setEnsResult(aggregateEnsemble(results));
    setEnsRunning(false);
  }, [ensRunning]);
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
    setLibrarySnapshot([]); setLawsSnapshot([]); setUniverseHistory([]); setComplexityHistory([]); setStabilityHistory([]);
    setStats(s => ({ ...s, legacyCount: 0, legacySeeded: false, lawCount: 0 }));
  }, []);

  const injectPulse = useCallback((clientX: number, clientY: number) => {
    const canvas = canvasRef.current;
    if (!canvas || popRef.current.length === 0) return;
    const rect = canvas.getBoundingClientRect();
    const u = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
    const v = Math.max(0, Math.min(1, (clientY - rect.top) / rect.height));
    const cx = Math.round(u * (S - 1));
    const cz = Math.round(v * (S - 1));
    const RADIUS = 3; const STRENGTH = 6;
    for (const sub of popRef.current) {
      for (const o of sub.obs) {
        for (let x = 0; x < S; x++) for (let y = 0; y < S; y++) for (let z = 0; z < S; z++) {
          const dx = x - cx, dz = z - cz;
          const d2 = dx * dx + dz * dz;
          if (d2 > RADIUS * RADIUS * 4) continue;
          const w = Math.exp(-d2 / (RADIUS * RADIUS)) * (1 - y / S * 0.5);
          const idx = x * S * S + y * S + z;
          o[idx] = Math.max(-20, Math.min(20, o[idx] + w * STRENGTH));
        }
      }
    }
    setInjectFlash(true);
    setTimeout(() => setInjectFlash(false), 800);
  }, []);

  const chaosInject = useCallback(() => {
    if (popRef.current.length === 0) return;
    const STRENGTH = 12;
    for (const sub of popRef.current) {
      for (const o of sub.obs) {
        for (let i = 0; i < N; i++) {
          o[i] = Math.max(-20, Math.min(20, o[i] + (Math.random() * 2 - 1) * STRENGTH));
        }
      }
    }
    setInjectFlash(true);
    setTimeout(() => setInjectFlash(false), 800);
  }, []);

  const cycleSpeed = useCallback(() => {
    const steps = [1, 2, 4, 8];
    const next = steps[(steps.indexOf(speedRef.current) + 1) % steps.length];
    speedRef.current = next;
    setSpeed(next);
  }, []);

  /** Level-2 benchmark: runs two GP streams (memory ON vs OFF) on a known trajectory. */
  const startBenchmark = useCallback(() => {
    if (benchIntervalRef.current) clearInterval(benchIntervalRef.current);
    // Initialise both populations with fresh random formulas
    benchPopOnRef.current  = Array.from({ length: BENCH_POP }, mkNode);
    benchPopOffRef.current = Array.from({ length: BENCH_POP }, mkNode);
    benchLibraryRef.current = [];
    benchEpochRef.current  = 0;
    benchDoneRef.current   = { memOn: false, memOff: false };
    setBenchEpoch(0);
    setBenchCurveMemOn([]);
    setBenchCurveMemOff([]);
    setBenchFmlMemOn("—");
    setBenchFmlMemOff("—");
    setBenchDoneMemOn(null);
    setBenchDoneMemOff(null);
    setBenchRunning(true);
    const traj = BENCH_TARGETS[benchTarget].generate();
    benchIntervalRef.current = setInterval(() => {
      const ep = benchEpochRef.current;
      if (ep >= BENCH_EPOCHS) {
        clearInterval(benchIntervalRef.current!);
        setBenchRunning(false);
        return;
      }
      // Memory ON — library seeds one slot each epoch
      const resOn  = runBenchEpoch(benchPopOnRef.current,  traj, benchLibraryRef.current);
      // Memory OFF — no library, pure fresh mutation every epoch
      const resOff = runBenchEpoch(benchPopOffRef.current, traj, []);
      benchPopOnRef.current  = resOn.newPop;
      benchPopOffRef.current = resOff.newPop;
      if (resOn.bestFit > 0.70) {
        benchLibraryRef.current.push(resOn.bestNode);
        if (benchLibraryRef.current.length > 6) benchLibraryRef.current.shift();
      }
      benchEpochRef.current = ep + 1;
      setBenchEpoch(ep + 1);
      setBenchCurveMemOn(c => {
        if (!benchDoneRef.current.memOn && resOn.bestFit >= 0.90) {
          benchDoneRef.current.memOn = true;
          setBenchDoneMemOn(ep + 1);
        }
        return [...c, resOn.bestFit];
      });
      setBenchCurveMemOff(c => {
        if (!benchDoneRef.current.memOff && resOff.bestFit >= 0.90) {
          benchDoneRef.current.memOff = true;
          setBenchDoneMemOff(ep + 1);
        }
        return [...c, resOff.bestFit];
      });
      setBenchFmlMemOn(descNode(resOn.bestNode));
      setBenchFmlMemOff(descNode(resOff.bestNode));
      if (ep + 1 >= BENCH_EPOCHS) {
        clearInterval(benchIntervalRef.current!);
        setBenchRunning(false);
      }
    }, 90); // 90 ms/epoch → ~2.7 s total
  }, [benchTarget]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const onDbl = (e: MouseEvent) => { e.preventDefault(); injectPulse(e.clientX, e.clientY); };
    canvas.addEventListener("dblclick", onDbl);
    return () => canvas.removeEventListener("dblclick", onDbl);
  }, [injectPulse]);

  const fitnessColor = stats.fitness > 0.65 ? "text-emerald-400" : stats.fitness > 0.4 ? "text-lime-400" : "text-gray-400";
  const complexityColor = stats.complexity > 0.6 ? "text-violet-400" : stats.complexity > 0.3 ? "text-purple-400" : "text-gray-500";
  const lawsColor = stats.lawCount > 0 ? "text-amber-400" : "text-gray-500";
  const confirmedLaws = lawsSnapshot.filter(l => l.matchCount >= LAW_MATCHES);

  return (
    <div className="flex flex-col items-center justify-start min-h-screen bg-gray-950 text-white select-none p-4 pb-8">
      <div className="w-full max-w-2xl">
        <div className="mb-3 text-center">
          <h1 className="text-xl font-bold tracking-wide text-gray-100">Yunabi Discovery Engine</h1>
          <p className="text-xs text-gray-400 mt-0.5">A tiny universe that <span className="text-emerald-300">evolves its own physics</span>, <span className="text-sky-300">discovers invariant laws</span>, and <span className="text-amber-300">never resets</span>.</p>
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
            Weather events and a parallel sign-crossing "barrier" universe perturb the field. The system detects stable patterns, tracks invariant laws, and never resets — close the tab and come back; the same universe is still running.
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

          <div className="absolute top-3 right-3 bg-black/50 border border-gray-800 rounded-lg px-2 py-1 text-[9px] text-gray-600 font-mono leading-relaxed">
            drag · rotate<br/>dbl-click · pulse
          </div>
          {injectFlash && (
            <div className="absolute top-3 left-3 bg-emerald-950/90 border border-emerald-600/70 rounded-lg px-2 py-1 text-[10px] text-emerald-300 font-mono animate-pulse pointer-events-none">
              ⚡ pulse injected
            </div>
          )}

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
                  `Confirmed laws ${stats.lawCount}  ·  Stable cells ${stats.stableCells ?? 0}  ·  Oldest age ${stats.oldestAge ?? 0}\n` +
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

        {/* Lyapunov exponent — chaos/order classifier */}
        {lyapunov !== null && (() => {
          const isChaotic = lyapunov > 0.05;
          const isStable  = lyapunov < -0.05;
          return (
            <div className={`mt-2 flex items-center gap-3 px-3 py-2 rounded-lg border ${isChaotic ? 'border-rose-900/60 bg-rose-950/20' : isStable ? 'border-cyan-900/60 bg-cyan-950/20' : 'border-amber-900/60 bg-amber-950/20'}`}>
              <span className="text-[10px] text-gray-500 font-semibold uppercase tracking-wider shrink-0">λ₁ Lyapunov</span>
              <span className={`text-base font-mono font-bold tabular-nums ${isChaotic ? 'text-rose-400' : isStable ? 'text-cyan-400' : 'text-amber-300'}`}>
                {lyapunov >= 0 ? '+' : ''}{lyapunov.toFixed(4)}
              </span>
              <span className={`text-[10px] font-semibold px-2 py-0.5 rounded-full ${isChaotic ? 'bg-rose-900/50 text-rose-200' : isStable ? 'bg-cyan-900/50 text-cyan-200' : 'bg-amber-900/50 text-amber-200'}`}>
                {isChaotic ? '▲ CHAOTIC' : isStable ? '▼ STABLE' : '◈ EDGE OF CHAOS'}
              </span>
              <span className="text-[9px] text-gray-700 ml-auto font-mono">Benettin shadow-field</span>
            </div>
          );
        })()}

        {/* Permutation entropy H_p + MDL score — 2-D dynamical portrait (Bandt & Pompe 2002) */}
        {permEnt !== null && (() => {
          const isComplex = permEnt > 0.75;
          const isSimple  = permEnt < 0.30;
          const mdl       = bestRuleRef.current ? mdlScore(bestRuleRef.current, stats.fitness ?? 0) : null;
          return (
            <div className={`mt-2 flex items-center gap-3 px-3 py-2 rounded-lg border ${isComplex ? 'border-violet-900/60 bg-violet-950/20' : isSimple ? 'border-teal-900/60 bg-teal-950/20' : 'border-gray-800 bg-gray-900/60'}`}>
              <span className="text-[10px] text-gray-500 font-semibold uppercase tracking-wider shrink-0">H_p Entropy</span>
              <span className={`text-base font-mono font-bold tabular-nums ${isComplex ? 'text-violet-300' : isSimple ? 'text-teal-300' : 'text-amber-300'}`}>
                {permEnt.toFixed(3)}
              </span>
              <span className={`text-[10px] px-2 py-0.5 rounded-full font-semibold ${isComplex ? 'bg-violet-900/50 text-violet-200' : isSimple ? 'bg-teal-900/50 text-teal-200' : 'bg-amber-900/40 text-amber-200'}`}>
                {isComplex ? '◈ COMPLEX' : isSimple ? '◉ REGULAR' : '◎ MIXED'}
              </span>
              {mdl !== null && (
                <span className="text-[10px] font-mono ml-auto flex items-center gap-1.5">
                  <span className="text-gray-600 uppercase tracking-wider">MDL</span>
                  <span className={`font-bold tabular-nums ${mdl < 15 ? 'text-emerald-300' : mdl < 30 ? 'text-amber-300' : 'text-rose-400'}`}>{mdl.toFixed(1)}</span>
                  <span className="text-gray-700">bits</span>
                </span>
              )}
              <span className="text-[9px] text-gray-700 font-mono">Bandt-Pompe</span>
            </div>
          );
        })()}

        {/* Spatial correlation length ξ */}
        {corrLength !== null && (() => {
          const isLong  = corrLength > 5;
          const isShort = corrLength < 2;
          const overMax = corrLength > XI_DMAX;
          return (
            <div className={`mt-2 flex items-center gap-3 px-3 py-2 rounded-lg border ${isLong ? 'border-emerald-900/60 bg-emerald-950/20' : isShort ? 'border-gray-800 bg-gray-900/60' : 'border-sky-900/60 bg-sky-950/20'}`}>
              <span className="text-[10px] text-gray-500 font-semibold uppercase tracking-wider shrink-0">ξ Corr. Length</span>
              <span className={`text-base font-mono font-bold tabular-nums ${isLong ? 'text-emerald-300' : isShort ? 'text-gray-400' : 'text-sky-300'}`}>
                {overMax ? `>${XI_DMAX}` : corrLength.toFixed(1)}
              </span>
              <span className="text-[10px] text-gray-600 font-mono">cells</span>
              <span className={`text-[10px] px-2 py-0.5 rounded-full font-semibold ${isLong ? 'bg-emerald-900/40 text-emerald-200' : isShort ? 'bg-gray-800 text-gray-400' : 'bg-sky-900/40 text-sky-200'}`}>
                {isLong ? '⟷ LONG-RANGE' : isShort ? '· LOCAL' : '↔ MID-RANGE'}
              </span>
              <span className="text-[9px] text-gray-700 font-mono ml-auto">Pearson C(r)/C(0)</span>
            </div>
          );
        })()}

        {/* Criticality Index — composite λ₁·H_p·ξ·χ score */}
        {critIdx !== null && (() => {
          const pct  = Math.round(critIdx * 100);
          const isCrit = critIdx > 0.65, isOrd = critIdx < 0.35;
          return (
            <div className={`mt-2 flex items-center gap-3 px-3 py-2 rounded-lg border ${isCrit ? 'border-fuchsia-900/60 bg-fuchsia-950/20' : isOrd ? 'border-gray-800 bg-gray-900/60' : 'border-amber-900/60 bg-amber-950/20'}`}>
              <span className="text-[10px] text-gray-500 font-semibold uppercase tracking-wider shrink-0">C_crit</span>
              <span className={`text-base font-mono font-bold tabular-nums ${isCrit ? 'text-fuchsia-300' : isOrd ? 'text-gray-400' : 'text-amber-300'}`}>
                {pct}%
              </span>
              <div className="flex-1 h-1.5 bg-gray-800 rounded-full overflow-hidden min-w-[48px]">
                <div className={`h-full rounded-full transition-all duration-700 ${isCrit ? 'bg-fuchsia-500' : isOrd ? 'bg-gray-600' : 'bg-amber-500'}`} style={{width:`${pct}%`}} />
              </div>
              <span className={`text-[10px] px-2 py-0.5 rounded-full font-semibold ${isCrit ? 'bg-fuchsia-900/40 text-fuchsia-200' : isOrd ? 'bg-gray-800 text-gray-500' : 'bg-amber-900/40 text-amber-200'}`}>
                {isCrit ? '★ CRITICAL' : isOrd ? '○ ORDERED' : '◈ NEAR-CRITICAL'}
              </span>
              <span className="text-[9px] text-gray-700 font-mono ml-auto">λ·H_p·ξ·χ</span>
            </div>
          );
        })()}

        {/* Transfer Entropy T(A→B) — directed information flow */}
        {transfEnt !== null && transfEnt.bits > 1e-4 && (() => {
          const src = QUAD_LABELS[transfEnt.src], dst = QUAD_LABELS[transfEnt.dst];
          const isDirected = transfEnt.asymm > 0.005;
          return (
            <div className="mt-2 flex items-center gap-3 px-3 py-2 bg-gray-900/60 border border-gray-800 rounded-lg">
              <span className="text-[10px] text-gray-500 font-semibold uppercase tracking-wider shrink-0">T Entropy</span>
              <span className="text-[11px] font-mono text-sky-300 font-bold shrink-0">{src}→{dst}</span>
              <span className="text-base font-mono font-bold tabular-nums text-sky-300">
                {transfEnt.bits.toFixed(3)}
              </span>
              <span className="text-[10px] text-gray-600 font-mono">bits/tick</span>
              <span className={`text-[10px] px-2 py-0.5 rounded-full font-semibold ${isDirected ? 'bg-sky-900/40 text-sky-200' : 'bg-gray-800 text-gray-400'}`}>
                {isDirected ? '⟶ DIRECTED' : '↔ ISOTROPIC'}
              </span>
              <span className="text-[9px] text-gray-700 font-mono ml-auto">Schreiber 2000</span>
            </div>
          );
        })()}

        {/* Effective Dimensionality d_eff */}
        {dEff !== null && (() => {
          const d = dEff, isRich = d > 2.5, isPoor = d < 1.5;
          return (
            <div className="mt-2 flex items-center gap-3 px-3 py-2 bg-gray-900/60 border border-gray-800 rounded-lg">
              <span className="text-[10px] text-gray-500 font-semibold uppercase tracking-wider shrink-0">d_eff Modes</span>
              <span className={`text-base font-mono font-bold tabular-nums ${isRich ? 'text-violet-300' : isPoor ? 'text-gray-400' : 'text-indigo-300'}`}>
                {d.toFixed(2)}
              </span>
              <div className="flex gap-0.5">
                {[1, 2, 3, 4].map(i => (
                  <div key={i} className={`w-3 h-3 rounded-sm ${d >= i - 0.3 ? (isRich ? 'bg-violet-500' : 'bg-indigo-500') : 'bg-gray-800'}`} />
                ))}
              </div>
              <span className={`text-[10px] px-2 py-0.5 rounded-full font-semibold ${isRich ? 'bg-violet-900/40 text-violet-200' : isPoor ? 'bg-gray-800 text-gray-400' : 'bg-indigo-900/40 text-indigo-200'}`}>
                {isRich ? '≡ MULTI-MODE' : isPoor ? '| SINGLE-MODE' : '∥ DUAL-MODE'}
              </span>
              <span className="text-[9px] text-gray-700 font-mono ml-auto">Tr(C)²/Tr(C²)</span>
            </div>
          );
        })()}

        {/* KS Entropy h_KS — Pesin identity: sum of positive Lyapunov exponents */}
        {ksEntropy !== null && lyapunov !== null && (() => {
          const ks = ksEntropy, isHigh = ks > 0.1, isZero = ks < 0.002;
          return (
            <div className="mt-2 flex items-center gap-3 px-3 py-2 bg-gray-900/60 border border-gray-800 rounded-lg">
              <span className="text-[10px] text-gray-500 font-semibold uppercase tracking-wider shrink-0">h_KS Entropy</span>
              <span className={`text-base font-mono font-bold tabular-nums ${isHigh ? 'text-orange-300' : isZero ? 'text-gray-500' : 'text-yellow-300'}`}>
                {ks.toFixed(4)}
              </span>
              <span className="text-[10px] text-gray-600 font-mono">nats/tick</span>
              <span className={`text-[10px] px-2 py-0.5 rounded-full font-semibold ${isHigh ? 'bg-orange-900/40 text-orange-200' : isZero ? 'bg-gray-800 text-gray-500' : 'bg-yellow-900/40 text-yellow-200'}`}>
                {isHigh ? '↑ HIGH PROD' : isZero ? '○ ZERO' : '~ MODERATE'}
              </span>
              <span className="text-[9px] text-gray-700 font-mono ml-auto">Σ max(λᵢ,0)</span>
            </div>
          );
        })()}

        {/* ── Ensemble calibration panel ─────────────────────────────── */}
        <div className="mt-3">
          <button
            onClick={runEnsemble}
            disabled={ensRunning}
            className="text-[10px] px-3 py-1.5 rounded border border-emerald-800/60 text-emerald-400 hover:bg-emerald-900/20 disabled:opacity-40 disabled:cursor-not-allowed font-mono font-semibold uppercase tracking-wider transition-colors"
          >
            {ensRunning
              ? `Calibrating ${ensProgress}/${ENS_SEEDS} seeds…`
              : ensResult
                ? `Re-calibrate (${ENS_SEEDS} seeds)`
                : `Calibrate noise floor (${ENS_SEEDS} seeds)`}
          </button>
          {ensResult && (
            <div className="mt-2 p-3 rounded-lg border border-emerald-900/50 bg-emerald-950/10">
              <div className="flex items-center gap-2 mb-2">
                <span className="text-[10px] font-semibold uppercase tracking-wider text-emerald-400">
                  Ensemble n={ensResult.n} · {ensResult.ticks} ticks/seed · 32³ lattice
                </span>
                <span className="text-[9px] text-gray-600 ml-auto">baseline ± σ</span>
              </div>
              {([
                { label: 'λ₁  Lyapunov',   v: ensResult.lambda1, fmt: (x: number) => (x >= 0 ? '+' : '') + x.toFixed(4) },
                { label: 'ξ   Corr. len.', v: ensResult.xi,      fmt: (x: number) => x.toFixed(2) + ' cells' },
                { label: 'H_p Entropy',    v: ensResult.hp,      fmt: (x: number) => x.toFixed(3) },
                { label: 'C   Criticality',v: ensResult.ccrit,   fmt: (x: number) => (x * 100).toFixed(0) + '%' },
                { label: 'd   Eff. dim.',  v: ensResult.dEff,    fmt: (x: number) => x.toFixed(2) },
              ] as const).map(({ label, v, fmt }) => {
                const [mean, std] = v;
                const relUnc = std / (Math.abs(mean) + std + 1e-9);
                return (
                  <div key={label} className="flex items-center gap-2 mt-1.5 min-w-0">
                    <span className="text-[10px] text-gray-500 font-mono w-28 shrink-0">{label}</span>
                    <span className="text-[11px] font-mono font-semibold text-emerald-300 tabular-nums w-20 text-right shrink-0">{fmt(mean)}</span>
                    <span className="text-[10px] text-gray-600">±</span>
                    <span className="text-[11px] font-mono text-gray-400 tabular-nums w-16 shrink-0">{fmt(std).replace(/[a-z %+]/g, '')}</span>
                    <div className="flex-1 h-1 bg-gray-800/80 rounded-full overflow-hidden min-w-0">
                      <div className="h-full bg-emerald-700/50 rounded-full"
                           style={{ width: `${Math.min(100, relUnc * 200)}%` }} />
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* Phase transition susceptibility χ */}
        {stats.chiValue !== undefined && (() => {
          const chi = stats.chiValue!;
          const isHigh = chi > 2, isMid = chi > 0.8;
          const phaseCount = stats.events?.filter(e => e.type === "phase_transition").length ?? 0;
          return (
            <div className="mt-2 flex items-center gap-3 px-3 py-2 bg-gray-900/60 border border-gray-800 rounded-lg">
              <span className="text-[10px] text-gray-500 uppercase tracking-wider font-semibold shrink-0">χ Susceptibility</span>
              <span className={`text-base font-mono font-bold tabular-nums ${isHigh ? 'text-rose-400' : isMid ? 'text-amber-300' : 'text-cyan-400'}`}>
                {chi.toFixed(3)}
              </span>
              <span className={`text-[10px] px-2 py-0.5 rounded-full font-semibold ${isHigh ? 'bg-rose-900/40 text-rose-200' : isMid ? 'bg-amber-900/40 text-amber-200' : 'bg-cyan-900/40 text-cyan-200'}`}>
                {isHigh ? '↑ DISORDERED' : isMid ? '↔ TRANSITIONAL' : '↓ ORDERED'}
              </span>
              {phaseCount > 0 && (
                <span className="text-[10px] text-fuchsia-300 font-mono ml-auto">
                  {phaseCount} transition{phaseCount > 1 ? 's' : ''} detected
                </span>
              )}
            </div>
          );
        })()}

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

        {/* Multi-rule blend panel */}
        {(stats.ruleFormulas?.length ?? 0) > 0 && (() => {
          const fArr = stats.ruleFitnesses ?? [];
          const fMax = Math.max(...fArr, 0.001);
          const bestIdx = fArr.indexOf(Math.max(...fArr));
          return (
            <div className="mt-3 p-3 bg-gray-900/60 border border-gray-800 rounded-lg">
              <div className="text-[10px] text-gray-500 uppercase tracking-wider mb-2">
                Multi-Rule Blend · {stats.ruleFormulas?.length ?? 0} competing candidates
              </div>
              <div className="space-y-1.5">
                {(stats.ruleFormulas ?? []).map((formula, i) => {
                  const fit = fArr[i] ?? 0;
                  const pct = fMax > 0 ? fit / fMax : 0;
                  const isBest = i === bestIdx;
                  return (
                    <div key={i} className="flex items-center gap-2">
                      <span className={`text-[10px] font-bold w-4 shrink-0 ${isBest ? "text-amber-300" : "text-gray-600"}`}>
                        {isBest ? "★" : `R${i + 1}`}
                      </span>
                      <div className="relative flex-1 bg-gray-800 rounded h-4 overflow-hidden">
                        <div
                          className={`absolute left-0 top-0 h-full rounded transition-all duration-500 ${isBest ? "bg-violet-700/70" : "bg-gray-700/60"}`}
                          style={{ width: `${(pct * 100).toFixed(1)}%` }}
                        />
                        <span className="absolute inset-0 flex items-center px-2 text-[9px] font-mono text-gray-200 truncate">
                          {formula}
                        </span>
                      </div>
                      <span className={`text-[10px] font-mono w-10 text-right shrink-0 ${isBest ? "text-amber-300" : "text-gray-500"}`}>
                        {(fit * 100).toFixed(1)}%
                      </span>
                    </div>
                  );
                })}
              </div>
              <div className="mt-1.5 text-[9px] text-gray-600">
                Best formula drives the field · every {20} ticks bottom half is replaced by mutants of top 2
              </div>
            </div>
          );
        })()}

        {/* Ψ₂ cross-species coupling panel */}
        {stats.psi2Phase !== undefined && (
          <div className="mt-3 p-3 bg-gray-900/60 border border-gray-800 rounded-lg">
            <div className="text-[10px] text-gray-500 uppercase tracking-wider mb-2">
              Ψ₂ Second Species · cross-catalytic coupling
            </div>
            <div className="space-y-1.5">
              <SigBar
                label="Phase sep."
                value={stats.psi2Phase ?? 0}
                color={`${(stats.psi2Phase ?? 0) > 0.3 ? "bg-emerald-500" : "bg-gray-600"}`}
              />
              <SigBar
                label="Cross-couple"
                value={stats.psi2Cross ?? 0}
                color={`${(stats.psi2Cross ?? 0) > 0.2 ? "bg-violet-500" : "bg-gray-600"}`}
              />
            </div>
            <div className="mt-1.5 text-[9px] text-gray-600">
              {(stats.psi2Phase ?? 0) > 0.4
                ? "⬡ Domain separation active — proto-compartments forming"
                : (stats.psi2Cross ?? 0) > 0.3
                ? "⬡ Strong cross-coupling — autocatalytic interaction detected"
                : "⬡ Ψ₁ (warm) · Ψ₂ (green) — evolving toward coupling"}
            </div>
          </div>
        )}

        {/* Step 1: NN Physics panel */}
        <div className="mt-3 p-3 bg-gray-900/60 border border-indigo-900/50 rounded-lg">
          <div className="text-[10px] text-indigo-400 uppercase tracking-wider mb-2 font-semibold">
            ⬡ NN Physics · GP+NN hybrid rules
          </div>
          <div className="space-y-1.5">
            <SigBar label="NN blend" value={stats.nnBlend ?? 0.5} color="bg-indigo-500" />
            <SigBar label="GP contribution" value={0.5} color="bg-violet-500" />
          </div>
          <div className="mt-2 text-[9px] text-gray-600 leading-relaxed">
            Each tick: φ(x) = 0.5 × GP_tree(x, Ω) + 0.5 × NN(x, Ψ₂, Ωf, Ωm, Ωs, ∇)
            <br/>NN weights co-evolve with GP rules every generation via mutation.
          </div>
          <div className="mt-1.5 flex gap-2 flex-wrap">
            <div className="text-[9px] font-mono bg-indigo-950/60 border border-indigo-800/50 rounded px-2 py-1 text-indigo-300">
              MLP: 6→5→1 (tanh)
            </div>
            <div className="text-[9px] font-mono bg-violet-950/60 border border-violet-800/50 rounded px-2 py-1 text-violet-300">
              Ψ₂ NN: 6→5→1 (tanh)
            </div>
            <div className="text-[9px] font-mono bg-gray-800/60 border border-gray-700 rounded px-2 py-1 text-gray-400">
              mutRate=0.18/gen
            </div>
          </div>
        </div>

        {/* Step 2: Intelligence Fitness panel */}
        <div className="mt-3 p-3 bg-gray-900/60 border border-teal-900/50 rounded-lg">
          <div className="text-[10px] text-teal-400 uppercase tracking-wider mb-2 font-semibold">
            ⬡ Intelligence Fitness · predictive + homeostatic
          </div>
          <div className="space-y-1.5">
            <SigBar
              label="Pred. accuracy"
              value={stats.predScore ?? 0}
              color={(stats.predScore ?? 0) > 0.5 ? "bg-teal-500" : "bg-gray-600"}
            />
            <SigBar
              label="Homeostasis"
              value={stats.homeostasisScore ?? 0}
              color={(stats.homeostasisScore ?? 0) > 0.5 ? "bg-cyan-500" : "bg-gray-600"}
            />
          </div>
          <div className="mt-2 text-[9px] text-gray-600 leading-relaxed">
            Predictive accuracy: how well Ω_slow predicts the current field (memory→prediction).
            Homeostasis: stability of mean field energy over a 24-tick window (anti-drift).
            Both contribute 13%+9% to fitness.
          </div>
          {(stats.predScore ?? 0) > 0.7 && (
            <div className="mt-1.5 text-[9px] text-teal-300 font-mono">
              ◈ High prediction — field is exhibiting anticipatory dynamics
            </div>
          )}
          {(stats.homeostasisScore ?? 0) > 0.7 && (
            <div className="mt-1.5 text-[9px] text-cyan-300 font-mono">
              ◈ High homeostasis — field maintaining stable energy set-point
            </div>
          )}
        </div>

        {/* Step 3: LLM Observer panel */}
        <div className="mt-3 p-3 bg-gray-900/60 border border-amber-900/50 rounded-lg">
          <div className="text-[10px] text-amber-400 uppercase tracking-wider mb-2 font-semibold flex items-center gap-2">
            ⬡ LLM Observer · scientific commentary
            {observerLoading && (
              <span className="text-[9px] text-gray-500 font-normal normal-case">observing…</span>
            )}
          </div>
          {observerText ? (
            <>
              <p className="text-xs text-gray-300 leading-relaxed italic">"{observerText}"</p>
              {observerPrediction && (
                <div className="mt-2 p-2 bg-cyan-950/40 border border-cyan-800/40 rounded-lg">
                  <p className="text-[9px] text-cyan-500 uppercase tracking-wider font-semibold mb-0.5">⟩ LLM Prediction (next ~80 ticks)</p>
                  <p className="text-[11px] font-mono text-cyan-200">{observerPrediction}</p>
                </div>
              )}
            </>
          ) : (
            <p className="text-[10px] text-gray-600">
              {observerLoading ? "Consulting AI observer…" : "Waiting for first observation (every 80 ticks)…"}
            </p>
          )}
          <div className="mt-2 flex gap-2 flex-wrap">
            <button
              className="text-[10px] px-2 py-1 bg-sky-950/60 border border-sky-800/60 hover:border-sky-500 text-sky-300 rounded transition-all"
              onClick={() => {
                if (!weatherRef.current) return;
                const sub = popRef.current[0]; if (!sub) return;
                for (let i = 0; i < N; i++) sub.obs[0][i] += (Math.random() * 2 - 1) * 3;
                eventsRef.current.push({ t: tickRef.current, type: "inject:storm", description: "Observer injected a field storm" });
              }}
            >⚡ Inject Storm</button>
            <button
              className="text-[10px] px-2 py-1 bg-violet-950/60 border border-violet-800/60 hover:border-violet-500 text-violet-300 rounded transition-all"
              onClick={() => {
                for (const sub of popRef.current) {
                  sub.alpha = Math.min(0.8, sub.alpha * 1.4);
                }
                eventsRef.current.push({ t: tickRef.current, type: "inject:coupling", description: "Observer boosted cross-species coupling" });
              }}
            >🔗 Boost Coupling</button>
            <button
              className="text-[10px] px-2 py-1 bg-emerald-950/60 border border-emerald-800/60 hover:border-emerald-500 text-emerald-300 rounded transition-all"
              onClick={() => {
                const sub = popRef.current[0]; if (!sub) return;
                const cx = Math.floor(S / 2), cy = Math.floor(S / 2), cz = Math.floor(S / 2);
                for (let dx = -2; dx <= 2; dx++) for (let dy = -2; dy <= 2; dy++) for (let dz = -2; dz <= 2; dz++) {
                  const i = ((cx+dx+S)%S)*S*S+((cy+dy+S)%S)*S+((cz+dz+S)%S);
                  sub.obs[0][i] += 3 * Math.exp(-(dx*dx+dy*dy+dz*dz)/2);
                }
                eventsRef.current.push({ t: tickRef.current, type: "inject:seed", description: "Observer planted a Gaussian seed at center" });
              }}
            >🌱 Add Seed</button>
          </div>
          <div className="mt-1.5 text-[9px] text-gray-700">
            AI observations every 80 ticks · action buttons directly perturb the field
          </div>
        </div>

        {/* Step 4: Agents panel */}
        <div className="mt-3 p-3 bg-gray-900/60 border border-rose-900/50 rounded-lg">
          <div className="text-[10px] text-rose-400 uppercase tracking-wider mb-2 font-semibold">
            ⬡ Replicating Agents · field co-evolution
          </div>
          <div className="grid grid-cols-3 gap-2 mb-2">
            <Pill
              label="Agents"
              value={String(stats.agentCount ?? 0)}
              color={(stats.agentCount ?? 0) > 0 ? "text-rose-300" : "text-gray-500"}
            />
            <Pill
              label="Oldest age"
              value={String(stats.agentOldest ?? 0)}
              color="text-orange-300"
            />
            <Pill
              label="Lineages"
              value={String(stats.agentLineages ?? 0)}
              color="text-yellow-300"
            />
          </div>
          <div className="text-[9px] text-gray-600 leading-relaxed">
            Agents move on the 3D lattice, sense Ψ₁ + Ψ₂, and inject back into the field.
            Bright yellow-white cubes in the visualizer. Brain: 4→4→3 MLP, co-evolves by mutation.
            Reproduce at energy≥{AGENT_REPRODUCE_ENERGY}, die at energy≤{AGENT_DIE_ENERGY} or age≥{AGENT_MAX_AGE}.
            Max {MAX_AGENTS} agents live simultaneously.
          </div>
          {(stats.agentCount ?? 0) > MAX_AGENTS * 0.7 && (
            <div className="mt-1.5 text-[9px] text-rose-300 font-mono">
              ◈ Near capacity — agents competing intensely for field energy
            </div>
          )}
        </div>

        {/* Predictor NN panel */}
        <div className="mt-3 p-3 bg-gray-900/60 border border-violet-900/50 rounded-lg">
          <div className="text-[10px] text-violet-400 uppercase tracking-wider mb-2 font-semibold flex items-center gap-2">
            ⬡ Predictor NN · online learning
            {predStats && predStats.samples < PRED_MIN_TRAIN && (
              <span className="text-[9px] text-gray-600 normal-case font-normal">collecting…</span>
            )}
            {predStats && predStats.samples >= PRED_MIN_TRAIN && (
              <span className="text-[9px] text-violet-600 normal-case font-normal font-mono">
                loss {predStats.loss.toFixed(4)}
              </span>
            )}
          </div>
          {!predStats ? (
            <p className="text-[10px] text-gray-600">Waiting for first 80-tick sample…</p>
          ) : predStats.samples < PRED_MIN_TRAIN ? (
            <p className="text-[10px] text-gray-600">
              Collecting training data — {predStats.samples}/{PRED_MIN_TRAIN} samples
            </p>
          ) : (() => {
            const labels  = ["Fitness","Complexity","Phase sep","Pred acc","Homeostasis","Agents","Laws"];
            const colors  = ["text-teal-300","text-violet-300","text-sky-300","text-cyan-300","text-emerald-300","text-rose-300","text-amber-300"];
            const barClrs = ["bg-teal-600","bg-violet-600","bg-sky-600","bg-cyan-600","bg-emerald-600","bg-rose-600","bg-amber-600"];
            return (
              <div className="space-y-1.5">
                {labels.map((lbl, i) => {
                  const cur  = Math.max(0, Math.min(1, predStats.current[i] ?? 0));
                  const pred = Math.max(0, Math.min(1, predStats.prediction[i] ?? 0));
                  const delta = pred - cur;
                  return (
                    <div key={i} className="flex items-center gap-2">
                      <span className="text-[9px] text-gray-500 w-20 shrink-0">{lbl}</span>
                      <div className="relative flex-1 h-3 bg-gray-800 rounded-full overflow-hidden">
                        <div className={`absolute left-0 top-0 h-full ${barClrs[i]} opacity-40 rounded-full`}
                             style={{ width: `${(cur * 100).toFixed(0)}%` }} />
                        <div className="absolute left-0 top-0 h-full bg-white/20 rounded-full border border-white/30"
                             style={{ width: `${(pred * 100).toFixed(0)}%` }} />
                      </div>
                      <span className={`text-[9px] font-mono w-8 text-right shrink-0 ${colors[i]}`}>
                        {(pred * 100).toFixed(0)}%
                      </span>
                      <span className={`text-[9px] font-mono w-8 shrink-0 ${delta > 0.01 ? "text-emerald-400" : delta < -0.01 ? "text-rose-400" : "text-gray-600"}`}>
                        {delta >= 0 ? "+" : ""}{(delta * 100).toFixed(0)}
                      </span>
                    </div>
                  );
                })}
                <div className="mt-1.5 text-[9px] text-gray-700 leading-relaxed">
                  Solid bar = now · outline bar = predicted next 80 ticks · {predStats.samples}/{PRED_MAX_BUFFER} samples · 7→16→7 MLP · SGD lr={PRED_LR}
                </div>
              </div>
            );
          })()}
        </div>

        {/* Training Dataset panel */}
        <TrainingDatasetPanel />

        {/* Event log */}
        {(stats.events?.length ?? 0) > 0 && (
          <div className="mt-3 p-2 bg-gray-900/60 border border-gray-800 rounded-lg max-h-24 overflow-y-auto">
            <div className="text-[10px] text-gray-500 uppercase tracking-wider mb-1">Evolutionary Events</div>
            <div className="space-y-0.5">
              {(stats.events ?? []).slice().reverse().map((e, i) => (
                <div key={i} className="text-[10px] font-mono text-gray-300 flex gap-2">
                  <span className="text-gray-600">t{e.t}</span>
                  <span className={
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

        {/* Universe epoch progress bar */}
        <div className="mt-3 bg-gray-900/60 border border-gray-800 rounded-lg px-3 py-2">
          <div className="flex items-center justify-between mb-1">
            <span className="text-[10px] text-gray-500 font-mono">Universe {stats.universe} · epoch {((stats.universeProgress ?? 0) * 100).toFixed(0)}%</span>
            <span className="text-[10px] text-gray-600 font-mono">{stats.ticksRemaining ?? UNIVERSE_LIFETIME} ticks until transition</span>
          </div>
          <div className="w-full h-1.5 bg-gray-800 rounded-full overflow-hidden">
            <div
              className="h-full bg-gradient-to-r from-violet-700 to-emerald-500 rounded-full transition-all duration-300"
              style={{ width: `${((stats.universeProgress ?? 0) * 100).toFixed(1)}%` }}
            />
          </div>
        </div>

        {/* Controls */}
        <div className="mt-3 flex flex-wrap gap-2 justify-center">
          <button onClick={togglePause} className="px-4 py-2 rounded text-sm font-medium bg-gray-700 hover:bg-gray-600 border border-gray-600 transition-all">
            {running ? "⏸ Pause" : "▶ Resume"}<span className="text-xs text-gray-400 ml-1">[Space]</span>
          </button>
          <button onClick={cycleSpeed} className="px-4 py-2 rounded text-sm font-medium bg-gray-800 hover:bg-gray-700 border border-gray-600 transition-all tabular-nums">
            ⏩ {speed}×
          </button>
          <button onClick={chaosInject} className="px-4 py-2 rounded text-sm font-medium bg-rose-900 hover:bg-rose-800 border border-rose-700 text-rose-100 transition-all">
            ⚡ Chaos
          </button>
          <button onClick={() => { setShowPresets(p => !p); setShowLibrary(false); setShowLaws(false); setShowChronicle(false); setShowAbout(false); }} className={`px-4 py-2 rounded text-sm font-medium border transition-all ${showPresets ? "bg-violet-800 border-violet-600 text-violet-100" : "bg-gray-800 hover:bg-gray-700 border-gray-600"}`}>
            ⚗ Inject Rule
          </button>
          <button onClick={() => { setShowLibrary(l => !l); setShowPresets(false); setShowLaws(false); setShowChronicle(false); setShowAbout(false); }} className={`px-4 py-2 rounded text-sm font-medium border transition-all ${showLibrary ? "bg-blue-900 border-blue-600 text-blue-100" : "bg-gray-800 hover:bg-gray-700 border-gray-600"}`}>
            📚 Library {librarySnapshot.length > 0 ? `(${librarySnapshot.length})` : ""}
          </button>
          <button onClick={() => { setShowLaws(l => !l); setShowPresets(false); setShowLibrary(false); setShowChronicle(false); setShowAbout(false); }} className={`px-4 py-2 rounded text-sm font-medium border transition-all ${showLaws ? "bg-emerald-900 border-emerald-600 text-emerald-100" : "bg-gray-800 hover:bg-gray-700 border-gray-600"}`}>
            ⚖ Laws {confirmedLaws.length > 0 ? `(${confirmedLaws.length})` : ""}
          </button>
          <button onClick={() => { setShowChronicle(c => !c); setShowPresets(false); setShowLibrary(false); setShowLaws(false); setShowAbout(false); }} className={`px-4 py-2 rounded text-sm font-medium border transition-all ${showChronicle ? "bg-amber-900 border-amber-600 text-amber-100" : "bg-gray-800 hover:bg-gray-700 border-gray-600"}`}>
            📜 Chronicle {chronicleSnapshot.length > 0 ? `(${chronicleSnapshot.length})` : ""}
          </button>
          <button onClick={() => { setShowAbout(a => !a); setShowPresets(false); setShowLibrary(false); setShowLaws(false); setShowChronicle(false); setShowBenchmark(false); }} className={`px-4 py-2 rounded text-sm font-medium border transition-all ${showAbout ? "bg-gray-700 border-gray-500 text-gray-100" : "bg-gray-800 hover:bg-gray-700 border-gray-600"}`}>
            ? How it works
          </button>
          <button onClick={() => { setShowBenchmark(b => !b); setShowAbout(false); setShowPresets(false); setShowLibrary(false); setShowLaws(false); setShowChronicle(false); }} className={`px-4 py-2 rounded text-sm font-medium border transition-all ${showBenchmark ? "bg-teal-900 border-teal-600 text-teal-100" : "bg-gray-800 hover:bg-gray-700 border-gray-600"}`}>
            🔬 Benchmark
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
            <LawScatterPlot confirmed={confirmedLaws} candidates={lawsSnapshot.filter(l => l.matchCount < LAW_MATCHES)} />
            {confirmedLaws.length === 0 ? (
              <div className="text-center py-4">
                <p className="text-[10px] text-gray-600 mb-1">No confirmed laws yet.</p>
                <p className="text-[10px] text-gray-700">Run several universes — rules producing the same invariant signature will be promoted to laws.</p>
              </div>
            ) : confirmedLaws.map((law, i) => (
              <div key={i} className="bg-gray-800 rounded-lg px-3 py-2.5 border border-emerald-900/40 mb-2">
                <div className="flex items-center justify-between mb-1.5">
                  <span className="text-sm font-semibold text-emerald-300">⚖ {law.label}</span>
                  <span className="text-[10px] text-gray-500">×{law.matchCount} matches · <span className="text-emerald-500">{Math.round((law.confidence ?? 0) * 100)}% conf</span> · U{law.firstUniverse}→U{law.lastUniverse}</span>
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
                    <span className="text-gray-600">{law.matchCount}/{LAW_MATCHES} · {Math.round((law.confidence ?? 0) * 100)}% conf</span>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {/* Chronicle panel */}
        {showChronicle && (
          <div className="mt-3 bg-gray-900 border border-amber-900/50 rounded-xl p-3">
            <p className="text-xs text-amber-300 font-semibold mb-2">📜 Universe Chronicle</p>
            {chronicleSnapshot.length === 0 ? (
              <p className="text-[10px] text-gray-600 text-center py-4">
                No completed universes yet — each universe runs for {UNIVERSE_LIFETIME} ticks, then transitions.<br/>
                <span className="text-gray-700">The current epoch progress bar shows how far along you are.</span>
              </p>
            ) : (
              <div className="space-y-2 max-h-72 overflow-y-auto">
                {[...chronicleSnapshot].reverse().map((rec, i) => (
                  <div key={i} className="bg-gray-800 rounded-lg px-3 py-2 border border-gray-700">
                    <div className="flex items-center justify-between mb-1">
                      <span className="text-xs font-bold text-amber-300">Universe {rec.num}</span>
                      <span className="text-[9px] text-gray-600">{new Date(rec.endedAt).toLocaleTimeString()}</span>
                    </div>
                    <div className="grid grid-cols-3 gap-1 mb-1.5">
                      <div className="text-[10px]"><span className="text-gray-500">Peak fit</span> <span className="text-emerald-300 font-mono">{(rec.peakFitness*100).toFixed(1)}%</span></div>
                      <div className="text-[10px]"><span className="text-gray-500">Complexity</span> <span className="text-violet-300 font-mono">{(rec.peakComplexity*100).toFixed(1)}%</span></div>
                      <div className="text-[10px]"><span className="text-gray-500">Laws</span> <span className="text-amber-300 font-mono">{rec.peakLaws}</span></div>
                      <div className="text-[10px]"><span className="text-gray-500">Gens</span> <span className="text-gray-300 font-mono">{rec.generations}</span></div>
                      <div className="text-[10px]"><span className="text-gray-500">Revivals</span> <span className={`font-mono ${rec.revivals > 0 ? "text-rose-400" : "text-gray-500"}`}>{rec.revivals}</span></div>
                      <div className="text-[10px]"><span className="text-gray-500">Events</span> <span className="text-sky-300 font-mono">{rec.totalEvents}</span></div>
                      {rec.phaseTransitions !== undefined && (
                        <div className="text-[10px]"><span className="text-gray-500">Phase Δ</span> <span className="text-fuchsia-300 font-mono">{rec.phaseTransitions}</span></div>
                      )}
                      {rec.peakLyapunov !== undefined && (
                        <div className="text-[10px]">
                          <span className="text-gray-500">λ₁ peak</span>{' '}
                          <span className={`font-mono ${rec.peakLyapunov > 0.05 ? 'text-rose-300' : rec.peakLyapunov < -0.05 ? 'text-cyan-300' : 'text-amber-300'}`}>
                            {rec.peakLyapunov >= 0 ? '+' : ''}{rec.peakLyapunov.toFixed(3)}
                          </span>
                        </div>
                      )}
                    </div>
                    <p className="text-[9px] font-mono text-purple-400 truncate">φ = {rec.bestFormula || "—"}</p>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {/* ── Level-2 Benchmark panel ────────────────────────────────────────── */}
        {showBenchmark && (
          <div className="mt-3 bg-gray-900 border border-teal-900/50 rounded-xl p-4">
            <p className="text-xs text-teal-300 font-semibold mb-1">🔬 Known-Answer Benchmark</p>
            <p className="text-[10px] text-gray-500 mb-3">
              Two parallel GP streams try to rediscover a known equation from its trajectory.
              <strong className="text-teal-400"> Memory ON</strong> seeds each epoch from the best formulas found so far.
              <strong className="text-gray-400"> Memory OFF</strong> starts fully random every epoch.
              First to 90% prediction accuracy wins.
            </p>

            {/* Target selector + run button */}
            <div className="flex flex-wrap items-center gap-2 mb-4">
              {(["logistic", "dampedSin", "cubic"] as BenchTargetKey[]).map(k => (
                <button
                  key={k}
                  disabled={benchRunning}
                  onClick={() => setBenchTarget(k)}
                  className={`px-3 py-1.5 rounded-lg text-[10px] font-semibold border transition-all disabled:opacity-40 ${benchTarget === k ? "bg-teal-900 border-teal-600 text-teal-100" : "bg-gray-800 hover:bg-gray-700 border-gray-700 text-gray-400"}`}
                >
                  {BENCH_TARGETS[k].name}
                </button>
              ))}
              <button
                onClick={startBenchmark}
                disabled={benchRunning}
                className="ml-auto px-4 py-1.5 rounded-lg text-xs font-semibold bg-teal-700 hover:bg-teal-600 disabled:opacity-50 text-white border border-teal-500 transition-all"
              >
                {benchRunning ? `Running… epoch ${benchEpoch}/${BENCH_EPOCHS}` : benchEpoch > 0 ? "Run again" : "▶ Run"}
              </button>
            </div>

            {/* Target equation display */}
            <div className="mb-3 px-3 py-2 bg-gray-950 rounded-lg border border-gray-800">
              <span className="text-[10px] text-gray-500 mr-2">Target:</span>
              <span className="text-xs font-mono text-amber-300">{BENCH_TARGETS[benchTarget].equation}</span>
            </div>

            {/* Two-column comparison */}
            {benchEpoch > 0 && (
              <>
                <div className="grid grid-cols-2 gap-3 mb-3">
                  {/* Memory ON */}
                  {([
                    { label: "Memory ON", curve: benchCurveMemOn, formula: benchFmlMemOn, done: benchDoneMemOn, color: "teal" },
                    { label: "Memory OFF", curve: benchCurveMemOff, formula: benchFmlMemOff, done: benchDoneMemOff, color: "gray" },
                  ] as const).map(({ label, curve, formula, done, color }) => {
                    const last = curve[curve.length - 1] ?? 0;
                    const barW = Math.round(last * 100);
                    const reached = done !== null;
                    const barColor = color === "teal"
                      ? (last >= 0.9 ? "bg-teal-400" : last >= 0.7 ? "bg-teal-600" : "bg-teal-900")
                      : (last >= 0.9 ? "bg-gray-400" : last >= 0.7 ? "bg-gray-500" : "bg-gray-700");
                    const textColor = color === "teal" ? "text-teal-300" : "text-gray-400";
                    return (
                      <div key={label} className={`rounded-lg border p-3 ${color === "teal" ? "border-teal-900/60 bg-teal-950/20" : "border-gray-800 bg-gray-950/30"}`}>
                        <div className="flex items-center justify-between mb-2">
                          <span className={`text-[10px] font-semibold ${textColor}`}>{label}</span>
                          {reached
                            ? <span className="text-[9px] text-emerald-400 font-mono">✓ 90% @ epoch {done}</span>
                            : <span className={`text-[9px] font-mono ${textColor}`}>{(last * 100).toFixed(1)}%</span>
                          }
                        </div>
                        {/* Sparkline convergence chart */}
                        <svg viewBox={`0 0 ${BENCH_EPOCHS} 40`} className="w-full h-8 mb-2" preserveAspectRatio="none">
                          <rect width={BENCH_EPOCHS} height={40} fill="transparent" />
                          {/* 90% target line */}
                          <line x1={0} y1={4} x2={BENCH_EPOCHS} y2={4} stroke="#6b7280" strokeWidth="0.5" strokeDasharray="2 2" />
                          <text x={1} y={3.5} fontSize="3" fill="#6b7280">90%</text>
                          {curve.length > 1 && (
                            <polyline
                              fill="none"
                              stroke={color === "teal" ? "#2dd4bf" : "#9ca3af"}
                              strokeWidth="1.2"
                              points={curve.map((v, i) => `${i},${40 - v * 36}`).join(" ")}
                            />
                          )}
                          {curve.length > 0 && (() => {
                            const lx = curve.length - 1, ly = 40 - (curve[lx] ?? 0) * 36;
                            return <circle cx={lx} cy={ly} r="1.8" fill={color === "teal" ? "#2dd4bf" : "#9ca3af"} />;
                          })()}
                        </svg>
                        {/* Accuracy bar */}
                        <div className="h-1.5 bg-gray-800 rounded-full overflow-hidden mb-2">
                          <div className={`h-full rounded-full transition-all ${barColor}`} style={{ width: `${barW}%` }} />
                        </div>
                        {/* Discovered formula */}
                        <p className="text-[9px] font-mono text-purple-300 truncate">φ = {formula}</p>
                      </div>
                    );
                  })}
                </div>

                {/* Summary verdict */}
                {!benchRunning && (
                  <div className={`rounded-lg px-3 py-2 border text-[10px] ${
                    benchDoneMemOn !== null || benchDoneMemOff !== null
                      ? "bg-emerald-950/30 border-emerald-800/50 text-emerald-300"
                      : "bg-gray-800/50 border-gray-700 text-gray-400"
                  }`}>
                    {benchDoneMemOn !== null && benchDoneMemOff !== null
                      ? `Memory ON reached 90% in ${benchDoneMemOn} epochs. Memory OFF needed ${benchDoneMemOff} epochs. Memory was ${benchDoneMemOn < benchDoneMemOff ? `${benchDoneMemOff - benchDoneMemOn} epoch${benchDoneMemOff - benchDoneMemOn > 1 ? "s" : ""} faster` : benchDoneMemOn === benchDoneMemOff ? "equally fast" : `${benchDoneMemOn - benchDoneMemOff} epoch${benchDoneMemOn - benchDoneMemOff > 1 ? "s" : ""} slower`}.`
                      : benchDoneMemOn !== null
                        ? `Memory ON reached 90% in ${benchDoneMemOn} epochs. Memory OFF did not reach 90% in ${BENCH_EPOCHS} epochs.`
                        : benchDoneMemOff !== null
                          ? `Memory OFF reached 90% in ${benchDoneMemOff} epochs. Memory ON did not reach 90% in ${BENCH_EPOCHS} epochs.`
                          : `Neither stream reached 90% prediction accuracy in ${BENCH_EPOCHS} epochs — try running again, or switch targets.`
                    }
                  </div>
                )}
              </>
            )}
          </div>
        )}

        {/* About / How it works panel */}
        {showAbout && (
          <div className="mt-3 bg-gray-900 border border-gray-700 rounded-xl p-4 text-xs text-gray-300 space-y-3">
            <p className="text-sm font-bold text-gray-100">How the Yunabi Discovery Engine works</p>

            <div><p className="font-semibold text-violet-300 mb-0.5">The lattice — {S}³ = {N} cells</p>
            <p className="text-gray-400">A 3D cube of {N} cells, each holding a real-valued field state Ψ ∈ ℝ. Every tick, every cell is updated by the physics formula φ(x). The 3D view shows each cell as a colored voxel — hue is fixed by position, brightness and size by field intensity, red tint = positive, blue = negative.</p></div>

            <div><p className="font-semibold text-violet-300 mb-0.5">φ(x) — self-discovered physics formula</p>
            <p className="text-gray-400">The update rule φ(x) is a random expression tree (addition, multiplication, tanh, sin, conditional branches) that evolved automatically. It is not hand-coded. 4 candidate formulas compete each tick; the one producing the highest fitness score drives the visible field. The formula is shown below the canvas.</p></div>

            <div><p className="font-semibold text-violet-300 mb-0.5">Ω memory field — temporal inertia</p>
            <p className="text-gray-400">Each cell maintains an exponentially-weighted running average of its own past: Ω[i] = 0.88·Ω[i] + 0.12·x[i]. This is fed back into φ as x̃ = x + 0.25·Ω, giving each cell a sense of where it came from. Without Ω the field would be memoryless; with it, patterns persist and build inertia.</p></div>

            <div><p className="font-semibold text-violet-300 mb-0.5">Laplacian coupling — spatial locality</p>
            <p className="text-gray-400">Each cell is weakly coupled to its 6 face-sharing neighbors via a discrete Laplacian: ∇²x[i] = Σ(neighbors) (x[j] - x[i]). This diffuses structure across the lattice, creating coherent spatial patterns instead of independent noise. Coupling strength = 0.14.</p></div>

            <div><p className="font-semibold text-violet-300 mb-0.5">Causal Δ-clamp — finite propagation speed</p>
            <p className="text-gray-400">Each tick, no cell can change by more than MAX_DELTA = 2.5. This enforces a "speed of light" — information cannot teleport across the lattice. It prevents runaway divergence and creates wave-like propagation fronts.</p></div>

            <div><p className="font-semibold text-violet-300 mb-0.5">Observer entanglement — 2 observers per rule</p>
            <p className="text-gray-400">Each candidate formula runs 2 observer arrays that evolve slightly independently, then are pulled toward their consensus mean (strength γ). This creates a mini many-worlds within each candidate — the consensus field is what gets measured. It stabilizes the dynamics and reduces chaos.</p></div>

            <div><p className="font-semibold text-violet-300 mb-0.5">Multi-rule blend — 4 competing candidates</p>
            <p className="text-gray-400">4 candidate formulas run every tick. Each accumulates an EMA fitness score. The winner drives the field. Every {TICKS_PER_GEN} ticks (one generation), the bottom 2 are killed and replaced with mutants of the top 2. Mutations perturb the expression tree: swap operators, change constants, add/remove branches.</p></div>

            <div><p className="font-semibold text-violet-300 mb-0.5">Novelty pressure — anti-stagnation</p>
            <p className="text-gray-400">Formulas that survive too many generations get a novelty penalty in their effective fitness score (bonus decays as e^(-0.08·generations)). This stops the gene pool from converging on a single formula forever and keeps the search exploring new territory across universes.</p></div>

            <div><p className="font-semibold text-violet-300 mb-0.5">Fitness function — what "good physics" means</p>
            <p className="text-gray-400">fitness = 0.40 × structured_complexity + 0.35 × invariant_stability + 0.25 × persistence. Structured complexity rewards spatial variety, temporal change rate, and edge density. Invariant stability rewards low temporal rate and balanced kinetic/potential energy. Persistence rewards non-zero field energy. Together: the universe prefers rules that produce rich, stable, non-trivial patterns.</p></div>

            <div><p className="font-semibold text-violet-300 mb-0.5">Extinction guard — no death</p>
            <p className="text-gray-400">If field mean |Ψ| drops below 0.4 for 60 consecutive ticks, all observer arrays get a Gaussian energy injection (σ=1.2). This prevents the field from collapsing to zero. Revivals are counted and shown in the Revivals pill.</p></div>

            <div><p className="font-semibold text-violet-300 mb-0.5">Universe epochs — {UNIVERSE_LIFETIME} ticks each</p>
            <p className="text-gray-400">Every {UNIVERSE_LIFETIME} ticks, the current universe "ends": its best rule is saved to the Legacy Library, law detection runs, a chronicle entry is written, and a new epoch begins with a re-seeded population. The field itself is never reset — continuity is maintained. The epoch progress bar shows how far along the current universe is.</p></div>

            <div><p className="font-semibold text-violet-300 mb-0.5">Sign-crossing barrier — parallel universe coupling</p>
            <p className="text-gray-400">A separate {BS}³ lattice runs a sign-segregated field: one half constrained to A(+) values, the other to B(−), separated by a thin barrier. The barrier's mean state is used to modulate the main field (COUPLING=0.04). When the barrier's dominant half flips polarity, a "polarity-flip" event is logged. The XZ slice is visualized in the barrier panel below.</p></div>

            <div><p className="font-semibold text-violet-300 mb-0.5">Weather system — transient perturbations</p>
            <p className="text-gray-400">Occasionally a weather event spawns: a Gaussian blob (σ ≈ 2–4 cells) is injected into the field with a random sign and strength. Weather types include: pulse (sharp spike), drift (slow mean shift), drought (energy drain), rain (moderate positive), storm (high energy), frost (dampening), heatwave (amplifying). Events are logged in the Event Log.</p></div>

            <div><p className="font-semibold text-violet-300 mb-0.5">Pattern detection — stable cluster tracking</p>
            <p className="text-gray-400">Every cell tracks its "stable age" — how many consecutive ticks it stayed within ±5. Cells that stay stable for 20+ ticks form clusters. When a new cluster emerges, a "new-cluster" event fires. The most persistent configuration (highest age without reset) is tracked as the "irreducible" pattern. Stable cell count, oldest age, and longest streak are all shown in the stats.</p></div>

            <div><p className="font-semibold text-violet-300 mb-0.5">Invariant law detection — cross-universe physics</p>
            <p className="text-gray-400">Each universe's best rule produces a signature (stability, spatial order, energy ratio, field density). When a new universe's rule produces a signature within distance 0.22 of a prior universe's signature, a candidate law is registered. After {LAW_MATCHES} matches across different universes, the law is confirmed. Confirmed laws appear in the ⚖ Laws panel. These are rules so fundamental that independent universes keep rediscovering them.</p></div>

            <div><p className="font-semibold text-violet-300 mb-0.5">Legacy library + rule injection</p>
            <p className="text-gray-400">The top 8 best rules ever found (by fitness) are saved to localStorage and persist forever. At each universe transition, the new population is seeded with one legacy rule alongside fresh random candidates. You can also manually inject any legacy rule or preset via the ⚗ Inject Rule button.</p></div>

            <div><p className="font-semibold text-violet-300 mb-0.5">Autosave — never resets</p>
            <p className="text-gray-400">Every 10 ticks, the full session is serialized to localStorage: population, field state, Ω memory, barrier, weather, patterns, legacy library, discovered laws, universe history, chronicle, and formula novelty map. Close the tab and come back — the exact same universe continues from where it left off.</p></div>
          </div>
        )}

        {/* Multi-metric history graph */}
        <div className="mt-3 bg-gray-900/60 border border-gray-800 rounded-xl px-3 pt-2 pb-1">
          <p className="text-[10px] text-gray-500 mb-1 font-mono">Peak metrics across universes</p>
          <MultiSparkLine fitness={universeHistory} complexity={complexityHistory} stability={stabilityHistory} />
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
