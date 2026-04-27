// ============================================================================
// barrier.ts — Sign-crossing barrier field, ported from barrier_sim.py
// ----------------------------------------------------------------------------
// Two stacked sub-volumes share one BS³ grid:
//   A side:   z ∈ [0 .. A_END)        positive  [0, +1]
//   Barrier:  z ∈ [A_END .. B_START)  sign-flip zone (~0)
//   B side:   z ∈ [B_START .. BS)     negative  [-1, 0]
//
// Each tick:
//   1. 3×3×3 box-blur diffusion (reflect at edges, no toroidal bleed)
//   2. Sign-flip injection at the barrier faces (A→B and B→A get negated)
//   3. Barrier voxels held as average of their neighbours
//   4. Gaussian noise
//   5. Symmetric self-negation: both halves invert each tick
//
// Polarity flips of A_mean are detected when the sign changes after dwelling
// on one side for `flipDwell` ticks, and emitted as discrete events.
//
// `barrierSignal()` exposes the XZ mid-Y slice, scaled to [-0.5, +0.5] and
// broadcast / nearest-neighbour resampled to the main lattice shape, so it
// can be added as a weak coupling bias to the main Ψ field.
// ============================================================================

export const BS = 14;
export const BS3 = BS * BS * BS;
const A_END = 6;     // A occupies z = 0..5
const B_START = 8;   // Barrier occupies z = 6..7,  B occupies z = 8..13

const ALPHA = 0.25;       // diffusion mix
const NOISE = 0.003;      // Gaussian std
const DEFAULT_CROSS = 0.30;
const FLIP_DWELL = 5;
const HISTORY_MAX = FLIP_DWELL * 2;

// ----------------------------------------------------------------------------
function bidx(x: number, y: number, z: number): number {
  return x * BS * BS + y * BS + z;
}

function reflect(i: number): number {
  if (i < 0) return -i - 1;
  if (i >= BS) return 2 * BS - i - 1;
  return i;
}

function randn(): number {
  // Box-Muller
  let u = 0, v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

// ----------------------------------------------------------------------------
export interface BarrierField {
  psi: Float32Array;
  cross: number;
  t: number;
  aHistory: number[];
  lastFlipT: number;
  flipCount: number;
}

export interface SavedBarrier {
  psi: number[];
  cross: number;
  t: number;
  aHistory: number[];
  lastFlipT: number;
  flipCount: number;
}

// ----------------------------------------------------------------------------
export function createBarrier(): BarrierField {
  const psi = new Float32Array(BS3);
  for (let x = 0; x < BS; x++) {
    for (let y = 0; y < BS; y++) {
      for (let z = 0; z < BS; z++) {
        const v = 0.4 + Math.random() * 0.4;            // [0.4, 0.8]
        if (z < A_END) psi[bidx(x, y, z)] = v;          // A: positive
        else if (z >= B_START) psi[bidx(x, y, z)] = -v; // B: negative
        // barrier band starts at zero
      }
    }
  }
  return {
    psi,
    cross: DEFAULT_CROSS,
    t: 0,
    aHistory: [],
    lastFlipT: -FLIP_DWELL,
    flipCount: 0,
  };
}

// 3×3×3 mean filter with reflect boundary, in-place into `out`.
function diffuse(src: Float32Array, out: Float32Array): void {
  for (let x = 0; x < BS; x++) {
    for (let y = 0; y < BS; y++) {
      for (let z = 0; z < BS; z++) {
        let sum = 0;
        for (let dx = -1; dx <= 1; dx++) {
          const xx = reflect(x + dx);
          for (let dy = -1; dy <= 1; dy++) {
            const yy = reflect(y + dy);
            for (let dz = -1; dz <= 1; dz++) {
              const zz = reflect(z + dz);
              sum += src[bidx(xx, yy, zz)];
            }
          }
        }
        out[bidx(x, y, z)] = sum / 27;
      }
    }
  }
}

// Returns true if a polarity flip just occurred.
export function tickBarrier(b: BarrierField, mainMean: number): boolean {
  // Bidirectional coupling: main mean modulates cross strength
  // mainMean ∈ roughly [-1, +1] → cross ∈ [0.15, 0.60]
  b.cross = Math.max(0.15, Math.min(0.60, 0.30 + 0.30 * mainMean));

  const next = new Float32Array(BS3);
  diffuse(b.psi, next);

  // diffused next = psi + alpha * (nbr - psi)
  for (let i = 0; i < BS3; i++) {
    next[i] = b.psi[i] + ALPHA * (next[i] - b.psi[i]);
  }

  // Sign-flip injection at barrier faces
  // a_face = psi[A_END - 1, :, :] → injected (negated) into next[B_START - 1, :, :]
  // b_face = psi[B_START, :, :]   → injected (negated) into next[A_END, :, :]
  const aFaceX = A_END - 1;       // z = 5
  const bFaceX = B_START;         // z = 8
  const injectIntoB = B_START - 1; // z = 7
  const injectIntoA = A_END;       // z = 6
  for (let x = 0; x < BS; x++) {
    for (let y = 0; y < BS; y++) {
      const aFace = b.psi[bidx(x, y, aFaceX)];
      const bFace = b.psi[bidx(x, y, bFaceX)];
      next[bidx(x, y, injectIntoB)] += -aFace * b.cross;
      next[bidx(x, y, injectIntoA)] += -bFace * b.cross;
    }
  }

  // Barrier voxels held as neutral averages
  for (let x = 0; x < BS; x++) {
    for (let y = 0; y < BS; y++) {
      const a13 = next[bidx(x, y, A_END - 1)];     // z=5
      const b16 = next[bidx(x, y, B_START)];        // z=8
      const v6 = (a13 + b16) * 0.5;
      next[bidx(x, y, A_END)] = v6;                  // z=6
      next[bidx(x, y, B_START - 1)] = (v6 + b16) * 0.5; // z=7
    }
  }

  // Noise
  for (let i = 0; i < BS3; i++) next[i] += randn() * NOISE;

  // Symmetric self-negation on both halves (skip barrier band)
  for (let x = 0; x < BS; x++) {
    for (let y = 0; y < BS; y++) {
      for (let z = 0; z < A_END; z++)        next[bidx(x, y, z)] = -next[bidx(x, y, z)];
      for (let z = B_START; z < BS; z++)     next[bidx(x, y, z)] = -next[bidx(x, y, z)];
    }
  }

  // Clip to [-1, +1]
  for (let i = 0; i < BS3; i++) {
    if (next[i] > 1) next[i] = 1;
    else if (next[i] < -1) next[i] = -1;
  }

  b.psi = next;
  b.t++;

  // A_mean for polarity tracking
  let aSum = 0, aCnt = 0;
  for (let x = 0; x < BS; x++) {
    for (let y = 0; y < BS; y++) {
      for (let z = 0; z < A_END; z++) { aSum += b.psi[bidx(x, y, z)]; aCnt++; }
    }
  }
  const aMean = aSum / aCnt;
  b.aHistory.push(aMean);
  if (b.aHistory.length > HISTORY_MAX) b.aHistory.shift();

  // Polarity flip detection
  if (b.aHistory.length >= FLIP_DWELL + 1 && b.t - b.lastFlipT >= FLIP_DWELL) {
    const prevSign = b.aHistory[b.aHistory.length - (FLIP_DWELL + 1)] >= 0;
    const curSign = aMean >= 0;
    if (prevSign !== curSign) {
      b.lastFlipT = b.t;
      b.flipCount++;
      return true;
    }
  }
  return false;
}

// ----------------------------------------------------------------------------
// Statistics over the barrier psi.
export function barrierStats(b: BarrierField) {
  let aSum = 0, aCnt = 0, bSum = 0, bCnt = 0, barSum = 0, barCnt = 0;
  for (let x = 0; x < BS; x++) {
    for (let y = 0; y < BS; y++) {
      for (let z = 0; z < BS; z++) {
        const v = b.psi[bidx(x, y, z)];
        if (z < A_END - 1) { aSum += v; aCnt++; }
        else if (z >= B_START + 1) { bSum += v; bCnt++; }
        else { barSum += v; barCnt++; }
      }
    }
  }
  return {
    aMean: aSum / Math.max(1, aCnt),
    bMean: bSum / Math.max(1, bCnt),
    barrierMean: barSum / Math.max(1, barCnt),
  };
}

// ----------------------------------------------------------------------------
// XZ mid-Y slice, returned as a (BS x BS) Float32Array (row-major, [x, z]).
export function barrierXZSlice(b: BarrierField): Float32Array {
  const y = Math.floor(BS / 2);
  const out = new Float32Array(BS * BS);
  for (let x = 0; x < BS; x++) {
    for (let z = 0; z < BS; z++) {
      out[x * BS + z] = b.psi[bidx(x, y, z)];
    }
  }
  return out;
}

// ----------------------------------------------------------------------------
// Render barrier signal scaled to [-0.5, 0.5] and resampled (nearest neighbour)
// from the BS×BS XZ slice broadcast across Y, into an S×S×S Float32Array.
// Used as a weak coupling bias added to the main Ψ field each tick.
export function barrierSignal(b: BarrierField, S: number): Float32Array {
  const out = new Float32Array(S * S * S);
  const yMid = Math.floor(BS / 2);
  for (let x = 0; x < S; x++) {
    const bx = Math.min(BS - 1, Math.floor((x / S) * BS));
    for (let y = 0; y < S; y++) {
      // broadcast across Y from the same XZ slice
      for (let z = 0; z < S; z++) {
        const bz = Math.min(BS - 1, Math.floor((z / S) * BS));
        const v = b.psi[bidx(bx, yMid, bz)];
        out[x * S * S + y * S + z] = v * 0.5;
      }
    }
  }
  return out;
}

// ----------------------------------------------------------------------------
export function serializeBarrier(b: BarrierField): SavedBarrier {
  return {
    psi: Array.from(b.psi),
    cross: b.cross,
    t: b.t,
    aHistory: [...b.aHistory],
    lastFlipT: b.lastFlipT,
    flipCount: b.flipCount,
  };
}

export function reviveBarrier(s: SavedBarrier): BarrierField {
  return {
    psi: Float32Array.from(s.psi),
    cross: s.cross,
    t: s.t,
    aHistory: [...s.aHistory],
    lastFlipT: s.lastFlipT,
    flipCount: s.flipCount,
  };
}

// Constants exposed for visualization (where the yellow barrier lines go)
export const BARRIER_A_END = A_END;
export const BARRIER_B_START = B_START;
