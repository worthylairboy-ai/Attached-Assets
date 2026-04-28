// ============================================================================
// patterns.ts — PatternDetector: per-voxel stability tracking + prime events
// ----------------------------------------------------------------------------
// Tracks how long each voxel has been continuously "alive" (|psi| > threshold).
//
// Each tick:
//   - Alive cells accumulate age; dead cells reset to 0
//   - NEW event fires when a burst of voxels just crossed STABLE_MIN_AGE
//   - IRREDUCIBLE event fires when max stable age crosses a milestone
// ============================================================================

const ALIVE_THRESH = 0.50;        // |combined| > this counts as alive
const STABLE_MIN_AGE = 3;         // ticks alive before "stably alive"
const NEW_CELL_THRESH = 8;        // newly-stable cells per tick to fire NEW
const IRRED_MILESTONES = [30, 60, 100, 150, 200];

export interface PatternDetector {
  ageMap: Int32Array;       // same length as the lattice
  irredFired: Set<number>;
  lastNewT: number;
  irreducibleAge: number;
  newBurstCount: number;    // total NEW events fired this run
  longestStreak: number;    // cumulative max ever seen
}

export interface SavedPatterns {
  ageMap: number[];
  irredFired: number[];
  lastNewT: number;
  irreducibleAge: number;
  newBurstCount: number;
  longestStreak: number;
}

export interface PatternEvent {
  kind: "NEW" | "IRREDUCIBLE";
  description: string;
  newlyStable?: number;
  milestone?: number;
  cellCount?: number;
}

// ----------------------------------------------------------------------------
export function createPatterns(N: number): PatternDetector {
  return {
    ageMap: new Int32Array(N),
    irredFired: new Set(),
    lastNewT: -1,
    irreducibleAge: 0,
    newBurstCount: 0,
    longestStreak: 0,
  };
}

// `field` is the signed combined lattice; we use |field| > threshold as alive.
export function detectPatterns(d: PatternDetector, field: Float32Array, t: number): PatternEvent[] {
  const N = field.length;
  let maxAge = 0;
  let newlyStable = 0;
  for (let i = 0; i < N; i++) {
    const alive = Math.abs(field[i]) > ALIVE_THRESH;
    if (alive) {
      d.ageMap[i] += 1;
      if (d.ageMap[i] === STABLE_MIN_AGE) newlyStable++;
      if (d.ageMap[i] > maxAge) maxAge = d.ageMap[i];
    } else {
      d.ageMap[i] = 0;
    }
  }
  d.irreducibleAge = maxAge;
  if (maxAge > d.longestStreak) d.longestStreak = maxAge;

  // Re-arm milestones if max age fell below them — collapsed structures can
  // re-emerge and re-fire the same milestone.
  const refreshed = new Set<number>();
  for (const ms of d.irredFired) {
    if (maxAge >= ms) refreshed.add(ms);
  }
  d.irredFired = refreshed;

  const events: PatternEvent[] = [];

  if (newlyStable >= NEW_CELL_THRESH) {
    d.lastNewT = t;
    d.newBurstCount += 1;
    events.push({
      kind: "NEW",
      description: `${newlyStable} voxels reached stable age`,
      newlyStable,
    });
  }

  for (const ms of IRRED_MILESTONES) {
    if (!d.irredFired.has(ms) && maxAge >= ms) {
      d.irredFired.add(ms);
      let count = 0;
      for (let i = 0; i < N; i++) if (d.ageMap[i] >= ms) count++;
      events.push({
        kind: "IRREDUCIBLE",
        description: `structure persisted ${ms} ticks (${count} voxel${count === 1 ? "" : "s"})`,
        milestone: ms,
        cellCount: count,
      });
    }
  }

  return events;
}

export function aliveStableCount(d: PatternDetector): number {
  let c = 0;
  for (let i = 0; i < d.ageMap.length; i++) if (d.ageMap[i] >= STABLE_MIN_AGE) c++;
  return c;
}

export function noveltyDrought(d: PatternDetector, t: number): number {
  if (d.lastNewT < 0) return t;
  return Math.max(0, t - d.lastNewT);
}

export function serializePatterns(d: PatternDetector): SavedPatterns {
  return {
    ageMap: Array.from(d.ageMap),
    irredFired: Array.from(d.irredFired),
    lastNewT: d.lastNewT,
    irreducibleAge: d.irreducibleAge,
    newBurstCount: d.newBurstCount,
    longestStreak: d.longestStreak,
  };
}

export function revivePatterns(s: SavedPatterns): PatternDetector {
  return {
    ageMap: Int32Array.from(s.ageMap),
    irredFired: new Set(s.irredFired),
    lastNewT: s.lastNewT,
    irreducibleAge: s.irreducibleAge,
    newBurstCount: s.newBurstCount,
    longestStreak: s.longestStreak,
  };
}
