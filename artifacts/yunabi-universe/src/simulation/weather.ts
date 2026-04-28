// ============================================================================
// weather.ts — WeatherSystem: transient Ψ field perturbations
// ----------------------------------------------------------------------------
// Five weather kinds, each a Gaussian field modifier lasting N ticks:
//   eddy          — local +Ψ blob (food bonus)
//   drought       — local −Ψ blob (food penalty)
//   thermal_bloom — strong +Ψ injection
//   signal_storm  — chemical signal noise + mild Ψ jitter
//   cold_snap     — global Ψ attenuation
//
// Applied to the main combined lattice each tick (in-place). Returns a list
// of events to log when a new event spawns or expires.
// ============================================================================

export type WeatherKind = "eddy" | "drought" | "thermal_bloom" | "signal_storm" | "cold_snap";

const TICK_PROB = 0.04;
const MAX_ACTIVE = 2;

interface ParamRange {
  duration: [number, number];
  strength: [number, number];
  radius: [number, number];
}

// Tuned for the S=40 lattice (close to original 32³ grid scale)
const PARAMS: Record<WeatherKind, ParamRange> = {
  eddy:          { duration: [10, 25], strength: [0.08, 0.25], radius: [4.0,  8.0] },
  drought:       { duration: [15, 35], strength: [0.10, 0.35], radius: [6.0, 12.0] },
  thermal_bloom: { duration: [5,  15], strength: [0.15, 0.45], radius: [4.0,  9.0] },
  signal_storm:  { duration: [8,  18], strength: [0.25, 0.65], radius: [6.0, 12.0] },
  cold_snap:     { duration: [12, 25], strength: [0.04, 0.18], radius: [12.0, 20.0] },
};

const KINDS: WeatherKind[] = ["eddy", "drought", "thermal_bloom", "signal_storm", "cold_snap"];

export interface WeatherEvent {
  kind: WeatherKind;
  startT: number;
  duration: number;
  strength: number;
  cx: number; cy: number; cz: number;
  radius: number;
  ticksLeft: number;
}

export interface SavedWeather {
  active: WeatherEvent[];
}

export interface WeatherSystem {
  active: WeatherEvent[];
}

export interface WeatherTickResult {
  spawned?: { kind: WeatherKind; description: string };
  expired?: WeatherKind[];
}

// ----------------------------------------------------------------------------
export function createWeather(): WeatherSystem {
  return { active: [] };
}

// Gaussian envelope at (cx,cy,cz) with std ≈ radius, toroidal distance.
function gauss(out: Float32Array, cx: number, cy: number, cz: number, radius: number, S: number): void {
  const sigma2 = 2.0 * Math.max(radius, 0.1) * Math.max(radius, 0.1);
  for (let x = 0; x < S; x++) {
    let dx = Math.abs(x - cx); dx = Math.min(dx, S - dx);
    for (let y = 0; y < S; y++) {
      let dy = Math.abs(y - cy); dy = Math.min(dy, S - dy);
      for (let z = 0; z < S; z++) {
        let dz = Math.abs(z - cz); dz = Math.min(dz, S - dz);
        const d2 = dx * dx + dy * dy + dz * dz;
        out[x * S * S + y * S + z] = Math.exp(-d2 / sigma2);
      }
    }
  }
}

function applyBlob(field: Float32Array, ev: WeatherEvent, delta: number, S: number, scratch: Float32Array): void {
  gauss(scratch, ev.cx, ev.cy, ev.cz, ev.radius, S);
  const N = S * S * S;
  for (let i = 0; i < N; i++) {
    field[i] += delta * scratch[i];
    if (field[i] > 1) field[i] = 1;
    else if (field[i] < -1) field[i] = -1;
  }
}

// ----------------------------------------------------------------------------
// Tick: maybe spawn one new event, apply all active events to `field`,
// expire those whose timer is up. `field` is modified in-place. `S` is the
// per-axis lattice size of `field`.
export function tickWeather(
  ws: WeatherSystem,
  field: Float32Array,
  S: number,
  t: number,
): WeatherTickResult {
  const result: WeatherTickResult = {};

  // Spawn?
  if (ws.active.length < MAX_ACTIVE && Math.random() < TICK_PROB) {
    const kind = KINDS[Math.floor(Math.random() * KINDS.length)];
    const p = PARAMS[kind];
    const duration = Math.floor(p.duration[0] + Math.random() * (p.duration[1] - p.duration[0] + 1));
    const strength = p.strength[0] + Math.random() * (p.strength[1] - p.strength[0]);
    const radius = p.radius[0] + Math.random() * (p.radius[1] - p.radius[0]);
    const ev: WeatherEvent = {
      kind, startT: t, duration, strength,
      cx: Math.floor(Math.random() * S),
      cy: Math.floor(Math.random() * S),
      cz: Math.floor(Math.random() * S),
      radius,
      ticksLeft: duration,
    };
    ws.active.push(ev);
    result.spawned = {
      kind,
      description: `${kind} str=${strength.toFixed(2)} r=${radius.toFixed(1)} dur=${duration}t @ (${ev.cx},${ev.cy},${ev.cz})`,
    };
  }

  // Apply
  const scratch = new Float32Array(S * S * S);
  for (const ev of ws.active) {
    switch (ev.kind) {
      case "eddy":
      case "thermal_bloom":
        applyBlob(field, ev, +ev.strength, S, scratch);
        break;
      case "drought":
        applyBlob(field, ev, -ev.strength, S, scratch);
        break;
      case "signal_storm": {
        // Noisy local jitter
        const jitter = (Math.random() * 0.08) - 0.04;
        applyBlob(field, ev, jitter, S, scratch);
        break;
      }
      case "cold_snap": {
        // Global attenuation toward zero
        const k = Math.max(0.0, 1.0 - ev.strength);
        const N = S * S * S;
        for (let i = 0; i < N; i++) field[i] *= k;
        break;
      }
    }
    ev.ticksLeft -= 1;
  }

  // Expire
  const expired: WeatherKind[] = [];
  ws.active = ws.active.filter(ev => {
    if (ev.ticksLeft <= 0) { expired.push(ev.kind); return false; }
    return true;
  });
  if (expired.length > 0) result.expired = expired;

  return result;
}

// ----------------------------------------------------------------------------
export function weatherStats(ws: WeatherSystem) {
  const counts: Partial<Record<WeatherKind, number>> = {};
  for (const ev of ws.active) counts[ev.kind] = (counts[ev.kind] ?? 0) + 1;
  return {
    activeCount: ws.active.length,
    activeKinds: ws.active.map(ev => ev.kind),
    counts,
  };
}

export function serializeWeather(ws: WeatherSystem): SavedWeather {
  return { active: ws.active.map(ev => ({ ...ev })) };
}

export function reviveWeather(s: SavedWeather): WeatherSystem {
  return { active: s.active.map(ev => ({ ...ev })) };
}
