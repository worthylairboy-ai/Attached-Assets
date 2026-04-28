// Yunabi Agent Ecosystem — Stages 1–16
// Self-contained agent layer that lives on top of the cellular-automaton lattice.
// Implements: 13-gene genome, kin selection, signals, seasons, niche construction,
// pathogens, territory marking, formal speciation, Red Queen tracking,
// group selection (Price decomposition), neural brains, macro-evolution events.

export const S = 40;
export const N = S * S * S;

export const MAX_AGENTS = 400;
export const INITIAL_AGENTS = 120;

export const BUILD_EFFICIENCY = 0.12;
export const BUILD_COST_RATIO = 0.40;

export const PATHOGEN_SPREAD = 0.18;
export const PATHOGEN_DECAY = 0.96;
export const PATHOGEN_DAMAGE = 0.04;
export const PATHOGEN_SEED_P = 0.0008;

export const TERRITORY_DECAY = 0.96;
export const TERRITORY_DEPOSIT = 0.05;

export const SIGNAL_DECAY = 0.92;

export const SEASON_PERIOD = 600;

export const SPECIES_COMPAT_THRESH = 800;
export const ALTRUISM_RANGE_SQ = 4; // squared chebyshev-ish
export const PRED_TRANSFER = 0.55;

export const RESOURCE_REGEN_K = 0.06;
export const RESOURCE_MAX = 6;

export const REPRO_COST = 0.55;
export const ENERGY_INIT = 5;
export const ENERGY_MAX = 14;

export const MACRO_EVENT_P = 0.0006;

const NUM_GENES = 13;

// Brain: 6-input → 4-hidden → 1-output
const BRAIN_IN = 6;
const BRAIN_HID = 4;

// ---------- Helpers ----------
export function idx(x: number, y: number, z: number): number {
  return x * S * S + y * S + z;
}
export function unidx(i: number): [number, number, number] {
  const x = Math.floor(i / (S * S));
  const y = Math.floor((i % (S * S)) / S);
  const z = i % S;
  return [x, y, z];
}

// Precomputed neighbor list (6-connected, periodic boundaries)
export const NEIGHBORS6: number[][] = (() => {
  const out: number[][] = [];
  for (let i = 0; i < N; i++) {
    const [x, y, z] = unidx(i);
    const ns: number[] = [];
    ns.push(idx((x + 1) % S, y, z));
    ns.push(idx((x - 1 + S) % S, y, z));
    ns.push(idx(x, (y + 1) % S, z));
    ns.push(idx(x, (y - 1 + S) % S, z));
    ns.push(idx(x, y, (z + 1) % S));
    ns.push(idx(x, y, (z - 1 + S) % S));
    out.push(ns);
  }
  return out;
})();

function rand(): number { return Math.random(); }
function randn(): number {
  let u = 0, v = 0;
  while (!u) u = Math.random();
  while (!v) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}
function clamp(x: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, x));
}

// ---------- Types ----------
export interface Genome {
  senseRadius: number;     // 0.5..3
  moveBias: number;        // 0..1
  eatRate: number;         // 0..1
  metabolicCost: number;   // 0.05..0.4
  reproduceAt: number;     // 4..12
  mutationRate: number;    // 0..0.3
  altruism: number;        // 0..1
  predatorBias: number;    // 0..1
  buildRate: number;       // 0..1
  memoryWeight: number;    // 0..1
  signalSensitivity: number; // 0..1
  signalEmitRate: number;  // 0..1
  immunity: number;        // 0..1
}

export interface NeuralBrain {
  w1: Float32Array; // BRAIN_HID*BRAIN_IN
  w2: Float32Array; // 1*BRAIN_HID
}

export interface Agent {
  id: number;
  pos: number;
  energy: number;
  age: number;
  cladeId: number;
  parentId: number;
  speciesKey: number;
  genome: Genome;
  memory: Float32Array; // length N, EMA per-cell
  brain: NeuralBrain;
}

export interface Speciation {
  speciesKey: number;
  founded: number;
  members: number;
  extinctAt: number | null;
}

export interface RedQueenSample {
  t: number;
  predEat: number;
  preyMove: number;
  preyMetab: number;
  armsRace: boolean;
}

export interface MacroEvent {
  t: number;
  type: string;
  description: string;
}

export interface World {
  agents: Agent[];
  resource: Float32Array;
  pathogen: Float32Array;
  territory: Float32Array; // signed: encoded clade signal
  signalFood: Float32Array;
  signalDanger: Float32Array;
  speciesRegistry: Map<number, Speciation>;
  cladeColors: Map<number, [number, number, number]>;
  redQueen: RedQueenSample[];
  events: MacroEvent[];
  groupSelectionLog: number[];
  nextAgentId: number;
  nextCladeId: number;
  tick: number;
}

// ---------- Construction ----------
export function randomGenome(): Genome {
  return {
    senseRadius: 0.5 + rand() * 2.5,
    moveBias: rand(),
    eatRate: 0.2 + rand() * 0.7,
    metabolicCost: 0.08 + rand() * 0.18,
    reproduceAt: 4 + rand() * 6,
    mutationRate: 0.03 + rand() * 0.15,
    altruism: rand() * 0.6,
    predatorBias: rand(),
    buildRate: rand() * 0.7,
    memoryWeight: rand(),
    signalSensitivity: rand(),
    signalEmitRate: rand() * 0.7,
    immunity: rand() * 0.6,
  };
}

function mutateGene(v: number, rate: number, lo: number, hi: number): number {
  return clamp(v + randn() * rate * (hi - lo) * 0.5, lo, hi);
}

export function mutateGenome(g: Genome): Genome {
  const r = g.mutationRate;
  return {
    senseRadius: mutateGene(g.senseRadius, r, 0.5, 3),
    moveBias: mutateGene(g.moveBias, r, 0, 1),
    eatRate: mutateGene(g.eatRate, r, 0.05, 1),
    metabolicCost: mutateGene(g.metabolicCost, r, 0.05, 0.4),
    reproduceAt: mutateGene(g.reproduceAt, r, 4, 12),
    mutationRate: clamp(g.mutationRate + randn() * 0.02, 0.01, 0.3),
    altruism: mutateGene(g.altruism, r, 0, 1),
    predatorBias: mutateGene(g.predatorBias, r, 0, 1),
    buildRate: mutateGene(g.buildRate, r, 0, 1),
    memoryWeight: mutateGene(g.memoryWeight, r, 0, 1),
    signalSensitivity: mutateGene(g.signalSensitivity, r, 0, 1),
    signalEmitRate: mutateGene(g.signalEmitRate, r, 0, 1),
    immunity: mutateGene(g.immunity, r, 0, 1),
  };
}

function makeBrain(): NeuralBrain {
  const w1 = new Float32Array(BRAIN_HID * BRAIN_IN);
  const w2 = new Float32Array(BRAIN_HID);
  for (let i = 0; i < w1.length; i++) w1[i] = randn() * 0.6;
  for (let i = 0; i < w2.length; i++) w2[i] = randn() * 0.6;
  return { w1, w2 };
}

function mutateBrain(b: NeuralBrain, rate: number): NeuralBrain {
  const w1 = new Float32Array(b.w1.length);
  const w2 = new Float32Array(b.w2.length);
  for (let i = 0; i < w1.length; i++) w1[i] = b.w1[i] + randn() * rate * 0.4;
  for (let i = 0; i < w2.length; i++) w2[i] = b.w2[i] + randn() * rate * 0.4;
  return { w1, w2 };
}

function brainForward(b: NeuralBrain, inputs: number[]): number {
  const h = new Float32Array(BRAIN_HID);
  for (let j = 0; j < BRAIN_HID; j++) {
    let s = 0;
    for (let i = 0; i < BRAIN_IN; i++) s += b.w1[j * BRAIN_IN + i] * inputs[i];
    h[j] = Math.tanh(s);
  }
  let o = 0;
  for (let j = 0; j < BRAIN_HID; j++) o += b.w2[j] * h[j];
  return Math.tanh(o);
}

function speciesKeyOf(g: Genome): number {
  // Discretized hash of genome → 16-bit key
  const buckets = [
    Math.round(g.senseRadius * 2),
    Math.round(g.eatRate * 8),
    Math.round(g.metabolicCost * 16),
    Math.round(g.reproduceAt),
    Math.round(g.predatorBias * 8),
    Math.round(g.buildRate * 8),
    Math.round(g.memoryWeight * 8),
    Math.round(g.immunity * 8),
  ];
  let h = 2166136261;
  for (const b of buckets) {
    h ^= b + 0x9e3779b9;
    h = Math.imul(h, 16777619);
  }
  return (h >>> 0) & 0xffff;
}

function cladeColor(id: number): [number, number, number] {
  // Golden-angle hue distribution
  const hue = (id * 0.61803398875) % 1;
  // HSL → RGB (s=0.85, l=0.55)
  const s = 0.85, l = 0.55;
  const c = (1 - Math.abs(2 * l - 1)) * s;
  const x = c * (1 - Math.abs(((hue * 6) % 2) - 1));
  const m = l - c / 2;
  let r = 0, g = 0, b = 0;
  if (hue < 1 / 6) [r, g, b] = [c, x, 0];
  else if (hue < 2 / 6) [r, g, b] = [x, c, 0];
  else if (hue < 3 / 6) [r, g, b] = [0, c, x];
  else if (hue < 4 / 6) [r, g, b] = [0, x, c];
  else if (hue < 5 / 6) [r, g, b] = [x, 0, c];
  else [r, g, b] = [c, 0, x];
  return [r + m, g + m, b + m];
}

function makeAgent(world: World, pos: number, parentGenome: Genome | null, parentCladeId: number | null, parentBrain: NeuralBrain | null, parentId: number): Agent {
  const genome = parentGenome ? mutateGenome(parentGenome) : randomGenome();
  const brain = parentBrain ? mutateBrain(parentBrain, genome.mutationRate) : makeBrain();
  const cladeId = parentCladeId ?? world.nextCladeId++;
  if (!world.cladeColors.has(cladeId)) world.cladeColors.set(cladeId, cladeColor(cladeId));
  const speciesKey = speciesKeyOf(genome);
  return {
    id: world.nextAgentId++,
    pos, energy: ENERGY_INIT, age: 0,
    cladeId, parentId, speciesKey, genome,
    memory: new Float32Array(N),
    brain,
  };
}

export function createWorld(): World {
  const world: World = {
    agents: [],
    resource: new Float32Array(N),
    pathogen: new Float32Array(N),
    territory: new Float32Array(N),
    signalFood: new Float32Array(N),
    signalDanger: new Float32Array(N),
    speciesRegistry: new Map(),
    cladeColors: new Map(),
    redQueen: [],
    events: [],
    groupSelectionLog: [],
    nextAgentId: 1,
    nextCladeId: 1,
    tick: 0,
  };
  // Seed initial population, each agent its own clade for diversity
  for (let i = 0; i < INITIAL_AGENTS; i++) {
    const pos = Math.floor(rand() * N);
    const a = makeAgent(world, pos, null, null, null, 0);
    world.agents.push(a);
  }
  return world;
}

// ---------- Tick ----------
export function tickWorld(world: World, latticeAbs: Float32Array): void {
  world.tick++;
  const t = world.tick;

  // ── Resource regen toward lattice energy ──
  for (let i = 0; i < N; i++) {
    const target = Math.min(RESOURCE_MAX, latticeAbs[i] * 1.5);
    world.resource[i] = world.resource[i] * (1 - RESOURCE_REGEN_K) + target * RESOURCE_REGEN_K;
  }

  // ── Decay fields ──
  for (let i = 0; i < N; i++) {
    world.pathogen[i] *= PATHOGEN_DECAY;
    world.territory[i] *= TERRITORY_DECAY;
    world.signalFood[i] *= SIGNAL_DECAY;
    world.signalDanger[i] *= SIGNAL_DECAY;
    if (rand() < PATHOGEN_SEED_P) world.pathogen[i] += 0.4 + rand() * 0.4;
  }

  // ── Season factor: spring bloom (1.3x) → winter crunch (0.7x) ──
  const seasonFactor = 1 + 0.3 * Math.sin((t / SEASON_PERIOD) * Math.PI * 2);

  // ── Macro events (stage 16) ──
  if (rand() < MACRO_EVENT_P) rollMacroEvent(world);

  // ── Per-agent step (shuffled) ──
  const order = world.agents.map((_, i) => i);
  for (let i = order.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [order[i], order[j]] = [order[j], order[i]];
  }

  const newborns: Agent[] = [];
  const dead = new Set<number>();

  for (const ai of order) {
    const a = world.agents[ai];
    if (dead.has(ai)) continue;
    a.age++;

    const cellPathogen = world.pathogen[a.pos];
    // Pathogen damage (Stage 10)
    a.energy -= cellPathogen * (1 - a.genome.immunity) * PATHOGEN_DAMAGE * 4;

    // ── Movement: score 6 neighbors + stay ──
    const candidates = [a.pos, ...NEIGHBORS6[a.pos]];
    let bestScore = -Infinity, bestPos = a.pos;
    for (const cp of candidates) {
      // Brain inputs
      const inputs = [
        Math.tanh(world.resource[cp] / 3),
        Math.tanh((world.resource[cp] - world.resource[a.pos]) / 2),
        Math.tanh(world.signalFood[cp] - world.signalDanger[cp]),
        Math.tanh(a.memory[cp] / 3),
        Math.tanh(world.territory[cp] - encodeTerritory(a.cladeId)),
        Math.tanh(world.pathogen[cp] * 2),
      ];
      const brainOut = brainForward(a.brain, inputs);

      let score = 0;
      score += world.resource[cp] * a.genome.eatRate;
      score += a.memory[cp] * a.genome.memoryWeight * 0.8;
      score += (world.signalFood[cp] - world.signalDanger[cp]) * a.genome.signalSensitivity;
      score -= world.pathogen[cp] * (1 - a.genome.immunity) * 1.5;
      // Territory: prefer own clade marker
      const ownMark = encodeTerritory(a.cladeId);
      const matches = Math.abs(world.territory[cp] - ownMark) < 0.12;
      score += (matches ? 0.4 : -0.15) * a.genome.buildRate;
      // Brain modulation × moveBias
      score += brainOut * a.genome.moveBias * 0.6;
      // Penalty for staying if low energy
      if (cp === a.pos && a.energy < 3) score -= 0.4;
      // Sense radius: ignore distant cells
      const dist = chebyshev(a.pos, cp);
      if (dist > a.genome.senseRadius + 0.5) continue;

      if (score > bestScore) { bestScore = score; bestPos = cp; }
    }
    a.pos = bestPos;

    // ── Eat from resource (Stage 9: also build) ──
    const eaten = Math.min(world.resource[a.pos] * a.genome.eatRate * 0.5, 1.5);
    world.resource[a.pos] -= eaten;
    a.energy += eaten * seasonFactor;

    // Niche construction: deposit Ψ proportional to build_rate (Stage 9)
    const deposit = a.genome.buildRate * a.energy * BUILD_EFFICIENCY;
    if (deposit > 0.001) {
      world.resource[a.pos] = Math.min(RESOURCE_MAX, world.resource[a.pos] + deposit);
      a.energy -= deposit * BUILD_COST_RATIO;
      // Territory marking (Stage 11)
      const mark = encodeTerritory(a.cladeId);
      world.territory[a.pos] = world.territory[a.pos] * (1 - TERRITORY_DEPOSIT) + mark * TERRITORY_DEPOSIT;
    }

    // ── Emit signals ──
    const signalAmt = a.genome.signalEmitRate * 0.3;
    if (a.energy > 4) {
      world.signalFood[a.pos] += signalAmt; // satisfied → emit food signal
    } else if (a.energy < 1.5 || cellPathogen > 0.3) {
      world.signalDanger[a.pos] += signalAmt; // danger
    }

    // ── Update memory EMA ──
    for (let i = 0; i < N; i++) a.memory[i] = a.memory[i] * 0.95 + world.resource[i] * 0.05;

    // ── Pathogen: deposit into voxel from this agent ──
    world.pathogen[a.pos] += (1 - a.genome.immunity) * PATHOGEN_SPREAD * 0.05;

    // ── Metabolic cost (immunity has cost; predators pay slightly more) ──
    const metab = a.genome.metabolicCost * (1 + a.genome.immunity * 0.4) * (1 + a.genome.predatorBias * 0.2);
    a.energy -= metab / Math.max(0.6, seasonFactor);

    // Clamp
    a.energy = Math.min(ENERGY_MAX, a.energy);

    if (a.energy <= 0) { dead.add(ai); continue; }

    // ── Predator/prey at same cell ──
    if (a.genome.predatorBias > 0.55) {
      for (let bi = 0; bi < world.agents.length; bi++) {
        if (bi === ai || dead.has(bi)) continue;
        const b = world.agents[bi];
        if (b.pos !== a.pos) continue;
        if (b.genome.predatorBias < 0.45) {
          const transfer = Math.min(b.energy * PRED_TRANSFER, 4);
          b.energy -= transfer;
          a.energy += transfer * 0.7;
          // Predator spreads pathogen
          world.pathogen[a.pos] += 0.15;
          if (b.energy <= 0) dead.add(bi);
          break;
        }
      }
    }

    // ── Altruism: share with kin nearby ──
    if (a.genome.altruism > 0.25 && a.energy > 6) {
      for (let bi = 0; bi < world.agents.length; bi++) {
        if (bi === ai || dead.has(bi)) continue;
        const b = world.agents[bi];
        if (b.cladeId !== a.cladeId) continue;
        const dsq = chebyshev(a.pos, b.pos);
        if (dsq > ALTRUISM_RANGE_SQ) continue;
        if (b.energy < a.energy - 2) {
          const give = a.genome.altruism * 0.3;
          a.energy -= give;
          b.energy += give * 0.85;
          break;
        }
      }
    }

    // ── Reproduction ──
    if (a.energy >= a.genome.reproduceAt && world.agents.length + newborns.length < MAX_AGENTS) {
      const childPos = NEIGHBORS6[a.pos][Math.floor(rand() * 6)];
      const child = makeAgent(world, childPos, a.genome, a.cladeId, a.brain, a.id);
      a.energy *= (1 - REPRO_COST);
      newborns.push(child);
    }
  }

  // Apply deaths and births
  if (dead.size > 0) {
    world.agents = world.agents.filter((_, i) => !dead.has(i));
  }
  for (const c of newborns) world.agents.push(c);

  // ── Update species registry (Stage 12) ──
  updateSpecies(world);

  // ── Red Queen tracking (Stage 13) ──
  if (t % 10 === 0) sampleRedQueen(world);

  // ── Group selection / Price decomposition (Stage 14) ──
  if (t % 8 === 0) sampleGroupSelection(world);

  // ── Anti-extinction: if pop drops too low, panspermia ──
  if (world.agents.length < 4) {
    for (let i = 0; i < 6; i++) {
      const pos = Math.floor(rand() * N);
      world.agents.push(makeAgent(world, pos, null, null, null, 0));
    }
    world.events.push({ t, type: "panspermia", description: `Population collapsed → 6 fresh founders seeded.` });
    if (world.events.length > 40) world.events.shift();
  }
}

function chebyshev(a: number, b: number): number {
  const [ax, ay, az] = unidx(a);
  const [bx, by, bz] = unidx(b);
  const dx = Math.min(Math.abs(ax - bx), S - Math.abs(ax - bx));
  const dy = Math.min(Math.abs(ay - by), S - Math.abs(ay - by));
  const dz = Math.min(Math.abs(az - bz), S - Math.abs(az - bz));
  return Math.max(dx, dy, dz);
}

function encodeTerritory(cladeId: number): number {
  // Map clade id to a compact float in [-1, 1]
  return ((cladeId * 2654435761) % 1024) / 512 - 1;
}

function updateSpecies(world: World): void {
  // Recount species memberships
  const counts = new Map<number, number>();
  for (const a of world.agents) {
    counts.set(a.speciesKey, (counts.get(a.speciesKey) ?? 0) + 1);
  }
  const t = world.tick;
  // New species
  for (const [k, n] of counts) {
    const reg = world.speciesRegistry.get(k);
    if (!reg && n >= 3) {
      world.speciesRegistry.set(k, { speciesKey: k, founded: t, members: n, extinctAt: null });
      world.events.push({ t, type: "speciation", description: `Species #${k & 0xfff} arose with ${n} members.` });
      if (world.events.length > 40) world.events.shift();
    } else if (reg) {
      reg.members = n;
      if (reg.extinctAt !== null) reg.extinctAt = null;
    }
  }
  // Extinctions
  for (const [k, reg] of world.speciesRegistry) {
    if (!counts.has(k) && reg.extinctAt === null) {
      reg.members = 0;
      reg.extinctAt = t;
      world.events.push({ t, type: "extinction", description: `Species #${k & 0xfff} went extinct after ${t - reg.founded} ticks.` });
      if (world.events.length > 40) world.events.shift();
    }
  }
}

function sampleRedQueen(world: World): void {
  const preds = world.agents.filter(a => a.genome.predatorBias > 0.65);
  const prey = world.agents.filter(a => a.genome.predatorBias < 0.35);
  if (preds.length < 2 || prey.length < 2) return;
  const predEat = preds.reduce((s, a) => s + a.genome.eatRate, 0) / preds.length;
  const preyMove = prey.reduce((s, a) => s + a.genome.moveBias, 0) / prey.length;
  const preyMetab = prey.reduce((s, a) => s + a.genome.metabolicCost, 0) / prey.length;

  const last = world.redQueen[world.redQueen.length - 1];
  let armsRace = false;
  if (last) {
    const predRise = predEat > last.predEat + 0.005;
    const preyRise = preyMove > last.preyMove + 0.005;
    armsRace = predRise && preyRise;
  }
  world.redQueen.push({ t: world.tick, predEat, preyMove, preyMetab, armsRace });
  if (world.redQueen.length > 60) world.redQueen.shift();
}

function sampleGroupSelection(world: World): void {
  if (world.agents.length < 4) return;
  const groups = new Map<number, Agent[]>();
  for (const a of world.agents) {
    const arr = groups.get(a.cladeId) ?? [];
    arr.push(a); groups.set(a.cladeId, arr);
  }
  const grand = world.agents.reduce((s, a) => s + a.energy, 0) / world.agents.length;
  let between = 0, within = 0;
  for (const [, members] of groups) {
    const gm = members.reduce((s, a) => s + a.energy, 0) / members.length;
    between += (gm - grand) * (gm - grand);
    let wv = 0;
    for (const a of members) wv += (a.energy - gm) * (a.energy - gm);
    within += wv / Math.max(1, members.length);
  }
  const ratio = between / Math.max(1e-6, between + within);
  world.groupSelectionLog.push(ratio);
  if (world.groupSelectionLog.length > 60) world.groupSelectionLog.shift();
}

function rollMacroEvent(world: World): void {
  const events = ["heatwave", "ice-age", "plague", "fertility-bloom", "resource-collapse"];
  const type = events[Math.floor(rand() * events.length)];
  const t = world.tick;
  switch (type) {
    case "heatwave":
      for (const a of world.agents) a.energy *= 0.7;
      world.events.push({ t, type, description: `Heatwave drained 30% energy from all agents.` });
      break;
    case "ice-age":
      for (let i = 0; i < N; i++) world.resource[i] *= 0.4;
      world.events.push({ t, type, description: `Ice age — global resource cut to 40%.` });
      break;
    case "plague":
      for (let i = 0; i < N; i++) world.pathogen[i] += 0.6 + rand() * 0.4;
      world.events.push({ t, type, description: `Plague — pathogen surged worldwide.` });
      break;
    case "fertility-bloom":
      for (let i = 0; i < N; i++) world.resource[i] = Math.min(RESOURCE_MAX, world.resource[i] + 2);
      world.events.push({ t, type, description: `Fertility bloom — resources surged.` });
      break;
    case "resource-collapse":
      for (let i = 0; i < N; i++) world.resource[i] *= 0.2;
      world.events.push({ t, type, description: `Resource collapse — 80% of food vanished.` });
      break;
  }
  if (world.events.length > 40) world.events.shift();
}

// ---------- Stats helpers ----------
export function worldStats(world: World) {
  const pop = world.agents.length;
  const speciesAlive = Array.from(world.speciesRegistry.values()).filter(s => s.extinctAt === null && s.members > 0).length;
  const cladesAlive = new Set(world.agents.map(a => a.cladeId)).size;
  let avgEnergy = 0, avgPathogen = 0, avgImmunity = 0, avgPredBias = 0, avgBuild = 0, avgAltruism = 0;
  for (const a of world.agents) {
    avgEnergy += a.energy;
    avgPathogen += world.pathogen[a.pos];
    avgImmunity += a.genome.immunity;
    avgPredBias += a.genome.predatorBias;
    avgBuild += a.genome.buildRate;
    avgAltruism += a.genome.altruism;
  }
  if (pop > 0) {
    avgEnergy /= pop; avgPathogen /= pop; avgImmunity /= pop;
    avgPredBias /= pop; avgBuild /= pop; avgAltruism /= pop;
  }
  const groupRatio = world.groupSelectionLog.length > 0
    ? world.groupSelectionLog[world.groupSelectionLog.length - 1] : 0;
  const armsRace = world.redQueen.slice(-6).some(s => s.armsRace);
  const seasonFactor = 1 + 0.3 * Math.sin((world.tick / SEASON_PERIOD) * Math.PI * 2);
  return {
    pop, speciesAlive, cladesAlive,
    avgEnergy, avgPathogen, avgImmunity, avgPredBias, avgBuild, avgAltruism,
    groupRatio, armsRace, seasonFactor, tick: world.tick,
    events: world.events.slice(-6),
  };
}

// ---------- Persistence ----------
export interface SavedWorld {
  agents: Array<{
    id: number; pos: number; energy: number; age: number;
    cladeId: number; parentId: number; speciesKey: number;
    genome: Genome;
    memory: number[];
    brainW1: number[]; brainW2: number[];
  }>;
  resource: number[];
  pathogen: number[];
  territory: number[];
  signalFood: number[];
  signalDanger: number[];
  speciesRegistry: Array<[number, Speciation]>;
  cladeColors: Array<[number, [number, number, number]]>;
  redQueen: RedQueenSample[];
  events: MacroEvent[];
  groupSelectionLog: number[];
  nextAgentId: number;
  nextCladeId: number;
  tick: number;
}

export function serializeWorld(w: World): SavedWorld {
  return {
    agents: w.agents.map(a => ({
      id: a.id, pos: a.pos, energy: a.energy, age: a.age,
      cladeId: a.cladeId, parentId: a.parentId, speciesKey: a.speciesKey,
      genome: { ...a.genome },
      memory: Array.from(a.memory),
      brainW1: Array.from(a.brain.w1),
      brainW2: Array.from(a.brain.w2),
    })),
    resource: Array.from(w.resource),
    pathogen: Array.from(w.pathogen),
    territory: Array.from(w.territory),
    signalFood: Array.from(w.signalFood),
    signalDanger: Array.from(w.signalDanger),
    speciesRegistry: Array.from(w.speciesRegistry.entries()),
    cladeColors: Array.from(w.cladeColors.entries()),
    redQueen: [...w.redQueen],
    events: [...w.events],
    groupSelectionLog: [...w.groupSelectionLog],
    nextAgentId: w.nextAgentId,
    nextCladeId: w.nextCladeId,
    tick: w.tick,
  };
}

export function reviveWorld(s: SavedWorld): World {
  return {
    agents: s.agents.map(a => ({
      id: a.id, pos: a.pos, energy: a.energy, age: a.age,
      cladeId: a.cladeId, parentId: a.parentId, speciesKey: a.speciesKey,
      genome: { ...a.genome },
      memory: Float32Array.from(a.memory),
      brain: { w1: Float32Array.from(a.brainW1), w2: Float32Array.from(a.brainW2) },
    })),
    resource: Float32Array.from(s.resource),
    pathogen: Float32Array.from(s.pathogen),
    territory: Float32Array.from(s.territory),
    signalFood: Float32Array.from(s.signalFood),
    signalDanger: Float32Array.from(s.signalDanger),
    speciesRegistry: new Map(s.speciesRegistry),
    cladeColors: new Map(s.cladeColors),
    redQueen: [...s.redQueen],
    events: [...s.events],
    groupSelectionLog: [...s.groupSelectionLog],
    nextAgentId: s.nextAgentId,
    nextCladeId: s.nextCladeId,
    tick: s.tick,
  };
}
