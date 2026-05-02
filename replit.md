# Workspace

## Overview

pnpm workspace monorepo using TypeScript. Each package manages its own dependencies.

## Stack

- **Monorepo tool**: pnpm workspaces
- **Node.js version**: 24
- **Package manager**: pnpm
- **TypeScript version**: 5.9
- **API framework**: Express 5
- **Database**: PostgreSQL + Drizzle ORM
- **Validation**: Zod (`zod/v4`), `drizzle-zod`
- **API codegen**: Orval (from OpenAPI spec)
- **Build**: esbuild (CJS bundle)

## Structure

```text
artifacts-monorepo/
├── artifacts/              # Deployable applications
│   └── api-server/         # Express API server
├── lib/                    # Shared libraries
│   ├── api-spec/           # OpenAPI spec + Orval codegen config
│   ├── api-client-react/   # Generated React Query hooks
│   ├── api-zod/            # Generated Zod schemas from OpenAPI
│   └── db/                 # Drizzle ORM schema + DB connection
├── scripts/                # Utility scripts (single workspace package)
│   └── src/                # Individual .ts scripts, run via `pnpm --filter @workspace/scripts run <script>`
├── pnpm-workspace.yaml     # pnpm workspace (artifacts/*, lib/*, lib/integrations/*, scripts)
├── tsconfig.base.json      # Shared TS options (composite, bundler resolution, es2022)
├── tsconfig.json           # Root TS project references
└── package.json            # Root package with hoisted devDeps
```

## TypeScript & Composite Projects

Every package extends `tsconfig.base.json` which sets `composite: true`. The root `tsconfig.json` lists all packages as project references. This means:

- **Always typecheck from the root** — run `pnpm run typecheck` (which runs `tsc --build --emitDeclarationOnly`). This builds the full dependency graph so that cross-package imports resolve correctly. Running `tsc` inside a single package will fail if its dependencies haven't been built yet.
- **`emitDeclarationOnly`** — we only emit `.d.ts` files during typecheck; actual JS bundling is handled by esbuild/tsx/vite...etc, not `tsc`.
- **Project references** — when package A depends on package B, A's `tsconfig.json` must list B in its `references` array. `tsc --build` uses this to determine build order and skip up-to-date packages.

## Root Scripts

- `pnpm run build` — runs `typecheck` first, then recursively runs `build` in all packages that define it
- `pnpm run typecheck` — runs `tsc --build --emitDeclarationOnly` using project references

## Packages

### `artifacts/api-server` (`@workspace/api-server`)

Express 5 API server. Routes live in `src/routes/` and use `@workspace/api-zod` for request and response validation and `@workspace/db` for persistence.

- Entry: `src/index.ts` — reads `PORT`, starts Express
- App setup: `src/app.ts` — mounts CORS, JSON/urlencoded parsing, routes at `/api`
- Routes: `src/routes/index.ts` mounts sub-routers; `src/routes/health.ts` exposes `GET /health` (full path: `/api/health`)
- Depends on: `@workspace/db`, `@workspace/api-zod`
- `pnpm --filter @workspace/api-server run dev` — run the dev server
- `pnpm --filter @workspace/api-server run build` — production esbuild bundle (`dist/index.cjs`)
- Build bundles an allowlist of deps (express, cors, pg, drizzle-orm, zod, etc.) and externalizes the rest

### `lib/db` (`@workspace/db`)

Database layer using Drizzle ORM with PostgreSQL. Exports a Drizzle client instance and schema models.

- `src/index.ts` — creates a `Pool` + Drizzle instance, exports schema
- `src/schema/index.ts` — barrel re-export of all models
- `src/schema/<modelname>.ts` — table definitions with `drizzle-zod` insert schemas (no models definitions exist right now)
- `drizzle.config.ts` — Drizzle Kit config (requires `DATABASE_URL`, automatically provided by Replit)
- Exports: `.` (pool, db, schema), `./schema` (schema only)

Production migrations are handled by Replit when publishing. In development, we just use `pnpm --filter @workspace/db run push`, and we fallback to `pnpm --filter @workspace/db run push-force`.

### `lib/api-spec` (`@workspace/api-spec`)

Owns the OpenAPI 3.1 spec (`openapi.yaml`) and the Orval config (`orval.config.ts`). Running codegen produces output into two sibling packages:

1. `lib/api-client-react/src/generated/` — React Query hooks + fetch client
2. `lib/api-zod/src/generated/` — Zod schemas

Run codegen: `pnpm --filter @workspace/api-spec run codegen`

### `lib/api-zod` (`@workspace/api-zod`)

Generated Zod schemas from the OpenAPI spec (e.g. `HealthCheckResponse`). Used by `api-server` for response validation.

### `lib/api-client-react` (`@workspace/api-client-react`)

Generated React Query hooks and fetch client from the OpenAPI spec (e.g. `useHealthCheck`, `healthCheck`).

### `scripts` (`@workspace/scripts`)

Utility scripts package. Each script is a `.ts` file in `src/` with a corresponding npm script in `package.json`. Run scripts via `pnpm --filter @workspace/scripts run <script>`. Scripts can import any workspace package (e.g., `@workspace/db`) by adding it as a dependency in `scripts/package.json`.

### `artifacts/yunabi-universe` (`@workspace/yunabi-universe`)

React + Vite web app: **Yunabi Discovery Engine** — a 16×16×16 (4096-cell) 3D cellular automaton that evolves its own physics, discovers invariant laws, and runs forever (autosave/restore via localStorage).

**Core simulation** (`src/components/UniverseSimulation.tsx`):
- S=16, N=4096, POP_SIZE=4, TICKS_PER_GEN=20, UNIVERSE_LIFETIME=3000, MAX_CHRONICLE=50
- Dual field Ψ₁/Ψ₂ with 3-timescale Ω memory (fast/mid/slow)
- Genetic-programming tree-based phi rules with multi-rule blending + novelty pressure
- Sign-crossing barrier field with bidirectional coupling
- Weather system (Gaussian perturbations)
- Pattern detection (cluster age, irreducibility)
- Fitness: structured complexity + stability + persistence + cross-species coupling + intelligence

**4 AI Layers (all implemented)**:
1. **NN Physics** (`NNWeights`, `mkNN`, `evalNN`, `mutNN`): MLP 6→5→1 (tanh), blended 50/50 with GP tree every tick, co-evolves with rules via mutation each generation
2. **Intelligence Fitness** (`predScore`, `homeostasisScore`): predictive accuracy (Ω_slow vs current field) + homeostasis (24-tick energy variance), contribute 13%+9% to fitness
3. **LLM Observer** (POST `/api/observe`): sends state snapshot every 80 ticks, displays AI commentary + PREDICTION line; scores previous prediction on next call; 3 action buttons
4. **Replicating Agents** (`Agent`, `mkAgent`, `evalAgentBrain`, `mutAgentBrain`): discrete entities on lattice, brain MLP 4→4→3, sense Ψ₁+Ψ₂, inject into field, reproduce at energy≥9, die at energy≤-1 or age≥250, max 24 agents

**Predictor NN** (in-browser, `initPredNN`/`predNNForward`/`predNNStep`/`metricsToVec`):
- Architecture: 7→16→7 MLP (tanh hidden, linear output)
- Inputs: [fitness, complexity, phaseSep, predScore, homeostasis, agentFrac, lawFrac]
- Trains online every 80 ticks via mini-batch SGD (lr=0.015, 20 steps/update, buffer 200 samples)
- Predicts next-80-tick state; displays dual bar (now vs predicted) with delta for each metric

**Scientific improvements (latest session)**:
- **GP Crossover** (`crossoverNode`, `crossoverSub`): subtree gene-splicing between the top-2 elites; generation evolution is now `[eliteA, eliteB, crossover(A,B), mutate(roulette)]`
- **Statistical law confidence** (`lawConfidence`): confidence = matchFactor × (0.35 + 0.65 × tightness) where tightness = 1 − meanDist/SIG_THRESHOLD; `DiscoveredLaw` tracks `sigSamples[]` and `confidence` per law; Laws panel shows `XX% conf` badge
- **LLM hypothesis testing**: observe.ts prompts for `PREDICTION: fitness=X stability=Y spatialOrder=Z`; on next call, includes previous prediction for scoring; stored in `observations.prediction` DB column; frontend tracks and displays the prediction
- **Lyapunov exponent λ₁** (`shadowStepField`, Benettin 1980): maintains a shadow field perturbed by ε=1e-3; each tick applies deterministic physics (no noise) to the shadow, accumulates log(d/ε) per tick, renormalises to keep separation at ε; λ₁ displayed with regime badge (▲ CHAOTIC / ◈ EDGE / ▼ STABLE)
- **ξ Spatial correlation length** (`spatialCorrLength`): axial sampling of 150 pairs at distances 1–8, fits exponential decay C(r)=exp(−r/ξ); constants XI_DMAX=8, XI_NSAMP=150; computed every 20 ticks
- **H_p Permutation entropy** (`permEntropyHP`, Bandt-Pompe 2002): m=3 ordinal patterns over PERM_BUF=40 rolling mean-field values; computed every 10 ticks
- **Lyapunov Spectrum λ₂, λ₃ + KS entropy** (Benettin GSO): 2 additional shadow fields orthogonalized each tick via Gram-Schmidt; `lyapS2Ref/lyapS3Ref` with independent sum/count accumulators; h_KS = Σ max(λᵢ, 0) (Pesin identity); displayed as `h_KS Entropy` row
- **Transfer Entropy T(A→B)** (`computeTransferEntropy`, Schreiber 2000): histogram estimator over 4 XY quadrants (QUAD_K=4, TRENT_BUF=32, TRENT_BINS=4); T(A→B) = H(B_t|B_{t-1}) − H(B_t|B_{t-1},A_{t-1}); dominant directed pair + DIRECTED/ISOTROPIC badge; computed every 40 ticks
- **Effective Dimensionality d_eff** (`effectiveDim`): covariance participation ratio Tr(C)²/Tr(C²) on quadrant history; ranges 1 (single mode) to QUAD_K=4 (all modes equal); pips + SINGLE-MODE/DUAL-MODE/MULTI-MODE badge
- **Criticality Index C_crit** (`criticalityIndex`, Langton 1990 / Prokopenko 2011): weighted composite of λ₁ (35%), H_p (25%), ξ (25%), χ (15%); all sub-scores normalised to [0,1]; fuchsia (★ CRITICAL) / amber (◈ NEAR-CRITICAL) / gray (○ ORDERED) badge with progress bar; computed every 40 ticks using mirror refs (`corrLengthRef`, `permEntRef`) to avoid stale closures

**DB schema** (`lib/db/src/schema/observations.ts`):
- `observations` table: id, universe, tick, formula, fitness, complexity, phase_sep, pred_score, homeostasis, agent_count, laws, observation (text), prediction (text, nullable), created_at

**API**: `POST /api/observe` (gpt-5-nano via @workspace/integrations-openai-ai-server SDK, max_completion_tokens=8192)
