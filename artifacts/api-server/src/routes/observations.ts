import { Router } from "express";
import { db } from "@workspace/db";
import { observationsTable } from "@workspace/db/schema";
import { desc, sql } from "drizzle-orm";

const router = Router();

// GET /api/observations — paginated list, newest first
router.get("/observations", async (req, res) => {
  const limit  = Math.min(Number(req.query["limit"]  ?? 100), 1000);
  const offset = Number(req.query["offset"] ?? 0);
  try {
    const rows = await db
      .select()
      .from(observationsTable)
      .orderBy(desc(observationsTable.createdAt))
      .limit(limit)
      .offset(offset);
    const [{ count }] = await db.select({ count: sql<number>`count(*)` }).from(observationsTable);
    res.json({ total: Number(count), limit, offset, rows });
  } catch {
    res.status(500).json({ error: "DB query failed" });
  }
});

// GET /api/observations/export?format=jsonl|csv — full dump for fine-tuning or analysis
router.get("/observations/export", async (req, res) => {
  const format = (req.query["format"] as string ?? "jsonl").toLowerCase();
  try {
    const rows = await db
      .select()
      .from(observationsTable)
      .orderBy(observationsTable.universe, observationsTable.tick);

    if (format === "csv") {
      res.setHeader("Content-Type", "text/csv");
      res.setHeader("Content-Disposition", "attachment; filename=\"yunabi-observations.csv\"");

      const headers = [
        "id", "universe", "tick", "formula", "fitness", "complexity",
        "phase_sep", "pred_score", "homeostasis", "agent_count", "laws",
        "observation", "created_at",
      ];
      res.write(headers.join(",") + "\n");

      for (const row of rows) {
        const esc = (v: unknown) => {
          const s = String(v ?? "");
          return `"${s.replace(/"/g, '""')}"`;
        };
        res.write([
          row.id,
          row.universe,
          row.tick,
          esc(row.formula),
          row.fitness.toFixed(6),
          row.complexity.toFixed(6),
          row.phaseSep.toFixed(6),
          row.predScore.toFixed(6),
          row.homeostasis.toFixed(6),
          row.agentCount,
          row.laws,
          esc(row.observation),
          esc(row.createdAt.toISOString()),
        ].join(",") + "\n");
      }
      res.end();
      return;
    }

    // Default: JSONL — OpenAI fine-tune format
    res.setHeader("Content-Type", "application/x-ndjson");
    res.setHeader("Content-Disposition", "attachment; filename=\"yunabi-observations.jsonl\"");

    for (const row of rows) {
      const entry = {
        messages: [
          {
            role: "system",
            content:
              "You are a scientific observer of the Yunabi Discovery Engine, a 16³ cellular automaton with self-evolving physics, replicating agents, and invariant law detection.",
          },
          {
            role: "user",
            content: [
              `tick=${row.tick}`,
              `universe=${row.universe}`,
              `φ(x)=${row.formula}`,
              `fitness=${(row.fitness * 100).toFixed(1)}%`,
              `complexity=${(row.complexity * 100).toFixed(1)}%`,
              `phase-sep=${row.phaseSep}%`,
              `prediction=${(row.predScore * 100).toFixed(1)}%`,
              `homeostasis=${(row.homeostasis * 100).toFixed(1)}%`,
              `agents=${row.agentCount}`,
              `laws=${row.laws}`,
            ].join(", "),
          },
          {
            role: "assistant",
            content: row.observation,
          },
        ],
      };
      res.write(JSON.stringify(entry) + "\n");
    }
    res.end();
  } catch {
    res.status(500).json({ error: "Export failed" });
  }
});

// GET /api/observations/stats — summary for the UI
router.get("/observations/stats", async (req, res) => {
  try {
    const [totals] = await db.select({
      total:           sql<number>`count(*)`,
      universes:       sql<number>`count(distinct universe)`,
      avgFitness:      sql<number>`avg(fitness)`,
      avgComplexity:   sql<number>`avg(complexity)`,
      avgPhaseSep:     sql<number>`avg(phase_sep)`,
      avgPredScore:    sql<number>`avg(pred_score)`,
      avgHomeostasis:  sql<number>`avg(homeostasis)`,
      maxLaws:         sql<number>`max(laws)`,
      maxAgents:       sql<number>`max(agent_count)`,
      totalTokens:     sql<number>`sum(length(observation))`,
    }).from(observationsTable);
    res.json({
      total:          Number(totals.total),
      universes:      Number(totals.universes),
      avgFitness:     Number(totals.avgFitness    ?? 0),
      avgComplexity:  Number(totals.avgComplexity  ?? 0),
      avgPhaseSep:    Number(totals.avgPhaseSep    ?? 0),
      avgPredScore:   Number(totals.avgPredScore   ?? 0),
      avgHomeostasis: Number(totals.avgHomeostasis ?? 0),
      maxLaws:        Number(totals.maxLaws        ?? 0),
      maxAgents:      Number(totals.maxAgents      ?? 0),
      approxTokens:   Math.round(Number(totals.totalTokens ?? 0) / 4),
    });
  } catch {
    res.status(500).json({ error: "Stats query failed" });
  }
});

// GET /api/observations/by-universe — per-universe summary
router.get("/observations/by-universe", async (req, res) => {
  try {
    const rows = await db.select({
      universe:      observationsTable.universe,
      count:         sql<number>`count(*)`,
      avgFitness:    sql<number>`avg(fitness)`,
      avgComplexity: sql<number>`avg(complexity)`,
      maxLaws:       sql<number>`max(laws)`,
      maxAgents:     sql<number>`max(agent_count)`,
    })
    .from(observationsTable)
    .groupBy(observationsTable.universe)
    .orderBy(observationsTable.universe);

    res.json(rows.map(r => ({
      universe:      r.universe,
      count:         Number(r.count),
      avgFitness:    Number(r.avgFitness    ?? 0),
      avgComplexity: Number(r.avgComplexity ?? 0),
      maxLaws:       Number(r.maxLaws       ?? 0),
      maxAgents:     Number(r.maxAgents     ?? 0),
    })));
  } catch {
    res.status(500).json({ error: "By-universe query failed" });
  }
});

export default router;
