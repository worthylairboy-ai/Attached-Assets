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
  } catch (err) {
    res.status(500).json({ error: "DB query failed" });
  }
});

// GET /api/observations/export — full JSONL dump for fine-tuning
router.get("/observations/export", async (req, res) => {
  try {
    const rows = await db
      .select()
      .from(observationsTable)
      .orderBy(observationsTable.universe, observationsTable.tick);

    res.setHeader("Content-Type", "application/x-ndjson");
    res.setHeader("Content-Disposition", "attachment; filename=\"yunabi-observations.jsonl\"");

    for (const row of rows) {
      // OpenAI fine-tune format: {"messages": [{role, content}, ...]}
      const entry = {
        messages: [
          {
            role: "system",
            content: "You are a scientific observer of the Yunabi Discovery Engine, a 16³ cellular automaton with self-evolving physics, replicating agents, and invariant law detection.",
          },
          {
            role: "user",
            content: `tick=${row.tick}, universe=${row.universe}, φ(x)=${row.formula}, fitness=${(row.fitness*100).toFixed(1)}%, complexity=${(row.complexity*100).toFixed(1)}%, phase-sep=${(row.phaseSep*100).toFixed(1)}%, prediction=${(row.predScore*100).toFixed(1)}%, homeostasis=${(row.homeostasis*100).toFixed(1)}%, agents=${row.agentCount}, laws=${row.laws}`,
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
  } catch (err) {
    res.status(500).json({ error: "Export failed" });
  }
});

// GET /api/observations/stats — summary for the UI
router.get("/observations/stats", async (req, res) => {
  try {
    const [totals] = await db.select({
      total:        sql<number>`count(*)`,
      universes:    sql<number>`count(distinct universe)`,
      avgFitness:   sql<number>`avg(fitness)`,
      avgComplexity:sql<number>`avg(complexity)`,
      maxLaws:      sql<number>`max(laws)`,
      maxAgents:    sql<number>`max(agent_count)`,
    }).from(observationsTable);
    res.json({
      total:         Number(totals.total),
      universes:     Number(totals.universes),
      avgFitness:    Number(totals.avgFitness ?? 0),
      avgComplexity: Number(totals.avgComplexity ?? 0),
      maxLaws:       Number(totals.maxLaws ?? 0),
      maxAgents:     Number(totals.maxAgents ?? 0),
    });
  } catch (err) {
    res.status(500).json({ error: "Stats query failed" });
  }
});

export default router;
