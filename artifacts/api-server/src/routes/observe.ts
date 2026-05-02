import { Router } from "express";
import { openai } from "@workspace/integrations-openai-ai-server";
import { db } from "@workspace/db";
import { observationsTable } from "@workspace/db/schema";
import { eq, and } from "drizzle-orm";

const router = Router();

router.post("/observe", async (req, res) => {
  const stats = req.body as Record<string, unknown>;

  const universe     = (stats["universe"]     as number) ?? 1;
  const tick         = (stats["tick"]         as number) ?? 0;
  const formula      = (stats["formula"]      as string) ?? "?";
  const fitness      = (stats["fitness"]      as number) ?? 0;
  const complexity   = (stats["complexity"]   as number) ?? 0;
  const phaseSep     = (stats["phaseSep"]     as number) ?? 0;
  const predScore    = (stats["predScore"]    as number) ?? 0;
  const homeostasis  = (stats["homeostasis"]  as number) ?? 0;
  const agentCount   = (stats["agentCount"]   as number) ?? 0;
  const laws         = (stats["laws"]         as number) ?? 0;
  // Richer invariant metrics
  const stability    = (stats["stability"]    as number) ?? 0;
  const spatialOrder = (stats["spatialOrder"] as number) ?? 0;
  const energyRatio  = (stats["energyRatio"]  as number) ?? 0;
  const stableCells  = (stats["stableCells"]  as number) ?? 0;
  const weatherActive = (stats["weatherActive"] as number) ?? 0;
  const barrierCross  = (stats["barrierCross"]  as number) ?? 0;

  const parts = [
    `Observe this 16³ cellular automaton at tick ${tick}, universe #${universe}.`,
    `Physics rule: φ(x) = ${formula}.`,
    `Fitness ${(fitness * 100).toFixed(1)}%, complexity ${(complexity * 100).toFixed(1)}%, stability ${(stability * 100).toFixed(1)}%.`,
    `Spatial order ${(spatialOrder * 100).toFixed(1)}%, kinetic energy ratio ${(energyRatio * 100).toFixed(1)}%.`,
    `Phase separation ${phaseSep}%, prediction accuracy ${(predScore * 100).toFixed(1)}%, homeostasis ${(homeostasis * 100).toFixed(1)}%.`,
    `Agents: ${agentCount}, stable cells: ${stableCells}, confirmed invariant laws: ${laws}.`,
    weatherActive > 0 ? `Active weather perturbations: ${weatherActive}.` : "",
    barrierCross !== 0 ? `Barrier cross-signal: ${barrierCross.toFixed(4)}.` : "",
    "Write 3 precise scientific sentences referencing specific numbers and what they reveal about the emergent physics.",
  ].filter(s => s.length > 0).join(" ");

  try {
    // Dedup: if this exact (universe, tick) was already observed, return the cached text
    const existing = await db.select({ observation: observationsTable.observation })
      .from(observationsTable)
      .where(and(eq(observationsTable.universe, universe), eq(observationsTable.tick, tick)))
      .limit(1);
    if (existing.length > 0) {
      req.log?.info({ tick, universe }, "Skipping duplicate observe — returning cached");
      res.json({ observation: existing[0].observation, cached: true });
      return;
    }

    const completion = await openai.chat.completions.create({
      model: "gpt-5-nano",
      messages: [
        {
          role: "system",
          content:
            "You are a scientific observer of the Yunabi Discovery Engine — a 16³ cellular automaton with self-evolving genetic-programming physics rules, three-timescale Ω-memory fields, replicating neural-network agents, sign-crossing barrier coupling, and cross-universe invariant law detection. Be precise, cite specific numbers, and use rigorous scientific vocabulary.",
        },
        { role: "user", content: parts },
      ],
      max_completion_tokens: 8192,
    });

    const text = completion.choices[0]?.message?.content?.trim() ?? "";
    req.log?.info(
      { tick, universe, textLen: text.length, finishReason: completion.choices[0]?.finish_reason },
      "AI observe response",
    );

    if (text) {
      try {
        await db.insert(observationsTable).values({
          universe,
          tick,
          formula:     formula.slice(0, 200),
          fitness,
          complexity,
          phaseSep,
          predScore,
          homeostasis,
          agentCount,
          laws,
          observation: text,
        });
      } catch (dbErr) {
        req.log?.warn({ err: dbErr }, "Failed to persist observation");
      }
    }

    res.json({ observation: text });
  } catch (err) {
    req.log?.error({ err }, "AI observe failed");
    res.status(500).json({ error: "AI observation failed" });
  }
});

export default router;
