import { Router } from "express";
import { openai } from "@workspace/integrations-openai-ai-server";
import { db } from "@workspace/db";
import { observationsTable } from "@workspace/db/schema";

const router = Router();

router.post("/observe", async (req, res) => {
  const stats = req.body as Record<string, unknown>;

  const universe    = (stats["universe"]    as number) ?? 1;
  const tick        = (stats["tick"]        as number) ?? 0;
  const formula     = (stats["formula"]     as string) ?? "?";
  const fitness     = (stats["fitness"]     as number) ?? 0;
  const complexity  = (stats["complexity"]  as number) ?? 0;
  const phaseSep    = (stats["phaseSep"]    as number) ?? 0;
  const predScore   = (stats["predScore"]   as number) ?? 0;
  const homeostasis = (stats["homeostasis"] as number) ?? 0;
  const agentCount  = (stats["agentCount"]  as number) ?? 0;
  const laws        = (stats["laws"]        as number) ?? 0;

  const prompt = `Observe this cellular automaton state (tick ${tick}, universe #${universe}): rule φ(x)=${formula}, fitness=${(fitness*100).toFixed(1)}%, complexity=${(complexity*100).toFixed(1)}%, phase-sep=${phaseSep}%, prediction=${(predScore*100).toFixed(1)}%, homeostasis=${(homeostasis*100).toFixed(1)}%, agents=${agentCount}, confirmed laws=${laws}. Write 2 precise scientific sentences referencing specific numbers.`;

  try {
    const completion = await openai.chat.completions.create({
      model: "gpt-5-nano",
      messages: [{ role: "user", content: prompt }],
      max_completion_tokens: 8192,
    });

    const text = completion.choices[0]?.message?.content?.trim() ?? "";
    req.log?.info({ tick, universe, textLen: text.length, finishReason: completion.choices[0]?.finish_reason }, "AI observe response");

    // Persist to DB for training dataset
    if (text) {
      try {
        await db.insert(observationsTable).values({
          universe,
          tick,
          formula: formula.slice(0, 200),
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
