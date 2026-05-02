import { Router } from "express";
import { openai } from "@workspace/integrations-openai-ai-server";

const router = Router();

router.post("/observe", async (req, res) => {
  const stats = req.body as Record<string, unknown>;

  const universe    = stats["universe"]    ?? 1;
  const tick        = stats["tick"]        ?? 0;
  const formula     = stats["formula"]     ?? "?";
  const fitness     = ((stats["fitness"]   as number ?? 0) * 100).toFixed(1);
  const complexity  = ((stats["complexity"] as number ?? 0) * 100).toFixed(1);
  const phaseSep    = stats["phaseSep"]    ?? 0;
  const predScore   = ((stats["predScore"] as number ?? 0) * 100).toFixed(1);
  const homeostasis = ((stats["homeostasis"] as number ?? 0) * 100).toFixed(1);
  const agentCount  = stats["agentCount"]  ?? 0;
  const laws        = stats["laws"]        ?? 0;

  const prompt = `Observe this cellular automaton state (tick ${tick}, universe #${universe}): rule φ(x)=${formula}, fitness=${fitness}%, complexity=${complexity}%, phase-sep=${phaseSep}%, prediction=${predScore}%, homeostasis=${homeostasis}%, agents=${agentCount}, confirmed laws=${laws}. Write 2 precise scientific sentences referencing specific numbers.`;

  try {
    const completion = await openai.chat.completions.create({
      model: "gpt-5-nano",
      messages: [{ role: "user", content: prompt }],
      max_completion_tokens: 8192,
    });

    const text = completion.choices[0]?.message?.content?.trim() ?? "";
    req.log?.info({ tick, universe, textLen: text.length, finishReason: completion.choices[0]?.finish_reason }, "AI observe response");
    res.json({ observation: text });
  } catch (err) {
    req.log?.error({ err }, "AI observe failed");
    res.status(500).json({ error: "AI observation failed" });
  }
});

export default router;
