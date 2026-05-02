import { Router } from "express";

const router = Router();

router.post("/observe", async (req, res) => {
  const stats = req.body as Record<string, unknown>;
  const baseUrl = process.env["AI_INTEGRATIONS_OPENAI_BASE_URL"];
  const apiKey  = process.env["AI_INTEGRATIONS_OPENAI_API_KEY"];

  if (!baseUrl || !apiKey) {
    res.status(503).json({ error: "AI integration not configured" });
    return;
  }

  const universe    = stats["universe"]    ?? 1;
  const generation  = stats["generation"]  ?? 0;
  const formula     = stats["phiFormula"]  ?? "?";
  const fitness     = ((stats["fitness"] as number ?? 0) * 100).toFixed(1);
  const complexity  = ((stats["complexity"] as number ?? 0) * 100).toFixed(1);
  const stability   = (((stats["sig"] as Record<string,number>)?.stability ?? 0) * 100).toFixed(1);
  const phase       = ((stats["psi2Phase"] as number ?? 0) * 100).toFixed(1);
  const cross       = ((stats["psi2Cross"] as number ?? 0) * 100).toFixed(1);
  const agentCount  = stats["agentCount"]  ?? 0;
  const agentOldest = stats["agentOldest"] ?? 0;
  const laws        = stats["lawCount"]    ?? 0;
  const predScore   = ((stats["predScore"] as number ?? 0) * 100).toFixed(1);
  const homeostasis = ((stats["homeostasisScore"] as number ?? 0) * 100).toFixed(1);
  const nnBlend     = ((stats["nnBlend"] as number ?? 0) * 100).toFixed(1);

  const prompt = `You are observing a live cellular automaton called "Yunabi Discovery Engine" — a 16³ lattice with self-evolving physics.

Current state:
• Universe #${universe}, Generation ${generation}
• Physics rule φ(x) = ${formula}
• Fitness ${fitness}%  |  Complexity ${complexity}%  |  Stability ${stability}%
• Ψ₂ phase separation ${phase}% (compartment formation)  |  Cross-coupling ${cross}%
• Neural-network physics blend ${nnBlend}% (vs GP tree)
• Prediction score ${predScore}%  |  Homeostasis score ${homeostasis}%
• Active agents ${agentCount}  |  Oldest agent ${agentOldest} ticks alive
• Confirmed invariant laws ${laws}

Write exactly 2 sentences of precise scientific observation. Reference specific numbers. Speak as a physicist who finds this genuinely interesting. No filler phrases.`;

  try {
    const response = await fetch(`${baseUrl}/chat/completions`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "Authorization": `Bearer ${apiKey}`,
      },
      body: JSON.stringify({
        model: "gpt-5-nano",
        messages: [{ role: "user", content: prompt }],
        max_tokens: 100,
        temperature: 0.75,
      }),
    });

    const data = await response.json() as { choices?: Array<{ message: { content: string } }> };
    const text = data.choices?.[0]?.message?.content?.trim() ?? "Observation unavailable.";
    res.json({ observation: text });
  } catch {
    res.status(500).json({ error: "AI observation failed" });
  }
});

export default router;
