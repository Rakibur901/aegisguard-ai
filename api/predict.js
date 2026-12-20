const { predictAll } = require("../lib/inference");

module.exports = async function handler(req, res) {
  res.setHeader("Access-Control-Allow-Origin", "*");
  res.setHeader("Access-Control-Allow-Methods", "POST, OPTIONS");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type");

  if (req.method === "OPTIONS") {
    return res.status(200).end();
  }

  if (req.method !== "POST") {
    return res.status(405).json({ error: "Method not allowed. Use POST /api/predict." });
  }

  try {
    let body = req.body;
    if (typeof body === "string") {
      body = JSON.parse(body);
    }
    const prompt = body && typeof body.prompt === "string" ? body.prompt.trim() : "";
    const model = body && typeof body.model === "string" ? body.model : "ensemble";

    if (!prompt) {
      return res.status(400).json({ error: "Please enter a non-empty prompt to classify." });
    }
    if (prompt.length > 15000) {
      return res.status(400).json({ error: "Prompt exceeds maximum length (15,000 characters)." });
    }

    const output = predictAll(prompt, model);
    return res.status(200).json(output);
  } catch (err) {
    console.error("Prediction error:", err);
    return res.status(500).json({ error: "Internal inference error.", detail: err.message });
  }
};
