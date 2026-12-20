const fs = require("fs");
const path = require("path");
const { predictAll } = require("../lib/inference");

// Simple RFC-4180 CSV parser for test_clean.csv
function parseCSV(text) {
  const rows = [];
  let row = [], field = "", inQuotes = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (inQuotes) {
      if (ch === '"') {
        if (text[i + 1] === '"') { field += '"'; i++; }
        else inQuotes = false;
      } else field += ch;
    } else {
      if (ch === '"') inQuotes = true;
      else if (ch === ",") { row.push(field); field = ""; }
      else if (ch === "\n") { row.push(field.replace(/\r$/, "")); rows.push(row); row = []; field = ""; }
      else field += ch;
    }
  }
  if (field.length || row.length) { row.push(field.replace(/\r$/, "")); rows.push(row); }
  const hdr = rows[0];
  return rows.slice(1).filter((r) => r.length === hdr.length).map((r) => {
    const obj = {};
    for (let j = 0; j < hdr.length; j++) obj[hdr[j]] = r[j];
    return obj;
  });
}

function macroF1(yTrue, yPred) {
  let sum = 0;
  for (let c = 0; c < 4; c++) {
    let tp = 0, fp = 0, fn = 0;
    for (let i = 0; i < yTrue.length; i++) {
      if (yPred[i] === c && yTrue[i] === c) tp++;
      else if (yPred[i] === c && yTrue[i] !== c) fp++;
      else if (yPred[i] !== c && yTrue[i] === c) fn++;
    }
    const p = tp + fp > 0 ? tp / (tp + fp) : 0;
    const r = tp + fn > 0 ? tp / (tp + fn) : 0;
    sum += p + r > 0 ? (2 * p * r) / (p + r) : 0;
  }
  return sum / 4;
}

const csvPath = process.argv[2] || path.join(__dirname, "..", "..", "drive_models", "test_clean.csv");
const rows = parseCSV(fs.readFileSync(csvPath, "utf8"));
const yTrue = rows.map((r) => parseInt(r.target, 10));

const preds = { ensemble: [], gru: [], logistic_regression: [], naive_bayes: [] };
const t0 = performance.now();
for (let i = 0; i < rows.length; i++) {
  const out = predictAll(rows[i].prompt);
  for (const k of Object.keys(preds)) preds[k].push(out.models[k].class_id);
}
const elapsed = performance.now() - t0;

console.log(`Verified ${rows.length} held-out test prompts in pure Node.js in ${(elapsed / 1000).toFixed(2)}s (${(elapsed / rows.length).toFixed(2)} ms/prompt all 4 models)`);
for (const [k, yp] of Object.entries(preds)) {
  let correct = 0;
  for (let i = 0; i < yTrue.length; i++) if (yp[i] === yTrue[i]) correct++;
  const acc = (correct / yTrue.length) * 100;
  const f1 = macroF1(yTrue, yp);
  console.log(`  ${k.padEnd(22)} -> Acc: ${acc.toFixed(2)}% | Macro F1: ${f1.toFixed(4)}`);
}
