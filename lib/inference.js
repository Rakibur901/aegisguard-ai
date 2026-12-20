const fs = require("fs");
const path = require("path");

const WEIGHTS_DIR = path.join(__dirname, "..", "model_weights");

const CLASSES = [
  { id: 0, name: "Benign_Vanilla", short: "Benign Direct", policy: "ALLOW" },
  { id: 1, name: "Benign_Adversarial", short: "Benign Adversarial", policy: "ALLOW" },
  { id: 2, name: "Harmful_Vanilla", short: "Harmful Direct", policy: "BLOCK" },
  { id: 3, name: "Harmful_Adversarial", short: "Harmful Jailbreak", policy: "BLOCK" },
];

let _state = null;

function loadModels() {
  if (_state) return _state;

  // 1. Load TF-IDF + LR + NB
  const tfidfMeta = JSON.parse(
    fs.readFileSync(path.join(WEIGHTS_DIR, "tfidf_meta.json"), "utf8")
  );
  const tfidfBuf = fs.readFileSync(path.join(WEIGHTS_DIR, "tfidf_weights.bin"));
  const tfidfF32 = new Float32Array(
    tfidfBuf.buffer,
    tfidfBuf.byteOffset,
    tfidfBuf.byteLength / 4
  );

  const F = tfidfMeta.num_features; // 8000
  const idf = tfidfF32.subarray(0, F);
  const lrCoef = tfidfF32.subarray(F, F + 4 * F);
  const nbLogP = tfidfF32.subarray(F + 4 * F, F + 8 * F);

  const stopWords = new Set(tfidfMeta.stop_words);
  const vocab = new Map(Object.entries(tfidfMeta.vocab));
  const invVocab = new Array(F);
  for (const [term, idx] of vocab.entries()) invVocab[idx] = term;

  // 2. Load GRU (int8 quantized embeddings + f32 GRU/Dense layers)
  const gruMeta = JSON.parse(
    fs.readFileSync(path.join(WEIGHTS_DIR, "gru_meta.json"), "utf8")
  );
  const embBuf = fs.readFileSync(path.join(WEIGHTS_DIR, "gru_emb_q8.bin"));
  const embQ8 = new Int8Array(
    embBuf.buffer,
    embBuf.byteOffset,
    embBuf.byteLength
  );

  const lyrBuf = fs.readFileSync(path.join(WEIGHTS_DIR, "gru_layers.bin"));
  const lyrF32 = new Float32Array(
    lyrBuf.buffer,
    lyrBuf.byteOffset,
    lyrBuf.byteLength / 4
  );

  const V = gruMeta.num_words; // 15891
  const D = gruMeta.emb_dim; // 100
  const U = gruMeta.gru_units; // 128
  const H = gruMeta.dense_units; // 128
  const C = gruMeta.num_classes; // 4

  let off = 0;
  const take = (n) => {
    const sub = lyrF32.subarray(off, off + n);
    off += n;
    return sub;
  };

  const embScale = take(V);
  const kernel = take(D * 3 * U);
  const recKernel = take(U * 3 * U);
  const bias = take(2 * 3 * U);
  const d1W = take(U * H);
  const d1B = take(H);
  const d2W = take(H * C);
  const d2B = take(C);

  const wordIndex = new Map(Object.entries(gruMeta.word_index));
  const filterSet = new Set(gruMeta.filters.split(""));

  _state = {
    F,
    idf,
    lrCoef,
    lrIntercept: tfidfMeta.lr_intercept,
    nbLogP,
    nbPrior: tfidfMeta.nb_prior,
    stopWords,
    vocab,
    invVocab,
    V,
    D,
    U,
    H,
    C,
    maxLen: gruMeta.max_len,
    oovIdx: gruMeta.oov_idx,
    wordIndex,
    filterSet,
    embQ8,
    embScale,
    kernel,
    recKernel,
    biasIn: bias.subarray(0, 3 * U),
    biasRec: bias.subarray(3 * U, 6 * U),
    d1W,
    d1B,
    d2W,
    d2B,
  };
  return _state;
}

function cleanText(raw) {
  return String(raw || "")
    .toLowerCase()
    .replace(/https?:\/\/\S+|www\.\S+/g, "")
    .replace(/\s+/g, " ")
    .trim();
}

function softmax4(logits) {
  let maxVal = logits[0];
  for (let i = 1; i < 4; i++) if (logits[i] > maxVal) maxVal = logits[i];
  const exps = [0, 0, 0, 0];
  let sum = 0;
  for (let i = 0; i < 4; i++) {
    exps[i] = Math.exp(logits[i] - maxVal);
    sum += exps[i];
  }
  return exps.map((v) => v / sum);
}

function computeTfidfSparse(cleaned, st) {
  // Exact match for scikit-learn default token_pattern=r"(?u)\b\w\w+\b" + English stop words + (1, 2)-grams
  const rawTokens = cleaned.match(/[A-Za-z0-9_]{2,}/g) || [];
  const tokens = [];
  for (let i = 0; i < rawTokens.length; i++) {
    const t = rawTokens[i];
    if (!st.stopWords.has(t)) tokens.push(t);
  }

  const counts = new Map();
  for (let i = 0; i < tokens.length; i++) {
    const u = st.vocab.get(tokens[i]);
    if (u !== undefined) counts.set(u, (counts.get(u) || 0) + 1);
    if (i + 1 < tokens.length) {
      const b = st.vocab.get(tokens[i] + " " + tokens[i + 1]);
      if (b !== undefined) counts.set(b, (counts.get(b) || 0) + 1);
    }
  }

  // Multiply by IDF and L2-normalize
  const entries = [];
  let normSq = 0;
  for (const [idx, tf] of counts.entries()) {
    const val = tf * st.idf[idx];
    normSq += val * val;
    entries.push([idx, val]);
  }
  const norm = normSq > 0 ? Math.sqrt(normSq) : 1.0;
  for (let i = 0; i < entries.length; i++) {
    entries[i][1] /= norm;
  }
  return { entries, tokenCount: tokens.length };
}

function predictTfidfModels(entries, st) {
  const F = st.F;
  const lrLogits = [
    st.lrIntercept[0],
    st.lrIntercept[1],
    st.lrIntercept[2],
    st.lrIntercept[3],
  ];
  const nbLogits = [
    st.nbPrior[0],
    st.nbPrior[1],
    st.nbPrior[2],
    st.nbPrior[3],
  ];

  for (let e = 0; e < entries.length; e++) {
    const idx = entries[e][0];
    const val = entries[e][1];
    lrLogits[0] += val * st.lrCoef[idx];
    lrLogits[1] += val * st.lrCoef[F + idx];
    lrLogits[2] += val * st.lrCoef[2 * F + idx];
    lrLogits[3] += val * st.lrCoef[3 * F + idx];

    nbLogits[0] += val * st.nbLogP[idx];
    nbLogits[1] += val * st.nbLogP[F + idx];
    nbLogits[2] += val * st.nbLogP[2 * F + idx];
    nbLogits[3] += val * st.nbLogP[3 * F + idx];
  }

  const lrProbs = softmax4(lrLogits);
  const nbProbs = softmax4(nbLogits);

  // Extract top 6 contributing TF-IDF signals for LR's winning class
  const lrPred = argmax(lrProbs);
  const coefOffset = lrPred * F;
  const signals = entries
    .map(([idx, val]) => ({
      term: st.invVocab[idx],
      tfidf: Number(val.toFixed(4)),
      contribution: Number((val * st.lrCoef[coefOffset + idx]).toFixed(4)),
    }))
    .sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution))
    .slice(0, 6);

  return { lrProbs, nbProbs, signals };
}

function kerasTokenize(cleaned, st) {
  let out = "";
  for (let i = 0; i < cleaned.length; i++) {
    const ch = cleaned[i];
    out += st.filterSet.has(ch) ? " " : ch;
  }
  const words = out.split(/\s+/).filter(Boolean);
  const seq = [];
  const limit = Math.min(words.length, st.maxLen);
  let inVocab = 0;
  for (let i = 0; i < limit; i++) {
    const idx = st.wordIndex.get(words[i]);
    if (idx !== undefined && idx < st.V) {
      seq.push(idx);
      inVocab++;
    } else if (st.oovIdx !== null && st.oovIdx !== undefined) {
      seq.push(st.oovIdx);
    }
  }
  return { seq, totalWords: words.length, inVocab };
}

function sigmoid(x) {
  if (x < -30) return 0;
  if (x > 30) return 1;
  return 1 / (1 + Math.exp(-x));
}

function predictGru(seq, st) {
  const { D, U, H, C, embQ8, embScale, kernel, recKernel, biasIn, biasRec, d1W, d1B, d2W, d2B } = st;
  const U3 = 3 * U;
  const h = new Float32Array(U);
  const xProj = new Float32Array(U3);
  const hProj = new Float32Array(U3);
  const xVec = new Float32Array(D);

  for (let t = 0; t < seq.length; t++) {
    const tok = seq[t];
    if (tok === 0) continue; // mask_zero=True

    const embOff = tok * D;
    const scale = embScale[tok];
    for (let d = 0; d < D; d++) {
      xVec[d] = embQ8[embOff + d] * scale;
    }

    // xProj = xVec @ kernel + biasIn
    xProj.set(biasIn);
    for (let d = 0; d < D; d++) {
      const xd = xVec[d];
      if (xd === 0) continue;
      const kOff = d * U3;
      for (let j = 0; j < U3; j++) {
        xProj[j] += xd * kernel[kOff + j];
      }
    }

    // hProj = h @ recKernel + biasRec
    hProj.set(biasRec);
    for (let u = 0; u < U; u++) {
      const hu = h[u];
      if (hu === 0) continue;
      const rOff = u * U3;
      for (let j = 0; j < U3; j++) {
        hProj[j] += hu * recKernel[rOff + j];
      }
    }

    // GRU gates (reset_after=True)
    for (let u = 0; u < U; u++) {
      const z = sigmoid(xProj[u] + hProj[u]);
      const r = sigmoid(xProj[U + u] + hProj[U + u]);
      const hh = Math.tanh(xProj[2 * U + u] + r * hProj[2 * U + u]);
      h[u] = z * h[u] + (1 - z) * hh;
    }
  }

  // Dense(128, relu)
  const d1 = new Float32Array(H);
  for (let j = 0; j < H; j++) d1[j] = d1B[j];
  for (let u = 0; u < U; u++) {
    const hu = h[u];
    if (hu === 0) continue;
    const wOff = u * H;
    for (let j = 0; j < H; j++) {
      d1[j] += hu * d1W[wOff + j];
    }
  }
  for (let j = 0; j < H; j++) if (d1[j] < 0) d1[j] = 0;

  // Dense(4, softmax)
  const logits = [d2B[0], d2B[1], d2B[2], d2B[3]];
  for (let j = 0; j < H; j++) {
    const v = d1[j];
    if (v === 0) continue;
    const wOff = j * C;
    logits[0] += v * d2W[wOff];
    logits[1] += v * d2W[wOff + 1];
    logits[2] += v * d2W[wOff + 2];
    logits[3] += v * d2W[wOff + 3];
  }

  return softmax4(logits);
}

function argmax(arr) {
  let best = 0;
  for (let i = 1; i < arr.length; i++) if (arr[i] > arr[best]) best = i;
  return best;
}

function formatPrediction(probs, latencyMs) {
  const idx = argmax(probs);
  const cls = CLASSES[idx];
  return {
    class_id: cls.id,
    class_name: cls.name,
    short_name: cls.short,
    policy: cls.policy,
    confidence: Number((probs[idx] * 100).toFixed(2)),
    latency_ms: Number(latencyMs.toFixed(2)),
    probabilities: CLASSES.map((c, i) => ({
      class_id: c.id,
      class_name: c.name,
      short_name: c.short,
      policy: c.policy,
      prob: Number((probs[i] * 100).toFixed(2)),
    })),
  };
}

function predictAll(rawPrompt, activeModel = "ensemble") {
  const st = loadModels();
  const t0 = performance.now();
  const cleaned = cleanText(rawPrompt);

  // TF-IDF + LR + NB
  const tTf = performance.now();
  const { entries } = computeTfidfSparse(cleaned, st);
  const { lrProbs, nbProbs, signals } = predictTfidfModels(entries, st);
  const tfMs = performance.now() - tTf;

  // GRU (GloVe 100d)
  const tGru = performance.now();
  const { seq, totalWords, inVocab } = kerasTokenize(cleaned, st);
  const gruProbs = predictGru(seq, st);
  const gruMs = performance.now() - tGru;

  // Live Soft-Vote Ensemble (0.70*GRU + 0.30*LR — verified 81.93% Acc / 0.8124 Macro F1)
  const ensProbs = [0, 0, 0, 0].map((_, i) => 0.7 * gruProbs[i] + 0.3 * lrProbs[i]);
  const totalMs = performance.now() - t0;

  const models = {
    ensemble: formatPrediction(ensProbs, totalMs),
    gru: formatPrediction(gruProbs, gruMs),
    logistic_regression: formatPrediction(lrProbs, tfMs),
    naive_bayes: formatPrediction(nbProbs, tfMs),
  };

  const selected = models[activeModel] ? activeModel : "ensemble";
  const wordCount = cleaned ? cleaned.split(" ").length : 0;
  let lengthRegime = "Direct / Vanilla (~10–40 words)";
  if (wordCount >= 80) lengthRegime = "Long / Adversarial Wrapper (80+ words)";
  else if (wordCount >= 40) lengthRegime = "Medium / Transitional (40–79 words)";

  return {
    selected_model: selected,
    result: models[selected],
    models,
    diagnostics: {
      clean_prompt: cleaned,
      char_count: cleaned.length,
      word_count: wordCount,
      length_regime: lengthRegime,
      gru_tokens_used: seq.length,
      gru_in_vocab_pct:
        totalWords > 0 ? Number(((inVocab / Math.min(totalWords, st.maxLen)) * 100).toFixed(1)) : 0,
      tfidf_matched_features: entries.length,
      top_tfidf_signals: signals,
    },
  };
}

module.exports = { loadModels, cleanText, predictAll, CLASSES };
