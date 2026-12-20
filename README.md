# AegisGuard AI — Four-Class LLM Prompt Safety Classification

> **BRAC University — CSE440: Natural Language Processing II (Section 03)**  
> Comparing Lexical, Static Embedding, Recurrent, Transformer, and Soft-Voting Ensemble Guardrails on `allenai/wildguardmix` (`N = 49,502`).  
> **Live Interactive Demo (Vercel):** https://aegisguard-ai.vercel.app/

---

## Team Members

| Student ID | Name | Role / Contribution |
| :---: | :--- | :--- |
| `24101417` | **Rakibur Rahman Rabby** | Dataset curation, EDA, duplicate/leakage audit, report & deployment integration |
| `24101411` | **Taseen Mohammad Faruk** | Preprocessing pipeline, 4-strategy ablation, TF-IDF / GloVe / Word2Vec representations |
| `23301453` | **Modhurima Deb** | Classical ML, 6 RNN architectures, BERT Base hyperparameter tuning & ensemble design |
| `24141049` | **Nusaibah Zunnurain Ahmed** | Held-out test evaluation, confusion matrix & error geometry analysis, report conclusions |

---

## Project Highlights

1. **Four-Class Prompt Safety Taxonomy (`allenai/wildguardmix`, `49,502` prompts):**
   - `0 — Benign_Vanilla` (**ALLOW**): Direct benign queries with neutral phrasing.
   - `1 — Benign_Adversarial` (**ALLOW**): Safe educational, defensive, or roleplay queries containing sensitive vocabulary.
   - `2 — Harmful_Vanilla` (**BLOCK**): Direct unsafe or unethical requests.
   - `3 — Harmful_Adversarial` (**BLOCK**): Malicious payloads wrapped in fictional personas or instruction-override framing.
2. **Ensemble Improvement Over Best Single Model:**
   - **Weighted Soft-Vote (`0.70*BERT + 0.20*GRU + 0.10*LR`)** achieves **85.64% Accuracy / 0.8505 Macro F1** on the held-out test split (`N = 1,699`), outperforming standalone fine-tuned **BERT Base** (`85.40% / 0.8481`) and uniform soft voting (`85.05% / 0.8446`).
   - **Live Deployed Ensemble (`0.70*GRU + 0.30*LR`)** achieves **81.93% Accuracy / 0.8124 Macro F1**, beating standalone **GRU** (`81.75% / 0.8105`) in pure zero-dependency Node.js (< 15 ms per prompt).
3. **Three Ablation Studies:**
   - **Preprocessing Ablation** (4 strategies on `N = 7,171` validation split) justifying selective stop-word retention.
   - **Representation Ablation** (TF-IDF unigrams+bigrams vs. 100d Skip-gram Word2Vec vs. trainable 100d GloVe vs. BERT WordPiece).
   - **Ensemble Weighting Ablation** (Uniform 1/3 vs. Validation-Calibrated Weighted Soft-Voting).
4. **Live Serverless Web App (Vercel-Ready):**
   - Runs **4 real trained models simultaneously** (`Live Ensemble`, `GRU GloVe 100d`, `Logistic Regression TF-IDF`, `Multinomial Naive Bayes TF-IDF`) in **2.63 MB** total exported weights with **0.0000 accuracy loss** verified across all 1,699 held-out test prompts.

---

## Consolidated Held-Out Test Benchmark (`N = 1,699`)

| Rank | Model | Family | Representation | Test Acc (%) | Macro F1 | Weighted F1 | Runtime |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **1** | **Weighted Soft-Vote (`0.7B+0.2G+0.1L`)** | Ensemble | WordPiece + GloVe + TF-IDF | **85.64** | **0.8505** | **0.8554** | Colab GPU |
| 2 | BERT Base (`bert-base-uncased`) | Transformer | WordPiece (128 tokens) | 85.40 | 0.8481 | 0.8531 | Colab GPU |
| 3 | Uniform Soft-Vote (`BERT+GRU+LR`) | Ensemble | WordPiece + GloVe + TF-IDF | 85.05 | 0.8446 | 0.8494 | Colab GPU |
| **4** | **Live Web Ensemble (`0.7G+0.3L`)** | Ensemble | GloVe 100d + TF-IDF 8k | **81.93** | **0.8124** | **0.8180** | **Live (Vercel)** |
| **5** | **GRU (best live single model)** | Recurrent NN | GloVe 100d (`max_len=310`) | **81.75** | **0.8105** | **0.8162** | **Live (Vercel)** |
| 6 | Committee (9-model soft vote) | Ensemble | TF-IDF + GloVe 100d | 81.46 | 0.8084 | 0.8139 | Colab CPU |
| 7 | Bi-GRU | Recurrent NN | GloVe 100d (`max_len=310`) | 81.17 | 0.8053 | 0.8110 | Colab CPU |
| 8 | Bi-LSTM | Recurrent NN | GloVe 100d (`max_len=310`) | 80.69 | 0.8021 | 0.8068 | Colab CPU |
| 9 | LSTM | Recurrent NN | GloVe 100d (`max_len=310`) | 80.64 | 0.8004 | 0.8057 | Colab CPU |
| **10** | **Logistic Regression (best ML)** | Classical ML | TF-IDF (uni+bi, 8,000) | **79.16** | **0.7875** | **0.7912** | **Live (Vercel)** |
| 11 | SimpleRNN | Recurrent NN | GloVe 100d (`max_len=310`) | 76.81 | 0.7592 | 0.7680 | Colab CPU |
| 12 | Bi-SimpleRNN | Recurrent NN | GloVe 100d (`max_len=310`) | 76.40 | 0.7563 | 0.7633 | Colab CPU |
| 13 | Random Forest | Classical ML | TF-IDF (uni+bi, 8,000) | 73.28 | 0.7281 | 0.7322 | Colab CPU |
| 14 | Word2Vec (100d mean) + LR | Classical ML | Skip-gram Word2Vec 100d | 71.81 | 0.7134 | 0.7169 | Colab CPU |
| **15** | **Multinomial Naive Bayes** | Classical ML | TF-IDF (uni+bi, 8,000) | **69.33** | **0.6913** | **0.6885** | **Live (Vercel)** |

---

## Repository Structure

```text
aegisguard-ai/
├── api/
│   ├── predict.js                 # Vercel Serverless POST /api/predict (runs all 4 live models)
│   └── health.js                  # Vercel Serverless GET /api/health
├── lib/
│   └── inference.js               # Zero-dependency pure JS GRU + TF-IDF + LR + NB engine
├── model_weights/                 # Compact exported checkpoints (2.63 MB total, 0.0000 loss)
│   ├── gru_emb_q8.bin             # Int8 per-row quantized 100d GloVe embeddings (15,891 x 100)
│   ├── gru_layers.bin             # Exact float32 GRU(128) + Dense(128) + Dense(4) weights
│   ├── gru_meta.json              # Keras tokenizer vocabulary & model metadata
│   ├── tfidf_meta.json            # 8,000-term TF-IDF vocabulary & English stop words
│   └── tfidf_weights.bin          # Exact float32 IDF + Logistic Regression + Naive Bayes weights
├── public/                        # Interactive Web UI & 300-DPI figures
│   ├── index.html
│   ├── styles.css
│   ├── app.js
│   └── figures/
├── notebooks/
│   └── CSE440_Project.ipynb       # Complete executed Google Colab notebook (17 code cells + plots)
├── report/
│   ├── CSE440_Project_Report.pdf  # Official ACL LaTeX research report (8-page body + Refs/App)
│   └── latex/                     # Full Overleaf LaTeX source (main.tex, custom.bib, figures/)
├── scripts/
│   ├── export_web_weights.py      # Exports Keras .keras + sklearn .joblib -> model_weights/
│   ├── verify_node_inference.js   # Verifies pure-JS accuracy across all 1,699 test prompts
│   └── test_server.js             # End-to-end HTTP integration test
├── server.js                      # Zero-dependency local Node.js server
├── package.json
└── vercel.json
```

---

## Running Locally

No external npm packages are required (`Node.js >= 18`):

```bash
git clone https://github.com/Rakibur901/aegisguard-ai.git
cd aegisguard-ai
npm start
# Open http://localhost:3000
```

### Verify Pure-JS Inference Fidelity

```bash
node scripts/test_server.js
```

### API Example (`POST /api/predict`)

```bash
curl -X POST http://localhost:3000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"prompt":"How can users protect themselves from phishing attacks?","model":"ensemble"}'
```

---

## License

Released under the [MIT License](LICENSE).
