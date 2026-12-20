const { loadModels, CLASSES } = require("../lib/inference");

module.exports = async function handler(req, res) {
  const st = loadModels();
  res.status(200).json({
    status: "ok",
    project: "AegisGuard AI — CSE440 Multi-Class LLM Prompt Safety Guardrails",
    models_loaded: [
      { id: "ensemble", name: "Live Soft-Vote Ensemble (0.70*GRU + 0.30*LR)", test_acc: 81.93, test_macro_f1: 0.8124 },
      { id: "gru", name: "GRU (GloVe 100d, 128u)", test_acc: 81.75, test_macro_f1: 0.8105 },
      { id: "logistic_regression", name: "Logistic Regression (TF-IDF 8k)", test_acc: 79.16, test_macro_f1: 0.7875 },
      { id: "naive_bayes", name: "Multinomial Naive Bayes (TF-IDF 8k)", test_acc: 69.33, test_macro_f1: 0.6913 },
    ],
    vocab_sizes: { tfidf: st.F, keras_gru: st.V },
    classes: CLASSES,
  });
};
