"""Compare embedding models and pick the minimum score and margin by leave-one-out on the EXAMPLES only.
The chosen values are copied into MODEL_NAME, MIN_SCORE and MIN_MARGIN in intents.py."""
import numpy as np
import pandas as pd

import intents
from entities import Gazetteer

# ---------------------------------------------------------------- model and threshold choice (examples only)
gazetteer = Gazetteer()
names = list(intents.EXAMPLES)
results = []
for model_name in ["sentence-transformers/all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5"]:
    intents.MODEL_NAME = model_name
    clf = intents.EmbeddingClassifier(gazetteer)
    similarity = clf.vectors @ clf.vectors.T
    np.fill_diagonal(similarity, -1)
    labels = np.array(clf.labels)
    per_intent = np.stack([similarity[:, labels == n].max(axis=1) for n in names], axis=1)
    order = np.argsort(-per_intent, axis=1)
    rows = np.arange(len(labels))
    best, second = per_intent[rows, order[:, 0]], per_intent[rows, order[:, 1]]
    correct = np.array(names)[order[:, 0]] == labels
    for score in np.quantile(best, [0.0, 0.03, 0.08, 0.15]):
        for margin in [0.0, 0.005, 0.01, 0.02]:
            answered = (best >= score) & (best - second >= margin)
            results.append({"model": model_name, "min_score": round(float(score), 3), "min_margin": margin,
                            "loo_accuracy_all": correct.mean(), "answered": answered.mean(),
                            "correct_when_answered": correct[answered].mean(),
                            "utility": (answered & correct).mean() - (answered & ~correct).mean()})
table = pd.DataFrame(results).sort_values("utility", ascending=False)
table.round(3).to_csv("results/intent_model_and_threshold_search.csv", index=False)
print(table.groupby("model")[["loo_accuracy_all", "utility"]].max().round(3).to_string())
chosen = table.iloc[0]
print("\nchosen:\n", chosen.to_string())
