"""Compare the intent classifiers on the labelled test set (accuracy and confusion matrices).
The embedding model and thresholds were chosen by choose_embedding.py (EXAMPLES only)."""
import pandas as pd
from sklearn.metrics import accuracy_score

from config import APP_DIR
from entities import Gazetteer
from intents import EmbeddingClassifier, deployed_intent, rule_intent

OUT = APP_DIR / "results"
OUT.mkdir(exist_ok=True)
gazetteer = Gazetteer()
classifier = EmbeddingClassifier(gazetteer)

test = pd.read_csv(APP_DIR / "data" / "intent_testset.csv")
found = [gazetteer.extract(q)[0] for q in test.question]
test["rule_based"] = [rule_intent(q, e) or "ask_rephrase" for q, e in zip(test.question, found)]
test["embedding"] = [classifier.predict(q, e) or "ask_rephrase" for q, e in zip(test.question, found)]
# the deployed function: embedding with the rules as backup
test["hybrid"] = [deployed_intent(classifier, q, e) or "ask_rephrase" for q, e in zip(test.question, found)]

summary = []
for name in ["rule_based", "embedding", "hybrid"]:
    asked = test[name] == "ask_rephrase"
    summary.append({"classifier": name, "questions": len(test),
                    "accuracy": accuracy_score(test.intent, test[name]),
                    "asked_to_rephrase": int(asked.sum()),
                    "wrong_route": int(((test[name] != test.intent) & ~asked).sum())})
    print(f"\nconfusion matrix, {name} (rows = true type):")
    print(pd.crosstab(test.intent, test[name]).to_string())
summary = pd.DataFrame(summary)
summary.round(3).to_csv(OUT / "intent_summary.csv", index=False)
print("\n", summary.round(3).to_string(index=False))
for name in ["rule_based", "embedding", "hybrid"]:
    print(f"\n{name} mistakes:")
    for r in test[test[name] != test.intent].itertuples():
        print(f"   [{r.intent} -> {getattr(r, name)}] {r.question}")
