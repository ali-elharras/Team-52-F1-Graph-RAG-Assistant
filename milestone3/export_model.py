"""Run ONCE, outside the application: rebuild the Milestone 1 final model (logistic regression,
training seasons 2003-2019, threshold chosen on 2020-2021) and save it with its preprocessing.
The application only loads these files; it never fits a model."""
import json

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import ARTIFACTS
from features import FEATURES, TARGET, build_feature_table

features, _ = build_feature_table()
train = features[(features["year"] >= 2003) & (features["year"] <= 2019)]
val = features[features["year"].isin([2020, 2021])]
test = features[features["year"] >= 2022]

model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                      LogisticRegression(max_iter=1000)).fit(train[FEATURES], train[TARGET])

precision, recall, thresholds = precision_recall_curve(val[TARGET], model.predict_proba(val[FEATURES])[:, 1])
f1 = 2 * precision * recall / (precision + recall + 1e-12)
threshold = float(thresholds[np.argmax(f1[:-1])])

prob = model.predict_proba(test[FEATURES])[:, 1]
metrics = {"rows": len(features), "threshold": threshold,
           "test_roc_auc": roc_auc_score(test[TARGET], prob),
           "test_pr_auc": average_precision_score(test[TARGET], prob),
           "test_f1": f1_score(test[TARGET], prob >= threshold)}

# Global findings: mean absolute SHAP value per feature on the test set (same setup as Milestone 1)
background = pd.DataFrame(model[:-1].transform(train[FEATURES]), columns=FEATURES)
explainer = shap.LinearExplainer(model[-1], shap.maskers.Independent(background, max_samples=len(background)))
sv = explainer(pd.DataFrame(model[:-1].transform(test[FEATURES]), columns=FEATURES))
global_findings = {"mean_abs_shap": dict(sorted(zip(FEATURES, np.abs(sv.values).mean(axis=0).round(4).tolist()),
                                                key=lambda x: -x[1]))}

ARTIFACTS.mkdir(exist_ok=True)
joblib.dump({"model": model, "threshold": threshold, "features": FEATURES,
             "background": background,
             "train_imputed": model[0].transform(train[FEATURES]),
             "train_medians": dict(zip(FEATURES, model[0].statistics_.tolist()))},
            ARTIFACTS / "podium_model.joblib", compress=3)
(ARTIFACTS / "global_findings.json").write_text(json.dumps(global_findings, indent=2))
(ARTIFACTS / "export_check.json").write_text(json.dumps(metrics, indent=2))

# Data ranges, used to justify the limits of the manual input form
known = features[features["year"] >= 2003][FEATURES]
ranges = pd.DataFrame({"min_all": features[FEATURES].min(), "max_all": features[FEATURES].max(),
                       "min_2003": known.min(), "max_2003": known.max(), "median": known.median()})
ranges.round(4).to_csv(ARTIFACTS / "feature_ranges.csv")

print(json.dumps(metrics, indent=2))
