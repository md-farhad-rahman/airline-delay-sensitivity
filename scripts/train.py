"""Build the delay sensitivity groups and compare three ways of predicting them at check-in.

Steps: clean -> split 60/20/20 -> score and groups (fitted on the training set only) -> compare a trip
purpose rule, logistic regression and a random forest on the validation set -> test once -> save the model.

Run:  python scripts/train.py [survey.csv]
Writes models/model.joblib, models/metadata.json, reports/results.json and data/processed/scored.csv
"""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import train_test_split

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)

from delay_sensitivity.cleaning import fix_contradictions, quality_flags, read_raw  # noqa: E402
from delay_sensitivity.config import GROUPS, SEED, WEIGHTS  # noqa: E402
from delay_sensitivity.features import model_inputs  # noqa: E402
from delay_sensitivity.models import (TripPurposeRule, best_weights, logistic_regression, predict_groups,  # noqa: E402
                                      random_forest, scores)
from delay_sensitivity.scoring import GroupScorer, cronbach_alpha, sub_scores  # noqa: E402

RAW = sys.argv[1] if len(sys.argv) > 1 else "data/raw/delay_survey_raw_responses_100000.csv"
if not os.path.exists(RAW):
    sys.exit(f"{RAW} not found. Run: python scripts/generate_data.py")

# 1. Clean: remove careless answers, correct contradictions
raw = fix_contradictions(read_raw(RAW))
flags = quality_flags(raw)
df = raw[flags == "ok"].copy()

# 2. Split before anything is learned from the data
s = sub_scores(df)
strata = df["q7_trip_purpose"].fillna("Missing") + "_" + pd.qcut(s["dsi"], 5, labels=False).astype(str)
if strata.value_counts().min() < 10:
    strata = pd.qcut(s["dsi"], 5, labels=False).astype(str)
tr, rest = train_test_split(df.index, test_size=0.4, stratify=strata, random_state=SEED)
va, te = train_test_split(rest, test_size=0.5, stratify=strata[rest], random_state=SEED)

# 3. Score and groups: k-means fitted on the training set, applied to the rest
scorer = GroupScorer().fit(s.loc[tr])
s["group"] = scorer.kmeans_groups(s)
kappa = cohen_kappa_score(s.loc[tr, "group"], scorer.tertile_groups(s.loc[tr]))

X, y = model_inputs(df), s["group"].values
idx = {"train": df.index.isin(tr), "validation": df.index.isin(va), "test": df.index.isin(te)}

# 4. Compare on the validation set (small searches, no test data)
rule = TripPurposeRule().fit(df.loc[idx["train"], "q7_trip_purpose"].fillna("Missing").values, y[idx["train"]])
rule_val = scores(y[idx["validation"]], rule.predict(df.loc[idx["validation"], "q7_trip_purpose"].fillna("Missing").values))


def search(make, grid):
    best = None
    for params in grid:
        m = make(**params).fit(X[idx["train"]], y[idx["train"]])
        p = m.predict_proba(X[idx["validation"]])
        w = best_weights(y[idx["validation"]], p)
        f1 = scores(y[idx["validation"]], predict_groups(p, w))["macro_f1"]
        if best is None or f1 > best[0]:
            best = (f1, params, w)
    return best


lr_best = search(logistic_regression, [{"C": c} for c in (0.001, 0.01, 0.1, 1.0)])
rf_best = search(random_forest, [{"max_depth": d, "min_samples_leaf": l} for d in (8, 12, 16) for l in (20, 50)])
# Pick the best on validation; within 0.005 macro F1, take the simpler model
chosen = "logistic_regression" if lr_best[0] >= rf_best[0] - 0.005 else "random_forest"

# 5. Refit on training + validation and test each approach once
dev, test = idx["train"] | idx["validation"], idx["test"]
purpose = df["q7_trip_purpose"].fillna("Missing").values
results = {"validation_macro_f1": {"trip_purpose_rule": rule_val["macro_f1"], "logistic_regression": lr_best[0], "random_forest": rf_best[0]},
           "settings": {"logistic_regression": lr_best[1], "random_forest": rf_best[1]}, "chosen": chosen, "test": {}, "train": {}}
rule = TripPurposeRule().fit(purpose[dev], y[dev])
results["test"]["trip_purpose_rule"] = scores(y[test], rule.predict(purpose[test]))
fitted = {}
for name, make, (_, params, w) in [("logistic_regression", logistic_regression, lr_best), ("random_forest", random_forest, rf_best)]:
    m = make(**params).fit(X[dev], y[dev])
    fitted[name] = (m, w)
    results["test"][name] = scores(y[test], predict_groups(m.predict_proba(X[test]), w))
    results["train"][name] = scores(y[dev], predict_groups(m.predict_proba(X[dev]), w))

model, weights = fitted[chosen]
pred = predict_groups(model.predict_proba(X[test]), weights)
correct = pd.Series(pred == y[test])
results["test_accuracy_by"] = {col: correct.groupby(df.loc[test, col].fillna("Not given").values).mean().round(3).to_dict()
                               for col in ["q2_gender", "q1_age_band"]}
history_blank = df.loc[test].copy()
for c in ["q18_flights_12m", "q19_loyalty", "q20_delays_12m", "q21_longest_delay", "q22_past_complaint"]:
    history_blank[c] = np.nan
results["first_time_passengers_macro_f1"] = scores(y[test], predict_groups(model.predict_proba(model_inputs(history_blank)), weights))["macro_f1"]
results["data"] = {"respondents": int(len(raw)), "removed": int((flags != "ok").sum()), "kept": int(len(df)),
                   "train": int(idx["train"].sum()), "validation": int(idx["validation"].sum()), "test": int(test.sum()),
                   "cronbach_alpha_train": round(float(cronbach_alpha(s.loc[tr, list(WEIGHTS)])), 3),
                   "kappa_kmeans_vs_thirds_train": round(float(kappa), 3),
                   "group_shares_train": pd.Series(y[idx["train"]]).map(dict(enumerate(GROUPS))).value_counts(normalize=True).round(3).to_dict()}
results["decision_weights"] = list(weights)

# 6. Save
os.makedirs("models", exist_ok=True); os.makedirs("reports", exist_ok=True); os.makedirs("data/processed", exist_ok=True)
joblib.dump(model, "models/model.joblib")
json.dump({"model": chosen, "features": list(X.columns), "groups": GROUPS, "decision_weights": list(weights),
           "test": results["test"][chosen]}, open("models/metadata.json", "w"), indent=1)
json.dump(results, open("reports/results.json", "w"), indent=1)
out = df.join(s[list(WEIGHTS) + ["dsi"]].round(2))
out["delay_group"] = pd.Series(y, index=df.index).map(dict(enumerate(GROUPS)))
out["split"] = np.select([idx["train"], idx["validation"]], ["train", "validation"], "test")
out.to_csv("data/processed/scored.csv", index=False)

table = pd.DataFrame(results["test"]).T[["accuracy", "macro_f1", "f1_low", "f1_medium", "f1_high", "qwk"]]
print(table.to_string())
print(f"\nChosen: {chosen} (validation macro F1: LR {lr_best[0]}, RF {rf_best[0]}, rule {rule_val['macro_f1']})")
