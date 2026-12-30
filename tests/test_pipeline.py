"""Quick checks on the 1,000-row sample (run from the repository root: pytest -q)."""
import json
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))

from delay_sensitivity.cleaning import fix_contradictions, quality_flags, read_raw  # noqa: E402
from delay_sensitivity.config import GROUPS, WEIGHTS  # noqa: E402
from delay_sensitivity.features import model_inputs  # noqa: E402
from delay_sensitivity.models import best_weights, logistic_regression  # noqa: E402
from delay_sensitivity.predict import score  # noqa: E402
from delay_sensitivity.scoring import GroupScorer, sub_scores  # noqa: E402

SAMPLE = os.path.join(ROOT, "data", "raw", "delay_survey_sample_1000.csv")


def test_sub_scores_are_between_0_and_100():
    s = sub_scores(read_raw(SAMPLE))
    assert s[list(WEIGHTS) + ["dsi"]].min().min() >= 0
    assert s[list(WEIGHTS) + ["dsi"]].max().max() <= 100


def test_inputs_never_include_income_gender_or_target():
    X = model_inputs(fix_contradictions(read_raw(SAMPLE)))
    assert len(X) == 1000
    assert not any(c.startswith(("income", "gender", "q2_", "q26", "q27", "q28", "q29", "q30", "q31", "q32", "q33")) for c in X.columns)


def test_groups_are_ordered_low_to_high():
    df = fix_contradictions(read_raw(SAMPLE))
    s = sub_scores(df[quality_flags(df) == "ok"])
    groups = GroupScorer().fit(s).kmeans_groups(s)
    means = s.groupby(groups)["dsi"].mean().sort_index().values      # 0 = Low, 1 = Medium, 2 = High
    assert np.all(np.diff(means) > 0)


def test_scoring_a_passenger_returns_a_group_and_reasons():
    df = fix_contradictions(read_raw(SAMPLE))
    df = df[quality_flags(df) == "ok"]
    s = sub_scores(df)
    y = GroupScorer().fit(s).kmeans_groups(s).values
    X = model_inputs(df)
    model = logistic_regression().fit(X, y)
    meta = {"features": list(X.columns), "groups": GROUPS, "decision_weights": list(best_weights(y, model.predict_proba(X)))}
    answers = json.load(open(os.path.join(ROOT, "examples", "business_tight_connection.json")))
    result = score(answers, model, meta)
    assert result["group"] in GROUPS
    assert abs(sum(result["probabilities"].values()) - 1) < 0.02
    assert isinstance(result["reasons"], list)
