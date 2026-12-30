"""Score one passenger from their check-in details with the saved model, and explain the result."""
import json
import os

import joblib
import numpy as np
import pandas as pd

from .features import model_inputs
from .labels import describe

ANSWER_COLUMNS = ["q1_age_band", "q3_work_type", "q4_income", "q5_children", "q6_assistance", "q7_trip_purpose",
                  "q8_cabin_class", "q9_free_change", "q10_who_paid", "q11_booking_lead", "q12_flight_length",
                  "q13_domestic_intl", "q14_connection", "q15_fixed_commitment", "q16_party_size", "q17_departure_time",
                  "q18_flights_12m", "q19_loyalty", "q20_delays_12m", "q21_longest_delay", "q22_past_complaint",
                  "q23_nothing_important", "q23_miss_connection", "q23_miss_event", "q23_extra_costs", "q23_lost_pay",
                  "q24_someone_waiting", "q25_plan_flexibility"]
COSTS = ["q23_nothing_important", "q23_miss_connection", "q23_miss_event", "q23_extra_costs", "q23_lost_pay"]
ACTIONS = {"High": "Protect the connection, offer rebooking first and send personal updates",
           "Medium": "Send proactive updates and offer self-service rebooking",
           "Low": "Standard handling"}


def load(models_dir="models"):
    return joblib.load(os.path.join(models_dir, "model.joblib")), json.load(open(os.path.join(models_dir, "metadata.json")))


def score(answers, model, meta, top_n=3):
    """answers: dict with survey keys (q1 to q25). Unanswered questions stay blank;
    the model fills blanks with typical values from the training set."""
    raw = pd.DataFrame([{c: answers.get(c, np.nan) for c in ANSWER_COLUMNS}])
    for c in COSTS:
        raw[c] = pd.to_numeric(raw[c], errors="coerce").fillna(0)
    X = model_inputs(raw)[meta["features"]]
    proba = model.predict_proba(X)[0]
    g = int(np.argmax(proba * np.array(meta["decision_weights"])))
    group = meta["groups"][g]

    # Reasons: the inputs that push this passenger most toward their group
    # (High is compared with Low, Low with High, Medium with the average of the two)
    if not hasattr(model.named_steps["model"], "coef_"):
        return {"group": group, "confidence": round(float(proba[g]), 2),
                "probabilities": {k: round(float(p), 2) for k, p in zip(meta["groups"], proba)},
                "reasons": [], "suggested_action": ACTIONS[group]}
    coef = model.named_steps["model"].coef_
    direction = {0: coef[0] - coef[2], 1: coef[1] - (coef[0] + coef[2]) / 2, 2: coef[2] - coef[0]}[g]
    z = model.named_steps["scale"].transform(model.named_steps["fill_blanks"].transform(X))[0]
    push = direction * z
    reasons = []
    for j in np.argsort(-push):
        if push[j] <= 0.05 or len(reasons) == top_n:
            break
        label = describe(meta["features"][j], z[j])
        if label and label not in reasons:
            reasons.append(label)
    return {"group": group, "confidence": round(float(proba[g]), 2),
            "probabilities": {k: round(float(p), 2) for k, p in zip(meta["groups"], proba)},
            "reasons": reasons, "suggested_action": ACTIONS[group]}
