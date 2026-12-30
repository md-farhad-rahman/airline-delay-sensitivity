"""Turn raw survey answers into model inputs. Uses one respondent's answers only, so it also scores new passengers."""
import re

import pandas as pd

from .config import EXCLUDED_PREFIXES, NOMINAL, ORDINAL, OTHER_COSTS


def _slug(text):
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")


def make_features(raw):
    X = pd.DataFrame(index=raw.index)
    for col, (name, order) in ORDINAL.items():
        X[name] = raw[col].map({v: i for i, v in enumerate(order)}).astype(float)
    X["income_not_given"] = (raw["q4_income"] == "Prefer not to say").astype(int)
    X["booking_lead_missing"] = raw["q11_booking_lead"].isna().astype(int)
    X["loyalty_missing"] = raw["q19_loyalty"].isna().astype(int)
    X["longest_delay_missing"] = raw["q21_longest_delay"].isna().astype(int)
    X["plan_flexibility"] = pd.to_numeric(raw["q25_plan_flexibility"], errors="coerce").astype(float)
    X["plan_flexibility_missing"] = X["plan_flexibility"].isna().astype(int)

    def yes(s):
        return (s == "Yes").astype(int)
    X["children"] = yes(raw["q5_children"])
    X["children_missing"] = raw["q5_children"].isna().astype(int)
    X["assistance"] = yes(raw["q6_assistance"])
    X["international"] = (raw["q13_domestic_intl"] == "International").astype(int)
    X["fixed_commitment"] = yes(raw["q15_fixed_commitment"])
    X["someone_waiting"] = yes(raw["q24_someone_waiting"])
    for c in ["q23_nothing_important"] + OTHER_COSTS:
        X[c] = pd.to_numeric(raw[c], errors="coerce").fillna(0).astype(int)

    for col, (prefix, ref, categories) in NOMINAL.items():
        values = raw[col].fillna("Missing")
        for cat in categories + ["Missing"]:
            if cat != ref:
                X[prefix + _slug(cat)] = (values == cat).astype(int)

    business = (raw["q7_trip_purpose"] == "Business").astype(int)
    X["business_x_tight_connection"] = business * (raw["q14_connection"] == "Yes, less than 1 hour to connect")
    X["kids_x_long_flight"] = X["children"] * (raw["q12_flight_length"] == "Over 5 hours")
    X["commitment_x_inflexible"] = X["fixed_commitment"] * (X["plan_flexibility"] <= 2)
    X["employer_paid_business"] = business * (raw["q10_who_paid"] == "My employer")
    X["n_consequences"] = X[OTHER_COSTS].sum(axis=1)
    X["last_minute"] = (raw["q11_booking_lead"] == "0-2 days").astype(int)
    X["premium_cabin"] = raw["q8_cabin_class"].isin(["Business", "First"]).astype(int)
    return X.astype(float)


def model_inputs(raw):
    """Every input known at check-in, without income."""
    X = make_features(raw)
    return X[[c for c in X.columns if not c.startswith(EXCLUDED_PREFIXES)]]
