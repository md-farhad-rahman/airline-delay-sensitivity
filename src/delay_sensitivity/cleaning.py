"""Data quality rules. Each rule looks at one respondent at a time, so it can run before any split."""
import numpy as np
import pandas as pd

from .config import GRID_COLS, OTHER_COSTS, SCALE_COLS


def read_raw(path):
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def fix_contradictions(df):
    """Correct contradictory single answers; returns a copy with an n_fixes column."""
    df = df.copy()
    fix_conn = (df["q14_connection"] == "No") & (df["q23_miss_connection"] == 1)
    fix_delay = (df["q20_delays_12m"] != "0") & (df["q22_past_complaint"] == "I had no delay")
    fix_kids = (df["q16_party_size"] == "0") & (df["q5_children"] == "Yes")
    fix_nothing = (df["q23_nothing_important"] == 1) & ((df[OTHER_COSTS].sum(axis=1) - fix_conn.astype(int)) > 0)
    df.loc[fix_conn, "q23_miss_connection"] = 0
    df.loc[fix_delay, "q22_past_complaint"] = np.nan
    df.loc[fix_kids, "q5_children"] = np.nan
    df.loc[fix_nothing, "q23_nothing_important"] = 0
    df["n_fixes"] = fix_conn.astype(int) + fix_delay.astype(int) + fix_kids.astype(int) + fix_nothing.astype(int)
    return df


def quality_flags(df):
    """ok, straight_liner (same answer across Q30 and every 1-5 scale) or careless (reversed Q30 grid or impossible counts)."""
    straight = (df[GRID_COLS].nunique(axis=1) == 1) & (df[SCALE_COLS].nunique(axis=1) == 1)
    reversed_grid = (df["q30_sat_240min"] - df["q30_sat_15min"]) >= 3
    impossible = (df["q18_flights_12m"] == "0-1") & df["q20_delays_12m"].isin(["2-3", "4 or more"])
    careless = (reversed_grid | impossible) & ~straight
    return pd.Series(np.select([straight, careless], ["straight_liner", "careless"], default="ok"), index=df.index)
