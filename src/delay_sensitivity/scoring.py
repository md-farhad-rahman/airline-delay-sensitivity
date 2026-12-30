"""The Delay Sensitivity Index and the Low / Medium / High groups (fitted on training data only)."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from .config import GRID_COLS, Q29_MAP, Q31_MAP, Q33_MAP, SEED, WEIGHTS


def sub_scores(raw):
    s = pd.DataFrame(index=raw.index)
    s["s_tolerance"] = raw["q29_accepted_delay"].map(Q29_MAP)
    s["s_scenario"] = ((7 - raw[GRID_COLS]) / 6 * 100).mean(axis=1)      # reverse-coded
    s["s_reaction"] = raw["q31_reaction_2h"].map(Q31_MAP)
    s["s_importance"] = (raw["q32_ontime_importance"] - 1) / 4 * 100
    s["s_pay"] = raw["q33_extra_pay"].map(Q33_MAP)
    s["dsi"] = sum(s[c] * w for c, w in WEIGHTS.items())
    return s


def cronbach_alpha(items):
    k = items.shape[1]
    return k / (k - 1) * (1 - items.var(ddof=1).sum() / items.sum(axis=1).var(ddof=1))


class GroupScorer:
    """k-means (k = 3) on standardised sub-scores, with thirds of the index as a cross-check."""

    def fit(self, s_train):
        items = s_train[list(WEIGHTS)]
        self.scaler_ = StandardScaler().fit(items)
        self.km_ = KMeans(n_clusters=3, n_init=50, random_state=SEED).fit(self.scaler_.transform(items))
        order = pd.Series(self.km_.cluster_centers_ @ np.array(list(WEIGHTS.values()))).sort_values().index
        self.cluster_to_group_ = {int(c): g for c, g in zip(order, range(3))}
        self.cuts_ = s_train["dsi"].quantile([1 / 3, 2 / 3]).values
        return self

    def kmeans_groups(self, s):
        return pd.Series(self.km_.predict(self.scaler_.transform(s[list(WEIGHTS)])), index=s.index).map(self.cluster_to_group_)

    def tertile_groups(self, s):
        return pd.Series(np.digitize(s["dsi"], self.cuts_), index=s.index)
