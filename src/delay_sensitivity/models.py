"""The three approaches compared: a trip purpose rule, logistic regression and a random forest."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import SEED


def logistic_regression(C=0.01):
    """Blanks filled with the training median, inputs scaled, classes weighted equally."""
    return Pipeline([("fill_blanks", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
                     ("model", LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))])


def random_forest(max_depth=16, min_samples_leaf=20):
    return Pipeline([("fill_blanks", SimpleImputer(strategy="median")),
                     ("model", RandomForestClassifier(n_estimators=200, max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                                                      class_weight="balanced", n_jobs=-1, random_state=SEED))])


class TripPurposeRule:
    """Baseline: the most common group for each trip purpose in the training set."""

    def fit(self, purpose, y):
        df = {p: np.bincount(y[purpose == p], minlength=3).argmax() for p in np.unique(purpose)}
        self.map_, self.default_ = df, np.bincount(y, minlength=3).argmax()
        return self

    def predict(self, purpose):
        return np.array([self.map_.get(p, self.default_) for p in purpose])


def best_weights(y_true, proba):
    """Weights for Medium and High (Low fixed at 1) that give the best macro F1 on the validation set.
    Medium sits between the other groups, so a small extra weight helps it get predicted."""
    best, best_f1 = (1.0, 1.0, 1.0), f1_score(y_true, proba.argmax(axis=1), average="macro")
    for wm in np.arange(0.8, 2.01, 0.05):
        for wh in np.arange(0.8, 1.41, 0.05):
            f1 = f1_score(y_true, np.argmax(proba * np.array([1, wm, wh]), axis=1), average="macro")
            if f1 > best_f1 + 1e-9:
                best, best_f1 = (1.0, round(float(wm), 2), round(float(wh), 2)), f1
    return best


def predict_groups(proba, weights):
    return np.argmax(proba * np.array(weights), axis=1)


def scores(y_true, pred):
    f1s = f1_score(y_true, pred, average=None, labels=[0, 1, 2])
    return {"accuracy": round(accuracy_score(y_true, pred), 4), "macro_f1": round(float(f1s.mean()), 4),
            "f1_low": round(float(f1s[0]), 3), "f1_medium": round(float(f1s[1]), 3), "f1_high": round(float(f1s[2]), 3),
            "qwk": round(cohen_kappa_score(y_true, pred, weights="quadratic"), 4)}
