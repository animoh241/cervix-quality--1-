"""Arm A: guideline-style threshold rules on the explicit quality parameters.

Thresholds are chosen by random search on the TRAIN split only, maximizing quadratic
weighted kappa. This is the stand-in for written acquisition criteria.

AI-generated (Claude, Anthropic); see ATTRIBUTION.md.
"""
import json

import numpy as np
from sklearn.metrics import cohen_kappa_score

from src.config import REASONS

PARAMS = ["missing_os", "t_sharp_u", "t_sharp_l", "t_dark_u", "t_sat_u", "t_osglare_l", "t_osconf_l", "t_osdark_l"]


class RuleModel:
    def __init__(self, **t):
        self.t = t

    def predict(self, X):
        """X: DataFrame of feature_table columns. Returns class index array (0 usable, 1 limited, 2 unusable)."""
        t = self.t
        y = np.zeros(len(X), dtype=int)
        no_os = X["os_found"] == 0
        unusable = ((X["cervix_found"] == 0) | (no_os & (t.get("missing_os", 2) == 2)) |
                    (X["sharp_lapvar"] < t["t_sharp_u"]) |
                    (X["brightness"] < t["t_dark_u"]) | (X["frac_saturated"] > t["t_sat_u"]))
        limited = (no_os | (X["os_touches_edge"] == 1) | (X["cervix_touches_edge"] == 1) |
                   (X["os_glare_frac"] > t["t_osglare_l"]) | (X["os_conf"] < t["t_osconf_l"]) |
                   (X["sharp_lapvar"] < t["t_sharp_l"]) | (X["os_dark_red_frac"] > t["t_osdark_l"]))
        y[limited.values] = 1
        y[unusable.values] = 2
        return y

    def predict_reasons(self, X):
        """Rule-implied reason tags, same order as config.REASONS."""
        t = self.t
        R = np.zeros((len(X), len(REASONS)), dtype=int)
        col = {r: i for i, r in enumerate(REASONS)}
        R[:, col["blur"]] = (X["sharp_lapvar"] < t["t_sharp_l"]).values
        R[:, col["dark"]] = (X["brightness"] < t["t_dark_u"] * 1.15).values
        R[:, col["overexposed"]] = (X["frac_saturated"] > t["t_sat_u"] * 0.5).values
        R[:, col["glare"]] = (X["os_glare_frac"] > t["t_osglare_l"]).values
        R[:, col["blood"]] = (X["os_dark_red_frac"] > t["t_osdark_l"]).values
        R[:, col["frame"]] = (X["cervix_touches_edge"] == 1).values
        R[:, col["os_hidden"]] = ((X["os_found"] == 0) | (X["os_touches_edge"] == 1) |
                                  (X["os_glare_frac"] > t["t_osglare_l"])).values
        R[self.predict(X) == 0] = 0
        return R

    def to_json(self, path):
        json.dump(self.t, open(path, "w"), indent=2)

    @classmethod
    def from_json(cls, path):
        return cls(**json.load(open(path)))


def fit_rules(X, y, n_iter=3000, seed=0):
    rng = np.random.default_rng(seed)
    q = lambda c, lo, hi: np.quantile(X[c], np.linspace(lo, hi, 25))
    grid = {
        "t_sharp_u": q("sharp_lapvar", 0.0, 0.5), "t_sharp_l": q("sharp_lapvar", 0.0, 0.7),
        "t_dark_u": q("brightness", 0.0, 0.3), "t_sat_u": np.r_[q("frac_saturated", 0.6, 1.0), 1.0],
        "t_osglare_l": np.r_[q("os_glare_frac", 0.5, 1.0), 1.0], "t_osconf_l": np.r_[0.0, q("os_conf", 0.0, 0.5)],
        "t_osdark_l": np.r_[q("os_dark_red_frac", 0.6, 1.0), 1.0],
        "missing_os": np.array([1, 2]),       # does a missing os mean limited (1) or unusable (2)?
    }
    best, best_k = None, -1
    for _ in range(n_iter):
        t = {k: float(rng.choice(v)) for k, v in grid.items()}
        t["t_sharp_l"] = max(t["t_sharp_l"], t["t_sharp_u"])
        t["missing_os"] = int(t["missing_os"])
        k = cohen_kappa_score(y, RuleModel(**t).predict(X), weights="quadratic")
        if k > best_k:
            best, best_k = t, k
    return RuleModel(**best), best_k
