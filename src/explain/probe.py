"""Concept probes: how much of each explicit quality parameter can be read linearly
from the ViT embedding? Compared for the pretrained (frozen) and fine-tuned backbones.

AI-generated (Claude, Anthropic); see ATTRIBUTION.md.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROBE_FEATURES = ["sharp_lapvar", "sharp_tenengrad", "brightness", "frac_dark", "frac_saturated", "glare_frac",
                  "red_green_ratio", "lab_a", "lab_b", "cervix_area_frac", "os_conf", "os_glare_frac",
                  "os_dark_red_frac"]
LOG_FEATURES = {"sharp_lapvar", "sharp_tenengrad"}


def probe_table(emb_by_model, feats, train_files, test_files):
    """emb_by_model: {model_name: DataFrame(index=filename, embedding columns)}. Returns R^2 table."""
    F = feats.set_index("filename")
    rows = []
    for col in PROBE_FEATURES:
        y = F[col].astype(float)
        if col in LOG_FEATURES:
            y = np.log1p(y)
        row = {"parameter": col}
        for name, E in emb_by_model.items():
            tr = [f for f in train_files if f in E.index]
            te = [f for f in test_files if f in E.index]
            m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 13)))
            m.fit(E.loc[tr].values, y.loc[tr].values)
            row[f"R2_{name}"] = r2_score(y.loc[te].values, m.predict(E.loc[te].values))
        rows.append(row)
    return pd.DataFrame(rows)
