"""Load labeler exports and build reproducible splits.

AI-generated (Claude, Anthropic); see ATTRIBUTION.md.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import CLASS_TO_IDX, CLASSES, REASONS, SEED


def load_labels(labels_csv, img_dir, manifest_csv=None):
    df = pd.read_csv(labels_csv, dtype={"reasons": str}).fillna({"reasons": ""})
    df = df[df["label"].isin(CLASSES)].drop_duplicates("filename", keep="last").reset_index(drop=True)
    exists = df["filename"].map(lambda f: (Path(img_dir) / f).exists())
    if (~exists).any():
        print(f"[labels] dropping {(~exists).sum()} rows whose image is missing")
    df = df[exists].reset_index(drop=True)
    df["y"] = df["label"].map(CLASS_TO_IDX)
    for r in REASONS:
        df[f"r_{r}"] = df["reasons"].map(lambda s, r=r: int(r in str(s).split("|")))
    # Usable images have no reasons by definition
    df.loc[df["label"] == "usable", [f"r_{r}" for r in REASONS]] = 0
    if manifest_csv is not None and Path(manifest_csv).exists():
        man = pd.read_csv(manifest_csv)[["filename", "source", "tz_type", "orig_w", "orig_h"]]
        df = df.merge(man, on="filename", how="left")
    else:
        df["source"] = df["filename"].str.slice(0, 3).map({"trn": "train", "add": "additional"}).fillna("unknown")
    return df


def make_splits(df, out_csv, val_frac=0.15, test_frac=0.15, seed=SEED):
    """Stratified 70/15/15 split by class. Saved so every experiment uses the same split."""
    if Path(out_csv).exists():
        sp = pd.read_csv(out_csv)
        if set(sp["filename"]) == set(df["filename"]):
            return df.merge(sp, on="filename")
        print("[split] label set changed; re-splitting")
    idx = np.arange(len(df))
    tr, tmp = train_test_split(idx, test_size=val_frac + test_frac, stratify=df["y"], random_state=seed)
    va, te = train_test_split(tmp, test_size=test_frac / (val_frac + test_frac), stratify=df["y"].iloc[tmp],
                              random_state=seed)
    split = np.empty(len(df), dtype=object)
    split[tr], split[va], split[te] = "train", "val", "test"
    df = df.copy()
    df["split"] = split
    df[["filename", "split"]].to_csv(out_csv, index=False)
    return df


def class_counts_table(df):
    t = pd.crosstab(df["label"], df["split"]).reindex(CLASSES)
    t["total"] = t.sum(axis=1)
    return t


def reason_weights(df):
    """Positive weights for the reason head (handles rare tags)."""
    pos = df[[f"r_{r}" for r in REASONS]].mean().clip(lower=0.02).values
    return (1 - pos) / pos


def load_relabel(relabel_csv, df):
    if relabel_csv is None or not Path(relabel_csv).exists():
        return None
    rl = pd.read_csv(relabel_csv, dtype={"reasons": str}).fillna({"reasons": ""})
    rl = rl[rl["label"].isin(CLASSES)]
    return rl.merge(df[["filename", "label"]], on="filename", suffixes=("_second", "_first"))
