"""Metrics and standard plots. AI-generated (Claude, Anthropic); see ATTRIBUTION.md."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, recall_score)

from src.config import CLASSES, REASONS


def class_metrics(y, pred, proba=None):
    """Quadratic weighted kappa is the headline: classes are ordered, and usable<->unusable mistakes cost more."""
    y, pred = np.asarray(y), np.asarray(pred)
    m = {
        "qwk": cohen_kappa_score(y, pred, weights="quadratic"),
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro", labels=[0, 1, 2], zero_division=0),
    }
    rec = recall_score(y, pred, average=None, labels=[0, 1, 2], zero_division=0)
    for c, r in zip(CLASSES, rec):
        m[f"recall_{c}"] = r
    unus = y == 2
    m["unusable_passed_as_usable"] = float((pred[unus] == 0).mean()) if unus.any() else float("nan")
    if proba is not None:
        m["ece"] = expected_calibration_error(y, np.asarray(proba))
    return m


def expected_calibration_error(y, proba, n_bins=10):
    conf, pred = proba.max(1), proba.argmax(1)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        s = (conf > lo) & (conf <= hi)
        if s.any():
            ece += s.mean() * abs((pred[s] == y[s]).mean() - conf[s].mean())
    return float(ece)


def reason_metrics(R_true, R_pred, mask=None):
    """Per-tag F1, computed on non-usable images (reasons only apply there)."""
    R_true, R_pred = np.asarray(R_true), np.asarray(R_pred)
    if mask is not None:
        R_true, R_pred = R_true[mask], R_pred[mask]
    rows = []
    for i, r in enumerate(REASONS):
        n = int(R_true[:, i].sum())
        rows.append({"reason": r, "support": n,
                     "f1": f1_score(R_true[:, i], R_pred[:, i], zero_division=0) if n else np.nan})
    df = pd.DataFrame(rows)
    return df, float(np.nanmean(df["f1"])) if df["f1"].notna().any() else float("nan")


def plot_confusion(y, pred, title, path):
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap="Blues")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(3), CLASSES)
    ax.set_yticks(range(3), CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True (my label)")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_history(hist, title, path):
    h = pd.DataFrame(hist)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].plot(h["epoch"], h["train_loss"], label="train")
    ax[0].plot(h["epoch"], h["val_loss"], label="validation")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss"); ax[0].legend()
    ax[1].plot(h["epoch"], h["val_qwk"], label="val QWK")
    ax[1].plot(h["epoch"], h["val_macro_f1"], label="val macro F1")
    ax[1].set_xlabel("epoch"); ax[1].set_ylim(0, 1); ax[1].legend()
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fmt_table(df, digits=3):
    """DataFrame -> GitHub markdown table."""
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else (f"{v:.1e}" if 0 < abs(v) < 0.01 else f"{v:.{digits}f}"))
    cols = list(d.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in d.itertuples(index=False)]
    return "\n".join(lines)
