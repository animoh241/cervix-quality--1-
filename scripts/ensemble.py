"""Ensemble the fine-tuned ViT with the random forest, and tune class decision thresholds.

Everything is chosen on the VALIDATION split only; the test split is touched once, at the end.
  1. p = w * P_vit + (1 - w) * P_forest            (w chosen on validation)
  2. class = argmax(log p + b),  b = (b_usable, b_limited, 0)   (biases chosen on validation)
     The biases move the decision boundaries, so a rarer class (limited) can be predicted
     more often when the evidence for it is close.
Writes results/ensemble*.csv, a confusion matrix, a summary.md section and models/ensemble.json.

Usage: python scripts/ensemble.py --img-dir to_label --labels labeling/labels.csv
AI-generated (Claude, Anthropic); see ATTRIBUTION.md.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import CLASSES  # noqa: E402
from src.data.dataset import make_loader  # noqa: E402
from src.data.labels import load_labels  # noqa: E402
from src.evaluate import class_metrics, fmt_table, plot_confusion  # noqa: E402
from src.features.quality import FEATURE_COLS  # noqa: E402
from src.train import device_auto, load_vit, predict  # noqa: E402

R, M = ROOT / "results", ROOT / "models"


def metrics(y, p):
    pred = p.argmax(1)
    m = class_metrics(y, pred, p)
    m["balanced_accuracy"] = np.mean([m[f"recall_{c}"] for c in CLASSES])
    return m


def combine(pv, pf, w, b):
    p = w * pv + (1 - w) * pf
    z = np.log(p + 1e-9) + np.array([b[0], b[1], 0.0])
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def objective(m):
    return m["macro_f1"] + m["qwk"]          # balanced performance across classes + ordinal agreement


def search(y, pv, pf, weights, biases):
    rows = []
    for w in weights:
        for bu, bl in itertools.product(biases, biases):
            m = metrics(y, combine(pv, pf, w, (bu, bl)))
            rows.append({"w_vit": w, "bias_usable": bu, "bias_limited": bl, "val_macro_f1": m["macro_f1"],
                         "val_qwk": m["qwk"], "val_accuracy": m["accuracy"], "score": objective(m),
                         "shift": abs(bu) + abs(bl)})
    g = pd.DataFrame(rows).sort_values(["score", "shift"], ascending=[False, True])
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--labels", required=True)
    args = ap.parse_args()
    img_dir = Path(args.img_dir)

    df = load_labels(args.labels, img_dir)
    sp = pd.read_csv(R / "splits.csv")
    df = df.merge(sp, on="filename", how="inner")
    va, te = (df[df.split == s].reset_index(drop=True) for s in ("val", "test"))
    print(f"val {len(va)}  test {len(te)}  (expected from Kaggle split: "
          f"{(sp.split == 'val').sum()} / {(sp.split == 'test').sum()})")

    F = pd.read_csv(R / "features.csv").set_index("filename")
    forest = joblib.load(M / "forest.joblib")
    pf_va, pf_te = (forest.predict_proba(F.loc[d.filename, FEATURE_COLS]) for d in (va, te))

    dev = device_auto()
    vit, cfg = load_vit(M / "vit_best.pt", dev)
    def vit_p(d):
        o = predict(vit, make_loader(d, [img_dir], cfg["img_size"], False, 16, None, False, 0), dev)
        assert list(o["filenames"]) == list(d.filename)
        return o["proba"]
    pv_va, pv_te = vit_p(va), vit_p(te)
    yva, yte = va.y.values, te.y.values

    weights = np.round(np.arange(0, 1.01, 0.1), 2)
    biases = np.arange(-1.0, 1.51, 0.25)
    # (a) weight only, (b) thresholds on ViT alone, (c) weight + thresholds
    g_w = search(yva, pv_va, pf_va, weights, [0.0])
    w_only = float(g_w.iloc[0].w_vit)
    g_vit = search(yva, pv_va, pf_va, [1.0], biases)
    b_vit = (float(g_vit.iloc[0].bias_usable), float(g_vit.iloc[0].bias_limited))
    g_all = search(yva, pv_va, pf_va, weights, biases)
    best = g_all.iloc[0]
    w, b = float(best.w_vit), (float(best.bias_usable), float(best.bias_limited))
    g_all.head(15).to_csv(R / "ensemble_val_search_top.csv", index=False)

    variants = {
        "Fine-tuned ViT alone (current model)": (1.0, (0.0, 0.0)),
        "Random forest alone": (0.0, (0.0, 0.0)),
        f"Ensemble, weight tuned (w_vit={w_only:.1f})": (w_only, (0.0, 0.0)),
        f"ViT + tuned thresholds (b_usable={b_vit[0]:+.2f}, b_limited={b_vit[1]:+.2f})": (1.0, b_vit),
        f"Ensemble + tuned thresholds (w_vit={w:.1f}, b_usable={b[0]:+.2f}, b_limited={b[1]:+.2f}) = FINAL": (w, b),
    }
    rows = []
    for name, (ww, bb) in variants.items():
        mv, mt = metrics(yva, combine(pv_va, pf_va, ww, bb)), metrics(yte, combine(pv_te, pf_te, ww, bb))
        rows.append({"model": name, "val_macro_f1": mv["macro_f1"], "val_qwk": mv["qwk"],
                     "test_accuracy": mt["accuracy"], "test_balanced_accuracy": mt["balanced_accuracy"],
                     "test_macro_f1": mt["macro_f1"], "test_qwk": mt["qwk"], "test_recall_usable": mt["recall_usable"],
                     "test_recall_limited": mt["recall_limited"], "test_recall_unusable": mt["recall_unusable"],
                     "test_unusable_passed_as_usable": mt["unusable_passed_as_usable"]})
    tab = pd.DataFrame(rows)
    tab.to_csv(R / "ensemble.csv", index=False)
    tab.to_csv(R / "ensemble_comparison.csv", index=False)
    final_p = combine(pv_te, pf_te, w, b)
    plot_confusion(yte, final_p.argmax(1), "Final: ensemble + tuned thresholds (test)", R / "figures" / "confusion_ensemble.png")
    json.dump({"vit_weight": w, "bias": [b[0], b[1], 0.0], "w_vit": w, "bias_usable": b[0], "bias_limited": b[1],
               "chosen_on": "validation split (macro F1 + QWK)", "classes": CLASSES}, open(M / "ensemble.json", "w"), indent=2)
    print(fmt_table(tab))

    section = ("## Ensemble and threshold tuning (chosen on validation, reported on test)\n\n"
               "The ViT and the random forest make different mistakes, so their class probabilities are averaged "
               "with weight w, and per-class decision biases are added to the log-probabilities. Both were chosen on "
               "the validation split by grid search (w in 0 to 1, biases in -1 to 1.5), maximizing macro F1 + QWK.\n\n"
               + fmt_table(tab) + "\n\n![](figures/confusion_ensemble.png)\n")
    s = (R / "summary.md").read_text()
    s = s.split("## Ensemble and threshold tuning")[0].rstrip() + "\n\n" + section
    (R / "summary.md").write_text(s)
    print("\nSaved models/ensemble.json and results/ensemble.csv")


if __name__ == "__main__":
    main()
