"""Columnar epithelium presence and visible extent, from the fine-tuned YOLO detector.

Ground truth comes from my boxes: on every image I boxed, a columnar-epithelium box means
"present", no columnar box means "not visible". Visible extent = columnar box area / cervix
box area (approximate, because boxes are rectangles, not outlines).
The presence threshold and the extent cut-points are chosen on TRAIN/VALIDATION images only;
the test split is scored once.

Usage: python scripts/columnar_eval.py --boxes labeling/boxes.csv
Writes results/columnar_*.csv, a summary.md section and models/columnar.json (used by the app).
AI-generated (Claude, Anthropic); see ATTRIBUTION.md.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score  # noqa: E402

from src.evaluate import fmt_table  # noqa: E402

R, M = ROOT / "results", ROOT / "models"
LEVELS = ["none", "small", "moderate", "extensive"]


def extent_level(ratio, present, cuts):
    if not present:
        return "none"
    return "small" if ratio < cuts[0] else ("moderate" if ratio < cuts[1] else "extensive")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boxes", required=True)
    args = ap.parse_args()

    b = pd.read_csv(args.boxes)
    b["area"] = b.width * b.height
    boxed = b.groupby("filename").agg(
        has_columnar=("box_class", lambda s: int((s == 2).any())),
        cervix_area=("area", lambda a: a[b.loc[a.index, "box_class"] == 0].max() if (b.loc[a.index, "box_class"] == 0).any() else np.nan),
        columnar_area=("area", lambda a: a[b.loc[a.index, "box_class"] == 2].sum()))
    boxed["true_extent"] = (boxed.columnar_area / boxed.cervix_area).clip(upper=1.0)

    F = pd.read_csv(R / "features.csv").set_index("filename")
    sp = pd.read_csv(R / "splits.csv").set_index("filename")
    d = boxed.join(F[["columnar_conf", "columnar_area_frac", "cervix_area_frac"]], how="inner").join(sp)
    d["pred_extent"] = np.where(d.cervix_area_frac > 0, d.columnar_area_frac / d.cervix_area_frac.replace(0, np.nan), 0)
    d["pred_extent"] = d.pred_extent.fillna(0).clip(upper=1.0)
    print("boxed images per split:", d.split.value_counts().to_dict(),
          " columnar present:", d.groupby("split").has_columnar.mean().round(2).to_dict())

    # 1) presence threshold on validation (max F1); test scored once
    va, te, tr = d[d.split == "val"], d[d.split == "test"], d[d.split == "train"]
    grid = np.round(np.arange(0.10, 0.80, 0.05), 2)
    f1s = [f1_score(va.has_columnar, (va.columnar_conf >= t).astype(int), zero_division=0) for t in grid]
    thr = float(grid[int(np.argmax(f1s))])
    rows = []
    for name, s in (("validation", va), ("test", te)):
        p = (s.columnar_conf >= thr).astype(int)
        rows.append({"split": name, "n_images": len(s), "share_with_columnar": s.has_columnar.mean(),
                     "accuracy": accuracy_score(s.has_columnar, p), "precision": precision_score(s.has_columnar, p, zero_division=0),
                     "recall": recall_score(s.has_columnar, p, zero_division=0), "f1": f1_score(s.has_columnar, p, zero_division=0)})
    pres = pd.DataFrame(rows)
    pres.to_csv(R / "columnar_presence.csv", index=False)

    # 2) extent cut-points = tertiles of MY labeled extent on training images with columnar present
    cuts = [float(x) for x in np.quantile(tr.loc[tr.has_columnar == 1, "true_extent"].dropna(), [1 / 3, 2 / 3])]
    te = te.copy()
    te["true_level"] = [extent_level(r, p, cuts) for r, p in zip(te.true_extent.fillna(0), te.has_columnar)]
    te["pred_level"] = [extent_level(r, c >= thr, cuts) for r, c in zip(te.pred_extent, te.columnar_conf)]
    both = te[(te.has_columnar == 1) & (te.columnar_conf >= thr)]
    rho = spearmanr(both.true_extent, both.pred_extent).correlation if len(both) > 2 else np.nan
    ext = pd.DataFrame([{"test_images": len(te), "level_agreement": float((te.true_level == te.pred_level).mean()),
                         "within_one_level": float((abs(te.true_level.map(LEVELS.index) - te.pred_level.map(LEVELS.index)) <= 1).mean()),
                         "n_both_present": len(both), "spearman_extent": rho,
                         "median_abs_extent_error": float((both.true_extent - both.pred_extent).abs().median()) if len(both) else np.nan}])
    ext.to_csv(R / "columnar_extent.csv", index=False)
    pd.crosstab(te.true_level, te.pred_level).reindex(index=LEVELS, columns=LEVELS, fill_value=0).to_csv(R / "columnar_levels_confusion.csv")
    json.dump({"presence_threshold": thr, "extent_cutpoints": cuts, "levels": LEVELS,
               "extent_definition": "columnar box area / cervix box area",
               "chosen_on": "threshold: validation F1; cut-points: tertiles of labeled extent on training images"},
              open(M / "columnar.json", "w"), indent=2)

    section = ("## Columnar epithelium: presence and visible extent (YOLO detector)\n\n"
               f"Presence threshold {thr:.2f} chosen on validation; extent levels from tertiles of my labeled extent on "
               f"training images (small < {cuts[0]:.2f} < moderate < {cuts[1]:.2f} < extensive, as a share of the cervix box).\n\n"
               + fmt_table(pres) + "\n\nVisible extent on the test split:\n\n" + fmt_table(ext) + "\n")
    s = (R / "summary.md").read_text()
    s = s.split("## Columnar epithelium: presence")[0].rstrip() + "\n\n" + section
    (R / "summary.md").write_text(s)
    print(fmt_table(pres)); print(fmt_table(ext)); print("cut-points", cuts, "threshold", thr)


if __name__ == "__main__":
    main()
