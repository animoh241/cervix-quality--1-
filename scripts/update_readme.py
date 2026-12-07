"""Fill the README Evaluation section from results/*.csv (between the EVAL markers).

Usage: python scripts/update_readme.py
AI-generated (Claude, Anthropic); see ATTRIBUTION.md.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluate import fmt_table  # noqa: E402

R = ROOT / "results"


def t(name, cols=None, n=None):
    p = R / f"{name}.csv"
    if not p.exists():
        return f"_({name}.csv not found; run scripts/run_all.py)_"
    df = pd.read_csv(p)
    if cols:
        df = df[[c for c in cols if c in df.columns]]
    return fmt_table(df.head(n) if n else df)


def main():
    parts = [
        "All numbers are on the held-out **test split** unless noted. Full tables and every figure: "
        "[`results/summary.md`](results/summary.md).",
        "### 1. Approach comparison: explicit rules vs learned model\n\n"
        "Quadratic weighted kappa (QWK) is the headline metric because the classes are ordered. "
        "`unusable_passed_as_usable` is the costliest error (a bad photo accepted).\n\n"
        + t("approach_comparison"),
        "### 1b. Ensemble and class thresholds (fit on validation, scored once on test)\n\n"
        "p = w * p_ViT + (1 - w) * p_forest, then argmax(log p + bias); w and the usable/limited biases "
        "were chosen on validation only. Produced by `scripts/ensemble.py`.\n\n" + t("ensemble_comparison"),
        "### 2. My own labeling consistency (ceiling for any model)\n\n" + t("consistency"),
        "### 3. Ablation study (one design choice changed per run)\n\n" + t("ablation"),
        "### 4. Reason tags (F1 on limited and unusable test images)\n\n" + t("reason_f1"),
        "### 5. Detector (fine-tuned YOLO11n)\n\n" + t("detector_map"),
        "### 6. What the models rely on\n\n**SHAP, random forest (top parameters):**\n\n"
        + t("shap_top", ["parameter", "unusable", "overall"], 8)
        + "\n\n**Concept probes (test R², how well each parameter can be read from the ViT embedding):**\n\n"
        + t("concept_probes")
        + "\n\n**Where rules and the ViT disagree:**\n\n" + t("disagreement_counts")
        + "\n\n![Counterfactual sweeps](results/figures/counterfactual_sweeps.png)\n\n"
          "![SHAP](results/figures/shap_unusable.png)\n\n"
          "![ViT right, rules wrong](results/figures/disagree_vit_right.png)",
        "### 6b. Columnar epithelium presence and visible extent (experimental)\n\n"
        "From the fine-tuned YOLO detector, scored against my own boxes (presence threshold chosen on validation; "
        "extent = columnar box area / cervix box area, levels from tertiles of my labeled extent on training images).\n\n"
        + t("columnar_presence") + "\n\n" + t("columnar_extent"),
        "### 7. Error analysis by input type\n\n" + t("error_by_type")
        + "\n\n![Most confident mistakes](results/figures/errors_most_confident.png)",
        "### 8. Shortcut tests and edge cases\n\n" + t("shortcut_tests") + "\n\n" + t("edge_cases"),
        "### 9. Hyperparameter tuning (validation set) and training curves\n\n" + t("tuning")
        + "\n\n![Training curves](results/figures/training_curves_best.png)",
        "### 10. Inference time\n\n" + t("inference_time"),
    ]
    body = "\n\n".join(parts)
    readme = (ROOT / "README.md").read_text()
    a, b = "<!-- EVAL:START -->", "<!-- EVAL:END -->"
    new = readme.split(a)[0] + a + "\n" + body + "\n" + b + readme.split(b)[1]
    (ROOT / "README.md").write_text(new)
    print("README Evaluation section updated.")


if __name__ == "__main__":
    main()
