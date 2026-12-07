"""Arm B: random forest on the same explicit parameters, plus SHAP attributions.

AI-generated (Claude, Anthropic); see ATTRIBUTION.md.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import cohen_kappa_score, make_scorer
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.multioutput import MultiOutputClassifier

QWK = make_scorer(cohen_kappa_score, weights="quadratic")


def fit_forest(X, y, seed=42):
    grid = {"max_depth": [None, 6, 10], "min_samples_leaf": [1, 3, 5], "max_features": ["sqrt", 0.5]}
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    gs = GridSearchCV(RandomForestClassifier(n_estimators=400, class_weight="balanced", random_state=seed,
                                             n_jobs=-1), grid, scoring=QWK, cv=cv, n_jobs=-1)
    gs.fit(X, y)
    cv_table = pd.DataFrame(gs.cv_results_)[["params", "mean_test_score", "std_test_score"]] \
        .sort_values("mean_test_score", ascending=False)
    return gs.best_estimator_, cv_table


def fit_reason_forest(X, R, seed=42):
    """One forest per reason tag. Tags with no positives in training are skipped (predicted 0)."""
    keep = np.where(R.sum(0) > 0)[0]
    m = MultiOutputClassifier(RandomForestClassifier(n_estimators=300, class_weight="balanced", min_samples_leaf=2,
                                                     random_state=seed, n_jobs=-1))
    m.fit(X, R[:, keep])
    return m, keep


def predict_reasons(model, keep, X, n_reasons):
    out = np.zeros((len(X), n_reasons), dtype=int)
    out[:, keep] = model.predict(X)
    return out


def shap_importance(model, X, class_names, out_png=None):
    """Mean |SHAP| per feature for each class; optional beeswarm for the worst class."""
    import shap
    expl = shap.TreeExplainer(model)
    sv = expl.shap_values(X)
    sv = np.stack(sv, axis=-1) if isinstance(sv, list) else sv          # (n, features, classes)
    imp = pd.DataFrame({c: np.abs(sv[:, :, i]).mean(0) for i, c in enumerate(class_names)}, index=X.columns)
    imp["overall"] = imp.mean(1)
    imp = imp.sort_values("overall", ascending=False)
    if out_png is not None:
        import matplotlib.pyplot as plt
        plt.figure()
        shap.summary_plot(sv[:, :, -1], X, show=False, max_display=15)
        plt.title(f"SHAP: what pushes an image toward '{class_names[-1]}'")
        plt.tight_layout()
        plt.savefig(out_png, dpi=150, bbox_inches="tight")
        plt.close("all")
    return imp
