"""Counterfactual degradation sweeps: degrade usable test images step by step and watch
how each approach's verdict changes. Also simple shortcut tests.

AI-generated (Claude, Anthropic); see ATTRIBUTION.md.
"""
import io

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.data import degrade
from src.data.dataset import build_transforms
from src.features.quality import FEATURE_COLS, compute_features

SWEEPS = {
    "blur_sigma": ([0, 1, 2, 3, 4, 6, 8], lambda im, v, os_xy: degrade.blur(im, v)),
    "brightness_factor": ([1.0, 0.7, 0.5, 0.35, 0.25, 0.15, 0.08], lambda im, v, os_xy: degrade.darken(im, v)),
    "glare_radius_frac": ([0, 0.02, 0.04, 0.06, 0.08, 0.12],
                          lambda im, v, os_xy: degrade.add_glare(im, os_xy, v * max(im.shape[:2])) if v else im.copy()),
}


@torch.no_grad()
def vit_proba(model, cfg, pil_list, device):
    tf = build_transforms(cfg["img_size"], train=False)
    x = torch.stack([tf(p) for p in pil_list]).to(device)
    return torch.softmax(model(x)[0].float(), 1).cpu().numpy()


def run_sweeps(images, dets, vit, vit_cfg, yolo_weights, rules, forest, device):
    """images: {filename: RGB uint8 array}; dets: {filename: detection dict}."""
    from ultralytics import YOLO
    from src.detect.yolo import detections_to_row
    yolo = YOLO(str(yolo_weights))
    rows = []
    for sweep, (levels, fn) in SWEEPS.items():
        for lv in levels:
            degr, feats = [], []
            for f, im in images.items():
                d0 = dets.get(f)
                os_xy = degrade.os_center(d0, im.shape[1], im.shape[0])
                new = fn(im, lv, os_xy)
                det = detections_to_row(yolo.predict(new[..., ::-1].copy(), conf=0.15, verbose=False)[0], f)
                feats.append(compute_features(new, det))
                degr.append(Image.fromarray(new))
            X = pd.DataFrame(feats)[FEATURE_COLS]
            pv = vit_proba(vit, vit_cfg, degr, device)
            pf = forest.predict_proba(X)
            pr = rules.predict(X)
            rows.append({"sweep": sweep, "level": lv, "n": len(degr),
                         "vit_p_unusable": pv[:, 2].mean(), "vit_p_not_usable": 1 - pv[:, 0].mean(),
                         "forest_p_unusable": pf[:, 2].mean(), "forest_p_not_usable": 1 - pf[:, 0].mean(),
                         "rules_frac_unusable": (pr == 2).mean(), "rules_frac_not_usable": (pr > 0).mean(),
                         "os_detect_rate": X["os_found"].mean(), "mean_sharpness": X["sharp_lapvar"].mean()})
    return pd.DataFrame(rows)


def plot_sweeps(df, path):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for ax, (sweep, g) in zip(axes, df.groupby("sweep", sort=False)):
        ax.plot(g["level"], g["vit_p_not_usable"], "o-", label="ViT P(not usable)")
        ax.plot(g["level"], g["forest_p_not_usable"], "s-", label="Forest P(not usable)")
        ax.plot(g["level"], g["rules_frac_not_usable"], "^-", label="Rules: share not usable")
        ax.set_title(sweep.replace("_", " "))
        ax.set_xlabel("degradation level")
        ax.set_ylim(-0.02, 1.02)
        if sweep == "brightness_factor":
            ax.invert_xaxis()
    axes[0].set_ylabel("judged not usable")
    axes[0].legend(fontsize=8)
    fig.suptitle("Counterfactual sweeps on usable test images", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def shortcut_tests(vit, cfg, pil_by_file, device):
    """Do predictions flip under changes that should NOT change quality much?"""
    base = vit_proba(vit, cfg, list(pil_by_file.values()), device).argmax(1)
    out = {}

    def jpeg(p, q=35):
        b = io.BytesIO(); p.save(b, "JPEG", quality=q); b.seek(0)
        return Image.open(b).convert("RGB")

    tests = {
        "half_resolution_then_upscaled": lambda p: p.resize((p.width // 2, p.height // 2)).resize(p.size),
        "jpeg_quality_35": jpeg,
        "black_border_8pct": lambda p: _border(p, 0.08),
        "horizontal_flip": lambda p: p.transpose(Image.FLIP_LEFT_RIGHT),
    }
    for name, fn in tests.items():
        pred = vit_proba(vit, cfg, [fn(p) for p in pil_by_file.values()], device).argmax(1)
        out[name] = float((pred != base).mean())
    return pd.DataFrame([{"perturbation": k, "prediction_flip_rate": v} for k, v in out.items()])


def _border(p, frac):
    w, h = p.size
    bw, bh = int(w * frac), int(h * frac)
    canvas = Image.new("RGB", (w, h))
    canvas.paste(p.resize((w - 2 * bw, h - 2 * bh)), (bw, bh))
    return canvas
