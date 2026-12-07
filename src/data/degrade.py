"""Synthetic quality degradations with rule-based labels.

Used two ways: (1) as extra training data made from usable training images, and
(2) as controlled counterfactual sweeps (Phase 5) to see how each model reacts.
Only label-changing degradations live here; safe augmentations are in dataset.py.

AI-generated (Claude, Anthropic); see ATTRIBUTION.md.
"""
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from src.config import CLASS_TO_IDX, REASONS


def blur(img, sigma):
    if sigma <= 0:
        return img.copy()
    return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma)


def darken(img, factor):
    return np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def overexpose(img, gain):
    return np.clip(img.astype(np.float32) * gain + 30, 0, 255).astype(np.uint8)


def add_glare(img, center_xy, radius):
    """Paint a soft white specular spot (radius in pixels) at center_xy."""
    out = img.astype(np.float32)
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.sqrt((xx - center_xy[0]) ** 2 + (yy - center_xy[1]) ** 2)
    alpha = np.clip(1.2 - d / max(radius, 1), 0, 1)[..., None]
    out = out * (1 - alpha) + 255 * alpha
    return out.astype(np.uint8)


def shift_crop(img, os_xy, keep_frac=0.55):
    """Crop so the os lands at the image edge (simulates bad framing), then resize back."""
    h, w = img.shape[:2]
    cw, ch = int(w * keep_frac), int(h * keep_frac)
    x0 = int(np.clip(os_xy[0] - 0.05 * cw, 0, w - cw))
    y0 = int(np.clip(os_xy[1] - ch / 2, 0, h - ch))
    return cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (w, h), interpolation=cv2.INTER_LINEAR)


def os_center(row, w, h):
    """Os center in pixels from a detection/box row, falling back to image center."""
    if row is not None and row.get("os_found", 0) == 1:
        return ((row["os_x1"] + row["os_x2"]) / 2 * w, (row["os_y1"] + row["os_y2"]) / 2 * h)
    return (w / 2, h / 2)


# (name, function(img, row) -> img, label, reasons)
RECIPES = [
    ("blur_severe", lambda im, r: blur(im, random.uniform(5, 8)), "unusable", ["blur"]),
    ("blur_mild", lambda im, r: blur(im, random.uniform(1.8, 2.8)), "limited", ["blur"]),
    ("dark_severe", lambda im, r: darken(im, random.uniform(0.12, 0.22)), "unusable", ["dark"]),
    ("overexposed", lambda im, r: overexpose(im, random.uniform(2.2, 3.0)), "unusable", ["overexposed"]),
    ("glare_on_os", lambda im, r: add_glare(im, os_center(r, im.shape[1], im.shape[0]),
                                            0.06 * max(im.shape[:2])), "limited", ["glare", "os_hidden"]),
    ("os_at_edge", lambda im, r: shift_crop(im, os_center(r, im.shape[1], im.shape[0])), "limited",
     ["frame", "os_hidden"]),
]


def make_synthetic(train_df, img_dir, det_df, out_dir, n_per_recipe=25, seed=0):
    """Create degraded copies of usable TRAIN images. Returns a labels DataFrame like load_labels()."""
    random.seed(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    usable = train_df[train_df["label"] == "usable"]["filename"].tolist()
    det = det_df.set_index("filename") if det_df is not None else None
    rows = []
    for name, fn, label, reasons in RECIPES:
        for f in random.sample(usable, min(n_per_recipe, len(usable))):
            img = np.array(Image.open(Path(img_dir) / f).convert("RGB"))
            r = det.loc[f].to_dict() if det is not None and f in det.index else None
            new = fn(img, r)
            nf = f"syn_{name}_{Path(f).stem}.jpg"
            Image.fromarray(new).save(out_dir / nf, quality=92)
            row = {"filename": nf, "label": label, "reasons": "|".join(reasons), "y": CLASS_TO_IDX[label],
                   "split": "train", "synthetic": 1, "recipe": name, "parent": f}
            for rr in REASONS:
                row[f"r_{rr}"] = int(rr in reasons)
            rows.append(row)
    return pd.DataFrame(rows)
