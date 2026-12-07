"""Explicit, guideline-style image quality parameters.

Each parameter is something a person could write into an acquisition guideline
(sharpness, exposure, glare, color, framing, os visibility). Detector outputs supply
where the cervix and os are, so parameters are measured where they matter.

AI-generated (Claude, Anthropic); see ATTRIBUTION.md.
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

FEATURE_COLS = [
    "sharp_lapvar", "sharp_tenengrad", "brightness", "frac_dark", "frac_saturated", "glare_frac",
    "red_green_ratio", "lab_a", "lab_b", "cervix_found", "cervix_conf", "cervix_area_frac",
    "cervix_touches_edge", "os_found", "os_conf", "os_touches_edge", "os_glare_frac", "os_dark_red_frac",
    "columnar_found", "columnar_area_frac",
]


def _box_px(det, name, w, h):
    if det is None or det.get(f"{name}_found", 0) != 1:
        return None
    x1, y1 = int(det[f"{name}_x1"] * w), int(det[f"{name}_y1"] * h)
    x2, y2 = int(det[f"{name}_x2"] * w), int(det[f"{name}_y2"] * h)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return x1, y1, x2, y2


def _touches_edge(det, name, margin=0.01):
    if det is None or det.get(f"{name}_found", 0) != 1:
        return 0
    return int(det[f"{name}_x1"] <= margin or det[f"{name}_y1"] <= margin or
               det[f"{name}_x2"] >= 1 - margin or det[f"{name}_y2"] >= 1 - margin)


def glare_mask(hsv):
    """Specular highlights: very bright and nearly colorless."""
    return (hsv[..., 2] > 230) & (hsv[..., 1] < 40)


def compute_features(img_rgb, det=None):
    """img_rgb: HxWx3 uint8. det: dict of detector outputs for this image (or None)."""
    h, w = img_rgb.shape[:2]
    cbox = _box_px(det, "cervix", w, h)
    roi = img_rgb[cbox[1]:cbox[3], cbox[0]:cbox[2]] if cbox else img_rgb
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, (512, int(512 * gray.shape[0] / max(gray.shape[1], 1)))) if gray.shape[1] > 0 else gray
    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(roi, cv2.COLOR_RGB2LAB).astype(np.float32)
    gx, gy = cv2.Sobel(gray, cv2.CV_64F, 1, 0), cv2.Sobel(gray, cv2.CV_64F, 0, 1)
    v = hsv[..., 2]
    r, g = roi[..., 0].astype(np.float32), roi[..., 1].astype(np.float32)
    f = {
        "sharp_lapvar": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "sharp_tenengrad": float(np.mean(gx ** 2 + gy ** 2)),
        "brightness": float(v.mean()),
        "frac_dark": float((v < 35).mean()),
        "frac_saturated": float((v > 250).mean()),
        "glare_frac": float(glare_mask(hsv).mean()),
        "red_green_ratio": float(r.mean() / (g.mean() + 1)),
        "lab_a": float(lab[..., 1].mean() - 128),
        "lab_b": float(lab[..., 2].mean() - 128),
    }
    for n in ("cervix", "os", "columnar"):
        f[f"{n}_found"] = int(det.get(f"{n}_found", 0)) if det is not None else 0
        f[f"{n}_conf"] = float(det.get(f"{n}_conf", 0.0)) if det is not None else 0.0
    f["cervix_area_frac"] = ((det["cervix_x2"] - det["cervix_x1"]) * (det["cervix_y2"] - det["cervix_y1"])
                             if f["cervix_found"] else 0.0)
    f["cervix_touches_edge"] = _touches_edge(det, "cervix")
    f["os_touches_edge"] = _touches_edge(det, "os")
    obox = _box_px(det, "os", w, h)
    if obox:
        ox1, oy1, ox2, oy2 = obox
        # expand the os box 50% so the surrounding tissue is included
        ew, eh = (ox2 - ox1) // 2, (oy2 - oy1) // 2
        sub = img_rgb[max(0, oy1 - eh):min(h, oy2 + eh), max(0, ox1 - ew):min(w, ox2 + ew)]
        shsv = cv2.cvtColor(sub, cv2.COLOR_RGB2HSV)
        f["os_glare_frac"] = float(glare_mask(shsv).mean())
        # dark red: blood or deep shadow over the os
        f["os_dark_red_frac"] = float(((shsv[..., 2] < 90) & ((shsv[..., 0] < 10) | (shsv[..., 0] > 170))).mean())
    else:
        f["os_glare_frac"], f["os_dark_red_frac"] = 0.0, 0.0
    f["columnar_area_frac"] = ((det["columnar_x2"] - det["columnar_x1"]) * (det["columnar_y2"] - det["columnar_y1"])
                               if f["columnar_found"] else 0.0)
    return f


def feature_table(filenames, img_dirs, det_df=None):
    det = det_df.set_index("filename") if det_df is not None else None
    dirs = [Path(d) for d in (img_dirs if isinstance(img_dirs, (list, tuple)) else [img_dirs])]
    rows = []
    for fn in filenames:
        p = next((d / fn for d in dirs if (d / fn).exists()), None)
        img = np.array(Image.open(p).convert("RGB"))
        d = det.loc[fn].to_dict() if det is not None and fn in det.index else None
        rows.append({"filename": fn, **compute_features(img, d)})
    return pd.DataFrame(rows)
