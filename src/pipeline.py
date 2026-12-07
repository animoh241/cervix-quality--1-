"""End-to-end inference: detector -> explicit parameters -> rules, forest and ViT verdicts.

Used by the Gradio app and by the inference-time measurement.
AI-generated (Claude, Anthropic); see ATTRIBUTION.md.
"""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.config import CLASSES, REASONS
from src.data.dataset import build_transforms
from src.features.quality import FEATURE_COLS, compute_features
from src.models.rules import RuleModel
from src.train import load_vit

REASON_TEXT = {"blur": "image is blurry", "dark": "image is too dark", "overexposed": "image is overexposed",
               "glare": "glare over the os area", "mucus": "mucus over the os area", "blood": "blood over the os area",
               "speculum": "speculum or instrument in the way", "frame": "cervix partly out of frame",
               "os_hidden": "os partly or fully hidden", "other": "other issue"}


class QualityPipeline:
    def __init__(self, model_dir="models", device=None):
        from ultralytics import YOLO
        d = Path(model_dir)
        self.device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.yolo = YOLO(str(d / "yolo_best.pt"))
        self.vit, self.vit_cfg = load_vit(d / "vit_best.pt", self.device)
        self.rules = RuleModel.from_json(d / "rules.json")
        self.forest = joblib.load(d / "forest.joblib")
        meta = json.load(open(d / "meta.json")) if (d / "meta.json").exists() else {}
        self.reason_thresh = meta.get("reason_threshold", 0.5)
        self.ensemble = json.load(open(d / "ensemble.json")) if (d / "ensemble.json").exists() else None
        self.tf = build_transforms(self.vit_cfg["img_size"], train=False)

    def detect(self, rgb):
        from src.detect.yolo import detections_to_row
        r = self.yolo.predict(rgb[..., ::-1].copy(), conf=0.15, verbose=False)[0]
        return detections_to_row(r, "upload")

    @torch.no_grad()
    def vit_predict(self, pil):
        x = self.tf(pil).unsqueeze(0).to(self.device)
        logits, rl = self.vit(x)
        p = torch.softmax(logits.float(), 1)[0].cpu().numpy()
        rp = torch.sigmoid(rl.float())[0].cpu().numpy() if rl is not None else np.zeros(len(REASONS))
        return p, rp

    def __call__(self, pil, timings=None):
        t = {}
        rgb = np.asarray(pil.convert("RGB"))
        s = time.perf_counter(); det = self.detect(rgb); t["detector"] = time.perf_counter() - s
        s = time.perf_counter(); f = compute_features(rgb, det); t["features"] = time.perf_counter() - s
        X = pd.DataFrame([f])[FEATURE_COLS]
        s = time.perf_counter(); rule_c = int(self.rules.predict(X)[0]); rule_r = self.rules.predict_reasons(X)[0]
        t["rules"] = time.perf_counter() - s
        s = time.perf_counter(); fp = self.forest.predict_proba(X)[0]; t["forest"] = time.perf_counter() - s
        s = time.perf_counter(); vp, vr = self.vit_predict(pil.convert("RGB")); t["vit"] = time.perf_counter() - s
        if timings is not None:
            timings.append(t)
        vc = int(vp.argmax())
        reasons = [REASONS[i] for i in np.where(vr >= self.reason_thresh)[0]]
        final = None
        if self.ensemble is not None:
            w, bias = self.ensemble["vit_weight"], np.asarray(self.ensemble["bias"])
            pe = w * vp + (1 - w) * fp
            ec = int(np.argmax(np.log(pe + 1e-9) + bias))
            final = {"class": CLASSES[ec], "proba": dict(zip(CLASSES, map(float, pe))),
                     "reasons": reasons if ec > 0 else []}
        return {"detections": det, "features": f, "final": final or {"class": CLASSES[vc], "proba": dict(
                    zip(CLASSES, map(float, vp))), "reasons": reasons if vc > 0 else []},
                "vit": {"class": CLASSES[vc], "proba": dict(zip(CLASSES, map(float, vp))),
                        "reasons": reasons if vc > 0 else []},
                "rules": {"class": CLASSES[rule_c], "reasons": [REASONS[i] for i in np.where(rule_r)[0]]},
                "forest": {"class": CLASSES[int(fp.argmax())], "proba": dict(zip(CLASSES, map(float, fp)))}}
