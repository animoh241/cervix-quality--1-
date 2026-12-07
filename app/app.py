"""Gradio demo: colposcopy image quality check with reasons and localization.

Research demo only, not a medical device. AI-generated (Claude, Anthropic); see ATTRIBUTION.md.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE if (HERE / "src").exists() else HERE.parent
sys.path.insert(0, str(ROOT))

import json  # noqa: E402

import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from src.explain.gradcam import heatmap_overlay, make_cam  # noqa: E402
from src.pipeline import REASON_TEXT, QualityPipeline  # noqa: E402

PIPE = QualityPipeline(ROOT / "models", device="cpu")
_col = ROOT / "models" / "columnar.json"
COLUMNAR = json.load(open(_col)) if _col.exists() else {"presence_threshold": 0.25, "extent_cutpoints": [0.15, 0.40]}


def columnar_readout(det, quality):
    """Presence and approximate visible extent of columnar epithelium from the detector boxes."""
    conf = det.get("columnar_conf", 0.0) if det.get("columnar_found") == 1 else 0.0
    present = conf >= COLUMNAR["presence_threshold"]
    lines = ["", "### Columnar epithelium (experimental)"]
    if not present:
        lines.append(f"**Not detected** (detector confidence {conf:.0%}).")
    else:
        area = lambda n: max(0.0, det[f"{n}_x2"] - det[f"{n}_x1"]) * max(0.0, det[f"{n}_y2"] - det[f"{n}_y1"])
        ratio = min(1.0, area("columnar") / area("cervix")) if det.get("cervix_found") == 1 and area("cervix") > 0 else None
        c1, c2 = COLUMNAR["extent_cutpoints"]
        level = None if ratio is None else ("small" if ratio < c1 else "moderate" if ratio < c2 else "extensive")
        lines.append(f"**Present** (detector confidence {conf:.0%}), shown as the green box.")
        if level:
            lines.append(f"Visible extent: **{level}**, about {ratio:.0%} of the cervix area (approximate, box-based).")
    if quality == "unusable":
        lines.append("_Image quality is unusable, so this estimate is unreliable._")
    lines.append("_Experimental: box-based detector, correct on about 62% of test images for presence; "
                 "extent within one level about 75% of the time. Not for clinical decisions._")
    return lines, present
CAM = make_cam(PIPE.vit)
COLORS = {"cervix": (79, 140, 255), "os": (255, 79, 216), "columnar": (56, 224, 123)}
VERDICT = {"usable": "Usable: ready for assessment",
           "limited": "Limited: partial assessment possible",
           "unusable": "Unusable: please retake"}


def draw_boxes(pil, det, show_columnar):
    im = pil.convert("RGB").copy()
    d = ImageDraw.Draw(im)
    w, h = im.size
    lw = max(2, w // 250)
    for n, c in COLORS.items():
        if det.get(f"{n}_found") != 1 or (n == "columnar" and not show_columnar):
            continue
        box = [det[f"{n}_x1"] * w, det[f"{n}_y1"] * h, det[f"{n}_x2"] * w, det[f"{n}_y2"] * h]
        d.rectangle(box, outline=c, width=lw)
        d.text((box[0] + 4, box[1] + 4), f"{n} {det[f'{n}_conf']:.2f}", fill=c)
    return im


def analyze(img):
    if img is None:
        return None, None, "Upload a cervix photo to begin.", None
    pil = Image.fromarray(img) if isinstance(img, np.ndarray) else img
    out = PIPE(pil)
    v = out["final"]
    cls = v["class"]
    lines = [f"## {VERDICT[cls]}", f"Confidence: **{v['proba'][cls]:.0%}**"]
    if v["reasons"]:
        lines.append("Why: " + "; ".join(REASON_TEXT[r] for r in v["reasons"]) + ".")
    if max(v["proba"].values()) < 0.6:
        lines.append("_Low confidence: consider expert review._")
    lines += ["", "| Approach | Verdict |", "|---|---|",
              f"| Learned model (fine-tuned ViT) | {out['vit']['class']} |",
              f"| Explicit rules | {out['rules']['class']}"
              + (f" ({', '.join(out['rules']['reasons'])})" if out['rules']['reasons'] else "") + " |",
              f"| Random forest on explicit parameters | {out['forest']['class']} |",
              ""]
    col_lines, col_present = columnar_readout(out["detections"], cls)
    lines += col_lines + ["", "_Research demo for a course project. Not for clinical use._"]
    if PIPE.ensemble:
        lines.insert(lines.index("|---|---|") + 1, f"| **Final: ensemble (ViT + forest)** | **{cls}** |")
    boxed = draw_boxes(pil, out["detections"], show_columnar=col_present)
    cam, _ = heatmap_overlay(CAM, PIPE.vit_cfg, pil)
    f = out["features"]
    params = [[k, round(f[k], 4)] for k in ("sharp_lapvar", "brightness", "glare_frac", "frac_dark", "frac_saturated",
                                            "os_found", "os_conf", "os_touches_edge", "os_glare_frac",
                                            "cervix_area_frac")]
    return boxed, cam, "\n".join(lines), params


with gr.Blocks(title="Cervical image quality check") as demo:
    gr.Markdown("# Cervical image quality check\nUpload a colposcopy photo. The tool says whether it is usable, "
                "limited (os partly hidden) or unusable, explains why, locates the cervix and os, and reports whether "
                "columnar epithelium is visible and roughly how much.")
    with gr.Row():
        inp = gr.Image(label="Colposcopy photo", type="numpy")
        boxed = gr.Image(label="Detected cervix, os and columnar epithelium")
    verdict = gr.Markdown()
    with gr.Row():
        cam = gr.Image(label="Where the learned model looked (Grad-CAM)")
        params = gr.Dataframe(headers=["explicit parameter", "value"], label="Measured parameters")
    gr.Button("Check quality", variant="primary").click(analyze, inp, [boxed, cam, verdict, params])
    inp.upload(analyze, inp, [boxed, cam, verdict, params])

if __name__ == "__main__":
    # python app/app.py           -> local only (http://127.0.0.1:7860)
    # python app/app.py --share   -> also a temporary public https://*.gradio.live link (72 hours)
    demo.launch(share="--share" in sys.argv)
