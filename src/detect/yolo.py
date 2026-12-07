"""Fine-tune a YOLO detector for cervix, os and columnar epithelium; run it on every image.

AI-generated (Claude, Anthropic); see ATTRIBUTION.md.
"""
import os
import shutil
from pathlib import Path

import pandas as pd

from src.config import BOX_NAMES


def build_yolo_dataset(boxes_df, split_df, img_dir, out_dir):
    """Write images/ and labels/ folders plus data.yaml in YOLO format, using the quality split."""
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    boxed = boxes_df.merge(split_df[["filename", "split"]], on="filename", how="inner")
    counts = {}
    for split, g in boxed.groupby("split"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
        for f, gb in g.groupby("filename"):
            src = Path(img_dir) / f
            dst = out_dir / "images" / split / f
            try:
                os.symlink(src.resolve(), dst)
            except OSError:
                shutil.copy(src, dst)
            lines = [f"{int(r.box_class)} {r.x_center:.6f} {r.y_center:.6f} {r.width:.6f} {r.height:.6f}"
                     for r in gb.itertuples()]
            (out_dir / "labels" / split / (Path(f).stem + ".txt")).write_text("\n".join(lines) + "\n")
        counts[split] = g["filename"].nunique()
    for s in ("train", "val", "test"):
        (out_dir / "images" / s).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / s).mkdir(parents=True, exist_ok=True)
    yaml = (f"path: {out_dir.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
            f"names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(BOX_NAMES)))
    (out_dir / "data.yaml").write_text(yaml)
    return out_dir / "data.yaml", counts


def train_yolo(data_yaml, out_dir, weights="yolo11n.pt", epochs=60, imgsz=640, batch=16, device=None, seed=42):
    from ultralytics import YOLO
    model = YOLO(weights)
    model.train(data=str(data_yaml), epochs=epochs, imgsz=imgsz, batch=batch, project=str(out_dir), name="yolo",
                exist_ok=True, seed=seed, patience=20, plots=True, verbose=False,
                device=device if device is not None else (0 if _cuda() else "cpu"))
    best = Path(out_dir) / "yolo" / "weights" / "best.pt"
    return best


def evaluate_yolo(weights, data_yaml, split="test"):
    """mAP per class on the held-out split. Returns a DataFrame."""
    from ultralytics import YOLO
    m = YOLO(str(weights))
    res = m.val(data=str(data_yaml), split=split, verbose=False, plots=False)
    rows = []
    for i, n in enumerate(BOX_NAMES):
        try:
            p, r, ap50, ap = res.box.class_result(list(res.box.ap_class_index).index(i))
        except (ValueError, IndexError):
            p = r = ap50 = ap = float("nan")
        rows.append({"class": n, "precision": p, "recall": r, "mAP50": ap50, "mAP50-95": ap})
    rows.append({"class": "all", "precision": res.box.mp, "recall": res.box.mr, "mAP50": res.box.map50,
                 "mAP50-95": res.box.map})
    return pd.DataFrame(rows)


def detections_to_row(result, filename):
    """Keep the most confident box per class, normalized xyxy."""
    row = {"filename": filename}
    boxes = result.boxes
    for i, n in enumerate(BOX_NAMES):
        row.update({f"{n}_found": 0, f"{n}_conf": 0.0, f"{n}_x1": 0.0, f"{n}_y1": 0.0, f"{n}_x2": 0.0,
                    f"{n}_y2": 0.0})
        if boxes is None or len(boxes) == 0:
            continue
        cls = boxes.cls.cpu().numpy().astype(int)
        conf = boxes.conf.cpu().numpy()
        xyxyn = boxes.xyxyn.cpu().numpy()
        sel = [k for k in range(len(cls)) if cls[k] == i]
        if sel:
            k = max(sel, key=lambda j: conf[j])
            row.update({f"{n}_found": 1, f"{n}_conf": float(conf[k]), f"{n}_x1": float(xyxyn[k, 0]),
                        f"{n}_y1": float(xyxyn[k, 1]), f"{n}_x2": float(xyxyn[k, 2]), f"{n}_y2": float(xyxyn[k, 3])})
    return row


def predict_all(weights, img_paths, conf=0.15, imgsz=640, batch=32):
    from ultralytics import YOLO
    m = YOLO(str(weights))
    rows = []
    paths = [str(p) for p in img_paths]
    for s in range(0, len(paths), batch):
        chunk = paths[s:s + batch]
        for p, r in zip(chunk, m.predict(chunk, conf=conf, imgsz=imgsz, verbose=False)):
            rows.append(detections_to_row(r, Path(p).name))
    return pd.DataFrame(rows)


def _cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False
