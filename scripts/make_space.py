"""Assemble a ready-to-upload Hugging Face Space folder (Gradio SDK, CPU).

Usage: python scripts/make_space.py  -> creates space/ ; upload its contents to a new Space.
AI-generated (Claude, Anthropic); see ATTRIBUTION.md.
"""
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
out = ROOT / "space"
if out.exists():
    shutil.rmtree(out)
out.mkdir()
if not (ROOT / "models" / "vit_best.pt").exists():
    raise SystemExit("models/vit_best.pt is missing: copy it from your Kaggle outputs.zip into the models folder first.")
shutil.copy(ROOT / "app" / "app.py", out / "app.py")
shutil.copytree(ROOT / "src", out / "src", ignore=shutil.ignore_patterns("__pycache__"))
shutil.copytree(ROOT / "models", out / "models")
v = json.load(open(ROOT / "models" / "meta.json", encoding="utf-8")).get("versions", {})
req = ["--extra-index-url https://download.pytorch.org/whl/cpu", f"torch=={v.get('torch', '2.5.1')}", "torchvision",
       f"timm=={v.get('timm', '1.0.11')}", f"scikit-learn=={v.get('scikit-learn', '1.5.2')}",
       f"ultralytics=={v.get('ultralytics', '8.3.40')}", "grad-cam", "opencv-python-headless", "pandas", "joblib",
       "pillow", "numpy"]
(out / "requirements.txt").write_text("\n".join(req) + "\n", encoding="utf-8")
(out / "README.md").write_text("---\ntitle: Cervical Image Quality Check\nemoji: 🔬\ncolorFrom: blue\ncolorTo: pink\n"
                               "sdk: gradio\napp_file: app.py\npython_version: \"3.12\"\npinned: false\n---\n\n"
                               "Course project demo. Research use only; not a medical device.\n", encoding="utf-8")
print(f"Space folder ready: {out}  ({sum(f.stat().st_size for f in out.rglob('*') if f.is_file()) / 1e6:.0f} MB)")