"""Create a small synthetic 'cervix' dataset with labels and boxes, for smoke-testing only.
AI-generated (Claude, Anthropic)."""
import random, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd

out = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/fake")
(out / "to_label").mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0); random.seed(0)
L, B = [], []
for i in range(90):
    W, H = 640, 480
    img = np.full((H, W, 3), (40, 30, 30), np.uint8)
    cx, cy, rx, ry = W // 2 + rng.integers(-60, 60), H // 2 + rng.integers(-40, 40), 170, 130
    cv2.ellipse(img, (int(cx), int(cy)), (rx, ry), 0, 0, 360, (225, 150, 150), -1)
    cv2.ellipse(img, (int(cx), int(cy)), (60, 45), 0, 0, 360, (170, 40, 50), -1)          # columnar
    cv2.ellipse(img, (int(cx), int(cy)), (14, 8), 0, 0, 360, (60, 10, 20), -1)            # os
    img = (img + rng.normal(0, 8, img.shape)).clip(0, 255).astype(np.uint8)
    k = i % 3
    label, reasons = ["usable", "limited", "unusable"][k], ""
    if k == 1:
        cv2.circle(img, (int(cx + 5), int(cy)), 22, (255, 255, 255), -1); reasons = "glare|os_hidden"
    if k == 2:
        img = cv2.GaussianBlur(img, (0, 0), 7); reasons = "blur"
    name = f"{'trn' if i % 2 else 'add'}_Type_{k+1}_{i}.jpg"
    cv2.imwrite(str(out / "to_label" / name), img[..., ::-1])
    L.append([name, label, reasons, W, H])
    if k < 2 or i % 6 == 2:
        for c, (bx, by, bw, bh) in enumerate([(cx, cy, 2 * rx, 2 * ry), (cx, cy, 28, 16), (cx, cy, 120, 90)]):
            B.append([name, c, ["cervix", "os", "columnar"][c], bx / W, by / H, bw / W, bh / H, W, H])
pd.DataFrame(L, columns=["filename", "label", "reasons", "img_w", "img_h"]).to_csv(out / "labels.csv", index=False)
pd.DataFrame(B, columns=["filename", "box_class", "box_name", "x_center", "y_center", "width", "height", "img_w",
                         "img_h"]).to_csv(out / "boxes.csv", index=False)
lab = pd.read_csv(out / "labels.csv").sample(30, random_state=1)
lab.loc[lab.index[:4], "label"] = "limited"
lab[["filename", "label", "reasons"]].to_csv(out / "relabel.csv", index=False)
print("fake data in", out)
