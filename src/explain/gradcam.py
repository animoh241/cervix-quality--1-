"""Grad-CAM heatmaps for the ViT class head. AI-generated (Claude, Anthropic); see ATTRIBUTION.md."""
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from src.data.dataset import build_transforms


class _ClassOnly(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m(x)[0]


def make_cam(model):
    from pytorch_grad_cam import GradCAM
    bb = model.backbone
    n_prefix = getattr(bb, "num_prefix_tokens", 1)

    def reshape(t):
        t = t[:, n_prefix:, :]
        s = int(round(t.shape[1] ** 0.5))
        return t.reshape(t.shape[0], s, s, t.shape[2]).permute(0, 3, 1, 2)

    return GradCAM(model=_ClassOnly(model), target_layers=[bb.blocks[-1].norm1], reshape_transform=reshape)


def heatmap_overlay(cam, model_cfg, pil_img, target_class=None):
    """Returns (overlay uint8 HxWx3 at model resolution, predicted class)."""
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    size = model_cfg["img_size"]
    x = build_transforms(size, train=False)(pil_img).unsqueeze(0)
    dev = next(cam.model.parameters()).device
    x = x.to(dev)
    with torch.no_grad():
        pred = int(cam.model(x).argmax(1).item())
    tgt = [ClassifierOutputTarget(pred if target_class is None else target_class)]
    g = cam(input_tensor=x, targets=tgt)[0]
    rgb = np.asarray(pil_img.convert("RGB").resize((size, size))).astype(np.float32) / 255
    return show_cam_on_image(rgb, g, use_rgb=True), pred
