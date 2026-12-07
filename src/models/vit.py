"""Arm C: pretrained DINOv2 vision transformer with a class head and a reason head.

AI-generated (Claude, Anthropic); see ATTRIBUTION.md.
"""
import timm
import torch
import torch.nn as nn

BACKBONES = {"vits": "vit_small_patch14_dinov2.lvd142m", "vitb": "vit_base_patch14_dinov2.lvd142m"}


class QualityViT(nn.Module):
    def __init__(self, backbone="vits", img_size=224, n_classes=3, n_reasons=10, dropout=0.2,
                 reason_head=True, pretrained=True):
        super().__init__()
        name = BACKBONES.get(backbone, backbone)
        self.backbone = timm.create_model(name, pretrained=pretrained, num_classes=0, img_size=img_size)
        d = self.backbone.num_features
        self.drop = nn.Dropout(dropout)
        self.cls_head = nn.Linear(d, n_classes)
        self.reason_head = nn.Linear(d, n_reasons) if reason_head else None

    def embed(self, x):
        return self.backbone(x)                     # pooled CLS embedding

    def forward(self, x):
        z = self.drop(self.embed(x))
        return self.cls_head(z), (self.reason_head(z) if self.reason_head is not None else None)

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False

    def param_groups(self, lr, backbone_lr_mult=0.1, weight_decay=0.05):
        bb = [p for p in self.backbone.parameters() if p.requires_grad]
        heads = [p for n, p in self.named_parameters() if not n.startswith("backbone.") and p.requires_grad]
        groups = [{"params": heads, "lr": lr, "weight_decay": weight_decay}]
        if bb:
            groups.append({"params": bb, "lr": lr * backbone_lr_mult, "weight_decay": weight_decay})
        return groups
