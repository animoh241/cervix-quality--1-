"""PyTorch dataset with label-preserving augmentation.

Blur, darkening and strong color changes would change the true quality label, so the
training augmentation is limited to geometric changes and very mild photometric jitter.

AI-generated (Claude, Anthropic); see ATTRIBUTION.md.
"""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from src.config import REASONS

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def build_transforms(img_size, train, augment=True):
    if train and augment:
        return T.Compose([
            T.RandomResizedCrop(img_size, scale=(0.80, 1.0), ratio=(0.9, 1.1)),   # small crops keep the os in view
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(p=0.2),
            T.RandomRotation(10),
            T.ColorJitter(brightness=0.05, contrast=0.05, saturation=0.05),        # very mild on purpose
            T.ToTensor(), T.Normalize(MEAN, STD)])
    return T.Compose([T.Resize((img_size, img_size)), T.ToTensor(), T.Normalize(MEAN, STD)])


class QualityDataset(Dataset):
    """Returns (image, class index, reason multi-hot, filename).

    crop_boxes: optional {filename: (x1, y1, x2, y2) normalized} to crop to the cervix first.
    img_dirs: list of folders to search (real images, synthetic images).
    """

    def __init__(self, df, img_dirs, transform, crop_boxes=None):
        self.df = df.reset_index(drop=True)
        self.img_dirs = [Path(d) for d in (img_dirs if isinstance(img_dirs, (list, tuple)) else [img_dirs])]
        self.tf = transform
        self.crop = crop_boxes or {}
        self.reason_cols = [f"r_{r}" for r in REASONS]

    def __len__(self):
        return len(self.df)

    def _path(self, f):
        for d in self.img_dirs:
            if (d / f).exists():
                return d / f
        raise FileNotFoundError(f)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(self._path(row["filename"])).convert("RGB")
        box = self.crop.get(row["filename"])
        if box is not None:
            w, h = img.size
            x1, y1, x2, y2 = box
            pad = 0.1
            bw, bh = x2 - x1, y2 - y1
            img = img.crop((max(0, (x1 - pad * bw) * w), max(0, (y1 - pad * bh) * h),
                            min(w, (x2 + pad * bw) * w), min(h, (y2 + pad * bh) * h)))
        x = self.tf(img)
        reasons = torch.tensor(row[self.reason_cols].values.astype(np.float32))
        return x, int(row["y"]), reasons, row["filename"]


def make_loader(df, img_dirs, img_size, train, batch_size=16, crop_boxes=None, augment=True, workers=2):
    ds = QualityDataset(df, img_dirs, build_transforms(img_size, train, augment), crop_boxes)
    return DataLoader(ds, batch_size=batch_size, shuffle=train, num_workers=workers,
                      pin_memory=torch.cuda.is_available(), drop_last=False)
