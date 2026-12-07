"""Training loop for the ViT quality model.

Features: AdamW with a lower backbone learning rate, linear warm-up then cosine decay,
mixed precision on GPU, gradient clipping, class-weighted loss, dropout, weight decay,
and early stopping on validation quadratic weighted kappa. Every epoch is logged.

AI-generated (Claude, Anthropic); see ATTRIBUTION.md.
"""
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.data.dataset import make_loader
from src.evaluate import class_metrics
from src.models.vit import QualityViT

DEFAULT_CFG = dict(name="vit", backbone="vits", img_size=224, lr=3e-5, backbone_lr_mult=0.1, epochs=15,
                   batch=16, dropout=0.2, weight_decay=0.05, reason_head=True, reason_weight=0.5, freeze=False,
                   augment=True, label_smoothing=0.05, patience=4, warmup_epochs=1, seed=42, pretrained=True,
                   input="full", grad_clip=1.0, workers=2)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device_auto():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def predict(model, loader, device):
    """Returns dict with class probabilities, reason probabilities, labels, embeddings and filenames."""
    model.eval()
    P, RP, Y, R, E, F = [], [], [], [], [], []
    for x, y, r, f in loader:
        x = x.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            z = model.embed(x)
            logits = model.cls_head(z)
            rl = model.reason_head(z) if model.reason_head is not None else None
        P.append(torch.softmax(logits.float(), 1).cpu().numpy())
        RP.append(torch.sigmoid(rl.float()).cpu().numpy() if rl is not None else np.zeros((len(y), r.shape[1])))
        Y.append(y.numpy()); R.append(r.numpy()); E.append(z.float().cpu().numpy()); F += list(f)
    return {"proba": np.concatenate(P), "reason_proba": np.concatenate(RP), "y": np.concatenate(Y),
            "R": np.concatenate(R), "emb": np.concatenate(E), "filenames": F}


def train_vit(cfg, train_df, val_df, img_dirs, work_dir, crop_boxes=None, reason_pos_weight=None, log=print):
    cfg = {**DEFAULT_CFG, **cfg}
    seed_everything(cfg["seed"])
    dev = device_auto()
    boxes = crop_boxes if cfg["input"] == "crop" else None
    tl = make_loader(train_df, img_dirs, cfg["img_size"], True, cfg["batch"], boxes, cfg["augment"], cfg["workers"])
    vl = make_loader(val_df, img_dirs, cfg["img_size"], False, cfg["batch"], boxes, False, cfg["workers"])

    model = QualityViT(cfg["backbone"], cfg["img_size"], n_reasons=len(train_df.filter(like="r_").columns),
                       dropout=cfg["dropout"], reason_head=cfg["reason_head"], pretrained=cfg["pretrained"]).to(dev)
    if cfg["freeze"]:
        model.freeze_backbone()

    counts = np.bincount(train_df["y"], minlength=3).astype(np.float32)
    cw = torch.tensor(counts.sum() / (3 * np.maximum(counts, 1)), device=dev)
    ce = nn.CrossEntropyLoss(weight=cw, label_smoothing=cfg["label_smoothing"])
    pw = torch.tensor(reason_pos_weight, dtype=torch.float32, device=dev) if reason_pos_weight is not None else None
    bce = nn.BCEWithLogitsLoss(pos_weight=pw)

    opt = torch.optim.AdamW(model.param_groups(cfg["lr"], cfg["backbone_lr_mult"], cfg["weight_decay"]))
    total = cfg["epochs"] * max(1, len(tl))
    warm = cfg["warmup_epochs"] * max(1, len(tl))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")

    hist, best, best_state, bad = [], (-2, 1e9), None, 0
    ckpt = Path(work_dir) / "ckpt"
    ckpt.mkdir(parents=True, exist_ok=True)
    for ep in range(1, cfg["epochs"] + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, y, r, _ in tl:
            x, y, r = x.to(dev), y.to(dev), r.to(dev)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                logits, rl = model(x)
                loss = ce(logits.float(), y)
                if rl is not None:
                    loss = loss + cfg["reason_weight"] * bce(rl.float(), r)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(y); n += len(y)
        out = predict(model, vl, dev)
        vloss = float(nn.functional.cross_entropy(torch.tensor(np.log(out["proba"] + 1e-8)), torch.tensor(out["y"]),
                                                  weight=cw.cpu()))
        m = class_metrics(out["y"], out["proba"].argmax(1))
        hist.append({"epoch": ep, "train_loss": tot / max(n, 1), "val_loss": vloss, "val_qwk": m["qwk"],
                     "val_macro_f1": m["macro_f1"], "lr": opt.param_groups[0]["lr"], "sec": time.time() - t0})
        log(f"  [{cfg['name']}] ep {ep:2d} train {tot / max(n, 1):.3f}  val loss {vloss:.3f}  "
            f"QWK {m['qwk']:.3f}  F1 {m['macro_f1']:.3f}  ({time.time() - t0:.0f}s)")
        score = (m["qwk"], -vloss)
        if score > (best[0], -best[1]):
            best, bad = (m["qwk"], vloss), 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"]:
                log(f"  [{cfg['name']}] early stop at epoch {ep}")
                break
    model.load_state_dict(best_state)
    path = ckpt / f"{cfg['name']}.pt"
    torch.save({"cfg": cfg, "state_dict": best_state}, path)
    return model, hist, {"val_qwk": best[0], "val_loss": best[1], "epochs_run": len(hist), "ckpt": str(path)}


def load_vit(path, device=None):
    d = torch.load(path, map_location="cpu", weights_only=False)
    cfg = d["cfg"]
    m = QualityViT(cfg["backbone"], cfg["img_size"], n_reasons=d["state_dict"]["reason_head.weight"].shape[0]
                   if "reason_head.weight" in d["state_dict"] else 10,
                   dropout=cfg["dropout"], reason_head=cfg["reason_head"], pretrained=False)
    m.load_state_dict(d["state_dict"])
    return m.to(device or device_auto()).eval(), cfg
