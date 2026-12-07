"""Build the image set to label from the Intel & MobileODT Kaggle data.

AI-generated (Claude, Anthropic); reviewed and run by the project author. See ATTRIBUTION.md.

Steps:
  1. Find the competition data (already-extracted folders or the original .7z archives).
  2. Randomly sample images from the main train set and the noisier "additional" sets,
     so all three quality classes are well represented.
  3. Extract only the sampled files, drop unreadable files, resize to max side 1024 px.
  4. Remove near-duplicates with perceptual hashing.
  5. Write to_label/ (images), manifest.csv (provenance) and to_label.zip.

Usage (Kaggle notebook):  python prepare_labeling_set.py --n-train 330 --n-additional 330
"""
import argparse
import random
import shutil
import subprocess
import zipfile
from pathlib import Path

import pandas as pd
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = False
IMG_EXT = {".jpg", ".jpeg", ".png"}


def find_input_root(candidates):
    for c in candidates:
        p = Path(c)
        if p.exists() and any(p.rglob("*")):
            return p
    raise FileNotFoundError(
        "Competition data not found. In Kaggle: 'Add Input' -> Competitions -> "
        "intel-mobileodt-cervical-cancer-screening.")


def list_extracted(root):
    """Return {source: [paths]} for already-extracted images."""
    out = {"train": [], "additional": []}
    for p in root.rglob("*"):
        if p.suffix.lower() in IMG_EXT and "test" not in p.parts:
            src = "additional" if any("additional" in part for part in p.parts) else "train"
            out[src].append(p)
    return out


def list_archive(archive):
    import py7zr
    with py7zr.SevenZipFile(archive, "r") as z:
        return [n for n in z.getnames() if Path(n).suffix.lower() in IMG_EXT]


def extract_from_archive(archive, names, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    exe = shutil.which("7z") or shutil.which("7za")
    if exe:
        listfile = out_dir / "_targets.txt"
        listfile.write_text("\n".join(names))
        subprocess.run([exe, "x", str(archive), f"-o{out_dir}", f"@{listfile}", "-y", "-bso0", "-bsp0"],
                       check=False)
        listfile.unlink()
    else:
        import py7zr
        with py7zr.SevenZipFile(archive, "r") as z:
            z.extract(path=out_dir, targets=names)
    return [out_dir / n for n in names]


def tz_type(path):
    for part in Path(path).parts:
        if part.startswith("Type_"):
            return part
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", nargs="*", default=["/kaggle/input/intel-mobileodt-cervical-cancer-screening",
                                                   "/kaggle/input"])
    ap.add_argument("--out", default="/kaggle/working")
    ap.add_argument("--n-train", type=int, default=330)
    ap.add_argument("--n-additional", type=int, default=330)
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    root = find_input_root(args.input)
    out = Path(args.out)
    raw_dir, lab_dir = out / "raw_extract", out / "to_label"
    lab_dir.mkdir(parents=True, exist_ok=True)

    selected = []  # (source, path_on_disk)
    extracted = list_extracted(root)
    if extracted["train"]:
        print(f"Found extracted images: {len(extracted['train'])} train, {len(extracted['additional'])} additional")
        for src, n in (("train", args.n_train), ("additional", args.n_additional)):
            pool = extracted[src]
            selected += [(src, p) for p in random.sample(pool, min(n, len(pool)))]
    else:
        archives = sorted(p for p in root.rglob("*.7z") if "test" not in p.name)
        if not archives:
            raise FileNotFoundError(f"No images or .7z archives under {root}")
        print("Archives:", [a.name for a in archives])
        train_arcs = [a for a in archives if "additional" not in a.name]
        add_arcs = [a for a in archives if "additional" in a.name]
        for src, arcs, n in (("train", train_arcs, args.n_train), ("additional", add_arcs, args.n_additional)):
            per = max(1, n // max(1, len(arcs)))
            for a in arcs:
                names = list_archive(a)
                pick = random.sample(names, min(per, len(names)))
                print(f"  extracting {len(pick)} of {len(names)} from {a.name} ...")
                paths = extract_from_archive(a, pick, raw_dir / a.stem)
                selected += [(src, p) for p in paths]

    import imagehash
    rows, hashes = [], []
    n_bad = n_dup = 0
    for i, (src, p) in enumerate(selected):
        try:
            with Image.open(p) as im:
                im.load()
                im = im.convert("RGB")
        except Exception:
            n_bad += 1
            continue
        h = imagehash.phash(im)
        if any(h - prev <= 4 for prev in hashes):
            n_dup += 1
            continue
        hashes.append(h)
        w, hgt = im.size
        s = args.max_side / max(w, hgt)
        if s < 1:
            im = im.resize((round(w * s), round(hgt * s)), Image.LANCZOS)
        name = f"{'trn' if src == 'train' else 'add'}_{tz_type(p) or 'TypeNA'}_{Path(p).stem}.jpg"
        im.save(lab_dir / name, quality=92)
        rows.append({"filename": name, "source": src, "tz_type": tz_type(p), "orig_path": str(p),
                     "orig_w": w, "orig_h": hgt, "phash": str(h)})
        if (i + 1) % 50 == 0:
            print(f"  processed {i + 1}/{len(selected)}")

    df = pd.DataFrame(rows)
    df.to_csv(out / "manifest.csv", index=False)
    with zipfile.ZipFile(out / "to_label.zip", "w", zipfile.ZIP_STORED) as z:
        for f in sorted(lab_dir.glob("*.jpg")):
            z.write(f, arcname=f"to_label/{f.name}")
        z.write(out / "manifest.csv", arcname="to_label/manifest.csv")
    shutil.rmtree(raw_dir, ignore_errors=True)
    print(f"\nDone. {len(df)} images ready ({n_bad} unreadable dropped, {n_dup} near-duplicates dropped).")
    print(df.groupby(['source', 'tz_type']).size())
    print(f"Download: {out / 'to_label.zip'}")


if __name__ == "__main__":
    main()
