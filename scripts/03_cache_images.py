"""Resize every manifest image once to 224x224 (bilinear, same as torchvision Resize) and store as PNG.

Training then reads small files instead of decoding 4288x2848 originals every epoch.
Usage: python scripts/03_cache_images.py [--size 224] [--workers 12]
"""
import argparse
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.fedruler.data import cache_path  # noqa: E402


def work(args):
    src, dst, size = args
    if os.path.exists(dst):
        return "skip"
    try:
        im = Image.open(src).convert("RGB").resize((size, size), Image.BILINEAR)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        im.save(dst + ".tmp.png")
        os.replace(dst + ".tmp.png", dst)
        return "ok"
    except Exception as e:  # report and continue
        return f"error {src}: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--manifest", default=str(ROOT / "outputs/dataset_audit/manifest.csv"))
    a = ap.parse_args()
    cache_dir = ROOT / f"cache/img{a.size}"
    df = pd.read_csv(a.manifest)
    df = df[df["ok"] == True]  # noqa: E712
    jobs = [(r.image_path, str(cache_path(cache_dir, r.dataset, r.split, r.image_path)), a.size) for r in df.itertuples()]
    done = {"ok": 0, "skip": 0}
    errors = []
    with Pool(a.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(work, jobs, chunksize=16), 1):
            if res in done:
                done[res] += 1
            else:
                errors.append(res)
            if i % 2000 == 0:
                print(f"{i}/{len(jobs)}", flush=True)
    print(f"done: {done}, errors: {len(errors)}")
    for e in errors[:20]:
        print(e)
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
