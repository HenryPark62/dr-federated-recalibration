"""Grade fundus images with a trained checkpoint (any method in results/<method>/fold_k/best.pth).

Ordinal models (fedruler, ordinal_shared) output a 1-D severity score; the grade is the number of cutpoints
the score exceeds. CE models (fedavg, fedprox, ...) output 5 logits.

Cutpoints / priors used, in order of preference:
  --calib labels.csv   a few labelled images from the same site (about 50) -> grade prior (+0.5 per grade)
                       ordinal: cutpoints at the score quantiles of ALL input images
                       CE:      expected grade sum_j j*p_j as the score, same quantile cutpoints (default),
                                or --ce-mode shift: label-shift correction probs * prior / train_prior
  --prior p0 .. p4     the same, with a known grade prior instead of labelled images
  (none)               cutpoints carried over from training (theta_mean) / plain argmax

Examples:
  python scripts/09_inference.py --ckpt results/fedruler/fold_1/best.pth --images path/to/new_site --out preds.csv
  python scripts/09_inference.py --ckpt results/fedruler/fold_1/best.pth --images path/to/new_site \
      --calib path/to/50_labelled.csv --labels path/to/all_labels.csv --out preds.csv

Label CSVs need an image column (image / image_name / Image name / id_code) and a grade column
(grade / label / diagnosis / Retinopathy grade). Entries given as paths are matched by full path, bare names by
file name without extension (use paths when two folders share file names, e.g. IDRiD train/test).
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.fedruler.data import MEAN, STD  # noqa: E402
from src.fedruler.metrics import grade_metrics, predict_with_cutpoints, quantile_cutpoints  # noqa: E402
from src.fedruler.model import Net, class_probs  # noqa: E402
from src.fedruler.posthoc import labelled_prior  # noqa: E402

EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
IMAGE_COLS = ["image", "image_name", "Image name", "id_code", "path"]
GRADE_COLS = ["grade", "label", "diagnosis", "Retinopathy grade", "patient_DR_Level"]


def full_key(p):
    return os.path.normcase(os.path.abspath(str(p)))


def stem_key(p):
    return Path(str(p)).stem.lower()


def key(p):
    """Label-CSV entries that are paths match by full path; bare names match by file name without extension."""
    s = str(p)
    return full_key(s) if ("/" in s or "\\" in s) else stem_key(s)


def list_images(src):
    p = Path(src)
    if p.is_dir():
        return sorted(str(f) for f in p.rglob("*") if f.suffix.lower() in EXTS)
    if p.suffix.lower() == ".csv":
        df = pd.read_csv(p)
        col = next(c for c in IMAGE_COLS if c in df.columns)
        return [str(x) for x in df[col]]
    return [str(p)]


def read_labels(csv):
    df = pd.read_csv(csv)
    ic = next((c for c in IMAGE_COLS if c in df.columns), None)
    gc = next((c for c in GRADE_COLS if c in df.columns), None)
    if ic is None or gc is None:
        sys.exit(f"{csv}: need an image column {IMAGE_COLS} and a grade column {GRADE_COLS}")
    return {key(i): int(g) for i, g in zip(df[ic], df[gc])}


def load_image(path, size):
    """Same preprocessing as training: RGB, bilinear resize to size x size, /255, ImageNet normalisation."""
    im = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
    return torch.from_numpy(np.array(im)).permute(2, 0, 1)


@torch.no_grad()
def model_outputs(net, paths, dev, size, bs):
    outs = []
    mean, std = MEAN.to(dev), STD.to(dev)
    for i in range(0, len(paths), bs):
        x = torch.stack([load_image(p, size) for p in paths[i:i + bs]]).to(dev).float().div_(255)
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            outs.append(net((x - mean) / std).float().cpu())
        print(f"\r{min(i + bs, len(paths))}/{len(paths)} images", end="", flush=True)
    print()
    return torch.cat(outs).numpy().astype(np.float64)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="results/<method>/fold_k/best.pth")
    ap.add_argument("--images", required=True, help="image folder, a single image, or a CSV with an image column")
    ap.add_argument("--calib", help="CSV of a few labelled images from this site (sets the grade prior)")
    ap.add_argument("--prior", type=float, nargs=5, help="known grade prior p0..p4 instead of --calib")
    ap.add_argument("--smoothing", type=float, default=0.5, help="added to each grade count of --calib")
    ap.add_argument("--ce-mode", choices=["quantile", "shift"], default="quantile",
                    help="CE models with --calib/--prior: quantile cutpoints on the expected grade, or label-shift reweighting")
    ap.add_argument("--labels", help="CSV with true grades; prints metrics on images not in --calib")
    ap.add_argument("--calib-n", type=int, help="instead of --calib: draw this many labelled images from --labels")
    ap.add_argument("--seed", type=int, default=0, help="random seed for --calib-n")
    ap.add_argument("--out", default="predictions.csv")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    dev = torch.device(a.device)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    net = Net(ck["model"], ck["loss"], pretrained=False)
    net.load_state_dict(ck["net"])
    net.to(dev).eval()
    print(f"{ck['method']} fold {ck['fold']} ({ck['model']}, loss={ck['loss']})")

    paths = list_images(a.images)
    if not paths:
        sys.exit(f"no images found in {a.images}")
    stems = [stem_key(p) for p in paths]
    dup = len(set(stems)) < len(stems)

    def lookup(labels):
        """Grade of each input image (or None), by full path first, then by bare file name."""
        found = []
        for p, st in zip(paths, stems):
            g = labels.get(full_key(p))
            if g is None and st in labels:
                if dup and stems.count(st) > 1:
                    sys.exit(f"file name '{st}' appears in several folders; give full paths in the label CSV")
                g = labels[st]
            found.append(g)
        return found
    out = model_outputs(net, paths, dev, a.size, a.bs)

    if a.calib:
        cal = lookup(read_labels(a.calib))
    elif a.calib_n:
        if not a.labels:
            sys.exit("--calib-n needs --labels")
        lab = lookup(read_labels(a.labels))
        idx = [i for i, g in enumerate(lab) if g is not None]
        pick = set(np.random.default_rng(a.seed).choice(idx, size=min(a.calib_n, len(idx)), replace=False).tolist())
        cal = [g if i in pick else None for i, g in enumerate(lab)]
    else:
        cal = [None] * len(paths)
    is_cal = np.array([g is not None for g in cal])
    if a.calib or a.calib_n:
        y_cal = np.array([g for g in cal if g is not None], dtype=int)
        if len(y_cal) < 20:
            print(f"warning: only {len(y_cal)} labelled images; the prior will be noisy")
        prior = labelled_prior(y_cal, a.smoothing)
        print(f"grade prior from {len(y_cal)} labelled images: {np.round(prior, 3).tolist()}")
    elif a.prior:
        prior = np.asarray(a.prior, dtype=np.float64)
        prior = prior / prior.sum()
    else:
        prior = None

    res = pd.DataFrame({"image": paths})
    if ck["loss"] == "ce":
        probs = torch.softmax(torch.as_tensor(out), 1).numpy()
        score = probs @ np.arange(5)
        res["score"] = score  # expected grade
        res["grade_raw"] = probs.argmax(1)
        res["grade"] = res["grade_raw"]
        if prior is not None and a.ce_mode == "shift":
            adj = probs * (prior / np.asarray(ck["train_prior"]))[None, :]
            probs = adj / adj.sum(1, keepdims=True)
            res["grade"] = probs.argmax(1)
        elif prior is not None:
            theta = quantile_cutpoints(score, prior)
            print(f"cutpoints on the expected grade: {np.round(theta, 3).tolist()}  (recalibrated)")
            res["grade"] = predict_with_cutpoints(score, theta)
        for j in range(5):
            res[f"p{j}"] = probs[:, j]
    else:
        theta_raw = np.asarray(ck["theta_mean"])
        theta = quantile_cutpoints(out, prior) if prior is not None else theta_raw
        print(f"cutpoints: {np.round(theta, 3).tolist()}" + ("  (recalibrated)" if prior is not None else "  (from training)"))
        probs = class_probs(torch.as_tensor(out), torch.as_tensor(theta)).numpy()
        res["score"] = out
        res["grade_raw"] = predict_with_cutpoints(out, theta_raw)
        for j in range(5):
            res[f"p{j}"] = probs[:, j]
        res["grade"] = predict_with_cutpoints(out, theta)
    res["used_for_calib"] = is_cal
    res.to_csv(a.out, index=False)
    print(f"wrote {a.out}  grade counts: {np.bincount(res['grade'], minlength=5).tolist()}")

    if a.labels:
        lab = lookup(read_labels(a.labels))
        m = np.array([g is not None for g in lab]) & ~is_cal
        if m.sum() == 0:
            print("no labelled images to evaluate")
            return
        y = np.array([g for g, ok in zip(lab, m) if ok], dtype=int)
        for col in ["grade_raw", "grade"]:
            r = grade_metrics(y, res.loc[m, col].to_numpy())
            print(f"{col:<9} n={m.sum()}  QWK {r['qwk']:.4f}  acc {r['accuracy']:.4f}  macro-F1 {r['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
