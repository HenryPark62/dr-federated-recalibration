"""Build one manifest for all five DR fundus datasets and verify every image decodes.

Output (outputs/dataset_audit/):
  manifest.csv          dataset, split, image_path, grade, width, height, ok, error
  summary.json          per-dataset counts, grade distribution, resolution stats, failures
  summary.md            the same as a readable table

Usage:
  python scripts/01_build_manifest_and_audit.py [--config configs/data_paths.json] [--workers 8]
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
GRADES = [0, 1, 2, 3, 4]


def _find_with_ext(stem: Path) -> Path:
    if stem.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"} and stem.exists():
        return stem
    for ext in (".jpg", ".png", ".jpeg", ".JPG", ".PNG", ".tif"):
        cand = stem.with_name(stem.name + ext)
        if cand.exists():
            return cand
    return stem  # missing; the audit will report it


def build_manifest(cfg: dict) -> pd.DataFrame:
    rows = []

    c = cfg["aptos"]; r = Path(c["root"])
    df = pd.read_csv(r / c["labels"])
    for _, x in df.iterrows():
        rows.append(("APTOS2019", "train", r / c["images"] / f"{x.id_code}.png", int(x.diagnosis)))

    c = cfg["ddr"]; r = Path(c["root"])
    df = pd.read_csv(r / c["labels"])
    for _, x in df.iterrows():
        rows.append(("DDR", "all", r / c["images"] / x.id_code, int(x.diagnosis)))

    c = cfg["messidor2"]; r = Path(c["root"])
    df = pd.read_csv(r / c["labels"])
    for _, x in df.iterrows():
        rows.append(("Messidor-2", "all", r / c["images"] / x.id_code, int(x.diagnosis)))

    c = cfg["idrid"]; r = Path(c["root"])  # official release: 413 train + 103 test = 516
    for split, lab, img in (("train", "labels_train", "images_train"), ("test", "labels_test", "images_test")):
        df = pd.read_csv(r / c[lab]).iloc[:, :2].dropna()
        df.columns = ["name", "grade"]
        for _, x in df.iterrows():
            rows.append(("IDRiD", split, r / c[img] / f"{x['name']}.jpg", int(x.grade)))

    c = cfg["deepdrid"]; r = Path(c["root"])
    for key in ("labels_primary", "labels_setc"):
        df = pd.read_csv(c[key])
        for _, x in df.iterrows():
            split = {"A": "train", "B": "valid", "C": "test"}[x.set]
            rows.append(("DeepDRiD", split, _find_with_ext(r / x.id_code), int(x.diagnosis)))

    return pd.DataFrame(rows, columns=["dataset", "split", "image_path", "grade"])


def check_image(path: str):
    try:
        with Image.open(path) as im:
            im.load()  # full decode: catches truncated / corrupt files
            return im.size[0], im.size[1], True, ""
    except Exception as e:  # noqa: BLE001
        return -1, -1, False, f"{type(e).__name__}: {e}"[:200]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "data_paths.json"))
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "dataset_audit"))
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    man = build_manifest(cfg)
    man["image_path"] = man["image_path"].astype(str)
    print(f"manifest rows: {len(man)}; decoding with {args.workers} workers ...", flush=True)

    with ProcessPoolExecutor(args.workers) as ex:
        res = list(ex.map(check_image, man["image_path"], chunksize=32))
    man[["width", "height", "ok", "error"]] = pd.DataFrame(res, index=man.index)
    man.to_csv(out / "manifest.csv", index=False, encoding="utf-8")

    summary = {}
    for name, g in man.groupby("dataset", sort=False):
        good = g[g.ok]
        summary[name] = {
            "images": int(len(g)),
            "decoded_ok": int(g.ok.sum()),
            "failed": g.loc[~g.ok, ["image_path", "error"]].head(20).to_dict("records"),
            "splits": {k: int(v) for k, v in g.split.value_counts().items()},
            "grade_counts": {int(k): int((g.grade == k).sum()) for k in GRADES},
            "distinct_resolutions": int(good.groupby(["width", "height"]).ngroups),
            "width_min_median_max": [int(good.width.min()), int(good.width.median()), int(good.width.max())],
            "height_min_median_max": [int(good.height.min()), int(good.height.median()), int(good.height.max())],
            "disk_gb": round(sum(os.path.getsize(p) for p in good.image_path) / 1e9, 2),
        }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = ["| Dataset | Images | Decoded OK | G0 | G1 | G2 | G3 | G4 | Resolutions | Median W×H | GB |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|"]
    for n, s in summary.items():
        gc = s["grade_counts"]
        lines.append(f"| {n} | {s['images']} | {s['decoded_ok']} | " + " | ".join(str(gc[k]) for k in GRADES)
                     + f" | {s['distinct_resolutions']} | {s['width_min_median_max'][1]}×{s['height_min_median_max'][1]} | {s['disk_gb']} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
