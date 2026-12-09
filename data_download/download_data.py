"""Download the five DR fundus datasets used in this project.

    python data_download/download_data.py --dest D:/Dataset_dl deepdrid      # public, no account
    python data_download/download_data.py --dest D:/Dataset_dl deepdrid_val  # 400 validation images only (~210 MB)
    python data_download/download_data.py --dest D:/Dataset_dl aptos         # Kaggle account
    python data_download/download_data.py --dest D:/Dataset_dl ddr           # Google Drive (gdown)
    python data_download/download_data.py --dest D:/Dataset_dl messidor2     # labels auto, images manual
    python data_download/download_data.py --dest D:/Dataset_dl idrid         # manual (IEEE DataPort)
    python data_download/download_data.py --dest D:/Dataset_dl all

After downloading, point configs/data_paths.json at the new folders.
See data_download/README.md for account setup and licences.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

# ---- Sources -------------------------------------------------------------------
APTOS_COMPETITION = "aptos2019-blindness-detection"  # kaggle.com/competitions/aptos2019-blindness-detection
DEEPDRID_REPO = "https://github.com/deepdrdoc/DeepDRiD.git"  # CC BY-SA 4.0
DEEPDRID_COMMIT = "56d8af71319803150d0e7b90533e0918c7bf85ee"  # commit used in this project
MESSIDOR2_LABELS = "google-brain/messidor2-dr-grades"  # Krause et al., Ophthalmology 2018
MESSIDOR2_IMAGES_URL = "https://www.adcis.net/en/third-party/messidor2/"  # licence form required
IDRID_URL = "https://ieee-dataport.org/open-access/indian-diabetic-retinopathy-image-dataset-idrid"
# DDR (github.com/nkicsl/DDR-dataset): 10-part split zip on Google Drive.
DDR_PARTS = {
    "DDR-dataset.zip.001": "1_gmRXJ3Wc9lNScbAlC3Jt1zOwpFHfDgE",
    "DDR-dataset.zip.002": "14a5HcSTtGwEchKMpUGieuv0rNfm0Mbs9",
    "DDR-dataset.zip.003": "10i8OzBuHqPICgrkxoGLpHPy_3nDg0buX",
    "DDR-dataset.zip.004": "1-26gAtV2TsoLioT3BsL8S5sieHLW3z-c",
    "DDR-dataset.zip.005": "1joj-KN556wtnzipQ54OpPBMXM-pW-oJ9",
    "DDR-dataset.zip.006": "1rNV-yqdcG5j9ZA05G0lmiZUc3xK7YRFv",
    "DDR-dataset.zip.007": "12U7sn-8UwBgeL5pY7EOYUJAyqjFxTHS6",
    "DDR-dataset.zip.008": "1fJwdYVO8_lDeJI8ic1yr7sl5RtqYfxOW",
    "DDR-dataset.zip.009": "1rrWddjsrmrwKQVCWU9x7onVkgMdtv0Wf",
    "DDR-dataset.zip.010": "1RxRx_ImIDAmUp1h8BNaqVJ9LJ0jCmyua",
}


def run(cmd: list[str]):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def need(module: str, pip_name: str | None = None):
    try:
        __import__(module)
    except ImportError:
        sys.exit(f"Missing package '{module}'. Install with: pip install {pip_name or module}")


def kaggle(*args: str):
    need("kaggle")
    run([sys.executable, "-m", "kaggle", *args])


def download_aptos(dest: Path):
    out = dest / "APTOS2019"; out.mkdir(parents=True, exist_ok=True)
    # Requires ~/.kaggle/kaggle.json AND accepting the competition rules on the website once.
    kaggle("competitions", "download", "-c", APTOS_COMPETITION, "-p", str(out))
    with zipfile.ZipFile(out / f"{APTOS_COMPETITION}.zip") as z:
        z.extractall(out)
    print(f"APTOS -> {out}  (train.csv + train_images/*.png)")


def download_deepdrid(dest: Path):
    out = dest / "DeepDRiD"
    if not out.exists():
        run(["git", "clone", DEEPDRID_REPO, str(out)])
    run(["git", "-C", str(out), "checkout", DEEPDRID_COMMIT])
    print(f"DeepDRiD -> {out}/regular_fundus_images")


def download_deepdrid_val(dest: Path):
    """Only the DeepDRiD regular-fundus validation set (400 images, about 210 MB), for a quick inference check.
    Writes labels.csv (image, grade) with the per-eye grade, the label used in this project."""
    out = dest / "DeepDRiD_val"
    sub = "regular_fundus_images/regular-fundus-validation"
    if not out.exists():
        run(["git", "clone", "--filter=blob:none", "--no-checkout", DEEPDRID_REPO, str(out)])
    run(["git", "-C", str(out), "sparse-checkout", "set", sub])
    run(["git", "-C", str(out), "checkout", DEEPDRID_COMMIT])
    import csv
    rows = []
    with open(out / sub / "regular-fundus-validation.csv", newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            eye = r["image_id"].split("_")[1][0]  # 265_l1 -> l
            g = r["left_eye_DR_Level"] if eye == "l" else r["right_eye_DR_Level"]
            rows.append((r["image_id"], int(float(g))))
    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "grade"])
        w.writerows(rows)
    print(f"DeepDRiD validation -> {out / sub / 'Images'}  ({len(rows)} images, labels: {out / 'labels.csv'})")


def download_ddr(dest: Path):
    need("gdown")
    import gdown

    out = dest / "DDR"; parts = out / "archives"; parts.mkdir(parents=True, exist_ok=True)
    for name, fid in DDR_PARTS.items():
        target = parts / name
        if not target.exists():
            gdown.download(id=fid, output=str(target), quiet=False)
    joined = out / "DDR-dataset.zip"
    if not joined.exists():
        with open(joined, "wb") as w:
            for name in sorted(DDR_PARTS):
                with open(parts / name, "rb") as r:
                    shutil.copyfileobj(r, w, 1 << 24)
    with zipfile.ZipFile(joined) as z:
        z.extractall(out)
    print(f"DDR -> {out}  (DR_grading/{{train,valid,test}}.txt; grade 5 = ungradable, excluded in this project)")


def download_messidor2(dest: Path):
    out = dest / "messidor-2"; out.mkdir(parents=True, exist_ok=True)
    kaggle("datasets", "download", "-d", MESSIDOR2_LABELS, "-p", str(out), "--unzip")
    print("Messidor-2 labels downloaded (messidor_data.csv).")
    print(f"Images: request them via the licence form at {MESSIDOR2_IMAGES_URL}, then extract into {out}/images")


def download_idrid(dest: Path):
    print("IDRiD needs a free IEEE DataPort account, so this step is manual:")
    print(f"  1. Log in and open {IDRID_URL}")
    print("  2. Download 'B. Disease Grading.zip'")
    print(f"  3. Extract it to {dest / 'IDRiD'} (contains '1. Original Images' and '2. Groundtruths')")


TASKS = {"aptos": download_aptos, "deepdrid": download_deepdrid, "deepdrid_val": download_deepdrid_val,
         "ddr": download_ddr,
         "messidor2": download_messidor2, "idrid": download_idrid}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="+", choices=[*TASKS, "all"])
    ap.add_argument("--dest", default="data", help="download root (default: ./data)")
    args = ap.parse_args()
    dest = Path(args.dest); dest.mkdir(parents=True, exist_ok=True)
    for name in ([t for t in TASKS if t != "deepdrid_val"] if "all" in args.datasets else args.datasets):
        print(f"\n=== {name} ===")
        TASKS[name](dest)


if __name__ == "__main__":
    main()
