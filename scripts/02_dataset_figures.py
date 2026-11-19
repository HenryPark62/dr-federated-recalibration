"""Slide figures from outputs/dataset_audit/manifest.csv.

  grade_distribution.png  100% stacked bar of DR grade share per dataset
  sample_grid.png         one example image per (dataset, grade)

Usage: python scripts/02_dataset_figures.py [--seed 0]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "outputs" / "dataset_audit"
ORDER = ["APTOS2019", "DDR", "Messidor-2", "IDRiD"]  # FL clients 1-3 + unseen client
LABEL = {"APTOS2019": "APTOS 2019"}  # display names on figures
GRADE_NAMES =["0 정상", "1 경증", "2 중등도", "3 중증", "4 증식성"]
RAMP = ["#d3e5f8", "#9fc6ef", "#6aa5e4", "#3a83d3", "#2266b5"]  # light single-hue ordinal ramp
SURFACE, INK, INK2, MUTED = "#ffffff", "#343a46", "#5f6875", "#8a929e"

plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False,
                     "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE})


def grade_distribution(man: pd.DataFrame):
    counts = man[man.ok].groupby(["dataset", "grade"]).size().unstack(fill_value=0).reindex(ORDER)
    share = counts.div(counts.sum(axis=1), axis=0)

    fig, ax = plt.subplots(figsize=(9, 4.4), dpi=220)
    y = np.arange(len(ORDER))[::-1]
    left = np.zeros(len(ORDER))
    for g in range(5):
        w = share[g].values
        ax.barh(y, w, left=left, height=0.62, color=RAMP[g], edgecolor=SURFACE, linewidth=2, label=GRADE_NAMES[g])
        for yi, li, wi in zip(y, left, w):
            if wi >= 0.06:
                ax.text(li + wi / 2, yi, f"{wi:.0%}", ha="center", va="center", fontsize=13,
                        color=INK if g <= 2 else "white")
        left += w
    severe = (counts[3] + counts[4]) / counts.sum(axis=1)
    for yi, n, sv in zip(y, counts.sum(axis=1).values, severe.values):
        ax.text(1.015, yi + 0.13, f"n = {n:,}", va="center", fontsize=12, color=INK2)
        ax.text(1.015, yi - 0.15, f"3+4등급 {sv:.0%}", va="center", fontsize=12, color=INK2)

    ax.set_yticks(y, [LABEL.get(d, d) for d in ORDER], fontsize=14, color=INK)
    ax.set_xlim(0, 1); ax.set_xticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(ncol=5, loc="lower left", bbox_to_anchor=(0, 1.02), frameon=False, fontsize=13, columnspacing=1.2,
              handlelength=1.2, labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(AUDIT / "grade_distribution.png", bbox_inches="tight")
    plt.close(fig)


def _square_crop(path: str, size: int = 320) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    a = np.asarray(im.convert("L"))
    cols = np.where(a.max(0) > 20)[0]; rows = np.where(a.max(1) > 20)[0]  # trim black border
    if len(cols) and len(rows):
        im = im.crop((cols[0], rows[0], cols[-1] + 1, rows[-1] + 1))
    w, h = im.size; s = max(w, h)
    canvas = Image.new("RGB", (s, s)); canvas.paste(im, ((s - w) // 2, (s - h) // 2))
    return np.asarray(canvas.resize((size, size), Image.LANCZOS))


def sample_grid(man: pd.DataFrame, seed: int):
    fig, axes = plt.subplots(len(ORDER), 5, figsize=(10, 10.6), dpi=200)
    for i, ds in enumerate(ORDER):
        for g in range(5):
            ax = axes[i, g]; ax.axis("off")
            pool = man[(man.dataset == ds) & (man.grade == g) & man.ok]
            if len(pool):
                ax.imshow(_square_crop(pool.sample(1, random_state=seed).image_path.iloc[0]))
            if i == 0:
                ax.set_title(GRADE_NAMES[g], fontsize=20, color=INK)
            if g == 0:
                ax.text(-0.08, 0.5, LABEL.get(ds, ds), transform=ax.transAxes, rotation=90, ha="right", va="center",
                        fontsize=20, color=INK)
    fig.subplots_adjust(wspace=0.04, hspace=0.06, left=0.06, right=0.99, top=0.95, bottom=0.01)
    fig.savefig(AUDIT / "sample_grid.png", bbox_inches="tight")
    plt.close(fig)


def grade_tiles(man: pd.DataFrame, seed: int, dataset: str = "APTOS2019"):
    """One square PNG per grade (for slides), saved as grade_<g>.png."""
    for g in range(5):
        pool = man[(man.dataset == dataset) & (man.grade == g) & man.ok]
        Image.fromarray(_square_crop(pool.sample(1, random_state=seed).image_path.iloc[0], 512)).save(AUDIT / f"grade_{g}.png")


def dataset_thumbs(man: pd.DataFrame, seed: int = 1, grade: int = 2):
    """One small thumbnail per dataset (for the pipeline figure), saved as thumb_<dataset>.png."""
    for ds in ORDER:
        pool = man[(man.dataset == ds) & (man.grade == grade) & man.ok]
        Image.fromarray(_square_crop(pool.sample(1, random_state=seed).image_path.iloc[0], 256)).save(AUDIT / f"thumb_{ds}.png")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    man = pd.read_csv(AUDIT / "manifest.csv")
    grade_distribution(man)
    sample_grid(man, args.seed)
    grade_tiles(man, args.seed + 7)  # different images from sample_grid
    dataset_thumbs(man)
    print("saved:", AUDIT / "grade_distribution.png", AUDIT / "sample_grid.png")


if __name__ == "__main__":
    main()
