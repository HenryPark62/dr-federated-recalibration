"""Report figures from finished results (no GPU). Run after 07_recompute_posthoc.py and 06_summarize.py.

Writes figures/fig*.png:
  fig1_grade_distribution   grade mix of every dataset (participating and external sites)
  fig2_main_qwk             external-site QWK of every method (five-fold mean +- SD)
  fig3_same_labels          per model: no recal., 50-label label-shift reweighting, 50-label quantile cutpoints
  fig4_label_curve          QWK vs number of labelled new-site images
  fig5_cutpoints            learned site cutpoints vs the cutpoints the external sites need (fold 1)
  fig6_prior_estimate       true grade mix vs label-free EM estimate vs 50-label estimate (IDRiD, fold 1)
  fig7_confusion            IDRiD confusion matrices, FedAvg vs FedRuler (all folds)
  fig8_backbone             backbone selection
Usage: python scripts/08_make_figures.py [--results results]
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.fedruler.data import class_prior, load_manifest  # noqa: E402
from src.fedruler.metrics import em_prior, predict_with_cutpoints, quantile_cutpoints  # noqa: E402
from src.fedruler.model import class_probs  # noqa: E402
from src.fedruler.posthoc import few_label_draws, labelled_prior  # noqa: E402

# Light-mode palette (validated: categorical slots 1-4 pass adjacent CVD/normal-vision checks;
# aqua and yellow are below 3:1 contrast, so every line using them carries a direct label).
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#a3a29c", "#e6e5e0", "#fcfcfb"
GRADE_RAMP = ["#dbe8f8", "#a9c8ee", "#6ea3e3", "#2a78d6", "#174a8c"]  # sequential blue, grade 0 -> 4
EXTERNAL = ["IDRiD", "DeepDRiD"]
NAMES = {"centralized": "Centralized", "fedavg": "FedAvg", "fedprox": "FedProx", "fedadagrad": "FedAdagrad",
         "fedadam": "FedAdam", "fedyogi": "FedYogi", "ordinal_shared": "Ordinal, shared cutpoints",
         "fedruler": "FedRuler"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK, "legend.frameon": False,
})


def end_labels(ax, items, x, gap, x_text=None, ymax=None):
    """Direct labels at line ends, pushed apart by at least `gap` (data units); a leader line marks any moved label.
    items: list of (y, text, color)."""
    x_text = x if x_text is None else x_text
    items = sorted(items, key=lambda t: -t[0])
    ys = [items[0][0]]
    for y, _, _ in items[1:]:
        ys.append(min(y, ys[-1] - gap))
    shift = max(0.0, (sum(t[0] for t in items) - sum(ys)) / len(ys))  # re-centre the block on the points
    ys = [y + shift for y in ys]
    if ymax is not None:
        ys[0] = min(ys[0], ymax)
    for i in range(1, len(ys)):
        ys[i] = min(ys[i], ys[i - 1] - gap)
    for (y, text, color), yl in zip(items, ys):
        if abs(yl - y) > gap * 0.15:
            ax.plot([x, x_text - (x_text - x) * 0.25], [y, yl], color=GRID, linewidth=0.8, zorder=1)
        ax.text(x_text, yl, text, va="center", fontsize=7.5, color=color)


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def grade_counts_as_rows(path):
    """Expand results/grade_counts.csv (dataset, grade, count) into one row per image.

    Lets figure 1 be redrawn without the datasets: only the per-dataset grade counts are
    needed, and those are aggregates already printed in the report.
    """
    counts = pd.read_csv(path)
    return pd.DataFrame({"dataset": np.repeat(counts["dataset"].to_numpy(), counts["count"].to_numpy()),
                         "label": np.repeat(counts["grade"].to_numpy(), counts["count"].to_numpy())})


def fig1(df, cfg, out):
    sets = cfg["clients"] + EXTERNAL
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    for i, s in enumerate(sets):
        y = df.loc[df["dataset"] == s, "label"].to_numpy()
        p, left = class_prior(y), 0.0
        for g in range(5):
            ax.barh(i, p[g], left=left, color=GRADE_RAMP[g], edgecolor=SURFACE, linewidth=1.5, height=0.66)
            if p[g] >= 0.06:
                ax.text(left + p[g] / 2, i, f"{p[g]:.0%}", ha="center", va="center", fontsize=7.5,
                        color="white" if g >= 3 else INK)
            left += p[g]
        ax.text(1.01, i, f"n={len(y):,}", va="center", fontsize=8, color=INK2)
    ax.set_yticks(range(len(sets)), [f"{s}{'  (external)' if s in EXTERNAL else ''}" for s in sets])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in GRADE_RAMP]
    ax.legend(handles, [f"Grade {g}" for g in range(5)], ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              fontsize=8, handlelength=1.2)
    ax.set_xlabel("Share of images")
    save(fig, out, "fig1_grade_distribution")


def fig2(tab, out):
    keep = {"fedruler/fewlabel_n50": "FedRuler", "ordinal_shared/fewlabel_n50": "Ordinal, shared cutpoints",
            "fedavg/score_fewlabel_n50": "FedAvg (expected grade)", "fedprox/score_fewlabel_n50": "FedProx (expected grade)",
            "centralized/score_fewlabel_n50": "Centralized (expected grade)",
            "fedavg/fewlabel_n50": "FedAvg + reweighting, 50 labels", "fedavg/em": "FedAvg + reweighting, EM",
            "fedruler/raw": "Ordinal, site cutpoints", "ordinal_shared/raw": "Ordinal, shared cutpoints (no recal.)",
            "centralized/raw": "Centralized", "fedavg/raw": "FedAvg", "fedprox/raw": "FedProx",
            "fedadagrad/raw": "FedAdagrad", "fedadam/raw": "FedAdam", "fedyogi/raw": "FedYogi"}
    order = list(keep)
    groups = [("50-label quantile recalibration", order[:5]), ("Probability reweighting", order[5:7]),
              ("No recalibration", order[7:])]
    rows = []  # (y position, variant or None for a group header, label)
    for name, vs in groups:
        rows.append((len(rows), None, name))
        for v in vs:
            rows.append((len(rows), v, keep[v]))
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 5.3), sharey=True)
    for ax, ext in zip(axes, EXTERNAL):
        t = tab[tab["external"] == ext].set_index("variant")
        orc = t.loc["fedruler/oracle", "qwk_mean"]
        ax.axvline(orc, color=INK2, linestyle=(0, (3, 2)), linewidth=1)
        ax.text(orc - 0.004, -1.0, f"true grade mix {orc:.3f}", ha="right", va="center", fontsize=7.5, color=INK2)
        for i, v, _ in rows:
            if v is None:
                if i:
                    ax.axhline(i - 0.5, color=GRID, linewidth=0.8)
                continue
            m, s = t.loc[v, "qwk_mean"], t.loc[v, "qwk_std"]
            recal = v in order[:5]
            c = BLUE if recal else INK2
            ax.errorbar(m, i, xerr=s, fmt="o", color=c, ecolor=c, elinewidth=1.2, capsize=2.5, markersize=5.5,
                        markeredgecolor=SURFACE, markeredgewidth=1)
            ax.text(m + s + 0.006, i, f"{m:.3f}", va="center", fontsize=7.5, color=INK if recal else INK2,
                    fontweight="bold" if v == "fedruler/fewlabel_n50" else "normal")
        ax.set_title(ext, loc="left")
        ax.set_xlim(0.55, 0.9)
        ax.set_xlabel("QWK (five-fold mean ± SD)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks([i for i, _, _ in rows], [lab for _, _, lab in rows])
    for (i, v, _), tl in zip(rows, axes[0].get_yticklabels()):
        if v is None:
            tl.set_fontweight("bold")
            tl.set_color(INK)
    for a in axes:
        a.tick_params(axis="y", length=0)
    axes[0].invert_yaxis()
    axes[0].set_ylim(len(rows) - 0.4, -1.5)
    save(fig, out, "fig2_main_qwk")


def fig3(tab, out):
    """Per model: no recalibration, label-shift reweighting (CE only), quantile cutpoints on the 1-D score."""
    models = ["fedruler", "ordinal_shared", "fedavg", "fedprox", "centralized", "fedadam", "fedyogi", "fedadagrad"]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.7), sharey=True)
    for ax, ext in zip(axes, EXTERNAL):
        t = tab[tab["external"] == ext].set_index("variant")
        for i, m in enumerate(models):
            ce = m not in ("fedruler", "ordinal_shared")
            raw = t.loc[f"{m}/raw", "qwk_mean"]
            q = t.loc[f"{m}/{'score_' if ce else ''}fewlabel_n50", "qwk_mean"]
            ax.plot([raw, q], [i, i], color=GRID, linewidth=2.2, zorder=1)
            ax.plot(raw, i, "o", color=MUTED, markersize=6, markeredgecolor=SURFACE, zorder=2)
            if ce:
                ax.plot(t.loc[f"{m}/fewlabel_n50", "qwk_mean"], i, "D", color=ORANGE, markersize=5.5,
                        markeredgecolor=SURFACE, zorder=3)
            ax.plot(q, i, "o", color=BLUE, markersize=6.5, markeredgecolor=SURFACE, zorder=4)
            ax.text(q + 0.008, i, f"{q:.3f}", va="center", fontsize=7.5, color=INK)
        ax.set_title(ext, loc="left")
        ax.set_xlim(0.58, 0.86)
        ax.set_xlabel("QWK (five-fold mean)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(models)), [NAMES[m] for m in models])
    axes[0].invert_yaxis()
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=MUTED, markersize=6),
               plt.Line2D([], [], marker="D", linestyle="", color=ORANGE, markersize=5.5),
               plt.Line2D([], [], marker="o", linestyle="", color=BLUE, markersize=6.5)]
    fig.legend(handles, ["No recalibration", "50 labels: label-shift reweighting (softmax models)",
                         "50 labels: quantile cutpoints on the 1-D score"], ncol=3, loc="lower center",
               bbox_to_anchor=(0.55, 0.98), fontsize=7.5, handletextpad=0.3, columnspacing=1.2)
    fig.text(0.01, -0.04, "1-D score: the ordinal severity score, or the expected grade sum_j j*p_j of a softmax model. "
             "Same 50 images for every model.", fontsize=7.5, color=INK2)
    save(fig, out, "fig3_same_labels")


def fig4(allf, tab, out):
    series = [("fedavg", "fewlabel", YELLOW, "FedAvg + reweighting"), ("fedavg", "score_fewlabel", AQUA, "FedAvg + quantile"),
              ("ordinal_shared", "fewlabel", ORANGE, "Ordinal (shared) + quantile"), ("fedruler", "fewlabel", BLUE, "FedRuler + quantile")]
    ns = [0, 20, 50, 100]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, ext in zip(axes, EXTERNAL):
        d = allf[allf["external"] == ext]
        ends = []
        for m, kind, c, name in series:
            vs = [f"{m}/raw"] + [f"{m}/{kind}_n{n}" for n in ns[1:]]
            g = [d.loc[d["variant"] == v, "qwk"] for v in vs]
            mu, sd = np.array([x.mean() for x in g]), np.array([x.std(ddof=1) for x in g])
            ax.fill_between(ns, mu - sd, mu + sd, color=c, alpha=0.10, linewidth=0)
            ax.plot(ns, mu, color=c, linewidth=2, marker="o", markersize=5, markeredgecolor=SURFACE)
            ends.append((mu[-1], name, INK2))
        orc = tab[(tab["external"] == ext) & (tab["variant"] == "fedruler/oracle")]["qwk_mean"].item()
        end_labels(ax, ends, 100, 0.013, 108, ymax=orc - 0.009)
        orc = tab[(tab["external"] == ext) & (tab["variant"] == "fedruler/oracle")]["qwk_mean"].item()
        ax.axhline(orc, color=INK2, linestyle=(0, (3, 2)), linewidth=1)
        ax.text(0, orc + 0.006, "FedRuler, true grade mix", fontsize=7.5, color=INK2)
        ax.set_xticks(ns, ["0\n(no recal.)", "20", "50", "100"])
        ax.set_xlim(-5, 185)
        ax.set_xlabel("Labelled new-site images")
        ax.set_title(ext, loc="left")
    axes[0].set_ylabel("QWK (five-fold mean ± SD)")
    save(fig, out, "fig4_label_curve")


def fig5(res, out):
    d = res / "fedruler" / "fold_1"
    meta = d / "posthoc_meta.json"
    ck = json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else {}
    if "theta_site" not in ck:
        ck = torch.load(d / "best.pth", map_location="cpu", weights_only=False, mmap=True)
    rows = [(s, np.asarray(t), "learned") for s, t in ck["theta_site"].items()]
    for ext in EXTERNAL:
        z = np.load(d / f"outputs_{ext}.npz", allow_pickle=True)
        rows.append((f"{ext} (needed)", quantile_cutpoints(z["out"], class_prior(z["y"])), "needed"))
    rows.append(("Mean of sites (used as-is)", np.asarray(ck["theta_mean"]), "mean"))
    fig, ax = plt.subplots(figsize=(7.6, 2.9))
    for i, (name, th, kind) in enumerate(rows):
        c = {"learned": INK2, "needed": BLUE, "mean": ORANGE}[kind]
        ax.plot([th.min() - 0.3, th.max() + 0.3], [i, i], color=GRID, linewidth=4, solid_capstyle="round", zorder=1)
        ax.scatter(th, [i] * 4, s=70, marker="|", linewidths=2.4, color=c, zorder=3)
        for j, t in enumerate(th):
            ax.text(t, i - 0.32 if j % 2 == 0 else i + 0.42, f"θ{j}", ha="center", fontsize=6.8, color=INK2)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_ylim(len(rows) - 0.4, -0.8)
    ax.set_xlabel("Severity score f(x)  —  grade = number of cutpoints the score passes")
    ax.grid(axis="y", visible=False)
    ax.set_title("Grade cutpoints on the shared severity score (FedRuler, fold 1)", loc="left")
    save(fig, out, "fig5_cutpoints")


def fig6(res, cfg, out):
    d = res / "fedruler" / "fold_1"
    meta = json.loads((d / "posthoc_meta.json").read_text(encoding="utf-8"))
    z = np.load(d / "outputs_IDRiD.npz", allow_pickle=True)
    f, y = z["out"].astype(np.float64), z["y"]
    probs = class_probs(torch.as_tensor(f), torch.as_tensor(np.asarray(meta["theta_mean"]))).numpy()
    em, _ = em_prior(probs, np.asarray(meta["train_prior"]))
    pc = cfg["posthoc"]
    few = np.array([labelled_prior(y[idx], pc["prior_smoothing"])
                    for idx, _ in few_label_draws(len(y), pc["main_n"], pc["repeats"], cfg["seed"], "IDRiD")])
    true = class_prior(y)
    w, x = 0.26, np.arange(5)
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    ax.bar(x - w, true, w, color=INK2, edgecolor=SURFACE, linewidth=1.5, label="True grade mix")
    ax.bar(x, em, w, color=ORANGE, edgecolor=SURFACE, linewidth=1.5, label="Label-free EM estimate")
    ax.bar(x + w, few.mean(0), w, yerr=few.std(0), color=BLUE, edgecolor=SURFACE, linewidth=1.5,
           error_kw={"elinewidth": 1, "capsize": 2, "ecolor": INK2}, label="50 labelled images (mean ± SD of 200 draws)")
    ax.set_xticks(x, [f"Grade {g}" for g in range(5)])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylabel("Share of IDRiD images")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(axis="x", visible=False)
    ax.set_title("Estimating the grade mix of a new site (IDRiD, FedRuler fold 1)", loc="left")
    save(fig, out, "fig6_prior_estimate")


def fig7(res, cfg, out):
    pc = cfg["posthoc"]
    cms = {"FedAvg (no recalibration)": np.zeros((5, 5)), "FedRuler (50 labels)": np.zeros((5, 5))}
    for k in range(1, 6):
        z = np.load(res / "fedavg" / f"fold_{k}" / "outputs_IDRiD.npz", allow_pickle=True)
        p = z["out"].argmax(1)
        np.add.at(cms["FedAvg (no recalibration)"], (z["y"], p), 1)
        z = np.load(res / "fedruler" / f"fold_{k}" / "outputs_IDRiD.npz", allow_pickle=True)
        f, y = z["out"].astype(np.float64), z["y"]
        for idx, rest in few_label_draws(len(y), pc["main_n"], pc["repeats"], cfg["seed"], "IDRiD"):
            th = quantile_cutpoints(f, labelled_prior(y[idx], pc["prior_smoothing"]))
            np.add.at(cms["FedRuler (50 labels)"], (y[rest], predict_with_cutpoints(f[rest], th)), 1)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#f3f7fc", "#6ea3e3", "#174a8c"])
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4))
    for ax, (name, cm) in zip(axes, cms.items()):
        r = cm / cm.sum(1, keepdims=True)
        ax.imshow(r, cmap=cmap, vmin=0, vmax=1)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{r[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                        color="white" if r[i, j] > 0.55 else INK)
        ax.set_xticks(range(5))
        ax.set_yticks(range(5))
        ax.set_xlabel("Predicted grade")
        ax.set_title(name, loc="left")
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("True grade")
    fig.text(0.01, -0.08, "IDRiD, all five folds pooled; rows sum to 1. FedRuler counts the images not used for labelling, "
             "over 200 draws.", fontsize=7.5, color=INK2)
    save(fig, out, "fig7_confusion")


def fig8(res, out):
    b = pd.read_csv(res / "backbone_selection" / "backbone_selection_summary.csv").sort_values("qwk")
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    cols = [BLUE if m == "convnext_base" else MUTED for m in b["model"]]
    ax.barh(b["model"], b["qwk"], color=cols, height=0.62)
    for i, v in enumerate(b["qwk"]):
        ax.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=7.5, color=INK2)
    ax.set_xlim(0.80, 0.91)
    ax.set_xlabel("Validation QWK (participating sites pooled, 80:20)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Backbone selection", loc="left")
    save(fig, out, "fig8_backbone")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/experiment.yaml"))
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    res = ROOT / a.results
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    tab = pd.read_csv(res / "summary_table.csv")
    allf = pd.read_csv(res / "all_folds.csv")
    try:  # the manifest and image cache come from scripts/01 and 03, i.e. from the datasets
        df1 = load_manifest(ROOT / cfg["manifest"], ROOT / cfg["cache_dir"])
    except FileNotFoundError:  # no datasets here: fall back to the grade counts shipped in results/
        df1 = grade_counts_as_rows(res / "grade_counts.csv")
    fig1(df1, cfg, out)
    fig2(tab, out)
    fig3(tab, out)
    fig4(allf, tab, out)
    fig5(res, out)
    fig6(res, cfg, out)
    fig7(res, cfg, out)
    fig8(res, out)


if __name__ == "__main__":
    main()
