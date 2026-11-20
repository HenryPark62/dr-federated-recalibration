"""95% bootstrap confidence intervals of the five-fold mean QWK on each external site, and of paired differences.

Each bootstrap replicate resamples the external-site images with replacement (the same resample for every method and
fold, so differences are paired) and uses one of the 200 labelled-image draws of scripts/07 (replicate b uses draw
b mod 200). Images drawn for labelling are never scored. QWK is computed per fold and averaged over the five folds.
Reads only results/<method>/fold_k/outputs_<site>.npz and posthoc_meta.json (no GPU, no checkpoints).
Usage: python scripts/10_bootstrap_ci.py [--n-boot 2000]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.fedruler.metrics import predict_with_cutpoints, quantile_cutpoints  # noqa: E402
from src.fedruler.posthoc import few_label_draws, labelled_prior  # noqa: E402

# (label, method, kind); kind: quantile = 50-label quantile cutpoints on the 1-D score, shift = CE label-shift
# correction with the 50-label prior, raw = training cutpoints / argmax, oracle = true prior -> quantiles
VARIANTS = [
    ("D (FedRuler)", "fedruler", "quantile"),
    ("C", "ordinal_shared", "quantile"),
    ("E (oracle)", "fedruler", "oracle"),
    ("B", "fedruler", "raw"),
    ("A", "ordinal_shared", "raw"),
    ("FedAvg", "fedavg", "raw"),
    ("FedProx", "fedprox", "raw"),
    ("FedAvg + label shift (50 labels)", "fedavg", "shift"),
    ("FedAvg + quantile recal (50 labels)", "fedavg", "quantile"),
    ("FedProx + quantile recal (50 labels)", "fedprox", "quantile"),
    ("Centralized + quantile recal (50 labels)", "centralized", "quantile"),
]
REF = "D (FedRuler)"


def qwk(y, p, k=5):
    """Quadratic weighted kappa (same value as sklearn's cohen_kappa_score(weights='quadratic'))."""
    o = np.zeros((k, k))
    np.add.at(o, (y, p), 1)
    w = (np.arange(k)[:, None] - np.arange(k)[None, :]) ** 2
    e = np.outer(o.sum(1), o.sum(0)) / o.sum()
    return 1 - (w * o).sum() / (w * e).sum()


def draw_predictions(method, fold, site, kind, draws, res, smoothing):
    """(n_draws, N) predicted grades of every image under each labelled-image draw."""
    d = res / method / f"fold_{fold}"
    z = np.load(d / f"outputs_{site}.npz", allow_pickle=True)
    out, y = z["out"].astype(np.float64), z["y"]
    meta = json.loads((d / "posthoc_meta.json").read_text(encoding="utf-8"))
    if out.ndim == 2:
        probs = torch.softmax(torch.as_tensor(out), 1).numpy()
        f = probs @ np.arange(5)
    else:
        f = out
    if kind == "raw":
        p = probs.argmax(1) if out.ndim == 2 else predict_with_cutpoints(f, meta["theta_mean"])
        return np.broadcast_to(p, (len(draws), len(y)))
    if kind == "oracle":
        p = predict_with_cutpoints(f, quantile_cutpoints(f, np.bincount(y, minlength=5) / len(y)))
        return np.broadcast_to(p, (len(draws), len(y)))
    rows = []
    for idx, _ in draws:
        pr = labelled_prior(y[idx], smoothing)
        if kind == "shift":
            rows.append((probs * (pr / np.asarray(meta["train_prior"]))[None, :]).argmax(1))
        else:
            rows.append(predict_with_cutpoints(f, quantile_cutpoints(f, pr)))
    return np.stack(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/experiment.yaml"))
    ap.add_argument("--results", default="results")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    pc = cfg["posthoc"]
    res = ROOT / a.results
    rows, diffs = [], []
    for site in [cfg["unseen"], cfg["extra_unseen"]]:
        y = np.load(res / "fedruler" / "fold_1" / f"outputs_{site}.npz", allow_pickle=True)["y"]
        n = len(y)
        draws = list(few_label_draws(n, pc["main_n"], pc["repeats"], cfg["seed"], site))
        preds = {lab: [draw_predictions(m, k, site, kind, draws, res, pc["prior_smoothing"]) for k in range(1, 6)]
                 for lab, m, kind in VARIANTS}
        rng = np.random.default_rng(cfg["seed"])
        boot = {lab: np.empty(a.n_boot) for lab, _, _ in VARIANTS}
        for b in range(a.n_boot):
            di = b % len(draws)
            sample = rng.integers(0, n, n)
            keep = np.ones(n, bool)
            keep[draws[di][0]] = False
            sample = sample[keep[sample]]
            ys = y[sample]
            for lab, _, _ in VARIANTS:
                boot[lab][b] = np.mean([qwk(ys, p[di][sample]) for p in preds[lab]])
        for lab, _, _ in VARIANTS:
            point = np.mean([np.mean([qwk(y[r], p[i][r]) for i, (_, r) in enumerate(draws)]) for p in preds[lab]])
            lo, hi = np.percentile(boot[lab], [2.5, 97.5])
            rows.append({"external": site, "variant": lab, "qwk": point, "ci_low": lo, "ci_high": hi})
            if lab != REF:
                dd = boot[REF] - boot[lab]
                lo, hi = np.percentile(dd, [2.5, 97.5])
                diffs.append({"external": site, "comparator": lab, "qwk_diff_D_minus": dd.mean(), "ci_low": lo, "ci_high": hi,
                              "ci_excludes_0": bool(lo > 0 or hi < 0)})
        print(f"{site} done", flush=True)
    pd.DataFrame(rows).to_csv(res / "bootstrap_ci.csv", index=False)
    pd.DataFrame(diffs).to_csv(res / "bootstrap_diff_ci.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(pd.DataFrame(diffs).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
