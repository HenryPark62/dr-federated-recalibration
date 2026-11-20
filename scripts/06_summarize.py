"""Collect fold summaries into one table: every method/variant on IDRiD (and DeepDRiD), five-fold mean +- SD,
plus fold-wise paired two-sided t-tests of each comparator against FedRuler (D = fedruler + 50-label recalibration),
Holm-corrected. Run scripts/07_recompute_posthoc.py first.

Variants: <method>/raw for every model; <method>/em = label-free EM prior; <method>/fewlabel_n<N> = prior from N labelled
new-site images (CE: label-shift correction, ordinal: quantile cutpoints); <method>/score_fewlabel_n<N> = CE expected
grade with the same quantile cutpoints (control). Ranking quality (Spearman, referable-DR AUC) goes to ranking_table.csv.
ordinal_shared/raw = A, fedruler/raw = B, ordinal_shared/fewlabel_n50 = C, fedruler/fewlabel_n50 = D, fedruler/oracle = E.
Usage: python scripts/06_summarize.py [--results results]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

ROOT = Path(__file__).resolve().parents[1]
METRICS = ["qwk", "accuracy", "macro_f1", "weighted_f1", "ref_sens", "ref_spec"]
REF = "fedruler/fewlabel_n50"
LABEL = {"ordinal_shared/raw": "A", "fedruler/raw": "B", "ordinal_shared/fewlabel_n50": "C", REF: "D (FedRuler)",
         "fedruler/oracle": "E (oracle)", "fedruler/em": "FedRuler + label-free EM",
         "ordinal_shared/em": "A + label-free EM", "fedavg/em": "FedAvg + label shift (EM)",
         "fedavg/fewlabel_n50": "FedAvg + label shift (50 labels)",
         "fedavg/score_fewlabel_n50": "FedAvg + quantile recal (50 labels)",
         "fedprox/score_fewlabel_n50": "FedProx + quantile recal (50 labels)",
         "centralized/score_fewlabel_n50": "Centralized + quantile recal (50 labels)"}


def is_comparator(v):
    """Comparators for the paired tests: every raw model, every model with the same 50 labels, FedAvg + EM, A, B."""
    return v != REF and (v.endswith("/raw") or v.endswith("fewlabel_n50") or v in ("fedavg/em", "fedruler/em"))


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    res = ROOT / a.results
    rows, ranks = [], []
    for f in sorted(res.glob("*/fold_*/summary.json")):
        s = json.loads(f.read_text(encoding="utf-8"))
        for ext, d in s["external"].items():
            if "ranking" in d:
                ranks.append({"method": s["method"], "external": ext, "fold": s["fold"], **d["ranking"]})
            for var, m in d.items():
                if isinstance(m, dict) and "qwk" in m:
                    rows.append({"method": s["method"], "variant": f"{s['method']}/{var}", "external": ext, "fold": s["fold"],
                                 "best_round": s["best_round"], "val_qwk": s["val"]["qwk"], **{k: m.get(k) for k in METRICS},
                                 "prior_l1": m.get("prior_l1")})
    if not rows:
        print("no finished folds yet")
        return
    df = pd.DataFrame(rows)
    df.to_csv(res / "all_folds.csv", index=False)
    g = df.groupby(["external", "variant"])
    tab = g[METRICS + ["val_qwk"]].agg(["mean", "std"])
    tab.columns = [f"{m}_{s}" for m, s in tab.columns]
    tab["folds"] = g.size()
    tab = tab.reset_index()
    tab["label"] = tab["variant"].map(LABEL).fillna(tab["variant"].str.replace("/raw", ""))
    tab.to_csv(res / "summary_table.csv", index=False)
    if ranks:
        rk = pd.DataFrame(ranks).groupby(["external", "method"])[["spearman", "auc_referable"]].agg(["mean", "std"])
        rk.columns = [f"{m}_{s}" for m, s in rk.columns]
        rk.reset_index().to_csv(res / "ranking_table.csv", index=False)

    out = []
    ref = REF
    for ext, d in df.groupby("external"):
        pv = d.pivot(index="fold", columns="variant", values="qwk")
        if ref not in pv:
            continue
        comps = [c for c in pv.columns if is_comparator(c) and pv[[c, ref]].dropna().shape[0] >= 2]
        ps, diffs = [], []
        for c in comps:
            x = pv[[c, ref]].dropna()
            ps.append(ttest_rel(x[ref], x[c]).pvalue)
            diffs.append((x[ref] - x[c]).mean())
        for c, dlt, p, ph in zip(comps, diffs, ps, holm(ps) if ps else []):
            out.append({"external": ext, "comparator": LABEL.get(c, c), "qwk_diff_D_minus": dlt, "p": p, "p_holm": ph})
    if out:
        pd.DataFrame(out).to_csv(res / "paired_tests_qwk.csv", index=False)
    show = tab[tab["external"] == "IDRiD"][["label", "folds", "qwk_mean", "qwk_std", "accuracy_mean", "macro_f1_mean", "val_qwk_mean"]]
    print(show.sort_values("qwk_mean", ascending=False).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
