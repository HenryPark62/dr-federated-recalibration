"""Recompute the external-site variants of every finished fold from its saved outputs (no GPU, no retraining).

Reads results/<method>/fold_k/{best.pth, outputs_<site>.npz} and rewrites summary.json["external"]
with the current src/fedruler/posthoc.py (few-label recalibration settings from configs/experiment.yaml).
Usage: python scripts/07_recompute_posthoc.py [--results results]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.fedruler.posthoc import external_variants  # noqa: E402

KEYS = ("loss", "train_prior", "theta_mean")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/experiment.yaml"))
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    for sf in sorted((ROOT / a.results).glob("*/fold_*/summary.json")):
        d = sf.parent
        s = json.loads(sf.read_text(encoding="utf-8"))
        meta = d / "posthoc_meta.json"  # small cache so the large checkpoint is read only once
        if meta.exists():
            ck = json.loads(meta.read_text(encoding="utf-8"))
        else:
            full = torch.load(d / "best.pth", map_location="cpu", weights_only=False, mmap=True)
            ck = {k: (np.asarray(full[k]).tolist() if full.get(k) is not None else None) for k in KEYS}
            ck["loss"] = full["loss"]
            if full.get("theta_site") is not None:  # site cutpoints (figure 5), so the figures need no checkpoint
                ck["theta_site"] = {k: np.asarray(v).tolist() for k, v in full["theta_site"].items()}
            meta.write_text(json.dumps(ck), encoding="utf-8")
        ext = {}
        for site in [cfg["unseen"], cfg.get("extra_unseen")]:
            f = d / f"outputs_{site}.npz"
            if site and f.exists():
                z = np.load(f, allow_pickle=True)
                ext[site] = external_variants(z["out"], z["y"], ck, site, cfg["seed"], cfg.get("posthoc"))
        s["external"] = ext
        s["posthoc"] = cfg.get("posthoc")
        sf.write_text(json.dumps(s, indent=1), encoding="utf-8")
        brief = {k: round(v["qwk"], 4) for k, v in ext.get(cfg["unseen"], {}).items() if isinstance(v, dict) and "qwk" in v}
        print(f"{s['method']} fold {s['fold']}: {brief}", flush=True)


if __name__ == "__main__":
    main()
