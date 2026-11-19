"""Run five-fold federated experiments.

Examples:
  python scripts/05_federated_cv.py --methods fedavg fedprox            # all 5 folds, resumes finished folds
  python scripts/05_federated_cv.py --methods fedruler --folds 1
  python scripts/05_federated_cv.py --methods fedavg --smoke            # 2 rounds on a small subset, results_smoke/
"""
import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.fedruler.federated import run_fold  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/experiment.yaml"))
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--folds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--model", default=None, help="override backbone (timm name)")
    ap.add_argument("--smoke", action="store_true", help="2 rounds on 256 images per site, written to results_smoke/")
    ap.add_argument("--results-dir", default=None, help="override output folder (e.g. results_pilot)")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    if a.model:
        cfg["model"]["name"] = a.model
    if a.results_dir:
        cfg["results_dir"] = a.results_dir
    kw = {}
    if a.smoke:
        cfg["results_dir"] = "results_smoke"
        kw = {"max_rounds": 2, "limit": 256}
    for m in a.methods:
        if m not in cfg["methods"]:
            sys.exit(f"unknown method {m}; choose from {list(cfg['methods'])}")
        for f in a.folds:
            s = run_fold(cfg, m, f - 1, ROOT, **kw)
            ext = s["external"].get(cfg["unseen"], {})
            brief = {k: round(v["qwk"], 4) for k, v in ext.items() if isinstance(v, dict) and "qwk" in v}
            print(f"[done] {m} fold {f}: best round {s['best_round']}, val QWK {s['val']['qwk']:.4f}, IDRiD QWK {brief}", flush=True)
            print(json.dumps({"method": m, "fold": f, "idrid": brief}), flush=True)


if __name__ == "__main__":
    main()
