"""Backbone selection: pool the three participating sites (experimental convenience only), split each site
80:20 (stratified, seed 42), train each ImageNet-pretrained backbone with cross-entropy under the same
settings, and rank by validation QWK. IDRiD is never used here.

Usage: python scripts/04_backbone_selection.py [--models convnext_base resnet50 ...]
Finished models are skipped (resume-safe); results in results/backbone_selection/.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch.amp import GradScaler, autocast

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.fedruler.data import Split, load_array, load_manifest, pooled_holdout  # noqa: E402
from src.fedruler.federated import set_seed  # noqa: E402
from src.fedruler.metrics import grade_metrics  # noqa: E402
from src.fedruler.model import Net  # noqa: E402


def run_model(name, cfg, bcfg, arr, tr, va, out_dir):
    set_seed(cfg["seed"])
    dev = "cuda"
    torch.backends.cudnn.benchmark = True
    net = Net(name, "ce", pretrained=True).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["training"]["lr"], weight_decay=cfg["training"]["weight_decay"])
    scaler = GradScaler("cuda")
    gen = torch.Generator()
    gen.manual_seed(cfg["seed"])
    trs, vas = Split(arr, tr), Split(arr, va)
    bs = bcfg["batch_size"]
    hist, best, bad, t0 = [], None, 0, time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for ep in range(1, bcfg["epochs"] + 1):
        e0 = time.perf_counter()
        net.train()
        tot = 0.0
        for x, y in trs.batches(bs, dev, train=True, gen=gen):
            opt.zero_grad(set_to_none=True)
            with autocast("cuda"):
                out = net(x)
            loss = F.cross_entropy(out.float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * len(y)
        net.eval()
        preds = []
        with torch.no_grad():
            for x, _ in vas.batches(64, dev):
                with autocast("cuda"):
                    preds.append(net(x).argmax(1).cpu())
        m = grade_metrics(vas.labels, torch.cat(preds).numpy())
        row = {"epoch": ep, "train_loss": tot / len(trs), **{k: v for k, v in m.items() if k != "confusion_matrix"},
               "epoch_time_sec": time.perf_counter() - e0}
        hist.append(row)
        pd.DataFrame(hist).to_csv(out_dir / f"{name}_history.csv", index=False)
        print(f"[{name} e{ep}] loss {row['train_loss']:.4f} | val QWK {m['qwk']:.4f} acc {m['accuracy']:.4f} | {row['epoch_time_sec']:.0f}s", flush=True)
        key = (m["qwk"], m["accuracy"], m["macro_f1"])
        if best is None or key > best["key"]:
            bad = 0 if (best is None or m["qwk"] > best["key"][0]) else bad + 1
            best = {"key": key, "epoch": ep, "metrics": m}
            torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, out_dir / f"{name}_best.pth")
        else:
            bad += 1
        if bad >= bcfg["patience"]:
            break
    total = time.perf_counter() - t0
    bm = best["metrics"]
    summary = {"model": name, "best_epoch": best["epoch"], "epochs_run": len(hist),
               **{k: bm[k] for k in ("qwk", "accuracy", "macro_f1", "weighted_f1", "macro_recall")},
               "params_m": sum(p.numel() for p in net.parameters()) / 1e6,
               "peak_gpu_gb": torch.cuda.max_memory_allocated() / 2**30, "total_runtime_sec": total,
               "avg_epoch_sec": total / len(hist), "confusion_matrix": bm["confusion_matrix"]}
    (out_dir / f"{name}_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    del net, opt
    torch.cuda.empty_cache()
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/experiment.yaml"))
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--epochs", type=int, help="override (smoke test)")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    bcfg = cfg["backbone_selection"]
    if a.epochs:
        bcfg["epochs"] = a.epochs
    out_dir = ROOT / cfg["results_dir"] / "backbone_selection"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_manifest(ROOT / cfg["manifest"], ROOT / cfg["cache_dir"])
    arr = load_array(df, ROOT / cfg["cache_dir"])
    tr, va = pooled_holdout(df, cfg["clients"], bcfg["val_ratio"], cfg["seed"])
    print(f"pooled train {len(tr)}, val {len(va)}", flush=True)
    rows = []
    for name in a.models or bcfg["models"]:
        f = out_dir / f"{name}_summary.json"
        s = json.loads(f.read_text(encoding="utf-8")) if f.exists() else run_model(name, cfg, bcfg, arr, tr, va, out_dir)
        rows.append({k: v for k, v in s.items() if k != "confusion_matrix"})
        pd.DataFrame(rows).sort_values("qwk", ascending=False).to_csv(out_dir / "backbone_selection_summary.csv", index=False)
    print(pd.DataFrame(rows).sort_values("qwk", ascending=False)[["model", "qwk", "accuracy", "macro_f1", "best_epoch", "total_runtime_sec"]].to_string(index=False))


if __name__ == "__main__":
    main()
