"""Five-fold federated training: centralized, FedAvg, FedProx, FedOpt (Adagrad/Adam/Yogi), and the
ordinal variants (shared cutpoints = ablation A, site cutpoints = FedRuler / ablation B).

One "round" = every participating site trains `local_epochs` on its own fold-train split, the server
aggregates the shared weights (sample-size weighted), and the pooled participating-site validation
QWK picks the best round (early stopping, patience 10). IDRiD is evaluated every round for monitoring
only; it never influences training or model selection.
"""
import copy
import gc
import json
import random
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from .data import Split, class_prior, load_array, load_manifest, site_folds
from .metrics import grade_metrics
from .model import Cutpoints, Net, ordinal_nll, ordinal_predict
from .posthoc import evaluate_external

ADAPTIVE = {"fedadagrad", "fedadam", "fedyogi"}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def weighted_average(states, sizes):
    tot = float(sum(sizes))
    out = OrderedDict()
    for k, ref in states[0].items():
        out[k] = sum(s[k] * (n / tot) for s, n in zip(states, sizes)) if torch.is_floating_point(ref) else ref.clone()
    return out


def server_state_init(weights, tau):
    return {"m": {k: torch.zeros_like(v) for k, v in weights.items() if torch.is_floating_point(v)},
            "v": {k: torch.full_like(v, tau * tau) for k, v in weights.items() if torch.is_floating_point(v)}}


def adaptive_update(global_w, avg_w, st, method, lr, beta1, beta2, tau):
    """Reddi et al. (2021) FedAdagrad / FedAdam / FedYogi server step on the pseudo-gradient."""
    new = OrderedDict()
    for k, g in global_w.items():
        if not torch.is_floating_point(g):
            new[k] = avg_w[k].clone()
            continue
        d = avg_w[k] - g
        m, v = st["m"][k], st["v"][k]
        m.mul_(beta1).add_(d, alpha=1 - beta1)
        d2 = d.pow(2)
        if method == "fedadagrad":
            v.add_(d2)
        elif method == "fedadam":
            v.mul_(beta2).add_(d2, alpha=1 - beta2)
        else:  # fedyogi
            v.addcmul_(torch.sign(v - d2), d2, value=-(1 - beta2))
        new[k] = g + lr * m / (v.sqrt() + tau)
    return new


def train_epoch(net, cut, split, opt, scaler, dev, loss_kind, bs, gen, prox=None):
    net.train()
    tot, n = 0.0, 0
    for x, y in split.batches(bs, dev, train=True, gen=gen):
        opt.zero_grad(set_to_none=True)
        with autocast("cuda"):
            out = net(x)
        loss = F.cross_entropy(out.float(), y) if loss_kind == "ce" else ordinal_nll(out, cut(), y)
        if prox is not None:
            mu, gparams = prox
            loss = loss + (mu / 2) * sum(((p - g) ** 2).sum() for p, g in zip(net.parameters(), gparams))
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        tot += loss.item() * len(y)
        n += len(y)
    return tot / max(n, 1)


@torch.no_grad()
def predict(net, split, dev, bs=64):
    net.eval()
    outs = []
    for x, _ in split.batches(bs, dev):
        with autocast("cuda"):
            outs.append(net(x).float().cpu())
    return torch.cat(outs), split.labels


def to_pred(out, loss_kind, theta=None):
    return out.argmax(1).numpy() if loss_kind == "ce" else ordinal_predict(out, torch.as_tensor(theta)).numpy()


def make_opt(net, cut, lr, wd):
    groups = [{"params": net.parameters(), "weight_decay": wd}]
    if cut is not None:
        groups.append({"params": cut.parameters(), "weight_decay": 0.0})
    return torch.optim.AdamW(groups, lr=lr)


def run_fold(cfg, method, fold, root, max_rounds=None, limit=None):
    mcfg = cfg["methods"][method]
    loss_kind = mcfg["loss"]
    cut_mode = mcfg.get("cutpoints")
    tcfg = cfg["training"]
    out_dir = Path(root) / cfg["results_dir"] / method / f"fold_{fold + 1}"
    if (out_dir / "summary.json").exists():
        print(f"[skip] {method} fold {fold + 1} already finished", flush=True)
        return json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg["seed"])
    dev = "cuda"
    torch.backends.cudnn.benchmark = True

    df = load_manifest(Path(root) / cfg["manifest"], Path(root) / cfg["cache_dir"])
    arr = load_array(df, Path(root) / cfg["cache_dir"])
    bs = tcfg["batch_size"]
    gen = torch.Generator()
    gen.manual_seed(cfg["seed"] + fold)
    sites, site_dfs = [], []
    for i, s in enumerate(cfg["clients"]):
        tr, va = site_folds(df[df["dataset"] == s].reset_index(drop=True), cfg["cv"]["n_splits"], cfg["seed"])[fold]
        if limit:
            tr, va = tr.sample(min(limit, len(tr)), random_state=0), va.sample(min(limit // 4, len(va)), random_state=0)
        site_dfs.append(tr)
        sites.append({"name": s, "n": len(tr), "prior": class_prior(tr["label"]),
                      "train": Split(arr, tr, s), "val": Split(arr, va, s)})
        print(f"[{s}] fold {fold + 1}: train {len(tr)}, val {len(va)}", flush=True)
    unseen_df = df[df["dataset"] == cfg["unseen"]]
    unseen_dl = Split(arr, unseen_df, cfg["unseen"])
    sizes = [s["n"] for s in sites]
    train_prior = sum(s["prior"] * s["n"] for s in sites) / sum(sizes)

    name = cfg["model"]["name"]
    gnet = Net(name, loss_kind, pretrained=cfg["model"]["pretrained"]).to(dev)
    lnet = Net(name, loss_kind, pretrained=False).to(dev)
    scaler = GradScaler("cuda")
    lr, wd = tcfg["lr"], tcfg["weight_decay"]
    ordinal = loss_kind == "ordinal"
    shared_cut = Cutpoints().to(dev) if ordinal and cut_mode == "shared" else None
    site_cuts = {s["name"]: Cutpoints().to(dev) for s in sites} if ordinal and cut_mode == "site" else {}
    lcut = Cutpoints().to(dev) if ordinal else None
    srv = mcfg.get("server", {})
    sstate = server_state_init(gnet.state_dict(), srv["tau"]) if method in ADAPTIVE else None

    if method == "centralized":
        central = Split(arr, pd.concat(site_dfs).reset_index(drop=True), "pooled")

    def theta_of(site_name):
        if not ordinal:
            return None
        c = shared_cut if shared_cut is not None else site_cuts[site_name]
        return c().detach().cpu()

    def mean_theta():
        if not ordinal:
            return None
        if shared_cut is not None:
            return shared_cut().detach().cpu()
        return sum(site_cuts[s["name"]]().detach().cpu() * s["n"] for s in sites) / sum(sizes)

    rounds = max_rounds or tcfg["rounds"]
    best = {"key": (-1e9, -1e9, -1e9), "round": 0}
    bad, hist, t0 = 0, [], time.perf_counter()
    for rnd in range(1, rounds + 1):
        tr0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        losses = []
        if method == "centralized":
            opt = make_opt(gnet, None, lr, wd)
            for _ in range(tcfg["local_epochs"]):
                losses.append(train_epoch(gnet, None, central, opt, scaler, dev, loss_kind, bs, gen))
            del opt
        else:
            gw = OrderedDict((k, v.detach().clone()) for k, v in gnet.state_dict().items())
            states, cuts = [], []
            for s in sites:
                lnet.load_state_dict(gw)
                if ordinal:
                    lcut.load_state_dict((shared_cut or site_cuts[s["name"]]).state_dict())
                opt = make_opt(lnet, lcut, lr, wd)
                prox = (mcfg["mu"], [p.detach().clone() for p in gnet.parameters()]) if method == "fedprox" else None
                for _ in range(tcfg["local_epochs"]):
                    losses.append(train_epoch(lnet, lcut, s["train"], opt, scaler, dev, loss_kind, bs, gen, prox))
                states.append(OrderedDict((k, v.detach().clone()) for k, v in lnet.state_dict().items()))
                if ordinal:
                    cuts.append(lcut().detach().clone())
                    if cut_mode == "site":
                        site_cuts[s["name"]].load_state_dict(lcut.state_dict())
                del opt, prox
            avg = weighted_average(states, sizes)
            if method in ADAPTIVE:
                avg = adaptive_update(gw, avg, sstate, method, srv["lr"], srv.get("beta1", 0.9), srv.get("beta2", 0.99), srv["tau"])
            gnet.load_state_dict(avg)
            if shared_cut is not None:
                shared_cut.set_theta(sum(c * n for c, n in zip(cuts, sizes)) / sum(sizes))
            del states, gw, avg
        train_time = time.perf_counter() - tr0

        # pooled validation of participating sites (model selection)
        ys, ps, per_site = [], [], {}
        for s in sites:
            out, y = predict(gnet, s["val"], dev)
            p = to_pred(out, loss_kind, theta_of(s["name"]))
            per_site[s["name"]] = grade_metrics(y, p)["qwk"]
            ys.append(y)
            ps.append(p)
        val = grade_metrics(np.concatenate(ys), np.concatenate(ps))
        uo, uy = predict(gnet, unseen_dl, dev)
        unseen = grade_metrics(uy, to_pred(uo, loss_kind, mean_theta()))
        rt = time.perf_counter() - tr0
        row = {"round": rnd, "train_loss": float(np.mean(losses)), **{f"val_{k}": v for k, v in val.items() if k != "confusion_matrix"},
               **{f"val_qwk_{k}": v for k, v in per_site.items()},
               **{f"unseen_{k}": v for k, v in unseen.items() if k != "confusion_matrix"},
               "train_time_sec": train_time, "round_time_sec": rt, "peak_gpu_gb": torch.cuda.max_memory_allocated() / 2**30}
        if ordinal:
            row["theta_mean"] = [round(float(t), 4) for t in mean_theta()]
            if site_cuts:
                row.update({f"theta_{k}": [round(float(t), 4) for t in c().detach().cpu()] for k, c in site_cuts.items()})
        hist.append(row)
        pd.DataFrame(hist).to_csv(out_dir / "history.csv", index=False)
        print(f"[{method} f{fold + 1} r{rnd}] loss {row['train_loss']:.4f} | val QWK {val['qwk']:.4f} acc {val['accuracy']:.4f} "
              f"| IDRiD QWK {unseen['qwk']:.4f} | {rt:.0f}s", flush=True)

        key = (val["qwk"], val["accuracy"], val["macro_f1"])
        if key > best["key"]:
            improved_qwk = val["qwk"] > best["key"][0]
            best = {"key": key, "round": rnd}
            ck = {"net": {k: v.detach().cpu() for k, v in gnet.state_dict().items()}, "round": rnd, "method": method,
                  "fold": fold + 1, "model": name, "loss": loss_kind, "train_prior": train_prior.tolist(),
                  "site_sizes": dict(zip(cfg["clients"], sizes))}
            if ordinal:
                ck["theta_mean"] = mean_theta().tolist()
                ck["theta_site"] = {s["name"]: theta_of(s["name"]).tolist() for s in sites}
            torch.save(ck, out_dir / "best.pth")
            bad = 0 if improved_qwk else bad + 1
        else:
            bad += 1
        if bad >= tcfg["patience"]:
            print(f"[early stop] round {rnd}", flush=True)
            break
        gc.collect()

    total = time.perf_counter() - t0
    ck = torch.load(out_dir / "best.pth", weights_only=False)
    gnet.load_state_dict(ck["net"])
    ext = evaluate_external(gnet, ck, df, arr, cfg, dev, save_dir=out_dir)
    summary = {"method": method, "fold": fold + 1, "best_round": ck["round"], "rounds_run": len(hist),
               "val": {k: hist[ck["round"] - 1][f"val_{k}"] for k in ("qwk", "accuracy", "macro_f1", "weighted_f1", "macro_recall")},
               "external": ext, "total_runtime_sec": total, "avg_round_sec": total / len(hist)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    del gnet, lnet
    gc.collect()
    torch.cuda.empty_cache()
    return summary
