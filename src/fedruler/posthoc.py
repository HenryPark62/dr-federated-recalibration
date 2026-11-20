"""External-site evaluation of a selected checkpoint (IDRiD, plus DeepDRiD if present).

Every variant is computed from the raw model outputs, so it can be redone without the GPU
(scripts/07_recompute_posthoc.py reads the saved outputs_<site>.npz).

CE models:
  raw                  argmax of the softmax
  em                   label-shift correction with a label-free Saerens EM prior
  fewlabel_n<N>        label-shift correction with the prior from N labelled new-site images
  score_fewlabel_n<N>  expected grade sum_j j*p_j used as a 1-D score, then the same quantile cutpoints as the
                       ordinal models (control: is the gain from ordinal training or from the recalibration step?)
  score_oracle         expected grade with the true prior (upper bound)
Ordinal models:
  raw            cutpoints carried over from training (shared, or the size-weighted mean of the site cutpoints)
  em             label-free EM prior -> cutpoints at the score quantiles
  fewlabel_n<N>  prior from N labelled new-site images -> cutpoints at the score quantiles of all new-site images
  oracle         true prior -> score quantiles (upper bound, uses every label)

res["ranking"] holds threshold-free ranking quality of the 1-D score (ordinal f, or the CE expected grade):
Spearman with the grade and AUC for referable DR (grade >= 2).

Few-label variants are scored on the images not drawn for labelling and averaged over `repeats` random draws.
The draws depend only on (seed, site, N), so every method and fold sees the same labelled images.
"""
import zlib

import numpy as np
import torch

from .data import Split, class_prior
from .metrics import em_prior, grade_metrics, predict_with_cutpoints, quantile_cutpoints, referable_auc, spearman
from .model import class_probs

SCALARS = ("qwk", "accuracy", "macro_f1", "weighted_f1", "macro_recall", "ref_sens", "ref_spec")
DEFAULT_POSTHOC = {"few_label_n": [20, 50, 100], "main_n": 50, "repeats": 200, "prior_smoothing": 0.5}


@torch.no_grad()
def model_outputs(net, split, dev, bs=64):
    net.eval()
    outs = []
    for x, _ in split.batches(bs, dev):
        with torch.amp.autocast("cuda"):
            outs.append(net(x).float().cpu())
    return torch.cat(outs), split.labels


def few_label_draws(n_total, n, repeats, seed, site):
    """Yield (labelled idx, remaining idx); identical for every method/fold given (seed, site, n)."""
    rng = np.random.default_rng([seed, zlib.crc32(site.encode()), n])
    for _ in range(repeats):
        idx = rng.choice(n_total, n, replace=False)
        mask = np.ones(n_total, bool)
        mask[idx] = False
        yield idx, np.flatnonzero(mask)


def labelled_prior(y_lab, smoothing, k=5):
    c = np.bincount(y_lab, minlength=k).astype(np.float64) + smoothing
    return c / c.sum()


def averaged(results):
    """Mean of each scalar metric over draws, plus the spread of QWK across draws."""
    out = {k: float(np.mean([r[k] for r in results])) for k in SCALARS}
    out["qwk_sd_draws"] = float(np.std([r["qwk"] for r in results]))
    return out


def external_variants(out, y, ck, site, seed, pcfg=None):
    pcfg = {**DEFAULT_POSTHOC, **(pcfg or {})}
    out = torch.as_tensor(out).float()
    y = np.asarray(y)
    prior_src = np.asarray(ck["train_prior"])
    true_prior = class_prior(y)
    res = {"n": int(len(y)), "true_prior": true_prior.tolist(), "main_n": pcfg["main_n"]}

    if ck["loss"] == "ce":
        probs = torch.softmax(out, 1).double().numpy()
        res["raw"] = grade_metrics(y, probs.argmax(1))
        pi, adj = em_prior(probs, prior_src)
        res["em"] = grade_metrics(y, adj.argmax(1))
        res["em"].update(prior_hat=pi.tolist(), prior_l1=float(np.abs(pi - true_prior).sum()))

        def predict(idx_lab, rest):
            pr = labelled_prior(y[idx_lab], pcfg["prior_smoothing"])
            return (probs[rest] * (pr / prior_src)[None, :]).argmax(1)

        f = probs @ np.arange(probs.shape[1], dtype=np.float64)  # expected grade as a 1-D score
        res["score_oracle"] = grade_metrics(y, predict_with_cutpoints(f, quantile_cutpoints(f, true_prior)))
        predictors = {"fewlabel": predict, "score_fewlabel": quantile_predict(f, y, pcfg)}
    else:
        f = out.numpy().astype(np.float64)
        theta = np.asarray(ck["theta_mean"])
        res["spearman"] = spearman(f, y)
        res["raw"] = grade_metrics(y, predict_with_cutpoints(f, theta))
        res["raw"]["theta"] = theta.tolist()
        probs = class_probs(torch.as_tensor(f), torch.as_tensor(theta)).numpy()
        pi, _ = em_prior(probs, prior_src)
        th = quantile_cutpoints(f, pi)
        res["em"] = grade_metrics(y, predict_with_cutpoints(f, th))
        res["em"].update(prior_hat=pi.tolist(), prior_l1=float(np.abs(pi - true_prior).sum()), theta=th.tolist())
        th_o = quantile_cutpoints(f, true_prior)
        res["oracle"] = grade_metrics(y, predict_with_cutpoints(f, th_o))
        res["oracle"]["theta"] = th_o.tolist()

        predictors = {"fewlabel": quantile_predict(f, y, pcfg)}
    res["ranking"] = {"spearman": spearman(f, y), "auc_referable": referable_auc(f, y)}

    for n in pcfg["few_label_n"]:
        if n >= len(y):
            continue
        for name, predict in predictors.items():
            draws = [grade_metrics(y[rest], predict(idx, rest))
                     for idx, rest in few_label_draws(len(y), n, pcfg["repeats"], seed, site)]
            res[f"{name}_n{n}"] = {**averaged(draws), "n_labelled": n, "repeats": pcfg["repeats"]}
    return res


def quantile_predict(f, y, pcfg):
    """Prior from the labelled images -> cutpoints at the score quantiles of all new-site images -> grades of the rest."""
    def predict(idx_lab, rest):
        th = quantile_cutpoints(f, labelled_prior(y[idx_lab], pcfg["prior_smoothing"]))
        return predict_with_cutpoints(f[rest], th)
    return predict


def evaluate_external(net, ck, df, arr, cfg, dev, save_dir=None):
    out = {}
    for name in [cfg["unseen"], cfg.get("extra_unseen")]:
        if not name:
            continue
        d = df[df["dataset"] == name]
        if len(d) == 0:
            continue
        o, y = model_outputs(net, Split(arr, d, name), dev)
        out[name] = external_variants(o, y, ck, name, cfg["seed"], cfg.get("posthoc"))
        if save_dir is not None:  # raw outputs kept so analyses can be redone without the GPU
            np.savez_compressed(f"{save_dir}/outputs_{name}.npz", out=o.numpy(), y=y, path=d["image_path"].to_numpy())
    return out
