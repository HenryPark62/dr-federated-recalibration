"""Grading metrics, Saerens EM prior estimation, and quantile cutpoint recalibration."""
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, recall_score


def grade_metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return {
        "qwk": float(cohen_kappa_score(y, p, weights="quadratic")),
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, average="macro", labels=list(range(5)), zero_division=0)),
        "weighted_f1": float(f1_score(y, p, average="weighted", labels=list(range(5)), zero_division=0)),
        "macro_recall": float(recall_score(y, p, average="macro", labels=list(range(5)), zero_division=0)),
        "ref_sens": float(((p >= 2) & (y >= 2)).sum() / max((y >= 2).sum(), 1)),   # referable DR (grade >= 2)
        "ref_spec": float(((p < 2) & (y < 2)).sum() / max((y < 2).sum(), 1)),
        "confusion_matrix": confusion_matrix(y, p, labels=list(range(5))).tolist(),
    }


def referable_auc(score, y):
    """AUC of a 1-D severity score for referable DR (grade >= 2); threshold-free, so unaffected by recalibration."""
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(np.asarray(y) >= 2, score))


def em_prior(probs, prior_src, max_iter=1000, tol=1e-6):
    """Saerens et al. (2002): estimate the target class prior from posteriors computed under prior_src.

    Returns (pi_hat, adjusted_posteriors). Uses predictions only, never labels.
    """
    probs = np.asarray(probs, dtype=np.float64)
    prior_src = np.clip(np.asarray(prior_src, dtype=np.float64), 1e-8, None)
    pi = prior_src.copy()
    for _ in range(max_iter):
        w = probs * (pi / prior_src)[None, :]
        w /= w.sum(1, keepdims=True)
        new = w.mean(0)
        if np.abs(new - pi).max() < tol:
            pi = new
            break
        pi = new
    w = probs * (pi / prior_src)[None, :]
    return pi, w / w.sum(1, keepdims=True)


def quantile_cutpoints(scores, prior):
    """theta_j = Q_f(pi_0 + ... + pi_j), j = 0..3: cut the sorted scores at the given class proportions."""
    q = np.clip(np.cumsum(np.asarray(prior, dtype=np.float64))[:4], 0.0, 1.0)
    return np.quantile(np.asarray(scores, dtype=np.float64), q)


def predict_with_cutpoints(scores, theta):
    return (np.asarray(scores)[:, None] > np.asarray(theta)[None, :]).sum(1)


def spearman(scores, y):
    return float(spearmanr(scores, y).correlation)
