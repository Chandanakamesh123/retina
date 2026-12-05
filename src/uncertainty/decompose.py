"""Aleatoric / epistemic decomposition from an ensemble of predictions.

total     = H( mean_m p_m )              predictive entropy
aleatoric = mean_m H( p_m )              expected entropy (data noise)
epistemic = total - aleatoric            mutual information (model disagreement)
"""
import numpy as np

EPS = 1e-12


def entropy(p, axis=-1):
    return -np.sum(p * np.log(p + EPS), axis=axis)


def decompose(probs):
    """probs: (M, N, C) softmax outputs of M ensemble members."""
    probs = np.asarray(probs, dtype=np.float64)
    mean = probs.mean(axis=0)
    total = entropy(mean)
    aleatoric = entropy(probs).mean(axis=0)
    epistemic = np.maximum(total - aleatoric, 0.0)
    return {"mean_probs": mean, "total": total,
            "aleatoric": aleatoric, "epistemic": epistemic}


def _bin_entropy(p):
    return -(p * np.log(p + EPS) + (1 - p) * np.log(1 - p + EPS))


def decompose_binary(probs):
    """Multi-label version. probs: (M, N, L) sigmoid outputs -> (N, L) arrays."""
    probs = np.asarray(probs, dtype=np.float64)
    mean = probs.mean(axis=0)
    total = _bin_entropy(mean)
    aleatoric = _bin_entropy(probs).mean(axis=0)
    epistemic = np.maximum(total - aleatoric, 0.0)
    return {"mean_probs": mean, "total": total,
            "aleatoric": aleatoric, "epistemic": epistemic}
