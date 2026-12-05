"""Explanation stability across ensemble members (explanation-uncertainty link)."""
import numpy as np


def _norm(m):
    m = m - m.min()
    return m / (m.max() + 1e-12)


def saliency_variance(maps):
    """maps: (M, H, W) saliency maps from M members -> per-pixel variance map."""
    return np.var(np.stack([_norm(m) for m in maps]), axis=0)


def instability_score(maps):
    """Higher = ensemble members disagree on where the evidence is."""
    return float(saliency_variance(maps).mean())
