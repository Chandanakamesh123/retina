"""Faithfulness metrics for saliency maps (model-agnostic)."""
import numpy as np


def _auc(y):
    y = np.asarray(y, dtype=np.float64)
    x = np.linspace(0, 1, len(y))
    return float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(x)))


def _order(saliency):
    return np.argsort(-saliency.ravel(), kind="stable")


def deletion_auc(predict_fn, image, saliency, steps=20, baseline=0.0):
    """Remove most-salient pixels first. LOWER is better (score drops fast)."""
    H, W = saliency.shape
    idx, scores = _order(saliency), []
    for f in np.linspace(0, 1, steps + 1):
        img = image.copy().astype(np.float64)
        flat_mask = np.zeros(H * W, bool)
        flat_mask[idx[: int(round(f * H * W))]] = True
        img[flat_mask.reshape(H, W)] = baseline
        scores.append(float(predict_fn(img)))
    return _auc(scores)


def insertion_auc(predict_fn, image, saliency, steps=20, baseline=0.0):
    """Reveal most-salient pixels first. HIGHER is better."""
    H, W = saliency.shape
    idx, scores = _order(saliency), []
    for f in np.linspace(0, 1, steps + 1):
        img = np.full(image.shape, baseline, dtype=np.float64)
        flat_mask = np.zeros(H * W, bool)
        flat_mask[idx[: int(round(f * H * W))]] = True
        m = flat_mask.reshape(H, W)
        img[m] = image[m]
        scores.append(float(predict_fn(img)))
    return _auc(scores)


def pointing_game(saliency, lesion_mask):
    """True if the saliency maximum lands inside the expert lesion mask."""
    y, x = np.unravel_index(np.argmax(saliency), saliency.shape)
    return bool(lesion_mask[y, x])
