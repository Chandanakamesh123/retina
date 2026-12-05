"""Calibration: ECE and temperature scaling."""
import numpy as np


def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def ece(probs, labels, n_bins=15):
    probs = np.asarray(probs)
    conf = probs.max(1)
    acc = (probs.argmax(1) == np.asarray(labels)).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(total)


def fit_temperature(logits, labels, grid=np.arange(0.5, 6.0, 0.05)):
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels)
    best_t, best_nll = 1.0, np.inf
    for t in grid:
        p = softmax(logits / t)
        nll = -np.log(p[np.arange(len(labels)), labels] + 1e-12).mean()
        if nll < best_nll:
            best_t, best_nll = float(t), nll
    return best_t
