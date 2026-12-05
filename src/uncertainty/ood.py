"""Out-of-distribution scores."""
import numpy as np


def energy_score(logits, T=1.0):
    """Higher = more likely OOD. Energy = -T * logsumexp(logits / T)."""
    z = np.asarray(logits, dtype=np.float64) / T
    m = z.max(axis=-1, keepdims=True)
    lse = (m + np.log(np.exp(z - m).sum(axis=-1, keepdims=True))).squeeze(-1)
    return -T * lse


def pick_threshold(id_scores, tpr=0.95):
    """Threshold keeping `tpr` of in-distribution samples (flag the rest as OOD)."""
    return float(np.quantile(id_scores, tpr))
