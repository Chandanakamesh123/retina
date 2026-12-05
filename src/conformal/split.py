"""Split conformal prediction for classification, with optional per-class alphas."""
import math
import numpy as np


def _quantile(scores, alpha):
    n = len(scores)
    if n == 0:
        return np.inf
    k = math.ceil((n + 1) * (1 - alpha))
    return np.inf if k > n else float(np.sort(scores)[k - 1])


class SplitConformal:
    def __init__(self, alpha=0.1, class_conditional=False, alpha_per_class=None):
        self.alpha = alpha
        self.class_conditional = class_conditional
        self.alpha_per_class = alpha_per_class or {}   # {class_index: alpha}
        self.q_ = None

    def fit(self, probs_cal, y_cal):
        probs_cal, y_cal = np.asarray(probs_cal), np.asarray(y_cal)
        C = probs_cal.shape[1]
        scores = 1.0 - probs_cal[np.arange(len(y_cal)), y_cal]
        if self.class_conditional:
            self.q_ = np.array([_quantile(scores[y_cal == c],
                                          self.alpha_per_class.get(c, self.alpha))
                                for c in range(C)])
        else:
            self.q_ = np.full(C, _quantile(scores, self.alpha))
        return self

    def predict_sets(self, probs):
        """Boolean (N, C) matrix: True where class is in the prediction set."""
        return (1.0 - np.asarray(probs)) <= self.q_[None, :]

    @staticmethod
    def coverage(sets, y):
        return float(sets[np.arange(len(y)), np.asarray(y)].mean())
