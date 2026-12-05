"""Selective prediction: keep the most certain cases, report accuracy on them."""
import numpy as np


def selective_accuracy(probs, labels, uncertainty, coverage=0.8):
    order = np.argsort(uncertainty, kind="stable")
    k = max(1, int(round(coverage * len(order))))
    keep = order[:k]
    return float((np.asarray(probs)[keep].argmax(1) == np.asarray(labels)[keep]).mean())


def risk_coverage_curve(probs, labels, uncertainty, n_points=20):
    covs = np.linspace(1.0 / n_points, 1.0, n_points)
    risks = [1.0 - selective_accuracy(probs, labels, uncertainty, c) for c in covs]
    return covs, np.array(risks)
