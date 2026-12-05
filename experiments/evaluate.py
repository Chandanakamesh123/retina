"""Evaluate saved ensemble predictions and print a markdown results row.

Input .npz: probs (M, N, C), labels (N,), and optionally cal_probs (M, Nc, C),
cal_labels (Nc,) for conformal calibration.
Usage: python experiments/evaluate.py preds.npz --name "+ Conformal triage"
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.uncertainty.decompose import decompose
from src.uncertainty.calibration import ece
from src.uncertainty.selective import selective_accuracy
from src.conformal.split import SplitConformal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz"); ap.add_argument("--name", default="variant")
    ap.add_argument("--alpha", type=float, default=0.1)
    a = ap.parse_args()
    d = np.load(a.npz)
    u = decompose(d["probs"]); p, y = u["mean_probs"], d["labels"]
    row = {"acc": float((p.argmax(1) == y).mean()), "ece": ece(p, y),
           "sel_acc@80": selective_accuracy(p, y, u["total"], 0.8)}
    if "cal_probs" in d:
        cp = d["cal_probs"].mean(0)
        sc = SplitConformal(a.alpha, class_conditional=True).fit(cp, d["cal_labels"])
        sets = sc.predict_sets(p)
        row["coverage"] = SplitConformal.coverage(sets, y)
        row["avg_set_size"] = float(sets.sum(1).mean())
    print("| Variant | " + " | ".join(row) + " |")
    print("|---|" + "---|" * len(row))
    print(f"| {a.name} | " + " | ".join(f"{v:.3f}" for v in row.values()) + " |")


if __name__ == "__main__":
    main()
