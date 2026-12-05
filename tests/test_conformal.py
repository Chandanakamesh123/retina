import numpy as np
from src.conformal.split import SplitConformal
from src.conformal.triage import triage, Tier
from src.uncertainty.calibration import softmax

NAMES = ["Normal", "DR", "PDR"]


def _data(n, seed):
    rng = np.random.default_rng(seed)
    p = softmax(rng.normal(0, 2, (n, 3)))
    y = np.array([rng.choice(3, p=pi) for pi in p])
    return p, y


def test_marginal_coverage():
    pc, yc = _data(5000, 0); pt, yt = _data(5000, 1)
    sc = SplitConformal(alpha=0.1).fit(pc, yc)
    assert SplitConformal.coverage(sc.predict_sets(pt), yt) >= 0.88


def test_class_conditional_coverage_and_stricter_class():
    pc, yc = _data(20000, 0); pt, yt = _data(20000, 1)
    sc = SplitConformal(alpha=0.1, class_conditional=True, alpha_per_class={2: 0.02}).fit(pc, yc)
    sets = sc.predict_sets(pt)
    for c, target in [(0, 0.9), (1, 0.9), (2, 0.98)]:
        m = yt == c
        assert sets[m, c].mean() >= target - 0.03


def test_triage_rules():
    assert triage(False, 0.0, 0.0, [1, 0, 0], NAMES, ["PDR"], "Normal")[0] == Tier.RECAPTURE
    assert triage(True, 0.1, 0.0, [0, 1, 1], NAMES, ["PDR"], "Normal")[0] == Tier.URGENT
    assert triage(True, 0.1, 0.0, [1, 0, 0], NAMES, ["PDR"], "Normal")[0] == Tier.RESCREEN
    assert triage(True, 0.1, 0.5, [0, 1, 0], NAMES, ["PDR"], "Normal")[0] == Tier.ROUTINE
