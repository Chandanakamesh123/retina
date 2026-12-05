import numpy as np
from src.uncertainty.decompose import decompose
from src.uncertainty.calibration import ece, fit_temperature, softmax
from src.uncertainty.selective import selective_accuracy
from src.uncertainty.ood import energy_score


def test_identical_members_have_zero_epistemic():
    p = np.tile(np.array([[0.7, 0.2, 0.1]]), (5, 4, 1))
    u = decompose(p)
    assert np.allclose(u["epistemic"], 0, atol=1e-9)
    assert (u["aleatoric"] > 0.5).all()


def test_confident_disagreement_is_epistemic():
    a = np.array([[0.999, 0.0005, 0.0005]]); b = np.array([[0.0005, 0.999, 0.0005]])
    u = decompose(np.stack([a, b, a, b]))
    assert u["epistemic"][0] > 0.5 and u["aleatoric"][0] < 0.05


def test_temperature_recovers_overconfidence():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 2, (20000, 3))
    p = softmax(z)
    y = np.array([rng.choice(3, p=pi) for pi in p])
    t = fit_temperature(3 * z, y)
    assert 2.3 < t < 3.7
    assert ece(softmax(3 * z / t), y) < ece(softmax(3 * z), y)


def test_selective_accuracy_oracle():
    n = 1000
    y = np.zeros(n, int)
    wrong = np.arange(n) % 5 == 0
    probs = np.where(wrong[:, None], [0.0, 1.0], [1.0, 0.0])
    assert selective_accuracy(probs, y, wrong.astype(float), 0.8) == 1.0


def test_energy_lower_for_confident_logits():
    assert energy_score(np.array([[10.0, 0, 0]]))[0] < energy_score(np.array([[0.1, 0, 0]]))[0]
