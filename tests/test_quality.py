import numpy as np
from src.quality.gate import assess_quality


def _fundus(fill):
    yy, xx = np.mgrid[:128, :128]
    circle = (yy - 64) ** 2 + (xx - 64) ** 2 < 60 ** 2
    img = np.zeros((128, 128, 3))
    img[circle] = fill(circle.sum())
    return img


def test_sharp_image_passes():
    rng = np.random.default_rng(0)
    assert assess_quality(_fundus(lambda n: rng.uniform(60, 200, (n, 3)))).passed


def test_blurry_image_fails():
    r = assess_quality(_fundus(lambda n: np.full((n, 3), 120.0)))
    assert not r.passed and "blurry / out of focus" in r.reasons


def test_dark_image_fails():
    rng = np.random.default_rng(0)
    r = assess_quality(_fundus(lambda n: rng.uniform(11, 20, (n, 3))))
    assert "poor illumination" in r.reasons
