import numpy as np
from src.explain.faithfulness import deletion_auc, insertion_auc, pointing_game
from src.explain.stability import instability_score


def test_good_saliency_beats_bad():
    img = np.ones((16, 16, 1))
    fn = lambda x: x[:8, :8].mean()
    good = np.zeros((16, 16)); good[:8, :8] = 1
    bad = np.zeros((16, 16)); bad[8:, 8:] = 1
    assert deletion_auc(fn, img, good) < deletion_auc(fn, img, bad)
    assert insertion_auc(fn, img, good) > insertion_auc(fn, img, bad)


def test_pointing_game():
    s = np.zeros((8, 8)); s[2, 3] = 1
    m = np.zeros((8, 8), bool); m[1:4, 2:5] = True
    assert pointing_game(s, m) and not pointing_game(s, ~m)


def test_instability():
    a = np.zeros((8, 8)); a[0, 0] = 1
    b = np.zeros((8, 8)); b[7, 7] = 1
    assert instability_score([a, a, a]) == 0 < instability_score([a, b])
