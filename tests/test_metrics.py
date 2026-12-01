import numpy as np

from ccp.metrics import best_permutation, intervention_target_accuracy, mcc, r2_linear


def test_mcc_is_one_for_permuted_scaled_latents():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(500, 4))
    h = z[:, [2, 0, 3, 1]] * np.array([3.0, -1.0, 0.5, 2.0])
    score, perm = mcc(z, h)
    assert score > 0.999
    assert list(perm) == [1, 3, 0, 2]


def test_mcc_low_for_independent_noise():
    rng = np.random.default_rng(1)
    assert mcc(rng.normal(size=(2000, 3)), rng.normal(size=(2000, 3)))[0] < 0.1


def test_r2_high_for_linear_mixture_but_mcc_lower():
    rng = np.random.default_rng(2)
    z = rng.normal(size=(2000, 3))
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    h = z @ Q
    assert r2_linear(z, h) > 0.999
    assert mcc(z, h)[0] < 0.95


def test_best_permutation_exact():
    C = np.array([[0.1, 0.9, 0.0], [0.8, 0.2, 0.1], [0.0, 0.1, 0.7]])
    assert list(best_permutation(C)) == [1, 0, 2]


def test_target_accuracy_with_true_latents():
    rng = np.random.default_rng(3)
    z0 = rng.normal(size=(1000, 2))
    z1 = z0.copy(); z1[:, 1] += 3.0
    z = np.r_[z0, z1]
    env = np.r_[np.zeros(1000, int), np.ones(1000, int)]
    assert intervention_target_accuracy(z, z, env, [(), (1,)]) == 1.0
