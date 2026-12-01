import numpy as np

from ccp.data import SCMConfig, generate
from ccp.models import MLP, PCA, TCL, InterventionalContrastive


def _numgrad(f, P, i, e=1e-6):
    old = P[i]
    P[i] = old + e; a = f()
    P[i] = old - e; b = f()
    P[i] = old
    return (a - b) / (2 * e)


def test_mlp_gradients():
    rng = np.random.default_rng(0)
    m = MLP([5, 7, 3], rng)
    x, w = rng.normal(size=(4, 5)), rng.normal(size=(4, 3))
    _, cache = m.forward(x)
    g = m.backward(w, cache)
    loss = lambda: float((m.forward(x)[0] * w).sum())
    for k, P in m.params.items():
        i = tuple(0 for _ in P.shape)
        assert np.isclose(g[k][i], _numgrad(loss, P, i), rtol=1e-4, atol=1e-7)


def test_interventional_contrastive_gradients():
    rng = np.random.default_rng(1)
    m = InterventionalContrastive(3, seed=1)
    E, nb = 2, 4
    m.enc = MLP([6, 5, 3], rng)
    m._init_head(E)
    for k in m.enc.params:
        m.enc.params[k] += rng.normal(scale=0.3, size=m.enc.params[k].shape)
    xb = rng.normal(size=(nb * (E + 1), 6))
    _, g = m.loss_and_grads(xb, nb, E)
    loss = lambda: m.loss_and_grads(xb, nb, E)[0]
    for k, P in m.enc.params.items():
        for _ in range(3):
            i = tuple(int(rng.integers(0, s)) for s in P.shape)
            if k == "v" and i[0] == i[1]:
                continue
            assert np.isclose(g[k][i], _numgrad(loss, P, i), rtol=1e-4, atol=1e-8), k


def test_models_fit_and_transform_shapes():
    data = generate(SCMConfig(d=3, D=8, n_per_segment=200, seed=0, interventions_per_node=1))
    for cls in (PCA, TCL, InterventionalContrastive):
        kw = {} if cls is PCA else {"steps": 20, "batch": 32}
        h = cls(3, **kw).fit(data["x"], data["env"]).transform(data["x"])
        assert h.shape == (len(data["x"]), 3)
        assert np.isfinite(h).all()


def test_contrastive_loss_decreases():
    data = generate(SCMConfig(d=3, D=8, n_per_segment=500, seed=0, interventions_per_node=1))
    m = InterventionalContrastive(3, steps=300, batch=128, seed=0).fit(data["x"], data["env"])
    assert np.mean(m.losses[-50:]) < np.mean(m.losses[:50]) - 0.05
