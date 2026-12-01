"""Representation learners, written in plain NumPy (no deep-learning framework needed).

* PCA                         – linear baseline.
* TCL (segment contrastive)   – time-contrastive learning (Hyvarinen & Morioka, 2016):
                                classify which segment/environment a sample came from.
* InterventionalContrastive    – in the spirit of Buchholz et al. (2023): for every
                                interventional environment, a logistic classifier separates
                                observational from interventional samples, with a log-odds
                                that is quadratic in the learned latents (the form the density
                                ratio takes for a single-node intervention on a linear Gaussian
                                SCM), with the target of each environment learned.

All learners expose fit(x, env) and transform(x) -> (n, d) representation.
"""
from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------- utils
class Adam:
    def __init__(self, params, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.p, self.lr, self.b1, self.b2, self.eps = params, lr, b1, b2, eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, grads):
        self.t += 1
        for k, g in grads.items():
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            self.p[k] -= self.lr * mh / (np.sqrt(vh) + self.eps)


class MLP:
    """Leaky-ReLU MLP with manual backpropagation."""

    def __init__(self, sizes, rng, slope=0.2):
        self.slope, self.n = slope, len(sizes) - 1
        self.params = {}
        for i in range(self.n):
            self.params[f"W{i}"] = rng.normal(size=(sizes[i], sizes[i + 1])) * np.sqrt(2.0 / sizes[i])
            self.params[f"b{i}"] = np.zeros(sizes[i + 1])

    def forward(self, x):
        cache, h = [], x
        for i in range(self.n):
            a = h @ self.params[f"W{i}"] + self.params[f"b{i}"]
            cache.append((h, a))
            h = a if i == self.n - 1 else np.where(a > 0, a, self.slope * a)
        return h, cache

    def backward(self, dout, cache):
        grads, g = {}, dout
        for i in reversed(range(self.n)):
            h_in, a = cache[i]
            if i != self.n - 1:
                g = g * np.where(a > 0, 1.0, self.slope)
            grads[f"W{i}"] = h_in.T @ g
            grads[f"b{i}"] = g.sum(0)
            g = g @ self.params[f"W{i}"].T
        return grads


def _standardise(h, stats=None):
    if stats is None:
        stats = (h.mean(0), h.std(0) + 1e-12)
    return (h - stats[0]) / stats[1], stats


# --------------------------------------------------------------------------- PCA
class PCA:
    def __init__(self, d, seed=0):
        self.d = d

    def fit(self, x, env=None):
        self.mu = x.mean(0)
        _, _, Vt = np.linalg.svd(x - self.mu, full_matrices=False)
        self.V = Vt[: self.d].T
        return self

    def transform(self, x):
        return _standardise((x - self.mu) @ self.V)[0]


# --------------------------------------------------------------------------- TCL
class TCL:
    """Time-contrastive learning: softmax over environments on features [h, h^2]."""

    def __init__(self, d, hidden=64, steps=10000, batch=512, lr=2e-3, seed=0):
        self.d, self.hidden, self.steps, self.batch, self.lr = d, hidden, steps, batch, lr
        self.rng = np.random.default_rng(seed)

    def fit(self, x, env):
        rng, d = self.rng, self.d
        K = int(env.max()) + 1
        self.enc = MLP([x.shape[1], self.hidden, self.hidden, d], rng)
        params = self.enc.params
        params["Wc"] = rng.normal(scale=0.1, size=(2 * d, K))
        params["bc"] = np.zeros(K)
        opt = Adam(params, self.lr)
        self.losses = []
        for _ in range(self.steps):
            idx = rng.integers(0, len(x), self.batch)
            xb, yb = x[idx], env[idx]
            h, cache = self.enc.forward(xb)
            phi = np.c_[h, h * h]
            logits = phi @ params["Wc"] + params["bc"]
            logits -= logits.max(1, keepdims=True)
            p = np.exp(logits)
            p /= p.sum(1, keepdims=True)
            self.losses.append(float(-np.log(p[np.arange(len(yb)), yb] + 1e-12).mean()))
            g = p
            g[np.arange(len(yb)), yb] -= 1
            g /= len(yb)
            grads = {"Wc": phi.T @ g, "bc": g.sum(0)}
            dphi = g @ params["Wc"].T
            dh = dphi[:, :d] + 2 * h * dphi[:, d:]
            grads.update(self.enc.backward(dh, cache))
            opt.step(grads)
        self.stats = _standardise(self.enc.forward(x)[0])[1]
        return self

    def transform(self, x):
        return _standardise(self.enc.forward(x)[0], self.stats)[0]


# --------------------------------------------------------------------------- Interventional contrastive
class InterventionalContrastive:
    """Observational-vs-interventional classifiers whose log-odds follow a latent SCM.

    For a single-node intervention on latent k of a linear Gaussian SCM, the log density
    ratio between the interventional and the observational distribution is

        f_k(h) = -(h_k - eta)^2 / (2 tau^2) + (h_k - v_k . h)^2 / (2 sigma_k^2) + log(sigma_k / tau)

    (Buchholz et al., 2023). Here v_k and sigma_k describe node k's observational mechanism
    and are shared by every environment that targets k; eta, tau and the (unknown) target
    are specific to each environment. The target is a softmax over latents, so it is learned.
    The encoder is trained so that, in its coordinates, every environment's log-odds has this
    single-node form, which is the structure that makes the latents identifiable.

    Two small regularisers act on the learned targets only: `balance` rewards spreading the
    targets over all latents (the identifiability theory assumes every latent is intervened
    on), and `sharpen` pushes each environment towards a single target.
    """

    def __init__(self, d, hidden=64, steps=10000, batch=512, lr=2e-3, balance=0.1, sharpen=0.01, seed=0):
        self.d, self.hidden, self.steps, self.batch, self.lr = d, hidden, steps, batch, lr
        self.balance, self.sharpen = balance, sharpen
        self.rng = np.random.default_rng(seed)

    # -- head ---------------------------------------------------------------
    def _init_head(self, E):
        d, rng, P = self.d, self.rng, self.enc.params
        P["rho"] = rng.normal(scale=0.1, size=(E, d))   # target logits per environment
        P["eta"] = np.zeros(E)
        P["log_tau"] = np.zeros(E)
        P["c"] = np.zeros(E)
        P["v"] = rng.normal(scale=0.01, size=(d, d))      # observational mechanisms
        P["log_sigma"] = np.zeros(d)
        self.mask = 1.0 - np.eye(d)

    def head(self, h, e, grad=False):
        """Log-odds of environment e for representations h (n, d); optionally the grads."""
        P = self.enc.params
        v = P["v"] * self.mask
        r = h @ v.T                               # (n, d): r_k = v_k . h
        tau2 = np.exp(2 * P["log_tau"][e])
        sig2 = np.exp(2 * P["log_sigma"])
        q1 = (h - P["eta"][e]) ** 2
        q2 = (h - r) ** 2
        f = -q1 / (2 * tau2) + q2 / (2 * sig2) + P["log_sigma"] - P["log_tau"][e]   # (n, d)
        rho = P["rho"][e] - P["rho"][e].max()
        pi = np.exp(rho) / np.exp(rho).sum()
        logit = f @ pi + P["c"][e]
        if not grad:
            return logit
        return logit, dict(f=f, pi=pi, r=r, q1=q1, q2=q2, tau2=tau2, sig2=sig2, v=v)

    def _head_grads(self, h, e, g, aux):
        """Backprop dL/dlogit = g (n,) through the head of environment e."""
        f, pi, r, q1, q2, tau2, sig2, v = (aux[k] for k in ("f", "pi", "r", "q1", "q2", "tau2", "sig2", "v"))
        P = self.enc.params
        G = g[:, None] * pi[None, :]                              # (n, d) dL/df_k
        a = (h - r) / sig2                                       # (n, d)
        dh = -G * (h - P["eta"][e]) / tau2 + G * a - (G * a) @ v  # (n, d)
        grads = {
            "rho": pi * ((g[:, None] * f).sum(0) - (g * (f @ pi)).sum()),
            "eta": (G * (h - P["eta"][e]) / tau2).sum(),
            "log_tau": (G * (q1 / tau2 - 1)).sum(),
            "c": g.sum(),
            "v": -((G * a).T @ h) * self.mask,
            "log_sigma": (G * (1 - q2 / sig2)).sum(0),
        }
        return dh, grads

    def loss_and_grads(self, xb, nb, E):
        """xb stacks nb observational samples followed by nb samples of each environment."""
        P = self.enc.params
        h, cache = self.enc.forward(xb)
        dh = np.zeros_like(h)
        grads = {k: np.zeros_like(P[k]) for k in ("rho", "eta", "log_tau", "c", "v", "log_sigma")}
        y = np.r_[np.zeros(nb), np.ones(nb)]
        total = 0.0
        for e in range(E):
            idx = np.r_[np.arange(nb), np.arange(nb * (e + 1), nb * (e + 2))]
            logit, aux = self.head(h[idx], e, grad=True)
            total += float(np.mean(np.logaddexp(0, logit) - y * logit)) / E
            g = (1 / (1 + np.exp(-np.clip(logit, -30, 30))) - y) / (2 * nb * E)
            dhe, ge = self._head_grads(h[idx], e, g, aux)
            dh[idx] += dhe
            for k in ("rho", "eta", "log_tau", "c"):
                grads[k][e] += ge[k]
            grads["v"] += ge["v"]
            grads["log_sigma"] += ge["log_sigma"]
        total += self._target_regulariser(grads)
        grads.update(self.enc.backward(dh, cache))
        return total, grads

    def _target_regulariser(self, grads):
        """balance * sum_k pbar_k log pbar_k  +  sharpen * mean_e H(pi_e); adds its gradient."""
        rho = self.enc.params["rho"]
        z = rho - rho.max(1, keepdims=True)
        pi = np.exp(z) / np.exp(z).sum(1, keepdims=True)          # (E, d)
        E = len(pi)
        pbar = pi.mean(0)
        logp = np.log(pi + 1e-12)
        val = self.balance * float(pbar @ np.log(pbar + 1e-12)) - self.sharpen * float((pi * logp).sum(1).mean())
        dpi = self.balance * (np.log(pbar + 1e-12) + 1)[None, :] / E - self.sharpen * (logp + 1) / E
        grads["rho"] += pi * (dpi - (pi * dpi).sum(1, keepdims=True))
        return val

    # -- training -----------------------------------------------------------
    def fit(self, x, env):
        rng = self.rng
        E = int(env.max())
        self.enc = MLP([x.shape[1], self.hidden, self.hidden, self.d], rng)
        self._init_head(E)
        opt = Adam(self.enc.params, self.lr)
        by_env = [np.flatnonzero(env == e) for e in range(E + 1)]
        nb = self.batch
        self.losses = []
        for t in range(self.steps):
            opt.lr = self.lr * (0.1 + 0.45 * (1 + np.cos(np.pi * t / self.steps)))  # cosine decay to 10%
            idx = np.concatenate([rng.choice(by_env[e], nb) for e in range(E + 1)])
            loss, grads = self.loss_and_grads(x[idx], nb, E)
            opt.step(grads)
            self.losses.append(loss)
        self.stats = _standardise(self.enc.forward(x)[0])[1]
        return self

    def targets(self):
        """Learned target (latent coordinate) of each interventional environment."""
        return self.enc.params["rho"].argmax(1)

    def transform(self, x):
        return _standardise(self.enc.forward(x)[0], self.stats)[0]


MODELS = {"pca": PCA, "tcl": TCL, "interventional": InterventionalContrastive}
