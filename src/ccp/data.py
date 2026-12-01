"""Synthetic benchmark: a latent causal model observed through a nonlinear mixing.

Latents z (d of them) follow a structural causal model (SCM) over a random DAG.
The time series is a sequence of segments. Segment 0 is observational; every
change point starts a segment in which one latent (or more, in the stress
tests) is intervened on. Observations are x = f(z) + noise, where f is a random
injective neural network mapping d latents to D channels.

Ground truth (latents, intervention targets, change points) is returned so that
representations can be scored.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class SCMConfig:
    d: int = 4                      # number of latent causal variables
    D: int = 20                     # number of observed channels
    edge_prob: float = 0.5          # probability of an edge i -> j (i < j)
    interventions_per_node: int = 2  # interventional segments per latent
    n_per_segment: int = 2000       # samples per segment
    intervention: str = "perfect"   # "perfect" | "soft"
    targets_per_intervention: int = 1  # >1 breaks the single-node assumption
    skip_nodes: int = 0             # latents never intervened on (breaks coverage)
    nonlinear_scm: bool = False     # nonlinear causal mechanisms (breaks linearity)
    ar_coef: float = 0.0            # AR(1) coefficient of the exogenous noise
    mixing_layers: int = 2          # nonlinear layers in the mixing function
    obs_noise: float = 0.01         # observation noise std
    interleave_observational: bool = True  # obs segment between interventions
    seed: int = 0
    extra: dict = field(default_factory=dict)


def _random_dag(d, p, rng):
    B = np.zeros((d, d))
    for j in range(d):
        for i in range(j):
            if rng.random() < p:
                B[j, i] = rng.choice([-1, 1]) * rng.uniform(0.5, 1.5)
    return B  # z_j = sum_i B[j, i] z_i + noise_j, causal order 0..d-1


def _leaky(a, s=0.2):
    return np.where(a > 0, a, s * a)


def make_mixing(d, D, layers, rng):
    """Random injective MLP R^d -> R^D (square invertible layers, then a full-rank expansion)."""
    Ws = []
    for _ in range(layers):
        Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
        S = np.diag(rng.uniform(0.5, 2.0, size=d))
        Ws.append((Q @ S, rng.normal(scale=0.5, size=d)))
    A = rng.normal(size=(D, d)) / np.sqrt(d)

    def f(z):
        h = z
        for W, b in Ws:
            h = _leaky(h @ W.T + b)
        return h @ A.T

    return f


def _sample_segment(cfg, B, noise_std, targets, params, n, rng, eps_prev=None):
    d = cfg.d
    eps = rng.normal(size=(n, d))
    if cfg.ar_coef:
        e = np.empty_like(eps)
        prev = np.zeros(d) if eps_prev is None else eps_prev
        for t in range(n):
            prev = cfg.ar_coef * prev + np.sqrt(1 - cfg.ar_coef ** 2) * eps[t]
            e[t] = prev
        eps = e
    z = np.zeros((n, d))
    for j in range(d):
        parents = z @ B[j]
        mech = np.tanh(parents) * 1.5 if cfg.nonlinear_scm else parents
        if j in targets:
            mu, sd = params[j]
            if cfg.intervention == "perfect":
                z[:, j] = mu + sd * eps[:, j]          # parents cut
            else:  # soft: keep parents with halved weights, shift and rescale noise
                z[:, j] = 0.5 * mech + mu + sd * noise_std[j] * eps[:, j]
        else:
            z[:, j] = mech + noise_std[j] * eps[:, j]
    return z, eps[-1]


def generate(cfg: SCMConfig):
    """Return a dict with x (T, D), z (T, d), env (T,), targets (list per env),
    change_points (list of indices) and the true graph B."""
    rng = np.random.default_rng(cfg.seed)
    d = cfg.d
    B = _random_dag(d, cfg.edge_prob, rng)
    noise_std = rng.uniform(0.5, 1.0, size=d)
    f = make_mixing(d, cfg.D, cfg.mixing_layers, rng)

    eligible = list(range(d - cfg.skip_nodes))
    env_targets = [tuple()]  # env 0 = observational
    for _ in range(cfg.interventions_per_node):
        for j in eligible:
            others = [k for k in eligible if k != j]
            extra = list(rng.choice(others, size=cfg.targets_per_intervention - 1, replace=False)) if cfg.targets_per_intervention > 1 else []
            env_targets.append(tuple(sorted([j] + [int(k) for k in extra])))
    env_params = [None] + [
        {j: (rng.choice([-1, 1]) * rng.uniform(1.0, 2.0), rng.uniform(0.4, 1.6)) for j in t}
        for t in env_targets[1:]
    ]

    order = list(range(1, len(env_targets)))
    rng.shuffle(order)
    seq = [0]
    for e in order:
        seq.append(e)
        if cfg.interleave_observational:
            seq.append(0)

    zs, envs, cps, eps_prev = [], [], [], None
    t = 0
    for k, e in enumerate(seq):
        z, eps_prev = _sample_segment(cfg, B, noise_std, env_targets[e], env_params[e],
                                      cfg.n_per_segment, rng, eps_prev)
        zs.append(z)
        envs.append(np.full(cfg.n_per_segment, e))
        if k > 0:
            cps.append(t)
        t += cfg.n_per_segment
    z = np.concatenate(zs)
    x = f(z) + cfg.obs_noise * rng.normal(size=(len(z), cfg.D))
    x = (x - x.mean(0)) / x.std(0)
    return {
        "x": x, "z": z, "env": np.concatenate(envs), "targets": env_targets,
        "change_points": cps, "B": B, "segments": seq,
    }
