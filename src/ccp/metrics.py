"""Identifiability metrics: MCC, linear R^2 and intervention-target accuracy."""
from __future__ import annotations

import itertools

import numpy as np


def _corr(a, b):
    a = (a - a.mean(0)) / (a.std(0) + 1e-12)
    b = (b - b.mean(0)) / (b.std(0) + 1e-12)
    return a.T @ b / len(a)


def best_permutation(C):
    """Permutation maximising sum |C[i, perm[i]]|. Exact for d <= 8, greedy otherwise."""
    d = C.shape[0]
    A = np.abs(C)
    if d <= 8:
        best, perm = -1.0, None
        for p in itertools.permutations(range(d)):
            s = A[range(d), p].sum()
            if s > best:
                best, perm = s, p
        return np.array(perm)
    try:
        from scipy.optimize import linear_sum_assignment
        _, cols = linear_sum_assignment(-A)
        return cols
    except ImportError:  # greedy fallback
        perm, used = np.full(d, -1), set()
        for i, j in sorted(np.ndindex(A.shape), key=lambda ij: -A[ij]):
            if perm[i] < 0 and j not in used:
                perm[i] = j
                used.add(j)
        return perm


def mcc(z_true, h):
    """Mean absolute Pearson correlation after the best one-to-one matching.

    1.0 means every true latent is recovered by exactly one learned coordinate
    up to scaling (identifiability up to permutation and scaling)."""
    C = _corr(z_true, h)
    perm = best_permutation(C)
    return float(np.abs(C[np.arange(len(perm)), perm]).mean()), perm


def r2_linear(z_true, h):
    """Mean R^2 of predicting each true latent linearly from all learned coordinates.

    High R^2 with low MCC means the latents are recovered only up to mixing."""
    H = np.c_[h, np.ones(len(h))]
    coef, *_ = np.linalg.lstsq(H, z_true, rcond=None)
    resid = z_true - H @ coef
    return float(np.mean(1 - resid.var(0) / z_true.var(0)))


def shift_scores(h, env, e):
    """Per-coordinate distribution shift between env e and the observational env 0:
    standardised mean shift plus absolute log variance ratio."""
    a, b = h[env == 0], h[env == e]
    sd = a.std(0) + 1e-12
    return np.abs(b.mean(0) - a.mean(0)) / sd + np.abs(np.log((b.std(0) + 1e-12) / sd))


def intervention_target_accuracy(z_true, h, env, targets):
    """Share of interventional environments whose (primary) target latent is the
    learned coordinate with the largest shift, after matching coordinates to latents."""
    _, perm = mcc(z_true, h)        # perm[i] = learned coordinate matched to latent i
    inv = np.argsort(perm)          # learned coordinate -> latent
    hits = []
    for e in range(1, len(targets)):
        pred_latent = inv[int(np.argmax(shift_scores(h, env, e)))]
        hits.append(pred_latent in targets[e])
    return float(np.mean(hits))
