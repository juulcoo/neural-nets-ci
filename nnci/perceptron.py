"""Perceptron training algorithms"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Result:
    w: np.ndarray  # (n_sets, N) final weights
    x: np.ndarray  # (n_sets, P) embedding strengths x^mu (int)
    converged: np.ndarray  # (n_sets,) bool: reached E^nu > c for all nu
    epochs: np.ndarray  # (n_sets,) epochs used (n_max if not converged)


def rosenblatt(xi, S, n_max, c=0.0):
    """Rosenblatt perceptron: cyclic presentation mu = 1..P in epochs n = 1..n_max.

    Starting from w(0) = 0, each step computes E^mu = w . xi^mu S^mu and, if E^mu <= c,
    updates w += xi^mu S^mu / N and x^mu += 1. A set has converged once its w satisfies
    E^nu > c for all nu. This is checked after every epoch, and training stops after
    convergence.
    """
    n_sets, P, N = xi.shape
    # xi^mu S^mu, stored as (P, n_sets, N)
    xs = np.ascontiguousarray((xi * S[:, :, None]).transpose(1, 0, 2))
    w = np.zeros((n_sets, N))
    x = np.zeros((n_sets, P), dtype=np.int64)
    converged = np.zeros(n_sets, dtype=bool)
    epochs = np.full(n_sets, n_max)

    act = np.arange(n_sets)  # indices of sets still training
    wa, xa, xsa = w.copy(), x.copy(), xs
    for n in range(1, n_max + 1):
        for mu in range(P):
            update = np.einsum("sj,sj->s", wa, xsa[mu]) <= c  # E^mu <= c
            wa += (update / N)[:, None] * xsa[mu]
            xa[:, mu] += update
        done = (np.einsum("psj,sj->sp", xsa, wa) > c).all(axis=1)  # E^nu > c for all nu
        if done.any():
            i = act[done]
            w[i], x[i], converged[i], epochs[i] = wa[done], xa[done], True, n
            act, wa, xa, xsa = act[~done], wa[~done], xa[~done], xsa[:, ~done]
            if act.size == 0:
                break
    w[act], x[act] = wa, xa
    return Result(w, x, converged, epochs)
