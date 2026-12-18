"""Artificial data sets D = {xi^mu, S^mu}, mu = 1..P.

Shapes: xi (n_sets, P, N), S (n_sets, P) with values +1/-1
"""

import numpy as np


def gaussian_inputs(rng, n_sets, P, N):
    """xi^mu_j ~ N(0, 1) (iid)"""
    return rng.standard_normal((n_sets, P, N))


def random_labels(rng, xi):
    """S^mu = +1 or -1, each with probability 1/2 (iid)"""
    return rng.choice(np.array([-1.0, 1.0]), size=xi.shape[:2])


def clamp(xi):
    """xi_{N+1} = -1 (w_{N+1} is threshold theta)"""
    return np.concatenate([xi, -np.ones(xi.shape[:-1] + (1,))], axis=-1)


INPUTS = {"gaussian": gaussian_inputs}
LABELS = {"random": random_labels}
