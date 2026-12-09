"""Results from the lecture"""

from math import comb


def C(P, N):
    """Number C(P, N) of homogeneously linearly separable dichotomies of P >= 1 points in
    general position in R^N: C(P, N) = 2 sum_{i=0}^{N-1} binom(P-1, i).

    For P <= N the terms with i > P-1 vanish, so the sum gives 2^P.
    """
    return 2 * sum(comb(P - 1, i) for i in range(N))


def p_ls(P, N):
    """P_l.s.(P, N) = C(P, N) / 2^P, the probability that a random dichotomy is l.s.
    """
    P, N = int(P), int(N)
    return C(P, N) / 2**P
