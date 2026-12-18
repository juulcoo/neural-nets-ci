"""Experiments

Runs:
uv run a1/run.py --workers 12 --out results/a1_required
uv run a1/run.py --workers 12 --n-d 2000 --n-max 10000 --out results/a1_hq
uv run a1/run.py --workers 8 --N 20 40 80 160 --alpha-min 1.5 --alpha-max 2.5 \
  --alpha-step 0.1 --n-d 1000 --n-max 10000 --out results/a1_size
uv run a1/run.py --workers 12 --n-d 2000 --n-max 10000 --clamp --out results/a1_clamp

This file:
uv run --with scipy reports/a1/scripts/experiments.py truth results/a1_hq
uv run --with scipy reports/a1/scripts/experiments.py truth results/a1_size
uv run --with scipy reports/a1/scripts/experiments.py truth results/a1_clamp
uv run --with scipy reports/a1/scripts/experiments.py tail
uv run --with scipy reports/a1/scripts/experiments.py margin_c
uv run --with scipy reports/a1/scripts/experiments.py margin_kappa
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")  # parallelism is over (N, alpha) points

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "a1"))
from run import point_rng  # noqa: E402

from nnci.data import INPUTS, LABELS, clamp  # noqa: E402
from nnci.perceptron import rosenblatt  # noqa: E402
from nnci.theory import p_ls  # noqa: E402

WORKERS = 12


def make_sets(seed, N, P, n_d, clamped=False):
    """Exactly the data sets that a1/run.py generates for this (seed, N, P, n_d)."""
    rng = point_rng(seed, N, P)
    xi = INPUTS["gaussian"](rng, n_d, P, N)
    S = LABELS["random"](rng, xi)
    return (clamp(xi) if clamped else xi), S


def optimal_stability(xs):
    """Decide separability of one set, given xs[mu] = xi^mu S^mu, and return kappa_max.

    Least-distance programming (Lawson & Hanson 1974, ch. 23): min |w|^2 subject to
    w . xs[mu] >= 1 is solved by one non-negative least-squares problem
    min_{u >= 0} |A u - e|^2 with A = [xs^T; 1^T], e = (0, ..., 0, 1). With residual
    r = A u - e, either r = 0 and u is a certificate that no solution exists (Gordan), or
    w = -r[:N] / r[N] is the weight vector of optimal stability kappa_max = 1 / |w|.
    Returns kappa_max if separable, 0 if not, nan if neither certificate is clear-cut.
    """
    from scipy.optimize import nnls

    P, N = xs.shape
    A = np.vstack([xs.T, np.ones(P)])
    e = np.zeros(N + 1)
    e[N] = 1.0
    u, _ = nnls(A, e, maxiter=100 * P)
    r = A @ u - e
    if np.linalg.norm(r) < 1e-9:
        return 0.0
    w = -r[:N] / r[N]
    if r[N] < 0 and (xs @ w).min() > 1 - 1e-3:  # every E^mu > 0: certificate of separability
        return (xs @ w).min() / np.linalg.norm(w)
    return np.nan


def truth_point(seed, N, P, n_d, clamped):
    xi, S = make_sets(seed, N, P, n_d, clamped)
    return np.array([optimal_stability(x * s[:, None]) for x, s in zip(xi, S)])


def truth(path):
    """kappa_max (0 if not separable) of every data set of a saved a1/run.py run."""
    data, cfg = np.load(f"{path}.npz"), json.loads(Path(f"{path}.json").read_text())
    t = time.perf_counter()
    with ProcessPoolExecutor(WORKERS) as pool:
        jobs = [pool.submit(truth_point, cfg["seed"], int(N), int(P), cfg["n_d"], cfg["clamp"])
                for N, P in zip(data["N"], data["P"])]
        kappa = np.array([j.result() for j in jobs])
    sep = kappa > 0
    print(f"{path}: {time.perf_counter() - t:.0f}s, undecided sets: {np.isnan(kappa).sum()}, "
          f"converged but not separable: {(data['converged'] & ~sep).sum()}")
    for N, P, s, c in zip(data["N"], data["P"], sep, data["converged"]):
        print(f"N={N:4d} P={P:4d} alpha={P / N:.3f}  separable={s.mean():.4f}  "
              f"P_ls={p_ls(P, N + cfg['clamp']):.4f}  Q_ls={c.mean():.4f}", flush=True)
    np.savez_compressed(f"{path}_truth.npz", N=data["N"], P=data["P"], kappa=kappa)


def tail_point(seed, N, P, n_d, n_max):
    """Train only the separable sets (the others never converge) for up to n_max epochs."""
    kappa = truth_point(seed, N, P, n_d, False)
    xi, S = make_sets(seed, N, P, n_d)
    sep = kappa > 0
    epochs = np.full(n_d, -1)  # -1: not separable; n_max + 1: separable, not converged
    updates = np.full(n_d, -1)
    res = rosenblatt(xi[sep], S[sep], n_max)
    epochs[sep] = np.where(res.converged, res.epochs, n_max + 1)
    updates[sep] = res.x.sum(axis=1)
    xi2 = (xi**2).sum(axis=2).max(axis=1)  # max_mu |xi^mu|^2, for the convergence bound
    return kappa, epochs, updates, xi2


def tail(n_d=1000, n_max=100_000, seed=1):
    """Epochs to convergence at alpha = 1.5 and 2 for separable sets, with a very large n_max."""
    grid = [(N, round(a * N)) for N in (20, 40, 80, 160) for a in (1.5, 2.0)]
    t = time.perf_counter()
    with ProcessPoolExecutor(WORKERS) as pool:
        out = [j.result() for j in [pool.submit(tail_point, seed, N, P, n_d, n_max) for N, P in grid]]
    kappa, epochs, updates, xi2 = (np.array(a) for a in zip(*out))
    for (N, P), k, e in zip(grid, kappa, epochs):
        sep = k > 0
        print(f"N={N} P={P} separable={sep.mean():.3f} P_ls={p_ls(P, N):.3f} "
              f"unconverged separable={np.sum(e > n_max)} undecided={np.isnan(k).sum()}")
    N_arr, P_arr = np.array(grid).T
    np.savez_compressed(ROOT / "results/a1_tail.npz", N=N_arr, P=P_arr, kappa=kappa, epochs=epochs,
                        updates=updates, xi2=xi2, n_max=n_max, seed=seed)
    print(f"tail: {time.perf_counter() - t:.0f}s")


def rosenblatt_c(xi, S, n_max, c):
    """Training with updates for E^mu <= c, as nnci.perceptron.rosenblatt, but recording for each
    set the first epoch after which E^nu > 0 for all nu and the first after which E^nu > c for
    all nu (n_max + 1 if never). Training stops at the latter."""
    n_sets, P, N = xi.shape
    xs = np.ascontiguousarray((xi * S[:, :, None]).transpose(1, 0, 2))
    first0, firstc = np.full(n_sets, n_max + 1), np.full(n_sets, n_max + 1)
    act, w = np.arange(n_sets), np.zeros((n_sets, N))
    for n in range(1, n_max + 1):
        for mu in range(P):
            w += ((np.einsum("sj,sj->s", w, xs[mu]) <= c) / N)[:, None] * xs[mu]
        E_min = np.einsum("psj,sj->sp", xs, w).min(axis=1)
        new0 = act[(E_min > 0) & (first0[act] > n_max)]
        first0[new0] = n
        done = E_min > c
        if done.any():
            firstc[act[done]] = n
            act, w, xs = act[~done], w[~done], xs[:, ~done]
            if act.size == 0:
                break
    return first0, firstc


def margin_c_point(seed, N, P, n_d, n_max, c):
    return rosenblatt_c(*make_sets(seed, N, P, n_d), n_max, c)


def margin_c(n_d=2000, n_max=1000, seed=0, cs=(0.0, 0.1, 1.0, 10.0, 100.0)):
    """Influence of c: the same data sets (those of results/a1_hq) trained with each c."""
    grid = [(N, round(a * N)) for N in (20, 40) for a in np.arange(0.75, 3.01, 0.25)]
    t = time.perf_counter()
    with ProcessPoolExecutor(WORKERS) as pool:
        jobs = [[pool.submit(margin_c_point, seed, N, P, n_d, n_max, c) for N, P in grid] for c in cs]
        out = np.array([[j.result() for j in row] for row in jobs])  # (c, point, 2, set)
    N_arr, P_arr = np.array(grid).T
    np.savez_compressed(ROOT / "results/a1_margin_c.npz", N=N_arr, P=P_arr, c=np.array(cs),
                        first0=out[:, :, 0], firstc=out[:, :, 1], n_max=n_max, seed=seed)
    print(f"margin_c: {time.perf_counter() - t:.0f}s")


def margin_kappa_point(seed, N, P, n_d, n_use, n_max, c):
    xi, S = (a[:n_use] for a in make_sets(seed, N, P, n_d))
    res = rosenblatt(xi, S, n_max, c)
    stability = (np.einsum("spj,sj->sp", xi, res.w) * S).min(axis=1) / np.linalg.norm(res.w, axis=1)
    return res.converged, stability, (xi**2).sum(axis=2).max(axis=1)


def margin_kappa(N=40, P=60, n_use=1000, n_max=20_000, cs=(0.0, 0.1, 1.0, 10.0)):
    """Stability of the solution found with margin c, relative to kappa_max, for the first n_use
    data sets of results/a1_hq at one (N, P). Asserts the lower bound
    c / (2c + Gamma), where Gamma N = max_mu |xi^mu|^2."""
    hq = np.load(ROOT / "results/a1_hq_truth.npz")
    i = np.flatnonzero((hq["N"] == N) & (hq["P"] == P))[0]
    kappa, n_d = hq["kappa"][i][:n_use], hq["kappa"].shape[1]
    with ProcessPoolExecutor(len(cs)) as pool:
        jobs = [pool.submit(margin_kappa_point, 0, N, P, n_d, n_use, n_max, c) for c in cs]
        out = [j.result() for j in jobs]
    everywhere = np.all([conv for conv, _, _ in out], axis=0)  # compare c on the same sets
    print(f"N={N} P={P}: {(kappa > 0).sum()} separable, {everywhere.sum()} converged for all c")
    for c, (_, stability, gamma_N) in zip(cs, out):
        r = (stability[everywhere] / kappa[everywhere])
        assert (r >= c / (2 * c + gamma_N[everywhere] / N)).all() and (r <= 1 + 1e-9).all()
        print(f"c={c:5.1f}  stability / kappa_max: median {np.median(r):.3f}, "
              f"10%-90% {np.quantile(r, 0.1):.3f}-{np.quantile(r, 0.9):.3f}, min {r.min():.4f}")


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:]
    {"truth": truth, "tail": tail, "margin_c": margin_c,
     "margin_kappa": margin_kappa}[cmd](*rest)
