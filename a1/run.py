"""For every N and alpha = P/N, train on n_D independent data sets for at most n_max epochs, and
save the raw per-set results (converged, epochs, embedding strengths x) to <out>.npz and the
configuration to <out>.json.
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from nnci.data import INPUTS, LABELS, clamp
from nnci.perceptron import rosenblatt
from nnci.theory import p_ls


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument("--N", type=int, nargs="+", default=[20, 40], help="input dimensions")
    p.add_argument("--alpha-min", type=float, default=0.75)
    p.add_argument("--alpha-max", type=float, default=3.0)
    p.add_argument("--alpha-step", type=float, default=0.25)
    p.add_argument("--n-d", type=int, default=50, help="data sets per (N, alpha)")
    p.add_argument("--n-max", type=int, default=100, help="maximum number of epochs")
    p.add_argument("--c", type=float, default=0.0, help="update whenever E^mu <= c")
    p.add_argument("--clamp", action="store_true", help="add clamped input -1 (threshold)")
    p.add_argument("--data", choices=sorted(INPUTS), default="gaussian")
    p.add_argument("--labels", choices=sorted(LABELS), default="random")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=1, help="parallel processes over (N, alpha)")
    p.add_argument("--out", type=Path, default=Path("results/a1"), help="path without suffix")
    return p.parse_args(argv)


def point_rng(seed, N, P):
    """Independent stream for one (N, P), keyed by value rather than by position in the grid.

    This is what SeedSequence(seed).spawn does, with the child keyed by (N, P) instead of by
    a counter, so a point's data sets do not depend on which other points are run.
    """
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(N, P)))


def run_point(N, P, args):
    """Train on the n_D data sets of one (N, P) point; returns (Result, seconds)."""
    t = time.perf_counter()
    rng = point_rng(args.seed, N, P)
    xi = INPUTS[args.data](rng, args.n_d, P, N)
    S = LABELS[args.labels](rng, xi)
    if args.clamp:
        xi = clamp(xi)
    return rosenblatt(xi, S, args.n_max, args.c), time.perf_counter() - t


def main(argv=None):
    args = parse_args(argv)
    n_alpha = round((args.alpha_max - args.alpha_min) / args.alpha_step) + 1
    alphas = args.alpha_min + args.alpha_step * np.arange(n_alpha)
    grid = [(N, round(a * N)) for N in args.N for a in alphas]

    n_pts, n_d, P_max = len(grid), args.n_d, max(P for _, P in grid)
    converged = np.zeros((n_pts, n_d), dtype=bool)
    epochs = np.zeros((n_pts, n_d), dtype=np.int64)
    x = np.full((n_pts, n_d, P_max), -1, dtype=np.int32)  # padded with -1 beyond P

    t_start = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        # submit the most expensive points first but report in grid order
        order = sorted(range(n_pts), key=lambda k: -grid[k][1] * grid[k][0])
        futures = {k: pool.submit(run_point, *grid[k], args) for k in order}
        for k, (N, P) in enumerate(grid):
            res, dt = futures[k].result()
            converged[k], epochs[k], x[k, :, :P] = res.converged, res.epochs, res.x
            q = res.converged.mean()
            print(
                f"N={N:4d}  alpha={P / N:5.3f}  P={P:5d}  "
                f"Q_ls={q:.3f} +/- {np.sqrt(q * (1 - q) / n_d):.3f}  "
                f"P_ls={p_ls(P, N + args.clamp):.3f}  "
                f"<epochs>={res.epochs.mean():8.1f}  {dt:7.1f}s",
                flush=True,
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    N_arr, P_arr = np.array(grid).T
    np.savez_compressed(
        f"{args.out}.npz", N=N_arr, P=P_arr, alpha=P_arr / N_arr,
        converged=converged, epochs=epochs, x=x,
    )
    config = {**vars(args), "out": str(args.out), "alphas": alphas.tolist(),
              "elapsed_s": round(time.perf_counter() - t_start, 1),
              "numpy": np.__version__}
    Path(f"{args.out}.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"saved {args.out}.npz and {args.out}.json")


if __name__ == "__main__":
    main()
