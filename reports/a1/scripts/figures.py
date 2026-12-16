"""Figures (reports/a1/figures) and tables (reports/a1/tables).

uv run --with matplotlib --with scipy reports/a1/scripts/figures.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binom

from nnci.theory import p_ls

ROOT = Path(__file__).resolve().parents[3]
FIG, TAB, RES = ROOT / "reports/a1/figures", ROOT / "reports/a1/tables", ROOT / "results"
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]  # ordered series, small -> large
MARK = ["o", "s", "^", "D"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "text.usetex": True, "text.latex.preamble": r"\usepackage{lmodern}\usepackage{amsmath}",
    "font.family": "serif", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": AXIS, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "legend.frameon": False, "legend.handletextpad": 0.5,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})
QLS, PLS = r"$Q_{l.s.}$", r"$P_{l.s.}$"


def load(name):
    d = dict(np.load(RES / f"{name}.npz"))
    d["n_d"] = d["converged"].shape[1]
    d["kappa"] = np.load(RES / f"{name}_truth.npz")["kappa"]
    d["cfg"] = json.loads((RES / f"{name}.json").read_text())
    return d


def within(d, n):
    """Number of data sets per point that converged within n epochs."""
    return (d["converged"] & (d["epochs"] <= n)).sum(axis=1)


def wilson(k, n, z=1.96):
    """95% Wilson score interval; unlike the Wald interval it is not empty at k = 0 or n."""
    p, d = k / n, 1 + z**2 / n
    mid, half = (p + z**2 / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return np.clip(mid - half, 0, p), np.clip(mid + half, p, 1)


def points(ax, alpha, k, n, color, marker, label, filled=True, ms=4.5):
    lo, hi = wilson(k, n)
    q = k / n
    ax.errorbar(alpha, q, [q - lo, hi - q], ls="none", marker=marker, ms=ms, color=color,
                mfc=color if filled else "white", elinewidth=0.9, capsize=1.8, label=label, zorder=3)


def theory(ax, N, lo, hi, color, label=None, dim=None, **kw):
    P = np.arange(max(1, round(lo * N)), round(hi * N) + 1)
    ax.plot(P / N, [p_ls(p, dim or N) for p in P], color=color, label=label, **{"lw": 1.3, **kw})


def alpha_axes(ax, lo, hi, title=None):
    ax.axvline(2, color=AXIS, lw=0.8, ls=":", zorder=0)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set(xlim=(lo, hi), ylim=(-0.03, 1.05), xlabel=r"$\alpha = P/N$")
    if title:
        ax.set_title(title, loc="left")


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


def fig_required():
    d = load("a1_required")
    fig, ax = plt.subplots(figsize=(5.2, 3.1))
    for j, (N, color) in enumerate(((20, BLUE), (40, ORANGE))):
        s = d["N"] == N
        theory(ax, N, 0.6, 3.1, color, rf"{PLS}, $N={N}$")
        points(ax, d["alpha"][s] + 0.03 * (j - 0.5), within(d, 100)[s], 50, color, MARK[j],
               rf"{QLS}, $N={N}$", ms=5)
    alpha_axes(ax, 0.65, 3.1)
    ax.set_ylabel(f"{QLS} (symbols), {PLS} (lines)")
    ax.legend(loc="upper right")
    save(fig, "required")

    k, sep = within(d, 100), (d["kappa"] > 0).sum(axis=1)
    rows = []
    for i in range(10):
        cells = [f"{d['alpha'][i]:.2f}"]
        for q in (i, i + 10):
            N, P = int(d["N"][q]), int(d["P"][q])
            cells += [str(P), f"{k[q] / 50:.2f}", f"{sep[q] / 50:.2f}", f"{p_ls(P, N):.3f}"]
            print(f"required N={N} alpha={P / N:.2f}: found {k[q]}/50, separable {sep[q]}/50, "
                  f"P_ls={p_ls(P, N):.4f}, Pr(K<=k)={binom.cdf(k[q], 50, p_ls(P, N)):.1e}")
        rows.append(" & ".join(cells) + r" \\")
    (TAB / "required.tex").write_text("\n".join(rows) + "\n")


def fig_cutoffs():
    d = load("a1_hq")
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 3.0), sharey=True, layout="constrained")
    for ax, N in zip(axes, (20, 40)):
        s = d["N"] == N
        theory(ax, N, 0.6, 3.1, INK, PLS)
        for j, (n, color) in enumerate(zip((100, 1000, 10_000), RAMP[1:])):
            points(ax, d["alpha"][s], within(d, n)[s], d["n_d"], color, MARK[j],
                   rf"{QLS}, $n_{{max}}=10^{{{int(np.log10(n))}}}$", ms=4)
        ax.plot(d["alpha"][s], (d["kappa"][s] > 0).mean(axis=1), ls="none", marker="_", ms=11,
                mew=1.2, color=ORANGE, label="exact test", zorder=4)
        alpha_axes(ax, 0.65, 3.1, rf"$N={N}$")
    axes[0].set_ylabel("fraction of data sets")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=5, columnspacing=1.2)
    save(fig, "cutoffs")

    sep, chi2, dof = (d["kappa"] > 0).sum(axis=1), 0.0, 0
    for i, (N, P) in enumerate(zip(d["N"], d["P"])):
        p = p_ls(P, N)
        if 5 <= d["n_d"] * p <= d["n_d"] - 5:
            chi2, dof = chi2 + (sep[i] - d["n_d"] * p) ** 2 / (d["n_d"] * p * (1 - p)), dof + 1
        print(f"hq N={N} alpha={P / N:.2f} P_ls={p:.4f} separable={sep[i] / d['n_d']:.4f} Q="
              + " ".join(f"{within(d, n)[i] / d['n_d']:.4f}" for n in (100, 1000, 10_000)))
    print(f"hq: separable fraction against P_ls: chi2 = {chi2:.1f} for {dof} points")


def fig_tail():
    d = np.load(RES / "a1_tail.npz")
    n_max = int(d["n_max"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.2, 2.75), layout="constrained")
    two = d["P"] == 2 * d["N"]
    for j, i in enumerate(np.flatnonzero(two)):
        N, sep = int(d["N"][i]), d["kappa"][i] > 0
        k, e, M = d["kappa"][i][sep], d["epochs"][i][sep], d["updates"][i][sep]
        bound, conv = d["xi2"][i][sep] / k**2, e <= n_max  # xi2 = max |xi|^2 = Gamma N
        if N in (20, 160):
            a.plot(bound[conv], M[conv], ls="none", marker=MARK[0 if N == 20 else 1], ms=2.6, mew=0,
                   alpha=0.6, color=BLUE if N == 20 else ORANGE, label=rf"$N={N}$", rasterized=True)
        n = np.unique(np.round(np.logspace(0, np.log10(n_max), 200)).astype(int))
        left = np.array([(e > m).mean() for m in n])
        b.plot(n[left > 0], left[left > 0], color=RAMP[j], lw=1.6, label=rf"$N={N}$")
        late = [f"{(e > m).mean():.3f}" for m in (100, 1000, 10_000, 100_000)]
        slope = np.polyfit(np.log10(k[conv & (e > 30)]), np.log10(e[conv & (e > 30)]), 1)[0]
        print(f"tail N={N} alpha=2: separable {sep.sum()}, unsolved after 1e2..1e5: {late}, "
              f"max M/bound {np.max(M / bound):.3f}, median M/bound {np.median((M / bound)[conv]):.4f}, "
              f"slope log n vs log kappa {slope:.2f}, median n*kappa^2 {np.median((e * k**2)[conv]):.2f}, "
              f"spearman(n,1/k) {np.corrcoef(np.argsort(np.argsort(e)), np.argsort(np.argsort(1 / k)))[0, 1]:.3f}, "
              f"P(kappa<0.1|sep) {np.mean(k < 0.1):.3f}, median kappa {np.median(k):.3f}")
    for i in np.flatnonzero(~two):
        sep, e = d["kappa"][i] > 0, d["epochs"][i]
        print(f"tail N={d['N'][i]} alpha=1.5: separable {sep.sum()}, unsolved "
              f"{[round(float((e[sep] > m).mean()), 4) for m in (100, 1000, 10_000, 100_000)]}, "
              f"median kappa {np.median(d['kappa'][i][sep]):.3f}")
    rows, ratio = [], 0.0
    for N in (20, 40, 80, 160):
        cells = [str(N)]
        for al in (1.5, 2.0):
            i = np.flatnonzero((d["N"] == N) & (d["P"] == al * N))[0]
            sep = d["kappa"][i] > 0
            k, e, M = d["kappa"][i][sep], d["epochs"][i][sep], d["updates"][i][sep]
            ratio = max(ratio, (M * k**2 / d["xi2"][i][sep]).max())
            cells += [f"{np.median(k):.3f}", f"{np.median(e):.0f}"]
        rows.append(" & ".join(cells) + r" \\")
    (TAB / "tail.tex").write_text("\n".join(rows) + "\n")
    print("\n".join(rows), f"\nlargest M / bound: {ratio:.3f}")

    lim = np.array([10, 1e10])
    a.plot(lim, lim, color=INK, lw=1)
    a.text(1.5e4, 6e4, "bound", ha="right", va="bottom", fontsize=8)
    a.set(xscale="log", yscale="log", xlim=(50, 1e8), ylim=(10, 5e7),
          xlabel=r"$\Gamma N / \kappa_{max}^2$", ylabel=r"non-zero learning steps $M$")
    a.set_title("(a)", loc="left")
    a.legend(loc="lower right", markerscale=2)
    m = np.array([2e3, 5e4])
    b.plot(m, 0.04 * (m / 2e3) ** -0.5, color=INK, lw=1, ls="--")
    b.text(6e3, 0.0195, r"$\propto n^{-1/2}$", fontsize=8, ha="right", va="top")
    b.set(xscale="log", yscale="log", xlim=(1, n_max), ylim=(0.004, 1.15), xlabel="number of epochs $n$",
          ylabel="fraction not converged")
    b.set_title("(b)", loc="left")
    b.legend(loc="lower left")
    for ax in (a, b):
        ax.grid(color=GRID, lw=0.6)
    save(fig, "tail")


def crossing(alpha, q, level=0.5):
    """First alpha at which q falls below level, by linear interpolation; nan if it never does."""
    i = np.flatnonzero((q[:-1] >= level) & (q[1:] < level))
    if i.size == 0:
        return np.nan
    i = i[0]
    return alpha[i] + (q[i] - level) / (q[i] - q[i + 1]) * (alpha[i + 1] - alpha[i])


def width(alpha, q):
    return crossing(alpha, q, 0.25) - crossing(alpha, q, 0.75)


def with_error(f, alpha, q, n_d, rng):
    """f(alpha, q) and its standard error from a parametric bootstrap."""
    return f(alpha, q), np.nanstd([f(alpha, rng.binomial(n_d, q) / n_d) for _ in range(2000)])


def fig_size():
    d = load("a1_size")
    low = load("a1_size_low") if (RES / "a1_size_low.npz").exists() else None
    cuts, Ns = (100, 1000, 10_000), (20, 40, 80, 160)
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.9), sharey=True, layout="constrained")
    rng, rows = np.random.default_rng(0), []
    for j, N in enumerate(Ns):
        def series(n):
            parts = [(x["alpha"][x["N"] == N], within(x, n)[x["N"] == N]) for x in (low, d) if x]
            return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
        for ax, n in zip(axes, (100, 10_000)):
            al, k = series(n)
            theory(ax, N, 0.9, 2.6, RAMP[j], lw=1.1)
            points(ax, al, k, d["n_d"], RAMP[j], MARK[j], f"$N={N}$", ms=3.8)
        al = d["alpha"][d["N"] == N]
        sep = (d["kappa"][d["N"] == N] > 0).mean(axis=1)
        P = np.arange(N, 3 * N + 1)
        curves = [(series(n)[0], series(n)[1] / d["n_d"]) for n in cuts] + [(al, sep)]
        cells = [str(N)]
        cells += ["${:.3f} \\pm {:.3f}$".format(*with_error(crossing, *c, d["n_d"], rng)) for c in curves]
        cells += ["${:.3f} \\pm {:.3f}$".format(*with_error(width, *curves[j], d["n_d"], rng)) for j in (0, 2)]
        cells.append(f"{width(P / N, np.array([p_ls(p, N) for p in P])):.3f}")
        rows.append(" & ".join(cells) + r" \\")
        print("size", rows[-1], "| Q at alpha=2:", [within(d, n)[(d["N"] == N) & (d["P"] == 2 * N)][0]
              / d["n_d"] for n in cuts], "sep", (d["kappa"][(d["N"] == N) & (d["P"] == 2 * N)] > 0).mean())
        for n in cuts:
            al, k = series(n)
            print("   ", n, dict(zip(np.round(al, 2).tolist(), (k / d["n_d"]).tolist())))
    for ax, t in zip(axes, (r"$n_{max}=100$", r"$n_{max}=10^4$")):
        alpha_axes(ax, 0.95, 2.55, t)
    axes[0].set_ylabel(f"{QLS} (symbols), {PLS} (lines)")
    axes[1].legend(loc="lower left")
    (TAB / "size.tex").write_text("\n".join(rows) + "\n")
    save(fig, "size")


def fig_embedding():
    d = load("a1_hq")
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.2, 2.75), layout="constrained")
    for j, (al, color) in enumerate(((1.0, RAMP[0]), (1.5, RAMP[1]), (2.0, RAMP[3]))):
        i = np.flatnonzero((d["N"] == 40) & (d["P"] == round(al * 40)))[0]
        x = d["x"][i][d["converged"][i]][:, : d["P"][i]].ravel()
        a.bar(np.arange(13) + 0.27 * (j - 1), [(x == v).mean() for v in range(13)], width=0.25,
              color=color, label=rf"$\alpha={al:g}$")
        v = np.unique(np.round(np.logspace(0, np.log10(x.max()), 150)).astype(int))
        b.plot(v, [(x >= u).mean() for u in v], color=color, lw=1.6, label=rf"$\alpha={al:g}$")
        print(f"embedding N=40 alpha={al}: sets {d['converged'][i].sum()}, x=0: {(x == 0).mean():.3f}, "
              f"mean {x.mean():.2f}, median {np.median(x):.0f}, max {x.max()}, "
              f"P(x>=100) {(x >= 100).mean():.4f}, P(x>=1000) {(x >= 1000).mean():.4f}")
    a.set(xlabel=r"embedding strength $x^\mu$", ylabel="relative frequency", xticks=range(0, 13, 2))
    a.grid(axis="y", color=GRID, lw=0.6)
    a.set_title("(a)", loc="left")
    a.legend(loc="upper right")
    b.set(xscale="log", yscale="log", xlabel=r"$x$", ylabel=r"fraction of examples with $x^\mu \ge x$",
          ylim=(1e-5, 1.3), xlim=(1, 1e4))
    b.grid(color=GRID, lw=0.6)
    b.set_title("(b)", loc="left")
    save(fig, "embedding")


def fig_margin_c():
    d = np.load(RES / "a1_margin_c.npz")
    n_d, cs = d["firstc"].shape[2], d["c"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.2, 2.9), layout="constrained")
    s = np.flatnonzero(d["N"] == 40)
    theory(a, 40, 0.6, 3.1, INK, PLS)
    i = s[d["P"][s] == 60][0]
    names = ["0", "0.1", "1", "10"]
    for j in range(4):
        points(a, d["P"][s] / 40, (d["firstc"][j][s] <= 100).sum(axis=1), n_d,
               RAMP[j], MARK[j], rf"$c={names[j]}$", ms=3.8)
        n = np.unique(np.round(np.logspace(0, 3, 120)).astype(int))
        b.plot(n / (1 + 2 * cs[j]), [(d["firstc"][j][i] > m).mean() for m in n], color=RAMP[j], lw=1.6,
               label=rf"$c={names[j]}$")
    alpha_axes(a, 0.65, 3.1, r"(a) $n_{max}=100$")
    a.set_ylabel(f"{QLS} (symbols), {PLS} (line)")
    a.legend(loc="upper right")
    b.set(xscale="log", yscale="log", xlim=(1, 1000), ylim=(0.01, 1.2), xlabel=r"$n/(1+2c)$",
          ylabel=r"fraction not converged")
    b.set_title(r"(b) $\alpha=1.5$", loc="left")
    b.grid(color=GRID, lw=0.6)
    save(fig, "margin_c")

    rows = []
    for j, c in enumerate(cs):
        cells = [f"{c:g}"]
        for N in (20, 40):
            i = np.flatnonzero((d["N"] == N) & (d["P"] == round(1.5 * N)))[0]
            for n in (100, 1000):
                cells += [f"{(d['firstc'][j][i] <= n).mean():.3f}", f"{(d['first0'][j][i] <= n).mean():.3f}"]
        rows.append(" & ".join(cells) + r" \\")
    (TAB / "margin_c.tex").write_text("\n".join(rows) + "\n")
    print("margin_c (alpha=1.5; N=20: n=100 [E>c, E>0], n=1000 [..]; N=40: same)\n" + "\n".join(rows))


def fig_clamp():
    h, c = load("a1_hq"), load("a1_clamp")
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 3.15), sharey=True, layout="constrained")
    for ax, N in zip(axes, (20, 40)):
        s = h["N"] == N
        for j, (d, color, name) in enumerate(((h, AQUA, "without clamped input"), (c, VIOLET, "with clamped input"))):
            theory(ax, N, 0.6, 3.1, color, PLS + ("$(P, N)$", "$(P, N+1)$")[j], dim=N + j)
            for n, filled in ((10_000, True), (100, False)):
                points(ax, d["alpha"][s], within(d, n)[s], d["n_d"], color, MARK[j],
                       name + rf", $n_{{max}}=10^{int(np.log10(n))}$", filled, ms=4)
        alpha_axes(ax, 0.95, 3.1, rf"$N={N}$")
    axes[0].set_ylabel(f"{QLS} (symbols), {PLS} (lines)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, columnspacing=1.5)
    save(fig, "clamp")
    for i, (N, P) in enumerate(zip(h["N"], h["P"])):
        a, b = (x["converged"][i] & (x["epochs"][i] <= 100) for x in (h, c))
        sa, sb = h["kappa"][i] > 0, c["kappa"][i] > 0
        print(f"clamp N={N} alpha={P / N:.2f}: n=100 Q {a.mean():.3f} -> {b.mean():.3f} (gained "
              f"{(b & ~a).sum()}, lost {(a & ~b).sum()}); n=1e4 {h['converged'][i].mean():.3f} -> "
              f"{c['converged'][i].mean():.3f}; separable {sa.mean():.3f} -> {sb.mean():.3f}; "
              f"theory {p_ls(P, N):.3f} -> {p_ls(P, N + 1):.3f}; first 50 sets: {a[:50].sum()} -> {b[:50].sum()}")


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    TAB.mkdir(exist_ok=True)
    import sys
    for name in sys.argv[1:] or ["required", "cutoffs", "tail", "size", "embedding", "margin_c", "clamp"]:
        globals()[f"fig_{name}"]()
