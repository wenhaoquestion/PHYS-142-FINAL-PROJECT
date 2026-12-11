"""Extension: pivot moves (handout p. 8, "Possible extensions").

The move
    Choose an interior bead k (1 <= k <= N-2), one side of it and a rotation R, all
    uniformly at random, and rotate every bead j on that side about bead k:
        r_j  ->  r_k + R (r_j - r_k).
    A rotation keeps every distance inside the moved piece and every distance to bead k,
    so no bond length changes. Only Lennard-Jones pairs between the two sides change.

Why the proposal is symmetric, q(x'|x) = q(x|x')
    The way back from x' to x is the same bead k (it does not move), the same side and
    the inverse rotation R^-1. Bead and side have the same probabilities both ways, and a
    uniformly random rotation is as likely as its inverse. So both directions are equally
    likely, and plain Metropolis, min(1, exp(-dU/T)), needs no Hastings factor.

Why pivots are mixed with single-bead moves
    Pivots never change a bond length, so on their own they would never sample the
    springs. Each attempted move is a pivot with probability 1/N (about one per sweep)
    and the course's single-bead Gaussian move otherwise. Each kind obeys detailed
    balance on its own, so the mixture does too.

The comparison
    The same chain is run with single-bead moves only and with pivots mixed in, and the
    integrated autocorrelation time of Rg^2 is measured with kevin/uncertainty.py. Each
    kind of move costs one full energy evaluation here, so a sweep (N attempted moves)
    costs the same in both runs and tau in sweeps is a fair comparison.

Run from the repository root (the runs are independent, so they can run in parallel):
    python -m kevin.pivot 16 4 100000 single     # N = 16, T = 4, 100,000 sweeps, single-bead moves only
    python -m kevin.pivot 16 4 100000 pivot      # the same chain with pivot moves mixed in
    python -m kevin.pivot plot 4 kevin/figures/pivot.pdf
"""

import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write image files only; never open a window
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

from kevin.uncertainty import mean_with_error
from vendor.course.polymer_mcmc import energy, radius_of_gyration_sq, straight_chain

STEP = 0.1                       # single-bead Gaussian step, as in Parts A-C
SEED = 142                       # every run uses this seed
OUTPUTS = Path("kevin/outputs")  # where each run saves its Rg^2 series and results


def rotate(x, k, side, R):
    """Rotate the beads in `side` (a slice of bead indices) about bead k by the rotation matrix R."""
    x_new = x.copy()
    x_new[side] = x[k] + (x[side] - x[k]) @ R.T  # r_j -> r_k + R (r_j - r_k), one row per bead
    return x_new


def pivot(x, rng):
    """Propose a pivot move: a random interior bead, a random side and a uniformly random rotation."""
    n = len(x)
    k = rng.integers(1, n - 1)                                     # bead 1 .. N-2
    side = slice(k + 1, n) if rng.random() < 0.5 else slice(0, k)  # the beads after k, or before k
    return rotate(x, k, side, Rotation.random(random_state=rng).as_matrix())


def sample(n_beads, T, n_sweeps, p_pivot, rng):
    """Metropolis from a straight chain. Each attempted move is a pivot with probability p_pivot.

    Returns Rg^2 after every sweep (N attempted moves) and the acceptance fractions of
    single-bead moves and pivots.
    """
    x = straight_chain(n_beads)
    u = energy(x)
    rg2 = np.empty(n_sweeps)
    tried, accepted = np.zeros(2), np.zeros(2)  # index 0: single-bead moves, 1: pivots
    for sweep in range(n_sweeps):
        for _ in range(n_beads):
            kind = int(rng.random() < p_pivot)
            if kind == 1:
                x_new = pivot(x, rng)
            else:                                # the course's single-bead move
                x_new = x.copy()
                x_new[rng.integers(n_beads)] += rng.normal(0.0, STEP, size=3)
            u_new = energy(x_new)
            tried[kind] += 1
            if u_new <= u or rng.random() < np.exp(-(u_new - u) / T):  # Metropolis rule
                x, u = x_new, u_new
                accepted[kind] += 1
        rg2[sweep] = radius_of_gyration_sq(x)
    return rg2, accepted / np.maximum(tried, 1)  # max(..., 1) avoids 0/0 when no pivots are tried


def run(n_beads, T, n_sweeps, moves):
    """Sample one chain with moves = "single" or "pivot", then print and save tau_int of Rg^2."""
    p_pivot = 1 / n_beads if moves == "pivot" else 0.0
    start = time.perf_counter()
    rg2, acceptance = sample(n_beads, T, n_sweeps, p_pivot, np.random.default_rng(SEED))
    seconds = time.perf_counter() - start
    burn_in = n_sweeps // 5                      # drop the first 20%: the chain starts straight
    kept = rg2[burn_in:]
    try:
        mean, error, tau, window = mean_with_error(kept)
        tau_error = tau * np.sqrt(2 * (2 * window + 1) / len(kept))  # Sokal's error of tau_int
    except ValueError:                           # the run is too short to measure tau
        mean, error, tau, tau_error = kept.mean(), np.nan, np.nan, np.nan
    print(f"N = {n_beads}, T = {T:g}, {moves} moves: acceptance {acceptance[0]:.2f} single-bead, "
          f"{acceptance[1]:.2f} pivot; <Rg^2> = {mean:.3f} +/- {error:.3f}; "
          f"tau_int = {tau:.1f} +/- {tau_error:.1f} sweeps ({n_sweeps} sweeps in {seconds:.0f} s)")
    OUTPUTS.mkdir(exist_ok=True)
    np.savez(OUTPUTS / f"pivot_N{n_beads}_T{T:g}_{moves}.npz", n_beads=n_beads, temperature=T,
             moves=moves, rg2=rg2, burn_in=burn_in, acceptance=acceptance, mean=mean, error=error,
             tau=tau, tau_error=tau_error, seconds=seconds)


def plot(T, figure):
    """Print the comparison at temperature T and plot tau_int of Rg^2 against N."""
    runs = {}
    for path in OUTPUTS.glob(f"pivot_N*_T{T:g}_*.npz"):
        r = np.load(path)
        runs[str(r["moves"]), int(r["n_beads"])] = r
    sizes = sorted({n for _, n in runs})

    # Table: tau of each sampler and their ratio. <Rg^2> must agree, because pivots
    # change how fast the chain is sampled, not what is sampled.
    print(f"T = {T:g}")
    for n in sizes:
        s, p = runs.get(("single", n)), runs.get(("pivot", n))
        if s is None or p is None:
            continue
        gap = (p["mean"] - s["mean"]) / np.hypot(p["error"], s["error"])
        print(f"  N = {n:2d}: tau_int {s['tau']:7.1f} -> {p['tau']:5.1f} sweeps "
              f"(x{s['tau'] / p['tau']:.0f} shorter); <Rg^2> {s['mean']:.3f} vs {p['mean']:.3f} "
              f"({gap:+.1f} standard errors); pivot acceptance {p['acceptance'][1]:.2f}")

    plt.rcParams["font.size"] = 9
    fig, ax = plt.subplots(figsize=(3.4, 2.6), layout="constrained")
    for moves, color, label in (("single", "#2a78d6", "single-bead moves"),
                                ("pivot", "#eb6834", "with pivot moves")):
        n = [m for m in sizes if (moves, m) in runs]
        ax.errorbar(n, [runs[moves, m]["tau"] for m in n], yerr=[runs[moves, m]["tau_error"] for m in n],
                    marker="o", markersize=3, color=color, label=label)
    ax.set(xscale="log", yscale="log", xlabel="Number of beads $N$",
           ylabel=r"$\tau_{\rm int}$ of $R_g^2$ (sweeps)")  # no title: the caption gives T
    ax.set_xticks(sizes, [str(m) for m in sizes])  # label each N that was run
    ax.set_xticks([], minor=True)
    ax.legend()
    fig.savefig(figure, dpi=200)
    print(f"Saved {figure}")


if __name__ == "__main__":
    if sys.argv[1] == "plot":
        plot(float(sys.argv[2]), sys.argv[3])
    else:
        run(int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
