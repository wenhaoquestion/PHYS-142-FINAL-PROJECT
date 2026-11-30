"""Part A: check the sampler on two beads joined by one spring.

Physics (handout Eq. 12 with N = 2)
    Two beads have no Lennard-Jones pair (that needs |i - j| >= 2), so the energy
    is a single spring, U = k (d - r0)^2, with d = |r2 - r1|, k = 50 and r0 = 1
    in reduced units.

    The Boltzmann weight exp(-U/T) depends only on the bond length d, not on the
    bond's direction. Bonds of length d can point anywhere on a sphere of area
    4 pi d^2, so longer bonds have more room:

        P(d) ∝ d^2 exp(-k (d - r0)^2 / T)
        <d>  = ∫ d^3 exp(-k (d - r0)^2 / T) dd / ∫ d^2 exp(-k (d - r0)^2 / T) dd,  d >= 0

    Leading order: write d = r0 + x. exp(-k x^2 / T) is a narrow Gaussian with
    variance s2 = T / (2k) (0.01 at T = 1). Extending it to x = -infinity changes
    the integrals only by about exp(-k r0^2 / T) = exp(-50), and its odd moments
    vanish, so
        <d> = (r0^3 + 3 r0 s2) / (r0^2 + s2) ≈ r0 + 2 s2 / r0 = r0 + T / (k r0),
    which is 1.02 at T = 1.

The script
    1. checks the two-bead geometry, rg2 = d^2 / 4, at every saved sweep;
    2. computes the exact <d> by quadrature, at quad's default and a tighter tolerance;
    3. drops the burn-in and averages d, with an error bar that accounts for
       autocorrelation (kevin/uncertainty.py);
    4. if given a file name, saves the trace and the histogram of d against P(d).

Run from the repository root:
    python run_pilot.py --sequence HH --temperature 1 --sweeps 200000 --step 0.1 --seed 102 --output kevin/outputs/production.npz
    python -m kevin.part_a kevin/outputs/production.npz kevin/figures/bond_length.pdf
"""

import sys

import matplotlib

matplotlib.use("Agg")  # write image files only; never open a window
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad

from kevin.uncertainty import blocking_error, mean_with_error
from vendor.course.polymer_mcmc import K_BOND, R0

BURN_IN = 1000  # sweeps dropped at the start (the chain starts at d = r0, so this is generous)


def moment(n, T, tol=1.49e-8):
    """∫ d^n exp(-k (d - r0)^2 / T) dd over d >= 0. 1.49e-8 is quad's default tolerance."""
    integrand = lambda d: d**n * np.exp(-K_BOND * (d - R0) ** 2 / T)
    return quad(integrand, 0, np.inf, epsabs=tol, epsrel=tol)[0]


def main():
    run = np.load(sys.argv[1])             # a two-bead trajectory saved by run_pilot.py
    T = float(run["temperature"])
    every = int(run["save_every_sweeps"])  # sweeps between saved states (1 for run_pilot.py)

    # 1. Geometry check. The center of mass is the bond's midpoint, so each bead
    #    is d/2 from it and Rg^2 = d^2 / 4.
    x = run["coordinates"]                 # shape (saved sweeps, 2 beads, 3)
    d = np.linalg.norm(x[:, 1] - x[:, 0], axis=1)
    if not np.allclose(run["rg2"], d**2 / 4):
        raise ValueError("rg2 is not d^2/4, so this is not a valid two-bead run")
    print(f"Geometry check passed at all {len(d)} saved sweeps.")

    # 2. Exact <d>. If a much tighter tolerance gives the same digits, they can be trusted.
    exact = moment(3, T, 1e-12) / moment(2, T, 1e-12)
    print(f"Expected bond length <d>, exact by quadrature: {exact:.10f}")
    print(f"  same with quad's default tolerance:          {moment(3, T) / moment(2, T):.10f}")
    print(f"  leading order r0 + T/(k r0):                 {R0 + T / (K_BOND * R0):g}")

    # 3. MCMC <d>. Drop the burn-in and average every later sweep, including the
    #    repeats left by rejected moves (Metropolis counts those too).
    start = BURN_IN // every
    kept = d[start:]
    mean, error, tau, window = mean_with_error(kept)
    acceptance = run["accepted"][start:].sum() / (len(kept) * every * 2)  # 2 attempted moves per sweep
    print(f"Expected bond length <d>, MCMC estimate: {mean:.5f} +/- {error:.5f} from {len(kept)} saved sweeps "
          f"(T = {T:g}, step {float(run['step']):g}, seed {int(run['seed'])}, acceptance {acceptance:.2f})")
    print(f"  tau_int = {tau * every:.2f} sweeps (cutoff W = {window}), "
          f"so about {len(kept) / (2 * tau):.0f} independent samples")
    print(f"  error if correlation is ignored: {kept.std(ddof=1) / np.sqrt(len(kept)):.5f}; "
          f"blocking check, 50 blocks: {blocking_error(kept):.5f}")
    print(f"MCMC - exact: {mean - exact:+.5f}, which is {(mean - exact) / error:+.2f} standard errors")

    # 4. Optional figure (give a file name as the second argument):
    #    (a) the first 2000 saved sweeps of d, (b) the histogram of d against the normalized P(d).
    if len(sys.argv) > 2:
        plt.rcParams["font.size"] = 9
        fig, (a, b) = plt.subplots(2, 1, figsize=(3.4, 4.6), layout="constrained")
        sweeps = np.arange(1, len(d) + 1) * every
        a.plot(sweeps[:2000], d[:2000], color="#2a78d6", linewidth=0.6)
        a.axvline(BURN_IN, color="gray", linestyle="--")
        a.set(title="(a) dashed line: end of burn-in", xlabel="Sweep", ylabel="Bond length $d$")
        # density=True scales the histogram to unit area, like the normalized P(d).
        b.hist(kept, bins=80, density=True, color="#2a78d6", alpha=0.55, label="MCMC")
        grid = np.linspace(kept.min(), kept.max(), 400)
        p = grid**2 * np.exp(-K_BOND * (grid - R0) ** 2 / T) / moment(2, T)
        b.plot(grid, p, color="#eb6834", label="exact $P(d)$")
        b.set(title="(b)", xlabel="Bond length $d$", ylabel="Probability density")
        b.legend(loc="upper right")
        fig.savefig(sys.argv[2], dpi=200)  # dpi only matters for .png; a .pdf stays vector
        print(f"Saved {sys.argv[2]}")


if __name__ == "__main__":
    main()
