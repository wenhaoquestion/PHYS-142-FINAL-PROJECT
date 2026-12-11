"""Error bars for the mean of correlated Monte Carlo measurements (Lab 12 conventions).

Successive MCMC samples are correlated, so the textbook error s / sqrt(M) is too
small. For M equally spaced samples with standard deviation s:

    rho(t)  = autocorrelation at lag t (lag in units of the sample spacing)
    tau_int = 1/2 + sum_{t=1}^{W} rho(t)      integrated autocorrelation time
    SE      = s * sqrt(2 tau_int / M)         standard error of the mean

Independent samples have tau_int = 1/2, which gives back s / sqrt(M).

Cutoff W: far out, rho(t) is only noise, so we stop at the first lag with
W >= 5 tau_int(W) (Sokal's window). For an exponential decay this misses < 1%.

Time unit: tau_int is in units of the spacing between saved samples. Multiply by
the number of sweeps between saved samples to quote it in sweeps.

Cross-check: cut the series into B consecutive blocks of L = M / B samples, with
L much longer than tau_int. The block means are then nearly independent, so
SE ≈ std(block means) / sqrt(B). The estimate stops changing once L is long
enough; for the two-bead run (tau_int ≈ 2 sweeps) that happens by L ≈ 50.
"""

import numpy as np


def mean_with_error(x):
    """Return (mean, SE, tau_int, W) for equally spaced samples x."""
    x = np.asarray(x, dtype=float)
    m = len(x)
    dx = x - x.mean()
    variance = dx @ dx / m  # rho(t) below uses the same 1/M, so rho(0) = 1
    tau = 0.5
    for t in range(1, m):
        tau += dx[:-t] @ dx[t:] / m / variance  # add rho(t)
        if t >= 5 * tau:                         # the window rule above
            return x.mean(), x.std(ddof=1) * np.sqrt(2 * tau / m), tau, t
    raise ValueError("the series is too short for its correlation time")


def blocking_error(x, blocks=50):
    """Standard error of the mean from `blocks` equal, consecutive blocks (a cross-check).

    The second argument is the number of blocks, not their length; dustin/part_c.py
    relies on this. Each block, len(x) // blocks samples, must be much longer than tau_int.
    """
    x = np.asarray(x, dtype=float)
    size = len(x) // blocks                                         # samples per block
    means = x[: size * blocks].reshape(blocks, size).mean(axis=1)  # drop the few leftover samples
    return means.std(ddof=1) / np.sqrt(blocks)
