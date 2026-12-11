"""Check kevin/uncertainty.py on series whose answers are known exactly.

Run from the repository root:  python -m unittest kevin.test_uncertainty
"""

import unittest

import numpy as np

from kevin.uncertainty import blocking_error, mean_with_error


class UncertaintyTests(unittest.TestCase):
    def test_independent_draws(self):
        # Independent samples have tau_int = 1/2, so the error must equal s / sqrt(M),
        # and the blocking estimate (1000 blocks of 100 samples) must agree.
        x = np.random.default_rng(1).normal(size=100_000)
        _, error, tau, _ = mean_with_error(x)
        self.assertAlmostEqual(tau, 0.5, delta=0.02)
        self.assertAlmostEqual(error, x.std(ddof=1) / np.sqrt(len(x)), delta=0.03 * error)
        self.assertAlmostEqual(blocking_error(x, 1000), error, delta=0.3 * error)

    def test_counts_blocks(self):
        # The second argument is the number of blocks (dustin/part_c.py relies on this).
        # Two blocks with means 0 and 1: std = 0.7071, so SE = 0.7071 / sqrt(2) = 0.5.
        x = np.r_[np.zeros(50), np.ones(50)]
        self.assertAlmostEqual(blocking_error(x, 2), 0.5)

    def test_correlated_series(self):
        # Lab 12's AR(1) series x_t = r x_(t-1) + sqrt(1 - r^2) e_t has unit variance and
        # rho(t) = r^t, so tau_int = (1 + r) / (2 (1 - r)) = 4.5 for r = 0.8, and the
        # exact standard error is sqrt(2 tau_int / M). Blocking uses 2000 blocks of 100
        # samples, about 20 tau_int each.
        r, m = 0.8, 200_000
        e = np.random.default_rng(142).normal(size=m)
        x = np.empty(m)
        x[0] = e[0]
        for t in range(1, m):
            x[t] = r * x[t - 1] + np.sqrt(1 - r**2) * e[t]
        _, error, tau, _ = mean_with_error(x)
        exact = np.sqrt(2 * 4.5 / m)
        self.assertAlmostEqual(tau, 4.5, delta=0.3)
        self.assertAlmostEqual(error, exact, delta=0.05 * exact)
        self.assertAlmostEqual(blocking_error(x, 2000), exact, delta=0.3 * exact)


if __name__ == "__main__":
    unittest.main()
