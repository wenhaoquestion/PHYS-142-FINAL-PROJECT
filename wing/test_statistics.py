"""Independent numerical checks for the Part B trajectory reduction."""

import unittest

import numpy as np

from wing.statistics import summarize, tau_int


class StatisticsTests(unittest.TestCase):
    def test_pooled_and_delete_block_statistics_match_direct_recalculation(self):
        rng = np.random.default_rng(842)
        energies = rng.normal(2, 1, (3, 604))
        rg2 = rng.lognormal(size=energies.shape)
        result = summarize(energies, rg2, 16, 0.8, 5)

        def direct(u, r):
            return np.array([np.sqrt(r.mean()), u.mean() / 16, u.var() / (16 * 0.8**2)])

        names = ("size", "energy_per_bead", "cv_per_bead")
        np.testing.assert_allclose([result[key] for key in names], direct(energies, rg2))
        n_blocks = result["blocks_per_replica"]
        block_size = result["block_frames"]
        used = n_blocks * block_size
        u_blocks = energies[:, :used].reshape(-1, block_size)
        r_blocks = rg2[:, :used].reshape(-1, block_size)
        estimates = []
        for dropped in range(len(u_blocks)):
            keep = np.arange(len(u_blocks)) != dropped
            estimates.append(direct(u_blocks[keep], r_blocks[keep]))
        stderr = np.sqrt((len(estimates) - 1) * np.var(estimates, axis=0))
        np.testing.assert_allclose([result[key + "_se"] for key in names], stderr)
        self.assertAlmostEqual(result["tau_rg2_sweeps"], 5 * max(map(tau_int, rg2)))

    def test_autocorrelation_against_known_process(self):
        rng = np.random.default_rng(142)
        noise = rng.normal(size=40_000)
        self.assertAlmostEqual(tau_int(noise), 0.5, delta=0.05)
        # A stationary AR(1) has tau = (1 + phi) / [2(1 - phi)].
        phi = 0.8
        series = noise.copy()
        for i in range(1, len(series)):
            series[i] += phi * series[i - 1]
        self.assertAlmostEqual(tau_int(series[200:]), 4.5, delta=0.6)

    def test_distinct_starts_and_stuck_trace(self):
        rng = np.random.default_rng(47)
        energies = rng.normal(size=(2, 431))
        rg2 = rng.uniform(1, 2, energies.shape)
        energies[1] += 5
        rg2[1] += 3
        result = summarize(energies, rg2, 32, 0.6)
        self.assertGreater(result["split_rhat_rg2"], 2)
        self.assertGreater(result["split_rhat_energy"], 2)
        result = summarize(energies[0], np.ones(431), 32, 0.6)
        self.assertTrue(np.isnan(result["tau_rg2_sweeps"]))
        self.assertFalse(result["block_adequate"])


if __name__ == "__main__":
    unittest.main()
