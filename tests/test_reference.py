import unittest

import numpy as np

from hp_reference import hp_energy
from run_pilot import run_pilot
from vendor.course import polymer_mcmc as course


class EnergyTests(unittest.TestCase):
    def test_three_beads_have_one_nonbonded_pair(self):
        x = course.straight_chain(3)
        self.assertEqual(hp_energy(x, "HPH"), 4 * (2**-12 - 2**-6))
        self.assertEqual(hp_energy(x, "HHP"), 4 * 2**-12)
        self.assertEqual(hp_energy(x, "PPP"), 4 * 2**-12)

    def test_all_h_matches_course_energy(self):
        rng = np.random.default_rng(22)
        for n in (2, 3, 16, 32):
            x = course.straight_chain(n) + rng.normal(0, 0.15, (n, 3))
            self.assertAlmostEqual(hp_energy(x, "H" * n), course.energy(x))

    def test_overlap_and_sequence_length(self):
        x = course.straight_chain(3)
        x[2] = x[0]
        self.assertEqual(hp_energy(x, "HPP"), np.inf)
        with self.assertRaises(ValueError):
            hp_energy(x, "HP")


class PilotTests(unittest.TestCase):
    def test_same_seed_reproduces_the_course_sampler(self):
        run = run_pilot("HHHH", temperature=1.3, sweeps=30, step=0.15, seed=12)
        energy, rg2, acceptance, last = course.metropolis(
            course.straight_chain(4), 1.3, 30, 0.15, np.random.default_rng(12)
        )
        np.testing.assert_array_equal(run["energy"], energy)
        np.testing.assert_array_equal(run["rg2"], rg2)
        np.testing.assert_array_equal(run["coordinates"][-1], last)
        self.assertEqual(run["accepted"].sum() / 120, acceptance)

    def test_mixed_trajectory_uses_its_own_sequence_at_every_sweep(self):
        run = run_pilot("HPPH", temperature=0.3, sweeps=12)
        for x, energy, rg2 in zip(run["coordinates"], run["energy"], run["rg2"]):
            self.assertAlmostEqual(hp_energy(x, "HPPH"), energy)
            self.assertAlmostEqual(course.radius_of_gyration_sq(x), rg2)

    def test_two_bead_geometry(self):
        run = run_pilot(sweeps=20)
        bond = run["coordinates"][:, 1] - run["coordinates"][:, 0]
        np.testing.assert_allclose(run["rg2"], (bond**2).sum(axis=1) / 4)


if __name__ == "__main__":
    unittest.main()
