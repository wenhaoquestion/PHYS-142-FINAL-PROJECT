"""Check the Wing sampler against the independent full-energy course baseline."""

import unittest

import numpy as np

from vendor.course import polymer_mcmc as course
from wing.sampler import initial_state, move_delta, simulate


class WingSamplerTests(unittest.TestCase):
    def test_local_move_against_full_energy(self):
        rng = np.random.default_rng(241)
        for n in (2, 16, 32):
            for start in ("straight", "compact"):
                x = initial_state(n, start) + rng.normal(0, 0.06, size=(n, 3))
                for bead in (0, n // 2, n - 1):
                    trial = x.copy()
                    trial[bead] += rng.normal(0, 0.12, size=3)
                    delta = course.energy(trial) - course.energy(x)
                    np.testing.assert_allclose(move_delta(x, bead, trial[bead]), delta,
                                               rtol=1e-11, atol=1e-10)

    def test_frames_match_course_observables_and_choice_of_stride(self):
        for n, start in ((16, "straight"), (32, "compact")):
            args = dict(n=n, temperature=0.8, sweeps=56, step=0.15, seed=17, start=start)
            every = simulate(**args, save_every=1, coordinates=True)
            spaced = simulate(**args, save_every=7)
            for t, x in enumerate(every["coordinates"]):
                self.assertAlmostEqual(course.energy(x), every["energy"][t], places=9)
                self.assertAlmostEqual(course.radius_of_gyration_sq(x), every["rg2"][t], places=10)
            for key in ("energy", "rg2"):
                np.testing.assert_array_equal(every[key][6::7], spaced[key])
            np.testing.assert_array_equal(every["accepted"].reshape(-1, 7).sum(axis=1),
                                          spaced["accepted"])

    def test_rejections_still_emit_the_state(self):
        run = simulate(16, 0.4, 10, 1e6, 17, start="compact", save_every=1)
        self.assertFalse(np.any(run["accepted"]))
        np.testing.assert_array_equal(run["rg2"], np.full(10, run["rg2"][0]))
        np.testing.assert_array_equal(run["energy"], np.full(10, run["energy"][0]))


if __name__ == "__main__":
    unittest.main()
