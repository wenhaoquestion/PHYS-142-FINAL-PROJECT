"""Check the pivot move in kevin/pivot.py.

Run from the repository root:  python -m unittest kevin.test_pivot
"""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from kevin.pivot import pivot, rotate, sample
from kevin.uncertainty import mean_with_error


def random_chain(n, rng):
    """A random walk of n beads with steps of length 1 (so every bond length is exactly 1)."""
    steps = rng.normal(size=(n - 1, 3))
    steps /= np.linalg.norm(steps, axis=1, keepdims=True)
    return np.vstack([np.zeros(3), np.cumsum(steps, axis=0)])


class PivotTests(unittest.TestCase):
    def test_bond_lengths_kept_and_one_side_fixed(self):
        # A pivot is a rotation about bead k, so every bond length stays the same,
        # and the side that does not move contains one end of the chain.
        rng = np.random.default_rng(1)
        x = random_chain(10, rng)
        for _ in range(100):
            y = pivot(x, rng)
            np.testing.assert_allclose(np.linalg.norm(np.diff(y, axis=0), axis=1), 1.0)
            self.assertTrue(np.allclose(y[0], x[0]) or np.allclose(y[-1], x[-1]))

    def test_inverse_rotation_undoes_the_move(self):
        # The way back uses the same bead and side with R^-1 = R^T (R is orthogonal).
        # A uniformly random rotation is as likely as its inverse, so q(x'|x) = q(x|x').
        x = random_chain(10, np.random.default_rng(2))
        R = Rotation.random(random_state=3).as_matrix()
        y = rotate(x, 4, slice(5, 10), R)
        self.assertFalse(np.allclose(y, x))
        np.testing.assert_allclose(rotate(y, 4, slice(5, 10), R.T), x)

    def test_same_average_as_single_bead_moves(self):
        # Pivots change how fast the chain is sampled, not what is sampled:
        # <Rg^2> must agree with the course's single-bead sampler.
        n, T, sweeps = 6, 4.0, 6000
        results = []
        for p_pivot in (0.0, 1 / n):
            rg2, _ = sample(n, T, sweeps, p_pivot, np.random.default_rng(11))
            mean, error, _, _ = mean_with_error(rg2[sweeps // 5:])
            results.append((mean, error))
        (m1, e1), (m2, e2) = results
        self.assertLess(abs(m1 - m2), 3 * np.hypot(e1, e2))


if __name__ == "__main__":
    unittest.main()
