"""Check the Part A quadrature against closed forms.

Run from the repository root:  python -m unittest kevin.test_part_a
"""

import unittest

from kevin.part_a import moment
from vendor.course.polymer_mcmc import K_BOND, R0


class QuadratureTests(unittest.TestCase):
    def test_matches_gaussian_closed_form(self):
        # Extending the lower limit to -infinity turns both integrals into Gaussian moments:
        # <d> = (r0^3 + 3 r0 s2) / (r0^2 + s2) with s2 = T / (2k). The change is of order
        # exp(-k r0^2 / T), far below 1e-10 at these temperatures.
        for T in (0.5, 1.0, 2.0):
            s2 = T / (2 * K_BOND)
            closed_form = (R0**3 + 3 * R0 * s2) / (R0**2 + s2)
            self.assertAlmostEqual(moment(3, T, 1e-12) / moment(2, T, 1e-12), closed_form, places=10)

    def test_leading_order(self):
        # At low T the shift <d> - r0 approaches the handout's T / (k r0).
        T = 0.01
        shift = moment(3, T, 1e-12) / moment(2, T, 1e-12) - R0
        self.assertAlmostEqual(shift / (T / (K_BOND * R0)), 1, places=3)


if __name__ == "__main__":
    unittest.main()
