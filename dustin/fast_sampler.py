"""Dustin's implementation workspace for the shared single-bead sampler.

Begin with the energy change from moving one bead and compare it with two
full energy evaluations in vendor/course/polymer_mcmc.py or hp_reference.py.
After those checks, integrate the local update into a symmetric sampler and
preserve the trajectory format in run_pilot.py for Wing and Luca. Add the
two biased proposal modes for Part C after handing off the symmetric mode.

The working pilot is available at the repository root in run_pilot.py.
"""


import numpy as np

K_BOND = 50.0
R0 = 1.0


def dustin_pair_energy(ri, rj, i, j, types):

    r = np.linalg.norm(ri - rj)

    # Harmonic bond between neighboring beads
    if abs(i - j) == 1:
        return K_BOND * (r - R0)**2

    # Prevent overlapping nonbonded beads
    if r == 0:
        return np.inf

    # Determine whether both beads are hydrophobic
    if types[i] == "H" and types[j] == "H":
        c = 1.0
    else:
        c = 0.0

    # Lennard-Jones interaction
    return 4 * (1 / r**12 - c / r**6)
