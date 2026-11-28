"""Full-energy reference for a hydrophobic/polar bead-spring chain (Eq. 15)."""

import numpy as np

from vendor.course.polymer_mcmc import K_BOND, R0


def hp_energy(x, types):
    """Return the energy of an (N, 3) conformation with one H/P label per bead.

    A nonbonded pair at zero distance has infinite repulsive energy. Bonded
    neighbors interact only through the harmonic spring, even at zero distance.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != 3 or len(x) == 0:
        raise ValueError("x must contain at least one bead and have shape (N, 3)")
    if not np.isfinite(x).all():
        raise ValueError("bead coordinates must be finite")
    labels = np.asarray(list(types) if isinstance(types, str) else types)
    if labels.shape != (len(x),) or not np.isin(labels, ["H", "P"]).all():
        raise ValueError("types must contain one H or P per bead")

    bond_lengths = np.linalg.norm(np.diff(x, axis=0), axis=1)
    u_bond = K_BOND * np.sum((bond_lengths - R0) ** 2)

    i, j = np.triu_indices(len(x), k=2)
    distance_sq = np.sum((x[i] - x[j]) ** 2, axis=1)
    if np.any(distance_sq == 0):
        return np.inf
    both_h = (labels[i] == "H") & (labels[j] == "H")
    with np.errstate(over="ignore"):
        inv_r6 = distance_sq ** -3
        u_pairs = np.sum(4.0 * inv_r6 * (inv_r6 - both_h))
    return float(u_bond + u_pairs)
