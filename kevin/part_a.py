"""Check the two-bead gyration identity for every sweep in a pilot trajectory."""

import argparse
from pathlib import Path

import numpy as np


def check_geometry(trajectory):
    """Return the number of checked sweeps or raise ValueError on a mismatch."""
    with np.load(trajectory, allow_pickle=False) as run:
        coordinates = run["coordinates"]
        rg2 = run["rg2"]
    if coordinates.ndim != 3 or coordinates.shape[1:] != (2, 3):
        raise ValueError("expected coordinates with shape (sweeps, 2, 3)")
    sweeps = len(coordinates)
    if sweeps == 0 or rg2.shape != (sweeps,):
        raise ValueError("expected at least one sweep and one rg2 per sweep")
    if not np.isfinite(coordinates).all() or not np.isfinite(rg2).all():
        raise ValueError("the trajectory contains nonfinite measurements")
    bond = coordinates[:, 1] - coordinates[:, 0]
    expected = np.sum(bond**2, axis=1) / 4
    matches = np.isclose(rg2, expected, rtol=1e-7, atol=1e-12)
    if not matches.all():
        sweep = int(np.flatnonzero(~matches)[0]) + 1
        raise ValueError(f"two-bead geometry disagrees with rg2 at sweep {sweep}")
    return sweeps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path, help="NPZ file from a two-bead pilot")
    args = parser.parse_args()
    try:
        sweeps = check_geometry(args.trajectory)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))
    print(f"Two-bead geometry verified for {sweeps} sweeps.")


if __name__ == "__main__":
    main()
