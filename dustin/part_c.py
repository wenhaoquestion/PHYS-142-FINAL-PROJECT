"""Check the gyration tensor trace against rg2 in one symmetric pilot."""

import argparse
from pathlib import Path

import numpy as np


def check_tensor_trace(path):
    with np.load(path, allow_pickle=False) as run:
        if run["proposal"].item() != "symmetric":
            raise ValueError("this pilot check expects a symmetric proposal")
        coordinates = run["coordinates"]
        rg2 = run["rg2"]

    if coordinates.ndim != 3 or coordinates.shape[2] != 3:
        raise ValueError("coordinates must have shape (sweeps, beads, 3)")
    sweeps, beads, _ = coordinates.shape
    if sweeps == 0 or beads < 2 or rg2.shape != (sweeps,):
        raise ValueError("expected at least one sweep, two beads and one rg2 per sweep")
    if not np.isfinite(coordinates).all() or not np.isfinite(rg2).all():
        raise ValueError("coordinates and rg2 must be finite")
    centered = coordinates - coordinates.mean(axis=1, keepdims=True)
    diagonals = (centered ** 2).mean(axis=1)
    trace = diagonals.sum(axis=1)
    max_error = np.max(np.abs(trace - rg2))
    if not np.allclose(trace, rg2, rtol=1e-10, atol=1e-12):
        raise ValueError(f"tensor trace disagrees with rg2 (max error {max_error:.3g})")
    print(f"Checked {sweeps} symmetric sweeps of {beads} beads.")
    print(f"Maximum absolute difference between Sxx + Syy + Szz and rg2 = {max_error:.3g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path, help="pilot trajectory in NPZ format")
    args = parser.parse_args()
    try:
        check_tensor_trace(args.trajectory)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
