"""Inspect one all-H pilot before choosing burn-in and production settings."""

import argparse
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path, help="NPZ file from run_pilot.py")
    args = parser.parse_args()

    with np.load(args.trajectory) as run:
        sequence = str(run["sequence"].item())
        if set(sequence) != {"H"}:
            parser.error("Part B uses an all-H chain")
        n = len(sequence)
        energy_per_bead = run["energy"] / n
        rg2 = run["rg2"]
        acceptance = run["accepted"].sum() / (n * len(rg2))
        print(f"Pilot: {n} beads, T={float(run['temperature']):g}, {len(rg2)} saved sweeps")
        print(f"First and last U/N: {energy_per_bead[0]:.4f}, {energy_per_bead[-1]:.4f}")
        print(f"First and last Rg²: {rg2[0]:.4f}, {rg2[-1]:.4f}")
        print(f"Fraction of attempted moves accepted: {acceptance:.3f}")


if __name__ == "__main__":
    main()
