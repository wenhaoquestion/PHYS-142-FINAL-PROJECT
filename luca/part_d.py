"""Count nonbonded contacts in the last frame of a polymer pilot."""

import argparse
from pathlib import Path

import numpy as np


def contact_counts(frame, sequence):
    """Return the total and H–H counts, counting each nonbonded pair once."""
    if frame.shape != (len(sequence), 3) or set(sequence) - {"H", "P"}:
        raise ValueError("Expected one H/P label per bead in a three-dimensional frame.")
    first, second = np.triu_indices(len(sequence), k=2)
    distances = np.linalg.norm(frame[first] - frame[second], axis=1)
    contacts = distances < 1.5
    is_h = np.array(list(sequence)) == "H"
    hh_contacts = contacts & is_h[first] & is_h[second]
    return np.count_nonzero(contacts), np.count_nonzero(hh_contacts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path, help="NPZ file saved by run_pilot.py")
    args = parser.parse_args()
    with np.load(args.trajectory) as run:
        sequence = str(run["sequence"].item())
        frame = run["coordinates"][-1]
    total, hh = contact_counts(frame, sequence)
    print(f"{sequence}, last frame: {total} nonbonded contacts, {hh} H–H contacts")


if __name__ == "__main__":
    main()
