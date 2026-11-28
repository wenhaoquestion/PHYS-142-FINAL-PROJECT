"""Save an unthinned trajectory from a short, symmetric reference run."""

import argparse
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from hp_reference import hp_energy
from vendor.course import polymer_mcmc as course


def run_pilot(sequence="HH", temperature=1.0, sweeps=1000, step=0.1, seed=142):
    """Start from a straight chain and record the state after every sweep."""
    if len(sequence) < 2 or set(sequence) - {"H", "P"}:
        raise ValueError("the sequence must contain at least two H/P beads")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if not np.isfinite(step) or step <= 0:
        raise ValueError("step must be finite and positive")
    if sweeps < 1 or seed < 0:
        raise ValueError("sweeps must be positive and the seed nonnegative")

    rng = np.random.default_rng(seed)
    n = len(sequence)
    x = course.straight_chain(n)
    energy = partial(hp_energy, types=sequence) if "P" in sequence else course.energy
    current_energy = energy(x)
    coordinates = np.empty((sweeps, n, 3))
    energies = np.empty(sweeps)
    rg2 = np.empty(sweeps)
    accepted = np.zeros(sweeps, dtype=int)

    # Mirror the course proposal and keep coordinates for tensor/contact analysis.
    for sweep in range(sweeps):
        for _ in range(n):
            bead = rng.integers(n)
            trial = x.copy()
            trial[bead] += rng.normal(0.0, step, size=3)
            trial_energy = energy(trial)
            delta = trial_energy - current_energy
            if delta <= 0 or rng.random() < np.exp(-delta / temperature):
                x, current_energy = trial, trial_energy
                accepted[sweep] += 1
        coordinates[sweep] = x
        energies[sweep] = current_energy
        rg2[sweep] = course.radius_of_gyration_sq(x)

    return {
        "coordinates": coordinates,
        "energy": energies,
        "rg2": rg2,
        "accepted": accepted,
        "sequence": sequence,
        "temperature": temperature,
        "step": step,
        "seed": seed,
        "start": "straight",
        "proposal": "symmetric",
        "save_every_sweeps": 1,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", default="HH", help="H/P labels, one per bead")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--sweeps", type=int, default=1000)
    parser.add_argument("--step", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=142)
    parser.add_argument("--output", type=Path, default=Path("outputs/pilot.npz"))
    args = parser.parse_args()
    if args.output.suffix != ".npz":
        parser.error("--output must end in .npz")
    try:
        trace = run_pilot(args.sequence, args.temperature, args.sweeps, args.step, args.seed)
    except ValueError as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, delete=False) as tmp:
        temporary_path = Path(tmp.name)
    try:
        with temporary_path.open("wb") as stream:
            np.savez_compressed(stream, **trace)
        temporary_path.replace(args.output)
    finally:
        temporary_path.unlink(missing_ok=True)
    fraction = trace["accepted"].sum() / (args.sweeps * len(args.sequence))
    print(f"Saved {args.sweeps} sweeps to {args.output} (acceptance {fraction:.3f}).")


if __name__ == "__main__":
    main()
