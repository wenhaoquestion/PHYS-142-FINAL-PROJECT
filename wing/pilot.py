"""Compare proposal scales and starting states before the Part B scan.

Run `python -m wing.pilot` from the repository root. The table records four
successive 20,000-sweep windows for each independently seeded run. Acceptance
uses the last two windows, after the largest initial relaxation. The production
scan uses separate seeds.

The coefficient 0.12 in step = coefficient * sqrt(T) was the only tested choice
with 30--50% acceptance at every pilot setting. For N=32 at T=0.4 its straight
start dropped from mean Rg²=24.05 to 2.30 between the first and last windows;
the compact start gave 2.34 in both. At T=5 the final windows still differed
(15.39 and 8.32). These results motivate discarding the full pilot length in
production and checking agreement between starts after longer sampling.
"""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from wing.sampler import simulate


SWEEPS = 80_000
STRIDE = 10


def measure(job):
    seed, (n, temperature, scale, start) = job
    step = scale * np.sqrt(temperature)
    trace = simulate(n, temperature, SWEEPS, step, seed, start=start,
                     save_every=STRIDE, coordinates=False)
    energies = np.split(trace["energy"] / n, 4)
    radii_squared = np.split(trace["rg2"], 4)
    accepted = trace["accepted"][len(trace["energy"]) // 2:].sum()
    row = {
        "n": n, "temperature": temperature, "scale": scale, "step": f"{step:.9f}",
        "start": start, "seed": seed, "sweeps": SWEEPS, "save_every_sweeps": STRIDE,
        "acceptance_last_half": f"{accepted / (n * SWEEPS / 2):.6f}",
    }
    for quarter, (energy, rg2) in enumerate(zip(energies, radii_squared), start=1):
        row[f"energy_per_bead_q{quarter}"] = f"{energy.mean():.6f}"
        row[f"mean_rg2_q{quarter}"] = f"{rg2.mean():.6f}"
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("wing/data/pilot.csv"))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    configurations = product((16, 32), (0.4, 1.5, 5.0), (0.12, 0.18, 0.24),
                             ("straight", "compact"))
    jobs = enumerate(configurations, start=51_001)
    # The first call also compiles the native kernel before worker threads start.
    first = measure(next(jobs))
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        remaining = list(executor.map(measure, jobs))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=first.keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows([first, *remaining])
    print(f"Wrote {1 + len(remaining)} pilot runs to {args.output}")


if __name__ == "__main__":
    main()
