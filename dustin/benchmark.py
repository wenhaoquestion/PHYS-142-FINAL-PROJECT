"""Time the course sampler and the compiled sampler on the same workload.

Run from the repository root:  python -m dustin.benchmark
Both samplers start from a straight all-H chain at T = 1 with step 0.1 and
record U and R_g^2 every sweep. Numba compilation is triggered before timing.
Speedup = median course time / median compiled time.
"""

import argparse
import platform
import time

import numpy as np

from dustin import fast_sampler as fs
from vendor.course import polymer_mcmc as course


def median_time(run, repeats):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        run()
        times.append(time.perf_counter() - start)
    return float(np.median(times))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", type=int, nargs="+", default=[16, 32])
    parser.add_argument("--sweeps", type=int, default=500)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    fs.dustin_simulate("H" * 4, 1.0, 2, 0.1, seed=0)  # compile before timing
    print(f"{platform.processor() or platform.machine()}, Python {platform.python_version()}")
    print(f"{'N':>4} {'attempted moves':>16} {'course (s)':>11} {'compiled (s)':>13} {'speedup':>9}")
    for n in args.lengths:
        moves = n * args.sweeps
        baseline = median_time(lambda: course.metropolis(
            course.straight_chain(n), 1.0, args.sweeps, 0.1, np.random.default_rng(1)), args.repeats)
        fast = median_time(lambda: fs.dustin_simulate(
            "H" * n, 1.0, args.sweeps, 0.1, seed=1), args.repeats)
        print(f"{n:>4} {moves:>16,} {baseline:>11.4f} {fast:>13.5f} {baseline / fast:>8.0f}x")


if __name__ == "__main__":
    main()