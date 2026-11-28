"""Run the independent all-H trajectories used in the Part B temperature scan."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from wing.sampler import simulate


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"
TEMPERATURES = (0.4, 0.5, 0.6, 0.8, 1.0, 1.125, 1.25, 1.5, 1.625, 1.75, 1.875, 2.0, 2.25, 2.5, 3.0, 4.0, 5.0)
LENGTHS = (16, 32)
STARTS = ("straight", "compact", "straight", "compact")
STRIDE = 20


@dataclass(frozen=True)
class Run:
    n: int
    temperature: float
    replica: int

    @property
    def start(self):
        return STARTS[self.replica]

    @property
    def seed(self):
        return self.n * 100_000 + round(100 * self.temperature) * 10 + self.replica

    @property
    def step(self):
        return 0.12 * np.sqrt(self.temperature)

    @property
    def burn(self):
        return 120_000

    @property
    def retained(self):
        if self.n == 32 and 1.25 <= self.temperature <= 3.0:
            return 2_400_000
        if (self.n == 16 and 0.8 <= self.temperature <= 1.875) or (self.n == 32 and self.temperature == 4.0):
            return 1_200_000
        return 600_000

    @property
    def name(self):
        return f'H{self.n}_T{self.temperature:g}_seed{self.seed}'

    @property
    def path(self):
        return OUTPUTS / f'{self.name}_s{self.step:.5f}_b{self.burn}_p{self.retained}_k{STRIDE}.npz'


def save_npz(path, trace):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
        try:
            np.savez_compressed(tmp, **trace)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(path)


def run_one(run):
    trace = simulate(run.n, run.temperature, run.burn + run.retained, run.step,
                     run.seed, start=run.start, save_every=STRIDE,
                     coordinates=run.n == 16 and run.temperature <= 4)
    trace.update(burn_sweeps=run.burn, retained_sweeps=run.retained, replica=run.replica)
    save_npz(run.path, trace)
    return run.name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n', type=int, choices=LENGTHS, nargs='+', default=LENGTHS)
    parser.add_argument('--temperature', type=float, choices=TEMPERATURES, nargs='+', default=TEMPERATURES)
    parser.add_argument('--replica', type=int, choices=range(len(STARTS)), nargs='+', default=range(len(STARTS)))
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--resume', action='store_true', help='skip completed files with matching run settings')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    jobs = [Run(n, t, r) for n in args.n for t in args.temperature for r in args.replica]
    if args.resume:
        jobs = [run for run in jobs if not run.path.exists()]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for name in pool.map(run_one, jobs):
            print(name, flush=True)


if __name__ == '__main__':
    main()
