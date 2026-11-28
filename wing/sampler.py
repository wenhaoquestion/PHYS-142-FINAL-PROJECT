"""Simulate an all-H trajectory with the course's symmetric Gaussian moves."""

import argparse
import ctypes as ct
import hashlib
import platform
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from vendor.course.polymer_mcmc import straight_chain

DOUBLE_PTR = ct.POINTER(ct.c_double)
INT64_PTR = ct.POINTER(ct.c_int64)


@lru_cache(maxsize=1)
def _kernel():
    source = Path(__file__).with_name("kernel.c")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    cache = source.parent / "__pycache__"
    cache.mkdir(exist_ok=True)
    binary = cache / f"kernel-{sys.platform}-{platform.machine()}-{digest}.so"
    if not binary.exists():
        # An atomic rename permits several independent jobs to build at once.
        with TemporaryDirectory(dir=cache) as stage:
            target = Path(stage) / "kernel.so"
            shared = "-dynamiclib" if sys.platform == "darwin" else "-shared"
            subprocess.run(
                ["cc", "-O3", "-std=c99", "-fPIC", shared, str(source), "-lm", "-o", str(target)],
                check=True,
            )
            target.replace(binary)
    lib = ct.CDLL(str(binary))
    lib.wing_delta.argtypes = [DOUBLE_PTR, ct.c_int, ct.c_int, DOUBLE_PTR]
    lib.wing_delta.restype = ct.c_double
    lib.wing_run.argtypes = [
        DOUBLE_PTR, ct.c_int, ct.c_double, ct.c_int64, ct.c_double, ct.c_uint64,
        ct.c_int, DOUBLE_PTR, DOUBLE_PTR, INT64_PTR, DOUBLE_PTR,
    ]
    lib.wing_run.restype = ct.c_int
    return lib


def _ptr(array):
    return array.ctypes.data_as(DOUBLE_PTR)


def initial_state(n, start):
    if start == "straight":
        return straight_chain(n)
    if start != "compact":
        raise ValueError("start must be 'straight' or 'compact'")
    # Snake through successive square layers. Every bond is one lattice unit.
    side = 1
    while side**3 < n:
        side += 1
    layer = [(x, y) for y in range(side)
             for x in (range(side) if y % 2 == 0 else reversed(range(side)))]
    points = [(x, y, z) for z in range(side)
              for x, y in (layer if z % 2 == 0 else reversed(layer))]
    return np.array(points[:n], dtype=float)


def move_delta(x, bead, proposed_position):
    """Evaluate the kernel's local ΔU for a proposed replacement position."""
    x = np.ascontiguousarray(x, dtype=np.float64)
    trial = np.ascontiguousarray(proposed_position, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 3 or trial.shape != (3,) or not 0 <= bead < len(x):
        raise ValueError("expected an (N, 3) chain, a valid bead and a 3-vector")
    return _kernel().wing_delta(_ptr(x), len(x), bead, _ptr(trial))


def simulate(n, temperature, sweeps, step, seed, start="straight", save_every=10, coordinates=False):
    """Return end-of-interval samples. accepted[t] counts moves over the full interval."""
    if n < 2 or not (0 < save_every <= sweeps) or sweeps % save_every:
        raise ValueError("need N >= 2 and positive sweeps divisible by save_every")
    if not np.isfinite(temperature) or not np.isfinite(step) or temperature <= 0 or step <= 0:
        raise ValueError("temperature and step must be finite and positive")
    if not 0 <= seed < 2**64:
        raise ValueError("seed must fit in an unsigned 64-bit integer")
    x = initial_state(n, start)
    frames = sweeps // save_every
    energies = np.empty(frames)
    rg2 = np.empty(frames)
    accepted = np.empty(frames, dtype=np.int64)
    positions = np.empty((frames, n, 3)) if coordinates else None
    code = _kernel().wing_run(
        _ptr(x), n, temperature, sweeps, step, seed, save_every, _ptr(energies),
        _ptr(rg2), accepted.ctypes.data_as(INT64_PTR), _ptr(positions) if coordinates else None,
    )
    if code:
        raise MemoryError("could not allocate the pair-energy cache")
    trace = dict(energy=energies, rg2=rg2, accepted=accepted, sequence="H"*n, n=n,
                 temperature=temperature, step=step, seed=seed, start=start,
                 proposal="symmetric", save_every_sweeps=save_every)
    if coordinates:
        trace["coordinates"] = positions
    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--temperature", type=float, required=True)
    parser.add_argument("--sweeps", type=int, required=True)
    parser.add_argument("--step", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--start", choices=("straight", "compact"), default="straight")
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--coordinates", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.suffix != ".npz":
        parser.error("--output must end in .npz")
    try:
        run = simulate(args.n, args.temperature, args.sweeps, args.step, args.seed,
                       args.start, args.save_every, args.coordinates)
    except ValueError as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=args.output.parent) as stage:
        pending = Path(stage) / "trace.npz"
        np.savez_compressed(pending, **run)
        pending.replace(args.output)
    print(f"Saved {len(run['rg2'])} frames to {args.output}")


if __name__ == "__main__":
    main()
