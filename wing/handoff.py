"""Package retained all-H coordinates for Luca and a full scalar trace for Kevin."""

import argparse
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

import numpy as np

from luca.part_d import contact_counts
from vendor.course import polymer_mcmc as course
from wing.scan import DATA, STARTS, TEMPERATURES, Run

SHARED_FRAMES_PER_RUN = 200


def retained_trace(source, run, stride, coordinates):
    source_stride = int(source["save_every_sweeps"])
    if run.burn % source_stride or stride % source_stride or run.retained % stride:
        raise ValueError(f"save intervals do not divide the run lengths for {run.name}")
    first = run.burn // source_stride
    if len(source["energy"]) * source_stride != run.burn + run.retained:
        raise ValueError(f"incorrect source length for {run.name}")
    block = stride // source_stride
    select = slice(first + block - 1, None, block)
    meta = ("n", "sequence", "temperature", "step", "seed", "start", "proposal",
            "burn_sweeps", "retained_sweeps", "replica")
    trace = {k: source[k] for k in meta}
    trace.update(
        energy=source["energy"][select], rg2=source["rg2"][select],
        sweep=np.arange(run.burn + stride, run.burn + run.retained + 1, stride),
        accepted=source["accepted"][first:].reshape(-1, block).sum(axis=1),
        save_every_sweeps=stride,
    )
    if coordinates:
        positions = source["coordinates"][select].copy()
        # Compare the observables for precisely the frames delivered to Luca.
        energy = np.array([course.energy(frame) for frame in positions])
        rg2 = np.array([course.radius_of_gyration_sq(frame) for frame in positions])
        np.testing.assert_allclose(energy, trace["energy"], atol=1e-9, rtol=1e-11)
        np.testing.assert_allclose(rg2, trace["rg2"], atol=1e-12, rtol=1e-12)
        sequence = str(trace["sequence"].item())
        counts = np.array([contact_counts(frame, sequence) for frame in positions])
        np.testing.assert_array_equal(counts[:, 0], counts[:, 1])
        trace.update(coordinates=positions, hh_contacts=counts[:, 1])
    return trace


def write_member(archive, name, trace):
    with BytesIO() as data:
        np.savez_compressed(data, **trace)
        # Fixed entry timestamp and order keep repeated exports byte-identical.
        archive.writestr(ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0)), data.getvalue())


def export(output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as stage:
        pending = Path(stage) / "shared.zip"
        with ZipFile(pending, "w") as archive:
            for temperature in TEMPERATURES:
                if temperature > 4:
                    continue
                for replica in range(len(STARTS)):
                    run = Run(16, temperature, replica)
                    with np.load(run.path) as source:
                        stride = run.retained // SHARED_FRAMES_PER_RUN
                        sparse = retained_trace(source, run, stride, coordinates=True)
                        write_member(archive, f"luca/{run.name}.npz", sparse)
                        if temperature == 1.0 and replica == 0:
                            full = retained_trace(source, run, int(source["save_every_sweeps"]),
                                                  coordinates=False)
                            write_member(archive, f"kevin/{run.name}.npz", full)
                            print(f"{run.name}, {len(sparse['energy'])} shared coordinate frames: "
                                  f"size={np.sqrt(sparse['rg2'].mean()):.8f}, "
                                  f"C_V/N={sparse['energy'].var() / (16 * temperature**2):.8f}, "
                                  f"mean H-H contacts={sparse['hh_contacts'].mean():.6f}.")
            print(f"Checked observables and wrote {len(archive.namelist())} traces.")
        pending.replace(output)
    print(f"Saved {output} ({output.stat().st_size / 1e6:.2f} MB).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATA / "shared_h16.zip")
    args = parser.parse_args()
    export(args.output)


if __name__ == "__main__":
    main()
