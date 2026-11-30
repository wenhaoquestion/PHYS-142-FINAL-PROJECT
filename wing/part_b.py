"""Make the Part B report figure, or rebuild its measurements from recorded runs."""

import argparse
import csv
import ctypes as ct
import hashlib
import platform
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parent


def report_transition(curve, n):
    """Print the collapse and heat-capacity estimates and return the steepest interval."""
    t = curve["temperature"]
    spacing = np.diff(t)
    slopes = np.diff(curve["size"]) / spacing
    slope = np.argmax(slopes)
    peak = np.argmax(curve["cv_per_bead"])
    slope_se = np.hypot(curve["size_se"][slope], curve["size_se"][slope + 1]) / spacing[slope]
    print(f"N={n}: largest size slope {slopes[slope]:.3f} ± {slope_se:.3f} "
          f"over T={t[slope]:g}–{t[slope + 1]:g}; highest sampled Cv/N at "
          f"T={t[peak]:g} ({curve['cv_per_bead'][peak]:.3f} ± {curve['cv_per_bead_se'][peak]:.3f})")

    # Each row gives the coefficients of the measured sizes in one finite
    # difference. Subtract rows first so shared endpoints enter with their signs.
    weights = np.diff(np.eye(len(t)), axis=0) / spacing[:, None]
    difference_se = np.linalg.norm((weights[slope] - weights) * curve["size_se"], axis=1)
    candidates = np.flatnonzero(slopes[slope] - slopes <= 2 * difference_se)
    intervals = ", ".join(f"{t[i]:g}–{t[i + 1]:g}" for i in candidates)
    print(f"  Intervals within two standard errors of the largest slope are {intervals}.")

    return slope


def plot_scan():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogLocator, NullFormatter, ScalarFormatter

    table = np.genfromtxt(ROOT / "data" / "scan.csv", delimiter=",", names=True, encoding="utf-8", dtype=None)
    panels = (("size", r"RMS radius, $\sqrt{\langle R_g^2\rangle}$"),
              ("energy_per_bead", r"Energy per bead, $\langle U\rangle/N$"),
              ("cv_per_bead", r"Heat capacity per bead, $C_V/N$"),
              ("tau_rg2_sweeps", r"Correlation time, $\tau_{\rm int}(R_g^2)$  [sweeps]"))
    with plt.rc_context({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "axes.labelcolor": "#242a30", "axes.edgecolor": "#70777b"}):
        fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.7), sharex=True)
        fig.subplots_adjust(left=0.105, right=0.98, bottom=0.13, top=0.88, wspace=0.29, hspace=0.38)
        for n, color, marker, style in ((16, "#006c78", "o", "-"), (32, "#ac4b19", "s", "--")):
            curve = table[table["n"] == n]
            t = curve["temperature"]
            slope = report_transition(curve, n)
            segment = slice(slope, slope + 2)
            size = curve["size"][segment]
            size_axis = axes[0, 0]
            size_axis.plot(t[segment], size, lw=6, color=color, alpha=0.38,
                           solid_capstyle="round", zorder=1)
            label_position = (0.42, 0.12) if n == 16 else (0.055, 0.72)
            size_axis.annotate(f"{t[slope]:.3f}–{t[slope + 1]:.3f}",
                               xy=(t[segment].mean(), size.mean()),
                               xytext=label_position, textcoords="axes fraction",
                               fontsize=7.3, color=color,
                               arrowprops={"arrowstyle": "-", "color": color, "lw": 0.7})
            for ax, (key, _) in zip(axes.flat, panels):
                err = curve[key + "_se"] if key + "_se" in table.dtype.names else None
                ax.errorbar(t, curve[key], yerr=err, fmt=marker, linestyle=style, lw=1.05,
                            markersize=3.7, capsize=2.2, elinewidth=0.95, color=color,
                            label=f"{n} beads", markerfacecolor="white", markeredgewidth=1)
        for i, (ax, (_, label)) in enumerate(zip(axes.flat, panels)):
            ax.set_title(f"({chr(97 + i)})  " + label, loc="left", fontsize=9.2, pad=6)
            ax.grid(axis="y", color="#dce1e2", lw=0.6)
            ax.set_axisbelow(True)
            ax.tick_params(length=3.3, color="#70777b", labelsize=8.5)
            ax.set_xlim(0.25, 5.15)
            ax.set_xticks([0.4, 1, 2, 3, 4, 5], ["0.4", "1", "2", "3", "4", "5"])
        for ax in axes[-1]:
            ax.set_xlabel(r"Temperature, $T$")
        axes[1, 1].set_yscale("log")
        axes[1, 1].yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        axes[1, 1].yaxis.set_major_formatter(ScalarFormatter())
        axes[1, 1].yaxis.set_minor_formatter(NullFormatter())
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
                   bbox_to_anchor=(0.5, 0.995), handlelength=2.7)
        destination = ROOT / "figures"
        destination.mkdir(exist_ok=True)
        fig.savefig(destination / "collapse.pdf", metadata={"CreationDate": None, "ModDate": None})
        fig.savefig(destination / "collapse.png", dpi=200)
        plt.close(fig)

def _correlation_time(series):
    """Integrated time in saved frames, from Geyer's initial monotone lag pairs."""
    if np.ptp(series) == 0:
        return float("nan")
    n = len(series)
    fft_length = 1 << (2 * n - 1).bit_length()
    transform = np.fft.rfft(series - series.mean(), n=fft_length)
    cov = np.fft.irfft(transform * transform.conj(), n=fft_length)[:n]
    pairs = cov[:2 * (n // 2)].reshape(-1, 2).sum(axis=1) / cov[0]
    stop = np.flatnonzero(pairs <= 0)
    positive = pairs[:stop[0]] if stop.size else pairs
    return float(max(0.5, np.minimum.accumulate(positive).sum() - 0.5))


def _split_rhat(traces):
    half = traces.shape[1] // 2
    halves = np.concatenate((traces[:, :half], traces[:, -half:]))
    within = halves.var(axis=1, ddof=1).mean()
    between = halves.mean(axis=1).var(ddof=1)
    if within == 0:
        return float("inf") if between > 0 else float("nan")
    return float(np.sqrt((half - 1) / half + between / within))


def _summarize_runs(n, temperature, stride, records, rg2, energy):
    """Calculate pooled observables and delete-one-block jackknife errors."""
    runs, frames = energy.shape
    center = energy.mean()
    offset = energy - center
    moments = np.stack((rg2, offset, offset**2), axis=-1)

    def observables(sums, count):
        mean_rg2, mean_u, mean_u2 = np.moveaxis(sums / count, -1, 0)
        variance = np.maximum(mean_u2 - mean_u**2, 0.0)
        return np.stack((np.sqrt(mean_rg2), (center + mean_u) / n,
                         variance / (n * temperature**2)), axis=-1)

    totals = moments.sum(axis=1)
    pooled = observables(totals.sum(axis=0), runs * frames)
    per_run = observables(totals, frames)
    taus = np.array([[_correlation_time(series) for series in run.T] for run in moments])
    finite = taus[np.isfinite(taus)]
    target = int(np.ceil(10 * finite.max())) if finite.size else frames
    blocks_per_run = max(2, frames // target)
    block_frames = frames // blocks_per_run
    used = blocks_per_run * block_frames
    blocks = moments[:, :used].reshape(runs * blocks_per_run, block_frames, 3).sum(axis=1)
    deleted = observables(blocks.sum(axis=0) - blocks, runs * used - block_frames)
    errors = np.sqrt((len(blocks) - 1) * deleted.var(axis=0))

    names = ("size", "energy_per_bead", "cv_per_bead")
    tau_sweeps = taus[:, 0] * stride
    for i, record in enumerate(records):
        record.update(zip(names, per_run[i]))
        record["tau_rg2_sweeps"] = tau_sweeps[i]
    summary = dict(n=n, temperature=temperature, replicas=runs,
                   retained_sweeps_per_replica=frames * stride)
    summary.update(zip(names, pooled))
    summary.update((name + "_se", error) for name, error in zip(names, errors))
    summary.update(tau_rg2_sweeps=tau_sweeps.max(), split_rhat_rg2=_split_rhat(rg2),
                   split_rhat_energy=_split_rhat(energy), block_frames=block_frames,
                   blocks_per_replica=blocks_per_run,
                   block_adequate=blocks_per_run >= 8 and np.isfinite(taus).all(),
                   discarded_tail_frames_per_replica=frames - used)
    return summary


def trajectory_path(root, row):
    name = (f"H{int(row['n'])}_T{float(row['temperature']):g}_seed{int(row['seed'])}"
            f"_s{float(row['step']):.5f}_b{int(row['burn_sweeps'])}"
            f"_p{int(row['retained_sweeps'])}_k{int(row['save_every_sweeps'])}.npz")
    return Path(root) / "outputs" / name


def rebuild_tables(root, *, simulate_missing=False):
    """Read data/runs.csv as the manifest, then replace both CSVs after reduction."""
    root = Path(root)
    data = root / "data"
    groups = {}
    with (data / "runs.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = (int(row["n"]), float(row["temperature"]))
            groups.setdefault(key, []).append(row)
    if not groups:
        raise ValueError("The Part B run manifest is empty")

    summaries, replicas = [], []
    for (n, temperature), rows in sorted(groups.items()):
        records, sizes, energies = [], [], []
        stride = int(rows[0]["save_every_sweeps"])
        retained = int(rows[0]["retained_sweeps"])
        if stride < 1 or retained % stride or retained // stride < 4:
            raise ValueError(f"Invalid production interval at N={n}, T={temperature}")
        for row in rows:
            path = trajectory_path(root, row)
            burn = int(row["burn_sweeps"])
            if (burn < 0 or burn % stride or int(row["save_every_sweeps"]) != stride or
                    int(row["retained_sweeps"]) != retained):
                raise ValueError(f"Inconsistent run lengths or save interval for {path}")
            record = dict(n=n, temperature=temperature, replica=int(row["replica"]),
                          seed=int(row["seed"]), start=row["start"], step=float(row["step"]),
                          burn_sweeps=burn, retained_sweeps=retained, save_every_sweeps=stride)
            if not path.exists():
                if not simulate_missing:
                    raise FileNotFoundError(f"Missing production trajectory: {path}. "
                                            "Use --rebuild to generate missing runs from runs.csv.")
                make_trajectory(path, row)
            with np.load(path, allow_pickle=False) as trace:
                expected = dict(record, sequence="H" * n, proposal="symmetric")
                if any(trace[k].item() != value for k, value in expected.items()):
                    raise ValueError(f"Trajectory metadata differs from the manifest: {path}")
                u, rg2, accepted = (trace[k] for k in ("energy", "rg2", "accepted"))
            frames = (burn + retained) // stride
            if any(values.shape != (frames,) for values in (u, rg2, accepted)):
                raise ValueError(f"Trajectory length differs from the manifest: {path}")
            first = burn // stride
            u, rg2, accepted = u[first:], rg2[first:], accepted[first:]
            if not np.isfinite(u).all() or not np.isfinite(rg2).all() or (rg2 < 0).any():
                raise ValueError(f"Invalid production energy or squared radius: {path}")
            energies.append(u)
            sizes.append(rg2)
            record["acceptance"] = accepted.sum() / (n * retained)
            records.append(record)
        summaries.append(_summarize_runs(n, temperature, stride, records,
                                         np.stack(sizes), np.stack(energies)))
        replicas.extend(records)

    with TemporaryDirectory(dir=data) as tmp:
        for name, rows in (("scan.csv", summaries), ("runs.csv", replicas)):
            with (Path(tmp) / name).open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        for name in ("scan.csv", "runs.csv"):
            (Path(tmp) / name).replace(data / name)


@lru_cache(maxsize=1)
def _trajectory_kernel():
    source = ROOT / "kernel.cpp"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    cache = ROOT / "__pycache__"
    cache.mkdir(exist_ok=True)
    binary = cache / f"kernel-{sys.platform}-{platform.machine()}-{digest}.so"
    if not binary.exists():
        with TemporaryDirectory(dir=cache) as stage:
            pending = Path(stage) / "kernel.so"
            shared = "-dynamiclib" if sys.platform == "darwin" else "-shared"
            subprocess.run(
                ["c++", "-O3", "-std=c++17", "-fPIC", shared, str(source), "-o", str(pending)],
                check=True,
            )
            pending.replace(binary)
    library = ct.CDLL(str(binary))
    double_ptr = ct.POINTER(ct.c_double)
    library.wing_run.argtypes = [
        double_ptr, ct.c_int, ct.c_double, ct.c_int64, ct.c_double, ct.c_uint64,
        ct.c_int, double_ptr, double_ptr, ct.POINTER(ct.c_int64), double_ptr,
    ]
    library.wing_run.restype = ct.c_int
    return library


def _starting_coordinates(n, start):
    if start == "straight":
        positions = np.zeros((n, 3))
        positions[:, 0] = np.arange(n)
        return positions
    if start != "compact":
        raise ValueError(f"Unknown starting geometry: {start}")
    side = 1
    while side**3 < n:
        side += 1
    layer = [(x, y) for y in range(side)
             for x in (range(side) if y % 2 == 0 else reversed(range(side)))]
    points = [(x, y, z) for z in range(side)
              for x, y in (layer if z % 2 == 0 else reversed(layer))]
    return np.array(points[:n], dtype=float)


def make_trajectory(path, row):
    """Write the full burn-in and production trace for one runs.csv row."""
    n, seed, replica = int(row["n"]), int(row["seed"]), int(row["replica"])
    temperature, step = float(row["temperature"]), float(row["step"])
    burn, retained = int(row["burn_sweeps"]), int(row["retained_sweeps"])
    stride, start = int(row["save_every_sweeps"]), row["start"]
    sweeps = burn + retained
    if n < 2 or burn < 0 or retained <= 0 or stride <= 0 or burn % stride or retained % stride:
        raise ValueError("Expected N >= 2 and burn/production lengths divisible by the save interval")
    if not (np.isfinite(temperature) and np.isfinite(step) and temperature > 0 and step > 0):
        raise ValueError("Temperature and step must be finite and positive")
    if not 0 <= seed < 2**64:
        raise ValueError("Seed must fit in an unsigned 64-bit integer")
    x = _starting_coordinates(n, start)
    frames = sweeps // stride
    energy, rg2 = np.empty(frames), np.empty(frames)
    accepted = np.empty(frames, dtype=np.int64)
    coordinates = np.empty((frames, n, 3)) if n == 16 and temperature <= 4 else None
    double_ptr = ct.POINTER(ct.c_double)
    code = _trajectory_kernel().wing_run(
        x.ctypes.data_as(double_ptr), n, temperature, sweeps, step, seed, stride,
        energy.ctypes.data_as(double_ptr), rg2.ctypes.data_as(double_ptr),
        accepted.ctypes.data_as(ct.POINTER(ct.c_int64)),
        coordinates.ctypes.data_as(double_ptr) if coordinates is not None else None,
    )
    if code:
        raise MemoryError("Could not allocate the pair-energy cache")
    trace = dict(energy=energy, rg2=rg2, accepted=accepted, sequence="H"*n, n=n,
                 temperature=temperature, step=step, seed=seed, start=start,
                 proposal="symmetric", save_every_sweeps=stride, burn_sweeps=burn,
                 retained_sweeps=retained, replica=replica)
    if coordinates is not None:
        trace["coordinates"] = coordinates
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as stage:
        pending = Path(stage) / "trace.npz"
        np.savez_compressed(pending, **trace)
        pending.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reduce", action="store_true",
                      help="recompute both CSV tables from the saved production trajectories before plotting")
    mode.add_argument("--rebuild", action="store_true",
                      help="simulate missing trajectories using the recorded run settings, then reduce and plot")
    args = parser.parse_args()
    if args.reduce or args.rebuild:
        rebuild_tables(ROOT, simulate_missing=args.rebuild)
    plot_scan()


if __name__ == "__main__":
    main()
