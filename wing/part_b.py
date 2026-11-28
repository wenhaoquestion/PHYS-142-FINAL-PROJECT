"""Reduce the all-H temperature scan, draw the report figure, or inspect one trace."""

import argparse
import csv
from pathlib import Path

import numpy as np

from wing.scan import DATA, LENGTHS, ROOT, STARTS, STRIDE, TEMPERATURES, Run
from wing.statistics import summarize


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def reduce_setting(n, temperature):
    energies, sizes, settings = [], [], []
    for replica in range(len(STARTS)):
        run = Run(n, temperature, replica)
        with np.load(run.path) as trace:
            if (int(trace["seed"]) != run.seed or int(trace["burn_sweeps"]) != run.burn or
                    int(trace["save_every_sweeps"]) != STRIDE or
                    len(trace["energy"]) * STRIDE != run.burn + run.retained):
                raise ValueError(f"Stored settings disagree with scan for {run.path}")
            production = slice(run.burn // STRIDE, None)
            energies.append(trace["energy"][production])
            sizes.append(trace["rg2"][production])
            accepted = trace["accepted"][production].sum()
        settings.append(dict(n=n, temperature=temperature, replica=replica, seed=run.seed,
                             start=run.start, step=run.step, burn_sweeps=run.burn,
                             retained_sweeps=run.retained, save_every_sweeps=STRIDE,
                             acceptance=accepted / (n * run.retained)))

    estimates = summarize(energies, sizes, n, temperature, STRIDE)
    for i, row in enumerate(settings):
        for name in ("size", "energy_per_bead", "cv_per_bead"):
            row[name] = estimates["replica_" + name][i]
        row["tau_rg2_sweeps"] = estimates["tau_rg2_by_replica_sweeps"][i]
    summary = dict(n=n, temperature=temperature, replicas=len(settings),
                   retained_sweeps_per_replica=run.retained)
    summary.update((key, value) for key, value in estimates.items() if np.isscalar(value))
    return summary, settings


def reduce_scan():
    summary, settings = [], []
    for n in LENGTHS:
        for t in TEMPERATURES:
            point, replicas = reduce_setting(n, t)
            summary.append(point)
            settings.extend(replicas)
    write_csv(DATA / "scan.csv", summary)
    write_csv(DATA / "runs.csv", settings)


def transition(curve):
    """Find steepest adjacent size slope and global sampled Cv maximum independently."""
    t = curve["temperature"]
    return np.argmax(np.diff(curve["size"]) / np.diff(t)), np.argmax(curve["cv_per_bead"])


def print_comparison(curve, n):
    slope, peak = transition(curve)
    t = curve["temperature"]
    slopes = np.diff(curve["size"]) / np.diff(t)
    slope_se = np.hypot(curve["size_se"][:-1], curve["size_se"][1:]) / np.diff(t)
    print(f"N={n}: largest size slope {slopes[slope]:.3f} ± {slope_se[slope]:.3f} "
          f"over T={t[slope]:g}–{t[slope + 1]:g}; highest sampled Cv/N at "
          f"T={t[peak]:g} ({curve['cv_per_bead'][peak]:.3f} ± {curve['cv_per_bead_se'][peak]:.3f})")

    # Each row gives the coefficients of the measured sizes in one finite
    # difference. Subtract rows first so shared endpoints enter with their signs.
    weights = np.diff(np.eye(len(t)), axis=0) / np.diff(t)[:, None]
    difference_se = np.linalg.norm((weights[slope] - weights) * curve["size_se"], axis=1)
    candidates = np.flatnonzero(slopes[slope] - slopes <= 2 * difference_se)
    intervals = ", ".join(f"{t[i]:g}–{t[i + 1]:g}" for i in candidates)
    print(f"  Intervals within two standard errors of the largest slope are {intervals}.")

    cv = curve["cv_per_bead"]
    cv_se = curve["cv_per_bead_se"]
    runner_up = np.argsort(-cv, kind="stable")[1]
    gap = cv[peak] - cv[runner_up]
    gap_se = np.hypot(cv_se[peak], cv_se[runner_up])
    print(f"  Second-highest Cv/N is {cv[runner_up]:.3f} ± {cv_se[runner_up]:.3f} "
          f"at T={t[runner_up]:g}. Highest minus second-highest is {gap:.3f} ± {gap_se:.3f} (1 SE).")

    # Independent temperatures have independent seeds. These frequencies measure
    # sensitivity to the reported errors; they are not a transition-temperature CI.
    rng = np.random.default_rng(142 + n)
    for name in ("size", "cv_per_bead"):
        draws = rng.normal(curve[name], curve[name + "_se"], size=(20_000, len(t)))
        if name == "size":
            draws = np.diff(draws, axis=1) / np.diff(t)
        frequencies = np.bincount(np.argmax(draws, axis=1), minlength=draws.shape[1]) / len(draws)
        for i in np.argsort(-frequencies)[:3]:
            if frequencies[i] >= 0.01:
                location = f"{t[i]:g}–{t[i + 1]:g}" if name == "size" else f"{t[i]:g}"
                quantity = "Size slope" if name == "size" else "Cv/N"
                print(f"  {quantity} maximum at {location} in {frequencies[i]:.1%} of perturbations")


def plot_scan():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogLocator, NullFormatter, ScalarFormatter

    table = np.genfromtxt(DATA / "scan.csv", delimiter=",", names=True, encoding="utf-8", dtype=None)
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
            slope, _ = transition(curve)
            print_comparison(curve, n)
            for ax, (key, label) in zip(axes.flat, panels):
                if key == "size":
                    segment = slice(slope, slope + 2)
                    ax.plot(t[segment], curve[key][segment], lw=6, color=color, alpha=0.38,
                            solid_capstyle="round", zorder=1)
                    label_position = (0.42, 0.12) if n == 16 else (0.055, 0.72)
                    ax.annotate(f"{t[slope]:.3f}–{t[slope + 1]:.3f}",
                                xy=(t[segment].mean(), curve[key][segment].mean()),
                                xytext=label_position, textcoords="axes fraction",
                                fontsize=7.3, color=color,
                                arrowprops={"arrowstyle": "-", "color": color, "lw": 0.7})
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


def inspect(path):
    with np.load(path) as trace:
        sequence = str(trace["sequence"].item())
        if set(sequence) != {"H"}:
            raise ValueError("Part B uses an all-H chain")
        n = len(sequence)
        energy = trace["energy"] / n
        rg2 = trace["rg2"]
        stride = int(trace["save_every_sweeps"]) if "save_every_sweeps" in trace else 1
        acceptance = trace["accepted"].sum() / (n * stride * len(rg2))
        print(f"{n} beads, T={float(trace['temperature']):g}, {len(rg2)} frames, {stride} sweep(s)/frame")
        print(f"First and last U/N: {energy[0]:.4f}, {energy[-1]:.4f}")
        print(f"First and last Rg²: {rg2[0]:.4f}, {rg2[-1]:.4f}")
        print(f"Fraction of attempted moves accepted: {acceptance:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("trajectory", type=Path, nargs="?", help="inspect an all-H NPZ trace")
    mode.add_argument("--reduce", action="store_true", help="rebuild published tables from local runs first")
    args = parser.parse_args()
    if args.trajectory:
        inspect(args.trajectory)
    else:
        if args.reduce:
            reduce_scan()
        plot_scan()


if __name__ == "__main__":
    main()
