"""Part C: does a directional proposal change the measured shape of the chain?

Two ways to run this, from the repository root:

    python -m dustin.part_c dustin/outputs/pilot.npz
        Check that Sxx + Syy + Szz equals the saved rg2 in one trajectory file.

    python -m dustin.part_c
        Run the experiment: N = 16 all-H chain at T = 1, with the symmetric,
        biased (no correction) and biased_hastings proposals, several seeds
        each. Saves per-sweep rg2, Sxx, Syy, Szz and acceptance counts to
        dustin/outputs/part_c_runs.npz for the analysis steps.
"""

import argparse
import time
from pathlib import Path

import numpy as np

from dustin.fast_sampler import dustin_simulate

# Experiment settings: every mode uses the same chain, temperature and step size
SEQUENCE = "H" * 16
TEMPERATURE = 1.0
STEP = 0.12            # Wing's choice at T = 1 (0.12 * sqrt(T)); about 40% acceptance
SWEEPS = 620_000       # 20,000 burn-in + 600,000 production per run
SAVE_EVERY = 10        # keep every 10th sweep (tau is hundreds of sweeps, so little is lost)
MODES = ["symmetric", "biased", "biased_hastings"]
SEEDS = [3101, 3102, 3103, 3104, 3105, 3106, 3107, 3108, 3109, 3110]
OUTPUT = Path("dustin/outputs/part_c_runs.npz")


# Gyration tensor diagonals for every saved sweep
def tensor_diagonals(coordinates):
    """Return an array of shape (sweeps, 3) holding Sxx, Syy, Szz per sweep.

    Each conformation is centered on its own center of mass, then
    S_aa = (1/N) sum_i (r_ia - r_cm,a)^2 for a = x, y, z.
    """
    centered = coordinates - coordinates.mean(axis=1, keepdims=True)
    return (centered ** 2).mean(axis=1)


# Check Sxx + Syy + Szz = rg2 at every sweep
def check_trace(diagonals, rg2):
    max_error = np.max(np.abs(diagonals.sum(axis=1) - rg2))
    if not np.allclose(diagonals.sum(axis=1), rg2, rtol=1e-10, atol=1e-12):
        raise ValueError(f"tensor trace disagrees with rg2 (max error {max_error:.3g})")
    return max_error


# Check one saved trajectory file (the original pilot check, any proposal)
def check_file(path):
    with np.load(path, allow_pickle=False) as run:
        coordinates = run["coordinates"]
        rg2 = run["rg2"]
        proposal = run["proposal"].item()
    max_error = check_trace(tensor_diagonals(coordinates), rg2)
    sweeps, beads, _ = coordinates.shape
    print(f"Checked {sweeps} {proposal} sweeps of {beads} beads.")
    print(f"Maximum absolute difference between Sxx + Syy + Szz and rg2 = {max_error:.3g}")


# Run one mode with one seed and keep only what the analysis needs
def run_one(mode, seed):
    run = dustin_simulate(SEQUENCE, TEMPERATURE, SWEEPS, STEP, seed, proposal=mode)

    # Keep the state at the end of every SAVE_EVERY-th sweep (sweeps 10, 20, 30, ...)
    coordinates = run["coordinates"][SAVE_EVERY - 1::SAVE_EVERY]
    rg2 = run["rg2"][SAVE_EVERY - 1::SAVE_EVERY]
    diagonals = tensor_diagonals(coordinates)
    check_trace(diagonals, rg2)

    # Acceptance counts summed over each SAVE_EVERY-sweep window, so none are lost
    accepted = run["accepted"].reshape(-1, SAVE_EVERY).sum(axis=1)
    return rg2, diagonals, accepted


# Run every mode and seed, save the per-sweep results
def run_experiment():
    if SWEEPS % SAVE_EVERY:
        raise ValueError("SWEEPS must be a multiple of SAVE_EVERY")
    n_modes, n_seeds, n_saved = len(MODES), len(SEEDS), SWEEPS // SAVE_EVERY
    rg2 = np.empty((n_modes, n_seeds, n_saved))
    diagonals = np.empty((n_modes, n_seeds, n_saved, 3))
    accepted = np.empty((n_modes, n_seeds, n_saved), dtype=np.int64)

    dustin_simulate("HHHH", 1.0, 2, STEP, 0, proposal="biased_hastings")  # compile first

    for m, mode in enumerate(MODES):
        for k, seed in enumerate(SEEDS):
            start = time.perf_counter()
            rg2[m, k], diagonals[m, k], accepted[m, k] = run_one(mode, seed)
            acceptance = accepted[m, k].sum() / (SWEEPS * len(SEQUENCE))
            # Quick look only: whole-run acceptance and second-half means,
            # no burn-in choice or error bars yet (those come in the analysis)
            half = diagonals[m, k, n_saved // 2:].mean(axis=0)
            print(f"{mode:16s} seed {seed}: whole-run acceptance {acceptance:.3f}, "
                  f"late Sxx {half[0]:.3f} Syy {half[1]:.3f} Szz {half[2]:.3f} "
                  f"({time.perf_counter() - start:.1f} s)", flush=True)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUTPUT, rg2=rg2, diagonals=diagonals, accepted=accepted,
        modes=np.array(MODES), seeds=np.array(SEEDS), sequence=SEQUENCE,
        temperature=TEMPERATURE, step=STEP, sweeps=SWEEPS, start="straight",
        save_every_sweeps=SAVE_EVERY,
    )
    print(f"Saved {n_modes} modes x {n_seeds} seeds x {SWEEPS} sweeps "
          f"(every {SAVE_EVERY}th) to {OUTPUT}")


# Stage 2: plot traces to choose the burn-in
def block_means(series, block):
    """Average consecutive blocks of `block` sweeps along the last axis."""
    n_blocks = series.shape[-1] // block
    trimmed = series[..., : n_blocks * block]
    return trimmed.reshape(*series.shape[:-1], n_blocks, block).mean(axis=-1)


def plot_burn_in(burn_in, block=1000, figure=Path("dustin/figures/part_c_burn_in.png")):
    import matplotlib.pyplot as plt
    from kevin.uncertainty import blocking_error

    with np.load(OUTPUT, allow_pickle=False) as data:
        rg2 = data["rg2"]
        diagonals = data["diagonals"]
        modes = list(data["modes"])
        seeds = list(data["seeds"])
        save_every = int(data["save_every_sweeps"])
    anisotropy = diagonals[..., 0] - diagonals[..., 1]     # Sxx - Syy per saved sweep
    start = burn_in // save_every                          # burn-in in saved samples

    # Block averages smooth the noise; x is the sweep at each block's center
    samples_per_block = block // save_every
    sweeps_axis = (np.arange(rg2.shape[-1] // samples_per_block) + 0.5) * block
    rows = [(rg2, r"$R_g^2$"), (anisotropy, r"$S_{xx} - S_{yy}$")]

    fig, axes = plt.subplots(2, len(modes), figsize=(12, 6), sharex=True, sharey="row")
    for row, (series, label) in enumerate(rows):
        smoothed = block_means(series, samples_per_block)
        for m, mode in enumerate(modes):
            ax = axes[row, m]
            for k, seed in enumerate(seeds):
                ax.plot(sweeps_axis, smoothed[m, k], lw=1, label=f"seed {seed}")
            ax.axvline(burn_in, color="k", ls="--", lw=1)
            ax.set_xscale("log")
            if row == 0:
                ax.set_title(mode)
            if row == 1:
                ax.axhline(0, color="grey", lw=0.8)
                ax.set_xlabel("sweep")
            if m == 0:
                ax.set_ylabel(label)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"N = 16, T = 1, step {STEP}: {block}-sweep block means, "
                 f"dashed line = burn-in cut at {burn_in} sweeps")
    fig.tight_layout()
    figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure, dpi=150)
    print(f"Saved {figure}")

    # Numeric check: after the cut, does the first half agree with the second half?
    print(f"\nAfter discarding {burn_in} sweeps: first-half vs second-half means")
    for series, name in [(rg2, "Rg2"), (anisotropy, "Sxx-Syy")]:
        for m, mode in enumerate(modes):
            for k, seed in enumerate(seeds):
                kept = series[m, k, start:]
                first, second = np.array_split(kept, 2)
                diff = second.mean() - first.mean()
                error = np.hypot(blocking_error(first, 20), blocking_error(second, 20))
                flag = "" if abs(diff) < 2 * error else "  <-- more than 2 sigma"
                print(f"  {name:8s} {mode:16s} seed {seed}: "
                      f"{first.mean():7.3f} vs {second.mean():7.3f}  "
                      f"(diff {diff:+.3f} +- {error:.3f}){flag}")


# Stage 3: the results table
def seed_summaries(series, start, save_every):
    """mean_with_error for each seed of one mode, after the burn-in cut.

    series has shape (seeds, saved samples); `start` is the burn-in in saved
    samples. mean_with_error gives tau in saved samples; multiplying by
    `save_every` converts it to sweeps. Returns per-seed means, errors and tau in sweeps.
    """
    from kevin.uncertainty import mean_with_error

    means, errors, taus = [], [], []
    for run in series:
        mean, error, tau, _ = mean_with_error(run[start:])
        means.append(mean)
        errors.append(error)
        taus.append(tau * save_every)
    return np.array(means), np.array(errors), np.array(taus)


def make_table(burn_in, table_path=Path("dustin/data/part_c_table.csv")):
    import csv

    with np.load(OUTPUT, allow_pickle=False) as data:
        rg2 = data["rg2"]
        diagonals = data["diagonals"]
        accepted = data["accepted"]
        modes = list(data["modes"])
        n_beads = len(data["sequence"].item())
        save_every = int(data["save_every_sweeps"])
    start = burn_in // save_every                          # burn-in in saved samples

    quantities = {
        "Rg2": rg2,
        "Sxx": diagonals[..., 0],
        "Syy": diagonals[..., 1],
        "Szz": diagonals[..., 2],
        "Sxx-Syy": diagonals[..., 0] - diagonals[..., 1],
    }

    # results[mode][quantity] = (combined mean, combined error, seed-scatter error, taus)
    results = {}
    rows = []
    for m, mode in enumerate(modes):
        results[mode] = {}
        row = {"proposal": mode}
        for name, series in quantities.items():
            means, errors, taus = seed_summaries(series[m], start, save_every)
            n = len(means)
            combined = means.mean()
            combined_error = np.sqrt(np.sum(errors ** 2)) / n
            scatter_error = means.std(ddof=1) / np.sqrt(n)
            results[mode][name] = (combined, combined_error, scatter_error, taus)
            row[name] = combined
            row[name + "_err"] = combined_error
            row[name + "_seed_scatter_err"] = scatter_error
        kept = accepted[m, :, start:]                      # each entry covers save_every sweeps
        row["acceptance"] = kept.sum() / (kept.size * save_every * n_beads)
        taus = results[mode]["Rg2"][3]
        row["tau_Rg2_sweeps"] = taus.mean()
        row["tau_Rg2_min"] = taus.min()
        row["tau_Rg2_max"] = taus.max()
        rows.append(row)

    # Print the table
    print(f"N = {n_beads}, T = {TEMPERATURE}, step {STEP}, burn-in {burn_in} sweeps, "
          f"{len(SEEDS)} seeds per proposal (errors: mean_with_error, combined over seeds)\n")
    print(f"{'proposal':16s} {'<Rg2>':>14s} {'<Sxx>':>14s} {'<Syy>':>14s} {'<Szz>':>14s} "
          f"{'<Sxx-Syy>':>15s} {'accept':>7s} {'tau_Rg2 (sweeps)':>22s}")
    for row in rows:
        cells = [f"{row[q]:.3f} +- {row[q + '_err']:.3f}" for q in quantities]
        tau = f"{row['tau_Rg2_sweeps']:.0f} ({row['tau_Rg2_min']:.0f}-{row['tau_Rg2_max']:.0f})"
        print(f"{row['proposal']:16s} {cells[0]:>14s} {cells[1]:>14s} {cells[2]:>14s} "
              f"{cells[3]:>14s} {cells[4]:>15s} {row['acceptance']:7.3f} {tau:>22s}")

    # Cross-check: seed scatter vs combined error
    print("\nSeed-scatter error / combined error (much above 1 means error bars look too small):")
    for mode in modes:
        ratios = "  ".join(f"{q} {results[mode][q][2] / results[mode][q][1]:.2f}" for q in quantities)
        print(f"  {mode:16s} {ratios}")

    # Which agree? Differences in units of their combined error
    def compare(a, b, name):
        mean_a, err_a = results[a][name][:2]
        mean_b, err_b = results[b][name][:2]
        diff, err = mean_a - mean_b, np.hypot(err_a, err_b)
        return f"{name} {diff:+.3f} +- {err:.3f} ({abs(diff) / err:.1f} sigma)"

    print("\nAnisotropy <Sxx - Syy> compared with 0:")
    for mode in modes:
        mean, err = results[mode]["Sxx-Syy"][:2]
        print(f"  {mode:16s} {mean:+.3f} +- {err:.3f} ({abs(mean) / err:.1f} sigma from 0)")
    for other in modes[1:]:
        print(f"\n{other} minus {modes[0]}:")
        for name in ["Rg2", "Sxx", "Syy", "Szz"]:
            print("  " + compare(other, modes[0], name))

    # Save for the report
    table_path.parent.mkdir(parents=True, exist_ok=True)
    with open(table_path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {table_path}")
    save_table_png(rows, burn_in)          # ADD



def save_table_png(rows, burn_in, path=Path("dustin/figures/part_c_table.png")):
    """Render the results table as an image for slides."""
    import matplotlib.pyplot as plt

    labels = {"symmetric": "Symmetric", "biased": "Biased, no correction",
              "biased_hastings": "Biased + Hastings"}
    columns = ["Proposal", r"$\langle R_g^2\rangle$", r"$\langle S_{xx}\rangle$",
               r"$\langle S_{yy}\rangle$", r"$\langle S_{zz}\rangle$",
               r"$\langle S_{xx}-S_{yy}\rangle$", "Acceptance", r"$\tau_{\rm int}$ (sweeps)"]
    cells = []
    for row in rows:
        values = [f"{row[q]:.3f} ± {row[q + '_err']:.3f}"
                  for q in ["Rg2", "Sxx", "Syy", "Szz", "Sxx-Syy"]]
        cells.append([labels.get(row["proposal"], row["proposal"]), *values,
                      f"{row['acceptance']:.3f}", f"{row['tau_Rg2_sweeps']:.0f}"])

    fig, ax = plt.subplots(figsize=(13, 1.9))
    ax.axis("off")
    table = ax.table(cellText=cells, colLabels=columns, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.8)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#bbbbbb")
        if r == 0:
            cell.set_facecolor("#eeeeee")
    table.auto_set_column_width(list(range(len(columns))))
    ax.set_title(f"N = 16, T = {TEMPERATURE}, step {STEP}: {len(SEEDS)} seeds per proposal, "
                 f"burn-in {burn_in} sweeps", fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")

# Stage 4: the two-bead check (N = 2, all three proposals)
def two_bead_check(sweeps=200_000, burn_in=1000, seeds=(4201, 4202, 4203, 4204),
                   table_path=Path("dustin/data/part_c_two_bead.csv")):
    import csv
    from kevin.part_a import moment
    from kevin.uncertainty import mean_with_error

    # Exact <d> from Kevin's quadrature: ratio of the d^3 and d^2 integrals
    exact = moment(3, TEMPERATURE, 1e-12) / moment(2, TEMPERATURE, 1e-12)
    print(f"N = 2, T = {TEMPERATURE}, step {STEP}, {len(seeds)} seeds x {sweeps} sweeps, "
          f"burn-in {burn_in} sweeps")
    print(f"Exact <d> by quadrature: {exact:.5f}\n")
    print(f"{'proposal':16s} {'<d>':>18s} {'vs exact':>10s} {'accept':>7s} "
          f"{'tau_d (sweeps)':>15s} {'mean CM drift in x':>19s}")

    rows = []
    cm_traces = {}                                           # NEW: one seed's CM path per mode
    trace_every = 100                                        # NEW: plot every 100th sweep
    for mode in MODES:
        means, errors, taus, accepts, drifts = [], [], [], [], []
        for seed in seeds:
            run = dustin_simulate("HH", TEMPERATURE, sweeps, STEP, seed, proposal=mode)
            coordinates = run["coordinates"]                 # (sweeps, 2 beads, 3)
            d = np.linalg.norm(coordinates[:, 1] - coordinates[:, 0], axis=1)
            mean, error, tau, _ = mean_with_error(d[burn_in:])
            means.append(mean)
            errors.append(error)
            taus.append(tau)
            accepts.append(run["accepted"][burn_in:].sum() / ((sweeps - burn_in) * 2))
            # How far the pair's center of mass moved along x during the run
            cm_x = coordinates[:, :, 0].mean(axis=1)         # NEW: CM x after every sweep
            drifts.append(cm_x[-1] - cm_x[0])
            if seed == seeds[0]:                             # NEW: keep the first seed's path
                cm_traces[mode] = cm_x[::trace_every] - cm_x[0]

        means, errors = np.array(means), np.array(errors)
        combined = means.mean()
        combined_error = np.sqrt(np.sum(errors ** 2)) / len(means)
        sigma = abs(combined - exact) / combined_error
        row = {"proposal": mode, "d": combined, "d_err": combined_error,
               "sigma_from_exact": sigma, "acceptance": np.mean(accepts),
               "tau_d_sweeps": np.mean(taus), "cm_drift_x": np.mean(drifts)}
        rows.append(row)
        print(f"{mode:16s} {combined:.5f} +- {combined_error:.5f} {sigma:8.1f} sigma "
              f"{row['acceptance']:7.3f} {row['tau_d_sweeps']:15.1f} {row['cm_drift_x']:19.1f}")

    table_path.parent.mkdir(parents=True, exist_ok=True)
    with open(table_path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nExact value {exact:.5f}; saved {table_path}")
    save_two_bead_png(rows, exact, cm_traces, trace_every)  # NEW


def save_two_bead_png(rows, exact, cm_traces, trace_every,
                      path=Path("dustin/figures/part_c_two_bead.png")):
    """Left: <d> for each proposal vs the exact value. Right: center-of-mass drift."""
    import matplotlib.pyplot as plt

    labels = {"symmetric": "Symmetric", "biased": "Uncorrected", "biased_hastings": "Hastings"}
    colors = {"symmetric": "#257de0", "biased": "#f47230", "biased_hastings": "#00b894"}
    text, text2, grid = "#191919", "#666666", "#e6e6e6"

    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 4.8),
                                      gridspec_kw={"width_ratios": [1, 1.4]})

    # Left: bond length from each proposal against the exact quadrature value
    left.axhline(exact, color=text2, lw=1.2, ls="--")
    for x, row in enumerate(rows):
        mode = row["proposal"]
        left.errorbar(x, row["d"], yerr=row["d_err"], fmt="o", ms=9, color=colors[mode],
                      mec="white", mew=2, elinewidth=2, capsize=5, zorder=3)
        verdict = "✓ agrees" if row["sigma_from_exact"] < 2 else "✗ off by"
        left.annotate(f"{verdict}\n{row['sigma_from_exact']:.1f}σ", (x, row["d"] + row["d_err"]),
                      xytext=(0, 8), textcoords="offset points", ha="center", va="bottom",
                      fontsize=10.5, color=text)
    spread = max(abs(r["d"] - exact) + r["d_err"] for r in rows)
    left.set_ylim(exact - 2.5 * spread, exact + 3.5 * spread)
    left.set_xlim(-0.6, len(rows) - 0.4)
    left.set_xticks(range(len(rows)), [labels[r["proposal"]] for r in rows])
    left.set_ylabel(r"$\langle d\rangle$")
    left.set_title(f"Bond length: all three match the exact {exact:.5f} (dashed)",
                   fontsize=12, color=text)

    # Right: where the pair's center of mass went
    for mode, trace in cm_traces.items():
        sweeps_axis = np.arange(len(trace)) * trace_every
        right.plot(sweeps_axis, trace, color=colors[mode], lw=2, label=labels[mode])
        right.annotate(labels[mode], (sweeps_axis[-1], trace[-1]), xytext=(6, 0),
                       textcoords="offset points", va="center", fontsize=10.5, color=text)
    right.axhline(0, color=text2, lw=0.8)
    right.set_xlabel("sweep")
    right.set_ylabel("center-of-mass $x$ (from start)")
    right.set_title("…but the uncorrected pair marches off along $+x$", fontsize=12, color=text)
    right.legend(frameon=False, loc="upper left")
    right.margins(x=0.12)

    for ax in (left, right):
        ax.grid(axis="y", color=grid, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.suptitle("N = 2, T = 1: the bias moves only the center of mass, which the energy ignores",
                 fontsize=13, color=text2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    fig.savefig(path.with_name(path.stem + "_transparent.png"), dpi=200, transparent=True)
    plt.close(fig)
    print(f"Saved {path}")



def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trajectory", type=Path, nargs="?",
                        help="check one trajectory file instead of running the experiment")
    parser.add_argument("--plot-burn-in", action="store_true",
                        help="plot saved traces to choose the burn-in (no new simulations)")
    parser.add_argument("--burn-in", type=int, default=20_000,
                        help="sweeps to discard, marked on the plot (default 20000)")
    parser.add_argument("--table", action="store_true",
                        help="make the results table from the saved runs (no new simulations)")
    parser.add_argument("--two-bead", action="store_true",
                        help="N = 2 check: <d> from all three proposals vs quadrature")
    args = parser.parse_args()
    try:
        if args.two_bead:
            two_bead_check()
        elif args.table:
            make_table(args.burn_in)
        elif args.plot_burn_in:
            plot_burn_in(args.burn_in)
        elif args.trajectory is None:
            run_experiment()
        else:
            check_file(args.trajectory)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()