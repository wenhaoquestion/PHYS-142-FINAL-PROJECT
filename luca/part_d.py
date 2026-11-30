"""Count nonbonded contacts in the last frame of a polymer pilot."""

import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from run_pilot import run_pilot

# helper functions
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

def rms_radius(rg2):
    return np.sqrt(np.mean(rg2))

def heat_capacity(energy, temperature, n):
    mean_u = np.mean(energy)
    mean_u2 = np.mean(energy**2)

    cv = (mean_u2 - mean_u**2) / (n*temperature**2)

    return cv

def mean_hh_contacts(coordinates, sequence):
    hh_counts = []

    for frame in coordinates:
        total, hh = contact_counts(frame, sequence)
        hh_counts.append(hh)

    return np.mean(hh_counts)

# function for D(i)
def temperature_scan(sequences, temperatures, sweeps=1000, discard=200, step=0.1):

    # initialize data
    radii = np.zeros((len(sequences), len(temperatures)))
    cv = np.zeros((len(sequences), len(temperatures)))
    hh = np.zeros((len(sequences), len(temperatures)))

    # calculate data for each sequence at each temperature
    for i, sequence in enumerate(sequences):

        for j, temperature in enumerate(temperatures):

            print(f"Running {sequence}, T = {temperature}", flush=True)

            data = run_pilot(sequence=sequence,
                             temperature=temperature,
                             sweeps=sweeps,
                             step=step,
                             seed=401 + i*100 + j)

            coordinates = data["coordinates"][discard:]
            energy = data["energy"][discard:]
            rg2 = data["rg2"][discard:]

            radii[i, j] = rms_radius(rg2)
            cv[i,j] = heat_capacity(energy, temperature, len(sequence))
            hh[i,j] = mean_hh_contacts(coordinates, sequence)

    return radii, cv, hh


def plot_temperature_scan(sequences, temperatures, radii, cv, hh):

    fig, axes = plt.subplots(3, 1, figsize=(9, 12),
                             sharex=True)

    labels = [
        "All H",
        "Alternating HP",
        "HHPP",
        "H/P blocks"
    ]

    for i, label in enumerate(labels):

        axes[0].plot(temperatures, radii[i],
                     marker="o", label=label)

        axes[1].plot(temperatures, cv[i],
                     marker="o", label=label)

        axes[2].plot(temperatures, hh[i],
                     marker="o", label=label)

    axes[0].set_ylabel(r"$\sqrt{\langle R_g^2\rangle}$")
    axes[1].set_ylabel(r"$C_V/N$")
    axes[2].set_ylabel("Mean H-H contacts")
    axes[2].set_xlabel("Temperature")

    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.3)

    fig.suptitle("Polymer Collapse: Sequence Comparison")

    plt.tight_layout()

    Path("luca/figures").mkdir(parents=True, exist_ok=True)

    plt.savefig("luca/figures/preliminary_scan.png",
                dpi=300, bbox_inches="tight")

    plt.show()



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path, nargs="?", help="NPZ file saved by run_pilot.py")
    parser.add_argument("--discard", type=int, default=0, help="Number of initial saved frames to discard (burn-in)")
    parser.add_argument(
    "--scan",
    action="store_true",
    help="Perform a temperature scan"
    )

    parser.add_argument(
        "--sweeps",
        type=int,
        default=1000
    )
    args = parser.parse_args()

    if args.scan:

        sequences = [
            "H" * 16,
            "HP" * 8,
            "HHPP" * 4,
            "H" * 8 + "P" * 8
        ]

        temperatures = np.array([
            0.2, 0.3, 0.5, 1.0,
            1.5, 2.0, 3.0, 4.0
        ])

        radii, cv, hh = temperature_scan(
            sequences,
            temperatures,
            sweeps=args.sweeps,
            discard=args.discard,
            step=0.1
        )

        Path("luca/outputs").mkdir(parents=True, exist_ok=True)

        np.savez(
            "luca/outputs/preliminary_scan.npz",
            sequences=sequences,
            temperatures=temperatures,
            radii=radii,
            cv=cv,
            hh=hh
        )

        plot_temperature_scan(
            sequences, temperatures, radii, cv, hh
        )

        return

    if args.trajectory is None:
        parser.error("Provide a trajectory or use --scan.")

    with np.load(args.trajectory) as run:
        sequence = str(run["sequence"].item())
        coordinates = run["coordinates"]
        energy = run["energy"]
        rg2 = run["rg2"]
        temperature = float(run["temperature"])

    if not 0 <= args.discard < len(energy):
        raise ValueError("Invalid burn-in")

    # apply burn-in
    coordinates = coordinates[args.discard:]
    energy = energy[args.discard:]
    rg2 = rg2[args.discard:]

    n = len(sequence)

    # calculate observables
    radius = rms_radius(rg2)
    cv = heat_capacity(energy, temperature, n)
    hh = mean_hh_contacts(coordinates, sequence)

    # print results
    print(f"Sequence: {sequence}")
    print(f"Temperature: {temperature}")
    print(f"Number of beads: {n}")
    print(f"Retained frames: {len(energy)}")
    print(f"RMS radius of gyration: {radius}")
    print(f"Heat capacity per bead: {cv}")
    print(f"Mean H-H contacts: {hh}")


if __name__ == "__main__":
    main()
