"""Dustin's implementation workspace for the shared single-bead sampler.

Begin with the energy change from moving one bead and compare it with two
full energy evaluations in vendor/course/polymer_mcmc.py or hp_reference.py.
After those checks, integrate the local update into a symmetric sampler and
preserve the trajectory format in run_pilot.py for Wing and Luca. Add the
two biased proposal modes for Part C after handing off the symmetric mode.

The working pilot is available at the repository root in run_pilot.py.
"""



import numpy as np

K_BOND = 50.0
R0 = 1.0


# Pair interaction energy
def dustin_pair_energy(ri, rj, i, j, types):

    r = np.linalg.norm(ri - rj)

    # Harmonic bond between neighboring beads
    if abs(i - j) == 1:
        return K_BOND * (r - R0)**2

    # Prevent overlapping nonbonded beads
    if r == 0:
        return np.inf

    # Determine whether both beads are hydrophobic
    if types[i] == "H" and types[j] == "H":
        c = 1.0
    else:
        c = 0.0

    # Lennard-Jones interaction
    return 4 * (1 / r**12 - c / r**6)


# Optimized local energy change
def dustin_delta_energy(x, i, new_position, types):

    delta_U = 0.0
    N = len(x)

    for j in range(N):

        if j == i:
            continue

        old_energy = dustin_pair_energy(
            x[i], x[j], i, j, types
        )

        new_energy = dustin_pair_energy(
            new_position, x[j], i, j, types
        )

        delta_U += new_energy - old_energy

    return delta_U


# Single Metropolis step
def dustin_metropolis_step(x, U, T, s, types, rng):

    N = len(x)

    # Randomly select a bead
    i = rng.integers(N)

    # Propose a displacement in 3D
    delta = rng.normal(0, s, size=3)
    new_position = x[i] + delta

    # Calculate local energy change
    delta_U = dustin_delta_energy(
        x, i, new_position, types
    )

    # Metropolis acceptance
    if delta_U <= 0 or rng.random() < np.exp(-delta_U / T):

        x[i] = new_position
        U += delta_U

        return U, True

    return U, False


# Initialize a straight polymer
def dustin_initialize(N):

    x = np.zeros((N, 3))
    x[:, 0] = np.arange(N) * R0

    return x


# Calculate initial total energy
def dustin_total_energy(x, types):

    U = 0.0
    N = len(x)

    for i in range(N):
        for j in range(i + 1, N):

            U += dustin_pair_energy(
                x[i], x[j], i, j, types
            )

    return U


# Radius of gyration squared
def dustin_rg2(x):

    r_cm = np.mean(x, axis=0)

    centered = x - r_cm

    rg2 = np.mean(np.sum(centered**2, axis=1))

    return rg2


# Complete polymer simulation
def dustin_simulate(sequence="HH", temperature=1.0,
                    sweeps=1000, step=0.1, seed=142):

    rng = np.random.default_rng(seed)

    N = len(sequence)

    # Initialize polymer and energy
    x = dustin_initialize(N)
    U = dustin_total_energy(x, sequence)

    # Arrays to store results
    coordinates = np.empty((sweeps, N, 3))
    energies = np.empty(sweeps)
    rg2 = np.empty(sweeps)
    accepted = np.zeros(sweeps, dtype=int)

    # Main simulation loop
    for sweep in range(sweeps):

        for _ in range(N):

            U, success = dustin_metropolis_step(
                x, U, temperature, step, sequence, rng
            )

            accepted[sweep] += int(success)

        # Record results after each sweep
        coordinates[sweep] = x
        energies[sweep] = U
        rg2[sweep] = dustin_rg2(x)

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
        "save_every_sweeps": 1
    }


# Test simulation when running this file directly
if __name__ == "__main__":

    results = dustin_simulate(
        sequence="H" * 16,
        temperature=1.0,
        sweeps=1000,
        step=0.1,
        seed=142
    )

    acceptance = results["accepted"].sum() / (1000 * 16)

    print("Acceptance rate:", acceptance)
    print("Mean energy:", np.mean(results["energy"]))
    print("Mean Rg²:", np.mean(results["rg2"]))

