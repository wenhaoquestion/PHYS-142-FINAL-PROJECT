"""Dustin's implementation workspace for the shared single-bead sampler.

Begin with the energy change from moving one bead and compare it with two
full energy evaluations in vendor/course/polymer_mcmc.py or hp_reference.py.
After those checks, integrate the local update into a symmetric sampler and
preserve the trajectory format in run_pilot.py for Wing and Luca. Add the
two biased proposal modes for Part C after handing off the symmetric mode.

The working pilot is available at the repository root in run_pilot.py.
"""



import numpy as np
from numba import njit  

K_BOND = 50.0
R0 = 1.0


# Pair interaction energy
@njit(cache=True)
def dustin_pair_energy(ri, rj, i, j, is_h):

    dx = ri[0] - rj[0]                                  
    dy = ri[1] - rj[1]
    dz = ri[2] - rj[2]
    r = np.sqrt(dx * dx + dy * dy + dz * dz)

    # Harmonic bond between neighboring beads
    if abs(i - j) == 1:
        return K_BOND * (r - R0)**2

    # Prevent overlapping nonbonded beads
    if r == 0:
        return np.inf

    # Determine whether both beads are hydrophobic
    if is_h[i] and is_h[j]:
        c = 1.0
    else:
        c = 0.0

    # Lennard-Jones interaction
    return 4 * (1 / r**12 - c / r**6)


# Optimized local energy change
@njit(cache=True)
def dustin_delta_energy(x, i, new_position, is_h):

    delta_U = 0.0
    N = len(x)

    for j in range(N):

        if j == i:
            continue

        old_energy = dustin_pair_energy(
            x[i], x[j], i, j, is_h
        )

        new_energy = dustin_pair_energy(
            new_position, x[j], i, j, is_h
        )

        delta_U += new_energy - old_energy

    return delta_U


# Single Metropolis step
@njit(cache=True)
def dustin_metropolis_step(x, U, T, s, is_h, rng, drift, hastings):

    N = len(x)

    # Randomly select a bead
    i = rng.integers(0, N)

    # Propose a displacement in 3D
    delta = rng.normal(0, s, size=3)
    delta[0] += drift
    new_position = x[i] + delta

    # Calculate local energy change
    delta_U = dustin_delta_energy(
        x, i, new_position, is_h
    )

    # Metropolis acceptance
    # if delta_U <= 0 or rng.random() < np.exp(-delta_U / T):

    #log form
    log_accept = -delta_U/T
    if hastings:
        log_accept += -2.0 * drift * delta[0] / s**2

    if log_accept >= 0 or rng.random() < np.exp(log_accept):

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
@njit(cache=True)
def dustin_total_energy(x, is_h):

    U = 0.0
    N = len(x)

    for i in range(N):
        for j in range(i + 1, N):

            U += dustin_pair_energy(
                x[i], x[j], i, j, is_h
            )

    return U


# Radius of gyration squared
@njit(cache=True)
def dustin_rg2(x):

    r_cm = x.sum(axis=0) / len(x)

    centered = x - r_cm

    rg2 = np.mean(np.sum(centered**2, axis=1))

    return rg2


# Compiled sweep loop
@njit(cache=True)
def dustin_run(x, U, temperature, step, is_h, sweeps, rng, drift, hastings):

    N = len(x)

    # Arrays to store results
    coordinates = np.empty((sweeps, N, 3))
    energies = np.empty(sweeps)
    rg2 = np.empty(sweeps)
    accepted = np.zeros(sweeps, dtype=np.int64)

    # Main simulation loop
    for sweep in range(sweeps):

        for _ in range(N):

            U, success = dustin_metropolis_step(
                x, U, temperature, step, is_h, rng, drift, hastings
            )

            if success:
                accepted[sweep] += 1

        # Record results after each sweep
        coordinates[sweep] = x
        energies[sweep] = U
        rg2[sweep] = dustin_rg2(x)

    return coordinates, energies, rg2, accepted

# Complete polymer simulation
def dustin_simulate(sequence="HH", temperature=1.0,
                    sweeps=1000, step=0.1, seed=142, proposal="symmetric"):

    # Choose the proposal: drift along +x, and whether to apply the Hastings factor
    if proposal == "symmetric":
        drift, hastings = 0.0, False
    elif proposal == "biased":
        drift, hastings = step, False
    elif proposal == "biased_hastings":
        drift, hastings = step, True
    else:
        raise ValueError("proposal must be 'symmetric', 'biased' or 'biased_hastings'")

    rng = np.random.default_rng(seed)

    # Convert "HHPP..." to a boolean array Numba can use
    is_h = np.array([c == "H" for c in sequence])

    N = len(sequence)

    # Initialize polymer and energy
    x = dustin_initialize(N)
    U = dustin_total_energy(x, is_h)

    coordinates, energies, rg2, accepted = dustin_run(
        x, U, temperature, step, is_h, sweeps, rng, drift, hastings
    )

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
        "proposal": proposal,
        "save_every_sweeps": 1
    }


# Test simulation when running this file directly
if __name__ == "__main__":
    import time
    dustin_simulate("HHHH", 1.0, 2, 0.1, 0)          # warm-up / compile

    start = time.perf_counter()
    results = dustin_simulate(sequence="H" * 16, temperature=1.0,
                              sweeps=1000, step=0.1, seed=142)
    print(f"Run time: {time.perf_counter() - start:.4f} s")


    # results = dustin_simulate(
    #     sequence="H" * 16,
    #     temperature=1.0,
    #     sweeps=1000,
    #     step=0.1,
    #     seed=142
    # )

    acceptance = results["accepted"].sum() / (1000 * 16)

    print("Acceptance rate:", acceptance)
    print("Mean energy:", np.mean(results["energy"]))
    print("Mean Rg²:", np.mean(results["rg2"]))

