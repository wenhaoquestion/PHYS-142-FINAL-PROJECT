# Dustin · Part C and the fast sampler

Give Wing and Luca Georgescu a tested symmetric sampler they can use for their temperature scans. Then use the same implementation to ask whether a proposal that favors positive x changes the apparent shape of a 16-bead chain.

## Your files

| File | Use |
| --- | --- |
| [part_c.py](part_c.py) | Run the tensor consistency check below, then extend it for the three-sampler comparison. |
| [fast_sampler.py](fast_sampler.py) | Implement the local energy update and the shared sampler here. |
| [report.tex](report.tex) and [figures/](figures/) | Write your results in the report section and save your final figure panels here. |
| [outputs/](outputs/) | Store pilot and production trajectories under distinct names. |

## Start with a reference trajectory

Activate the environment following the [project README](../README.md). Run these commands from the repository root. The short trajectory gives you an example of every field the team expects.

```sh
python -m unittest discover -s tests
python run_pilot.py --sequence HHHHHHHHHHHHHHHH --temperature 1 --step 0.1 --sweeps 100 --seed 301 --output dustin/outputs/pilot.npz
python -m dustin.part_c dustin/outputs/pilot.npz
```

## Build the sampler and hand it off first

1. Work in `dustin/fast_sampler.py`. For a proposed move of bead $i$, compute the change in its one or two incident spring energies and its interactions with every bead $j$ satisfying $|i-j|\ge 2$. Count each affected pair once. Apply the attraction only to H–H pairs. Update coordinates and cached energy together when the proposal is accepted.
2. Test endpoint and interior moves on bent all-H and mixed chains. Compare each local change with the full energy after the move minus the full energy before it. Use the [course energy](../vendor/course/polymer_mcmc.py) for all-H and the [HP reference](../hp_reference.py) for mixed chains. Check periodically that the cached total agrees with a full recomputation after both accepted and rejected moves.
3. Keep the [pilot's trajectory fields](../run_pilot.py), units and end-of-sweep recording convention. Send Wing and Luca a working invocation, one short example output, and the exact commit after Kevin reviews the energy checks. Document the seed, sequence, temperature, step, start, proposal, production length, burn-in and save interval for each run.
4. Time the course sampler and your symmetric sampler on the same machine with the same all-H chain, sweeps, proposal scale and recorded observables. Warm up compiled code before timing. Report median elapsed times over repeated runs and speedup as baseline time divided by optimized time.

## Run the Hastings experiment

Extend `dustin/part_c.py` for the comparison. At $N=16$, $T=1$, use a common displacement scale $s$ for the symmetric, biased uncorrected and biased corrected modes. For the biased modes draw a displacement with mean $(s,0,0)$ and covariance $s^2 I$. Derive the correction by evaluating the same Gaussian at the reverse and forward displacements. Check that their log-density difference vanishes at zero drift and is negative for a positive x displacement when the drift is positive. Add it to $-\Delta U/T$ for the corrected acceptance decision.

Use independent seeds, inspect relaxation, and record where production starts. Center every saved conformation on its own center of mass. Compute the three diagonal gyration components and verify their sum equals `rg2` at every sweep. Tabulate each mode's mean `rg2`, mean diagonals, acceptance fraction and integrated autocorrelation time of `rg2` in sweeps. Use Kevin's correlated-error routine for the means. To quantify anisotropy, also estimate the mean and uncertainty of the per-sweep difference $S_{xx}-S_{yy}$.

Repeat the biased uncorrected run for two beads at $T=1$ and compare the mean bond length with Kevin’s quadrature value. To explain it, write the change in $r_2-r_1$ when bead 1 or bead 2 moves. Those choices have equal probability and opposite signs, giving a symmetric proposal for the relative coordinate.

**Report and talk.** Give Kevin your two-bead comparison for review. Write the Methods speedup and Part C results, including the ratio derivation and three-mode table. Use minutes 10–15 to explain one directional move, show the measured tensor components with uncertainties, and close with the two-bead check.




## Reproducing Part C

Run the following commands from the repository root
after installing the dependencies in requirements.txt.

```sh
# Benchmark the optimized sampler
python -m dustin.benchmark

# Generate the full Part C simulation data
python -m dustin.part_c

# Generate burn-in plots
python -m dustin.part_c --plot-burn-in

# Generate the results table
python -m dustin.part_c --table

# Reproduce the two-bead experiment
python -m dustin.part_c --two-bead
```

The main experiment uses 10 fixed random seeds per
proposal, 620,000 sweeps per run, 20,000 burn-in
sweeps, and a recording interval of 10 sweeps.

Processed results are saved in dustin/data/,
figures in dustin/figures/, and simulation data
in dustin/outputs/.

