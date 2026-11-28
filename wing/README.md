# Wing · Part B · Locating polymer collapse

Your question is whether a 16-bead chain and a 32-bead chain shrink over the same temperature interval, and whether the heat capacity singles out that interval. You own the all-H temperature scans and the figure that compares the two lengths. [Assignment, p. 7](../final_projects.pdf#page=7)

## Your files

| File or folder | What belongs here |
| --- | --- |
| [part_b.py](part_b.py) | Start with the pilot diagnostic and extend it to compare temperatures and chain lengths. |
| [report.tex](report.tex) | Write the Part B results. The main manuscript includes this file. |
| [outputs/](outputs/) | Keep local trajectories and intermediate tables here, with a distinct name per run. |
| [figures/](figures/) | Commit the figure used in the report here. |

## Get your first trace

Follow the [environment setup](../README.md#run-the-first-simulation), then run this from the repository root. It starts 16 H beads in a straight line, with one saved configuration per sweep.

```sh
python run_pilot.py --sequence HHHHHHHHHHHHHHHH --temperature 1.0 --sweeps 200 --step 0.1 --seed 201 --output wing/outputs/pilot.npz
python -m wing.part_b wing/outputs/pilot.npz
```

Open the file with `numpy.load`. Plot `rg2` and `energy / 16` against sweep number. Calculate acceptance as `run["accepted"].sum() / (16 * len(run["accepted"]))`. Bring these traces to Dustin and Kevin so you can agree on what to save and how to detect relaxation. This pilot gives you working inputs while Dustin builds the faster sampler.

## Build the scan

1. **Choose temperatures with Luca.** A first pass for both chain lengths could use T = 0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0, 4.0 and 5.0. Add points where the size changes rapidly. Give Luca the N = 16 all-H runs that overlap Part D, including the coordinates Luca needs for contact counts. Luca coordinates the separate three-seed study at T = 0.3.
2. **Set the production length from pilot evidence.** Once Dustin validates [the fast sampler](../dustin/fast_sampler.py), compare independent starts at representative low, middle and high temperatures. Inspect both energy and size. Tune the displacement scale in pilot runs, then fix it for production at that setting. Record the starting geometry, seed, step size, acceptance, discarded sweeps, retained sweeps and save interval. If runs stay in different regimes, extend them and show the disagreement.
3. **Reduce each equilibrated trace.** Extend [part_b.py](part_b.py) to compute chain size as `sqrt(mean(rg2))`, energy per bead as `mean(energy) / N`, and heat capacity per bead as `var(energy) / (N * T**2)` using the population variance of total energy. Use [Kevin's uncertainty routines](../kevin/uncertainty.py) when ready to apply his block method on contiguous production samples. Recompute the full square root or variance inside each resample. Estimate the integrated autocorrelation time of `rg2`, express it in sweeps, and compare it with the retained run length.
4. **Locate the collapse.** Plot the two chain lengths together in four panels showing size, energy per bead, heat capacity per bead and autocorrelation time versus T. Add uncertainty bars to the three thermodynamic curves. Mark the temperature interval over which size changes most sharply, state your criterion and grid resolution, and check whether a heat-capacity peak falls there within uncertainty.

## What to hand over

- **To Luca Georgescu:** share the overlapping N = 16 coordinates and run settings, plus the command that regenerates them. Both of you should obtain the same size and heat capacity from one shared trace.
- **To Kevin and Dustin:** send one retained trace with its burn-in and save interval. Ask Kevin to reproduce one error bar and flag slow temperatures to Dustin.
- **For the report and talk:** deliver the four-panel figure, its plotting command, a table of run settings, and your paragraph in [report.tex](report.tex). You speak at minutes **5–10**. Use one size curve to explain how you located collapse, then show whether the heat capacity and sampling times support that interpretation. [Team schedule](../TEAM_PLAN.md)
