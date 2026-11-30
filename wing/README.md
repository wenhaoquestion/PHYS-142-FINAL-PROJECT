# Wing · Part B · Locating polymer collapse

At what temperatures do 16- and 32-bead all-H chains shrink fastest, and does the heat capacity peak in the same interval? The steepest size change fell at **T = 1.125–1.250 for 16 beads** and **1.750–1.875 for 32 beads**, marked by the thick segments below. Nearby slopes have overlapping uncertainties, so the data leave the difference in collapse temperature unresolved. Both heat capacities were highest at **T = 0.4**, the coldest temperature sampled. See the [report section](report.tex) for the estimates and their limits, the [print figure](figures/collapse.pdf) for the talk, and the [assignment, p. 7](../final_projects.pdf#page=7) for the question.

![Size, energy per bead, heat capacity per bead, and correlation time across temperature for 16- and 32-bead all-H chains.](figures/collapse.png)

## Use the existing results

The [summary table](data/scan.csv) already contains the complete Part B scan: both chain lengths, 17 temperatures each, and uncertainties. The [run table](data/runs.csv) records the settings and measurements for all 136 independent runs. To redraw the four panels and print the collapse intervals, run this from the repository root in the [project environment](../README.md#run-the-first-simulation):

```sh
python -m wing.part_b
```

This command needs the project Python environment and reads the committed `wing/data/scan.csv`. For individual all-H frames, Luca can open the post-burn-in trajectories in the [handoff ZIP](data/shared_h16.zip).

## Program guide

Run these commands from the repository root. [part_b.py](part_b.py) handles the CSV tables, statistical analysis, and figures. It calls [kernel.cpp](kernel.cpp) only when a production trajectory needs to be simulated.

| What you have | Command | What it produces |
| --- | --- | --- |
| The committed `wing/data/scan.csv` | `python -m wing.part_b` | Redraws `wing/figures/collapse.pdf` and `collapse.png` and prints the steepest size intervals and heat-capacity maxima. |
| All production NPZ files under `wing/outputs/` | `python -m wing.part_b --reduce` | Reads the run settings in `wing/data/runs.csv`, discards each run’s burn-in, recomputes the run and summary tables, and redraws the figures. |
| Some or all production NPZ files are missing | `python -m wing.part_b --rebuild` | Reuses available trajectories, simulates missing runs using the settings in `wing/data/runs.csv`, then recomputes the tables and figures. |

Plotting and reduction need only the project Python environment. To simulate missing runs on macOS or Linux, install a C++17 compiler available as `c++`. Python builds and caches the shared library automatically. A fresh clone includes the tables and handoff ZIP. Full production trajectories live in the local `wing/outputs/` directory.

For the original pilot study and the script that produced the team ZIP, see the [archived Part B source](https://github.com/wenhaoquestion/PHYS-142-FINAL-PROJECT/tree/5c05edcf5e037ef87f038d990ca2199feaebee7d/wing).

## Sampling and uncertainty

The 36 [pilot runs](data/pilot.csv) tested three displacement scales at temperatures 0.4, 1.5, and 5 from straight and compact starts at both lengths. A Gaussian step of `0.12 × sqrt(T)` per coordinate yielded 31–45% acceptance across all settings. At this scale the cold, straight 32-bead chain's mean squared radius fell from 24.05 in its first 20,000 sweeps to 2.30 in its last 20,000. The compact start averaged 2.34 in both windows. At T = 5, the straight and compact starts averaged 15.39 and 8.32 in their final 20,000 sweeps, motivating longer production runs.

A first 14-point scan guided the addition of T = 1.125, 1.625 and 1.875 and longer runs near the size change. The final grid has 17 temperatures per length from 0.4 through 5. At every point, four independent seeds start two straight chains and two compact lattice chains. One sweep attempts one randomly chosen single-bead move per bead on average. Each run discards 120,000 sweeps and retains 600,000–2,400,000, with one end-of-sweep state saved every 20 sweeps.

The three thermodynamic panels pool retained frames and show one standard error from a contiguous-block jackknife. Each resample recomputes `sqrt(mean(rg2))`, `mean(energy)/N`, and `var(energy)/(N*T**2)` using total potential energy and its population variance. The fourth panel shows the longest estimated integrated correlation time of `rg2` among the four replicas, in sweeps. A trajectory of length `L` sweeps contributes roughly `L/(2*tau)` effectively independent size measurements.

The [summary table](data/scan.csv) reports split R-hat for energy and squared radius. Values close to one indicate agreement of replica halves on that observable. The block length targets ten times the longest measured correlation time across squared radius, energy, and squared energy fluctuations. `block_adequate` flags whether each replica has at least eight such blocks with finite estimates. The plotting command compares slopes using the standard error of each difference, including the covariance when two intervals share an endpoint. Intervals within two standard errors of the largest slope overlap between lengths at T = 1.25–1.75.

## Shared trajectories

The [H16 handoff ZIP](data/shared_h16.zip) contains post-burn-in NPZ files organized by recipient.

- **Luca** gets four independent coordinate traces per overlapping temperature through T = 4. Each file contains 200 equally spaced frames, matched total energies, `rg2`, H–H contact counts and absolute sweep numbers. The export checks each frame against the course energy and size calculations and uses Luca's contact routine. Use the file's `save_every_sweeps` for its sampling interval. For the full 20-sweep-resolution coordinates, use the matching local `wing/outputs/` file and discard its recorded burn-in.
- **Kevin and Dustin** get the full retained scalar trace for H16 at T = 1, replica 0, at the original 20-sweep spacing. Use this trace for an independent block-error check. The published curves pool all four replicas. In both exports, `accepted` counts successful moves over the entire interval ending at each saved frame.

For a cross-check, extract `luca/H16_T1_seed1601000.npz` and `kevin/H16_T1_seed1601000.npz` from the ZIP. The 200 coordinate frames give RMS radius 1.49610 and heat capacity per bead 1.47631. The same run's 60,000 retained scalar frames give 1.48908 ± 0.00721 and 1.48179 ± 0.02621, respectively. Use the same frames when comparing analyses.

## Five-minute presentation · team minutes 5–10

| Time in Wing's segment | What to show |
| --- | --- |
| 0:00–1:00 | Introduce radius of gyration as the typical distance of a bead from the chain center. The cold 32-bead pilot shows why a straight chain needs time to compact. |
| 1:00–2:30 | Read panel (a) from right to left. The 32-bead radius falls from 3.41 to 1.52. Point to the steepest intervals at 1.125–1.250 and 1.750–1.875, then explain that nearby slopes can exchange places within error. |
| 2:30–4:00 | Use panels (b) and (c) to distinguish lower mean energy from larger energy fluctuations. Both heat capacities are highest at 0.4, outside the two highlighted intervals. |
| 4:00–5:00 | At T = 1.625 the slowest 32-bead run had about 5,906 sweeps of correlation time. Its 2.4 million sweeps amount to about 200 independent size measurements. Hand off to Dustin’s comparison of proposal rules. |
