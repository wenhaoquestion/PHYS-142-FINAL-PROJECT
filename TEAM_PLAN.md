# Four-person project plan

**Project question.** As a polymer cools, when does it become compact, and how much does its bead sequence determine the structure it adopts? Part A checks whether we can trust the sampler. Part B measures collapse. Part C tests what happens when the proposal favors one direction. Part D asks whether chains with the same composition organize differently.

Open your workspace in the first column. Your README, analysis code, report section, figures and local run files live there. Run the commands in your README from the repository root. Each lead also presents about five minutes of the talk.

| Lead | First task, in parallel | Deliverable for the team |
| --- | --- | --- |
| [1 · Kevin](kevin/) · A, bond validation and uncertainty | Derive the radial bond-length density for two beads, including the volume factor and leading correction to the mean. Integrate the normalized mean numerically at T = 1. | Compare quadrature and MCMC with a correlation-aware uncertainty. Share a routine for error bars on correlated means and a block jackknife or block bootstrap for heat capacity. Give Dustin a benchmark for the two-bead test. |
| [2 · Wing](wing/) · B, collapse of the all-H chain | Design a temperature grid spanning 0.4–5 for N = 16 and 32. Run short pilots to choose displacement size and inspect equilibration. | Plot the root of the mean squared radius of gyration, energy per bead, heat capacity per bead, and the integrated autocorrelation time of the squared radius versus temperature. Use error bars on the thermodynamic curves. Estimate the collapse temperature for each length, give the resolution of the estimate, and assess the evidence for a heat-capacity peak. |
| [3 · Dustin](dustin/) · C, proposals and sampler performance | Derive the reverse-to-forward proposal ratio for a Gaussian shift along x with μ = s. Implement the single-bead energy difference and benchmark it against the course sampler. | Hand the validated fast sampler to Wing and Luca. At N = 16 and T = 1 compare symmetric, biased uncorrected, and biased corrected sampling using mean squared gyration radius, mean tensor diagonals, acceptance rate, and autocorrelation time. Test and explain the uncorrected two-bead result against Kevin’s benchmark. Report the measured speedup. |
| [4 · Luca Georgescu](luca/) · D, sequence and contact maps | Implement contact counting and type-resolved radii. Check both on a hand-built conformation while the sampler is being optimized. Prepare the run list for H₁₆, (HP)₈, (HHPP)₄, and H₈P₈. | For N = 16 over T = 0.2–4, plot chain size, heat capacity per bead, and mean H–H contacts with error bars. Compare collapse temperatures. At T = 0.3, compare H and P root-mean-square distances from the whole-chain center of mass, and plot bead-pair contact maps separately for at least three independent seeds per sequence. Interpret sequence exceptions, differences across seeds, and what the maps establish about folding. |

## Handoffs and cross-checks

Work on one branch per lead and open a pull request when the first reusable piece is ready. Kevin reviews Dustin's sampler, Dustin reviews Kevin's statistical checks, and Wing and Luca review each other's plots. Agree on any change to the saved trajectory fields before merging it so another member can still read yesterday's runs.

1. **Release the sampler.** Dustin compares local energy changes with full energy differences for endpoint and interior moves. Use `energy` in `vendor/course/polymer_mcmc.py` for all-H chains and `hp_energy` in `hp_reference.py` for mixed chains. Kevin reviews these checks. Time the same workload on the same machine, exclude compilation from steady-state timing, and record N, attempted moves, both timings, and their ratio.
2. **Share traces before the full scans.** Wing and Luca can develop their analysis on short reference runs. Agree on seed, sequence, T, start, proposal, displacement size, burn-in, production sweeps, and save interval for each run. Record acceptance during production and express autocorrelation time in sweeps. Kevin checks that uncertainty estimates account for the save interval and that runs contain enough independent blocks for resampling.
3. **Share compute.** Wing runs the overlapping N = 16 all-H temperatures once for B and D and sends the traces and settings to Luca Georgescu. Agree beforehand on which observables to save. Split the twelve or more T = 0.3 runs across the team under Luca Georgescu’s seed list. Keep seeds distinguishable in the contact maps so everyone can see whether the chains found the same contacts.
4. **Check figures in pairs.** Kevin and Dustin verify that the tensor trace equals the squared gyration radius for each saved configuration. Wing and Luca check that the plotted size is `sqrt(mean(Rg²))`, that contacts exclude bonded neighbors and use a strict distance cutoff of 1.5, and that the all-H chain has an undefined P radius. Each reviewer reruns one figure from its recorded inputs.

## Working dates

These are suggested team checkpoints in San Diego time. The course lists a presentation window of **November 30–December 4, 2026**. Confirm the assigned slot at kickoff and prepare for the earliest date.

| Date | Team checkpoint |
| --- | --- |
| Fri evening, Nov 27 | Run the pilot in your guide, agree on shared measurements, and book a rehearsal. |
| Sat, Nov 28 | Exchange the two-bead reference, first timing comparison, run lists, and a hand-checked contact map. Start independent low-temperature runs as soon as the sampler checks pass. |
| Sun, Nov 29 | Bring one plot or diagnostic per person. Rehearse a 20-minute version for a possible Monday slot. Label pilot estimates and show across-seed disagreement when present. |
| Mon–Fri, Nov 30–Dec 4 | Deliver on the assigned day. Replace preliminary figures as runs finish and use questions from the talk to guide the final analysis. |
| Sat–Tue, Dec 5–8 | Extend runs where the autocorrelation time or seed disagreement weakens a conclusion. Freeze the data behind each final figure and draft the four report sections. |
| Wed–Thu, Dec 9–10 | Swap figure reproductions, merge prose into the approximately four-page, two-column PRL format (references excluded), and check the README from a fresh checkout. |
| Fri, Dec 11 | Kevin coordinates submission and Luca Georgescu cross-checks the files. Verify the public GitHub link in the report, the source-code ZIP, and the single PDF for Gradescope’s “Final Project Report.” Aim for 6:00 p.m. Pacific so the team can resolve upload issues before the **8:00 p.m. course deadline**. |

## Twenty-minute presentation

| Time | Speaker | Question for the audience |
| --- | --- | --- |
| 0–5 min | Kevin | How do we sample an equilibrium chain, and what exact two-bead calculation checks the method? |
| 5–10 min | Wing | Where do the size and energy data put the collapse for each chain length, and how long did it take to sample? |
| 10–15 min | Dustin | How does a directional proposal affect measured shape, and what does the Hastings correction change? |
| 15–20 min | Luca Georgescu | Which sequences bring H beads together, and how reproducible are the low-temperature contact patterns? Close by connecting compactness to the evidence for a specific fold. |
