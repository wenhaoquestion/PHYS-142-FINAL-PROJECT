# Kevin · Part A · Validating the sampler

Your job is to establish a numerical reference for the simplest chain and give the team a way to estimate uncertainties from correlated measurements. Dustin will use your two-bead reference to test his biased sampler. Wing and Luca will use your uncertainty routines on their temperature scans.

## Your files

| File | What to do here |
| --- | --- |
| [part_a.py](part_a.py) | Run the two-bead geometry check. Extend the script with quadrature, production summaries and the reference-density plot. |
| [uncertainty.py](uncertainty.py) | Build and test the shared correlation and resampling routines. |
| [report.tex](report.tex) | Write the Part A methods and results for the shared manuscript. |
| [figures/](figures/) | Save the figures you want to include in the report. |
| [outputs/](outputs/) | Store local pilot traces and later runs. Each run should have a distinct name. |

## First run

Follow the [environment setup](../README.md#run-the-first-simulation). Run both commands from the repository root.

```sh
python run_pilot.py --sequence HH --temperature 1 --sweeps 2000 --step 0.1 --seed 101 --output kevin/outputs/pilot.npz
python -m kevin.part_a kevin/outputs/pilot.npz
```

The diagnostic checks that the two-bead squared gyration radius equals one quarter of the squared bond length at every saved sweep. A passing check confirms the trajectory geometry. The equilibrium test below uses the distribution of bond lengths.

## Build the reference and measure the error

1. **Derive the reference curve.** Start with the single spring in Eq. 12. Integrate over the direction of the separation vector and show how the spherical shell volume supplies the factor $d^2$. Write the mean as the ratio of the integrals of $d^3 e^{-k(d-r_0)^2/T}$ and $d^2 e^{-k(d-r_0)^2/T}$ over $d\geq0$. Expand around $r_0$ to derive the handout’s leading correction. [Assignment, p. 7](../final_projects.pdf#page=7)
2. **Compute two independent estimates.** Extend [part_a.py](part_a.py). Evaluate both integrals with `scipy.integrate.quad` using $k=50$, $r_0=1$, and $T=1$. Tighten the quadrature tolerance and check that the quoted digits stay stable. For the MCMC estimate, plot the bond-length trace, record your burn-in choice, and average the retained lengths, including repeated states after rejected moves. Overlay the normalized reference density on a density-normalized histogram.
3. **Write the common uncertainty routine.** Add your implementation to [uncertainty.py](uncertainty.py). For equally spaced measurements, use the convention $\tau_{\rm int}=1/2+\sum_{t=1}^W\rho(t)$ and document how you choose the cutoff $W$ before the noisy tail. The standard error of the mean is approximately $s\sqrt{2\tau_{\rm int}/M}$ for $M$ retained measurements with sample standard deviation $s$. Multiply the correlation time by the saved sweep interval when reporting it in sweeps. Check the routine on independent random draws and compare its standard error with the standard deviation of the means of $B$ long, equal-length blocks divided by $\sqrt{B}$. [Lab 12](../vendor/course/lab12.ipynb)
4. **Handle nonlinear quantities.** Implement a block jackknife or block bootstrap that recomputes a supplied statistic on each resample. Try increasing block lengths beyond the relevant correlation scale while retaining enough blocks to estimate scatter. If the uncertainty keeps changing or there are too few blocks, extend the run. Give Wing and Luca examples for $\sqrt{\langle R_g^2\rangle}$ and $C_V/N$. For heat capacity, recompute both energy moments from each resample.

## Handoffs and presentation

- **Dustin** needs the quadrature mean, its numerical precision, the symmetric MCMC mean with its standard error, and the seed and settings. Aim to share the reference by November 28 so he can test independently. Review his local-energy checks together and compare his two-bead results to your reference.
- **Wing and Luca Georgescu** need your routine, a short usage example, the blocking choice and time units. Ask each to reproduce one error bar from a saved trace.
- **Report and talk.** Write the Part A paragraph in your [report section](report.tex). Give the measured difference between quadrature and sampling in units of the MCMC standard error. Open the talk (minutes 0–5) with the polymer question, show the reference curve against the histogram, and explain how temporal correlation affects the error. Hand over to Wing for the longer chains.
