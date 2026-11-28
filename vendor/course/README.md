# Course materials

These are the original files from Javier Duarte's Fall 2026 PHYS 142/242 course repository, retrieved on November 27, 2026. Both come from commit `c60c2857e642fec482fc9dc85443e22be316165e`. The repository at this revision has no license file or declared software license. [Course repository at the pinned revision](https://github.com/jmduarte/phys142/tree/c60c2857e642fec482fc9dc85443e22be316165e)

| Local copy | What it provides | Upstream file |
| --- | --- | --- |
| [polymer_mcmc.py](polymer_mcmc.py) | NumPy reference energy, squared radius of gyration and symmetric single-bead Metropolis sampler. Running the script prints a two-bead example and a short 16-bead relaxation trace. | [Course starter](https://github.com/jmduarte/phys142/blob/c60c2857e642fec482fc9dc85443e22be316165e/assignments/final_projects/polymer_mcmc.py) |
| [lab12.ipynb](lab12.ipynb) | Statistical Error Estimation. The notebook covers autocorrelation, effective sample size, blocking, jackknife and bootstrap. Its six teaching illustrations are embedded. Open it in a notebook viewer to read it offline. | [Lab 12](https://github.com/jmduarte/phys142/blob/c60c2857e642fec482fc9dc85443e22be316165e/labs/lab12/lab12.ipynb) |

**Starter API.** `metropolis(x, T, n_sweeps, step, rng)` returns energy and `R_g²` after each sweep, the overall acceptance fraction, and the final coordinates. One sweep attempts as many moves as there are beads. The handout mentions a `types=` argument. The pinned file provides the all-H energy only. Use it as the reference when testing the team's HP extension against an all-H chain. Parts A–D generate their own samples from bead positions and random seeds.

**Lecture 21.** The course syllabus lists “MCMC for protein folding.” The public course index does not provide slides for that lecture as of November 27. The model equations and all required measurements appear in the supplied handout, pp. 7–8. [Course index](https://jduarte.physics.ucsd.edu/phys142/README.html) · [Course syllabus](https://jduarte.physics.ucsd.edu/phys142/syllabus.pdf)

To check both downloads, run `shasum -a 256 -c SHA256SUMS` in this directory, or use `sha256sum -c SHA256SUMS` on Linux.
