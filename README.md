# Polymer collapse with Markov chain Monte Carlo

**UC San Diego · PHYS 142/242 · Fall 2026 · Final Project 4**

As a chain of beads cools, at what temperature does it become compact? If half the beads are hydrophobic, does their order determine which beads meet? Our four-person project uses a three-dimensional bead–spring model to study these questions. The required experiments generate their own data.

**Start here:** [See the four assignments and handoffs](TEAM_PLAN.md) · [Find your program and workspace](#individual-workspaces) · [Shared programs and course materials](#files-and-course-materials) · [Read the assignment, pp. 7–8](final_projects.pdf#page=7) · [Open the report scaffold](report/main.tex)

## Run the first simulation

Use **CPython 3.12**. From a terminal on macOS or Linux:

```sh
git clone https://github.com/wenhaoquestion/PHYS-142-FINAL-PROJECT.git
cd PHYS-142-FINAL-PROJECT
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_pilot.py
```

On Windows PowerShell, create the environment with `py -3.12 -m venv .venv`, then use `.\.venv\Scripts\python.exe` in place of `python` in the remaining commands. If you received the ZIP, extract it and open a terminal in the folder containing this README.

On the Mac used to prepare the project, the environment is already installed. From the project folder, run `.venv/bin/python run_pilot.py`. To reinstall offline on that Mac, activate a Python 3.12 environment and run `python -m pip install --no-index --find-links .wheelhouse -r requirements.txt`. The shared source ZIP is portable. The wheel cache is local to this Apple Silicon Mac.

The default pilot starts two H beads one bond length apart and makes 1,000 sweeps at T = 1 with seed 142. It prints the acceptance fraction and saves `outputs/pilot.npz`. To give the sequence lead a 16-bead trajectory to try:

```sh
python run_pilot.py --sequence HHPPHHPPHHPPHHPP --temperature 0.3 --sweeps 100 --seed 143 --output outputs/hhpp-pilot.npz
```

Each run starts from a straight chain and includes relaxation from the first sweep. Use these short runs to check code and data flow. Choose production lengths and burn-in from the behavior of the observable at each temperature. Reusing an output path replaces that file.

## Read a trajectory

```python
import numpy as np

with np.load("outputs/pilot.npz") as run:
    print(run.files)
    print(run["coordinates"].shape)  # (1000 sweeps, 2 beads, 3 coordinates)
    print(run["energy"][:5])         # total energy after each of the first five sweeps
```

One sweep is N attempted single-bead moves. At index `t`, `coordinates[t]`, `energy[t]`, and `rg2[t]` refer to the same end-of-sweep state. `accepted[t]` counts accepted moves in that sweep. A sweep with zero acceptances still contributes its state. Sequence, temperature, displacement scale, seed, starting geometry, proposal and save interval are stored in the same file. Keep separate files for each independent run.

## Individual workspaces

Select your name to open your folder. Its README gives the commands to run from the repository root. Edit your own analysis script and `report.tex`, save local trajectories in `outputs/`, and commit your report figures in `figures/`.

| Workspace | What the programs do | Research task |
| --- | --- | --- |
| [Kevin](kevin/) · A · Validation and uncertainty | [part_a.py](kevin/part_a.py) compares two-bead bond lengths with a quadrature reference and can plot the measured distribution. [uncertainty.py](kevin/uncertainty.py) estimates standard errors for correlated samples using autocorrelation time and block means. | At T = 1, compare the mean bond length from quadrature and sampling with a correlation-aware error bar. |
| [Wing](wing/) · B · Coil–globule transition | [part_b.py](wing/part_b.py) makes the four-panel collapse figure. The [Part B program guide](wing/README.md#program-guide) gives commands to replot from the published CSV, recalculate from saved trajectories, and simulate missing runs. | Run `python -m wing.part_b` to reproduce the [four-panel temperature scan](wing/figures/collapse.png) from the published measurements. |
| [Dustin](dustin/) · C · Sampler and Hastings correction | [part_c.py](dustin/part_c.py) checks that the three gyration-tensor diagonals sum to the saved squared radius in each symmetric-pilot frame. [fast_sampler.py](dustin/fast_sampler.py) simulates H/P chains with symmetric single-bead proposals and local energy updates. | Validate and time a fast local energy update. At N = 16, T = 1, compare three samplers and revisit the N = 2 bond. |
| [Luca Georgescu](luca/) · D · Sequence and structure | [part_d.py](luca/part_d.py) reads a trajectory and reports chain size, heat capacity per bead and mean H–H contacts after the chosen burn-in. Its `--scan` mode simulates four sequences and saves the preliminary data and plot. | Scan four sequences across T = 0.2–4. At T = 0.3, compare H/P radii and contact maps from at least three seeds per sequence. |

Kevin owns the shared uncertainty module, and Dustin owns the shared fast sampler. Both modules live in their owners’ folders. The course starter, pilot runner and environment are shared by everyone.

The [team plan](TEAM_PLAN.md) gives the deliverables, cross-checks, presentation order and suggested dates. Wing’s shared all-H trajectories give the team a common input for comparing measurements.

## Files and course materials

| File | Use |
| --- | --- |
| [Course handout](final_projects.pdf) | Page 1 gives the submission rules. Pages 7–8 give Parts A–D, page 9 finishes the optional extensions, and page 10 lists the references. |
| [polymer_mcmc.py](vendor/course/polymer_mcmc.py) | The course baseline constructs a straight all-H chain, recomputes its full energy for each proposed move and tracks its squared gyration radius. Run the two- and 16-bead examples with `python vendor/course/polymer_mcmc.py`. |
| [hp_reference.py](hp_reference.py) | The handout describes a `types=` argument that is absent from the downloaded starter. This companion implements Eq. 15 for mixed H/P sequences and supplies reference energies for testing local updates. |
| [run_pilot.py](run_pilot.py) | Simulates a short all-H or mixed H/P trajectory with symmetric Gaussian moves. Saves coordinates, energy, squared gyration radius and acceptance counts after every sweep in an NPZ file. |
| [test_reference.py](tests/test_reference.py) | Tests pair energies, nonbonded overlaps and sequence length. Checks that an all-H pilot reproduces the course sampler at the same seed, that mixed-sequence energies match their saved coordinates and that two-bead geometry is consistent. |
| [Lab 12 notebook](vendor/course/lab12.ipynb) | Course examples of blocking, autocorrelation and resampling. [Download provenance and checksums](vendor/course/README.md) |
| [Report guide](report/README.md) | Editable two-column PRL manuscript, references, the downloaded course Overleaf template, and build instructions. |

Run `python -m unittest discover -s tests` to check the reference energies and the pilot against the original course sampler. Wing’s [Part B results and reproduction guide](wing/README.md) include the production settings, statistical checks and shared 16-bead trajectories.

## Presentation and submission

The course schedules presentations for **November 30–December 4, 2026**. The talk is about 20 minutes, with all four members speaking. **The report and code are due Friday, December 11, 2026 at 8:00 p.m. Pacific.** The course asks for a public GitHub repository with run instructions, a source ZIP, and a single two-column report PDF of about four pages excluding references. Include the repository URL in the report and submit the PDF to Gradescope under “Final Project Report.” Check the repository's visibility before submission. [Course instructions, p. 1](final_projects.pdf#page=1)

After committing the final source and any inputs needed to reproduce your figures, create the matching ZIP from that commit:

```sh
git archive --format=zip --prefix=PHYS-142-FINAL-PROJECT/ --output=../phys142-final-source.zip HEAD
```
