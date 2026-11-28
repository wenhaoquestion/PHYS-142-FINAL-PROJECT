# Writing the report

Write each Results section in its owner's file. [Kevin · A](../kevin/report.tex) · [Wing · B](../wing/report.tex) · [Dustin · C](../dustin/report.tex) · [Luca · D](../luca/report.tex)

[main.tex](main.tex) assembles the four sections in order. Edit the abstract, introduction, shared methods, conclusion and contributions there. Put citations in [references.bib](references.bib). Replace the italic drafting prompts with your group's measurements and arguments.

Save a report figure in your own `figures/` folder. Inside your `report.tex`, refer to it with a relative path, for example `\includegraphics[width=\columnwidth]{figures/collapse.pdf}` once you have created that PDF.

## Build

With TeX Live or MacTeX, run the following from the repository root. The installation needs REVTeX 4.2, BibTeX and `latexmk`.

```sh
cd report
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex
```

Open `report/build/main.pdf`. For Overleaf, put `main.tex` and `references.bib` at the project root. Beside them, create folders named `kevin`, `wing`, `dustin` and `luca`. Upload each person's `report.tex` and any cited `figures/` into the matching folder. Select `main.tex` as the main document and pdfLaTeX as the compiler. The original course project is also available as a [local ZIP](course-template.zip) or through the [course Overleaf link](https://www.overleaf.com/read/drwctbrvmzfs#705aa6).

## Plan the four pages

| Space | Use |
| --- | --- |
| Page 1 | Introduce the physics, state the model and sampling choices, and give the two-bead validation with an uncertainty. |
| Page 2 | Combine the two chain lengths’ size, energy, heat capacity and autocorrelation results in a labeled figure. Compare the three proposal rules in a compact table. |
| Page 3 | Compare the four sequence scans and their low-temperature H and P distances. Group panels by observable so readers can compare sequences directly. |
| Page 4 | Show the seed-resolved contact maps with a shared scale, interpret agreement and trapping, and close with limitations, contributions and the code link. Reserve space for the AI-use appendix. |

The handout asks for about four pages including figures and tables, excluding references. After the references, finish with the AI-use appendix (at most half a page). The scaffold records the initial setup assistance. Each member should add their actual use before submission. [Course syllabus, AI-use appendix](https://github.com/jmduarte/phys142/blob/c60c2857e642fec482fc9dc85443e22be316165e/syllabus/syllabus.tex#L193-L201)

## Sources

- `course-template.zip` is the unchanged source download from the handout’s Overleaf link. It contains the example manuscript, its bibliography and two sample figures. SHA-256 for this copy is `8eefa1281a5bc7ed403576d83e50932c192fc8b3eb986f336ad595350f88b822`. [Course template](https://www.overleaf.com/read/drwctbrvmzfs#705aa6)
- Four entries in `references.bib` come from the pinned course bibliography. The fifth is Lau and Dill, reference 15 in the supplied handout. The bibliography includes references 11–15 for the required project. [Course bibliography](https://github.com/jmduarte/phys142/blob/c60c2857e642fec482fc9dc85443e22be316165e/assignments/final_projects/final_projects.bib) · [Lau and Dill](https://doi.org/10.1021/ma00200a030)
