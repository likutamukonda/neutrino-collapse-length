# The lightest neutrino as the length scale of gravitational collapse, and when gravity can still entangle

Paper 1 of a series by Shikukumwa Likuta Mukonda, University of Namibia, Windhoek. **Draft.** It is a theory, and no physicist has checked it yet. Questions and corrections are welcome on the issues page. **The paper: [paper/main.pdf](paper/main.pdf).** Address of this repository: <https://github.com/likutamukonda/neutrino-collapse-length>.

What it claims:

1. **A length for the Diósi–Penrose model.** That model needs a smearing length R0 which it does not fix. The paper sets it to ħ/(2mc), with m the mass of the lightest neutrino. This is an added postulate with a reason, not a derivation. What is proved is that ħ/(2mc) is the smallest spread of the centre of a particle with spin ½ that all observers share.
2. **An exact condition** for when gravity can still entangle two masses in this model, for every smearing and any number and arrangement of positions. This is a theorem. For two positions each others published the same criterion a few days earlier.

The paper also recovers the known equations of its subject from the model (Dirac, Pauli, Schrödinger, the fine structure of hydrogen, Born's rule, Newton's laws for mean values, the levels of neutrons in the gravity of the Earth) and compares with measurements. Table 6 lists every equation with its status.

The mass of the lightest neutrino is not known and stays open here.

## What is where

| Path | What it holds |
| --- | --- |
| `paper/` | `main.tex`, one file per section, `macros.tex`, `refs.bib` |
| `paper/generated/` | numbers and tables written by the program. Never edit them by hand |
| `data/` | the measured values used in tables and figures, each line with its source |
| `figures/` | figures as PDF, each made by `code/figures.py` |
| `code/` | `paper_numbers.py` prints every number of the paper, `blur.py` holds the smeared pair energies, `known_limits.py` checks the known equations of sections 2 and 4, `place_spin.py` checks section 2 and appendix A, `smallest_spread.py` checks section 2.3 and appendix B, `theorem_check.py` tests the theorem, `search_two_places.py`, `long_lines.py` and `discs.py` belong to section 7, `figures.py` draws the figures, `compare_output.py` compares a fresh run with the saved output |
| `checks/` | programs of the conversation that refereed the paper, written without using those in `code/`, with their output |
| `.github/workflows/numbers.yml` | runs the number program on GitHub after every change and compares it with the saved output |
| `code/output/` | the saved output |
| `SOURCES.md` | for each source, where in it the claim stands and who opened it |
| `HOW-THIS-WAS-MADE.md` | who did what, with which tools |
| `ERRATA.md` | errors that were found |

## How to run it

Python 3 with the packages in `requirements.txt`, and LaTeX with latexmk.

```
python3 -m pip install -r requirements.txt
python3 code/paper_numbers.py
python3 code/figures.py
cd paper && latexmk -pdf main.tex
```

The numbers take about a minute and a half on four cores. To see whether they come out as saved, move `code/output/parts.json` away, run the program and then `python3 code/compare_output.py MOVED_FILE`. The checks run one by one, for example `python3 checks/theorem.py`, each in two minutes or less. `--only CD` runs single parts again. In the text a number stands as `\val{key}`. A key that the program did not print stops LaTeX.

## Licence

The programs and their outputs are released under the [MIT licence](LICENSE). The paper itself, its text and its figures in the PDF and in the `.tex` files, is © 2026 Shikukumwa Likuta Mukonda, all rights reserved, and is not covered by the MIT licence. The measured values in `data/` belong to the sources named there.
