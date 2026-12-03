# When Do Attribution Graphs Recover Model Interactions?

Online Resource 1, supplementary material for *Data Mining and Knowledge Discovery*.

Code and results for *When Do Attribution Graphs Recover Model Interactions? A Held-Out Audit for Feature Modules*, by Ehsan Moradi, Department of Computer Science, University of Calgary (e.moradi@ucalgary.ca). The paper extends [Community Detection on Model Explanation Graphs for Explainable AI](https://arxiv.org/abs/2510.27655).

The audit checks how often changing two inputs produces a material departure from additivity in a fixed predictor. Each pair has a one-sided confidence bound, corrected for the number of pairs, and a count of probes that met the stated input constraints. The simulations include known interactions and additive controls. The fitted-model studies use four public regression datasets and a 64-feature neural digit classifier. A separate simulation varies admission and the known prevalence of a weak connecting edge around 2%. It compares five pilot allocations and uniform testing at a fixed cost. The revised results report bridge detection, recall across all qualifying edges and exact component recovery. They include a second regression pilot at the same cost and simultaneous bounds on the number of components in each full gated regression audit.

## Reproduce the results

Use Python 3.14.5 for the verified environment. From the project root on Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r repro/requirements.txt
.\.venv\Scripts\python repro/reproduce.py
```

On macOS or Linux, use `.venv/bin/python` in place of `.\.venv\Scripts\python`. The replay downloads four archives from UCI and verifies their checksums. The digit images ship with scikit-learn. It writes new CSV files to `repro/generated/` and checks them against `repro/results/`. The reference comparison requires exact equality for scientific outputs. Wall-clock times are machine dependent and excluded. The launcher sets two OpenMP threads for the boosted trees and one OpenBLAS thread. Changing the training thread count can change the fitted trees.

## Regenerate the manuscript

The included tables and figure can be regenerated from the archived CSV files without retraining. The following commands assume the virtual environment is active and a LaTeX installation is available.

```text
python repro/summarize.py
pdflatex -interaction=nonstopmode -halt-on-error Manuscript.tex
bibtex Manuscript
pdflatex -interaction=nonstopmode -halt-on-error Manuscript.tex
pdflatex -interaction=nonstopmode -halt-on-error Manuscript.tex
```

Use `python repro/summarize.py --tables-only` to refresh the seven LaTeX tables from the archive without generating figures. Pass `--results repro/generated` to use replay outputs. The experiment design, thresholds, data citations and limitations are in [the manuscript source](Manuscript.tex). [The results guide](repro/README.md) describes the individual files and scripts.
