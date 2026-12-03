# Experiment files and outputs

Online Resource 1 for *When Do Attribution Graphs Recover Model Interactions? A Held-Out Audit for Feature Modules*, by Ehsan Moradi, Department of Computer Science, University of Calgary (e.moradi@ucalgary.ca).

Run `python repro/reproduce.py` from the project root with the packages in `repro/requirements.txt`. The root README gives installation and manuscript build instructions. Reproducing the archived numbers uses the default seeds, probe counts and thread settings. The two chronological tasks use the same audit dates across model seeds. The digits task uses random image-level splits of the scikit-learn subset.

| File in `results/` | Unit of observation |
|---|---|
| `synthetic.csv` | One run per generator, correlation and seed, with full-audit and attribution-only partition results. |
| `synthetic_screen.csv` | One run per non-additive generator, correlation, seed, screen and budget, including ranking and module-recovery scores. |
| `real.csv` | One boosted-tree fit, query rule and threshold. Includes predictive quality, admissions, certified edge counts and descriptive timings in seconds. |
| `real_edges.csv` | One fitted regressor, query rule and pair at the primary threshold. Includes admissions, nondegenerate admissions, exceedances, simultaneous lower bound and decision. |
| `real_screen.csv` | One fitted regressor, screen, rule and budget. The recovered count uses the full audit with the same rule as the reference. |
| `bike_blocks.csv` | One fitted Bike regressor and contrast under the distance and calendar rules. The two contrasts share row draws within each fit. |
| `digits.csv` | One digit classifier and rule, with ten-class accuracy, median admission and number of certified candidates for the digit-eight score. |
| `digits_edges.csv` | One classifier, rule and sampled pair. Pixel indices are zero-based in row-major order on the 8 by 8 image. |

The supplemental archive includes the manuscript source so that table regeneration works directly after extraction. The upload-ready manuscript source archive also includes the LaTeX formatting files required to typeset the paper.

## Individual commands

`run.py` performs the simulations and the four regression studies. `extensions.py` runs the Bike calendar-block and neural classifier studies. Each accepts `--out` and `--cache`. For these individual commands, use `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=2`, as in the replay launcher. `verify.py --results DIRECTORY` checks all eight result files. `summarize.py --results DIRECTORY` rewrites the marked table bodies and regenerates the plot in the project root.

The synthetic checks compare analytic contrasts with direct model queries. The regression checks verify TreeSHAP attribution efficiency and the interaction matrix row sums. The coalition screen adapts the local statistic from Appendix C of iShap to rank pairs across anchors. The audit counts do not measure interactions in the outcome-generating process.
