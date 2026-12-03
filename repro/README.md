# Experiment files and outputs

Supplementary material for *Data Mining and Knowledge Discovery*.

Online Resource 1 for *When Do Attribution Graphs Recover Model Interactions? A Held-Out Audit for Feature Modules*, by Ehsan Moradi, Department of Computer Science, University of Calgary (e.moradi@ucalgary.ca).

Run `python repro/reproduce.py` from the project root with the packages in `repro/requirements.txt`. The root README gives installation and manuscript build instructions. Reproducing the archived numbers uses the default seeds, probe counts and thread settings. The two chronological tasks use the same audit dates across model seeds. The digits task uses random image-level splits of the scikit-learn subset.

| File in `results/` | Unit of observation |
|---|---|
| `synthetic.csv` | One run per generator, correlation and seed, with full-audit and attribution-only partition results. |
| `synthetic_screen.csv` | One run per non-additive generator, correlation, seed, screen and budget, including ranking and module-recovery scores. |
| `real.csv` | One boosted-tree fit, query rule and threshold. Includes predictive quality, admissions, certified edge counts and descriptive timings in seconds. |
| `real_edges.csv` | One fitted regressor, query rule and pair at the primary threshold. Includes admissions, nondegenerate admissions, exceedances, simultaneous lower bound and decision. |
| `real_screen.csv` | One fitted regressor, screen, rule and budget. The recovered count uses the full audit with the same rule as the reference. |
| `uniform_budget.csv` | One no-screening allocation per synthetic or regression setting, query budget and accounting basis. `pilot_spend` matches the pilot and its confirmations to the rectangle. The reference is planted structure in simulations and the finite full audit in regression. |
| `rare_prevalence.csv` | One planted pair per rare-design seed and correlation, with its discovery threshold and population probability of a material mixed difference. |
| `independent_reference.csv` | Each of 12 regression fits and four strategies compared with a fresh full reference of 1,024 proposals per pair under the same gate. The original and broader pilots and uniform allocation use identical query counts at the nominal 20% budget. The allocation columns give discovery spend, finalist count, minimum confirmation depth and the number receiving one extra draw. Each strategy reports overlap with the fresh reference and decisions outside it. |
| `bike_blocks.csv` | One fitted Bike regressor and contrast under the distance and calendar rules. The two contrasts share row draws within each fit. |
| `digits.csv` | One digit classifier and rule, with ten-class accuracy, median admission and number of certified candidates for the digit-eight score. |
| `digits_edges.csv` | One classifier, rule and sampled pair. Pixel indices are zero-based in row-major order on the 8 by 8 image. |
| `boundary.csv` | Paired batch counts for 16 gate-by-rate cells and 12 audit policies, with 32 independent batches of 128 trials per cell. Each policy shares the same trial IDs within a batch. |
| `dimension_power.csv` | Exact uniform-allocation power at the same 22,216 proposals for 15, 30, 60 and 120 features. |
| `ranking_sensitivity.csv` | Per-seed synthetic comparisons of shortlist depth, signed and absolute covariance, and a structural screen that reuses corners. Counts include ranking cost and actual confirmations. |
| `module_sensitivity.csv` | False co-assigned pairs and largest module in the attribution-only network. |
| `bike_sensitivity.csv` | Two chronological windows, three block choices and two thresholds on paired proposals. The native threshold is 15 rentals per hour. |
| `digits_scale.csv` | Matched probability and log-odds comparisons for eight versus all other digits and for eight versus zero, using the same draws and pairs. Thresholds are 0.10 discovery standard deviations on the respective scales. |
| `usable_variation.csv` | Gated decisions under both denominators and number of unresolved pairs when conditioning on an actual change in both coordinates. |

The following files contain the allocation and module analyses.

| File in `results/` | Unit of observation |
|---|---|
| `pilot_tradeoffs.csv` | One equal-cost strategy for the ungated 5% bridge. Counts and fractions give selection, detection given selection, end-to-end power, recall across five true edges and exact partition recovery. |
| `pilot_differences.csv` | One paired deeper-minus-broader difference per endpoint. Estimates and 95% Monte Carlo limits are fractions, computed across 32 independent batches. |
| `competitor_sensitivity.csv` | Exact bridge selection and detection probabilities for each pilot at three prevalences of the 430 competing pairs. |
| `boundary_familywise.csv` | A count of graphs with any false certification and an upper bound for each of 112 primary cell-policy combinations. Bounds are simultaneous across these combinations. |
| `module_bounds.csv` | One full gated regression fit, with above-cutoff, below-cutoff and unresolved pair counts and lower and upper limits on the number of components. Coverage is simultaneous within a fit. |

The supplemental archive includes the manuscript source so that table regeneration works directly after extraction. The upload-ready manuscript source archive also includes the LaTeX formatting files required to typeset the paper.

## Individual commands

`run.py` performs the simulations and the four regression studies. `extensions.py` runs the Bike calendar-block and neural classifier studies. Each accepts `--out` and `--cache`. For these individual commands, use `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=2`, as in the replay launcher. `verify.py --results DIRECTORY` checks all 23 result files, independently checks fitted-model decisions from binomial tails, and checks the matched regression spend and agreement across both reference analyses. `summarize.py --results DIRECTORY` rewrites the marked table bodies and regenerates the plot in the project root. Add `--tables-only` to update just the seven tables. Run `boundary.py --out DIRECTORY` for the cutoff experiment. Run `variation.py --results DIRECTORY` after both edge studies to recalculate the conditional denominator. Run `audit_sensitivity.py --results DIRECTORY` after the boundary and regression studies to regenerate the five allocation and module summaries. Each script also accepts its default generated-results directory.

The synthetic checks compare analytic contrasts with direct model queries. `verify_rare.py` also reconstructs the rare generator’s thresholds and directly evaluates its four model corners across binary states, using a second integration formula for correlated context features. The regression checks verify TreeSHAP attribution efficiency and the interaction matrix row sums. The coalition screen adapts the local statistic from Appendix C of iShap to rank pairs across anchors. The audit counts do not measure interactions in the outcome-generating process.
