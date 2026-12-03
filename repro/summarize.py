"""Generate the manuscript's tables and figure from the archived run outputs."""

import argparse
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.stats import t


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "repro" / "results"
ORDER = ["input", "cosine", "covariance", "shap_interaction", "query_pilot", "coalition", "random"]
NAMES = ["Input correlation", "Magnitude cosine", "SHAP covariance", "SHAP interactions", "Query pilot", "Coalition screen", "Random"]


def mean_ci(values):
    return values.mean(), values.std(ddof=1) * t.ppf(.975, len(values)-1) / np.sqrt(len(values))


def write_rows(name, rows):
    manuscript = ROOT / "Manuscript.tex"
    original = manuscript.read_text(encoding="utf-8")
    block = "\n".join(" & ".join(row) + r" \\" for row in rows)
    pattern = rf"(% BEGIN {name}\n).*?(% END {name})"
    revised, count = re.subn(pattern, lambda m: m[1] + block + "\n" + m[2], original, flags=re.DOTALL)
    if count != 1:
        raise ValueError(f"Expected one marked table for {name}")
    if revised != original:
        manuscript.write_text(revised, encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--tables-only", action="store_true", help="Refresh LaTeX tables without drawing the figure")
    args = parser.parse_args()
    results = args.results
    synthetic = pd.read_csv(results / "synthetic.csv")
    screen = pd.read_csv(results / "synthetic_screen.csv")
    real = pd.read_csv(results / "real.csv")
    real_screen = pd.read_csv(results / "real_screen.csv")
    design_names = {"additive": "Additive", "pairwise": "Pairwise", "third_order": "Third order", "rare": "Rare third order"}

    rows = []
    for design, display in design_names.items():
        for rho in (0., .5, .9):
            sub = synthetic[(synthetic.design == design) & (synthetic.rho == rho)]
            rows.append([display if rho == 0 else "", f"{rho:.1f}", str(int(sub.n_true.iloc[0])),
                         f"{sub.n_verified.mean():.2f}", f"{sub.full_ari.mean():.2f}", f"{sub.moi_ari.mean()+0.:.2f}".replace("-0.00", "0.00"),
                         f"{sub.moi_pair_f1.mean():.2f}"])
    write_rows("synthetic", rows)

    rows = []
    for method, label in zip(ORDER, NAMES):
        row = [label]
        for design in ("pairwise", "third_order"):
            for rho in (0., .9):
                data = screen[(screen.screen == method) & (screen.design == design)
                              & (screen.rho == rho) & (screen.fraction == .1)]
                mean, ci = mean_ci(data.audited_recall)
                row.append(f"{mean:.2f}" if ci == 0 else rf"${mean:.2f}\pm{ci:.2f}$")
        rows.append(row)
    write_rows("screen", rows)

    boundary = pd.read_csv(results / "boundary.csv").query("family == 435")
    cells = boundary.groupby(["gate", "ungated_rate", "method", "depth"])[["detected", "trials"]].sum()
    display = [("all", rate, "All") for rate in (.015, .02, .03, .05)]
    display += [(gate, rate, label) for gate, label in (("half", "Half"), ("context_half", "Enriched"))
                for rate in (.015, .05)]
    display.append(("tenth", .05, "Tenth"))
    rows = []
    for gate, rate, label in display:
        after = 2 * rate if gate == "context_half" else rate
        row = [label, f"{100*rate:.1f}", f"{100*after:.1f}"]
        for method, depth in (("uniform", 51), ("pilot", 256), ("pilot", 512), ("full", 512)):
            cell = cells.loc[gate, rate, method, depth]
            row.append(f"{100*cell.detected/cell.trials:.2f}")
        rows.append(row)
    write_rows("boundary", rows)

    tradeoffs = pd.read_csv(results / "pilot_tradeoffs.csv").set_index(["method", "depth"])
    rows = []
    for method, depth, label in (("pilot", 512, r"$23\times512$"), ("pilot", 256, r"$46\times256$"),
                                 ("uniform", 51, "Uniform")):
        record = tradeoffs.loc[method, depth]
        fields = ("selected_fraction", "detected_if_selected", "bridge_power", "edge_recall", "partition_recovery")
        rows.append([label] + [f"{100*record[field]:.2f}" for field in fields])
    write_rows("pilotoutcomes", rows)

    rows = []
    for dataset in ("Concrete", "Airfoil", "Appliances", "Bike"):
        for seed in (11, 22, 33):
            res = real[(real.dataset == dataset) & (real.seed == seed) & (real.multiplier == .1)].set_index("policy")
            gate = res.loc["gated"]
            scores = real_screen[(real_screen.dataset == dataset) & (real_screen.seed == seed)
                                 & (real_screen.policy == "gated") & (real_screen.fraction == .2)].set_index("screen")
            rows.append([dataset if seed == 11 else "", str(seed), f"{gate.r2:.2f}", str(int(gate.pairs)),
                         f"{gate.coverage_median:.2f}", str(int(gate.low_support)),
                         f"{res.loc['ungated','certified']}/{int(gate.certified)}",
                         str(int(scores.loc['covariance','recovered'])), str(int(scores.loc['shap_interaction','recovered'])),
                         str(int(scores.loc['query_pilot','recovered'])), str(int(scores.loc['coalition','recovered']))])
    write_rows("real", rows)

    allocations = pd.read_csv(results / "uniform_budget.csv")
    gated = allocations.query("study == 'regression' and policy == 'gated' and fraction == .2 and budget_basis == 'pilot_spend'")
    pilot = real_screen.query("policy == 'gated' and fraction == .2 and screen == 'query_pilot'")
    comparison = gated.merge(pilot, on=["dataset", "seed"], validate="one_to_one")
    rows = []
    for dataset in ("Concrete", "Airfoil", "Appliances", "Bike"):
        fits = comparison[comparison.dataset == dataset].sort_values("seed")
        if fits.seed.tolist() != [11, 22, 33]:
            raise ValueError(f"Missing or duplicate fits for {dataset}")
        counts = (fits.reference, fits.recovered, fits.recovered * 0, fits.matched, fits.outside_reference)
        rows.append([dataset] + [", ".join(map(str, column)) for column in counts])
    write_rows("uniform", rows)
    fresh = pd.read_csv(results / "independent_reference.csv")
    rows = []
    for dataset in ("Concrete", "Airfoil", "Appliances", "Bike"):
        fits = fresh[fresh.dataset == dataset].set_index(["method", "seed"]).sort_index()
        pilot = fits.loc["pilot"].loc[[11, 22, 33]]
        uniform = fits.loc["uniform"].loc[[11, 22, 33]]
        counts = (uniform.reference, pilot.matched, pilot.outside_reference, uniform.matched, uniform.outside_reference)
        rows.append([dataset] + [", ".join(map(str, column)) for column in counts])
    write_rows("independent", rows)
    broad_rows, module_rows = [], []
    module = pd.read_csv(results / "module_bounds.csv")
    for dataset in ("Concrete", "Airfoil", "Appliances", "Bike"):
        broad = fresh.query("dataset == @dataset and method == 'pilot_broad'").set_index("seed").loc[[11, 22, 33]]
        bounds = module.query("dataset == @dataset").set_index("seed").loc[[11, 22, 33]]
        if (broad[["finalists", "min_depth", "method_rectangles"]].nunique() != 1).any() or broad.extra_draws.any():
            raise ValueError("The broad-pilot panel expects a common allocation within each dataset")
        broad_rows.append([dataset, str(broad.finalists.iloc[0]), str(broad.min_depth.iloc[0]),
                           ", ".join(map(str, broad.matched)), ", ".join(map(str, broad.outside_reference)),
                           f"{broad.method_rectangles.iloc[0]:,}"])
        module_rows.append([dataset, str(bounds.pairs.iloc[0])] + [", ".join(map(str, bounds[col]))
                           for col in ("unresolved", "components_lower", "components_upper")])
    write_rows("broad", broad_rows)
    write_rows("modulebounds", module_rows)
    if args.tables_only:
        return

    import matplotlib.pyplot as plt
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    colors = ["#805b22", "#867299", "#116784", "#212529", "#c3442d", "#377847", "#7b848a"]
    markers = ["x", "v", "o", "s", "D", "^", "+"]
    fig, axes = plt.subplots(2, 2, figsize=(119 / 25.4, 4.1), sharex=True, sharey=True, layout="constrained")
    for row, design in enumerate(("pairwise", "third_order")):
        for col, rho in enumerate((0., .9)):
            ax = axes[row, col]
            panel = "abcd"[2 * row + col]
            ax.set_title(panel, loc="left", fontsize=9, fontweight="bold")
            ax.tick_params(labelsize=8)
            for method, label, color, marker in zip(ORDER, NAMES, colors, markers):
                data = screen[(screen.design == design) & (screen.rho == rho) & (screen.screen == method)]
                by_budget = data.groupby("fraction").audited_recall.mean()
                ax.plot(by_budget.index*100, by_budget, marker=marker, color=color, label=label, linewidth=1.3, markersize=4)
            ax.set_ylim(-.035, 1.06)
            ax.set_yticks([0, .25, .5, .75, 1])
            ax.set_xticks([5, 10, 20, 50])
            ax.grid(color="#dce1e3", linewidth=.6)
            ax.spines[["top", "right"]].set_visible(False)
    fig.supxlabel("Budget (% of full rectangle audit)", fontsize=9)
    fig.supylabel("Fraction of structural edges recovered", fontsize=9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3, fontsize=8,
               columnspacing=0.9, handlelength=1.7, frameon=False)
    fig.savefig(ROOT / "Fig1.pdf",
                metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(ROOT / "Fig1.eps", format="eps")
    plt.close(fig)

    print(real[real.multiplier == .1][["dataset", "seed", "policy", "rows", "features", "pairs", "r2", "certified",
                                       "coverage_median", "low_support"]].round(3).to_string(index=False))
    print(real.groupby(["dataset", "policy", "multiplier"]).certified.agg(["min", "max"]).to_string())


if __name__ == "__main__":
    main()
