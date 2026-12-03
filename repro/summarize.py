"""Generate the manuscript's tables and figure from the archived run outputs."""

import argparse
from pathlib import Path
import re

import matplotlib.pyplot as plt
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
    results = parser.parse_args().results
    synthetic = pd.read_csv(results / "synthetic.csv")
    screen = pd.read_csv(results / "synthetic_screen.csv")
    real = pd.read_csv(results / "real.csv")
    real_screen = pd.read_csv(results / "real_screen.csv")
    plt.rcParams["pdf.fonttype"] = 42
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

    colors = ["#805b22", "#867299", "#116784", "#212529", "#c3442d", "#377847", "#7b848a"]
    markers = ["x", "v", "o", "s", "D", "^", "+"]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4), sharex=True, sharey=True, layout="constrained")
    for row, design in enumerate(("pairwise", "third_order")):
        for col, rho in enumerate((0., .9)):
            ax = axes[row, col]
            ax.set_title(f"{design_names[design]}, correlation {rho:g}", fontsize=10)
            for method, label, color, marker in zip(ORDER, NAMES, colors, markers):
                data = screen[(screen.design == design) & (screen.rho == rho) & (screen.screen == method)]
                by_budget = data.groupby("fraction").audited_recall.mean()
                ax.plot(by_budget.index*100, by_budget, marker=marker, color=color, label=label, linewidth=1.3, markersize=4)
            ax.set_ylim(-.035, 1.06)
            ax.set_yticks([0, .25, .5, .75, 1])
            ax.set_xticks([5, 10, 20, 50])
            ax.grid(color="#dce1e3", linewidth=.6)
            ax.spines[["top", "right"]].set_visible(False)
    fig.supxlabel("Budget (% of full rectangle audit)", fontsize=10)
    fig.supylabel("Fraction of structural edges recovered", fontsize=10)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3, fontsize=8, frameon=False)
    fig.savefig(ROOT / "recall-budget.pdf", bbox_inches="tight",
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)

    print(real[real.multiplier == .1][["dataset", "seed", "policy", "rows", "features", "pairs", "r2", "certified",
                                       "coverage_median", "low_support"]].round(3).to_string(index=False))
    print(real.groupby(["dataset", "policy", "multiplier"]).certified.agg(["min", "max"]).to_string())


if __name__ == "__main__":
    main()
