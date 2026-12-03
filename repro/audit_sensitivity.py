"""Summarize the two-stage pilot and bound component counts in the full regression audits."""

import argparse
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy.special import roots_legendre
from scipy.stats import beta, binom, t

from boundary import BACKBONE, M, P0, PILOT, detection_probability


def pilot_outcomes(primary, results):
    focal = primary.query("gate == 'all' and ungated_rate == .05 and (method == 'uniform' or (method == 'pilot' and depth in [256,512]))").copy()
    focal["edge_trials"] = focal.trials * focal.true_edges
    totals = focal.groupby(["method", "candidates", "depth", "rectangles"])[
        ["trials", "edge_trials", "selected", "detected", "true_certified", "exact_partitions"]].sum()
    totals["selected_fraction"] = totals.selected / totals.trials
    totals["detected_if_selected"] = totals.detected / totals.selected
    totals["bridge_power"] = totals.detected / totals.trials
    totals["edge_recall"] = totals.true_certified / totals.edge_trials
    totals["partition_recovery"] = totals.exact_partitions / totals.trials
    totals.to_csv(results / "pilot_tradeoffs.csv")

    pilots = focal.loc[focal.method == "pilot"]
    differences = []
    for outcome, denominator in (("detected", "trials"), ("true_certified", "edge_trials"), ("exact_partitions", "trials")):
        batch = pilots.assign(rate=pilots[outcome] / pilots[denominator]).pivot(
            index="batch", columns="depth", values="rate")
        diff = batch[512] - batch[256]
        margin = t.ppf(.975, len(diff)-1) * diff.sem()
        differences.append(dict(outcome=outcome, batches=len(diff), deep_minus_broad=diff.mean(),
                                low=diff.mean()-margin, high=diff.mean()+margin))
    pd.DataFrame(differences).to_csv(results / "pilot_differences.csv", index=False)


def competitor_sensitivity():
    # Given the bridge's discovery count and its uniform tie rank, the other
    # pairs independently precede it. Integration has polynomial degree M-1.
    nodes, weights = roots_legendre((M + 1) // 2)
    ranks, weights = (1 + nodes) / 2, weights / 2
    strong = len(BACKBONE)
    background = M - strong - 1
    rows = []
    for rate in (.005, .01, P0):
        for size, depth in ((23, 512), (46, 256)):
            selected = 0.
            for hits in range(PILOT + 1):
                def precedes(p):
                    return binom.sf(hits, PILOT, p) + ranks * binom.pmf(hits, PILOT, p)
                a, b = precedes(.25), precedes(rate)
                enters = sum(binom.pmf(j, strong, a) * binom.cdf(size-1-j, background, b)
                             for j in range(strong+1))
                selected += binom.pmf(hits, PILOT, .05) * (weights @ enters)
            confirmation = detection_probability(depth, 1., .05, M)
            rows.append(dict(background_rate=rate, candidates=size, depth=depth,
                             selection_probability=selected, conditional_power=confirmation,
                             bridge_power=selected*confirmation))
    return pd.DataFrame(rows)


def module_bounds(results):
    fits = pd.read_csv(results / "real.csv").query("policy == 'gated' and multiplier == .1")
    edges = pd.read_csv(results / "real_edges.csv").query("policy == 'gated'").merge(
        fits[["dataset", "seed", "pairs", "features"]], on=["dataset", "seed"], validate="many_to_one")
    rows = []
    for (dataset, seed), group in edges.groupby(["dataset", "seed"]):
        family = int(group.pairs.iloc[0])
        vertices = set(group.left) | set(group.right)
        if len(group) != family or len(vertices) != group.features.iloc[0] or group.duplicated(["left", "right"]).any():
            raise ValueError(f"Incomplete pair family for {dataset}, seed {seed}")
        tail = .025 / family
        above = binom.sf(group.hits - 1, group.admitted, P0) < tail
        below = binom.cdf(group.hits, group.admitted, P0) < tail
        graph = nx.Graph()
        graph.add_nodes_from(vertices)
        graph.add_edges_from(zip(group.loc[above, "left"], group.loc[above, "right"]))
        upper = nx.number_connected_components(graph)
        unresolved = ~(above | below)
        graph.add_edges_from(zip(group.loc[unresolved, "left"], group.loc[unresolved, "right"]))
        rows.append(dict(dataset=dataset, seed=seed, pairs=family, tail_alpha=tail, above=above.sum(),
                         below=below.sum(), unresolved=unresolved.sum(),
                         components_lower=nx.number_connected_components(graph), components_upper=upper))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "generated")
    results = parser.parse_args().results
    primary = pd.read_csv(results / "boundary.csv").query("family == @M")
    pilot_outcomes(primary, results)
    competitor_sensitivity().to_csv(results / "competitor_sensitivity.csv", index=False)
    module_bounds(results).to_csv(results / "module_bounds.csv", index=False)
    risks = primary.groupby(["gate", "ungated_rate", "method", "depth"])[["false_graphs", "trials"]].sum()
    k, n = risks.false_graphs, risks.trials
    risks["simultaneous_upper"] = np.where(k == n, 1., beta.ppf(1-.05/len(risks), k+1, n-k))
    risks.to_csv(results / "boundary_familywise.csv")


if __name__ == "__main__":
    main()
