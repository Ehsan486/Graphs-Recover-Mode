"""Check a full replay against the archived scientific results, excluding timings."""

import argparse
from pathlib import Path
from itertools import product

import pandas as pd
import numpy as np
from scipy.stats import beta, binom
import networkx as nx
if __package__:
    from .verify_rare import check_rare_probabilities
else:
    from verify_rare import check_rare_probabilities


HERE = Path(__file__).resolve().parent
TIMING = {"phi_seconds", "interaction_seconds", "audit_seconds", "pilot_seconds"}
FILES = ("synthetic", "synthetic_screen", "real", "real_edges", "real_screen",
         "bike_blocks", "digits", "digits_edges", "rare_prevalence", "uniform_budget", "independent_reference",
         "boundary", "ranking_sensitivity", "module_sensitivity", "bike_sensitivity", "digits_scale", "usable_variation",
         "dimension_power", "pilot_tradeoffs", "pilot_differences", "competitor_sensitivity", "module_bounds",
         "boundary_familywise")


def check_boundary(results):
    """Verify the simulated estimand by direct corners and the count law by exact binomial inversion."""
    b = pd.read_csv(results / "boundary.csv")
    if len(b) != 16 * 32 * 12 or not (b.trials == 128).all():
        raise ValueError("Incomplete boundary experiment")
    fractions = b[["gate", "admission", "ungated_rate", "bridge_rate"]].drop_duplicates()
    for cell in fractions.itertuples():
        r = 4 * cell.ungated_rate
        mass = hits = 0.
        for h, a, aa, c, cc in product((0, 1), repeat=5):
            gate = cell.admission
            if cell.gate == "context_half":
                gate = 1. if h else (.5-r)/(1-r)
            weight = (r if h else 1-r) * gate / 16
            # Include unrelated main effects; evaluate the four corners explicitly.
            def f(x, y):
                return (2*x-1) + (2*y-1) + h * (2*x-1) * (2*y-1)
            contrast = f(a,c) - f(aa,c) - f(a,cc) + f(aa,cc)
            mass += weight
            hits += weight * (abs(contrast) > 1.)
        np.testing.assert_allclose([mass, hits/mass], [cell.admission, cell.bridge_rate], atol=1e-13)
    if (b.detected > b.selected).any() or (b.false_graphs > b.trials).any():
        raise ValueError("Impossible event counts")
    pilots = b[b.method == "pilot"]
    np.testing.assert_array_equal(pilots.rectangles, 435*24 + pilots.candidates*pilots.depth)
    for method, cell in b[b.method.isin(["uniform", "full"])].groupby(["method","gate","ungated_rate"]):
        a = cell.iloc[0]
        def direct_power(depth):
            n = np.arange(depth + 1)
            # Find the critical counts directly by testing all counts under the null.
            k = np.arange(depth + 2)[:, None]
            critical = np.argmax(binom.sf(k-1, n, .02) < .05/435, axis=0)
            return binom.pmf(n, depth, a.admission) @ binom.sf(critical-1, n, a.bridge_rate)
        exact = direct_power(512) if method[0] == "full" else (404*direct_power(51) + 31*direct_power(52))/435
        np.testing.assert_allclose(cell.expected_if_tested, exact, atol=1e-13)
        trials = cell.trials.sum()
        # Broad simultaneous smoke check; finite draws need not equal analytic power.
        if abs(cell.detected.sum() - trials*exact) > 6*np.sqrt(trials*exact*(1-exact)) + 2:
            raise ValueError(f"Simulated bridge frequency disagrees with the analytic law in {method}")
    rankings = pd.read_csv(results / "ranking_sensitivity.csv")
    old = pd.read_csv(results / "synthetic_screen.csv").query("fraction == .1 and screen == 'query_pilot'")
    replay = rankings.query("method == 'pilot_23'").merge(old, on=["design","seed","rho"], validate="one_to_one")
    sizes = np.where(replay.design == "pairwise", 15, 25)
    np.testing.assert_allclose(replay.matched/sizes, replay.audited_recall)
    calls = rankings.ranking_calls + 4*(rankings.selected*rankings.min_depth + rankings.extra_draws)
    np.testing.assert_array_equal(calls, rankings.total_calls)


def check_decisions(results):
    """Recompute certifications using binomial tails, independently of the beta bounds."""
    real = pd.read_csv(results / "real.csv").query("multiplier == .1")
    edges = pd.read_csv(results / "real_edges.csv").merge(
        real[["dataset", "seed", "policy", "pairs"]], on=["dataset", "seed", "policy"],
        how="left", validate="many_to_one").rename(columns={"pairs": "family_size"})
    for frame in (edges, pd.read_csv(results / "digits_edges.csv"), pd.read_csv(results / "bike_blocks.csv")):
        if frame.family_size.isna().any():
            raise ValueError("Missing comparison family for an audited pair")
        null_tail = binom.sf(frame.hits - 1, frame.admitted, .02)
        np.testing.assert_array_equal(null_tail < .05 / frame.family_size, frame.certified)

    allocations = pd.read_csv(results / "uniform_budget.csv")
    np.testing.assert_array_equal(allocations.min_draws * allocations.pairs + allocations.extra_pairs,
                                  allocations.budget_rectangles)
    np.testing.assert_array_equal(allocations.matched + allocations.outside_reference, allocations.certified)
    regression = allocations.query("study == 'regression' and budget_basis == 'pilot_spend'")
    screens = pd.read_csv(results / "real_screen.csv").query("screen == 'query_pilot'")
    together = regression.merge(screens, on=["dataset", "policy", "seed", "fraction"],
                                how="outer", validate="one_to_one", indicator=True)
    if not together["_merge"].eq("both").all():
        raise ValueError("The two strategies cover different regression settings")
    together = together.merge(real[["dataset", "policy", "seed", "draws"]],
                              on=["dataset", "policy", "seed"], validate="many_to_one")
    actual_spend = together.pilot_draws * together.pairs + together.n_screened * together.draws
    np.testing.assert_array_equal(together.budget_rectangles, actual_spend)

    fresh = pd.read_csv(results / "independent_reference.csv")
    np.testing.assert_array_equal(fresh.matched + fresh.outside_reference, fresh.certified)
    spend = fresh.pivot(index=["dataset", "seed"], columns="method", values="method_rectangles")
    np.testing.assert_array_equal(spend.pilot, spend.uniform)
    np.testing.assert_array_equal(spend.pilot, spend.pilot_broad)
    np.testing.assert_array_equal(fresh.method_rectangles,
                                  fresh.screening_rectangles + fresh.finalists * fresh.min_depth + fresh.extra_draws)
    finalists = fresh.pivot(index=["dataset", "seed"], columns="method", values="finalists")
    np.testing.assert_array_equal(finalists.pilot_broad, 2 * finalists.pilot)
    original = together.query("policy == 'gated' and fraction == .2").set_index(["dataset", "seed"]).sort_index()
    positive = fresh.pivot(index=["dataset", "seed"], columns="method", values="certified").sort_index()
    np.testing.assert_array_equal(positive[["pilot", "uniform", "full"]], original[["recovered", "certified", "reference"]])


def check_component_intervals(results):
    bounds = pd.read_csv(results / "module_bounds.csv").set_index(["dataset", "seed"])
    edges = pd.read_csv(results / "real_edges.csv").query("policy == 'gated'")
    for key, pairs in edges.groupby(["dataset", "seed"]):
        total = len(pairs)
        hits, n = pairs.hits, pairs.admitted
        tail = .025 / total
        lo = np.where(hits == 0, 0., beta.ppf(tail, hits, n-hits+1))
        hi = np.where(hits == n, 1., beta.isf(tail, hits+1, n-hits))
        definite, possible = lo > .02, hi >= .02
        assert np.all(~definite | possible)
        counts = []
        for mask in (possible, definite):
            graph = nx.from_pandas_edgelist(pairs[mask], source="left", target="right")
            graph.add_nodes_from(set(pairs.left) | set(pairs.right))
            counts.append(nx.number_connected_components(graph))
        row = bounds.loc[key]
        np.testing.assert_array_equal([definite.sum(), (~possible).sum(), (possible & ~definite).sum(), *counts],
                                      row[["above", "below", "unresolved", "components_lower", "components_upper"]])


def check_support_example():
    """Evaluate both marginal-game Shapley coordinates on every diagonal input."""
    levels = np.arange(1, 5)
    additive = levels[:, None] + levels[None, :]
    interaction = np.outer([1, -1, 0, 0], [0, 0, 1, -1])

    def diagonal_credits(values):
        base = values.mean()
        first = values.mean(axis=1)
        second = values.mean(axis=0)
        full = values.diagonal()
        return np.column_stack((first - base + full - second, second - base + full - first)) / 2

    np.testing.assert_array_equal(diagonal_credits(additive), diagonal_credits(additive + interaction))
    contrast = interaction[0, 2] - interaction[1, 2] - interaction[0, 3] + interaction[1, 3]
    if contrast != 4:
        raise AssertionError("Expected mixed difference of four for unit coefficient")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "generated")
    args = parser.parse_args()
    check_support_example()
    check_decisions(args.results)
    check_rare_probabilities(args.results)
    check_boundary(args.results)
    check_component_intervals(args.results)
    for name in FILES:
        filename = name + ".csv"
        expected = pd.read_csv(HERE / "results" / filename, float_precision="round_trip")
        actual = pd.read_csv(args.results / filename, float_precision="round_trip")
        if list(actual.columns) != list(expected.columns):
            raise ValueError(f"{filename}: column mismatch")
        fields = [col for col in expected if name != "real" or col not in TIMING]
        pd.testing.assert_frame_equal(actual[fields], expected[fields], check_exact=True, obj=filename)
        print(f"{filename}: {len(actual):,} rows match")


if __name__ == "__main__":
    main()
