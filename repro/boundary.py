"""Paired Monte Carlo study of fixed-budget audits near the 2% prevalence cutoff."""

import argparse
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

PAIRS = list(combinations(range(30), 2))
M = len(PAIRS)
BACKBONE = [(0, 1), (1, 2), (3, 4), (4, 5)]
BRIDGE = PAIRS.index((2, 3))
P0 = .02
BUDGET = 22216
PILOT = 24
DEPTHS = (32, 64, 128, 256, 512)
BATCHES = 32
TRIALS = 128
SEED = 739201
GATES = (("all", 1.), ("half", .5), ("tenth", .1), ("context_half", .5))
RATES = (.015, .02, .03, .05)


@lru_cache(None)
def critical_hits(family):
    n = np.arange(513)
    critical = binom.isf(.05 / family, n, P0).astype(int) + 1
    assert (binom.sf(critical - 1, n, P0) < .05 / family).all()
    assert (binom.sf(critical - 2, n, P0) >= .05 / family).all()
    return critical


@lru_cache(None)
def detection_probability(depth, admission, rate, family):
    n = np.arange(depth + 1)
    return float(binom.pmf(n, depth, admission) @ binom.sf(critical_hits(family)[n] - 1, n, rate))


def component_recovery(decisions, bridge_qualifies):
    """Check exact equality including all isolated vertices and all spurious mergers."""
    groups = np.arange(30)
    groups[:3] = 0
    groups[3:6] = 0 if bridge_qualifies else 3
    within = np.array([groups[i] == groups[j] for i, j in PAIRS])
    good = ~decisions[:, ~within].any(axis=1)
    # Only the first six vertices have any true neighbors.
    adjacency = np.tile(np.eye(6, dtype=bool), (len(decisions), 1, 1))
    for i, j in combinations(range(6), 2):
        adjacency[:, i, j] = adjacency[:, j, i] = decisions[:, PAIRS.index((i, j))]
    for k in range(6):
        adjacency |= adjacency[:, :, k, None] & adjacency[:, None, k, :]
    target = groups[:6, None] == groups[None, :6]
    return good & (adjacency == target).all(axis=(1, 2))


def gate_rates(ungated_rate, gate):
    rates = np.full(M, P0)
    rates[[PAIRS.index(e) for e in BACKBONE]] = .25
    rates[BRIDGE] = 2 * ungated_rate if gate == "context_half" else ungated_rate
    return rates


def experiment_batch(batch, cell, ungated_rate, gate, q):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, cell, batch]))
    rates = gate_rates(ungated_rate, gate)
    true = rates > P0
    dims = (TRIALS, M)

    def increment(count):
        admitted = rng.binomial(count, q, size=dims)
        return admitted, rng.binomial(admitted, rates)

    pn, ph = increment(PILOT)
    scores = ph / (pn + 5)
    rank = np.lexsort((rng.random(dims), -scores), axis=1).argsort(axis=1)
    extra = rng.random(dims).argsort(axis=1) < (BUDGET % M)
    prefix = {}
    n = np.zeros(dims, dtype=int)
    hits = np.zeros_like(n)
    previous = 0
    uniform_depth = BUDGET // M
    for depth in sorted(set(DEPTHS) | {uniform_depth, uniform_depth + 1}):
        dn, dh = increment(depth - previous)
        n, hits = n + dn, hits + dh
        prefix[depth] = (n, hits)
        previous = depth

    rows = []
    def record(method, depth, count, eligible, n, hits, family, eligible_bridge, expected_if_tested):
        cert = eligible & (hits >= critical_hits(family)[n])
        rows.append(dict(gate=gate, admission=q, ungated_rate=ungated_rate, bridge_rate=rates[BRIDGE],
                         batch=batch, trials=TRIALS, method=method, depth=depth, candidates=count,
                         family=family, rectangles=(M * 512 if method == "full" else BUDGET),
                         selected=int(eligible_bridge.sum()), detected=int(cert[:, BRIDGE].sum()),
                         true_edges=int(true.sum()), true_certified=int(cert[:, true].sum()),
                         false_graphs=int(cert[:, ~true].any(axis=1).sum()),
                         exact_partitions=int(component_recovery(cert, bool(true[BRIDGE])).sum()),
                         expected_if_tested=expected_if_tested))

    always = np.ones(TRIALS, dtype=bool)
    first, second = prefix[uniform_depth], prefix[uniform_depth + 1]
    nu = np.where(extra, second[0], first[0])
    hu = np.where(extra, second[1], first[1])
    weight = (BUDGET % M) / M
    power = ((1 - weight) * detection_probability(uniform_depth, q, rates[BRIDGE], M)
             + weight * detection_probability(uniform_depth + 1, q, rates[BRIDGE], M))
    record("uniform", uniform_depth, M, True, nu, hu, M, always, power)
    for depth in DEPTHS:
        count, remainder = divmod(BUDGET - PILOT * M, depth)
        assert remainder == 0 and count <= M
        selected = rank < count
        for family in (M, count):
            power = detection_probability(depth, q, rates[BRIDGE], family)
            record("pilot", depth, count, selected, *prefix[depth], family, selected[:, BRIDGE], power)
    record("full", 512, M, True, *prefix[512], M, always,
           detection_probability(512, q, rates[BRIDGE], M))
    return rows


def dimension_sensitivity():
    """Exact per-edge detection for uniform allocation at fixed total query cost."""
    rows = []
    for d in (15, 30, 60, 120):
        family = d*(d-1)//2
        depth, extra = divmod(BUDGET, family)
        weight = extra / family
        for admission in (1., .5):
            for rate in (.03, .05):
                probability = ((1-weight)*detection_probability(depth, admission, rate, family)
                    + weight*detection_probability(depth+1, admission, rate, family))
                rows.append(dict(features=d, family=family, min_depth=depth, extra_pairs=extra,
                    rectangles=BUDGET, admission=admission, rate=rate, exact_power=probability))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "generated")
    args = parser.parse_args()
    rows = []
    for g, (gate, q) in enumerate(GATES):
        for r, rate in enumerate(RATES):
            for batch in range(BATCHES):
                rows.extend(experiment_batch(batch, 4 * g + r, rate, gate, q))
        print(f"Completed {gate} gate", flush=True)
    args.out.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rows).to_csv(args.out / "boundary.csv", index=False)
    dimension_sensitivity().to_csv(args.out / "dimension_power.csv", index=False)


if __name__ == "__main__":
    main()
