"""Run the grouped calendar experiment and the 64-feature neural classifier audit."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

from run import P_MIN, audit_model, certify, fit_booster, load_data, lower_bound, split


HERE = Path(__file__).resolve().parent
SEEDS = (11, 22, 33)
DRAWS = 1024


def summarize_pairs(delta, eligible, changing, threshold, family_size):
    hits, admitted, certified = certify(delta, eligible, threshold, family_size)
    return pd.DataFrame({
        "draws": DRAWS,
        "admitted": admitted,
        "admitted_changing": (eligible & changing).sum(axis=1),
        "hits": hits,
        "threshold": threshold,
        "lower": lower_bound(hits, admitted, family_size),
        "certified": certified,
        "family_size": family_size,
        "prevalence_threshold": P_MIN,
    })


def calendar_experiment(cache):
    frame, y, groups, _ = load_data("Bike", cache)
    x = frame.to_numpy(dtype=float)
    hour, workingday = frame.columns.get_indexer(["hr", "workingday"])
    calendar = frame.columns.get_indexer(["yr", "mnth", "weekday", "holiday", "workingday"])
    rule = frame.columns.get_indexer(["weekday", "holiday", "workingday"])
    pairs = [(hour, workingday), (hour, calendar)]
    rows = []
    for seed in SEEDS:
        train, discovery, audit = split(len(x), groups, seed)
        model = fit_booster(x[train], y[train], seed)
        threshold = .1 * float(model.predict(x[discovery]).std(ddof=1))
        delta, near, changing, consistent, gate = audit_model(
            model.predict, x[train], x[discovery], x[audit], pairs,
            np.random.default_rng(41000 + seed), DRAWS, rule)
        if not consistent[1].all() or (consistent[0] & changing[0]).any():
            raise AssertionError("Calendar rule or group construction failed")
        # The 55 original coordinate pairs plus one additional group contrast.
        result = summarize_pairs(delta, near & consistent, changing, threshold, 56)
        rows.append(result.assign(seed=seed, gate=gate, contrast=["hour_workingday", "hour_calendar"]))
    return pd.concat(rows, ignore_index=True)


def classifier_experiment():
    x, y = load_digits(return_X_y=True)
    x = x / 16.0
    all_pairs = list(combinations(range(x.shape[1]), 2))
    pair_ids = np.random.default_rng(53211).choice(len(all_pairs), size=96, replace=False)
    pairs = np.asarray([all_pairs[i] for i in sorted(pair_ids)])
    summaries, edges = [], []
    for seed in SEEDS:
        train, rest = train_test_split(np.arange(len(x)), test_size=.4, stratify=y, random_state=seed)
        discovery, audit = train_test_split(rest, test_size=.5, stratify=y[rest], random_state=seed+100)
        model = MLPClassifier(hidden_layer_sizes=(64,), solver="lbfgs", alpha=.1,
                              max_iter=1000, random_state=seed).fit(x[train], y[train])
        target_column = list(model.classes_).index(8)

        def predict(values):
            return model.predict_proba(values)[:, target_column]

        threshold = .1 * float(predict(x[discovery]).std(ddof=1))
        delta, near, changing, _, gate = audit_model(
            predict, x[train], x[discovery], x[audit], pairs,
            np.random.default_rng(42000 + seed), DRAWS)
        for policy, eligible in (("ungated", np.ones_like(near)), ("gated", near)):
            result = summarize_pairs(delta, eligible, changing, threshold, len(all_pairs))
            edges.append(result.assign(seed=seed, policy=policy, left=pairs[:, 0], right=pairs[:, 1]))
            summaries.append(dict(seed=seed, policy=policy, train=len(train), discovery=len(discovery),
                                  audit=len(audit), features=x.shape[1], family_size=len(all_pairs),
                                  tested=len(pairs), target=8, gate=gate, threshold=threshold,
                                  accuracy=accuracy_score(y[audit], model.predict(x[audit])),
                                  certified=int(result.certified.sum()),
                                  coverage_median=float(np.median(result.admitted/DRAWS))))
    return pd.DataFrame(summaries), pd.concat(edges, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=HERE / "cache")
    parser.add_argument("--out", type=Path, default=HERE / "generated")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        calendar_experiment(args.cache).to_csv(args.out / "bike_blocks.csv", index=False)
        summary, edges = classifier_experiment()
        summary.to_csv(args.out / "digits.csv", index=False)
        edges.to_csv(args.out / "digits_edges.csv", index=False)


if __name__ == "__main__":
    main()
