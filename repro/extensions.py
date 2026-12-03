"""Run the grouped calendar experiment and the 64-feature neural classifier audit."""

import argparse
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

from run import DATA, P_MIN, audit_model, certify, fit_booster, load_data, lower_bound, split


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


def calendar_sensitivity(cache):
    frame, y, _, _ = load_data("Bike", cache)
    remote, member = DATA["Bike"]
    with ZipFile(cache / (remote.split("/")[0] + ".zip")) as archive:
        dates = pd.read_csv(archive.open(member)).sort_values(["dteday", "hr"])["dteday"].to_numpy()
    x = frame.to_numpy(dtype=float)
    hour = frame.columns.get_loc("hr")
    rule = frame.columns.get_indexer(["weekday", "holiday", "workingday"])
    wide = frame.columns.get_indexer(["yr", "mnth", "weekday", "holiday", "workingday"])
    contrasts = [(hour, rule[-1]), (hour, rule), (hour, wide)]
    rows = []
    for window, a, b, c in (("earlier", .4, .6, .8), ("original", .6, .8, 1.)):
        t, v, h = (int(len(x) * f) for f in (a, b, c))
        for seed in SEEDS:
            model = fit_booster(x[:t], y[:t], seed)
            delta, near, changing, valid, gate = audit_model(
                model.predict, x[:t], x[t:v], x[v:h], contrasts,
                np.random.default_rng(73200 + seed), DRAWS, rule)
            if (valid[0] & changing[0]).any() or not valid[1:].all():
                raise AssertionError("Calendar coding failed")
            for label, tau in (("native", 15.), ("scaled", .1 * float(model.predict(x[t:v]).std(ddof=1)))):
                summary = summarize_pairs(delta, near & valid, changing, tau, 57)
                rows.append(summary.assign(window=window, start=dates[v], end=dates[h-1],
                    audit_rows=h-v, years=len(np.unique(x[v:h, wide[0]])), seed=seed,
                    gate=gate, cutoff=label, contrast=["workday", "core", "wide"]))
    return pd.concat(rows, ignore_index=True)


def classifier_experiment(scale_rows=None):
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
        if scale_rows is not None:
            ref = list(model.classes_).index(0)
            def class_scores(values):
                hidden = np.maximum(0., values @ model.coefs_[0] + model.intercepts_[0])
                return hidden @ model.coefs_[1] + model.intercepts_[1]

            def score_difference(values):
                logits = class_scores(values)
                return logits[:, target_column] - logits[:, ref]

            def log_odds_rest(values):
                logits = class_scores(values)
                return logits[:, target_column] - logsumexp(np.delete(logits, target_column, axis=1), axis=1)

            probs = model.predict_proba(x[discovery])
            np.testing.assert_allclose(score_difference(x[discovery]),
                                       np.log(probs[:, target_column] / probs[:, ref]), atol=1e-10)
            alternatives = {}
            for name, response in (("score", score_difference), ("log_odds_rest", log_odds_rest),
                                   ("probability_eight_vs_zero", lambda v: expit(score_difference(v)))):
                tau = .1 * response(x[discovery]).std(ddof=1)
                effects, admitted, _, _, _ = audit_model(
                    response, x[train], x[discovery], x[audit], pairs, np.random.default_rng(42000 + seed), DRAWS)
                np.testing.assert_array_equal(admitted, near)
                alternatives[name] = (effects, tau)
            for label, eligible in (("ungated", np.ones_like(near)), ("gated", near)):
                prob_cert = certify(delta, eligible, threshold, len(all_pairs))[2]
                decisions = {name: certify(effects, eligible, tau, len(all_pairs))[2]
                             for name, (effects, tau) in alternatives.items()}
                row = dict(seed=seed, policy=label, probability_threshold=threshold,
                           score_threshold=alternatives["score"][1], probability=int(prob_cert.sum()),
                           score=int(decisions["score"].sum()), intersection=int((prob_cert & decisions["score"]).sum()),
                           tested=len(pairs))
                for name in ("log_odds_rest", "probability_eight_vs_zero"):
                    row[name + "_threshold"] = alternatives[name][1]
                    row[name] = int(decisions[name].sum())
                scale_rows.append(row)
    return pd.DataFrame(summaries), pd.concat(edges, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=HERE / "cache")
    parser.add_argument("--out", type=Path, default=HERE / "generated")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    calendar_experiment(args.cache).to_csv(args.out / "bike_blocks.csv", index=False)
    calendar_sensitivity(args.cache).to_csv(args.out / "bike_sensitivity.csv", index=False)
    with threadpool_limits(limits=1):
        scale_rows = []
        summary, edges = classifier_experiment(scale_rows)
        pd.DataFrame(scale_rows).to_csv(args.out / "digits_scale.csv", index=False)
        summary.to_csv(args.out / "digits.csv", index=False)
        edges.to_csv(args.out / "digits_edges.csv", index=False)


if __name__ == "__main__":
    main()
