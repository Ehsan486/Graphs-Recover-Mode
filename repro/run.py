"""Reproduce the simulation and held-out audits in the manuscript."""

import argparse
from hashlib import sha256
from io import BytesIO
from itertools import combinations
from math import ceil
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from urllib.request import urlretrieve
from zipfile import ZipFile

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.metrics import adjusted_rand_score, average_precision_score, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors
from xgboost import DMatrix, XGBRegressor
if __package__:
    from .rare_prevalence import rare_pair_probabilities
else:
    from rare_prevalence import rare_pair_probabilities


ALPHA = 0.05
P_MIN = 0.02
FRACTIONS = (0.05, 0.10, 0.20, 0.50)
DATA = {
    "Concrete": ("165/concrete+compressive+strength", "Concrete_Data.xls"),
    "Airfoil": ("291/airfoil+self+noise", "airfoil_self_noise.dat"),
    "Appliances": ("374/appliances+energy+prediction", "energydata_complete.csv"),
    "Bike": ("275/bike+sharing+dataset", "hour.csv"),
}
ARCHIVE_DIGESTS = {
    "Concrete": "dad85d14de8aee4e07479daa774e6b569a313715b71a3b92c95a07cf91c2c9a7",
    "Airfoil": "5c7767ba53ad827d3f48ba1eb9434117f4892df8f10bc4c99e118a9e8a7ae07c",
    "Appliances": "2fccf354445d886e7917620b0195db1f3e3e34d5a067a93b844694a4c561255a",
    "Bike": "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401",
}


def candidate_scores(x, phi, pairs, rng, interaction_score):
    i, j = pairs.T
    magnitudes = np.abs(phi)
    norms = np.linalg.norm(magnitudes, axis=0)
    magnitudes /= np.where(norms > 0, norms, 1)
    centered = x - x.mean(axis=0)
    norms = np.linalg.norm(centered, axis=0)
    centered /= np.where(norms > 0, norms, 1)
    return {
        "input": np.abs((centered.T @ centered)[i, j]),
        "cosine": (magnitudes.T @ magnitudes)[i, j],
        "covariance": np.abs(np.cov(phi, rowvar=False)[i, j]),
        "shap_interaction": interaction_score,
        "random": rng.random(len(pairs)),
    }


def select(score, fraction, tie_breaker, pilot_cost=0):
    order = np.lexsort((tie_breaker, -score))
    chosen = np.zeros(len(score), dtype=bool)
    count = max(0, ceil(fraction * len(score)) - pilot_cost)
    chosen[order[:count]] = True
    return chosen


def lower_bound(hits, draws, family_size):
    """One-sided Clopper--Pearson with a fixed Bonferroni family size."""
    hits, draws = np.broadcast_arrays(hits, draws)
    return np.where(hits > 0, beta.ppf(ALPHA / family_size, hits, draws - hits + 1), 0.0)


def certify(delta, eligible, threshold, family_size):
    eligible = np.broadcast_to(eligible, delta.shape)
    hits = np.sum(eligible & (np.abs(delta) > threshold), axis=1)
    draws = np.sum(eligible, axis=1)
    return hits, draws, lower_bound(hits, draws, family_size) > P_MIN


def uniform_certifications(delta, eligible, threshold, budget, order):
    """Use a fixed prefix of each pair's iid proposals, independently of its outcomes."""
    pairs, full_draws = delta.shape
    base, extra = divmod(budget, pairs)
    counts = np.full(pairs, base)
    counts[order[:extra]] += 1
    scheduled = np.arange(full_draws) < counts[:, None]
    return certify(delta, eligible & scheduled, threshold, pairs)[2]


def uniform_budget_audits(delta, eligible, threshold, reference, seed, pilot_draws, **setting):
    """Distribute the nominal allowance or the pilot's actual spend over all pairs."""
    pairs, full_draws = delta.shape
    # Assign leftover draws without looking at predictions, admissions, or reference labels.
    order = np.random.default_rng(38000 + seed).permutation(pairs)
    rows = []
    for fraction in FRACTIONS:
        allotments = ceil(fraction * pairs)
        pilot_cost = pilot_draws * pairs
        candidates = allotments - ceil(pilot_cost / full_draws)
        budgets = {"nominal": allotments * full_draws}
        if candidates >= 0:
            budgets["pilot_spend"] = pilot_cost + candidates * full_draws
        for basis, budget in budgets.items():
            base, extra = divmod(budget, pairs)
            certified = uniform_certifications(delta, eligible, threshold, budget, order)
            rows.append(dict(**setting, seed=seed, fraction=fraction, budget_basis=basis, pairs=pairs,
                             budget_rectangles=budget, min_draws=base, extra_pairs=extra,
                             threshold=threshold, reference=int(reference.sum()),
                             certified=int(certified.sum()), matched=int((certified & reference).sum()),
                             outside_reference=int((certified & ~reference).sum())))
    return rows


def partition(d, pairs, mask):
    g = nx.Graph()
    g.add_nodes_from(range(d))
    g.add_edges_from(map(tuple, pairs[mask]))
    return labels_from_communities(d, nx.connected_components(g))


def coalition_screen(predict, anchors, background, pairs, rng, prediction_budget):
    """Global rank from the absolute local Welch contrasts of the iShap search step."""
    batch_size = 256
    n_anchors = prediction_budget // batch_size
    score = np.zeros(len(pairs))
    i, j = pairs.T
    for anchor in anchors[rng.integers(len(anchors), size=n_anchors)]:
        mask = (rng.random((batch_size, anchors.shape[1])) < .5).astype(float)
        y = predict(np.where(mask, anchor, background(batch_size))).astype(float)
        y -= y.mean()
        # Cell totals for 11, 10, 01, 00 by inclusion--exclusion.
        cells = []
        for weights in (np.ones_like(y), y, y**2):
            selected = weights @ mask
            both = (mask.T @ (weights[:, None] * mask))[i, j]
            cells.append(np.array([both, selected[i]-both, selected[j]-both, weights.sum()-selected[i]-selected[j]+both]))
        n, sums, squares = cells
        mean = sums / np.maximum(n, 1)
        sample_var = np.maximum(0, squares - n*mean**2) / np.maximum(n-1, 1)
        se = np.sqrt((sample_var / np.maximum(n, 1)).sum(axis=0))
        contrast = np.abs(mean[0]-mean[1]-mean[2]+mean[3])
        score += np.divide(contrast, se, out=np.zeros_like(se), where=(se > 0) & (n.min(axis=0) > 1))
    return score / max(1, n_anchors)


def labels_from_communities(d, communities):
    labels = np.empty(d, dtype=int)
    for idx, component in enumerate(communities):
        labels[list(component)] = idx
    return labels


def moi_partition(d, pairs, cosine):
    affinity = np.zeros((d, d))
    affinity[tuple(pairs.T)] = affinity[tuple(pairs[:, ::-1].T)] = cosine
    k = min(d - 1, 10)
    np.fill_diagonal(affinity, -1)
    neighbors = np.argsort(-affinity, axis=1, kind="stable")[:, :k]
    keep = np.zeros_like(affinity, dtype=bool)
    keep[np.arange(d)[:, None], neighbors] = True
    affinity = np.where(keep & keep.T, affinity, 0)
    degree = np.sqrt(affinity.sum(axis=1))
    degree[degree == 0] = 1
    graph = nx.from_numpy_array(affinity / np.outer(degree, degree))
    if graph.number_of_edges() == 0:
        return np.arange(d)
    return labels_from_communities(d, nx.community.louvain_communities(graph, seed=11))


def pair_f1(truth, labels, pairs):
    pred = labels[pairs[:, 0]] == labels[pairs[:, 1]]
    actual = truth[pairs[:, 0]] == truth[pairs[:, 1]]
    total = pred.sum() + actual.sum()
    return float(2 * (pred & actual).sum() / total) if total else 1.0


def shared_corner_scores(predict, x, pairs, seed):
    """Eight shared-anchor finite-difference sweeps using distinct corners per sweep."""
    rng = np.random.default_rng(78000 + seed)
    d = x.shape[1]
    i, j = pairs.T
    index = np.arange(len(pairs))
    score = np.zeros(len(pairs))
    for base in x[rng.choice(len(x), 8, replace=False)]:
        other = rng.normal(size=d)
        singles = np.tile(base, (d, 1))
        singles[np.arange(d), np.arange(d)] = other
        doubles = np.tile(base, (len(pairs), 1))
        doubles[index, i], doubles[index, j] = other[i], other[j]
        values = predict(np.vstack((base, singles, doubles)))
        one = values[1:1+d]
        score += np.abs(values[1+d:] - one[i] - one[j] + values[0])
    return score / 8, 8 * (1 + d + len(pairs))


def compare_rankings(predict, x, phi, pairs, delta, threshold, scores, ties, structural, seed):
    total_calls = 4 * 22216
    signed = np.cov(phi, rowvar=False)[tuple(pairs.T)]
    shared, shared_cost = shared_corner_scores(predict, x, pairs, seed)
    rankings = [("pilot_23", scores["query_pilot"], 23, 4*24*len(pairs)),
                ("pilot_46", scores["query_pilot"], 46, 4*24*len(pairs)),
                ("shared_corners", shared, 46, shared_cost),
                ("signed_covariance", signed, 44, 0), ("absolute_covariance", np.abs(signed), 44, 0)]
    rows = []
    for method, score, count, ranking_calls in rankings:
        selected = np.lexsort((ties, -score))[:count]
        base, extra = divmod((total_calls - ranking_calls) // 4, count)
        lengths = base + (np.arange(count) < extra)
        assert lengths.max() <= delta.shape[1] and 4 * lengths.sum() + ranking_calls == total_calls
        scheduled = np.arange(delta.shape[1]) < lengths[:, None]
        _, _, certified = certify(delta[selected], scheduled, threshold, len(pairs))
        rows.append(dict(method=method, selected=count, min_depth=base, extra_draws=extra,
                         ranking_calls=ranking_calls, total_calls=total_calls,
                         ap=average_precision_score(structural, score), shortlisted=int(structural[selected].sum()),
                         matched=int((structural[selected] & certified).sum()),
                         spurious=int((~structural[selected] & certified).sum())))
    return rows


def simulate(repeats, allocation_rows=None, rare_rows=None, ranking_rows=None, module_rows=None):
    d, m, pilot_draws = 30, 512, 24
    pairs = np.array(list(combinations(range(d), 2)))
    rows, screens = [], []
    for design in ("additive", "pairwise", "third_order", "rare"):
        for rho in (0., .5, .9):
            for seed in range(repeats):
                rng = np.random.default_rng(8100 + seed)
                perm = rng.permutation(d)
                groups = perm[:20].reshape(5, 4)
                block = np.repeat(np.arange(6), 5)[rng.permutation(d)]
                terms = []
                if design == "pairwise":
                    terms = [(int(a), int(b)) for g in groups for a, b in zip(g[:-1], g[1:])]
                if design in ("third_order", "rare"):
                    terms = [tuple(g[k:k+3]) for g in groups for k in (0, 1)]
                amplitudes = rng.choice([-1., 1.], len(terms)) * rng.uniform(.75, 1.25, len(terms))
                main = rng.choice([-1., 1.], d) * rng.uniform(.4, 1.4, d)
                x = np.sqrt(rho) * rng.normal(size=(800, 6))[:, block]
                x += np.sqrt(1 - rho) * rng.normal(size=(800, d))

                def transform(values):
                    if design == "rare":
                        return (values > 1.2815515655446004).astype(float) - .1
                    return values

                phi = x * main
                effects = np.zeros((len(x), len(pairs)))
                delta = np.zeros((len(pairs), m + pilot_draws))
                structural = np.zeros(len(pairs), dtype=bool)
                draw_rng = np.random.default_rng(18100 + seed)
                normal = draw_rng.normal(size=(len(pairs), 4, m + pilot_draws))
                context = draw_rng.normal(size=(m + pilot_draws, 6))[:, block] * np.sqrt(rho)
                context += draw_rng.normal(size=(m + pilot_draws, d)) * np.sqrt(1-rho)
                # Every context is freshly sampled. Reusing it across pairs is allowed.
                for t, amplitude in zip(terms, amplitudes):
                    value = amplitude * transform(x[:, t]).prod(axis=1)
                    phi[:, t] += value[:, None] / len(t)
                    for a, b in combinations(t, 2):
                        a, b = sorted((a, b))
                        idx = np.flatnonzero((pairs[:, 0] == a) & (pairs[:, 1] == b))[0]
                        structural[idx] = True
                        effects[:, idx] += value / (2 * (len(t) - 1))
                        u, u2, v, v2 = transform(normal[idx])
                        rest = tuple(k for k in t if k not in (a, b))
                        delta[idx] += amplitude * (u-u2) * (v-v2) * transform(context[:, rest]).prod(axis=1)
                # Explicit four-prediction cross-check of every potentially nonzero edge.
                def predict(z):
                    value = z @ main
                    for t, amplitude in zip(terms, amplitudes):
                        value += amplitude * transform(z[:, t]).prod(axis=1)
                    return value

                if seed == 0:
                    for idx, (a, b) in enumerate(pairs):
                        u, u2, v, v2 = normal[idx, :, :16]
                        corners = []
                        for a_value, b_value in ((u, v), (u2, v), (u, v2), (u2, v2)):
                            corner = context[:16].copy()
                            corner[:, a], corner[:, b] = a_value, b_value
                            corners.append(predict(corner))
                        assert np.allclose(delta[idx, :16], corners[0]-corners[1]-corners[2]+corners[3])
                threshold = .1 * phi.sum(axis=1).std(ddof=1)
                if design == "rare" and rare_rows is not None:
                    rare_rows.extend(rare_pair_probabilities(terms, amplitudes, block, rho, threshold, seed))
                _, _, verified = certify(delta[:, pilot_draws:], True, threshold, len(pairs))
                if allocation_rows is not None:
                    allocation_rows.extend(uniform_budget_audits(
                        delta[:, pilot_draws:], True, threshold, structural, seed, pilot_draws,
                        study="synthetic", dataset=design, rho=rho, policy="ungated"))
                scores = candidate_scores(x, phi, pairs, rng, np.abs(effects).mean(axis=0))
                scores["query_pilot"] = (np.abs(delta[:, :pilot_draws]) > threshold).mean(axis=1)
                truth = partition(d, pairs, structural)
                full = partition(d, pairs, verified)
                original = moi_partition(d, pairs, scores["cosine"])
                if module_rows is not None:
                    i, j = pairs.T
                    module_rows.append(dict(design=design, rho=rho, seed=seed,
                        false_coassignments=int(((original[i] == original[j]) & (truth[i] != truth[j])).sum()),
                        largest_module=int(np.bincount(original).max())))
                rows.append(dict(design=design, rho=rho, seed=seed, n_true=int(structural.sum()),
                                 n_verified=int(verified.sum()), false_edges=int((verified & ~structural).sum()),
                                 full_ari=adjusted_rand_score(truth, full), moi_ari=adjusted_rand_score(truth, original),
                                 full_pair_f1=pair_f1(truth, full, pairs), moi_pair_f1=pair_f1(truth, original, pairs)))
                if not structural.any():
                    continue
                coalition_rng = np.random.default_rng(19100 + seed)
                scores["coalition"] = coalition_screen(predict, x, lambda size: coalition_rng.normal(size=(size, d)),
                                                       pairs, coalition_rng, 4 * pilot_draws * len(pairs))
                tie_breaker = rng.random(len(pairs))
                if ranking_rows is not None:
                    for row in compare_rankings(predict, x, phi, pairs, delta[:, pilot_draws:], threshold,
                                                scores, tie_breaker, structural, seed):
                        ranking_rows.append(dict(design=design, rho=rho, seed=seed, **row))
                for name, score in scores.items():
                    ap = average_precision_score(structural, score)
                    for fraction in FRACTIONS:
                        pilot_cost = ceil(pilot_draws * len(pairs) / m) if name in ("query_pilot", "coalition") else 0
                        if ceil(fraction * len(pairs)) < pilot_cost:
                            continue
                        chosen = select(score, fraction, tie_breaker, pilot_cost)
                        edges = chosen & verified
                        labels = partition(d, pairs, edges)
                        screens.append(dict(design=design, rho=rho, seed=seed, screen=name, fraction=fraction,
                                            ap=ap, n_screened=int(chosen.sum()), pilot_draws=pilot_draws if pilot_cost else 0,
                                            screened_recall=(chosen & structural).sum()/structural.sum(),
                                            audited_recall=(edges & structural).sum()/structural.sum(),
                                            ari=adjusted_rand_score(truth, labels), pair_f1=pair_f1(truth, labels, pairs)))
    return pd.DataFrame(rows), pd.DataFrame(screens)


def load_data(name, cache):
    remote, member = DATA[name]
    archive = cache / (remote.split('/')[0] + ".zip")
    if not archive.exists():
        with NamedTemporaryFile(dir=cache, delete=False) as stream:
            pending = Path(stream.name)
        try:
            urlretrieve(f"https://archive.ics.uci.edu/static/public/{remote}.zip", pending)
            if sha256(pending.read_bytes()).hexdigest() != ARCHIVE_DIGESTS[name]:
                raise ValueError(f"Downloaded {name} archive failed its checksum")
            pending.replace(archive)
        finally:
            pending.unlink(missing_ok=True)
    digest = sha256(archive.read_bytes()).hexdigest()
    if digest != ARCHIVE_DIGESTS[name]:
        raise ValueError(f"{name} archive checksum changed: {digest}")
    with ZipFile(archive) as z:
        content = BytesIO(z.read(member))
    if name == "Concrete":
        frame = pd.read_excel(content, engine="xlrd")
        frame.columns = ["cement", "slag", "fly_ash", "water", "superplasticizer", "coarse_aggregate",
                         "fine_aggregate", "age", "target"]
        groups = pd.util.hash_pandas_object(frame.iloc[:, :7], index=False).to_numpy()
    elif name == "Airfoil":
        frame = pd.read_csv(content, sep=r"\s+", header=None,
                            names=["frequency", "angle", "chord", "velocity", "displacement_thickness", "target"])
        groups = pd.util.hash_pandas_object(frame[["angle", "chord", "velocity"]], index=False).to_numpy()
    elif name == "Appliances":
        frame = pd.read_csv(content, parse_dates=["date"]).sort_values("date", kind="stable")
        frame = frame.drop(columns=["date", "rv1", "rv2"]).rename(columns={"Appliances": "target"})
        groups = None
    else:
        frame = pd.read_csv(content).sort_values(["dteday", "hr"], kind="stable")
        frame = frame.drop(columns=["instant", "dteday", "season", "casual", "registered"]).rename(columns={"cnt": "target"})
        groups = None
    return frame.drop(columns="target"), frame["target"].to_numpy(), groups, digest


def split(n, groups, seed):
    if groups is None:
        return np.split(np.arange(n), [int(.6*n), int(.8*n)])
    train, rest = next(GroupShuffleSplit(n_splits=1, test_size=.4, random_state=seed).split(np.arange(n), groups=groups))
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=.5, random_state=seed+100).split(rest, groups=groups[rest]))
    return train, rest[a], rest[b]


def audit_model(predict, train, discovery, audit, pairs, rng, m, calendar_columns=None):
    """Draw two levels of each coordinate or block from its empirical marginal."""
    scale = train.std(axis=0)
    scale[scale == 0] = 1
    nearest = NearestNeighbors(n_neighbors=1).fit(train/scale)
    distances = nearest.kneighbors(discovery/scale, return_distance=True)[0]
    gate = float(np.quantile(distances, .90))
    base, u, u2, v, v2 = audit[rng.integers(0, len(audit), size=(5, m))]
    deltas, flags, calendar_flags, nondegenerate = [], [], [], []
    for a, b in pairs:
        a, b = np.atleast_1d(a), np.atleast_1d(b)
        corners = np.tile(base, (4, 1, 1))
        corners[:, :, a] = [u[:, a], u2[:, a], u[:, a], u2[:, a]]
        corners[:, :, b] = [v[:, b], v[:, b], v2[:, b], v2[:, b]]
        batch = corners.reshape(4*m, -1)
        admit = nearest.kneighbors(batch/scale, return_distance=True)[0].reshape(4, m) <= gate
        p00, p10, p01, p11 = predict(batch).astype(float).reshape(4, m)
        deltas.append(p00-p10-p01+p11)
        flags.append(admit.all(axis=0))
        nondegenerate.append((u[:, a] != u2[:, a]).any(axis=1) & (v[:, b] != v2[:, b]).any(axis=1))
        if calendar_columns is not None:
            weekday, holiday, workingday = batch[:, calendar_columns].T
            expected = (weekday != 0) & (weekday != 6) & (holiday == 0)
            calendar_flags.append((workingday == expected).reshape(4, m).all(axis=0))
    return np.array(deltas), np.array(flags), np.array(nondegenerate), np.array(calendar_flags), gate


def fit_booster(x, y, seed):
    model = XGBRegressor(n_estimators=250, max_depth=4, learning_rate=.05, subsample=.85,
                         colsample_bytree=.90, n_jobs=2, random_state=seed)
    return model.fit(x, y)


def real_data(cache, draws, allocation_rows=None, independent_rows=None):
    pilot_draws = 48
    summaries, edges, screens = [], [], []
    for name in DATA:
        frame, y, groups, digest = load_data(name, cache)
        x = frame.to_numpy(dtype=float)
        calendar_columns = frame.columns.get_indexer(["weekday", "holiday", "workingday"]) if name == "Bike" else None
        if calendar_columns is not None:
            weekday, holiday, workingday = x[:, calendar_columns].T
            assert np.array_equal(workingday, (weekday != 0) & (weekday != 6) & (holiday == 0))
        pairs = np.array(list(combinations(range(x.shape[1]), 2)))
        for seed in (11, 22, 33):
            train, discovery, audit = split(len(x), groups, seed)
            rng = np.random.default_rng(9000 + seed)
            design = rng.choice(discovery, min(len(discovery), 512), replace=False)
            model = fit_booster(x[train], y[train], seed)
            booster = model.get_booster()
            dm = DMatrix(x[design], nthread=2)
            start = perf_counter()
            contribution = booster.predict(dm, pred_contribs=True)
            phi = contribution[:, :-1]
            phi_seconds = perf_counter()-start
            start = perf_counter()
            interaction = booster.predict(dm, pred_interactions=True)
            interaction_seconds = perf_counter()-start
            assert np.allclose(contribution.sum(axis=1), model.predict(x[design]), atol=.025, rtol=1e-5)
            assert np.allclose(interaction.sum(axis=2), contribution, atol=.025, rtol=1e-5)
            i, j = pairs.T
            scores = candidate_scores(x[design], phi, pairs, rng, np.abs(interaction[:, i, j]).mean(axis=0))
            tie_breaker = rng.random(len(pairs))
            sd = float(model.predict(x[discovery]).std(ddof=1))
            pilot_start = perf_counter()
            pilot_rng = np.random.default_rng(14000 + seed)
            pilot_delta, pilot_eligible, _, _, _ = audit_model(model.predict, x[train], x[discovery], x[discovery], pairs,
                                                               pilot_rng, pilot_draws)
            pilot_seconds = perf_counter()-pilot_start
            coalition_rng = np.random.default_rng(15000 + seed)
            scores["coalition"] = coalition_screen(model.predict, x[design],
                lambda size: x[discovery[coalition_rng.integers(len(discovery), size=size)]],
                pairs, coalition_rng, 4 * pilot_draws * len(pairs))
            start = perf_counter()
            delta, eligible, changing, calendar_flags, gate = audit_model(model.predict, x[train], x[discovery], x[audit],
                                                                          pairs, rng, draws, calendar_columns)
            audit_seconds = perf_counter()-start
            scenarios = {}
            policies = {"ungated": np.ones_like(eligible), "gated": eligible}
            if calendar_columns is not None:
                policies["calendar"] = eligible & calendar_flags
            for multiplier in (.05, .10, .20):
                for policy, passed in policies.items():
                    hits, n_valid, verified = certify(delta, passed, multiplier * sd, len(pairs))
                    scenarios[policy, multiplier] = (hits, n_valid, verified)
                    summaries.append(dict(dataset=name, seed=seed, policy=policy, multiplier=multiplier,
                                          train=len(train), discovery=len(discovery), audit=len(audit), rows=len(x),
                                          features=x.shape[1], pairs=len(pairs), draws=draws, gate=gate, threshold=multiplier*sd,
                                          r2=r2_score(y[audit], model.predict(x[audit])), certified=int(verified.sum()),
                                          coverage_median=float(np.median(n_valid/draws)), low_support=int((n_valid<50).sum()),
                                          phi_seconds=phi_seconds, interaction_seconds=interaction_seconds,
                                          audit_seconds=audit_seconds, pilot_seconds=pilot_seconds, data_sha256=digest))
            for policy, passed in policies.items():
                hits, n_valid, verified = scenarios[policy, .10]
                pilot_pass = pilot_eligible if policy == "gated" else np.ones_like(pilot_eligible)
                scores["query_pilot"] = (pilot_pass & (np.abs(pilot_delta) > .10 * sd)).sum(axis=1)/(pilot_pass.sum(axis=1)+5)
                for k, (a, b) in enumerate(pairs):
                    edges.append(dict(dataset=name, seed=seed, policy=policy, left=frame.columns[a], right=frame.columns[b],
                                      admitted=int(n_valid[k]), hits=int(hits[k]),
                                      admitted_changing=int((passed[k] & changing[k]).sum()),
                                      lower=float(lower_bound(hits[k], n_valid[k], len(pairs))),
                                      certified=bool(verified[k])))
                if policy == "calendar":
                    continue
                if allocation_rows is not None:
                    allocation_rows.extend(uniform_budget_audits(
                        delta, passed, .10 * sd, verified, seed, pilot_draws,
                        study="regression", dataset=name, rho=np.nan, policy=policy))
                for screen, score in scores.items():
                    for fraction in FRACTIONS:
                        pilot_cost = ceil(pilot_draws * len(pairs) / draws) if screen in ("query_pilot", "coalition") else 0
                        if ceil(fraction * len(pairs)) < pilot_cost:
                            continue
                        chosen = select(score, fraction, tie_breaker, pilot_cost)
                        if independent_rows is not None and policy == "gated" and screen == "query_pilot" and fraction == .2:
                            independent_rng = np.random.default_rng(49000 + seed)
                            fresh_delta, fresh_admit, _, _, _ = audit_model(
                                model.predict, x[train], x[discovery], x[audit], pairs, independent_rng, draws)
                            fresh = certify(fresh_delta, fresh_admit, .1 * sd, len(pairs))[2]
                            spent = pilot_draws * len(pairs) + int(chosen.sum()) * draws
                            order = np.random.default_rng(38000 + seed).permutation(len(pairs))
                            uniform = uniform_certifications(delta, passed, .1 * sd, spent, order)
                            # Reallocate the same confirmation budget to twice as many finalists.
                            count = int(chosen.sum())
                            ranking = np.lexsort((tie_breaker, -score))
                            finalists = ranking[:2 * count]
                            broad = np.zeros(len(pairs), dtype=bool)
                            broad_depth, remainder = divmod(count * draws, max(1, len(finalists)))
                            depths = broad_depth + (np.arange(len(finalists)) < remainder)
                            scheduled = np.arange(draws) < depths[:, None]
                            broad[finalists] = certify(delta[finalists], passed[finalists] & scheduled,
                                                      .1 * sd, len(pairs))[2]
                            pilot_spend = pilot_draws * len(pairs)
                            for method, decisions, discovery_spend, tested in (
                                    ("full", verified, 0, len(pairs)), ("pilot", verified & chosen, pilot_spend, count),
                                    ("uniform", uniform, 0, len(pairs)), ("pilot_broad", broad, pilot_spend, len(finalists))):
                                budget = len(pairs) * draws if method == "full" else spent
                                depth, extra = divmod(budget - discovery_spend, max(tested, 1))
                                independent_rows.append(dict(
                                    dataset=name, seed=seed, method=method, draws_per_reference_pair=draws,
                                    method_rectangles=budget,
                                    reference=int(fresh.sum()), certified=int(decisions.sum()),
                                    matched=int((decisions & fresh).sum()), outside_reference=int((decisions & ~fresh).sum()),
                                    screening_rectangles=discovery_spend, finalists=tested, min_depth=depth, extra_draws=extra))
                        screens.append(dict(dataset=name, seed=seed, policy=policy, screen=screen, fraction=fraction,
                                            n_screened=int(chosen.sum()), pilot_draws=pilot_draws if pilot_cost else 0,
                                            n_certified=int(verified.sum()),
                                            recovered=int((verified & chosen).sum())))
            print(f"{name} {seed}: {int(scenarios['gated', .10][2].sum())} gated edges", flush=True)
    return pd.DataFrame(summaries), pd.DataFrame(edges), pd.DataFrame(screens)


def verify_math():
    a, b = np.array(list(combinations(range(4), 2))).T
    cube = np.array(np.meshgrid(*([[-1., 1.]]*4))).reshape(4, -1).T
    phi = cube.copy()
    phi[:, :3] += (2*cube[:, :3].prod(axis=1))[:, None]/3
    phi[:, 2:] += (3*cube[:, 2:].prod(axis=1))[:, None]/2
    np.testing.assert_allclose(np.cov(phi, rowvar=False, ddof=0)[a, b], [4/9, 4/9, 0, 4/9, 0, 9/4], atol=1e-12)
    assert lower_bound(0, 0, 20) == 0
    assert lower_bound(512, 512, 100) > .98
    phi_additive = np.repeat(np.array([[-1.], [1.]]), 2, axis=1)
    phi_interactive = np.repeat(cube[:, :2].prod(axis=1)[:, None], 2, axis=1)
    np.testing.assert_array_equal(np.unique(phi_additive, axis=0, return_counts=True)[1] / len(phi_additive),
                                  np.unique(phi_interactive, axis=0, return_counts=True)[1] / len(phi_interactive))
    np.testing.assert_array_equal(np.unique(phi_additive, axis=0), np.unique(phi_interactive, axis=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "generated")
    parser.add_argument("--cache", type=Path, default=Path(__file__).parent / "cache")
    parser.add_argument("--repeats", type=int, default=24)
    parser.add_argument("--draws", type=int, default=1024)
    args = parser.parse_args()
    if args.repeats < 1 or args.draws < 1:
        parser.error("--repeats and --draws must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    verify_math()
    allocation_rows = []
    rare_rows = []
    ranking_rows, module_rows = [], []
    synthetic, screen = simulate(args.repeats, allocation_rows, rare_rows, ranking_rows, module_rows)
    pd.DataFrame(ranking_rows).to_csv(args.out / "ranking_sensitivity.csv", index=False)
    pd.DataFrame(module_rows).to_csv(args.out / "module_sensitivity.csv", index=False)
    pd.DataFrame(rare_rows).to_csv(args.out / "rare_prevalence.csv", index=False)
    synthetic.to_csv(args.out / "synthetic.csv", index=False)
    screen.to_csv(args.out / "synthetic_screen.csv", index=False)
    print("Synthetic evaluation complete", flush=True)
    independent_rows = []
    case, edges, subsets = real_data(args.cache, args.draws, allocation_rows, independent_rows)
    for name, data in (("real", case), ("real_edges", edges), ("real_screen", subsets)):
        data.to_csv(args.out / f"{name}.csv", index=False)
    pd.DataFrame(allocation_rows).to_csv(args.out / "uniform_budget.csv", index=False)
    pd.DataFrame(independent_rows).to_csv(args.out / "independent_reference.csv", index=False)


if __name__ == "__main__":
    main()
