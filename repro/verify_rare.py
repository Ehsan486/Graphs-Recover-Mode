"""Verify rare-edge probabilities by directly evaluating four model corners on binary states."""

from functools import lru_cache
from itertools import combinations, product
from math import exp, pi, sqrt

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.special import ndtri


@lru_cache(maxsize=None)
def joint_upper_tail(correlation):
    """Integrate the derivative of the bivariate normal CDF with respect to correlation."""
    cutoff = ndtri(.9)
    def derivative(r):
        return exp(-cutoff**2 / (1+r)) / (2*pi*sqrt(1-r**2))
    return .01 + quad(derivative, 0., correlation)[0]


def corners_probability(left, right, terms, block, rho, threshold):
    context = sorted({k for _, triple in terms for k in triple if k not in (left, right)})
    probability = 0.
    for bits in product((0, 1), repeat=len(context)):
        if len(context) == 1:
            mass = .1 if bits[0] else .9
        else:
            first, second = context
            joint = joint_upper_tail(rho if block[first] == block[second] else 0.)
            mass = (.8 + joint, .1 - joint, joint)[sum(bits)]
        levels = dict(zip(context, bits))
        for a, a2, b, b2 in product((0, 1), repeat=4):
            corners = []
            for first, second in ((a, b), (a2, b), (a, b2), (a2, b2)):
                levels[left], levels[right] = first, second
                value = sum(c*(levels[i]-.1)*(levels[j]-.1)*(levels[k]-.1) for c, (i, j, k) in terms)
                corners.append(value)
            if abs(corners[0] - corners[1] - corners[2] + corners[3]) > threshold:
                active = a + a2 + b + b2
                probability += mass * .1**active * .9**(4-active)
    return probability


def check_rare_probabilities(results):
    recorded = pd.read_csv(results / "rare_prevalence.csv")
    for (seed, rho), group in recorded.groupby(["seed", "rho"]):
        rng = np.random.default_rng(8100 + seed)
        modules = rng.permutation(30)[:20].reshape(5, 4)
        block = np.repeat(np.arange(6), 5)[rng.permutation(30)]
        triples = [tuple(g[offset:offset+3]) for g in modules for offset in (0, 1)]
        coefficients = rng.choice([-1., 1.], 10) * rng.uniform(.75, 1.25, 10)
        main = rng.choice([-1., 1.], 30) * rng.uniform(.4, 1.4, 30)
        inputs = sqrt(rho)*rng.normal(size=(800, 6))[:, block] + sqrt(1-rho)*rng.normal(size=(800, 30))
        centered = (inputs > ndtri(.9)).astype(float) - .1
        predictions = inputs @ main + sum(c * centered[:, t].prod(axis=1) for c, t in zip(coefficients, triples))
        threshold = .1 * predictions.std(ddof=1)
        np.testing.assert_allclose(group.threshold, threshold, rtol=1e-13)
        edges = {tuple(sorted(pair)) for t in triples for pair in combinations(t, 2)}
        if edges != set(zip(group.left, group.right)) or len(group) != len(edges):
            raise ValueError(f"Structural edge mismatch for seed {seed}, correlation {rho}")
        for row in group.itertuples():
            relevant = [(c, t) for c, t in zip(coefficients, triples) if row.left in t and row.right in t]
            probability = corners_probability(row.left, row.right, relevant, block, rho, threshold)
            np.testing.assert_allclose(probability, row.material_probability, atol=1e-13, rtol=0.)
