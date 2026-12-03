"""Population exceedance probabilities for the planted rare-interaction design."""

from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from math import exp, pi, sqrt

from scipy.integrate import quad
from scipy.special import ndtr, ndtri


@lru_cache(maxsize=None)
def both_active(rho):
    """Joint upper-tail probability for correlated standard normal context features."""
    if rho == 0:
        return .1 ** 2
    cutoff = ndtri(.9)
    def density(x):
        return exp(-x*x/2) / sqrt(2*pi) * ndtr((rho*x - cutoff) / sqrt(1 - rho*rho))
    return quad(density, cutoff, float("inf"), epsabs=1e-13, epsrel=1e-13)[0]


def rare_pair_probabilities(terms, amplitudes, block, rho, threshold, seed):
    contributors = defaultdict(list)
    for term, coefficient in zip(terms, amplitudes):
        for i, j in combinations(term, 2):
            other, = (k for k in term if k != i and k != j)
            contributors[tuple(sorted((i, j)))].append((other, coefficient))
    rows = []
    for (i, j), pieces in sorted(contributors.items()):
        other, first = pieces[0]
        if len(pieces) == 1:
            states = ((-.1*first, .9), (.9*first, .1))
        else:
            (second_other, second), = pieces[1:]
            correlation = rho if block[other] == block[second_other] else 0.
            joint = both_active(correlation)
            states = ((-.1*(first+second), .8+joint), (.9*first-.1*second, .1-joint),
                      (-.1*first+.9*second, .1-joint), (.9*(first+second), joint))
        # Both independently replaced indicator coordinates must switch levels.
        probability = (2*.1*.9)**2 * sum(mass for contrast, mass in states if abs(contrast) > threshold)
        rows.append(dict(seed=seed, rho=rho, left=int(i), right=int(j), terms=len(pieces),
                         threshold=threshold, inactive_magnitude=abs(states[0][0]),
                         material_probability=probability))
    return rows
