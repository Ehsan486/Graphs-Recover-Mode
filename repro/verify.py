"""Check a full replay against the archived scientific results, excluding timings."""

import argparse
from pathlib import Path

import pandas as pd
import numpy as np


HERE = Path(__file__).resolve().parent
TIMING = {"phi_seconds", "interaction_seconds", "audit_seconds", "pilot_seconds"}
FILES = ("synthetic", "synthetic_screen", "real", "real_edges", "real_screen",
         "bike_blocks", "digits", "digits_edges")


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
