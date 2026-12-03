"""Check a full replay against the archived scientific results, excluding timings."""

import argparse
from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent
TIMING = {"phi_seconds", "interaction_seconds", "audit_seconds", "pilot_seconds"}
FILES = ("synthetic", "synthetic_screen", "real", "real_edges", "real_screen",
         "bike_blocks", "digits", "digits_edges")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "generated")
    args = parser.parse_args()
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
