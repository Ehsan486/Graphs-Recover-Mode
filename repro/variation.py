"""Recalculate the audit conditional on both proposed feature values changing."""

import argparse
from pathlib import Path

import pandas as pd
from scipy.stats import binom


def usable_variation(results):
    real = pd.read_csv(results / "real.csv").query("policy == 'gated' and multiplier == .1")
    regression = pd.read_csv(results / "real_edges.csv").query("policy == 'gated'").merge(
        real[["dataset", "seed", "pairs"]], on=["dataset", "seed"], validate="many_to_one")
    digits = pd.read_csv(results / "digits_edges.csv").query("policy == 'gated'").rename(
        columns={"family_size": "pairs"}).assign(dataset="Digits")
    frame = pd.concat([regression, digits], ignore_index=True)
    if (frame.hits > frame.admitted_changing).any():
        raise ValueError("A repeated level produced a material contrast")
    frame["changing_decision"] = ((frame.admitted_changing > 0)
        & (binom.sf(frame.hits - 1, frame.admitted_changing, .02) < .05 / frame.pairs))
    frame["no_change_draw"] = frame.admitted_changing == 0
    return frame.groupby(["dataset", "seed"], as_index=False).agg(pairs_audited=("hits", "size"),
        primary=("certified", "sum"), conditional=("changing_decision", "sum"), unresolved=("no_change_draw", "sum"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "generated")
    results = parser.parse_args().results
    usable_variation(results).to_csv(results / "usable_variation.csv", index=False)
