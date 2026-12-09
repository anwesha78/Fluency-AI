"""Recover the exact 1,750-clip test subset behind the published HuBERT baseline.

The original run evaluated only test clips whose episode audio could still be
downloaded (1,750 of 2,441). Missing audio removes whole episodes, and the
published confusion matrix fixes the per-class counts of the evaluated set:

    Block 204, Interjection 242, NoStutteredWords 917,
    Prolongation 104, SoundRep 124, WordRep 159

Choosing which test episodes to keep is a 0/1 integer program with six equality
constraints. We solve it with HiGHS (scipy.optimize.milp), then add a "no-good"
cut and solve again to prove the solution is unique.

Output: <DATA_DIR>/test_1750.csv (rows of test.csv from the kept episodes).
"""

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from config import DATA_DIR

LABELS = [
    "Block",
    "Interjection",
    "NoStutteredWords",
    "Prolongation",
    "SoundRep",
    "WordRep",
]
PUBLISHED_COUNTS = np.array([204, 242, 917, 104, 124, 159])


def solve(counts_by_episode, target, max_solutions=10):
    a = counts_by_episode.T.astype(float)
    n = a.shape[1]
    constraints = [LinearConstraint(a, target, target)]
    solutions = []
    for _ in range(max_solutions):
        result = milp(
            c=np.zeros(n),
            constraints=constraints,
            integrality=np.ones(n),
            bounds=Bounds(0, 1),
        )
        if result.x is None:
            break
        x = np.round(result.x).astype(int)
        solutions.append(x)
        # The next solution must differ from x in at least one episode.
        cut = np.where(x == 1, -1.0, 1.0)
        constraints.append(LinearConstraint(cut[None, :], 1 - x.sum(), np.inf))
    return solutions


def main():
    test = pd.read_csv(DATA_DIR / "test.csv")
    counts = (
        test.groupby(["Show", "EpId"])["majority_label"]
        .value_counts()
        .unstack(fill_value=0)
        .reindex(columns=LABELS, fill_value=0)
    )
    solutions = solve(counts.values, PUBLISHED_COUNTS)
    if len(solutions) != 1:
        raise SystemExit(f"Expected a unique subset, found {len(solutions)}")

    keep = solutions[0].astype(bool)
    excluded = [f"{s}/{e}" for (s, e), k in zip(counts.index, keep) if not k]
    kept = set(counts.index[keep])
    subset = test[[(s, e) in kept for s, e in zip(test["Show"], test["EpId"])]]

    out = DATA_DIR / "test_1750.csv"
    subset.to_csv(out, index=False)
    print(f"Unique solution. Excluded {len(excluded)} episodes: {excluded}")
    print(f"{len(subset)} clips -> {out}")


if __name__ == "__main__":
    main()
