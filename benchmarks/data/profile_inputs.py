"""Descriptive checks only. Never use these full-data statistics to select inputs."""
from pathlib import Path
from collections import Counter
import argparse
import csv

import numpy as np
from scipy.io import loadmat
from scipy.sparse import issparse

from prepare import MANIFEST, verify


def profile(meta, folder):
    d = loadmat(folder / (meta["dataset"] + ".mat"))
    x, y = d["X"], d["Y"]
    verify(meta, x, y)
    if issparse(x):
        x = x.toarray()
    binary = ((x == 0) | (x == 1)).all()
    rows = np.packbits(x.astype(bool), axis=1) if binary else x
    # Normalise negative zero, then count identical rows exactly.
    rows[rows == 0] = 0
    a = [v.tobytes() for v in rows]
    counts = Counter(a)
    pairs = set(zip(a, (v.tobytes() for v in np.packbits(y.astype(bool), axis=1))))
    var = {v.tobytes(): idx for idx, v in enumerate(y.T, 1) if v.min() != v.max()}
    copies = [(j, var[v.tobytes()]) for j, v in enumerate(x.T, 1) if v.tobytes() in var]
    return dict(dataset=meta["dataset"], distinct_inputs=len(counts), distinct_pairs=len(pairs),
                repeated_rows=sum(c for c in counts.values() if c > 1), largest_group=max(counts.values()),
                copied_labels=len({label for _, label in copies}),
                matching_columns=" ".join(f"x{j}=y{k}" for j, k in copies))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with MANIFEST.open() as f:
        rows = [profile(meta, args.input) for meta in csv.DictReader(f)]
    with args.output.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
