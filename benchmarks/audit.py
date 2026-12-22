"""Recompute every split, graph constraint, confusion count and decision score."""
import argparse
import csv
import hashlib
from pathlib import Path
from statistics import fmean

import numpy as np
from scipy.io import loadmat

from check_archive import (KEY, METHODS, METRICS, PANELS, check, indexed, numeric,
                           read, references, validate_fold)
from data.prepare import MANIFEST, verify


def write(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(bits):
    return hashlib.sha256(np.asarray(bits, dtype=np.uint8).tobytes(order="C")).hexdigest()


def permutation(n, seed):
    """WEKA Fisher–Yates using Python integers and the 48-bit LCG."""
    multiplier = 25214903917
    state = seed ^ multiplier
    seq = list(range(n))
    for width in range(n, 1, -1):
        while True:
            state = (multiplier*state + 11) % (1 << 48)
            bits = state >> 17
            if width & (width - 1) == 0:
                j = (bits * width) >> 31
                break
            if bits < ((1 << 31) // width) * width:
                j = bits % width
                break
        seq[width-1], seq[j] = seq[j], seq[width-1]
    return np.array(seq)


def reproduce_folds(y, plan, seed, k):
    """Compute independent expected row IDs from the declared split protocol."""
    n = len(y)
    order = permutation(n, seed)
    size = np.full(k, n // k)
    size[:n % k] += 1
    fold = np.zeros(n, dtype=int)
    if plan == 'shuffle':
        fold[order] = np.repeat(np.arange(1, k+1), size)
        return fold
    check(plan == 'iterative', 'unknown plan')
    priority = permutation(k, seed+1).tolist()
    total = y.sum(0)
    need = (size[:, None]/n) * total
    while np.any(total):
        active = np.flatnonzero(total)
        label = active[np.argmin(total[active])]
        for row in order[(fold[order] == 0) & y[order, label]]:
            take = max((j for j in priority if size[j]),
                       key=lambda j: (need[j, label], size[j]))
            fold[row] = take + 1
            size[take] -= 1
            need[take] -= y[row]
            total -= y[row]
    fold[order[fold[order] == 0]] = np.repeat(np.arange(1, k+1), size)
    return fold


def check_tree(edges, labels):
    check(edges.shape == (labels-1, 2), "edge count")
    check(np.all(edges == np.floor(edges)) and np.all((edges >= 1) & (edges <= labels)), "edge ID")
    roots = list(range(labels))

    def root(a):
        while roots[a] != a:
            a = roots[a]
        return a

    arcs = edges.astype(int)-1
    for u, v in arcs:
        a, b = root(u), root(v)
        check(a != b, "undirected cycle")
        roots[a] = b
    degree = np.bincount(arcs[:, 1], minlength=labels)
    check(degree.max() <= 3 and len({root(a) for a in range(labels)}) == 1, "invalid polytree")
    return degree.max(), (degree >= 2).sum()


def score(y, h):
    tp = (y & h).sum(0)
    fp = (~y & h).sum(0)
    fn = (y & ~h).sum(0)
    den = 2*tp + fp + fn
    f1 = np.divide(2*tp, den, where=den != 0, out=np.zeros_like(den, dtype=float))
    return (y == h).all(1), f1, tp, fp, fn


def audit_panel(path, y, d, plan, seed, name, k, confusion, br, reference=None, strict=False):
    stem = path / f"{plan}_{seed}_{name}"
    data = loadmat(stem.with_suffix(".mat"))
    rows = read(stem.with_suffix(".csv"))
    for field, a in data.items():
        if not field.startswith("__"):
            check(isinstance(a, np.ndarray) and a.dtype.kind in "buif" and np.isfinite(a).all(),
                  f"{stem} invalid array {field}")
    fold = data["fold"].ravel()
    n, labels = y.shape
    check(len(rows) == k and np.array_equal(data["columns"].ravel(), np.arange(1, k+1)), "missing folds")
    check(data["evalMask"].size == n and (data["evalMask"] == 1).all(), "missing rows")
    check(np.array_equal(fold, reproduce_folds(y, plan, seed, k)), f"{stem} split assignments")
    check(data["edges"].shape == (labels-1, 2, k), "edge array")
    meta = dict(dataset=name, plan=plan, seed=seed, n=n, labels=labels, k=k, fold_sha256=digest(fold))
    if reference is not None:
        check(meta["fold_sha256"] == reference["fold_sha256"], f"{stem} reference split mismatch")
    pred = {}
    for method in METHODS:
        h = data["raw" if method == "enhanced_raw" else method]
        check(h.shape == y.shape and ((h == 0) | (h == 1)).all(), f"{stem} invalid {method} predictions")
        check(np.any(h != h[0]), f"{stem} degenerate {method} predictions")
        pred[method] = h.astype(bool)
        meta[method+"_sha256"] = digest(h)
        match, f1, *_ = score(y, pred[method])
        meta[method+"_pooled_exact"] = match.mean()
        meta[method+"_pooled_macro"] = f1.mean()

    err = 0
    for i, row in enumerate(rows, 1):
        identity = name, plan, str(seed), str(i)
        check(tuple(row[j] for j in KEY) == identity, f"{stem} inconsistent CSV row")
        control = br.pop(identity)
        numeric(control, KEY[:2])
        numeric(row, KEY[:2])
        for j, value in control.items():
            if j not in KEY:
                key = "br_"+j
                check(key not in row or abs(float(row[key])-float(value)) < 1e-12, f"{stem} {key} discrepancy")
                row[key] = value
        ix = fold == i
        train, test = y[~ix], y[ix]
        check((len(test), len(train), d, labels) == tuple(int(row[key]) for key in ("ntest", "ntrain", "d", "L")),
              f"{stem} split dimensions")
        check(int(row["constant"]) == (train.all(0) | ~train.any(0)).sum(), f"{stem} constant labels")
        degree, colliders = check_tree(data["edges"][:, :, i-1], labels)
        check(degree == int(row["max_indegree"]) and colliders == int(row["colliders"]), f"{stem} graph log")
        change = (pred["enhanced"][ix] != pred["enhanced_raw"][ix]).any(1)
        expected = ~pred["enhanced_raw"][ix].any(1) & train.any(1).all()
        check(np.array_equal(change, expected) and change.sum() == int(row["nonempty_changes"]),
              f"{stem} nonempty decision rule")
        diff = (pred["paper"][ix] != pred["greedy"][ix]).any(1)
        check(diff.sum() == int(row["greedy_changes"]), f"{stem} greedy changes")
        for method, prefix in METHODS.items():
            match, f1, tp, fp, fn = score(test, pred[method][ix])
            for key, value in zip(METRICS, (match.mean(), f1.mean())):
                delta = abs(value - float(row[prefix+key]))
                check(delta < 1e-12, f"score mismatch in {stem}, {i}, {method}, {key}")
                err = max(err, delta)
            row[prefix+"hits"] = int(match.sum())
            for j in range(labels):
                confusion.append(dict(dataset=name, plan=plan, seed=seed, fold=i, method=method,
                                      label=j+1, tp=tp[j], fp=fp[j], fn=fn[j]))
        row["no_test_positives"] = int((~test.any(0)).sum())
        row["no_train_positives"] = int((~train.any(0)).sum())
        validate_fold(row, strict)
    meta["max_metric_error"] = err
    return rows, meta


def aggregate(name, rows, target, plan="all", seed="all"):
    stats = dict(dataset=name, plan=plan, seed=seed, folds=len(rows))
    for key in METRICS:
        ref = float(target[key])
        stats["target_"+key] = ref
        for method, prefix in METHODS.items():
            mean = fmean(float(r[prefix+key]) for r in rows)
            stats[method+"_"+key] = mean
            stats[method+"_pass_"+key] = int(mean >= ref)
    for field in ("graph_s", "nodes_s", "aux_s", "paper_audit_s", "enhanced_audit_s",
                  "br_fit_s", "br_predict_s", "no_test_positives", "no_train_positives"):
        stats["mean_"+field] = fmean(float(r[field]) for r in rows)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="pinned input matrices")
    parser.add_argument("real", type=Path, help="run_real output folder with MAT predictions")
    parser.add_argument("br", type=Path, help="matched BR CSV")
    parser.add_argument("out", type=Path, help="new folder for audited tables")
    parser.add_argument("--reference", type=Path, help="previous audit.csv for checking panel split digests")
    parser.add_argument("--strict-convergence", action="store_true", help="also reject unresolved fits")
    args = parser.parse_args()
    refs, specs = references(Path(__file__).with_name("targets.csv"), MANIFEST)
    br = indexed(args.br, KEY, 255)
    previous = indexed(args.reference, KEY[:3], 36) if args.reference else None
    allrows, audits, counts, summaries, panels = [], [], [], [], []
    for name, spec in specs.items():
        data = loadmat(args.input/(name+".mat"))
        verify(spec, data["X"], data["Y"])
        y = data["Y"].astype(bool)
        k = 10 if y.shape[1] <= 45 else 3
        group = []
        for plan, seed in PANELS:
            ref = previous.pop((name, plan, str(seed))) if previous is not None else None
            rows, meta = audit_panel(args.real, y, data["X"].shape[1], plan, seed, name, k,
                                     counts, br, ref, args.strict_convergence)
            audits.append(meta)
            group.extend(rows)
            panels.append(aggregate(name, rows, refs[name], plan, seed))
        summaries.append(aggregate(name, group, refs[name]))
        allrows.extend(group)
    check(not br and not previous and len(allrows) == 255 and len(audits) == 36, "incomplete benchmark")
    args.out.mkdir(parents=True, exist_ok=False)
    for filename, rows in (("folds", allrows), ("audit", audits), ("counts", counts),
                           ("summary", summaries), ("panels", panels)):
        write(args.out/(filename+".csv"), rows)
    print(f"Verified {len(audits)} panels, {len(allrows)} polytree fits and {len(METHODS)} predictors.")
    print("Largest independent metric discrepancy", max(r["max_metric_error"] for r in audits))


if __name__ == "__main__":
    main()
