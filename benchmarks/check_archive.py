"""Check archived decisions' sufficient statistics without data downloads or third-party packages."""
import argparse
import csv
import hashlib
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import fmean

KEY = ("dataset", "plan", "seed", "fold")
PANELS = (("iterative", 17), ("iterative", 41), ("shuffle", 73))
METHODS = {"enhanced": "", "paper": "paper_", "greedy": "greedy_",
           "enhanced_raw": "enhanced_raw_", "br": "br_"}
METRICS = ("exact", "macro")
# Pin the published references and the data manifest separately from all experiment logs.
TARGET_HASH = "20f91b6a4e5b67c53f554e5521040b1c75608347fc991cc1db191f4f5d82d6e1"
INPUT_HASH = "00acaaaf5dd73a66b9e48360b069bd5e554e79699e37026cf158b06d9f809d18"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        fields = reader.fieldnames
        check(fields and len(set(fields)) == len(fields), f"{path} headers")
        rows = list(reader)
        check(rows and all(None not in r and all(r.values()) for r in rows), f"{path} malformed rows")
        return rows


def indexed(path, fields, n):
    rows = read(path)
    result = {tuple(r[k] for k in fields): r for r in rows}
    check(len(result) == len(rows) == n, f"{path} missing or duplicate records")
    return result


def numeric(row, skip=()):
    for k, value in row.items():
        if k not in skip:
            check(math.isfinite(float(value)), f"nonfinite {k}")
            if k.endswith("_s"):
                check(float(value) >= 0, f"negative time {k}")


def references(targets, inputs):
    for file, digest in ((targets, TARGET_HASH), (inputs, INPUT_HASH)):
        data = file.read_text(encoding="utf-8").encode("utf-8")
        check(hashlib.sha256(data).hexdigest() == digest, f"{file} changed reference")
    refs, specs = [{r["dataset"]: r for r in read(p)} for p in (targets, inputs)]
    return refs, specs


def validate_fold(r, strict=False):
    numeric(r, KEY[:2])
    labels, test = int(r["L"]), int(r["ntest"])
    nvar = labels-int(r["constant"])
    check(0 <= nvar <= labels and int(r["br_constant"]) == labels-nvar, "constant labels")
    for prefix in ("", "br_"):
        solved = int(r[prefix+"converged"])
        check(0 <= solved <= nvar, "convergence counts")
        if strict or prefix+"max_gradient" in r:
            residual = float(r[prefix+"max_gradient"])
            check(residual >= 0 and (residual <= 1e-5) == (solved == nvar), "gradient diagnostics")
        if strict:
            check(solved == nvar, f"unresolved final fit {prefix}")
    pairs = labels*(labels-1) if labels <= 45 else 0
    check(int(r["cmi_pairs"]) == pairs and 0 <= int(r["cmi_capped"]) <= pairs, "CMI pair counts")
    if strict or "cmi_base_capped" in r:
        hits = int(r["cmi_base_capped"])
        check(0 <= hits <= (labels if pairs else 0), "CMI base counts")
        if strict or "cmi_max_gradient" in r:
            gradient = float(r["cmi_max_gradient"])
            check(gradient >= 0 and (gradient <= 1e-3) == (hits + int(r["cmi_capped"]) == 0),
                  "CMI gradient diagnostics")
        if strict:
            check(hits + int(r["cmi_capped"]) == 0, "unresolved CMI fit")
    check(int(r["graph_exact"]) == 1 and 1 <= int(r["max_indegree"]) <= 3, "graph limits")
    check(0 <= int(r["colliders"]) <= (labels-1)//2, "collider count")
    check(0 <= float(r["max_log_z"]) < 1e-8 and float(r["min_log_gain"]) >= -1e-8 and
          float(r["mean_log_gain"]) >= float(r["min_log_gain"])-1e-12, "MAP invariant")
    for prefix in METHODS.values():
        check(all(0 <= float(r[prefix+m]) <= 1 for m in METRICS), "score range")
        hits = int(r[prefix+"hits"])
        check(0 <= hits <= test and abs(float(r[prefix+"exact"])-hits/test) < 1e-12, "exact hits")


def check_real(path, refs, specs, strict):
    data = path / "audited"
    folds = indexed(data/"folds.csv", KEY, 255)
    br = indexed(path/"br.csv", KEY, 255)
    audit = indexed(data/"audit.csv", KEY[:3], 36)
    counts = defaultdict(dict)
    for row in read(data/"counts.csv"):
        identity = tuple(row[j] for j in KEY)
        group = counts[identity, row["method"]]
        j = int(row["label"])
        values = tuple(int(row[k]) for k in ("tp", "fp", "fn"))
        check(j not in group and min(values) >= 0 and sum(values) <= int(folds[identity]["ntest"]),
              "invalid confusion counts")
        group[j] = values

    panels = indexed(data/"panels.csv", KEY[:3], 36)
    summary = indexed(data/"summary.csv", KEY[:3], 12)
    for name, spec in specs.items():
        n, d, labels = (int(spec[k]) for k in ("instances", "features", "labels"))
        k = 10 if labels <= 45 else 3
        all_rows, signatures = [], set()
        for plan, seed in PANELS:
            group = name, plan, str(seed)
            meta = audit.pop(group)
            numeric(meta, [x for x in meta if x in KEY[:2] or x.endswith("_sha256")])
            check((n, labels, k) == tuple(int(meta[j]) for j in ("n", "labels", "k")), "panel size")
            check(0 <= float(meta["max_metric_error"]) < 1e-12, "audit error")
            signatures.add(meta["fold_sha256"])
            for field in ["fold", *METHODS]:
                check(re.fullmatch("[a-f0-9]{64}", meta[field+"_sha256"]), "digest format")
            items, totals = [], {m: defaultdict(lambda: [0, 0, 0]) for m in METHODS}
            for i in range(1, k+1):
                identity = group+(str(i),)
                r, baseline = folds.pop(identity), br.pop(identity)
                validate_fold(r, strict)
                numeric(baseline, KEY[:2])
                for field, value in baseline.items():
                    if field not in KEY:
                        check(abs(float(value)-float(r["br_"+field])) < 1e-12, "BR log mismatch")
                test = n//k + int(i <= n % k)
                check((n-test, test, d, labels) == tuple(int(r[x]) for x in ("ntrain", "ntest", "d", "L")),
                      "fold size")
                support = None
                for method, prefix in METHODS.items():
                    conf = counts.pop((identity, method))
                    check(set(conf) == set(range(1, labels+1)), "incomplete label counts")
                    positives = {j: tp+fn for j, (tp, fp, fn) in conf.items()}
                    check(support is None or support == positives, "test positives inconsistent")
                    support = positives
                    check(sum(v == 0 for v in support.values()) == int(r["no_test_positives"]), "absent labels")
                    errors = [fp+fn for tp, fp, fn in conf.values()]
                    check(max(errors) <= test-int(r[prefix+"hits"]) <= sum(errors), "inconsistent exact hits")
                    check(abs(macro(conf)-float(r[prefix+"macro"])) < 1e-12, "Macro-F1 mismatch")
                    for j, values in conf.items():
                        for col, val in enumerate(values):
                            totals[method][j][col] += val
                items.append(r)
            for method, prefix in METHODS.items():
                hits = sum(int(r[prefix+"hits"]) for r in items)
                check(abs(hits/n-float(meta[method+"_pooled_exact"])) < 1e-12, "pooled exact")
                check(abs(macro(totals[method])-float(meta[method+"_pooled_macro"])) < 1e-12, "pooled Macro-F1")
                check(sum(tp+fn for tp, fp, fn in totals[method].values()) == int(spec["positives"]),
                      "total label positives")
            check_means(items, panels[group], refs[name])
            all_rows.extend(items)
        check(len(signatures) == len(PANELS), "repeated partition")
        check_means(all_rows, summary[name, "all", "all"], refs[name])
    check(not counts and not folds and not br and not audit, "unexpected records")
    for name, results in (("summary", summary), ("panels", panels)):
        passed = sum(int(r["enhanced_pass_"+m]) for r in results.values() for m in METRICS)
        print(name, "enhanced", passed, "of", 2*len(results))


def macro(counts):
    return fmean(2*tp/max(1, 2*tp+fp+fn) for tp, fp, fn in counts.values())


def check_means(items, r, refs):
    numeric(r, KEY[:3])
    check(len(items) == int(r["folds"]), "fold count")
    for name, prefix in METHODS.items():
        for metric in METRICS:
            value = fmean(float(x[prefix+metric]) for x in items)
            check(abs(value-float(r[name+"_"+metric])) < 1e-12, "mean score")
            target = float(refs[metric])
            check(target == float(r["target_"+metric]), "reference mismatch")
            check((value >= target) == int(r[name+"_pass_"+metric]), "reference comparison")
    for field, value in r.items():
        if field.startswith("mean_"):
            check(abs(fmean(float(x[field[5:]]) for x in items)-float(value)) < 1e-12, "mean diagnostic")


def check_synthetic(path):
    original = indexed(path/"artificial.csv", ("seed", "fold"), 50)
    controls = indexed(path/"controls.csv", ("seed", "fold", "method"), 300)
    replication = indexed(path/"replication.csv", ("seed", "fold", "alpha"), 100)
    keys = lambda seeds: {(str(s), str(i)) for s in seeds for i in range(1, 11)}
    check(set(original) == keys([1009, 2027, 4093, 8191, 16381]), "synthetic sample seeds")
    new = keys([12289, 24593, 49157, 98317, 196613])
    check(set(replication) == {(*k, a) for k in new for a in ("0.05", "0.01")}, "replication coverage")
    check(set(controls) == {(*k, str(i)) for k in original for i in range(1, 7)}, "control coverage")
    for table in (original, controls, replication):
        for r in table.values():
            numeric(r)
            check(all(0 <= float(r[m]) <= 1 for m in METRICS), "synthetic score")
    for identity, row in original.items():
        for m in METRICS:
            check(float(row["oracle_"+m]) == float(controls[identity+("6",)][m]), "oracle mismatch")
    results = [*original.values(), *(r for r in replication.values() if r["alpha"] == "0.05")]
    print("Synthetic means", *(fmean(float(r[k]) for r in results) for k in METRICS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="extracted validation directory")
    parser.add_argument("--strict-convergence", action="store_true", help="reject unresolved real-data fits")
    args = parser.parse_args()
    refs, specs = references(args.results/"targets.csv", args.results/"inputs.csv")
    check_real(args.results, refs, specs, args.strict_convergence)
    check_synthetic(args.results)
    print("PASS five-method fold statistics, count-derived Macro-F1 and table means.")


if __name__ == "__main__":
    main()
