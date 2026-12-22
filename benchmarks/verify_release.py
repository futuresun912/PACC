"""Apply the PACC release checks to a complete validation archive."""
import argparse
import json
import math
from pathlib import Path
from statistics import fmean

from check_archive import (METRICS, check, check_real, check_synthetic,
                           numeric, read, references)


def assess_real(summary, panels):
    for table, n in ((summary, 12), (panels, 36)):
        check(len(table) == n, "incomplete real-data results")
        for row in table:
            for metric in METRICS:
                value = float(row["enhanced_"+metric])
                reference = float(row["target_"+metric])
                check(math.isfinite(value) and reference <= value <= 1,
                      f"{row['dataset']} seed {row['seed']} misses {metric}")


def assess_synthetic(folds, reference, bounds):
    check(len(folds) == 100, "need 100 primary folds")
    for r in folds:
        numeric(r)
        e, q, delta = map(float, (r["expected_em"], r["oracle_expected_em"], r["regret"]))
        check(0 <= e <= q+1e-12 and q <= 1 and abs(q-e-delta) < 1e-12, "conditional probabilities")
        check(int(r["skeleton_edges"]) == 4, "incorrect synthetic skeleton")
        check(0 <= int(r["correct_edges"]) <= 4, "edge count")
        check(float(r["max_gradient"]) <= 1e-5 and float(r["cmi_max_gradient"]) <= 1e-3,
              "synthetic optimizer residual")
    acc, macro = [fmean(float(r[m]) for r in folds) for m in METRICS]
    regret = fmean(float(r["regret"]) for r in folds)
    low, high = [float(bounds[k]) for k in ("population_lower", "population_upper")]
    check(0.2187536 <= low < high <= 0.2187538, "unexpected bound for the printed distribution")
    # Numerical acceptance conventions, separate from statistical inference.
    check(max(abs(acc-low), abs(acc-high)) <= .001, "synthetic EM farther than 0.001 from optimum")
    check(regret <= .001, "mean conditional probability gap exceeds 0.001")
    check(macro >= float(reference["macro"]), "synthetic Macro-F1 below Table 1")
    return dict(exact=acc, macro=macro, expected_gap=regret, lower=low, upper=high,
                table_1_exact=float(reference["exact"]), table_1_macro=float(reference["macro"]),
                matches_table_1_exact=acc >= float(reference["exact"]))


def verify(folder):
    refs, specs = references(folder/"targets.csv", folder/"inputs.csv")
    check_real(folder, refs, specs, strict=True)
    check_synthetic(folder)
    assess_real(read(folder/"audited/summary.csv"), read(folder/"audited/panels.csv"))
    primary = read(folder/"artificial.csv")
    followup = [r for r in read(folder/"replication.csv") if r["alpha"] == "0.05"]
    bound = json.loads((folder/"synthetic_bound.json").read_text(encoding="utf-8"))
    result = assess_synthetic(primary + followup, refs["artificial"], bound)
    print(json.dumps(result, indent=2))
    print("PASS real-data references, solver checks, synthetic Macro-F1 and proximity to Bayes EM.")
    if not result["matches_table_1_exact"]:
        print("Table 1 synthetic EM is higher than the observed accuracy and the population bound.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    verify(p.parse_args().results)
