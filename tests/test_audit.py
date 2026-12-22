"""Exercise the five-predictor audit against deliberate corruption of a tiny panel."""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import savemat

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"benchmarks"))
import audit
from check_archive import check_means


class AuditTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.name = "toy"
        self.plan, self.seed = "shuffle", 73
        self.y = np.tile([[1, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]], (3, 1)).astype(bool)
        self.k = 3
        n = len(self.y)
        self.fold = audit.reproduce_folds(self.y, self.plan, self.seed, self.k)
        self.ref = {"fold_sha256": audit.digest(self.fold)}
        self.data = dict(fold=self.fold, columns=np.arange(1, 4), evalMask=np.ones(n),
                         edges=np.repeat(np.array([[1, 3], [2, 3]])[:, :, None], self.k, axis=2))
        self.data["paper"] = np.roll(self.y, 1, axis=0)
        self.data["greedy"] = np.roll(self.y, 2, axis=0)
        self.data["br"] = np.roll(self.y, 3, axis=0)
        self.data["enhanced"] = self.y.copy()
        self.data["raw"] = self.y.copy()
        self.data["raw"][0] = False
        self.rows, self.br = [], {}
        for i in range(1, self.k+1):
            ix = self.fold == i
            train = self.y[~ix]
            constant = (train.all(0) | ~train.any(0)).sum()
            r = dict(dataset=self.name, plan=self.plan, seed=self.seed, fold=i, d=2, L=3,
                     ntrain=8, ntest=4, graph_exact=1, max_indegree=2, colliders=1, max_log_z=0,
                     min_log_gain=0, mean_log_gain=.01, constant=constant, converged=3-constant,
                     max_gradient=1e-6, cmi_pairs=6, cmi_capped=0, cmi_base_capped=0,
                     cmi_max_gradient=1e-5, nonempty_changes=int(ix[0]), graph_s=1,
                     nodes_s=1, aux_s=1, paper_audit_s=1, enhanced_audit_s=1,
                     greedy_changes=int((self.data["paper"][ix] != self.data["greedy"][ix]).any(1).sum()))
            for method, prefix in audit.METHODS.items():
                h = self.data["raw" if method == "enhanced_raw" else method][ix]
                match, f1, *_ = audit.score(self.y[ix], h)
                r[prefix+"exact"], r[prefix+"macro"] = match.mean(), f1.mean()
            b = dict(constant=constant, converged=3-constant, exact=r["br_exact"], macro=r["br_macro"],
                     max_gradient=1e-6, fit_s=1, predict_s=1)
            self.br[tuple(str(r[k]) for k in audit.KEY)] = b
            self.rows.append(r)

    def run_audit(self):
        stem = self.root/f"{self.plan}_{self.seed}_{self.name}"
        savemat(stem.with_suffix(".mat"), self.data)
        with stem.with_suffix(".csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)
        counts = []
        rows, meta = audit.audit_panel(self.root, self.y, 2, self.plan, self.seed, self.name,
                                      self.k, counts, self.br.copy(), self.ref, strict=True)
        return rows, meta, counts

    def test_accept_and_recheck_aggregate(self):
        rows, meta, counts = self.run_audit()
        self.assertEqual(meta["max_metric_error"], 0)
        self.assertEqual(len(counts), 45)
        refs = {"exact": .5, "macro": .3}
        agg = audit.aggregate(self.name, rows, refs)
        check_means(rows, agg, refs)
        agg["enhanced_pass_exact"] = 0
        with self.assertRaises(ValueError):
            check_means(rows, agg, refs)

    def test_reject_bad_records(self):
        for k, value in (("exact", "nan"), ("br_macro", "inf"), ("graph_s", -1),
                         ("cmi_base_capped", 1), ("cmi_max_gradient", .02),
                         ("max_gradient", .001), ("greedy_changes", 500), ("constant", 0),
                         ("graph_exact", 0), ("fold", 2), ("d", 0), ("ntrain", 4),
                         ("colliders", 0), ("nonempty_changes", 9)):
            with self.subTest(k=k), self.assertRaises(ValueError):
                original = self.rows[0][k]
                self.rows[0][k] = value
                try:
                    self.run_audit()
                finally:
                    self.rows[0][k] = original

    def test_reject_prediction_changes(self):
        for field in ("paper", "enhanced", "greedy", "raw", "br"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                h = self.data[field]
                original = h[0].copy()
                h[0] = ~self.y[0] if np.array_equal(h[0], self.y[0]) else self.y[0]
                try:
                    self.run_audit()
                finally:
                    h[0] = original
        self.data["br"][:] = False
        with self.assertRaisesRegex(ValueError, "degenerate"):
            self.run_audit()

    def test_reject_missing_or_changed_fold(self):
        self.ref["fold_sha256"] = "0"*64
        with self.assertRaisesRegex(ValueError, "reference"):
            self.run_audit()
        self.ref = None
        self.data["fold"] = 1 + self.fold % 3
        with self.assertRaisesRegex(ValueError, "split"):
            self.run_audit()
        self.data["fold"] = self.fold
        self.rows.pop()
        with self.assertRaisesRegex(ValueError, "missing"):
            self.run_audit()

    def test_reject_invalid_tree(self):
        self.data["edges"][:, :, 1] = [[1, 3], [3, 1]]
        with self.assertRaisesRegex(ValueError, "cycle"):
            self.run_audit()
        with self.assertRaises(ValueError):
            audit.check_tree(np.array([[2, 1], [3, 1], [4, 1], [5, 1]]), 5)

    def test_reject_missing_row(self):
        self.data["evalMask"][2] = np.nan
        with self.assertRaisesRegex(ValueError, "invalid array"):
            self.run_audit()
        self.data["evalMask"][2] = 0
        with self.assertRaisesRegex(ValueError, "missing"):
            self.run_audit()

    def test_reject_nonconvergence(self):
        self.rows[0].update(max_gradient=.01, converged=1)
        with self.assertRaisesRegex(ValueError, "unresolved"):
            self.run_audit()

    def test_reject_duplicate_key(self):
        p = self.root/"bad.csv"
        p.write_text("seed,fold\n4,1\n4,1\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            audit.indexed(p, ("seed", "fold"), 2)


if __name__ == "__main__":
    unittest.main()
