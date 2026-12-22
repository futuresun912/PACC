"""The gate must never silently classify a rounded or missing score as a pass."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"benchmarks"))
from verify_release import assess_real, assess_synthetic


class ReleaseTest(unittest.TestCase):
    def test_real(self):
        valid = dict(dataset="fixture", seed="17", enhanced_exact=".51", target_exact=".51",
                     enhanced_macro=".65", target_macro=".65")
        assess_real([valid]*12, [valid]*36)
        for bad in [".50999", "nan", "inf"]:
            with self.assertRaises(ValueError):
                assess_real([valid]*12, [valid]*35+[dict(valid, enhanced_exact=bad)])
        with self.assertRaises(ValueError):
            assess_real([valid]*12, [valid]*35)

    def test_synthetic(self):
        row = dict(expected_em=".2186", oracle_expected_em=".2187", regret=".0001",
                   exact=".21865", macro=".57", skeleton_edges=4, correct_edges=3,
                   max_gradient=1e-6, cmi_max_gradient=1e-4)
        ref = dict(exact=".265", macro=".556")
        bounds = dict(population_lower=".218753607192", population_upper=".218753722591")
        result = assess_synthetic([row]*100, ref, bounds)
        self.assertFalse(result["matches_table_1_exact"])
        for changes in (dict(exact=".22"), dict(macro=".55599"), dict(regret=".002"),
                        dict(regret=".002", expected_em=".2167"), dict(cmi_max_gradient=".002")):
            with self.assertRaises(ValueError):
                assess_synthetic([dict(row, **changes)]*100, ref, bounds)


if __name__ == "__main__":
    unittest.main()
