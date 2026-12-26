"""Cross-check the joint estimator against independently fitted scalar models."""
import unittest

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.model_selection import KFold

from analyze import out_of_fold
from multivariate import fit_multivariate, joint_tests, pairwise_scenarios


class RegressionTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        n = 150
        self.x = sm.add_constant(pd.DataFrame(rng.normal(size=(n, 3)), columns=list("abc")))
        common = rng.normal(size=(n, 1)) * (1 + self.x.a.abs().values[:, None])
        y = self.x.values @ rng.normal(size=(4, 5)) + common + rng.normal(size=(n, 5))
        self.y = pd.DataFrame(y, columns=list("ABCDE"))
        self.fit = fit_multivariate(self.y, self.x)

    def test_hc3_marginals_and_paired_contrasts(self):
        for name in self.y:
            separate = sm.OLS(self.y[name], self.x).fit(cov_type="HC3")
            block = self.fit.hc3.xs(name, level="task").xs(name, level="task", axis=1)
            np.testing.assert_allclose(self.fit.beta[name], separate.params)
            np.testing.assert_allclose(block, separate.cov_params())
        terms = self.x.columns[1:]
        pairs = pairwise_scenarios(self.fit, terms, list("ABCD"))
        for (left, right), results in pairs.groupby(["left", "right"]):
            diff = sm.OLS(self.y[left] - self.y[right], self.x).fit(cov_type="HC3", use_t=True)
            np.testing.assert_allclose(results.difference, diff.params[terms])
            np.testing.assert_allclose(results.hc3_se, diff.bse[terms])
            np.testing.assert_allclose(results.p, diff.pvalues[terms])
        self.assertTrue((pairs.p_holm >= pairs.p).all())

    def test_joint_tests_reference_invariance(self):
        terms = self.x.columns[1:]
        global_tests, table = joint_tests(self.fit, terms, list("ABCD"))
        reversed_tests, reversed_table = joint_tests(self.fit, terms, list("DCBA"))
        np.testing.assert_equal(global_tests.df.to_numpy(), [15, 12, 12, 9])
        np.testing.assert_allclose(global_tests.wald, reversed_tests.wald)
        np.testing.assert_allclose(table.p_holm, reversed_table.p_holm)
        two, _ = joint_tests(self.fit, terms, ["A", "B"])
        direct = sm.OLS(self.y.A - self.y.B, self.x).fit(cov_type="HC3")
        self.assertAlmostEqual(two.wald.iloc[-1], direct.fvalue * len(terms))

    def test_predictions(self):
        folds = list(KFold(5, shuffle=True, random_state=42).split(self.x))
        pred, base = out_of_fold(self.y, self.x, folds)
        for train, test in folds:
            for j, col in enumerate(self.y):
                y = self.y[col].iloc[train]
                ols = sm.OLS(y, self.x.iloc[train]).fit()
                np.testing.assert_allclose(pred[test, j], ols.predict(self.x.iloc[test]))
                np.testing.assert_allclose(base[test, j], y.mean())

    def test_bad_design_or_alignment(self):
        with self.assertRaises(ValueError):
            fit_multivariate(self.y.iloc[::-1], self.x)
        with self.assertRaises(ValueError):
            fit_multivariate(self.y, self.x.assign(duplicate=self.x.a))


if __name__ == "__main__":
    unittest.main()
