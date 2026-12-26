"""Multivariate least squares with one independent row per respondent."""
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import chi2, t
from statsmodels.stats.multitest import multipletests


@dataclass
class MultiResponseFit:
    beta: pd.DataFrame
    residuals: pd.DataFrame
    hc3: pd.DataFrame
    df_resid: int

    def wald(self, terms, contrasts):
        """Test B[terms] @ contrasts.T = 0, with a chi-square reference."""
        rows = self.beta.index.get_indexer(terms)
        if (rows < 0).any():
            raise KeyError("Unknown coefficient in Wald test")
        q = self.beta.shape[1]
        indices = (rows[:, None] * q + np.arange(q)).ravel()
        # B is stacked term by term, keeping all responses of one term together.
        R = np.kron(np.eye(len(terms)), contrasts)
        differences = R @ self.beta.to_numpy()[rows].ravel()
        cov = R @ self.hc3.to_numpy()[np.ix_(indices, indices)] @ R.T
        df = len(differences)
        if np.linalg.matrix_rank(cov) != df:
            raise ValueError("Singular contrast covariance; check estimability.")
        stat = float(differences @ np.linalg.solve(cov, differences))
        return {"wald": stat, "df": df, "p": chi2.sf(stat, df)}


def fit_multivariate(y, x):
    """Fit all columns of y simultaneously. x must contain an intercept."""
    if not x.index.equals(y.index) or not x.index.is_unique:
        raise ValueError("Expect one matched row per respondent.")
    if not x.columns.is_unique or not y.columns.is_unique:
        raise ValueError("Term and outcome names must be unique.")
    X, Y = x.to_numpy(dtype=float), y.to_numpy(dtype=float)
    n, p = X.shape
    if not np.isfinite(X).all() or not np.isfinite(Y).all():
        raise ValueError("Use finite complete cases across all responses.")
    if n <= p or np.linalg.matrix_rank(X) < p:
        raise ValueError("Need full column rank and positive residual degrees of freedom.")
    A = np.linalg.pinv(X)
    B = A @ Y
    E = Y - X @ B
    h = np.einsum("ij,ji->i", X, A)
    if np.any(1 - h < 1e-12):
        raise ValueError("HC3 is undefined at unit leverage.")
    # Each row contributes a full p-by-q outer product. Cross-response blocks
    # retain the within-driver covariance even if variances differ by driver.
    scores = (A.T[:, :, None] * (E / (1 - h[:, None]))[:, None, :]).reshape(n, -1)
    labels = pd.MultiIndex.from_product([x.columns, y.columns], names=["term", "task"])
    return MultiResponseFit(
        beta=pd.DataFrame(B, index=x.columns, columns=y.columns),
        residuals=pd.DataFrame(E, index=y.index, columns=y.columns),
        hc3=pd.DataFrame(scores.T @ scores, index=labels, columns=labels),
        df_resid=n - p,
    )


def joint_tests(fit, terms, scenarios):
    """Holm adjustment is separate for each scope and type of null."""
    global_rows, term_rows = [], []
    tasks = fit.beta.columns
    for scope, names in (("all", tasks), ("scenarios", scenarios)):
        identity = np.eye(len(tasks))[[tasks.get_loc(name) for name in names]]
        for null, C in (("zero", identity), ("equal", identity[:-1] - identity[-1])):
            common = dict(scope=scope, null=null)
            global_rows.append({**common, **fit.wald(terms, C)})
            rows = [{**common, "term": term, **fit.wald([term], C)} for term in terms]
            adjusted = multipletests([r["p"] for r in rows], method="holm")[1]
            for r, p_adj in zip(rows, adjusted):
                term_rows.append({**r, "p_holm": p_adj})
    return pd.DataFrame(global_rows), pd.DataFrame(term_rows)


def pairwise_scenarios(fit, terms, scenarios):
    """Within-driver slope differences. Pointwise intervals, one Holm family."""
    rows = []
    crit = t.ppf(0.975, fit.df_resid)
    for left, right in combinations(scenarios, 2):
        for term in terms:
            a = fit.hc3.index.get_loc((term, left))
            b = fit.hc3.index.get_loc((term, right))
            v = fit.hc3.to_numpy()
            diff = fit.beta.at[term, left] - fit.beta.at[term, right]
            se = np.sqrt(v[a, a] + v[b, b] - 2 * v[a, b])
            rows.append(dict(left=left, right=right, term=term, difference=diff,
                             hc3_se=se, t=diff/se, p=2*t.sf(abs(diff/se), fit.df_resid),
                             ci_low=diff-crit*se, ci_high=diff+crit*se))
    pairs = pd.DataFrame(rows)
    pairs["p_holm"] = multipletests(pairs["p"], method="holm")[1]
    return pairs
