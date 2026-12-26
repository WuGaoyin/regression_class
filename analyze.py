"""Fit and validate the five-response L3Pilot regression."""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import f, t
from sklearn.model_selection import KFold
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor

from multivariate import fit_multivariate, joint_tests, pairwise_scenarios

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
L3_FILE = ROOT / "data/L3Pilot_Global_User_Acceptance_Survey_2nd_Phase.xlsx"
SCENARIOS = {
    "motorway": ("q16i.5", "q23i.5", "Motorway"),
    "traffic_jam": ("q17i.5", "q24i.5", "Traffic jam"),
    "urban": ("q18i.5", "q25i.5", "Urban"),
    "parking": ("q19i.5", "q26i.5", "Parking"),
}
PERSONALITY = {
    "extraversion": ("q8.6", "q8.1"),
    "agreeableness": ("q8.2", "q8.7"),
    "conscientiousness": ("q8.8", "q8.3"),
    "neuroticism": ("q8.9", "q8.4"),
    "openness": ("q8.10", "q8.5"),
}
EXPERIENCE = ("lka", "acc", "parking")


def valid_values(values, allowed):
    values = pd.to_numeric(values, errors="coerce")
    return values.where(values.isin(allowed))


def likert(values):
    return valid_values(values, range(1, 6))


def indicator_columns(values, levels, name):
    category = pd.Series(pd.Categorical(values, categories=levels), index=values.index)
    return pd.get_dummies(category, prefix=name, drop_first=True, dtype=float).where(category.notna())


def read_drivers():
    columns = {
        "userid", "country", "qstream", "q1_i", "q2_i", "q3_cn_i", "q4i", "q5", "q6",
        "q7_i", "q10", "q11", "q15.1",
    }
    columns.update(col for first, second, _ in SCENARIOS.values() for col in (first, second))
    columns.update(f"q8.{i}" for i in range(1, 11))
    columns.update(f"q9.{i}" for i in range(1, 9))
    columns.update(f"q{k}.{i}" for k in (21, 28) for i in range(1, 4))
    raw = pd.read_excel(L3_FILE, sheet_name="Daten", usecols=lambda col: col in columns)
    drivers = raw.loc[raw["country"].eq(6) & raw["q6"].eq(1) & raw["q1_i"].ge(18)]
    if drivers["userid"].isna().any() or not drivers["userid"].is_unique:
        raise ValueError("Each selected driver must have a unique respondent ID.")
    return drivers.set_index("userid")


def design_matrices(raw):
    stream_2 = raw["qstream"].map({1: 0, 2: 1})
    outcomes = pd.DataFrame({
        task: likert(raw[first].where(stream_2.eq(0), raw[second])).where(stream_2.notna())
        for task, (first, second, _) in SCENARIOS.items()
    })
    outcomes["overall_l3"] = likert(raw["q15.1"])

    predictors = pd.DataFrame({
        "age_per_10": (raw["q1_i"] - 40) / 10,
        "female": raw["q2_i"].map({1: 0, 2: 1}),
        "driving_enjoyment": raw[[f"q9.{i}" for i in range(1, 4)]].apply(likert).mean(
            axis=1, skipna=False
        ),
        "self_assessed_driving_risk": raw[[f"q9.{i}" for i in range(4, 9)]].apply(likert).mean(
            axis=1, skipna=False
        ),
    })
    for name, (positive, negative) in PERSONALITY.items():
        predictors[name] = (likert(raw[positive]) + 6 - likert(raw[negative])) / 2

    income = raw["q3_cn_i"].map({
        1: "low", 2: "low", 3: "low", 4: "low", 5: "middle", 6: "middle",
        7: "upper", 8: "upper", 9: "highest", 10: "highest",
    })
    education = raw["q4i"].map({
        1: "school", 2: "school", 3: "college_no_degree",
        4: "college", 5: "finished_studies",
    })
    children = raw["q5"].map({1: "0", 2: "1", 3: "2_or_more", 4: "2_or_more",
                              5: "2_or_more", 6: "2_or_more"})
    for values, levels, name in (
        (income, ["low", "middle", "upper", "highest"], "income"),
        (education, ["school", "college_no_degree", "college", "finished_studies"], "education"),
        (children, ["0", "1", "2_or_more"], "children"),
        (raw["q7_i"], list(range(1, 8)), "annual_mileage"),
    ):
        predictors = predictors.join(indicator_columns(values, levels, name))

    awareness = raw["q10"].map({1: 1, 2: 0})
    frequency = valid_values(raw["q11"], range(1, 5))
    predictors["heard_before"] = awareness
    # A skipped frequency response after no prior awareness represents no exposure.
    follows_news = frequency.ge(3).where(frequency.notna()).astype(float)
    predictors["follows_automation_news"] = follows_news.mask(frequency.isna() & awareness.eq(0), 0)
    for i, name in enumerate(EXPERIENCE, start=1):
        first = valid_values(raw[f"q21.{i}"], [1, 2, 3])
        second = valid_values(raw[f"q28.{i}"], [1, 2])
        experienced = first.where(stream_2.eq(0), second).where(stream_2.notna())
        predictors[f"experienced_{name}"] = experienced.eq(1).where(experienced.notna())

    complete = outcomes.notna().all(axis=1) & predictors.notna().all(axis=1)
    return outcomes.loc[complete], predictors.loc[complete].astype(float)


def response_summary(fit, y, x, vif):
    """Per-response inference from the joint fit and diagonal HC3 block."""
    task = y.name
    b = fit.beta[task]
    cov = fit.hc3.xs(task, level="task").xs(task, axis=1, level="task")
    se = np.sqrt(np.diag(cov))
    nu = fit.df_resid
    crit = t.ppf(0.975, nu)
    coefficients = pd.DataFrame({
        "term": x.columns, "coefficient": b.to_numpy(), "hc3_se": se,
        "hc3_t": b.to_numpy()/se, "hc3_p": 2*t.sf(np.abs(b/se), nu),
        "hc3_ci_low": b.to_numpy()-crit*se, "hc3_ci_high": b.to_numpy()+crit*se,
        "vif": vif,
    })
    e = fit.residuals[task]
    n, k = len(y), len(b)-1
    rss = e @ e
    tss = ((y-y.mean())**2).sum()
    classical_f = ((tss-rss)/k)/(rss/nu)
    slopes = b.drop("const")
    vcov = cov.loc[slopes.index, slopes.index]
    hc3_f = float(slopes @ np.linalg.solve(vcov, slopes))/k
    stats = {
        "n": n, "df_model": k, "df_resid": nu, "r2": 1-rss/tss,
        "adj_r2": 1-(rss/nu)/(tss/(n-1)),
        "f": classical_f, "f_p": f.sf(classical_f, k, nu),
        "hc3_f": hc3_f, "hc3_f_p": f.sf(hc3_f, k, nu),
        "bp_p": het_breuschpagan(e, x, robust=True)[1],
    }
    return stats, coefficients


def out_of_fold(y, x, folds):
    """Split by respondent and predict every response from a single matrix fit."""
    prediction = np.empty(y.shape)
    baseline = np.empty(y.shape)
    for train, test in folds:
        y_train = y.iloc[train]
        baseline[test] = y_train.mean(axis=0)
        beta, _, rank, _ = np.linalg.lstsq(x.iloc[train], y_train, rcond=None)
        if rank != x.shape[1]:
            raise ValueError("Training fold has a rank-deficient design.")
        prediction[test] = x.iloc[test].to_numpy() @ beta
    return prediction, baseline


def prediction_metrics(y, prediction, baseline):
    observed = y.to_numpy()
    error = observed - prediction
    baseline_mse = np.mean((observed - baseline) ** 2)
    mse = np.mean(error ** 2)
    return {
        "cv_r2_train_mean": 1 - mse / baseline_mse,
        "cv_rmse": np.sqrt(mse),
        "cv_mae": np.mean(np.abs(error)),
        "cv_baseline_rmse": np.sqrt(baseline_mse),
        "cv_error_within_one": np.mean(np.abs(error) <= 1),
        "cv_outside_range": np.mean((prediction < 1) | (prediction > 5)),
    }


def plot_diagnostics(task, label, y, residual, prediction):
    opinions = pd.DataFrame({
        "quintile": pd.qcut(prediction, 5, labels=range(1, 6)),
        "observed": y.to_numpy(),
        "predicted": prediction,
    })
    summary = opinions.groupby("quintile").agg(
        n=("observed", "size"), observed_mean=("observed", "mean"),
        predicted_mean=("predicted", "mean"), observed_sd=("observed", "std"),
    )
    summary.to_csv(OUT / f"{task}_validation_groups.csv")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), constrained_layout=True)
    fig.suptitle(f"{label} use intention")
    axes[0].scatter(y - residual, residual, s=10, alpha=0.28, color="#245786")
    axes[0].axhline(0, color="0.4", linewidth=1)
    axes[0].set(xlabel="In-sample fitted score", ylabel="Residual", title="OLS residuals")
    axes[1].plot(range(1, 6), summary["observed_mean"], "o-", label="Observed")
    axes[1].plot(range(1, 6), summary["predicted_mean"], "s--", label="Predicted")
    axes[1].set(xlabel="Prediction quintile (held out)", ylabel="Average score",
                title="Average intention by predicted quintile", xticks=range(1, 6))
    axes[1].legend()
    fig.savefig(OUT / f"{task}_diagnostics.png", dpi=160)
    plt.close(fig)


def plot_correlations(y, residuals):
    """Show paired ratings and fitted residuals on a single color scale."""
    labels = [SCENARIOS[c][2] if c in SCENARIOS else "Overall L3" for c in y]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.65), constrained_layout=True)
    for ax, values, title in zip(axes, (y, residuals), ("Observed ratings", "OLS residuals")):
        corr = values.corr().to_numpy()
        # Exclude the unit diagonal so that the off-diagonal range is readable.
        np.fill_diagonal(corr, np.nan)
        ax.imshow(corr, cmap="Blues", vmin=0, vmax=0.72)
        ax.set(xticks=range(len(labels)), yticks=range(len(labels)), title=title)
        ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.set_yticklabels(labels)
        ax.tick_params(length=0, pad=6)
        for (i, j), r in np.ndenumerate(corr):
            ax.text(j, i, "–" if i == j else f"{r:.3f}", ha="center", va="center",
                    color="white" if r >= 0.45 else "#12334a")
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.savefig(OUT / "correlations.png", dpi=170)
    plt.close(fig)


def main():
    raw = read_drivers()
    outcomes, predictors = design_matrices(raw)
    x = sm.add_constant(predictors, has_constant="add")
    folds = list(KFold(n_splits=5, shuffle=True, random_state=42).split(outcomes))
    OUT.mkdir(exist_ok=True)
    print(f"Adult licensed drivers: {len(raw)}. Shared complete cases: {len(outcomes)}.")
    fit = fit_multivariate(outcomes, x)
    terms = list(predictors.columns)
    scenarios = list(SCENARIOS)
    global_tests, term_tests = joint_tests(fit, terms, scenarios)
    pairs = pairwise_scenarios(fit, terms, scenarios)
    pred, baseline = out_of_fold(outcomes, x, folds)
    fit.beta.to_csv(OUT / "beta_matrix.csv", index_label="term")
    fit.hc3.to_csv(OUT / "hc3_covariance.csv")
    outcomes.corr().to_csv(OUT / "response_correlation.csv")
    fit.residuals.corr().to_csv(OUT / "residual_correlation.csv")
    (fit.residuals.T @ fit.residuals / fit.df_resid).to_csv(OUT / "residual_covariance.csv")
    global_tests.to_csv(OUT / "joint_tests.csv", index=False)
    term_tests.to_csv(OUT / "term_tests.csv", index=False)
    pairs.to_csv(OUT / "scenario_contrasts.csv", index=False)
    plot_correlations(outcomes, fit.residuals)
    print(global_tests.to_string(index=False))

    # Sensitivity analysis: adjust for survey stream but test only the original slopes.
    augmented = x.assign(stream2=raw.loc[x.index, "qstream"] - 1)
    adjusted = fit_multivariate(outcomes, augmented)
    stream_tests, _ = joint_tests(adjusted, terms, scenarios)
    stream_tests.to_csv(OUT / "stream_joint_tests.csv", index=False)

    vif = [np.nan] + [variance_inflation_factor(x.values, i) for i in range(1, x.shape[1])]
    metrics, coefficients = [], []
    for j, (task, y) in enumerate(outcomes.items()):
        stats, coef = response_summary(fit, y, x, vif)
        error_stats = prediction_metrics(y, pred[:, j], baseline[:, j])
        metrics.append({
            "task": task, **stats, **error_stats, "score_mean": y.mean(),
            "rmse_reduction": 1 - error_stats["cv_rmse"] / error_stats["cv_baseline_rmse"],
            **{f"score_{score}_n": int(y.eq(score).sum()) for score in range(1, 6)},
        })
        coefficients.append(coef.assign(task=task))
        label = SCENARIOS[task][2] if task in SCENARIOS else "Overall L3"
        plot_diagnostics(task, label, y, fit.residuals[task], pred[:, j])

    results = pd.DataFrame(metrics)
    results.to_csv(OUT / "metrics.csv", index=False)
    pd.concat(coefficients, ignore_index=True).to_csv(OUT / "coefficients.csv", index=False)
    print(results[["task", "n", "adj_r2", "hc3_f", "hc3_f_p", "cv_r2_train_mean",
                   "cv_rmse", "cv_baseline_rmse"]].to_string(index=False))


if __name__ == "__main__":
    main()
