"""Fit five L3Pilot intention models on the same Chinese driver sample."""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.model_selection import KFold
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor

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


def fit_ols(y, x):
    ols = sm.OLS(y, x).fit()
    robust = ols.get_robustcov_results(cov_type="HC3", use_t=True)
    ci = robust.conf_int()
    matrix = x.to_numpy()
    coefficients = pd.DataFrame({
        "term": x.columns,
        "coefficient": ols.params.to_numpy(),
        "hc3_se": robust.bse,
        "hc3_t": robust.tvalues,
        "hc3_p": robust.pvalues,
        "hc3_ci_low": ci[:, 0],
        "hc3_ci_high": ci[:, 1],
        "vif": [np.nan] + [variance_inflation_factor(matrix, i) for i in range(1, x.shape[1])],
    })
    stats = {
        "n": int(ols.nobs),
        "df_model": int(ols.df_model),
        "df_resid": int(ols.df_resid),
        "r2": ols.rsquared,
        "adj_r2": ols.rsquared_adj,
        "f": ols.fvalue,
        "f_p": ols.f_pvalue,
        "hc3_f": robust.fvalue,
        "hc3_f_p": robust.f_pvalue,
        "bp_p": het_breuschpagan(ols.resid, x)[1],
    }
    return ols, stats, coefficients


def out_of_fold(y, x, folds):
    prediction = np.empty(len(y))
    baseline = np.empty(len(y))
    for train, test in folds:
        y_train = y.iloc[train]
        baseline[test] = y_train.mean()
        ols = sm.OLS(y_train, x.iloc[train]).fit()
        prediction[test] = ols.predict(x.iloc[test])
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


def plot_diagnostics(task, label, y, ols, prediction):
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
    axes[0].scatter(ols.fittedvalues, ols.resid, s=10, alpha=0.28, color="#245786")
    axes[0].axhline(0, color="0.4", linewidth=1)
    axes[0].set(xlabel="In-sample fitted score", ylabel="Residual", title="OLS residuals")
    axes[1].plot(range(1, 6), summary["observed_mean"], "o-", label="Observed")
    axes[1].plot(range(1, 6), summary["predicted_mean"], "s--", label="Predicted")
    axes[1].set(xlabel="Prediction quintile (held out)", ylabel="Average score",
                title="Average intention by predicted quintile", xticks=range(1, 6))
    axes[1].legend()
    fig.savefig(OUT / f"{task}_diagnostics.png", dpi=160)
    plt.close(fig)


def main():
    raw = read_drivers()
    outcomes, predictors = design_matrices(raw)
    x = sm.add_constant(predictors, has_constant="add")
    folds = list(KFold(n_splits=5, shuffle=True, random_state=42).split(outcomes))
    OUT.mkdir(exist_ok=True)
    print(f"Adult licensed drivers: {len(raw)}. Shared complete cases: {len(outcomes)}.")
    metrics, coefficients = [], []
    for task, y in outcomes.items():
        ols, stats, coef = fit_ols(y, x)
        prediction, baseline = out_of_fold(y, x, folds)
        error_stats = prediction_metrics(y, prediction, baseline)
        metrics.append({
            "task": task, **stats, **error_stats, "score_mean": y.mean(),
            "rmse_reduction": 1 - error_stats["cv_rmse"] / error_stats["cv_baseline_rmse"],
            **{f"score_{score}_n": int(y.eq(score).sum()) for score in range(1, 6)},
        })
        coefficients.append(coef.assign(task=task))
        label = SCENARIOS[task][2] if task in SCENARIOS else "Overall L3"
        plot_diagnostics(task, label, y, ols, prediction)

    results = pd.DataFrame(metrics)
    results.to_csv(OUT / "metrics.csv", index=False)
    pd.concat(coefficients, ignore_index=True).to_csv(OUT / "coefficients.csv", index=False)
    print(results[["task", "n", "adj_r2", "f", "hc3_f_p", "cv_r2_train_mean",
                   "cv_rmse", "cv_baseline_rmse"]].to_string(index=False))


if __name__ == "__main__":
    main()
