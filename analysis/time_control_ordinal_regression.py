
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm
from patsy import dmatrix
from statsmodels.miscmodels.ordinal_model import OrderedModel


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

TC_PATH = ROOT / "data" / "processed" / (
    "head_to_head_time_control_verified.csv"
)

RATINGS_PATH = ROOT / "data" / "processed" / (
    "head_to_head_historical_ratings.csv"
)

OUTPUT_DIR = ROOT / "data" / "processed"

OUTCOME_LABELS = [
    "Hikaru win",
    "Draw",
    "Magnus win",
]


# ============================================================
# DATA PREPARATION
# ============================================================

def normalize_text(series):
    return (
        series.fillna("")
        .astype(str)
        .str.strip()
        .str.casefold()
    )


def normalize_date(series):
    return (
        pd.to_datetime(series, errors="coerce")
        .dt.strftime("%Y-%m-%d")
        .fillna("")
    )


def classify_analysis_group(category):

    category = str(category).strip()

    if category in {
        "Blitz (explicit)",
        "Likely blitz (Titled Tuesday)",
        "Likely blitz (clock label)",
    }:
        return "Blitz (inclusive)"

    if category in {
        "Bullet (explicit)",
        "Likely bullet (clock label)",
        "Likely bullet clock label",
    }:
        return "Bullet (inclusive)"

    if category in {
        "Rapid (explicit)",
        "Rapid (verified event format)",
    }:
        return "Rapid (verified)"

    if category in {
        "Rapid-dominant (tiebreaks possible)",
        "Rapid-dominant tiebreaks possible",
        "Rapid-dominant (uncertain)",
    }:
        return "Rapid-dominant (uncertain)"

    if category in {
        "Mixed speed format",
        "Mixed rapid/blitz/Armageddon",
        "Mixed rapid/Armageddon",
        "Mixed format",
    }:
        return "Mixed format"

    return "Other / unclassified"


def assign_era(date_series):

    years = pd.to_datetime(
        date_series,
        errors="coerce"
    ).dt.year

    return pd.Series(
        np.select(
            [
                years.between(2005, 2015),
                years.between(2016, 2020),
                years.between(2021, 2026),
            ],
            [
                "Early",
                "Middle",
                "Recent",
            ],
            default="Unknown",
        ),
        index=date_series.index,
    )


def prepare_data():

    print("Loading datasets...")

    if not TC_PATH.exists():
        raise FileNotFoundError(TC_PATH)

    if not RATINGS_PATH.exists():
        raise FileNotFoundError(RATINGS_PATH)

    tc = pd.read_csv(TC_PATH)
    ratings = pd.read_csv(RATINGS_PATH)

    print("Time-control records:", len(tc))
    print("Rating records:", len(ratings))

    required_tc = [
        "date",
        "event",
        "white",
        "black",
        "result",
        "verified_category",
    ]

    required_ratings = [
        "date",
        "event",
        "white",
        "black",
        "result",
        "magnus_color",
        "magnus_elo",
        "hikaru_elo",
        "elo_difference",
    ]

    for col in required_tc:
        if col not in tc.columns:
            raise ValueError(
                f"Missing time-control column: {col}"
            )

    for col in required_ratings:
        if col not in ratings.columns:
            raise ValueError(
                f"Missing rating column: {col}"
            )

    # Create broad groups.
    tc["analysis_group"] = (
        tc["verified_category"].apply(
            classify_analysis_group
        )
    )

    # Create normalized merge keys.
    for df in [tc, ratings]:

        df["_date_key"] = normalize_date(df["date"])
        df["_event_key"] = normalize_text(df["event"])
        df["_white_key"] = normalize_text(df["white"])
        df["_black_key"] = normalize_text(df["black"])
        df["_result_key"] = normalize_text(df["result"])

    keys = [
        "_date_key",
        "_event_key",
        "_white_key",
        "_black_key",
        "_result_key",
    ]

    rating_columns = [
        "magnus_color",
        "magnus_elo",
        "hikaru_elo",
        "elo_difference",
    ]

    # Check duplicate rating keys for conflicts.
    duplicates = ratings.duplicated(
        subset=keys,
        keep=False,
    )

    if duplicates.any():

        repeated = ratings.loc[
            duplicates,
            keys + rating_columns,
        ]

        conflicts = (
            repeated.groupby(keys)[rating_columns]
            .nunique(dropna=False)
        )

        conflicting = conflicts[
            (conflicts > 1).any(axis=1)
        ]

        if len(conflicting):
            raise ValueError(
                "Conflicting duplicate historical rating records."
            )

        before = len(ratings)

        ratings = ratings.drop_duplicates(
            subset=keys,
            keep="first",
        ).copy()

        print(
            "Identical duplicate rating rows removed:",
            before - len(ratings),
        )

    # Merge.
    data = tc.merge(
        ratings[keys + rating_columns],
        on=keys,
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    unmatched = data["_merge"] != "both"

    if unmatched.any():
        raise ValueError(
            f"{unmatched.sum()} games failed to match historical ratings."
        )

    data.drop(columns="_merge", inplace=True)

    if len(data) != len(tc):
        raise ValueError("Unexpected change in game count after merge.")

    if data[rating_columns].isna().any().any():
        raise ValueError("Missing historical rating information.")

    # Prepare predictors.
    data["era"] = assign_era(data["date"])

    data["magnus_color"] = (
        data["magnus_color"]
        .astype(str)
        .str.strip()
        .str.capitalize()
    )

    data["elo_difference_100"] = (
        pd.to_numeric(
            data["elo_difference"],
            errors="coerce",
        ) / 100
    )

    # Ordered outcome:
    # 0 = Hikaru win
    # 0.5 = draw
    # 1 = Magnus win
    def get_score(row):

        result = str(row["result"]).strip()
        color = row["magnus_color"]

        if result == "1/2-1/2":
            return 0.5

        if color == "White":

            if result == "1-0":
                return 1.0

            if result == "0-1":
                return 0.0

        elif color == "Black":

            if result == "0-1":
                return 1.0

            if result == "1-0":
                return 0.0

        return np.nan

    data["game_score"] = data.apply(
        get_score,
        axis=1,
    )

    data = data.dropna(
        subset=[
            "game_score",
            "analysis_group",
            "era",
            "magnus_color",
            "elo_difference_100",
            "event",
        ]
    ).copy()

    data = data[
        data["era"].isin(
            ["Early", "Middle", "Recent"]
        )
        & data["magnus_color"].isin(
            ["White", "Black"]
        )
    ].copy()

    # Create ordered categorical outcome.
    data["outcome"] = pd.Categorical(
        data["game_score"],
        categories=[0.0, 0.5, 1.0],
        ordered=True,
    )

    data["event"] = data["event"].astype(str)

    print("\nGames prepared:", len(data))

    print("\nOutcome counts:")

    print(
        data["game_score"]
        .value_counts()
        .sort_index()
        .rename(
            index={
                0.0: "Hikaru wins",
                0.5: "Draws",
                1.0: "Magnus wins",
            }
        )
    )

    print("\nTime-control group counts:")
    print(data["analysis_group"].value_counts())

    return data


# ============================================================
# CLUSTER-ROBUST COVARIANCE
# ============================================================

def clustered_covariance(model, params, groups):

    """
    Calculate event-clustered sandwich covariance.

    Uses the individual observation score contributions
    and aggregates them by event.
    """

    scores = np.asarray(
        model.score_obs(params)
    )

    hessian = np.asarray(
        model.hessian(params)
    )

    n, k = scores.shape

    bread = np.linalg.pinv(-hessian)

    group_series = pd.Series(
        np.asarray(groups)
    )

    meat = np.zeros((k, k))

    for group in group_series.unique():

        mask = (
            group_series.to_numpy() == group
        )

        cluster_score = scores[mask].sum(axis=0)

        meat += np.outer(
            cluster_score,
            cluster_score,
        )

    number_clusters = group_series.nunique()

    if number_clusters <= 1:
        raise ValueError(
            "At least two event clusters are required."
        )

    correction = (
        number_clusters / (number_clusters - 1)
    ) * (
        (n - 1) / max(n - k, 1)
    )

    covariance = (
        correction
        * bread
        @ meat
        @ bread
    )

    return covariance


# ============================================================
# MODEL FITTING
# ============================================================

def run_model(data, model_name, include_elo=True):

    print("\n" + "=" * 75)
    print(model_name)
    print("=" * 75)

    formula = (
        "C(analysis_group, "
        "Treatment(reference='Rapid (verified)')) "
        "+ C(era, Treatment(reference='Early')) "
        "+ C(magnus_color, Treatment(reference='Black'))"
    )

    if include_elo:
        formula += " + elo_difference_100"

    # OrderedModel must not contain an intercept.
    X = dmatrix(
        formula,
        data,
        return_type="dataframe",
    )

    if "Intercept" in X.columns:
        X = X.drop(columns=["Intercept"])

    # Ensure the reference category is present.
    if (
        "analysis_group" not in data.columns
        or "Rapid (verified)" not in set(data["analysis_group"])
    ):
        raise ValueError(
            "Rapid (verified) reference category is missing."
        )

    # Fit ordered logistic model.
    model = OrderedModel(
        data["outcome"],
        X,
        distr="logit",
    )

    result = model.fit(
        method="bfgs",
        maxiter=2000,
        disp=False,
    )

    if not result.mle_retvals.get("converged", False):
        warnings.warn(
            "Model did not report convergence. "
            "Interpret estimates cautiously."
        )

    print("\nModel converged:",
          result.mle_retvals.get("converged", False))

    print("Observations:", int(result.nobs))
    print("Events:", data["event"].nunique())
    print("Log likelihood:", round(result.llf, 4))
    print("AIC:", round(result.aic, 4))
    print("BIC:", round(result.bic, 4))

    # Event-clustered standard errors.
    covariance = clustered_covariance(
        model,
        result.params.to_numpy(),
        data["event"],
    )

    standard_errors = np.sqrt(
        np.maximum(np.diag(covariance), 0)
    )

    estimates = result.params.to_numpy()

    z_values = estimates / standard_errors

    p_values = 2 * norm.sf(
        np.abs(z_values)
    )

    lower = estimates - 1.96 * standard_errors
    upper = estimates + 1.96 * standard_errors

    coefficient_table = pd.DataFrame({
        "term": result.params.index,
        "coefficient": estimates,
        "cluster_standard_error": standard_errors,
        "z_value": z_values,
        "p_value": p_values,
        "ci_lower": lower,
        "ci_upper": upper,
    })

    # Exponentiate predictor coefficients.
    # Threshold parameters are not odds ratios.
    coefficient_table["odds_ratio"] = np.nan
    coefficient_table["or_ci_lower"] = np.nan
    coefficient_table["or_ci_upper"] = np.nan

    threshold_terms = [
        "0.0/0.5",
        "0.5/1.0",
    ]

    predictor_mask = ~coefficient_table["term"].isin(
        threshold_terms
    )

    coefficient_table.loc[
        predictor_mask,
        "odds_ratio",
    ] = np.exp(
        coefficient_table.loc[
            predictor_mask,
            "coefficient",
        ]
    )

    coefficient_table.loc[
        predictor_mask,
        "or_ci_lower",
    ] = np.exp(
        coefficient_table.loc[
            predictor_mask,
            "ci_lower",
        ]
    )

    coefficient_table.loc[
        predictor_mask,
        "or_ci_upper",
    ] = np.exp(
        coefficient_table.loc[
            predictor_mask,
            "ci_upper",
        ]
    )

    print("\nEvent-clustered coefficient results:")
    print(
        coefficient_table.round(4).to_string(index=False)
    )

    return result, coefficient_table


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("MAGNUS VS HIKARU: ORDINAL LOGISTIC REGRESSION")
    print("=" * 75)

    data = prepare_data()

    # Save analysis dataset.
    data.to_csv(
        OUTPUT_DIR / "time_control_ordinal_merged.csv",
        index=False,
    )

    # Model 1: time control, era, and color.
    model_1, coefficients_1 = run_model(
        data,
        "MODEL 1: TIME CONTROL + ERA + COLOR",
        include_elo=False,
    )

    # Model 2: add Elo difference.
    model_2, coefficients_2 = run_model(
        data,
        "MODEL 2: ADD HISTORICAL ELO DIFFERENCE",
        include_elo=True,
    )

    # Save model outputs.
    coefficients_1.to_csv(
        OUTPUT_DIR / "ordinal_model_1_coefficients.csv",
        index=False,
    )

    coefficients_2.to_csv(
        OUTPUT_DIR / "ordinal_model_2_coefficients.csv",
        index=False,
    )

    # Model comparison.
    comparison = pd.DataFrame([
        {
            "model": "Ordinal Model 1: Time control + era + color",
            "observations": int(model_1.nobs),
            "log_likelihood": model_1.llf,
            "aic": model_1.aic,
            "bic": model_1.bic,
        },
        {
            "model": "Ordinal Model 2: Adds Elo difference",
            "observations": int(model_2.nobs),
            "log_likelihood": model_2.llf,
            "aic": model_2.aic,
            "bic": model_2.bic,
        },
    ])

    comparison.to_csv(
        OUTPUT_DIR / "ordinal_model_comparison.csv",
        index=False,
    )

    print("\n" + "=" * 75)
    print("ORDINAL MODEL COMPARISON")
    print("=" * 75)

    print(comparison.round(4).to_string(index=False))

    print("\n" + "=" * 75)
    print("ORDINAL REGRESSION COMPLETED")
    print("=" * 75)

    print("\nFiles saved in:")
    print(OUTPUT_DIR)

    print("\nGenerated files:")
    print("- time_control_ordinal_merged.csv")
    print("- ordinal_model_1_coefficients.csv")
    print("- ordinal_model_2_coefficients.csv")
    print("- ordinal_model_comparison.csv")


if __name__ == "__main__":
    main()
