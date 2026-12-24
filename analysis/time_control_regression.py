
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TIME_CONTROL_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "head_to_head_time_control_verified.csv"
)

RATINGS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "head_to_head_historical_ratings.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

EXPECTED_GAMES = 412


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def normalize_text(series):
    """Normalize text fields used for matching datasets."""
    return (
        series.fillna("")
        .astype(str)
        .str.strip()
        .str.casefold()
    )


def normalize_date(series):
    """Normalize dates to YYYY-MM-DD."""
    return pd.to_datetime(
        series,
        errors="coerce"
    ).dt.strftime("%Y-%m-%d").fillna("")


def classify_analysis_group(category):
    """
    Convert detailed verified event classifications
    into broader time-control groups.
    """

    category = str(category).strip()

    blitz_categories = {
        "Blitz (explicit)",
        "Likely blitz (Titled Tuesday)",
        "Likely blitz (clock label)",
    }

    bullet_categories = {
        "Bullet (explicit)",
        "Likely bullet (clock label)",
        "Likely bullet clock label",
    }

    rapid_categories = {
        "Rapid (explicit)",
        "Rapid (verified event format)",
    }

    uncertain_rapid_categories = {
        "Rapid-dominant (tiebreaks possible)",
        "Rapid-dominant tiebreaks possible",
        "Rapid-dominant (uncertain)",
    }

    mixed_categories = {
        "Mixed speed format",
        "Mixed rapid/blitz/Armageddon",
        "Mixed rapid/Armageddon",
        "Mixed format",
    }

    if category in blitz_categories:
        return "Blitz (inclusive)"

    if category in bullet_categories:
        return "Bullet (inclusive)"

    if category in rapid_categories:
        return "Rapid (verified)"

    if category in uncertain_rapid_categories:
        return "Rapid-dominant (uncertain)"

    if category in mixed_categories:
        return "Mixed format"

    return "Other / unclassified"


def assign_era(date_series):
    """Classify games into the project's three historical eras."""

    dates = pd.to_datetime(date_series, errors="coerce")
    years = dates.dt.year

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


def calculate_magnus_score(row):
    """Calculate Magnus's game score from his color and result."""

    result = str(row["result"]).strip()
    color = str(row["magnus_color"]).strip().capitalize()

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


def save_model_results(model, output_prefix):
    """Save model summary and coefficient table."""

    summary_path = OUTPUT_DIR / f"{output_prefix}_summary.txt"
    coefficients_path = OUTPUT_DIR / f"{output_prefix}_coefficients.csv"

    with open(summary_path, "w", encoding="utf-8") as file:
        file.write(model.summary().as_text())

    confidence_intervals = model.conf_int()

    coefficients = pd.DataFrame({
        "term": model.params.index,
        "coefficient": model.params.values,
        "standard_error": model.bse.values,
        "p_value": model.pvalues.values,
        "ci_lower": confidence_intervals.iloc[:, 0].values,
        "ci_upper": confidence_intervals.iloc[:, 1].values,
    })

    coefficients.to_csv(coefficients_path, index=False)

    print(f"Saved: {summary_path.name}")
    print(f"Saved: {coefficients_path.name}")


def fit_clustered_ols(data, formula, model_name):
    """Fit OLS with standard errors clustered by event."""

    model = smf.ols(
        formula=formula,
        data=data,
    ).fit(
        cov_type="cluster",
        cov_kwds={
            "groups": data["event"],
        },
    )

    print("\n" + "=" * 70)
    print(model_name)
    print("=" * 70)
    print(model.summary())

    return model


# ============================================================
# DATA LOADING AND VALIDATION
# ============================================================

def main():

    print("=" * 70)
    print("MAGNUS VS HIKARU: TIME-CONTROL REGRESSION")
    print("=" * 70)

    print("\nLoading datasets...")

    if not TIME_CONTROL_PATH.exists():
        raise FileNotFoundError(
            f"Missing time-control dataset:\n{TIME_CONTROL_PATH}"
        )

    if not RATINGS_PATH.exists():
        raise FileNotFoundError(
            f"Missing historical ratings dataset:\n{RATINGS_PATH}"
        )

    tc = pd.read_csv(TIME_CONTROL_PATH)
    ratings = pd.read_csv(RATINGS_PATH)

    print(f"Time-control records: {len(tc)}")
    print(f"Historical rating records: {len(ratings)}")

    # Required columns in the time-control dataset.
    tc_required = [
        "date",
        "event",
        "white",
        "black",
        "result",
        "verified_category",
    ]

    # Required columns in the historical ratings dataset.
    rating_required = [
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

    for column in tc_required:
        if column not in tc.columns:
            raise ValueError(
                f"Time-control dataset is missing column: {column}"
            )

    for column in rating_required:
        if column not in ratings.columns:
            raise ValueError(
                f"Historical ratings dataset is missing column: {column}"
            )

    if len(tc) != EXPECTED_GAMES:
        warnings.warn(
            f"Expected {EXPECTED_GAMES} time-control records, "
            f"but found {len(tc)}."
        )

    # ========================================================
    # CREATE BROAD TIME-CONTROL GROUPS
    # ========================================================

    print("\nCreating broad time-control groups...")

    tc["analysis_group"] = tc["verified_category"].apply(
        classify_analysis_group
    )

    print("\nTime-control group counts:")
    print(
        tc["analysis_group"]
        .value_counts(dropna=False)
        .to_string()
    )

    # ========================================================
    # PREPARE MERGE KEYS
    # ========================================================

    print("\nPreparing dataset merge...")

    key_columns = [
        "date",
        "event",
        "white",
        "black",
        "result",
    ]

    for dataframe in [tc, ratings]:
        dataframe["_date_key"] = normalize_date(dataframe["date"])
        dataframe["_event_key"] = normalize_text(dataframe["event"])
        dataframe["_white_key"] = normalize_text(dataframe["white"])
        dataframe["_black_key"] = normalize_text(dataframe["black"])
        dataframe["_result_key"] = normalize_text(dataframe["result"])

    merge_keys = [
        "_date_key",
        "_event_key",
        "_white_key",
        "_black_key",
        "_result_key",
    ]

    # ========================================================
    # HANDLE DUPLICATE RATING RECORDS
    # ========================================================

    rating_values = [
        "magnus_color",
        "magnus_elo",
        "hikaru_elo",
        "elo_difference",
    ]

    duplicate_mask = ratings.duplicated(
        subset=merge_keys,
        keep=False,
    )

    if duplicate_mask.any():

        duplicate_ratings = ratings.loc[
            duplicate_mask,
            merge_keys + rating_values,
        ]

        conflicts = (
            duplicate_ratings
            .groupby(merge_keys)[rating_values]
            .nunique(dropna=False)
        )

        conflicting_keys = conflicts[
            (conflicts > 1).any(axis=1)
        ]

        if len(conflicting_keys) > 0:
            raise ValueError(
                "Duplicate rating records contain conflicting values. "
                "Cannot safely merge the datasets."
            )

        before = len(ratings)

        ratings = ratings.drop_duplicates(
            subset=merge_keys,
            keep="first",
        ).copy()

        print(
            f"Removed {before - len(ratings)} duplicate rating rows "
            "with identical values."
        )

    # ========================================================
    # MERGE DATASETS
    # ========================================================

    rating_columns = merge_keys + rating_values

    merged = tc.merge(
        ratings[rating_columns],
        on=merge_keys,
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    unmatched = merged["_merge"] != "both"

    if unmatched.any():
        print("\nUnmatched games:")
        print(
            merged.loc[
                unmatched,
                ["date", "event", "white", "black", "result"],
            ].to_string(index=False)
        )

        raise ValueError(
            f"{unmatched.sum()} games could not be matched "
            "to their historical ratings."
        )

    merged = merged.drop(columns=["_merge"])

    if len(merged) != len(tc):
        raise ValueError(
            "The merge changed the number of time-control records."
        )

    print(f"\nSuccessfully merged games: {len(merged)}")

    if merged["magnus_color"].isna().any():
        raise ValueError("Some games are missing Magnus's color.")

    if merged[rating_values[1:]].isna().any().any():
        raise ValueError("Some games are missing historical Elo values.")

    # ========================================================
    # CREATE REGRESSION VARIABLES
    # ========================================================

    print("\nPreparing regression variables...")

    merged["era"] = assign_era(merged["date"])

    merged["elo_difference_100"] = (
        pd.to_numeric(
            merged["elo_difference"],
            errors="coerce",
        ) / 100
    )

    merged["magnus_color"] = (
        merged["magnus_color"]
        .astype(str)
        .str.strip()
        .str.capitalize()
    )

    merged["game_score"] = merged.apply(
        calculate_magnus_score,
        axis=1,
    )

    merged["event"] = merged["event"].astype(str)

    # Remove rows with invalid model variables.
    analysis = merged.dropna(
        subset=[
            "game_score",
            "era",
            "analysis_group",
            "magnus_color",
            "elo_difference_100",
            "event",
        ]
    ).copy()

    analysis = analysis[
        analysis["era"].isin(["Early", "Middle", "Recent"])
        & analysis["magnus_color"].isin(["White", "Black"])
    ].copy()

    print(f"Games available for regression: {len(analysis)}")

    if len(analysis) == 0:
        raise ValueError("No valid games remain for regression.")

    # Save merged analysis dataset.
    merged_path = OUTPUT_DIR / "time_control_regression_merged.csv"
    analysis.to_csv(merged_path, index=False)
    print(f"Saved merged dataset: {merged_path.name}")

    # ========================================================
    # DESCRIPTIVE RESULTS
    # ========================================================

    print("\n" + "=" * 70)
    print("DESCRIPTIVE TIME-CONTROL RESULTS")
    print("=" * 70)

    descriptive = (
        analysis
        .groupby("analysis_group")
        .agg(
            games=("game_score", "size"),
            events=("event", "nunique"),
            magnus_score=("game_score", "mean"),
            average_elo_difference=("elo_difference", "mean"),
        )
        .reset_index()
    )

    descriptive["magnus_score_percent"] = (
        descriptive["magnus_score"] * 100
    )

    descriptive = descriptive.drop(columns=["magnus_score"])

    print(
        descriptive.round(3).to_string(index=False)
    )

    descriptive_path = OUTPUT_DIR / "time_control_regression_descriptive.csv"
    descriptive.to_csv(descriptive_path, index=False)

    # ========================================================
    # MODEL 1: TIME CONTROL + ERA + COLOR
    # ========================================================

    print("\n\nFitting regression models...")

    reference_group = "Rapid (verified)"

    if reference_group not in analysis["analysis_group"].unique():
        raise ValueError(
            f"Reference group '{reference_group}' is missing. "
            "Check the verified time-control classifications."
        )

    formula_1 = (
        "game_score ~ "
        "C(analysis_group, Treatment(reference='Rapid (verified)')) "
        "+ C(era, Treatment(reference='Early')) "
        "+ C(magnus_color, Treatment(reference='Black'))"
    )

    model_1 = fit_clustered_ols(
        analysis,
        formula_1,
        "MODEL 1: TIME CONTROL, ERA, AND COLOR",
    )

    save_model_results(
        model_1,
        "time_control_model_1",
    )

    # ========================================================
    # MODEL 2: ADD HISTORICAL ELO DIFFERENCE
    # ========================================================

    formula_2 = formula_1 + " + elo_difference_100"

    model_2 = fit_clustered_ols(
        analysis,
        formula_2,
        "MODEL 2: ADDING HISTORICAL ELO DIFFERENCE",
    )

    save_model_results(
        model_2,
        "time_control_model_2",
    )

    # ========================================================
    # MODEL 3: STRICT CLASSIFICATION SENSITIVITY ANALYSIS
    # ========================================================

    strict_categories = [
        "Blitz (explicit)",
        "Bullet (explicit)",
        "Rapid (explicit)",
    ]

    strict = analysis[
        analysis["verified_category"].isin(strict_categories)
    ].copy()

    print("\nStrictly classified games:", len(strict))

    if (
        len(strict) > 0
        and strict["verified_category"].nunique() >= 2
        and strict["event"].nunique() >= 2
    ):

        formula_3 = (
            "game_score ~ "
            "C(verified_category, Treatment(reference='Rapid (explicit)')) "
            "+ C(era, Treatment(reference='Early')) "
            "+ C(magnus_color, Treatment(reference='Black')) "
            "+ elo_difference_100"
        )

        if "Rapid (explicit)" in strict["verified_category"].unique():

            model_3 = fit_clustered_ols(
                strict,
                formula_3,
                "MODEL 3: STRICT TIME-CONTROL CLASSIFICATIONS",
            )

            save_model_results(
                model_3,
                "time_control_model_3_strict",
            )

        else:
            print(
                "Skipping strict regression: "
                "Rapid (explicit) reference category is unavailable."
            )

    else:
        print(
            "Skipping strict regression: insufficient games, "
            "categories, or events."
        )

    # ========================================================
    # MODEL COMPARISON
    # ========================================================

    comparison = pd.DataFrame([
        {
            "model": "Model 1: Time control + era + color",
            "observations": int(model_1.nobs),
            "r_squared": model_1.rsquared,
            "adjusted_r_squared": model_1.rsquared_adj,
            "aic": model_1.aic,
            "bic": model_1.bic,
        },
        {
            "model": "Model 2: Adds Elo difference",
            "observations": int(model_2.nobs),
            "r_squared": model_2.rsquared,
            "adjusted_r_squared": model_2.rsquared_adj,
            "aic": model_2.aic,
            "bic": model_2.bic,
        },
    ])

    comparison_path = OUTPUT_DIR / "time_control_regression_comparison.csv"
    comparison.to_csv(comparison_path, index=False)

    print("\n" + "=" * 70)
    print("MODEL COMPARISON")
    print("=" * 70)
    print(comparison.round(4).to_string(index=False))

    # ========================================================
    # COMPLETION
    # ========================================================

    print("\n" + "=" * 70)
    print("TIME-CONTROL REGRESSION COMPLETED")
    print("=" * 70)

    print("\nOutput files saved in:")
    print(OUTPUT_DIR)

    print("\nGenerated files:")
    print("- time_control_regression_merged.csv")
    print("- time_control_regression_descriptive.csv")
    print("- time_control_model_1_summary.txt")
    print("- time_control_model_1_coefficients.csv")
    print("- time_control_model_2_summary.txt")
    print("- time_control_model_2_coefficients.csv")
    print("- time_control_model_3_strict_summary.txt (if estimable)")
    print("- time_control_model_3_strict_coefficients.csv (if estimable)")
    print("- time_control_regression_comparison.csv")


if __name__ == "__main__":
    main()
