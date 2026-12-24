
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from patsy import dmatrix
from scipy.stats import norm
from statsmodels.discrete.discrete_model import Logit, MNLogit


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT
    / "data"
    / "processed"
    / "time_control_ordinal_merged.csv"
)

OUTPUT_DIR = ROOT / "data" / "processed"

FORMULA = (
    "C(analysis_group, "
    "Treatment(reference='Rapid (verified)'))"
    " + C(era, Treatment(reference='Early'))"
    " + C(magnus_color, Treatment(reference='Black'))"
    " + elo_difference_100"
)

OUTCOME_NAMES = {
    0: "Hikaru win",
    1: "Draw",
    2: "Magnus win",
}


# ============================================================
# DATA LOADING
# ============================================================

def load_data():

    print("Loading merged regression dataset...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    data = pd.read_csv(DATA_PATH)

    required = [
        "game_score",
        "analysis_group",
        "era",
        "magnus_color",
        "elo_difference_100",
        "event",
    ]

    missing = [
        col for col in required
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    data = data.dropna(
        subset=required
    ).copy()

    data["game_score"] = pd.to_numeric(
        data["game_score"],
        errors="coerce",
    )

    data["elo_difference_100"] = pd.to_numeric(
        data["elo_difference_100"],
        errors="coerce",
    )

    data = data.dropna(
        subset=[
            "game_score",
            "elo_difference_100",
        ]
    ).copy()

    outcome_map = {
        0.0: 0,
        0.5: 1,
        1.0: 2,
    }

    data["outcome"] = data["game_score"].map(
        outcome_map
    )

    if data["outcome"].isna().any():
        raise ValueError(
            "Unexpected game_score values found."
        )

    data["outcome"] = data["outcome"].astype(int)
    data["event"] = data["event"].astype(str)

    if "Rapid (verified)" not in set(
        data["analysis_group"]
    ):
        raise ValueError(
            "Reference time-control group is missing."
        )

    if not data["outcome"].isin([0, 1, 2]).all():
        raise ValueError("Invalid outcome coding.")

    print("Games:", len(data))
    print("Events:", data["event"].nunique())

    print("\nOutcome distribution:")

    print(
        data["outcome"]
        .value_counts()
        .sort_index()
        .rename(index=OUTCOME_NAMES)
    )

    print("\nTime-control groups:")
    print(data["analysis_group"].value_counts())

    return data


# ============================================================
# DESIGN MATRIX
# ============================================================

def create_design_matrix(data):

    X = dmatrix(
        FORMULA,
        data,
        return_type="dataframe",
    )

    if "Intercept" in X.columns:
        X = X.drop(columns=["Intercept"])

    if X.isna().any().any():
        raise ValueError(
            "Missing values in regression design matrix."
        )

    return X


# ============================================================
# EVENT-CLUSTERED COVARIANCE
# ============================================================

def clustered_covariance(
    model,
    params,
    groups,
):

    """
    Event-clustered sandwich covariance.

    Uses:
    - Individual observation score contributions
    - Observed Hessian
    - Event-level score aggregation

    Parameter ordering must match model.score_obs().
    """

    params = np.asarray(params).reshape(-1)

    scores = np.asarray(
        model.score_obs(params)
    )

    hessian = np.asarray(
        model.hessian(params)
    )

    n, k = scores.shape

    if hessian.shape != (k, k):
        raise ValueError(
            "Hessian dimensions do not match score dimensions."
        )

    if len(groups) != n:
        raise ValueError(
            "Cluster labels do not match observation count."
        )

    bread = np.linalg.pinv(-hessian)

    group_values = np.asarray(groups)
    unique_groups = pd.unique(group_values)

    number_clusters = len(unique_groups)

    if number_clusters < 2:
        raise ValueError(
            "At least two event clusters are required."
        )

    meat = np.zeros((k, k))

    for group in unique_groups:

        mask = group_values == group

        cluster_score = scores[mask].sum(axis=0)

        meat += np.outer(
            cluster_score,
            cluster_score,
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
# COEFFICIENT TABLE
# ============================================================

def make_coefficient_table(
    terms,
    estimates,
    covariance,
):

    estimates = np.asarray(
        estimates
    ).reshape(-1)

    standard_errors = np.sqrt(
        np.maximum(
            np.diag(covariance),
            0,
        )
    )

    if len(terms) != len(estimates):
        raise ValueError(
            "Coefficient names and estimates do not match."
        )

    if len(standard_errors) != len(estimates):
        raise ValueError(
            "Standard errors and estimates do not match."
        )

    z_values = np.divide(
        estimates,
        standard_errors,
        out=np.full_like(
            estimates,
            np.nan,
            dtype=float,
        ),
        where=standard_errors > 0,
    )

    p_values = 2 * norm.sf(
        np.abs(z_values)
    )

    lower = estimates - 1.96 * standard_errors
    upper = estimates + 1.96 * standard_errors

    table = pd.DataFrame({
        "term": list(terms),
        "coefficient": estimates,
        "cluster_se": standard_errors,
        "z_value": z_values,
        "p_value": p_values,
        "ci_lower": lower,
        "ci_upper": upper,
    })

    table["odds_ratio"] = np.exp(
        table["coefficient"]
    )

    table["or_ci_lower"] = np.exp(
        table["ci_lower"]
    )

    table["or_ci_upper"] = np.exp(
        table["ci_upper"]
    )

    return table


# ============================================================
# PROPORTIONAL-ODDS DIAGNOSTIC
# ============================================================

def proportional_odds_diagnostic(data, X):

    print("\n" + "=" * 78)
    print("PROPORTIONAL-ODDS DIAGNOSTIC")
    print("=" * 78)

    print(
        "Comparing predictor coefficients across two "
        "binary outcome thresholds."
    )

    thresholds = [
        (
            0,
            "Draw or Magnus win vs Hikaru win",
        ),
        (
            1,
            "Magnus win vs draw or Hikaru win",
        ),
    ]

    y = data["outcome"].to_numpy()

    results = []

    for threshold, label in thresholds:

        binary_y = (
            y > threshold
        ).astype(int)

        model = Logit(
            binary_y,
            X,
        )

        result = model.fit(
            method="newton",
            maxiter=1000,
            disp=False,
        )

        converged = result.mle_retvals.get(
            "converged",
            False,
        )

        print(f"\n{label}")
        print("Converged:", converged)

        if not converged:
            warnings.warn(
                f"Threshold model did not converge: {label}"
            )

        covariance = clustered_covariance(
            model,
            result.params.to_numpy(),
            data["event"],
        )

        table = make_coefficient_table(
            result.params.index,
            result.params.to_numpy(),
            covariance,
        )

        table["threshold"] = label

        results.append(table)

        print(
            table[
                [
                    "term",
                    "coefficient",
                    "cluster_se",
                    "p_value",
                    "odds_ratio",
                    "or_ci_lower",
                    "or_ci_upper",
                ]
            ].round(4).to_string(index=False)
        )

    combined = pd.concat(
        results,
        ignore_index=True,
    )

    first_label = thresholds[0][1]
    second_label = thresholds[1][1]

    first = (
        combined[
            combined["threshold"] == first_label
        ]
        .set_index("term")
    )

    second = (
        combined[
            combined["threshold"] == second_label
        ]
        .set_index("term")
    )

    comparison = pd.DataFrame({
        "term": first.index,
        "threshold_1_coefficient": first["coefficient"].values,
        "threshold_2_coefficient": second.loc[
            first.index,
            "coefficient",
        ].values,
    })

    comparison["absolute_difference"] = np.abs(
        comparison["threshold_1_coefficient"]
        - comparison["threshold_2_coefficient"]
    )

    print("\n" + "-" * 78)
    print("COEFFICIENT DIFFERENCE DIAGNOSTIC")
    print("-" * 78)

    print(
        comparison.round(4).to_string(index=False)
    )

    print(
        "\nThis is a descriptive diagnostic, "
        "not a formal proportional-odds test."
    )

    return combined, comparison


# ============================================================
# MULTINOMIAL LOGISTIC REGRESSION
# ============================================================

def run_multinomial_model(data, X):

    print("\n" + "=" * 78)
    print("MULTINOMIAL LOGISTIC REGRESSION")
    print("=" * 78)

    print("Reference outcome: Hikaru win")

    print(
        "Comparisons: Draw vs Hikaru win; "
        "Magnus win vs Hikaru win."
    )

    y = data["outcome"].to_numpy()

    model = MNLogit(
        y,
        X,
    )

    result = model.fit(
        method="newton",
        maxiter=2000,
        disp=False,
    )

    converged = result.mle_retvals.get(
        "converged",
        False,
    )

    print("\nModel converged:", converged)

    if not converged:
        warnings.warn(
            "Multinomial model did not converge."
        )

    print("Observations:", int(result.nobs))
    print("Events:", data["event"].nunique())
    print("Log likelihood:", round(result.llf, 4))
    print("AIC:", round(result.aic, 4))
    print("BIC:", round(result.bic, 4))

    params = result.params

    # CRITICAL FIX:
    # MNLogit parameter arrays are ordered by predictor rows
    # and outcome-category columns.
    #
    # score_obs() uses column-major vectorization.
    # Therefore flatten parameters in Fortran order.

    flat_params = params.to_numpy().reshape(
        -1,
        order="F",
    )

    covariance = clustered_covariance(
        model,
        flat_params,
        data["event"],
    )

    number_predictors, number_categories = params.shape

    if number_categories != 2:
        raise ValueError(
            "Expected exactly two non-reference outcome categories."
        )

    all_rows = []

    comparisons = [
        (0, "Draw vs Hikaru win"),
        (1, "Magnus win vs Hikaru win"),
    ]

    for category_column, outcome_name in comparisons:

        estimates = params.iloc[
            :,
            category_column,
        ].to_numpy()

        start = (
            category_column
            * number_predictors
        )

        end = start + number_predictors

        category_covariance = covariance[
            start:end,
            start:end,
        ]

        table = make_coefficient_table(
            params.index,
            estimates,
            category_covariance,
        )

        table["comparison"] = outcome_name

        all_rows.append(table)

    coefficients = pd.concat(
        all_rows,
        ignore_index=True,
    )

    print("\nEvent-clustered coefficient results:")

    print(
        coefficients[
            [
                "comparison",
                "term",
                "coefficient",
                "cluster_se",
                "p_value",
                "odds_ratio",
                "or_ci_lower",
                "or_ci_upper",
            ]
        ].round(4).to_string(index=False)
    )

    return result, coefficients


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 78)
    print("MAGNUS VS HIKARU: MULTINOMIAL ROBUSTNESS ANALYSIS")
    print("=" * 78)

    data = load_data()

    X = create_design_matrix(data)

    # Proportional-odds diagnostic.
    threshold_results, threshold_comparison = (
        proportional_odds_diagnostic(
            data,
            X,
        )
    )

    # Multinomial regression.
    multinomial_result, multinomial_coefficients = (
        run_multinomial_model(
            data,
            X,
        )
    )

    # Save proportional-odds results.
    threshold_results.to_csv(
        OUTPUT_DIR
        / "proportional_odds_threshold_results.csv",
        index=False,
    )

    threshold_comparison.to_csv(
        OUTPUT_DIR
        / "proportional_odds_coefficient_comparison.csv",
        index=False,
    )

    # Save multinomial coefficients.
    multinomial_coefficients.to_csv(
        OUTPUT_DIR
        / "multinomial_regression_coefficients.csv",
        index=False,
    )

    # Save model summary.
    model_summary = pd.DataFrame([
        {
            "model": "Multinomial logistic regression",
            "observations": int(multinomial_result.nobs),
            "log_likelihood": multinomial_result.llf,
            "aic": multinomial_result.aic,
            "bic": multinomial_result.bic,
            "events": data["event"].nunique(),
            "converged": multinomial_result.mle_retvals.get(
                "converged",
                False,
            ),
        }
    ])

    model_summary.to_csv(
        OUTPUT_DIR
        / "multinomial_regression_summary.csv",
        index=False,
    )

    print("\n" + "=" * 78)
    print("ANALYSIS COMPLETED")
    print("=" * 78)

    print("\nGenerated files:")

    print(
        "- proportional_odds_threshold_results.csv"
    )

    print(
        "- proportional_odds_coefficient_comparison.csv"
    )

    print(
        "- multinomial_regression_coefficients.csv"
    )

    print(
        "- multinomial_regression_summary.csv"
    )

    print("\nOutput directory:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
