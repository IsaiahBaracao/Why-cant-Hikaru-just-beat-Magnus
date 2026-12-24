
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from patsy import dmatrix, build_design_matrices
from scipy.stats import chi2, norm
from statsmodels.discrete.discrete_model import MNLogit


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

BASE_FORMULA = (
    "C(analysis_group, "
    "Treatment(reference='Rapid (verified)'))"
    " + C(era, Treatment(reference='Early'))"
    " + C(magnus_color, Treatment(reference='Black'))"
    " + elo_difference_100"
)

INTERACTION_FORMULA = (
    "C(analysis_group, "
    "Treatment(reference='Rapid (verified)'))"
    " * C(magnus_color, "
    "Treatment(reference='Black'))"
    " + C(era, Treatment(reference='Early'))"
    " + elo_difference_100"
)


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("Loading regression dataset...")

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
            "Unexpected game_score values."
        )

    data["outcome"] = data["outcome"].astype(int)
    data["event"] = data["event"].astype(str)

    if "Rapid (verified)" not in set(
        data["analysis_group"]
    ):
        raise ValueError(
            "Rapid (verified) reference group missing."
        )

    if not set(data["magnus_color"]).issubset(
        {"White", "Black"}
    ):
        raise ValueError(
            "Unexpected Magnus color values."
        )

    print("Games:", len(data))
    print("Events:", data["event"].nunique())

    print("\nOutcome distribution:")

    print(
        data["outcome"]
        .value_counts()
        .sort_index()
        .rename(index={
            0: "Hikaru win",
            1: "Draw",
            2: "Magnus win",
        })
    )

    print("\nTime-control groups:")
    print(data["analysis_group"].value_counts())

    print("\nMagnus color:")
    print(data["magnus_color"].value_counts())

    return data


# ============================================================
# DESIGN MATRIX
# ============================================================

def create_design_matrix(data, formula):

    matrix = dmatrix(
        formula,
        data,
        return_type="matrix",
    )

    # Preserve Patsy's design information for predictions.
    design_info = matrix.design_info

    X = pd.DataFrame(
        np.asarray(matrix),
        columns=design_info.column_names,
        index=data.index,
    )

    if "Intercept" in X.columns:
        X = X.drop(columns=["Intercept"])

    return X, design_info


# ============================================================
# EVENT-CLUSTERED COVARIANCE
# ============================================================

def clustered_covariance(model, flat_params, groups):

    flat_params = np.asarray(
        flat_params
    ).reshape(-1)

    scores = np.asarray(
        model.score_obs(flat_params)
    )

    hessian = np.asarray(
        model.hessian(flat_params)
    )

    n, k = scores.shape

    if hessian.shape != (k, k):
        raise ValueError(
            "Hessian dimensions do not match score dimensions."
        )

    group_values = np.asarray(groups)

    if len(group_values) != n:
        raise ValueError(
            "Cluster labels do not match observations."
        )

    unique_groups = pd.unique(group_values)
    number_clusters = len(unique_groups)

    if number_clusters < 2:
        raise ValueError(
            "At least two event clusters are required."
        )

    bread = np.linalg.pinv(-hessian)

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
# FIT MULTINOMIAL MODEL
# ============================================================

def fit_multinomial(data, X, model_name):

    print(f"\nFitting {model_name}...")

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

    print("Converged:", converged)

    if not converged:
        warnings.warn(
            f"{model_name} did not converge."
        )

    print("Log likelihood:", round(result.llf, 4))
    print("AIC:", round(result.aic, 4))
    print("BIC:", round(result.bic, 4))
    print("Observations:", int(result.nobs))

    return model, result


# ============================================================
# ADDITIVE VS INTERACTION MODEL
# ============================================================

def compare_models(
    base_result,
    interaction_result,
):

    print("\n" + "=" * 78)
    print("ADDITIVE VS INTERACTION MODEL")
    print("=" * 78)

    lr_stat = 2 * (
        interaction_result.llf
        - base_result.llf
    )

    df_difference = (
        interaction_result.params.size
        - base_result.params.size
    )

    if df_difference <= 0:
        raise ValueError(
            "Interaction model is not larger than base model."
        )

    lr_p = chi2.sf(
        lr_stat,
        df_difference,
    )

    comparison = pd.DataFrame([
        {
            "model": "Additive",
            "log_likelihood": base_result.llf,
            "aic": base_result.aic,
            "bic": base_result.bic,
            "parameters": base_result.params.size,
        },
        {
            "model": "Time-control x color interaction",
            "log_likelihood": interaction_result.llf,
            "aic": interaction_result.aic,
            "bic": interaction_result.bic,
            "parameters": interaction_result.params.size,
        },
    ])

    print(
        comparison.round(4).to_string(index=False)
    )

    print("\nLikelihood-ratio test:")
    print("LR statistic:", round(lr_stat, 4))
    print("Degrees of freedom:", df_difference)
    print("p-value:", round(lr_p, 6))

    print(
        "\nNote: The likelihood-ratio test uses "
        "the ordinary model likelihood, not "
        "event-clustered inference."
    )

    return comparison, lr_stat, df_difference, lr_p


# ============================================================
# INTERACTION COEFFICIENTS AND JOINT WALD TEST
# ============================================================

def analyze_interactions(
    data,
    X,
    model,
    result,
):

    print("\n" + "=" * 78)
    print("INTERACTION COEFFICIENTS")
    print("=" * 78)

    params = result.params

    interaction_columns = [
        i
        for i, column in enumerate(X.columns)
        if ":" in column
    ]

    if not interaction_columns:
        raise ValueError(
            "No interaction terms found."
        )

    print("\nInteraction terms:")

    for index in interaction_columns:
        print("-", X.columns[index])

    # MNLogit requires column-major parameter ordering.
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

    comparison_names = [
        "Draw vs Hikaru win",
        "Magnus win vs Hikaru win",
    ]

    rows = []

    for category_column in range(number_categories):

        outcome_name = comparison_names[category_column]

        for predictor_index in interaction_columns:

            flat_index = (
                category_column
                * number_predictors
                + predictor_index
            )

            coefficient = flat_params[flat_index]

            variance = covariance[
                flat_index,
                flat_index,
            ]

            standard_error = np.sqrt(
                max(variance, 0)
            )

            if standard_error > 0:
                z_value = coefficient / standard_error
                p_value = 2 * norm.sf(abs(z_value))
            else:
                z_value = np.nan
                p_value = np.nan

            lower = coefficient - 1.96 * standard_error
            upper = coefficient + 1.96 * standard_error

            rows.append({
                "comparison": outcome_name,
                "term": X.columns[predictor_index],
                "coefficient": coefficient,
                "cluster_se": standard_error,
                "z_value": z_value,
                "p_value": p_value,
                "odds_ratio": np.exp(coefficient),
                "or_ci_lower": np.exp(lower),
                "or_ci_upper": np.exp(upper),
            })

    coefficient_table = pd.DataFrame(rows)

    print("\nIndividual interaction coefficients:")

    print(
        coefficient_table.round(4).to_string(index=False)
    )

    # Joint event-clustered Wald test.
    selected_indices = []

    for category_column in range(number_categories):

        for predictor_index in interaction_columns:

            selected_indices.append(
                category_column
                * number_predictors
                + predictor_index
            )

    beta = flat_params[selected_indices]

    covariance_selected = covariance[
        np.ix_(
            selected_indices,
            selected_indices,
        )
    ]

    inverse_covariance = np.linalg.pinv(
        covariance_selected
    )

    wald_stat = float(
        beta.T
        @ inverse_covariance
        @ beta
    )

    wald_df = len(selected_indices)

    wald_p = chi2.sf(
        wald_stat,
        wald_df,
    )

    print("\nJoint event-clustered Wald test:")
    print("Wald statistic:", round(wald_stat, 4))
    print("Degrees of freedom:", wald_df)
    print("p-value:", round(wald_p, 6))

    return (
        coefficient_table,
        wald_stat,
        wald_df,
        wald_p,
    )


# ============================================================
# ADJUSTED PREDICTED PROBABILITIES
# ============================================================

def adjusted_predictions(
    data,
    design_info,
    result,
):

    print("\n" + "=" * 78)
    print("ADJUSTED PREDICTED OUTCOME PROBABILITIES")
    print("=" * 78)

    groups = sorted(
        data["analysis_group"].unique()
    )

    colors = [
        "Black",
        "White",
    ]

    rows = []

    for group in groups:

        for color in colors:

            # Copy original observations.
            modified = data.copy()

            # Set everyone to the selected category
            # and color while preserving their other
            # observed covariates.
            modified["analysis_group"] = group
            modified["magnus_color"] = color

            new_matrix = build_design_matrices(
                [design_info],
                modified,
                return_type="dataframe",
            )[0]

            new_X = pd.DataFrame(
                np.asarray(new_matrix),
                columns=design_info.column_names,
                index=modified.index,
            )

            if "Intercept" in new_X.columns:
                new_X = new_X.drop(
                    columns=["Intercept"]
                )

            predictions = np.asarray(
                result.predict(new_X)
            )

            mean_probabilities = predictions.mean(
                axis=0
            )

            rows.append({
                "analysis_group": group,
                "magnus_color": color,
                "hikaru_win_probability": mean_probabilities[0],
                "draw_probability": mean_probabilities[1],
                "magnus_win_probability": mean_probabilities[2],
            })

    predictions_table = pd.DataFrame(rows)

    print(
        predictions_table.round(4).to_string(index=False)
    )

    return predictions_table


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 78)
    print("MAGNUS VS HIKARU: TIME CONTROL x COLOR ANALYSIS")
    print("=" * 78)

    data = load_data()

    # --------------------------------------------------------
    # Additive model
    # --------------------------------------------------------

    X_base, base_design_info = create_design_matrix(
        data,
        BASE_FORMULA,
    )

    base_model, base_result = fit_multinomial(
        data,
        X_base,
        "Additive multinomial model",
    )

    # --------------------------------------------------------
    # Interaction model
    # --------------------------------------------------------

    X_interaction, interaction_design_info = (
        create_design_matrix(
            data,
            INTERACTION_FORMULA,
        )
    )

    interaction_model, interaction_result = fit_multinomial(
        data,
        X_interaction,
        "Time-control x color interaction model",
    )

    # --------------------------------------------------------
    # Compare models
    # --------------------------------------------------------

    (
        comparison,
        lr_stat,
        lr_df,
        lr_p,
    ) = compare_models(
        base_result,
        interaction_result,
    )

    # --------------------------------------------------------
    # Interaction coefficients and Wald test
    # --------------------------------------------------------

    (
        interaction_coefficients,
        wald_stat,
        wald_df,
        wald_p,
    ) = analyze_interactions(
        data,
        X_interaction,
        interaction_model,
        interaction_result,
    )

    # --------------------------------------------------------
    # Adjusted predicted probabilities
    # --------------------------------------------------------

    predictions = adjusted_predictions(
        data,
        interaction_design_info,
        interaction_result,
    )

    # --------------------------------------------------------
    # Save outputs
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    comparison.to_csv(
        OUTPUT_DIR
        / "time_control_color_model_comparison.csv",
        index=False,
    )

    interaction_coefficients.to_csv(
        OUTPUT_DIR
        / "time_control_color_interaction_coefficients.csv",
        index=False,
    )

    predictions.to_csv(
        OUTPUT_DIR
        / "time_control_color_adjusted_predictions.csv",
        index=False,
    )

    tests = pd.DataFrame([
        {
            "test": "Likelihood-ratio test",
            "statistic": lr_stat,
            "degrees_of_freedom": lr_df,
            "p_value": lr_p,
        },
        {
            "test": "Event-clustered joint Wald test",
            "statistic": wald_stat,
            "degrees_of_freedom": wald_df,
            "p_value": wald_p,
        },
    ])

    tests.to_csv(
        OUTPUT_DIR
        / "time_control_color_interaction_tests.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Completion
    # --------------------------------------------------------

    print("\n" + "=" * 78)
    print("ANALYSIS COMPLETED")
    print("=" * 78)

    print("\nGenerated files:")

    print(
        "- time_control_color_model_comparison.csv"
    )

    print(
        "- time_control_color_interaction_coefficients.csv"
    )

    print(
        "- time_control_color_adjusted_predictions.csv"
    )

    print(
        "- time_control_color_interaction_tests.csv"
    )

    print("\nOutput directory:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
