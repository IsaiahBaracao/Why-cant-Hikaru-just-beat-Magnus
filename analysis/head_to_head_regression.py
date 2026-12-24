
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


# ============================================================
# CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT_DIR / "data" / "processed" / "head_to_head_games.csv"
)

OUTPUT_DIR = (
    ROOT_DIR / "data" / "processed"
)

ERA_ORDER = ["Early", "Middle", "Recent"]
COLOR_ORDER = ["Black", "White"]

OUTCOME_LABELS = {
    0: "Hikaru win",
    1: "Draw",
    2: "Magnus win"
}

Z_95 = 1.959963984540054


# ============================================================
# LOAD AND PREPARE DATA
# ============================================================

def load_data():

    print("Loading head-to-head games...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        "date",
        "event",
        "white",
        "black",
        "result"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    df = df.dropna(subset=["date"]).copy()

    # Identify Magnus's color.
    def identify_color(row):

        white = str(row["white"]).lower()
        black = str(row["black"]).lower()

        if "carlsen" in white:
            return "White"

        if "carlsen" in black:
            return "Black"

        return None

    df["magnus_color"] = df.apply(
        identify_color,
        axis=1
    )

    df = df.dropna(
        subset=["magnus_color"]
    ).copy()

    # Outcome coding:
    # 0 = Hikaru win
    # 1 = Draw
    # 2 = Magnus win

    def determine_outcome(row):

        result = str(row["result"]).strip()
        color = row["magnus_color"]

        if result == "1/2-1/2":
            return 1

        if result == "1-0":

            if color == "White":
                return 2

            return 0

        if result == "0-1":

            if color == "White":
                return 0

            return 2

        return None

    df["outcome_code"] = df.apply(
        determine_outcome,
        axis=1
    )

    df = df.dropna(
        subset=["outcome_code"]
    ).copy()

    df["outcome_code"] = (
        df["outcome_code"].astype(int)
    )

    # Historical eras.
    year = df["date"].dt.year

    df["era"] = np.select(
        [
            year <= 2015,
            year <= 2020
        ],
        [
            "Early",
            "Middle"
        ],
        default="Recent"
    )

    df["era"] = pd.Categorical(
        df["era"],
        categories=ERA_ORDER,
        ordered=True
    )

    df["magnus_color"] = pd.Categorical(
        df["magnus_color"],
        categories=COLOR_ORDER
    )

    # Event clustering variable.
    df["event"] = (
        df["event"]
        .fillna("Unknown")
        .astype(str)
    )

    missing_event = (
        df["event"].str.strip() == ""
    )

    df.loc[missing_event, "event"] = [
        f"Unknown_event_{i}"
        for i in df.index[missing_event]
    ]

    print(f"Games analyzed: {len(df)}")
    print(f"Unique events: {df['event'].nunique()}")

    print("\nOutcome counts:")

    for code, label in OUTCOME_LABELS.items():

        count = (
            df["outcome_code"] == code
        ).sum()

        print(f"{label}: {count}")

    return df


# ============================================================
# OBSERVED RESULTS
# ============================================================

def calculate_observed_results(df):

    print("\nCalculating observed results...")

    rows = []

    for era in ERA_ORDER:

        for color in COLOR_ORDER:

            subset = df[
                (df["era"] == era) &
                (df["magnus_color"] == color)
            ]

            if subset.empty:
                continue

            total = len(subset)

            hikaru_wins = (
                subset["outcome_code"] == 0
            ).sum()

            draws = (
                subset["outcome_code"] == 1
            ).sum()

            magnus_wins = (
                subset["outcome_code"] == 2
            ).sum()

            magnus_score = (
                magnus_wins + 0.5 * draws
            ) / total * 100

            rows.append({

                "era": era,
                "magnus_color": color,
                "games": total,
                "hikaru_wins": hikaru_wins,
                "draws": draws,
                "magnus_wins": magnus_wins,
                "magnus_score_percent": magnus_score

            })

    observed = pd.DataFrame(rows)

    output_file = (
        OUTPUT_DIR /
        "head_to_head_regression_observed.csv"
    )

    observed.to_csv(
        output_file,
        index=False
    )

    print(f"Saved: {output_file}")

    return observed


# ============================================================
# MULTINOMIAL LOGISTIC REGRESSION
# ============================================================

def fit_model(df):

    print("\nFitting multinomial logistic regression...")

    formula = (
        "outcome_code ~ "
        "C(era, Treatment(reference='Early')) * "
        "C(magnus_color, Treatment(reference='Black'))"
    )

    model = smf.mnlogit(
        formula=formula,
        data=df
    )

    result = model.fit(
        method="newton",
        maxiter=500,
        disp=False,
        cov_type="cluster",
        cov_kwds={
            "groups": df["event"]
        }
    )

    print("\nModel fitted successfully.")

    print(
        "Converged:",
        result.mle_retvals.get("converged", "Unknown")
    )

    print("Observations:", int(result.nobs))

    return result


# ============================================================
# REGRESSION COEFFICIENTS
# ============================================================

def save_coefficients(result):

    print("\nPreparing regression coefficients...")

    params = result.params
    standard_errors = result.bse
    p_values = result.pvalues

    rows = []

    # In Statsmodels MNLogit:
    # The first outcome (0 = Hikaru win) is the reference.
    # Parameter column 0 represents outcome 1 (Draw).
    # Parameter column 1 represents outcome 2 (Magnus win).

    for parameter_column in params.columns:

        outcome_code = int(parameter_column) + 1

        comparison = (
            f"{OUTCOME_LABELS[outcome_code]} "
            "vs Hikaru win"
        )

        for variable in params.index:

            coefficient = float(
                params.loc[variable, parameter_column]
            )

            standard_error = float(
                standard_errors.loc[variable, parameter_column]
            )

            p_value = float(
                p_values.loc[variable, parameter_column]
            )

            # Calculate confidence interval directly.
            lower = (
                coefficient - Z_95 * standard_error
            )

            upper = (
                coefficient + Z_95 * standard_error
            )

            rows.append({

                "comparison": comparison,
                "variable": variable,
                "coefficient": coefficient,
                "standard_error": standard_error,
                "odds_ratio": np.exp(coefficient),
                "or_ci_lower": np.exp(lower),
                "or_ci_upper": np.exp(upper),
                "p_value": p_value

            })

    coefficients = pd.DataFrame(rows)

    output_file = (
        OUTPUT_DIR /
        "head_to_head_regression_coefficients.csv"
    )

    coefficients.to_csv(
        output_file,
        index=False
    )

    print(f"Saved: {output_file}")

    return coefficients


# ============================================================
# PREDICTED PROBABILITIES
# ============================================================

def calculate_predictions(result):

    print("\nCalculating predicted probabilities...")

    rows = []

    for era in ERA_ORDER:

        for color in COLOR_ORDER:

            scenario = pd.DataFrame({

                "era": pd.Categorical(
                    [era],
                    categories=ERA_ORDER,
                    ordered=True
                ),

                "magnus_color": pd.Categorical(
                    [color],
                    categories=COLOR_ORDER
                )

            })

            probabilities = np.asarray(
                result.predict(scenario)
            ).reshape(-1)

            if len(probabilities) != 3:

                raise ValueError(
                    "Expected three outcome probabilities. "
                    f"Received {len(probabilities)}."
                )

            hikaru_win = probabilities[0]
            draw = probabilities[1]
            magnus_win = probabilities[2]

            magnus_score = (
                magnus_win + 0.5 * draw
            ) * 100

            rows.append({

                "era": era,
                "magnus_color": color,

                "prob_hikaru_win_percent":
                    hikaru_win * 100,

                "prob_draw_percent":
                    draw * 100,

                "prob_magnus_win_percent":
                    magnus_win * 100,

                "predicted_magnus_score_percent":
                    magnus_score

            })

    predictions = pd.DataFrame(rows)

    output_file = (
        OUTPUT_DIR /
        "head_to_head_regression_predictions.csv"
    )

    predictions.to_csv(
        output_file,
        index=False
    )

    print(f"Saved: {output_file}")

    return predictions


# ============================================================
# SAVE MODEL REPORT
# ============================================================

def save_report(result, df):

    output_file = (
        OUTPUT_DIR /
        "head_to_head_regression_report.txt"
    )

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "MAGNUS VS HIKARU: MULTINOMIAL REGRESSION\n"
        )

        file.write("=" * 60 + "\n\n")

        file.write(
            f"Games analyzed: {len(df)}\n"
        )

        file.write(
            f"Unique events: {df['event'].nunique()}\n\n"
        )

        file.write("OUTCOME CODING\n")
        file.write("-" * 60 + "\n")

        for code, label in OUTCOME_LABELS.items():
            file.write(f"{code} = {label}\n")

        file.write("\nMODEL DESIGN\n")
        file.write("-" * 60 + "\n")

        file.write(
            "Model: Multinomial logistic regression\n"
        )

        file.write(
            "Reference outcome: Hikaru win\n"
        )

        file.write(
            "Reference era: Early\n"
        )

        file.write(
            "Reference Magnus color: Black\n"
        )

        file.write(
            "Interaction: Era x Magnus color\n"
        )

        file.write(
            "Standard errors: Cluster-robust by event\n\n"
        )

        file.write("MODEL SUMMARY\n")
        file.write("-" * 60 + "\n")

        file.write(str(result.summary()))

        file.write("\n\nLIMITATIONS\n")
        file.write("-" * 60 + "\n")

        file.write(
            "This is an observational analysis.\n"
        )

        file.write(
            "The model does not establish causation.\n"
        )

        file.write(
            "Time control is excluded because the PGN "
            "records do not contain time-control metadata.\n"
        )

        file.write(
            "The model controls for era and Magnus's color, "
            "but not player ratings or opening differences.\n"
        )

    print(f"Saved: {output_file}")


# ============================================================
# MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df = load_data()

    calculate_observed_results(df)

    result = fit_model(df)

    save_coefficients(result)

    predictions = calculate_predictions(result)

    save_report(result, df)

    print("\n=== PREDICTED HEAD-TO-HEAD RESULTS ===")

    print(
        predictions.round(3).to_string(index=False)
    )

    print("\n=== ANALYSIS COMPLETE ===")

    print("Generated files:")

    print("- head_to_head_regression_observed.csv")
    print("- head_to_head_regression_coefficients.csv")
    print("- head_to_head_regression_predictions.csv")
    print("- head_to_head_regression_report.txt")


if __name__ == "__main__":
    main()
