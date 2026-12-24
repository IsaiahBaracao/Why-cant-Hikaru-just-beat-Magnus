
from pathlib import Path

import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import chi2


ROOT_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT_DIR / "data" / "processed" / "head_to_head_games.csv"
)

OUTPUT_DIR = (
    ROOT_DIR / "data" / "processed"
)


def load_data():

    df = pd.read_csv(INPUT_FILE)

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    df = df.dropna(subset=["date"]).copy()

    def identify_color(row):

        if "carlsen" in str(row["white"]).lower():
            return "White"

        if "carlsen" in str(row["black"]).lower():
            return "Black"

        return None

    df["magnus_color"] = df.apply(
        identify_color,
        axis=1
    )

    df = df.dropna(
        subset=["magnus_color"]
    ).copy()

    def outcome(row):

        result = str(row["result"]).strip()

        if result == "1/2-1/2":
            return 1

        if result == "1-0":
            return (
                2 if row["magnus_color"] == "White"
                else 0
            )

        if result == "0-1":
            return (
                0 if row["magnus_color"] == "White"
                else 2
            )

        return None

    df["outcome_code"] = df.apply(
        outcome,
        axis=1
    )

    df = df.dropna(
        subset=["outcome_code"]
    ).copy()

    df["outcome_code"] = (
        df["outcome_code"].astype(int)
    )

    year = df["date"].dt.year

    df["era"] = pd.Categorical(
        pd.Series(
            [
                "Early" if y <= 2015
                else "Middle" if y <= 2020
                else "Recent"
                for y in year
            ],
            index=df.index
        ),
        categories=["Early", "Middle", "Recent"],
        ordered=True
    )

    df["magnus_color"] = pd.Categorical(
        df["magnus_color"],
        categories=["Black", "White"]
    )

    return df


def fit_models(df):

    print("Fitting additive model...")

    additive_formula = (
        "outcome_code ~ "
        "C(era, Treatment(reference='Early')) + "
        "C(magnus_color, Treatment(reference='Black'))"
    )

    additive = smf.mnlogit(
        additive_formula,
        data=df
    ).fit(
        method="newton",
        maxiter=500,
        disp=False
    )

    print("Fitting interaction model...")

    interaction_formula = (
        "outcome_code ~ "
        "C(era, Treatment(reference='Early')) * "
        "C(magnus_color, Treatment(reference='Black'))"
    )

    interaction = smf.mnlogit(
        interaction_formula,
        data=df
    ).fit(
        method="newton",
        maxiter=500,
        disp=False
    )

    return additive, interaction


def compare_models(additive, interaction):

    print("\n=== MODEL COMPARISON ===")

    lr_statistic = (
        2 * (interaction.llf - additive.llf)
    )

    degrees_freedom = (
        interaction.df_model
        - additive.df_model
    )

    p_value = chi2.sf(
        lr_statistic,
        degrees_freedom
    )

    results = pd.DataFrame([{

        "additive_log_likelihood": additive.llf,
        "interaction_log_likelihood": interaction.llf,
        "likelihood_ratio_statistic": lr_statistic,
        "degrees_of_freedom": degrees_freedom,
        "p_value": p_value

    }])

    print(results.round(5).to_string(index=False))

    output_file = (
        OUTPUT_DIR /
        "head_to_head_model_comparison.csv"
    )

    results.to_csv(
        output_file,
        index=False
    )

    print(f"\nSaved: {output_file}")

    if p_value < 0.05:

        print(
            "\nThe interaction model improves fit "
            "according to the likelihood-ratio test."
        )

    else:

        print(
            "\nThe interaction model does not show "
            "a statistically significant improvement "
            "according to the likelihood-ratio test."
        )

    print(
        "\nNote: This likelihood-ratio test uses "
        "ordinary model likelihoods, not cluster-robust "
        "inference."
    )


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df = load_data()

    print("Games analyzed:", len(df))

    additive, interaction = fit_models(df)

    compare_models(
        additive,
        interaction
    )


if __name__ == "__main__":
    main()

