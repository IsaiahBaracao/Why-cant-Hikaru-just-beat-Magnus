
import os
import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf


INPUT_FILE = "data/processed/winning_opportunity_analysis.csv"
STOCKFISH_FILE = "data/processed/stockfish_analysis_resumable.csv"
OUTPUT_DIR = "data/processed"

PLAYER_TERM = (
    "C(beneficiary, Treatment(reference='Hikaru Nakamura'))"
    "[T.Magnus Carlsen]"
)

ERA_TERM = "C(era, Treatment(reference='Early'))"


def to_binary(series):
    """Convert boolean-like values into 0 and 1."""

    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map({
            "true": 1,
            "false": 0,
            "1": 1,
            "0": 0
        })
    )


def identify_player_color(row):

    beneficiary = str(row["beneficiary"]).lower()
    white = str(row["white"]).lower()
    black = str(row["black"]).lower()

    if "magnus carlsen" in beneficiary:
        if "carlsen" in white:
            return "White"
        if "carlsen" in black:
            return "Black"

    elif "hikaru nakamura" in beneficiary:
        if "nakamura" in white:
            return "White"
        if "nakamura" in black:
            return "Black"

    return "Unknown"


def load_data():

    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(INPUT_FILE)

    if not os.path.exists(STOCKFISH_FILE):
        raise FileNotFoundError(STOCKFISH_FILE)

    data = pd.read_csv(INPUT_FILE)
    stockfish = pd.read_csv(STOCKFISH_FILE)

    required = [
        "game_id",
        "beneficiary",
        "opportunity_created",
        "opportunity_preserved",
        "move_number",
        "beneficiary_outcome"
    ]

    missing = [c for c in required if c not in data.columns]

    if missing:
        raise ValueError(
            f"Missing columns in opportunity file: {missing}"
        )

    game_info = (
        stockfish[["game_id", "white", "black", "date"]]
        .drop_duplicates("game_id")
    )

    data = data.merge(
        game_info,
        on="game_id",
        how="left",
        validate="many_to_one"
    )

    data["beneficiary_color"] = data.apply(
        identify_player_color,
        axis=1
    )

    if (data["beneficiary_color"] == "Unknown").any():
        raise ValueError(
            "Some beneficiary colors could not be identified."
        )

    data["opportunity_created"] = to_binary(
        data["opportunity_created"]
    )

    data["opportunity_preserved"] = to_binary(
        data["opportunity_preserved"]
    )

    data["year"] = pd.to_numeric(
        data["date"].astype(str).str[:4],
        errors="coerce"
    )

    data["era"] = pd.cut(
        data["year"],
        bins=[2004, 2015, 2020, 2026],
        labels=["Early", "Middle", "Recent"]
    )

    data["stage"] = pd.cut(
        pd.to_numeric(data["move_number"], errors="coerce"),
        bins=[0, 40, 80, np.inf],
        labels=["Opening", "Middlegame", "Late Game"],
        include_lowest=True
    )

    data["beneficiary_outcome"] = (
        data["beneficiary_outcome"]
        .astype(str)
        .str.strip()
        .str.title()
    )

    data = data.dropna(
        subset=[
            "game_id",
            "beneficiary",
            "opportunity_created",
            "opportunity_preserved",
            "beneficiary_outcome",
            "era",
            "stage"
        ]
    ).copy()

    valid_players = [
        "Hikaru Nakamura",
        "Magnus Carlsen"
    ]

    data = data[
        data["beneficiary"].isin(valid_players)
    ].copy()

    data["beneficiary"] = pd.Categorical(
        data["beneficiary"],
        categories=valid_players
    )

    data["beneficiary_color"] = pd.Categorical(
        data["beneficiary_color"],
        categories=["Black", "White"]
    )

    data["era"] = pd.Categorical(
        data["era"],
        categories=["Early", "Middle", "Recent"]
    )

    data["stage"] = pd.Categorical(
        data["stage"],
        categories=["Opening", "Middlegame", "Late Game"]
    )

    print("\nDATA VALIDATION")
    print("----------------------------------")
    print("Error events:", len(data))
    print("Unique games:", data["game_id"].nunique())

    print("\nPlayer counts:")
    print(data["beneficiary"].value_counts())

    print("\nColor counts:")
    print(data["beneficiary_color"].value_counts())

    print("\nEra counts:")
    print(data["era"].value_counts())

    print("\nBeneficiary outcomes:")
    print(data["beneficiary_outcome"].value_counts())

    return data


def fit_model(data, outcome, model_name):

    formula = (
        f"{outcome} ~ "
        "C(beneficiary, Treatment(reference='Hikaru Nakamura'))"
        f" * {ERA_TERM} "
        "+ C(beneficiary_color, Treatment(reference='Black')) "
        "+ C(stage, Treatment(reference='Opening'))"
    )

    print("\n======================================")
    print(model_name)
    print("======================================")

    print("Observations:", len(data))
    print("Unique games:", data["game_id"].nunique())

    model = smf.gee(
        formula=formula,
        groups="game_id",
        data=data,
        family=sm.families.Binomial(),
        cov_struct=sm.cov_struct.Exchangeable()
    )

    result = model.fit()

    print(result.summary())

    return result


def era_effects(result, model_name):

    """
    Calculate Magnus-versus-Hikaru odds ratios
    separately for each era.

    Early = player coefficient
    Middle = player coefficient + Middle interaction
    Recent = player coefficient + Recent interaction
    """

    results = []

    for era in ["Early", "Middle", "Recent"]:

        if era == "Early":
            expression = f"{PLAYER_TERM} = 0"

        else:
            interaction = (
                f"{PLAYER_TERM}:{ERA_TERM}[T.{era}]"
            )

            expression = (
                f"{PLAYER_TERM} + {interaction} = 0"
            )

        test = result.t_test(expression)

        coefficient = float(np.asarray(test.effect).ravel()[0])
        standard_error = float(np.asarray(test.sd).ravel()[0])
        p_value = float(np.asarray(test.pvalue).ravel()[0])

        confidence = np.asarray(test.conf_int()).reshape(-1, 2)[0]

        results.append({
            "model": model_name,
            "era": era,
            "odds_ratio": np.exp(coefficient),
            "ci_lower": np.exp(confidence[0]),
            "ci_upper": np.exp(confidence[1]),
            "p_value": p_value
        })

    return pd.DataFrame(results)


def model_coefficients(result, model_name):

    confidence = result.conf_int()

    return pd.DataFrame({
        "model": model_name,
        "term": result.params.index,
        "coefficient": result.params.values,
        "odds_ratio": np.exp(result.params.values),
        "ci_lower": np.exp(confidence.iloc[:, 0].values),
        "ci_upper": np.exp(confidence.iloc[:, 1].values),
        "p_value": result.pvalues.values
    })


def build_game_level_data(data):

    """
    Create one row per game and beneficiary.

    This prevents games with many opportunity events
    from receiving extra weight in the winning model.
    """

    ordered = data.sort_values("move_number").copy()

    rows = []

    for (game_id, beneficiary), group in ordered.groupby(
        ["game_id", "beneficiary"],
        observed=True
    ):

        opportunities = group[
            group["opportunity_created"] == 1
        ]

        if opportunities.empty:
            selected = group.iloc[0]
        else:
            selected = opportunities.iloc[0]

        rows.append({
            "game_id": game_id,
            "beneficiary": beneficiary,
            "beneficiary_color": selected["beneficiary_color"],
            "era": selected["era"],
            "stage": selected["stage"],
            "opportunity_created": int(
                group["opportunity_created"].max()
            ),
            "opportunity_preserved": int(
                group["opportunity_preserved"].max()
            ),
            "beneficiary_outcome": group[
                "beneficiary_outcome"
            ].iloc[0]
        })

    game_data = pd.DataFrame(rows)

    for column, categories in [
        ("beneficiary", ["Hikaru Nakamura", "Magnus Carlsen"]),
        ("beneficiary_color", ["Black", "White"]),
        ("era", ["Early", "Middle", "Recent"]),
        ("stage", ["Opening", "Middlegame", "Late Game"])
    ]:
        game_data[column] = pd.Categorical(
            game_data[column],
            categories=categories
        )

    return game_data


def save_results(results, era_results, reports):

    coefficients = pd.concat(
        [
            model_coefficients(result, name)
            for name, result in results.items()
        ],
        ignore_index=True
    )

    coefficients.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "opportunity_stage_regression_coefficients.csv"
        ),
        index=False
    )

    era_results.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "opportunity_stage_regression_by_era.csv"
        ),
        index=False
    )

    with open(
        os.path.join(
            OUTPUT_DIR,
            "opportunity_stage_regression_report.txt"
        ),
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "OPPORTUNITY CREATION, PRESERVATION, AND WINNING\n"
        )
        file.write("=" * 60 + "\n\n")

        for name, result in results.items():
            file.write(f"\n{name.upper()}\n")
            file.write("=" * 60 + "\n")
            file.write(str(result.summary()))
            file.write("\n\n")

        file.write("\nERA-SPECIFIC PLAYER EFFECTS\n")
        file.write("=" * 60 + "\n")
        file.write(era_results.to_string(index=False))

    print("\nFILES SAVED")
    print("----------------------------------")
    print("opportunity_stage_regression_coefficients.csv")
    print("opportunity_stage_regression_by_era.csv")
    print("opportunity_stage_regression_report.txt")


def main():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("\n======================================")
    print("OPPORTUNITY STAGE REGRESSION ANALYSIS")
    print("======================================")

    data = load_data()

    results = {}

    # MODEL 1: Opportunity creation.
    creation_data = data.copy()

    results["Creation"] = fit_model(
        creation_data,
        "opportunity_created",
        "MODEL 1: OPPORTUNITY CREATION"
    )

    # MODEL 2: Opportunity preservation.
    # Only include events where an opportunity was created.
    preservation_data = data[
        data["opportunity_created"] == 1
    ].copy()

    results["Preservation"] = fit_model(
        preservation_data,
        "opportunity_preserved",
        "MODEL 2: OPPORTUNITY PRESERVATION"
    )

    # MODEL 3: Winning the game after at least one opportunity.
    # One observation per game and beneficiary.
    game_data = build_game_level_data(data)

    winning_data = game_data[
        game_data["opportunity_created"] == 1
    ].copy()

    winning_data["game_won"] = (
        winning_data["beneficiary_outcome"] == "Win"
    ).astype(int)

    results["Winning"] = fit_model(
        winning_data,
        "game_won",
        "MODEL 3: WINNING AFTER AN OPPORTUNITY"
    )

    # Calculate player effects separately for each era.
    era_tables = []

    for name, result in results.items():

        era_tables.append(
            era_effects(result, name)
        )

    era_results = pd.concat(
        era_tables,
        ignore_index=True
    )

    print("\n======================================")
    print("MAGNUS VERSUS HIKARU BY ERA")
    print("======================================")

    print(
        era_results.to_string(
            index=False,
            formatters={
                "odds_ratio": "{:.3f}".format,
                "ci_lower": "{:.3f}".format,
                "ci_upper": "{:.3f}".format,
                "p_value": "{:.4f}".format
            }
        )
    )

    save_results(
        results,
        era_results,
        None
    )

    print("\n======================================")
    print("ANALYSIS COMPLETE")
    print("======================================")


if __name__ == "__main__":
    main()
