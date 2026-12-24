
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"

OPPORTUNITY_FILE = DATA / "winning_opportunity_analysis.csv"
STOCKFISH_FILE = DATA / "stockfish_analysis_resumable.csv"


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def identify_player(name):
    name = str(name).lower()

    if "carlsen" in name:
        return "Magnus Carlsen"

    if "nakamura" in name:
        return "Hikaru Nakamura"

    return "Unknown"


def to_bool(value):
    if isinstance(value, bool):
        return value

    return str(value).strip().lower() in ("true", "1", "yes")


def classify_era(year):
    if year <= 2015:
        return "Early (2005-2015)"
    elif year <= 2020:
        return "Middle (2016-2020)"
    else:
        return "Recent (2021-2026)"


def classify_stage(ply):
    if ply <= 40:
        return "Opening"
    elif ply <= 80:
        return "Middlegame"
    else:
        return "Late Game"


# --------------------------------------------------
# MAIN ANALYSIS
# --------------------------------------------------

def main():

    print("\n=== OPPORTUNITY CONDITIONS ANALYSIS ===")

    # Load datasets.
    opportunities = pd.read_csv(OPPORTUNITY_FILE)
    stockfish = pd.read_csv(STOCKFISH_FILE)

    print("Opportunity records:", len(opportunities))

    # --------------------------------------------------
    # GAME METADATA
    # --------------------------------------------------

    metadata = stockfish[
        ["game_id", "date", "white", "black"]
    ].drop_duplicates("game_id").copy()

    metadata["date"] = pd.to_datetime(
        metadata["date"],
        format="mixed",
        errors="coerce"
    )

    metadata["year"] = metadata["date"].dt.year

    metadata["white_player"] = metadata["white"].apply(
        identify_player
    )

    metadata["black_player"] = metadata["black"].apply(
        identify_player
    )

    # Attach metadata to opportunity records.
    data = opportunities.merge(
        metadata[
            [
                "game_id",
                "year",
                "white_player",
                "black_player"
            ]
        ],
        on="game_id",
        how="left",
        validate="many_to_one"
    )

    if data["year"].isna().any():
        raise ValueError(
            "Some game IDs could not be matched to Stockfish metadata."
        )

    # --------------------------------------------------
    # BENEFICIARY COLOR
    # --------------------------------------------------

    def get_color(row):

        beneficiary = str(row["beneficiary"])

        if beneficiary == row["white_player"]:
            return "White"

        elif beneficiary == row["black_player"]:
            return "Black"

        return "Unknown"

    data["beneficiary_color"] = data.apply(
        get_color,
        axis=1
    )

    if (data["beneficiary_color"] == "Unknown").any():
        raise ValueError(
            "Some beneficiaries could not be matched to their color."
        )

    # --------------------------------------------------
    # CLASSIFY ERA AND GAME STAGE
    # --------------------------------------------------

    data["era"] = data["year"].apply(classify_era)

    data["stage"] = data["move_number"].apply(
        classify_stage
    )

    data["opportunity_created"] = data[
        "opportunity_created"
    ].apply(to_bool)

    data["opportunity_preserved"] = data[
        "opportunity_preserved"
    ].apply(to_bool)

    # --------------------------------------------------
    # GAME-LEVEL DATA
    # --------------------------------------------------

    game_level = (
        data.groupby(
            ["game_id", "beneficiary"],
            as_index=False
        )
        .agg(
            year=("year", "first"),
            era=("era", "first"),
            beneficiary_color=("beneficiary_color", "first"),
            serious_errors_received=("move_number", "size"),
            opportunities_created=("opportunity_created", "sum"),
            opportunities_preserved=("opportunity_preserved", "sum"),
            had_opportunity=("opportunity_created", "any"),
            had_preserved_opportunity=(
                "opportunity_preserved", "any"
            ),
            outcome=("beneficiary_outcome", "first")
        )
    )

    # --------------------------------------------------
    # SUMMARY FUNCTION
    # --------------------------------------------------

    def summarize_games(group_columns):

        summary = (
            game_level.groupby(group_columns)
            .agg(
                eligible_games=("game_id", "size"),
                games_with_opportunity=("had_opportunity", "sum"),
                games_with_preserved_opportunity=(
                    "had_preserved_opportunity", "sum"
                )
            )
            .reset_index()
        )

        # Percentage of eligible games with an opportunity.
        summary["opportunity_rate_percent"] = (
            summary["games_with_opportunity"]
            / summary["eligible_games"]
            * 100
        )

        # Percentage of created opportunities that were preserved.
        summary["preservation_rate_percent"] = (
            summary["games_with_preserved_opportunity"]
            / summary["games_with_opportunity"].replace(0, pd.NA)
            * 100
        )

        return summary.round(2)

    # --------------------------------------------------
    # 1. ERA ANALYSIS
    # --------------------------------------------------

    by_era = summarize_games(
        ["era", "beneficiary"]
    )

    by_era.to_csv(
        DATA / "opportunity_conditions_by_era.csv",
        index=False
    )

    # --------------------------------------------------
    # 2. COLOR ANALYSIS
    # --------------------------------------------------

    by_color = summarize_games(
        ["beneficiary_color", "beneficiary"]
    )

    by_color.to_csv(
        DATA / "opportunity_conditions_by_color.csv",
        index=False
    )

    # --------------------------------------------------
    # 3. YEAR ANALYSIS
    # --------------------------------------------------

    by_year = summarize_games(
        ["year", "beneficiary"]
    )

    by_year.to_csv(
        DATA / "opportunity_conditions_by_year.csv",
        index=False
    )

    # --------------------------------------------------
    # 4. GAME STAGE ANALYSIS
    # --------------------------------------------------

    stage_games = (
        data.groupby(
            ["game_id", "beneficiary", "stage"],
            as_index=False
        )
        .agg(
            serious_error_events=("move_number", "size"),
            opportunities_created=("opportunity_created", "sum"),
            opportunities_preserved=("opportunity_preserved", "sum")
        )
    )

    stage_summary = (
        stage_games.groupby(
            ["stage", "beneficiary"]
        )
        .agg(
            eligible_game_stages=("game_id", "size"),
            serious_error_events=("serious_error_events", "sum"),
            opportunities_created=("opportunities_created", "sum"),
            opportunities_preserved=("opportunities_preserved", "sum")
        )
        .reset_index()
    )

    # Percentage of serious-error events creating opportunities.
    stage_summary["opportunity_rate_percent"] = (
        stage_summary["opportunities_created"]
        / stage_summary["serious_error_events"]
        * 100
    )

    # Percentage of created opportunities that were preserved.
    stage_summary["preservation_rate_percent"] = (
        stage_summary["opportunities_preserved"]
        / stage_summary["opportunities_created"].replace(0, pd.NA)
        * 100
    )

    stage_summary = stage_summary.round(2)

    stage_summary.to_csv(
        DATA / "opportunity_conditions_by_stage.csv",
        index=False
    )

    # --------------------------------------------------
    # 5. SAVE GAME-LEVEL DATA
    # --------------------------------------------------

    game_level.to_csv(
        DATA / "opportunity_conditions_game_level.csv",
        index=False
    )

    # --------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------

    print("\n--- OPPORTUNITY BY ERA ---")
    print(by_era.to_string(index=False))

    print("\n--- OPPORTUNITY BY COLOR ---")
    print(by_color.to_string(index=False))

    print("\n--- OPPORTUNITY BY YEAR ---")
    print(by_year.to_string(index=False))

    print("\n--- OPPORTUNITY BY GAME STAGE ---")
    print(stage_summary.to_string(index=False))

    print("\nAnalysis completed successfully.")

    print("\nFiles created:")
    print("opportunity_conditions_by_era.csv")
    print("opportunity_conditions_by_color.csv")
    print("opportunity_conditions_by_year.csv")
    print("opportunity_conditions_by_stage.csv")
    print("opportunity_conditions_game_level.csv")


if __name__ == "__main__":
    main()
