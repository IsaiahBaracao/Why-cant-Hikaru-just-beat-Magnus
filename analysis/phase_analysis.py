
import pandas as pd
from pathlib import Path


INPUT_FILE = Path("data/processed/move_error_classification.csv")
OUTPUT_DIR = Path("data/processed")


def classify_phase(ply):
    """
    Approximate game stages using the number of individual moves.
    These are proxies, not true chess-position phase classifications.
    """

    if ply <= 40:
        return "Opening"

    elif ply <= 80:
        return "Middlegame"

    else:
        return "Late Game"


def main():

    print("\n=== GAME STAGE ERROR ANALYSIS ===")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Could not find {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    # Assign an approximate game stage.
    df["phase"] = df["move_number"].apply(classify_phase)

    # Identify serious errors.
    df["serious_error"] = df["classification"].isin(
        ["Mistake", "Blunder"]
    )

    df["any_error"] = df["classification"].isin(
        ["Inaccuracy", "Mistake", "Blunder"]
    )

    # Analyze each player in each stage.
    summary = (
        df.groupby(["player", "phase"])
        .agg(
            moves=("move", "count"),
            average_loss=("centipawn_loss", "mean"),
            median_loss=("centipawn_loss", "median"),
            inaccuracies=(
                "classification",
                lambda x: (x == "Inaccuracy").sum()
            ),
            mistakes=(
                "classification",
                lambda x: (x == "Mistake").sum()
            ),
            blunders=(
                "classification",
                lambda x: (x == "Blunder").sum()
            ),
            serious_errors=("serious_error", "sum"),
            total_errors=("any_error", "sum")
        )
        .reset_index()
    )

    summary["serious_errors_per_100_moves"] = (
        summary["serious_errors"] / summary["moves"] * 100
    )

    summary["all_errors_per_100_moves"] = (
        summary["total_errors"] / summary["moves"] * 100
    )

    summary["average_loss"] = summary["average_loss"].round(2)
    summary["median_loss"] = summary["median_loss"].round(2)
    summary["serious_errors_per_100_moves"] = (
        summary["serious_errors_per_100_moves"].round(2)
    )
    summary["all_errors_per_100_moves"] = (
        summary["all_errors_per_100_moves"].round(2)
    )

    print("\nERRORS BY GAME STAGE")
    print(
        summary.to_string(index=False)
    )

    # Compare players directly within each stage.
    comparison = summary.pivot(
        index="phase",
        columns="player",
        values="serious_errors_per_100_moves"
    )

    print("\nSERIOUS ERRORS PER 100 MOVES: PLAYER COMPARISON")
    print(comparison.round(2).to_string())

    # Analyze game outcomes within each stage.
    outcome_summary = (
        df.groupby(["player", "phase", "game_outcome"])
        .agg(
            moves=("move", "count"),
            average_loss=("centipawn_loss", "mean"),
            serious_errors=("serious_error", "sum")
        )
        .reset_index()
    )

    outcome_summary["serious_errors_per_100_moves"] = (
        outcome_summary["serious_errors"]
        / outcome_summary["moves"] * 100
    )

    outcome_summary["average_loss"] = (
        outcome_summary["average_loss"].round(2)
    )

    outcome_summary["serious_errors_per_100_moves"] = (
        outcome_summary["serious_errors_per_100_moves"].round(2)
    )

    print("\nERRORS BY STAGE AND GAME OUTCOME")
    print(outcome_summary.to_string(index=False))

    # Save results.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summary.to_csv(
        OUTPUT_DIR / "error_summary_by_phase.csv",
        index=False
    )

    comparison.to_csv(
        OUTPUT_DIR / "phase_player_comparison.csv"
    )

    outcome_summary.to_csv(
        OUTPUT_DIR / "error_summary_by_phase_and_outcome.csv",
        index=False
    )

    print("\nFILES CREATED:")
    print(OUTPUT_DIR / "error_summary_by_phase.csv")
    print(OUTPUT_DIR / "phase_player_comparison.csv")
    print(OUTPUT_DIR / "error_summary_by_phase_and_outcome.csv")

    print("\nGAME STAGE ANALYSIS COMPLETE!")


if __name__ == "__main__":
    main()
