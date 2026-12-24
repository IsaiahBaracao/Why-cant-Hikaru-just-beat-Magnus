
import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"

INPUT_FILE = DATA_DIR / "stockfish_analysis_resumable.csv"

MOVE_OUTPUT = DATA_DIR / "move_error_classification.csv"
PLAYER_OUTPUT = DATA_DIR / "error_summary_by_player.csv"
OUTCOME_OUTPUT = DATA_DIR / "error_summary_by_outcome.csv"
GAME_OUTPUT = DATA_DIR / "error_summary_by_game.csv"


def classify_move(loss):

    if loss < 50:
        return "Below 50"

    elif loss < 100:
        return "Inaccuracy"

    elif loss < 200:
        return "Mistake"

    else:
        return "Blunder"


def determine_outcome(row):

    result = row["result"]
    player = row["player"]

    if player not in ["Magnus Carlsen", "Hikaru Nakamura"]:
        raise ValueError(
            f"Unknown player: {player}"
        )

    if result == "1/2-1/2":
        return "Draw"

    if result not in ["1-0", "0-1"]:
        return "Unfinished"

    white = str(row["white"])

    if "Carlsen" in white:
        white_player = "Magnus Carlsen"
    elif "Nakamura" in white:
        white_player = "Hikaru Nakamura"
    else:
        raise ValueError(
            f"Unknown White player: {white}"
        )

    is_white = player == white_player

    if result == "1-0":
        return "Win" if is_white else "Loss"

    return "Loss" if is_white else "Win"

def main():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Stockfish results not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    print("\n=== BLUNDER AND MISTAKE ANALYSIS ===")

    # Classify individual moves.
    df["classification"] = (
        df["centipawn_loss"].apply(classify_move)
    )

    df["game_outcome"] = df.apply(
        determine_outcome,
        axis=1
    )

    # Save individual move classifications.
    df.to_csv(MOVE_OUTPUT, index=False)

    # Summary by player.
    player_summary = (
        df.groupby("player")
        .agg(
            moves=("centipawn_loss", "count"),
            average_loss=("centipawn_loss", "mean"),
            median_loss=("centipawn_loss", "median"),
            inaccuracies=("classification",
                lambda x: (x == "Inaccuracy").sum()),
            mistakes=("classification",
                lambda x: (x == "Mistake").sum()),
            blunders=("classification",
                lambda x: (x == "Blunder").sum())
        )
        .reset_index()
    )

    player_summary["errors_per_100_moves"] = (
        (
            player_summary["inaccuracies"]
            + player_summary["mistakes"]
            + player_summary["blunders"]
        )
        / player_summary["moves"]
        * 100
    )

    player_summary["mistakes_and_blunders_per_100_moves"] = (
        (
            player_summary["mistakes"]
            + player_summary["blunders"]
        )
        / player_summary["moves"]
        * 100
    )

    player_summary = player_summary.round(2)

    player_summary.to_csv(
        PLAYER_OUTPUT,
        index=False
    )

    # Compare performance by game outcome.
    outcome_summary = (
        df.groupby(["player", "game_outcome"])
        .agg(
            moves=("centipawn_loss", "count"),
            average_loss=("centipawn_loss", "mean"),
            inaccuracies=("classification",
                lambda x: (x == "Inaccuracy").sum()),
            mistakes=("classification",
                lambda x: (x == "Mistake").sum()),
            blunders=("classification",
                lambda x: (x == "Blunder").sum())
        )
        .reset_index()
    )

    outcome_summary["serious_errors_per_100_moves"] = (
        (
            outcome_summary["mistakes"]
            + outcome_summary["blunders"]
        )
        / outcome_summary["moves"]
        * 100
    )

    outcome_summary = outcome_summary.round(2)

    outcome_summary.to_csv(
        OUTCOME_OUTPUT,
        index=False
    )

    # Summarize each individual game.
    game_summary = (
        df.groupby(
            ["game_id", "date", "white", "black", "result",
             "player", "game_outcome"]
        )
        .agg(
            moves=("centipawn_loss", "count"),
            average_loss=("centipawn_loss", "mean"),
            inaccuracies=("classification",
                lambda x: (x == "Inaccuracy").sum()),
            mistakes=("classification",
                lambda x: (x == "Mistake").sum()),
            blunders=("classification",
                lambda x: (x == "Blunder").sum())
        )
        .reset_index()
    )

    game_summary = game_summary.round(2)

    game_summary.to_csv(
        GAME_OUTPUT,
        index=False
    )

    # Display results.
    print("\nPLAYER ERROR SUMMARY")
    print(player_summary.to_string(index=False))

    print("\nERRORS BY GAME OUTCOME")
    print(outcome_summary.to_string(index=False))

    print("\nFILES CREATED:")
    print(MOVE_OUTPUT)
    print(PLAYER_OUTPUT)
    print(OUTCOME_OUTPUT)
    print(GAME_OUTPUT)

    print("\nANALYSIS COMPLETE!")


if __name__ == "__main__":
    main()
