
import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"

INPUT_FILE = DATA_DIR / "move_error_classification.csv"

OUTPUT_FILE = DATA_DIR / "advantage_conversion_by_game.csv"
SUMMARY_FILE = DATA_DIR / "advantage_conversion_summary.csv"
PLAYER_FILE = DATA_DIR / "opponent_error_response.csv"


PLAYER_1 = "Magnus Carlsen"
PLAYER_2 = "Hikaru Nakamura"


def main():

    print("\n=== ADVANTAGE CONVERSION ANALYSIS ===")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE)

    # Keep completed games only.
    df = df[df["game_outcome"].isin(["Win", "Loss", "Draw"])].copy()

    # Identify serious errors.
    df["serious_error"] = df["classification"].isin(
        ["Mistake", "Blunder"]
    )

    # Count errors and moves for each player in each game.
    game_stats = (
        df.groupby(["game_id", "date", "white", "black", "result",
                    "player", "game_outcome"])
        .agg(
            moves=("move", "count"),
            mistakes=("classification",
                      lambda x: (x == "Mistake").sum()),
            blunders=("classification",
                      lambda x: (x == "Blunder").sum()),
            serious_errors=("serious_error", "sum")
        )
        .reset_index()
    )

    # Separate Magnus and Hikaru statistics.
    magnus = game_stats[
        game_stats["player"] == PLAYER_1
    ].copy()

    hikaru = game_stats[
        game_stats["player"] == PLAYER_2
    ].copy()

    magnus = magnus.rename(columns={
        "moves": "magnus_moves",
        "mistakes": "magnus_mistakes",
        "blunders": "magnus_blunders",
        "serious_errors": "magnus_errors",
        "game_outcome": "magnus_outcome"
    })

    hikaru = hikaru.rename(columns={
        "moves": "hikaru_moves",
        "mistakes": "hikaru_mistakes",
        "blunders": "hikaru_blunders",
        "serious_errors": "hikaru_errors",
        "game_outcome": "hikaru_outcome"
    })

    # Match the two players' statistics by game.
    comparison = magnus.merge(
        hikaru[
            [
                "game_id",
                "hikaru_moves",
                "hikaru_mistakes",
                "hikaru_blunders",
                "hikaru_errors",
                "hikaru_outcome"
            ]
        ],
        on="game_id",
        how="inner",
        validate="one_to_one"
    )

    # Compare serious errors.
    comparison["error_difference"] = (
        comparison["hikaru_errors"]
        - comparison["magnus_errors"]
    )

    comparison["error_comparison"] = comparison[
        "error_difference"
    ].apply(
        lambda x:
            "Hikaru made more errors" if x > 0
            else "Magnus made more errors" if x < 0
            else "Equal errors"
    )

    # Determine who won the game.
    comparison["winner"] = comparison["magnus_outcome"].apply(
        lambda x:
            "Magnus" if x == "Win"
            else "Hikaru" if x == "Loss"
            else "Draw"
    )

    # Error rates account for different numbers of moves.
    comparison["magnus_errors_per_100_moves"] = (
        comparison["magnus_errors"]
        / comparison["magnus_moves"] * 100
    )

    comparison["hikaru_errors_per_100_moves"] = (
        comparison["hikaru_errors"]
        / comparison["hikaru_moves"] * 100
    )

    comparison["error_rate_difference"] = (
        comparison["hikaru_errors_per_100_moves"]
        - comparison["magnus_errors_per_100_moves"]
    )

    # Summary of outcomes according to who made more errors.
    summary = (
        comparison.groupby("error_comparison")
        .agg(
            games=("game_id", "count"),
            magnus_wins=("winner", lambda x: (x == "Magnus").sum()),
            hikaru_wins=("winner", lambda x: (x == "Hikaru").sum()),
            draws=("winner", lambda x: (x == "Draw").sum())
        )
        .reset_index()
    )

    summary["magnus_score_percentage"] = (
        (
            summary["magnus_wins"]
            + 0.5 * summary["draws"]
        )
        / summary["games"] * 100
    ).round(2)

    # Player-specific response to opponent's errors.
    # This measures final results in games where the opponent
    # committed at least one serious error.
    response_rows = []

    for player in [PLAYER_1, PLAYER_2]:

        opponent = (
            PLAYER_2 if player == PLAYER_1 else PLAYER_1
        )

        player_data = comparison.copy()

        if player == PLAYER_1:
            player_data["opponent_errors"] = (
                player_data["hikaru_errors"]
            )
            player_data["player_outcome"] = (
                player_data["magnus_outcome"]
            )
        else:
            player_data["opponent_errors"] = (
                player_data["magnus_errors"]
            )
            player_data["player_outcome"] = (
                player_data["hikaru_outcome"]
            )

        opportunities = player_data[
            player_data["opponent_errors"] > 0
        ]

        response_rows.append({
            "player": player,
            "opponent": opponent,
            "games_opponent_made_errors": len(opportunities),
            "wins": (
                opportunities["player_outcome"] == "Win"
            ).sum(),
            "draws": (
                opportunities["player_outcome"] == "Draw"
            ).sum(),
            "losses": (
                opportunities["player_outcome"] == "Loss"
            ).sum()
        })

    response = pd.DataFrame(response_rows)

    response["score_percentage"] = (
        (
            response["wins"]
            + 0.5 * response["draws"]
        )
        / response["games_opponent_made_errors"]
        * 100
    ).round(2)

    # Save outputs.
    comparison.to_csv(OUTPUT_FILE, index=False)
    summary.to_csv(SUMMARY_FILE, index=False)
    response.to_csv(PLAYER_FILE, index=False)

    print("\nRESULTS BY ERROR COMPARISON")
    print(summary.to_string(index=False))

    print("\nRESPONSE TO OPPONENT'S SERIOUS ERRORS")
    print(response.to_string(index=False))

    print("\nERROR RATE COMPARISON")
    print(
        comparison.groupby("winner")[
            [
                "magnus_errors_per_100_moves",
                "hikaru_errors_per_100_moves"
            ]
        ].mean().round(2)
    )

    print("\nFILES CREATED:")
    print(OUTPUT_FILE)
    print(SUMMARY_FILE)
    print(PLAYER_FILE)

    print("\nADVANTAGE CONVERSION ANALYSIS COMPLETE!")


if __name__ == "__main__":
    main()

