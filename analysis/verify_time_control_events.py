
from pathlib import Path
import pandas as pd

INPUT = Path(
    "data/processed/head_to_head_time_control_expanded.csv"
)

OUTPUT = Path(
    "data/processed/head_to_head_time_control_verified.csv"
)

SUMMARY = Path(
    "data/processed/head_to_head_time_control_verified_summary.csv"
)


def classify(row):
    event = str(row["event"]).lower()
    previous = str(row["expanded_category"])

    # Clock labels take priority over event-name labels.
    if "1m+1spm" in event or "1m+1s" in event:
        return "Likely bullet (clock label)"

    if any(x in event for x in [
        "3m+2spm", "5m+2spm", "3m+2s", "5m+2s"
    ]):
        return "Likely blitz (clock label)"

    # Events with documented mixed time controls.
    if any(x in event for x in [
        "airthings masters",
        "nic classic ko",
        "meltwater tour final",
    ]):
        return "Mixed rapid/blitz/Armageddon"

    if "esports world cup 2025" in event:
        return "Mixed rapid/Armageddon"

    # Events with documented rapid main-game formats.
    if "carlsen tour final 2020" in event:
        return "Rapid (verified event format)"

    if "clutch chess: champions" in event:
        return "Rapid (verified event format)"

    if "ai cup div 1 w" in event:
        return "Rapid (verified event format)"

    if "chess.com classic winners" in event:
        return "Rapid (verified event format)"

    # Rapid-dominant competitions where game-level
    # tiebreak status still needs checking.
    if any(x in event for x in [
        "ftx crypto cup",
        "chessable masters",
    ]):
        return "Rapid-dominant (tiebreaks possible)"

    # Keep all other existing labels.
    return previous


def main():
    print("Loading expanded dataset...")

    if not INPUT.exists():
        print("ERROR: Expanded dataset not found.")
        return

    df = pd.read_csv(INPUT)

    df["verified_category"] = df.apply(
        classify,
        axis=1
    )

    summary = (
        df.groupby("verified_category")
        .agg(
            games=("event", "size"),
            unique_events=("event", "nunique")
        )
        .reset_index()
    )

    summary["percentage"] = (
        summary["games"] / len(df) * 100
    ).round(2)

    summary = summary.sort_values(
        "games",
        ascending=False
    )

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(OUTPUT, index=False)
    summary.to_csv(SUMMARY, index=False)

    print("\n=== RESEARCH-VERIFIED CLASSIFICATION ===")
    print(summary.to_string(index=False))

    print("\n=== REVIEW OF CHANGED CLASSIFICATIONS ===")

    changed = df[
        df["verified_category"] != df["expanded_category"]
    ]

    print(
        changed[
            ["event", "expanded_category", "verified_category"]
        ].to_string(index=False)
    )

    print("\nSaved:")
    print(OUTPUT)
    print(SUMMARY)


if __name__ == "__main__":
    main()

