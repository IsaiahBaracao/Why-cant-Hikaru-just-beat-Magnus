
from pathlib import Path

import pandas as pd


INPUT_FILE = Path(
    "data/processed/head_to_head_time_control_refined.csv"
)

OUTPUT_FILE = Path(
    "data/processed/head_to_head_time_control_expanded.csv"
)

SUMMARY_FILE = Path(
    "data/processed/head_to_head_time_control_expanded_summary.csv"
)


def classify_event(row):
    event = str(row["event"]).lower()
    current = str(row["refined_category"])

    # Preserve existing classifications.
    if current in [
        "Blitz (explicit)",
        "Bullet (explicit)",
        "Rapid (explicit)",
        "Mixed speed format",
    ]:
        return current

    # Likely bullet based on clock labels.
    if "1m+1spm" in event or "1m+1s" in event:
        return "Likely bullet (clock label)"

    # Likely blitz based on clock labels.
    if (
        "3m+2spm" in event
        or "5m+2spm" in event
        or "3m+2s" in event
        or "5m+2s" in event
    ):
        return "Likely blitz (clock label)"

    # Titled Tuesday is generally an online blitz event.
    if "titled tue" in event or "titled tuesday" in event:
        return "Likely blitz (Titled Tuesday)"

    # Preserve the existing provisional classification.
    if current == "Likely online speed (unverified)":
        return "Likely online speed (unverified)"

    return "Unclassified"


def main():
    print("Loading original refined time-control dataset...")

    if not INPUT_FILE.exists():
        print(f"ERROR: Missing input file: {INPUT_FILE}")
        return

    df = pd.read_csv(INPUT_FILE)

    print(f"Games loaded: {len(df)}")

    required = ["event", "refined_category"]

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        print("ERROR: Missing columns:", missing)
        print("Available columns:", df.columns.tolist())
        return

    df["expanded_category"] = df.apply(
        classify_event,
        axis=1
    )

    summary = (
        df.groupby("expanded_category")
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

    event_summary = (
        df.groupby(
            ["expanded_category", "event"]
        )
        .size()
        .reset_index(name="games")
        .sort_values(
            ["expanded_category", "games"],
            ascending=[True, False]
        )
    )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(OUTPUT_FILE, index=False)
    summary.to_csv(SUMMARY_FILE, index=False)

    print("\n=== EXPANDED TIME-CONTROL CLASSIFICATION ===")
    print(summary.to_string(index=False))

    print("\n=== EVENT CLASSIFICATION DETAILS ===")
    print(event_summary.to_string(index=False))

    print("\n=== CLASSIFICATION CHECKS ===")
    print(f"Total games: {len(df)}")

    print(
        "Classified outside Unclassified:",
        (df["expanded_category"] != "Unclassified").sum()
    )

    print(
        "Unclassified:",
        (df["expanded_category"] == "Unclassified").sum()
    )

    print("\nSaved:")
    print(OUTPUT_FILE)
    print(SUMMARY_FILE)


if __name__ == "__main__":
    main()
