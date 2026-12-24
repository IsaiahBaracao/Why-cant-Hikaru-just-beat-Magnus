
from pathlib import Path

import pandas as pd


INPUT_FILE = Path("data/processed/head_to_head_time_control_refined.csv")
OUTPUT_DIR = Path("data/processed")

FORMATS = [
    "Blitz (explicit)",
    "Bullet (explicit)",
    "Rapid (explicit)",
]


def calculate_results(df):
    magnus_results = []
    magnus_colors = []

    for _, row in df.iterrows():
        white = str(row["white"]).lower()
        black = str(row["black"]).lower()
        result = row["result"]

        if "carlsen" in white:
            magnus_colors.append("White")
            magnus_result = result
        elif "carlsen" in black:
            magnus_colors.append("Black")
            magnus_result = {
                "1-0": "0-1",
                "0-1": "1-0",
                "1/2-1/2": "1/2-1/2",
            }.get(result)
        else:
            magnus_colors.append("Unknown")
            magnus_result = None

        if magnus_result == "1-0":
            magnus_results.append("Magnus win")
        elif magnus_result == "0-1":
            magnus_results.append("Hikaru win")
        elif magnus_result == "1/2-1/2":
            magnus_results.append("Draw")
        else:
            magnus_results.append("Unknown")

    df["magnus_color"] = magnus_colors
    df["magnus_result"] = magnus_results

    return df


def summarize(df, group_columns):
    rows = []

    for keys, group in df.groupby(group_columns):
        if not isinstance(keys, tuple):
            keys = (keys,)

        counts = group["magnus_result"].value_counts()

        magnus_wins = counts.get("Magnus win", 0)
        draws = counts.get("Draw", 0)
        hikaru_wins = counts.get("Hikaru win", 0)

        games = magnus_wins + draws + hikaru_wins

        rows.append({
            **dict(zip(group_columns, keys)),
            "games": games,
            "magnus_wins": magnus_wins,
            "draws": draws,
            "hikaru_wins": hikaru_wins,
            "magnus_score_percent": (
                (magnus_wins + 0.5 * draws) / games * 100
                if games else 0
            ),
        })

    return pd.DataFrame(rows)


def main():
    print("Loading time-control data...")

    if not INPUT_FILE.exists():
        print(f"ERROR: Input file not found: {INPUT_FILE}")
        return

    df = pd.read_csv(INPUT_FILE)

    print(f"Records loaded: {len(df)}")

    required = [
        "refined_category",
        "white",
        "black",
        "result",
        "event",
    ]

    missing = [column for column in required if column not in df.columns]

    if missing:
        print("ERROR: Missing columns:", missing)
        print("Available columns:", df.columns.tolist())
        return

    df = df[df["refined_category"].isin(FORMATS)].copy()

    if df.empty:
        print("No explicitly classified games found.")
        return

    df = calculate_results(df)

    df = df[
        (df["magnus_result"] != "Unknown")
        & (df["magnus_color"] != "Unknown")
    ].copy()

    summary = summarize(df, ["refined_category"])

    by_color = summarize(
        df,
        ["refined_category", "magnus_color"]
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summary.to_csv(
        OUTPUT_DIR / "time_control_performance_summary.csv",
        index=False
    )

    by_color.to_csv(
        OUTPUT_DIR / "time_control_performance_by_color.csv",
        index=False
    )

    print("\n=== RESULTS BY TIME CONTROL CATEGORY ===")
    print(summary.to_string(index=False))

    print("\n=== RESULTS BY TIME CONTROL AND MAGNUS COLOR ===")
    print(by_color.to_string(index=False))

    print("\n=== EVENT SAMPLE SIZES ===")

    event_sizes = (
        df.groupby(["refined_category", "event"])
        .size()
        .reset_index(name="games")
    )

    print(event_sizes.to_string(index=False))

    print("\nSaved results:")
    print(" - data/processed/time_control_performance_summary.csv")
    print(" - data/processed/time_control_performance_by_color.csv")


if __name__ == "__main__":
    main()
