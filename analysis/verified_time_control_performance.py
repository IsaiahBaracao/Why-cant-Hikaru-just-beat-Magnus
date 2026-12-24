
from pathlib import Path

import pandas as pd


INPUT = Path(
    "data/processed/head_to_head_time_control_verified.csv"
)

OUTPUT_DIR = Path("data/processed")


def classify_analysis_group(category):
    """Create broader groups for sensitivity analysis."""

    blitz_categories = [
        "Blitz (explicit)",
        "Likely blitz (clock label)",
        "Likely blitz (Titled Tuesday)",
    ]

    bullet_categories = [
        "Bullet (explicit)",
        "Likely bullet (clock label)",
    ]

    rapid_categories = [
        "Rapid (explicit)",
        "Rapid (verified event format)",
    ]

    if category in blitz_categories:
        return "Blitz (inclusive)"

    if category in bullet_categories:
        return "Bullet (inclusive)"

    if category in rapid_categories:
        return "Rapid (verified)"

    if category == "Rapid-dominant (tiebreaks possible)":
        return "Rapid-dominant (uncertain)"

    if category.startswith("Mixed"):
        return "Mixed format"

    return "Other / unclassified"


def add_results(df):
    colors = []
    results = []

    for _, row in df.iterrows():
        white = str(row["white"]).lower()
        black = str(row["black"]).lower()
        result = str(row["result"]).strip()

        if "carlsen" in white:
            color = "White"
            magnus_result = result

        elif "carlsen" in black:
            color = "Black"
            magnus_result = {
                "1-0": "0-1",
                "0-1": "1-0",
                "1/2-1/2": "1/2-1/2",
            }.get(result)

        else:
            color = "Unknown"
            magnus_result = None

        if magnus_result == "1-0":
            outcome = "Magnus win"
        elif magnus_result == "0-1":
            outcome = "Hikaru win"
        elif magnus_result == "1/2-1/2":
            outcome = "Draw"
        else:
            outcome = "Unknown"

        colors.append(color)
        results.append(outcome)

    df["magnus_color"] = colors
    df["magnus_result"] = results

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

        if games == 0:
            continue

        rows.append({
            **dict(zip(group_columns, keys)),
            "games": games,
            "unique_events": group["event"].nunique(),
            "magnus_wins": magnus_wins,
            "draws": draws,
            "hikaru_wins": hikaru_wins,
            "magnus_score_percent": round(
                (magnus_wins + 0.5 * draws) / games * 100,
                2
            ),
        })

    return pd.DataFrame(rows)


def main():
    print("Loading verified time-control dataset...")

    if not INPUT.exists():
        print("ERROR: Verified dataset not found.")
        return

    df = pd.read_csv(INPUT)

    print(f"Records loaded: {len(df)}")

    required = [
        "event",
        "white",
        "black",
        "result",
        "verified_category",
    ]

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        print("ERROR: Missing columns:", missing)
        print("Available columns:", df.columns.tolist())
        return

    df = add_results(df)

    df = df[
        (df["magnus_result"] != "Unknown")
        & (df["magnus_color"] != "Unknown")
    ].copy()

    df["analysis_group"] = df["verified_category"].apply(
        classify_analysis_group
    )

    # 1. Individual verified categories.
    category_summary = summarize(
        df,
        ["verified_category"]
    )

    # 2. Broader sensitivity-analysis groups.
    group_summary = summarize(
        df,
        ["analysis_group"]
    )

    # 3. Performance by color within each analysis group.
    color_summary = summarize(
        df,
        ["analysis_group", "magnus_color"]
    )

    # 4. Event-level sample sizes.
    event_summary = (
        df.groupby(["analysis_group", "event"])
        .agg(games=("result", "size"))
        .reset_index()
        .sort_values(
            ["analysis_group", "games"],
            ascending=[True, False]
        )
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    category_summary.to_csv(
        OUTPUT_DIR / "verified_performance_by_category.csv",
        index=False
    )

    group_summary.to_csv(
        OUTPUT_DIR / "verified_performance_by_group.csv",
        index=False
    )

    color_summary.to_csv(
        OUTPUT_DIR / "verified_performance_by_color.csv",
        index=False
    )

    event_summary.to_csv(
        OUTPUT_DIR / "verified_performance_by_event.csv",
        index=False
    )

    print("\n=== PERFORMANCE BY INDIVIDUAL CATEGORY ===")
    print(category_summary.to_string(index=False))

    print("\n=== PERFORMANCE BY BROADER ANALYSIS GROUP ===")
    print(group_summary.to_string(index=False))

    print("\n=== PERFORMANCE BY GROUP AND MAGNUS COLOR ===")
    print(color_summary.to_string(index=False))

    print("\n=== EVENT SAMPLE SIZES ===")
    print(event_summary.to_string(index=False))

    print("\nSaved four result files in data/processed/")


if __name__ == "__main__":
    main()

