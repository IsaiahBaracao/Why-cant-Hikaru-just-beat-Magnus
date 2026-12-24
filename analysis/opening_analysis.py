
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "head_to_head_games.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

MIN_GAMES = 5


def load_data():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Missing dataset: {INPUT_FILE}. Run python main.py first."
        )

    df = pd.read_csv(INPUT_FILE)

    required = {"eco", "outcome", "magnus_color"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    valid_outcomes = ["Magnus win", "Hikaru win", "Draw"]
    df = df[df["outcome"].isin(valid_outcomes)].copy()

    # Use ECO as the reliable opening identifier.
    df["eco"] = df["eco"].fillna("Unknown").astype(str).str.strip()
    df.loc[df["eco"] == "", "eco"] = "Unknown"

    if "opening" not in df.columns:
        df["opening"] = "Unknown"

    df["opening"] = df["opening"].fillna("Unknown")
    df["opening"] = df["opening"].astype(str).str.strip()

    # Use ECO when the opening name is missing.
    df.loc[
        df["opening"].isin(["", "Unknown", "nan"]),
        "opening"
    ] = "ECO " + df["eco"]

    return df


def summarize_openings(df, group_columns):
    grouped = df.groupby(group_columns, dropna=False)

    records = []

    for group, games in grouped:
        if not isinstance(group, tuple):
            group = (group,)

        magnus_wins = int(
            (games["outcome"] == "Magnus win").sum()
        )
        hikaru_wins = int(
            (games["outcome"] == "Hikaru win").sum()
        )
        draws = int(
            (games["outcome"] == "Draw").sum()
        )

        total = len(games)

        magnus_points = magnus_wins + 0.5 * draws
        magnus_score = magnus_points / total * 100

        record = dict(zip(group_columns, group))

        record.update({
            "games": total,
            "magnus_wins": magnus_wins,
            "hikaru_wins": hikaru_wins,
            "draws": draws,
            "magnus_score_percentage": round(magnus_score, 2),
            "draw_percentage": round(draws / total * 100, 2),
        })

        records.append(record)

    return pd.DataFrame(records)


def main():
    print("\n=== OPENING ANALYSIS ===")

    df = load_data()

    # ECO-level analysis.
    eco_results = summarize_openings(df, ["eco"])

    eco_results = eco_results.sort_values(
        ["games", "magnus_score_percentage"],
        ascending=[False, False]
    )

    # Opening-name analysis.
    name_results = summarize_openings(
        df,
        ["eco", "opening"]
    )

    name_results = name_results.sort_values(
        ["games", "magnus_score_percentage"],
        ascending=[False, False]
    )

    # Compare openings when Magnus plays White or Black.
    color_results = summarize_openings(
        df,
        ["magnus_color", "eco"]
    )

    color_results = color_results.sort_values(
        ["magnus_color", "games"],
        ascending=[True, False]
    )

    # Broad ECO families: A, B, C, D, E.
    df["eco_family"] = df["eco"].str[0].str.upper()

    family_results = summarize_openings(
        df,
        ["eco_family"]
    )

    family_results = family_results.sort_values(
        "eco_family"
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    eco_results.to_csv(
        OUTPUT_DIR / "opening_by_eco.csv",
        index=False
    )

    name_results.to_csv(
        OUTPUT_DIR / "opening_by_name.csv",
        index=False
    )

    color_results.to_csv(
        OUTPUT_DIR / "opening_by_color.csv",
        index=False
    )

    family_results.to_csv(
        OUTPUT_DIR / "opening_by_family.csv",
        index=False
    )

    print(f"\nTotal games analyzed: {len(df)}")
    print(f"Unique ECO codes: {df['eco'].nunique()}")

    print("\nMOST FREQUENT OPENINGS")
    print(eco_results.head(15).to_string(index=False))

    print(f"\nOPENINGS WITH AT LEAST {MIN_GAMES} GAMES")

    reliable = eco_results[
        eco_results["games"] >= MIN_GAMES
    ]

    print("\nHighest Magnus scores:")
    print(
        reliable.sort_values(
            "magnus_score_percentage",
            ascending=False
        ).head(10).to_string(index=False)
    )

    print("\nLowest Magnus scores:")
    print(
        reliable.sort_values(
            "magnus_score_percentage"
        ).head(10).to_string(index=False)
    )

    print("\nPERFORMANCE BY ECO FAMILY")
    print(family_results.to_string(index=False))

    print("\nOPENING REPORTS SAVED:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
