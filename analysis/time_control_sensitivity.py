
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------

INPUT_FILE = Path(
    "data/processed/head_to_head_time_control_verified.csv"
)

OUTPUT_DIR = Path("data/processed")

BOOTSTRAP_ITERATIONS = 2000
RANDOM_SEED = 42

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------

print("Loading verified time-control dataset...")

df = pd.read_csv(INPUT_FILE)

required_columns = {
    "event",
    "white",
    "black",
    "result",
    "verified_category",
}

missing = required_columns - set(df.columns)

if missing:
    raise ValueError(
        f"Missing required columns: {sorted(missing)}"
    )

print(f"Records loaded: {len(df)}")


# ---------------------------------------------------------
# IDENTIFY MAGNUS AND CALCULATE HIS SCORE
# ---------------------------------------------------------

def is_magnus(name):
    name = str(name).lower()
    return "carlsen" in name


def is_hikaru(name):
    name = str(name).lower()
    return "nakamura" in name


def get_magnus_color(row):
    if is_magnus(row["white"]):
        return "White"

    if is_magnus(row["black"]):
        return "Black"

    return None


def get_magnus_score(row):
    result = str(row["result"]).strip()

    magnus_color = row["magnus_color"]

    if magnus_color == "White":
        if result == "1-0":
            return 1.0
        if result == "0-1":
            return 0.0
        if result == "1/2-1/2":
            return 0.5

    elif magnus_color == "Black":
        if result == "0-1":
            return 1.0
        if result == "1-0":
            return 0.0
        if result == "1/2-1/2":
            return 0.5

    return np.nan


df["magnus_color"] = df.apply(get_magnus_color, axis=1)
df["magnus_score"] = df.apply(get_magnus_score, axis=1)

df = df.dropna(
    subset=["magnus_color", "magnus_score", "event"]
).copy()

print(f"Valid head-to-head games: {len(df)}")


# ---------------------------------------------------------
# DEFINE SENSITIVITY GROUPS
# ---------------------------------------------------------

GROUPS = {
    # Strictest classifications: explicit labels only
    "Blitz (strict)": [
        "Blitz (explicit)",
    ],

    "Bullet (strict)": [
        "Bullet (explicit)",
    ],

    "Rapid (strict)": [
        "Rapid (explicit)",
    ],

    # Broader classifications
    "Blitz (inclusive)": [
        "Blitz (explicit)",
        "Likely blitz (clock label)",
        "Likely blitz (Titled Tuesday)",
    ],

    "Bullet (inclusive)": [
        "Bullet (explicit)",
        "Likely bullet (clock label)",
    ],

    "Rapid (verified)": [
        "Rapid (explicit)",
        "Rapid (verified event format)",
    ],

    "Rapid-dominant (uncertain)": [
        "Rapid-dominant (tiebreaks possible)",
    ],

    "Mixed format": [
        "Mixed speed format",
        "Mixed rapid/blitz/Armageddon",
        "Mixed rapid/Armageddon",
    ],

    "Other / unclassified": [
        "Unclassified",
    ],
}


# ---------------------------------------------------------
# STATISTICS
# ---------------------------------------------------------

def summarize_games(data):
    games = len(data)

    if games == 0:
        return None

    magnus_wins = int(
        (data["magnus_score"] == 1.0).sum()
    )

    draws = int(
        (data["magnus_score"] == 0.5).sum()
    )

    hikaru_wins = int(
        (data["magnus_score"] == 0.0).sum()
    )

    score = data["magnus_score"].mean() * 100

    decisive = magnus_wins + hikaru_wins

    if decisive > 0:
        decisive_win_rate = (
            magnus_wins / decisive * 100
        )
    else:
        decisive_win_rate = np.nan

    return {
        "games": games,
        "unique_events": data["event"].nunique(),
        "magnus_wins": magnus_wins,
        "draws": draws,
        "hikaru_wins": hikaru_wins,
        "magnus_score_percent": round(score, 2),
        "decisive_games": decisive,
        "magnus_decisive_win_rate_percent": round(
            decisive_win_rate, 2
        ) if not np.isnan(decisive_win_rate) else np.nan,
    }


# ---------------------------------------------------------
# GAME-LEVEL BOOTSTRAP
# ---------------------------------------------------------

def game_bootstrap(data, iterations=BOOTSTRAP_ITERATIONS):
    values = data["magnus_score"].to_numpy()

    if len(values) < 2:
        return np.nan, np.nan

    rng = np.random.default_rng(RANDOM_SEED)

    estimates = []

    for _ in range(iterations):
        sample = rng.choice(
            values,
            size=len(values),
            replace=True,
        )

        estimates.append(sample.mean() * 100)

    lower, upper = np.percentile(
        estimates, [2.5, 97.5]
    )

    return round(lower, 2), round(upper, 2)


# ---------------------------------------------------------
# EVENT-CLUSTER BOOTSTRAP
# ---------------------------------------------------------

def event_cluster_bootstrap(
    data,
    iterations=BOOTSTRAP_ITERATIONS,
):
    events = data["event"].dropna().unique()

    # Too few event clusters for a dependable interval.
    if len(events) < 10:
        return np.nan, np.nan

    rng = np.random.default_rng(RANDOM_SEED)

    event_groups = {
        event: data.loc[
            data["event"] == event, "magnus_score"
        ].to_numpy()
        for event in events
    }

    estimates = []

    for _ in range(iterations):
        sampled_events = rng.choice(
            events,
            size=len(events),
            replace=True,
        )

        sampled_scores = np.concatenate([
            event_groups[event]
            for event in sampled_events
        ])

        estimates.append(
            sampled_scores.mean() * 100
        )

    lower, upper = np.percentile(
        estimates, [2.5, 97.5]
    )

    return round(lower, 2), round(upper, 2)


# ---------------------------------------------------------
# BUILD GROUP DATASETS
# ---------------------------------------------------------

group_results = []
color_results = []
event_exclusion_results = []

for group_name, categories in GROUPS.items():

    subset = df[
        df["verified_category"].isin(categories)
    ].copy()

    if subset.empty:
        continue

    stats = summarize_games(subset)

    game_low, game_high = game_bootstrap(subset)

    cluster_low, cluster_high = (
        event_cluster_bootstrap(subset)
    )

    # Identify the largest event in this group.
    largest_event = (
        subset["event"].value_counts().index[0]
    )

    largest_event_games = int(
        (subset["event"] == largest_event).sum()
    )

    without_largest = subset[
        subset["event"] != largest_event
    ]

    excluded_stats = summarize_games(without_largest)

    group_results.append({
        "analysis_group": group_name,
        **stats,
        "game_bootstrap_ci_lower": game_low,
        "game_bootstrap_ci_upper": game_high,
        "event_cluster_ci_lower": cluster_low,
        "event_cluster_ci_upper": cluster_high,
        "largest_event": largest_event,
        "largest_event_games": largest_event_games,
        "largest_event_share_percent": round(
            largest_event_games / len(subset) * 100, 2
        ),
        "score_without_largest_event": (
            excluded_stats["magnus_score_percent"]
            if excluded_stats else np.nan
        ),
        "games_without_largest_event": (
            excluded_stats["games"]
            if excluded_stats else 0
        ),
    })

    # Color comparison
    for color in ["White", "Black"]:

        color_subset = subset[
            subset["magnus_color"] == color
        ]

        color_stats = summarize_games(color_subset)

        if color_stats:
            color_results.append({
                "analysis_group": group_name,
                "magnus_color": color,
                **color_stats,
            })

    # Event-level results
    event_summary = (
        subset.groupby("event")
        .agg(
            games=("magnus_score", "size"),
            magnus_score_percent=(
                "magnus_score",
                lambda x: round(x.mean() * 100, 2)
            ),
        )
        .reset_index()
    )

    event_summary["analysis_group"] = group_name

    event_exclusion_results.extend(
        event_summary.to_dict("records")
    )


# ---------------------------------------------------------
# SAVE RESULTS
# ---------------------------------------------------------

group_df = pd.DataFrame(group_results)

color_df = pd.DataFrame(color_results)

event_df = pd.DataFrame(event_exclusion_results)


group_df.to_csv(
    OUTPUT_DIR / "time_control_sensitivity_groups.csv",
    index=False,
)

color_df.to_csv(
    OUTPUT_DIR / "time_control_sensitivity_color.csv",
    index=False,
)

event_df.to_csv(
    OUTPUT_DIR / "time_control_sensitivity_events.csv",
    index=False,
)


# ---------------------------------------------------------
# DISPLAY RESULTS
# ---------------------------------------------------------

print("\n=== TIME-CONTROL SENSITIVITY ANALYSIS ===")

display_columns = [
    "analysis_group",
    "games",
    "unique_events",
    "magnus_score_percent",
    "game_bootstrap_ci_lower",
    "game_bootstrap_ci_upper",
    "event_cluster_ci_lower",
    "event_cluster_ci_upper",
    "largest_event_share_percent",
    "score_without_largest_event",
]

print(
    group_df[display_columns].to_string(index=False)
)


print("\n=== PERFORMANCE BY MAGNUS COLOR ===")

print(
    color_df[
        [
            "analysis_group",
            "magnus_color",
            "games",
            "magnus_score_percent",
        ]
    ].to_string(index=False)
)


print("\n=== LARGEST EVENTS BY GROUP ===")

for group_name in GROUPS:

    subset = event_df[
        event_df["analysis_group"] == group_name
    ]

    if subset.empty:
        continue

    print(f"\n{group_name}")

    print(
        subset.sort_values(
            "games", ascending=False
        ).head(5).to_string(index=False)
    )


print("\n=== INTERPRETATION WARNINGS ===")

print(
    "- Game-level bootstrap intervals do not account "
    "for event clustering."
)

print(
    "- Event-cluster intervals are omitted when fewer "
    "than 10 event labels are available."
)

print(
    "- Event labels are not necessarily independent "
    "tournament clusters."
)

print(
    "- Removing the largest event is a sensitivity "
    "check, not a replacement for the full result."
)

print(
    "- These are observational head-to-head results, "
    "not causal estimates of time-control effects."
)

print("\nSaved three result files in data/processed/")
