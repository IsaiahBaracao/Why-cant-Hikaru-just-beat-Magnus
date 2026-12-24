
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import (
    chi2_contingency,
    fisher_exact,
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "data" / "processed" / "head_to_head_games.csv"
)

OUTPUT_DIR = ROOT / "data" / "processed"

BOOTSTRAP_REPS = 10_000
PERMUTATION_REPS = 20_000
RANDOM_SEED = 42

MAGNUS = "Magnus Carlsen"
HIKARU = "Hikaru Nakamura"


# ============================================================
# COLUMN DETECTION
# ============================================================

def find_column(df, candidates):

    normalized = {
        str(column).lower().replace("_", "").replace(" ", ""):
        column
        for column in df.columns
    }

    for candidate in candidates:

        key = candidate.lower().replace("_", "").replace(" ", "")

        if key in normalized:
            return normalized[key]

    raise ValueError(
        f"Could not find any of these columns: {candidates}\n"
        f"Available columns: {list(df.columns)}"
    )


# ============================================================
# ERA CLASSIFICATION
# ============================================================

def classify_era(year):

    if 2005 <= year <= 2015:
        return "Early"

    elif 2016 <= year <= 2020:
        return "Middle"

    elif 2021 <= year <= 2026:
        return "Recent"

    return np.nan


# ============================================================
# OUTCOME MAPPING
# ============================================================

def get_magnus_score(row):

    result = str(row["result"]).strip()
    color = str(row["magnus_color"]).strip().lower()

    if result == "1/2-1/2":
        return 0.5

    if color == "white":

        if result == "1-0":
            return 1.0

        if result == "0-1":
            return 0.0

    elif color == "black":

        if result == "0-1":
            return 1.0

        if result == "1-0":
            return 0.0

    return np.nan


def get_result_label(score):

    if score == 1.0:
        return "Magnus win"

    elif score == 0.5:
        return "Draw"

    return "Hikaru win"


# ============================================================
# CONFIDENCE INTERVALS
# ============================================================

def wilson_interval(successes, total, z=1.96):

    if total == 0:
        return np.nan, np.nan

    p = successes / total

    denominator = 1 + z**2 / total

    center = (
        p + z**2 / (2 * total)
    ) / denominator

    margin = (
        z
        * np.sqrt(
            p * (1 - p) / total
            + z**2 / (4 * total**2)
        )
        / denominator
    )

    return center - margin, center + margin


def bootstrap_score_ci(scores, rng):

    scores = np.asarray(scores, dtype=float)

    if len(scores) == 0:
        return np.nan, np.nan

    samples = rng.choice(
        scores,
        size=(BOOTSTRAP_REPS, len(scores)),
        replace=True,
    )

    bootstrap_means = samples.mean(axis=1)

    return (
        np.percentile(bootstrap_means, 2.5),
        np.percentile(bootstrap_means, 97.5),
    )


# ============================================================
# GROUP SUMMARY
# ============================================================

def summarize_group(group, rng):

    scores = group["magnus_score"].to_numpy()

    total = len(scores)

    magnus_wins = int(np.sum(scores == 1.0))
    draws = int(np.sum(scores == 0.5))
    hikaru_wins = int(np.sum(scores == 0.0))

    magnus_score = scores.mean() * 100

    decisive = scores[scores != 0.5]

    if len(decisive) > 0:

        decisive_wins = int(np.sum(decisive == 1.0))

        decisive_rate = (
            decisive_wins / len(decisive) * 100
        )

        decisive_ci = wilson_interval(
            decisive_wins,
            len(decisive),
        )

    else:

        decisive_rate = np.nan
        decisive_ci = (np.nan, np.nan)

    score_ci = bootstrap_score_ci(
        scores,
        rng,
    )

    return {

        "games": total,

        "magnus_wins": magnus_wins,
        "draws": draws,
        "hikaru_wins": hikaru_wins,

        "magnus_score_percent": magnus_score,

        "score_ci_lower": score_ci[0] * 100,
        "score_ci_upper": score_ci[1] * 100,

        "decisive_games": len(decisive),

        "magnus_decisive_win_rate_percent": decisive_rate,

        "decisive_ci_lower": decisive_ci[0] * 100,
        "decisive_ci_upper": decisive_ci[1] * 100,

    }


# ============================================================
# PERMUTATION TEST
# ============================================================

def permutation_test_early_recent(early, recent, rng):

    early = np.asarray(early)
    recent = np.asarray(recent)

    observed = recent.mean() - early.mean()

    combined = np.concatenate([early, recent])

    early_size = len(early)

    count = 0

    for _ in range(PERMUTATION_REPS):

        shuffled = rng.permutation(combined)

        perm_early = shuffled[:early_size]
        perm_recent = shuffled[early_size:]

        difference = (
            perm_recent.mean() - perm_early.mean()
        )

        if abs(difference) >= abs(observed):
            count += 1

    p_value = (count + 1) / (PERMUTATION_REPS + 1)

    return observed, p_value


# ============================================================
# COLOR ANALYSIS
# ============================================================

def analyze_by_color(df, rng):

    rows = []

    for era in ["Early", "Middle", "Recent"]:

        for color in ["White", "Black"]:

            group = df[
                (df["era"] == era)
                & (df["magnus_color"] == color)
            ]

            if group.empty:
                continue

            summary = summarize_group(group, rng)

            summary["era"] = era
            summary["magnus_color"] = color

            rows.append(summary)

    return pd.DataFrame(rows)


# ============================================================
# STATISTICAL TESTS
# ============================================================

def run_statistical_tests(df, rng):

    results = []

    # --------------------------------------------------------
    # 1. ERA VS GAME RESULT
    # --------------------------------------------------------

    contingency = pd.crosstab(
        df["era"],
        df["result_label"],
    )

    chi2, p_value, dof, expected = chi2_contingency(
        contingency
    )

    results.append({

        "test": "Era vs result chi-square",

        "statistic": chi2,
        "p_value": p_value,
        "degrees_of_freedom": dof,

    })

    # --------------------------------------------------------
    # 2. RECENT VS EARLY SCORE
    # --------------------------------------------------------

    early = df.loc[
        df["era"] == "Early",
        "magnus_score",
    ].to_numpy()

    recent = df.loc[
        df["era"] == "Recent",
        "magnus_score",
    ].to_numpy()

    difference, permutation_p = permutation_test_early_recent(
        early,
        recent,
        rng,
    )

    combined = np.concatenate([early, recent])

    bootstrap_differences = []

    for _ in range(BOOTSTRAP_REPS):

        sample_early = rng.choice(
            early,
            size=len(early),
            replace=True,
        )

        sample_recent = rng.choice(
            recent,
            size=len(recent),
            replace=True,
        )

        bootstrap_differences.append(
            sample_recent.mean() - sample_early.mean()
        )

    ci_lower, ci_upper = np.percentile(
        bootstrap_differences,
        [2.5, 97.5],
    )

    results.append({

        "test": "Recent minus Early score",

        "statistic": difference * 100,

        "ci_lower": ci_lower * 100,
        "ci_upper": ci_upper * 100,

        "p_value": permutation_p,

    })

    # --------------------------------------------------------
    # 3. DECISIVE GAME FISHER TEST
    # --------------------------------------------------------

    early_decisive = df[
        (df["era"] == "Early")
        & (df["magnus_score"] != 0.5)
    ]

    recent_decisive = df[
        (df["era"] == "Recent")
        & (df["magnus_score"] != 0.5)
    ]

    table = [

        [
            int((early_decisive["magnus_score"] == 1).sum()),
            int((early_decisive["magnus_score"] == 0).sum()),
        ],

        [
            int((recent_decisive["magnus_score"] == 1).sum()),
            int((recent_decisive["magnus_score"] == 0).sum()),
        ],

    ]

    odds_ratio, fisher_p = fisher_exact(table)

    results.append({

        "test": "Recent vs Early decisive wins",

        "statistic": odds_ratio,
        "p_value": fisher_p,

    })

    # --------------------------------------------------------
    # 4. COLOR-SPECIFIC RECENT VS EARLY
    # --------------------------------------------------------

    for color in ["White", "Black"]:

        early_color = df[
            (df["era"] == "Early")
            & (df["magnus_color"] == color)
        ]["magnus_score"].to_numpy()

        recent_color = df[
            (df["era"] == "Recent")
            & (df["magnus_color"] == color)
        ]["magnus_score"].to_numpy()

        if len(early_color) == 0 or len(recent_color) == 0:
            continue

        difference, p = permutation_test_early_recent(
            early_color,
            recent_color,
            rng,
        )

        results.append({

            "test": f"{color}: Recent minus Early",

            "statistic": difference * 100,
            "p_value": p,

        })

    return pd.DataFrame(results)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("MAGNUS VS HIKARU: HEAD-TO-HEAD ERA ANALYSIS")
    print("=" * 70)

    rng = np.random.default_rng(RANDOM_SEED)

    print("\nLoading head-to-head games...")

    df = pd.read_csv(INPUT_FILE)

    date_col = find_column(
        df,
        ["date", "game_date"],
    )

    result_col = find_column(
        df,
        ["result", "game_result"],
    )

    color_col = find_column(
        df,
        ["magnus_color", "carlsen_color"],
    )

    df = df.rename(columns={
        date_col: "date",
        result_col: "result",
        color_col: "magnus_color",
    })

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce",
    )

    df["year"] = df["date"].dt.year

    df["era"] = df["year"].apply(classify_era)

    df["magnus_score"] = df.apply(
        get_magnus_score,
        axis=1,
    )

    df = df.dropna(
        subset=[
            "era",
            "magnus_score",
        ]
    ).copy()

    df["result_label"] = df["magnus_score"].apply(
        get_result_label
    )

    print(f"Games analyzed: {len(df)}")

    # --------------------------------------------------------
    # OVERALL ERA ANALYSIS
    # --------------------------------------------------------

    print("\n=== HEAD-TO-HEAD RESULTS BY ERA ===")

    era_rows = []

    for era in ["Early", "Middle", "Recent"]:

        group = df[df["era"] == era]

        if group.empty:
            continue

        summary = summarize_group(
            group,
            rng,
        )

        summary["era"] = era

        era_rows.append(summary)

    era_summary = pd.DataFrame(era_rows)

    print(
        era_summary.round(3).to_string(index=False)
    )

    # --------------------------------------------------------
    # COLOR ANALYSIS
    # --------------------------------------------------------

    print("\n=== RESULTS BY ERA AND MAGNUS COLOR ===")

    color_summary = analyze_by_color(
        df,
        rng,
    )

    print(
        color_summary.round(3).to_string(index=False)
    )

    # --------------------------------------------------------
    # STATISTICAL TESTS
    # --------------------------------------------------------

    print("\n=== STATISTICAL TESTS ===")

    tests = run_statistical_tests(
        df,
        rng,
    )

    print(
        tests.round(5).to_string(index=False)
    )

    # --------------------------------------------------------
    # SAVE OUTPUTS
    # --------------------------------------------------------

    era_summary.to_csv(
        OUTPUT_DIR / "head_to_head_by_era.csv",
        index=False,
    )

    color_summary.to_csv(
        OUTPUT_DIR / "head_to_head_by_era_and_color.csv",
        index=False,
    )

    tests.to_csv(
        OUTPUT_DIR / "head_to_head_era_statistical_tests.csv",
        index=False,
    )

    print("\nSaved files:")

    print("data/processed/head_to_head_by_era.csv")
    print("data/processed/head_to_head_by_era_and_color.csv")
    print("data/processed/head_to_head_era_statistical_tests.csv")

    print("\nERA ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()
