from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact
from statsmodels.stats.proportion import proportion_confint


INPUT_FILE = Path("data/processed/head_to_head_games.csv")
OUTPUT_DIR = Path("data/processed")

RANDOM_SEED = 42
BOOTSTRAP_ITERATIONS = 10000
PERMUTATION_ITERATIONS = 20000

ERA_ORDER = ["Early", "Middle", "Recent"]
COLOR_ORDER = ["White", "Black"]


def assign_era(year):
    if 2005 <= year <= 2015:
        return "Early"
    elif 2016 <= year <= 2020:
        return "Middle"
    elif 2021 <= year <= 2026:
        return "Recent"
    return None


def determine_magnus_outcome(row):
    result = str(row["result"]).strip()
    color = str(row["magnus_color"]).strip().title()

    if result == "1/2-1/2":
        return "Draw"

    if result == "1-0":
        return "Win" if color == "White" else "Loss"

    if result == "0-1":
        return "Win" if color == "Black" else "Loss"

    return None


def wilson_interval(successes, total):
    if total == 0:
        return np.nan, np.nan

    lower, upper = proportion_confint(
        count=successes,
        nobs=total,
        alpha=0.05,
        method="wilson"
    )

    return lower * 100, upper * 100


def bootstrap_score_ci(values, rng):
    values = np.asarray(values, dtype=float)

    if len(values) == 0:
        return np.nan, np.nan

    samples = rng.choice(
        values,
        size=(BOOTSTRAP_ITERATIONS, len(values)),
        replace=True
    )

    scores = samples.mean(axis=1) * 100

    return (
        np.percentile(scores, 2.5),
        np.percentile(scores, 97.5)
    )


def compare_score_rates(early_values, recent_values, rng):
    """
    Returns:
    - Recent minus Early score percentage points
    - Bootstrap 95% confidence interval
    - Two-sided permutation p-value
    """

    early_values = np.asarray(early_values, dtype=float)
    recent_values = np.asarray(recent_values, dtype=float)

    if len(early_values) == 0 or len(recent_values) == 0:
        return np.nan, np.nan, np.nan, np.nan

    observed = (
        recent_values.mean() - early_values.mean()
    ) * 100

    early_samples = rng.choice(
        early_values,
        size=(BOOTSTRAP_ITERATIONS, len(early_values)),
        replace=True
    )

    recent_samples = rng.choice(
        recent_values,
        size=(BOOTSTRAP_ITERATIONS, len(recent_values)),
        replace=True
    )

    bootstrap_differences = (
        recent_samples.mean(axis=1)
        - early_samples.mean(axis=1)
    ) * 100

    ci_lower, ci_upper = np.percentile(
        bootstrap_differences,
        [2.5, 97.5]
    )

    combined = np.concatenate([early_values, recent_values])
    n_early = len(early_values)

    permutation_differences = np.empty(
        PERMUTATION_ITERATIONS
    )

    for i in range(PERMUTATION_ITERATIONS):
        shuffled = rng.permutation(combined)

        permutation_differences[i] = (
            shuffled[n_early:].mean()
            - shuffled[:n_early].mean()
        ) * 100

    p_value = (
        np.sum(
            np.abs(permutation_differences) >= abs(observed)
        ) + 1
    ) / (PERMUTATION_ITERATIONS + 1)

    return observed, ci_lower, ci_upper, p_value


def summarize_group(group, rng):
    total = len(group)

    wins = int((group["magnus_outcome"] == "Win").sum())
    draws = int((group["magnus_outcome"] == "Draw").sum())
    losses = int((group["magnus_outcome"] == "Loss").sum())

    decisive = wins + losses

    score = (
        wins + 0.5 * draws
    ) / total * 100 if total else np.nan

    decisive_win_rate = (
        wins / decisive * 100 if decisive else np.nan
    )

    win_ci_low, win_ci_high = wilson_interval(
        wins, total
    )

    decisive_ci_low, decisive_ci_high = wilson_interval(
        wins, decisive
    )

    score_ci_low, score_ci_high = bootstrap_score_ci(
        group["magnus_points"].values,
        rng
    )

    return {
        "games": total,
        "magnus_wins": wins,
        "draws": draws,
        "hikaru_wins": losses,
        "magnus_score_percent": round(score, 2),
        "score_ci_lower": round(score_ci_low, 2),
        "score_ci_upper": round(score_ci_high, 2),
        "magnus_win_rate_percent": round(
            wins / total * 100, 2
        ) if total else np.nan,
        "win_ci_lower": round(win_ci_low, 2),
        "win_ci_upper": round(win_ci_high, 2),
        "decisive_games": decisive,
        "magnus_decisive_win_rate_percent": round(
            decisive_win_rate, 2
        ) if decisive else np.nan,
        "decisive_ci_lower": round(decisive_ci_low, 2),
        "decisive_ci_upper": round(decisive_ci_high, 2),
    }


def fisher_comparison(early, recent):
    early_wins = int(
        (early["magnus_outcome"] == "Win").sum()
    )
    early_losses = int(
        (early["magnus_outcome"] == "Loss").sum()
    )

    recent_wins = int(
        (recent["magnus_outcome"] == "Win").sum()
    )
    recent_losses = int(
        (recent["magnus_outcome"] == "Loss").sum()
    )

    if (
        early_wins + early_losses == 0
        or recent_wins + recent_losses == 0
    ):
        return np.nan, np.nan

    odds_ratio, p_value = fisher_exact(
        [
            [early_wins, early_losses],
            [recent_wins, recent_losses]
        ]
    )

    return odds_ratio, p_value


def main():
    rng = np.random.default_rng(RANDOM_SEED)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading head-to-head games...")

    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        "date",
        "magnus_color",
        "result"
    ]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    df["year"] = df["date"].dt.year

    df["era"] = df["year"].apply(assign_era)

    df["magnus_outcome"] = df.apply(
        determine_magnus_outcome,
        axis=1
    )

    df = df.dropna(
        subset=[
            "era",
            "magnus_outcome"
        ]
    ).copy()

    df["magnus_points"] = df["magnus_outcome"].map({
        "Win": 1.0,
        "Draw": 0.5,
        "Loss": 0.0
    })

    df["era"] = pd.Categorical(
        df["era"],
        categories=ERA_ORDER,
        ordered=True
    )

    df["magnus_color"] = df["magnus_color"].str.title()

    print(f"Games analyzed: {len(df)}")

    # --------------------------------------------------
    # 1. RESULTS BY ERA
    # --------------------------------------------------

    era_rows = []

    for era in ERA_ORDER:
        group = df[df["era"] == era]

        metrics = summarize_group(group, rng)
        metrics["era"] = era

        era_rows.append(metrics)

    era_summary = pd.DataFrame(era_rows)

    era_summary = era_summary[
        ["era"] + [
            column for column in era_summary.columns
            if column != "era"
        ]
    ]

    era_summary.to_csv(
        OUTPUT_DIR / "head_to_head_by_era.csv",
        index=False
    )

    # --------------------------------------------------
    # 2. RESULTS BY ERA AND COLOR
    # --------------------------------------------------

    color_rows = []

    for era in ERA_ORDER:
        for color in COLOR_ORDER:
            group = df[
                (df["era"] == era)
                & (df["magnus_color"] == color)
            ]

            metrics = summarize_group(group, rng)

            metrics["era"] = era
            metrics["magnus_color"] = color

            color_rows.append(metrics)

    color_summary = pd.DataFrame(color_rows)

    color_summary.to_csv(
        OUTPUT_DIR / "head_to_head_by_era_and_color.csv",
        index=False
    )

    # --------------------------------------------------
    # 3. OVERALL ERA-RESULT ASSOCIATION
    # --------------------------------------------------

    contingency = pd.crosstab(
        df["era"],
        df["magnus_outcome"]
    )

    contingency = contingency.reindex(
        index=ERA_ORDER,
        columns=["Win", "Draw", "Loss"],
        fill_value=0
    )

    chi2, chi_p, degrees_freedom, _ = chi2_contingency(
        contingency
    )

    tests = [{
        "comparison": "Overall era vs game result",
        "test": "Chi-square",
        "statistic": chi2,
        "p_value": chi_p,
        "odds_ratio": np.nan,
        "difference_pp": np.nan,
        "ci_lower_pp": np.nan,
        "ci_upper_pp": np.nan
    }]

    # --------------------------------------------------
    # 4. EARLY VS RECENT SCORE COMPARISONS
    # --------------------------------------------------

    comparisons = [
        ("All games", None),
        ("Magnus as White", "White"),
        ("Magnus as Black", "Black")
    ]

    for label, color in comparisons:
        subset = df.copy()

        if color is not None:
            subset = subset[
                subset["magnus_color"] == color
            ]

        early = subset[subset["era"] == "Early"]
        recent = subset[subset["era"] == "Recent"]

        difference, lower, upper, p_value = (
            compare_score_rates(
                early["magnus_points"].values,
                recent["magnus_points"].values,
                rng
            )
        )

        odds_ratio, fisher_p = fisher_comparison(
            early,
            recent
        )

        tests.append({
            "comparison": f"{label}: Recent minus Early",
            "test": "Permutation test on score",
            "statistic": np.nan,
            "p_value": p_value,
            "odds_ratio": odds_ratio,
            "difference_pp": difference,
            "ci_lower_pp": lower,
            "ci_upper_pp": upper
        })

        tests.append({
            "comparison": f"{label}: Decisive wins",
            "test": "Fisher exact test",
            "statistic": np.nan,
            "p_value": fisher_p,
            "odds_ratio": odds_ratio,
            "difference_pp": np.nan,
            "ci_lower_pp": np.nan,
            "ci_upper_pp": np.nan
        })

    test_summary = pd.DataFrame(tests)

    test_summary.to_csv(
        OUTPUT_DIR / "head_to_head_era_statistical_tests.csv",
        index=False
    )

    # --------------------------------------------------
    # 5. PRINT RESULTS
    # --------------------------------------------------

    print("\n=== HEAD-TO-HEAD RESULTS BY ERA ===")

    print(
        era_summary[
            [
                "era",
                "games",
                "magnus_wins",
                "draws",
                "hikaru_wins",
                "magnus_score_percent",
                "score_ci_lower",
                "score_ci_upper"
            ]
        ].to_string(index=False)
    )

    print("\n=== RESULTS BY ERA AND MAGNUS'S COLOR ===")

    print(
        color_summary[
            [
                "era",
                "magnus_color",
                "games",
                "magnus_wins",
                "draws",
                "hikaru_wins",
                "magnus_score_percent",
                "score_ci_lower",
                "score_ci_upper"
            ]
        ].to_string(index=False)
    )

    print("\n=== STATISTICAL TESTS ===")

    print(
        test_summary.to_string(index=False)
    )

    print("\n=== FILES SAVED ===")
    print("data/processed/head_to_head_by_era.csv")
    print("data/processed/head_to_head_by_era_and_color.csv")
    print("data/processed/head_to_head_era_statistical_tests.csv")

    print("\nAnalysis complete.")


if __name__ == "__main__":
    main()