
from pathlib import Path
from math import comb, sqrt
import random
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "head_to_head_games.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

BOOTSTRAP_SAMPLES = 10000
RANDOM_SEED = 42


def wilson_interval(successes, total, z=1.96):
    if total == 0:
        return float("nan"), float("nan")

    p = successes / total
    denominator = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denominator
    margin = z * sqrt(
        p * (1 - p) / total + z**2 / (4 * total**2)
    ) / denominator

    return center - margin, center + margin


def exact_binomial_test(successes, total):
    if total == 0:
        return float("nan")

    lower = sum(comb(total, k) for k in range(successes + 1))
    upper = sum(comb(total, k) for k in range(successes, total + 1))

    return min(1.0, 2 * min(lower, upper) * (0.5 ** total))


def bootstrap_mean_interval(scores, samples=BOOTSTRAP_SAMPLES):
    if not scores:
        return float("nan"), float("nan")

    rng = random.Random(RANDOM_SEED)
    n = len(scores)
    means = []

    for _ in range(samples):
        sample = [rng.choice(scores) for _ in range(n)]
        means.append(sum(sample) / n)

    means.sort()

    return means[int(0.025 * samples)], means[int(0.975 * samples)]


def analyze_group(df, group_name):
    total = len(df)

    magnus_wins = int((df["outcome"] == "Magnus win").sum())
    hikaru_wins = int((df["outcome"] == "Hikaru win").sum())
    draws = int((df["outcome"] == "Draw").sum())

    decisive = magnus_wins + hikaru_wins

    scores = (
        (df["outcome"] == "Magnus win").astype(float)
        + 0.5 * (df["outcome"] == "Draw").astype(float)
    ).tolist()

    mean_score = sum(scores) / total if total else float("nan")
    score_ci = bootstrap_mean_interval(scores)

    decisive_rate = magnus_wins / decisive if decisive else float("nan")
    decisive_ci = wilson_interval(magnus_wins, decisive)

    return {
        "group": group_name,
        "total_games": total,
        "magnus_wins": magnus_wins,
        "hikaru_wins": hikaru_wins,
        "draws": draws,
        "magnus_score_percentage": round(mean_score * 100, 2),
        "score_ci_lower": round(score_ci[0] * 100, 2),
        "score_ci_upper": round(score_ci[1] * 100, 2),
        "decisive_games": decisive,
        "magnus_decisive_win_rate": round(decisive_rate * 100, 2),
        "decisive_ci_lower": round(decisive_ci[0] * 100, 2),
        "decisive_ci_upper": round(decisive_ci[1] * 100, 2),
        "binomial_p_value": exact_binomial_test(magnus_wins, decisive),
    }


def main():
    print("\n=== STATISTICAL ANALYSIS ===")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Missing {INPUT_FILE}. Run the head-to-head analysis first."
        )

    df = pd.read_csv(INPUT_FILE)

    required = {"outcome", "magnus_color"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV must contain columns: {required}")

    df = df[df["outcome"].isin(
        ["Magnus win", "Hikaru win", "Draw"]
    )].copy()

    results = [analyze_group(df, "Overall")]

    for color in ["White", "Black"]:
        subset = df[df["magnus_color"] == color]
        if not subset.empty:
            results.append(analyze_group(subset, color))

    results_df = pd.DataFrame(results)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_file = OUTPUT_DIR / "statistical_analysis.csv"
    results_df.to_csv(output_file, index=False)

    print("\nRESULTS")
    print(results_df.to_string(index=False))

    print(f"\nStatistical report saved to: {output_file}")


if __name__ == "__main__":
    main()
