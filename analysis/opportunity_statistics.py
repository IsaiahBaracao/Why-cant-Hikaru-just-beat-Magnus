
import pandas as pd
import numpy as np
from scipy.stats import binomtest
from pathlib import Path


INPUT_FILE = Path("data/processed/winning_opportunity_analysis.csv")
OUTPUT_DIR = Path("data/processed")

BOOTSTRAP_ITERATIONS = 5000
RANDOM_SEED = 42

PLAYERS = ["Hikaru Nakamura", "Magnus Carlsen"]


def wilson_interval(successes, total, z=1.96):
    """Calculate a 95% Wilson confidence interval."""

    if total == 0:
        return np.nan, np.nan

    p = successes / total
    denominator = 1 + z**2 / total

    center = (
        p + z**2 / (2 * total)
    ) / denominator

    margin = (
        z * np.sqrt(
            p * (1 - p) / total
            + z**2 / (4 * total**2)
        )
    ) / denominator

    return center - margin, center + margin


def exact_mcnemar(hikaru_values, magnus_values):
    """
    Exact McNemar test for paired binary observations.
    """

    hikaru_values = np.asarray(hikaru_values, dtype=bool)
    magnus_values = np.asarray(magnus_values, dtype=bool)

    hikaru_only = np.sum(hikaru_values & ~magnus_values)
    magnus_only = np.sum(~hikaru_values & magnus_values)

    discordant = hikaru_only + magnus_only

    if discordant == 0:
        p_value = 1.0
    else:
        p_value = binomtest(
            min(hikaru_only, magnus_only),
            discordant,
            0.5,
            alternative="two-sided"
        ).pvalue

    return {
        "matched_games": len(hikaru_values),
        "hikaru_only": int(hikaru_only),
        "magnus_only": int(magnus_only),
        "p_value": p_value
    }


def calculate_metrics(data):
    """Calculate conditional game-level performance rates."""

    results = []

    for player in PLAYERS:

        player_data = data[
            data["beneficiary"] == player
        ].copy()

        # Opportunity creation:
        # Games in which the player received a serious error.
        total_error_games = len(player_data)

        opportunities = player_data[
            player_data["opportunity_created"]
        ]

        # Opportunity preservation.
        preserved = player_data[
            player_data["opportunity_preserved"]
        ]

        metrics = [
            (
                "Opportunity creation",
                int(player_data["opportunity_created"].sum()),
                total_error_games
            ),
            (
                "Opportunity preservation",
                len(preserved),
                len(opportunities)
            ),
            (
                "Win after opportunity",
                int((opportunities["outcome"] == "Win").sum()),
                len(opportunities)
            ),
            (
                "Win after preservation",
                int((preserved["outcome"] == "Win").sum()),
                len(preserved)
            )
        ]

        for metric, successes, total in metrics:

            rate = successes / total if total else np.nan

            lower, upper = wilson_interval(
                successes,
                total
            )

            results.append({
                "player": player,
                "metric": metric,
                "successes": successes,
                "total": total,
                "rate_percent": round(rate * 100, 2)
                if total else np.nan,
                "ci_lower_percent": round(lower * 100, 2)
                if total else np.nan,
                "ci_upper_percent": round(upper * 100, 2)
                if total else np.nan
            })

    return pd.DataFrame(results)


def paired_tests(data):
    """Run exact paired tests on games where both players have data."""

    wide = data.pivot(
        index="game_id",
        columns="beneficiary",
        values=[
            "opportunity_created",
            "opportunity_preserved",
            "outcome"
        ]
    )

    rows = []

    def add_test(name, hikaru, magnus):

        valid = hikaru.notna() & magnus.notna()

        h = hikaru[valid]
        m = magnus[valid]

        if name == "Opportunity creation":
            result = exact_mcnemar(h, m)

        else:
            result = exact_mcnemar(h, m)

        result["comparison"] = name
        rows.append(result)

    # Opportunity creation:
    # Both players must have received at least one serious error.
    add_test(
        "Opportunity creation",
        wide["opportunity_created"]["Hikaru Nakamura"],
        wide["opportunity_created"]["Magnus Carlsen"]
    )

    # Preservation:
    # Only compare games in which BOTH players created opportunities.
    h_created = wide["opportunity_created"]["Hikaru Nakamura"].fillna(False)
    m_created = wide["opportunity_created"]["Magnus Carlsen"].fillna(False)

    both_created = h_created & m_created

    add_test(
        "Opportunity preservation",
        wide["opportunity_preserved"]["Hikaru Nakamura"][both_created],
        wide["opportunity_preserved"]["Magnus Carlsen"][both_created]
    )

    # Winning the game after creating an opportunity.
    add_test(
        "Win after opportunity",
        (
            wide["outcome"]["Hikaru Nakamura"] == "Win"
        )[both_created],
        (
            wide["outcome"]["Magnus Carlsen"] == "Win"
        )[both_created]
    )

    # Winning the game after preserving an opportunity.
    h_preserved = wide["opportunity_preserved"]["Hikaru Nakamura"].fillna(False)
    m_preserved = wide["opportunity_preserved"]["Magnus Carlsen"].fillna(False)

    both_preserved = both_created & h_preserved & m_preserved

    add_test(
        "Win after preservation",
        (
            wide["outcome"]["Hikaru Nakamura"] == "Win"
        )[both_preserved],
        (
            wide["outcome"]["Magnus Carlsen"] == "Win"
        )[both_preserved]
    )

    return pd.DataFrame(rows)


def bootstrap_differences(data):
    """
    Cluster bootstrap by game_id.

    Resampling game IDs preserves the dependence between the two
    players' observations when they occur in the same game.
    """

    rng = np.random.default_rng(RANDOM_SEED)

    game_ids = data["game_id"].unique()

    player_records = {}

    for player in PLAYERS:

        player_data = data[
            data["beneficiary"] == player
        ]

        player_records[player] = {
            row["game_id"]: row
            for _, row in player_data.iterrows()
        }

    def get_rate(records, sampled_ids, metric):

        values = []

        for game_id in sampled_ids:

            row = records.get(game_id)

            if row is None:
                continue

            if metric == "Opportunity creation":
                values.append(
                    bool(row["opportunity_created"])
                )

            elif metric == "Opportunity preservation":

                if row["opportunity_created"]:
                    values.append(
                        bool(row["opportunity_preserved"])
                    )

            elif metric == "Win after opportunity":

                if row["opportunity_created"]:
                    values.append(
                        row["outcome"] == "Win"
                    )

            elif metric == "Win after preservation":

                if row["opportunity_preserved"]:
                    values.append(
                        row["outcome"] == "Win"
                    )

        if not values:
            return np.nan

        return np.mean(values)

    metrics = [
        "Opportunity creation",
        "Opportunity preservation",
        "Win after opportunity",
        "Win after preservation"
    ]

    results = []

    for metric in metrics:

        differences = []

        for _ in range(BOOTSTRAP_ITERATIONS):

            sampled_ids = rng.choice(
                game_ids,
                size=len(game_ids),
                replace=True
            )

            hikaru_rate = get_rate(
                player_records["Hikaru Nakamura"],
                sampled_ids,
                metric
            )

            magnus_rate = get_rate(
                player_records["Magnus Carlsen"],
                sampled_ids,
                metric
            )

            if np.isfinite(hikaru_rate) and np.isfinite(magnus_rate):

                differences.append(
                    magnus_rate - hikaru_rate
                )

        lower, upper = np.percentile(
            differences,
            [2.5, 97.5]
        )

        results.append({
            "metric": metric,
            "magnus_minus_hikaru_pp": round(
                np.mean(differences) * 100, 2
            ),
            "ci_lower_pp": round(lower * 100, 2),
            "ci_upper_pp": round(upper * 100, 2),
            "bootstrap_iterations": len(differences)
        })

    return pd.DataFrame(results)


def main():

    print("\n=== WINNING OPPORTUNITY STATISTICS ===\n")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    data = pd.read_csv(INPUT_FILE)

    required_columns = [
        "game_id",
        "beneficiary",
        "opportunity_created",
        "opportunity_preserved",
        "beneficiary_outcome"
    ]

    missing = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    # Normalize Boolean columns.
    for column in [
        "opportunity_created",
        "opportunity_preserved"
    ]:
        if data[column].dtype != bool:
            data[column] = (
                data[column]
                .astype(str)
                .str.lower()
                .map({"true": True, "false": False})
            )

    if data[
        ["opportunity_created", "opportunity_preserved"]
    ].isna().any().any():
        raise ValueError(
            "Invalid Boolean values in opportunity columns."
        )

    # One row per game and beneficiary.
    games = (
        data.groupby(
            ["game_id", "beneficiary"],
            as_index=False
        )
        .agg(
            opportunity_created=(
                "opportunity_created", "any"
            ),
            opportunity_preserved=(
                "opportunity_preserved", "any"
            ),
            outcome=(
                "beneficiary_outcome", "first"
            )
        )
    )

    # Preservation cannot exist without opportunity creation.
    if (
        games["opportunity_preserved"]
        & ~games["opportunity_created"]
    ).any():
        raise ValueError(
            "Found preserved opportunities without created opportunities."
        )

    print("Unique game-beneficiary records:", len(games))
    print("Unique games:", games["game_id"].nunique())

    # Individual rates and Wilson confidence intervals.
    summary = calculate_metrics(games)

    print("\n--- PLAYER METRICS AND 95% CONFIDENCE INTERVALS ---")
    print(summary.to_string(index=False))

    # Exact paired comparisons.
    paired = paired_tests(games)

    print("\n--- PAIRED EXACT MCNEMAR TESTS ---")
    print(paired.to_string(index=False))

    # Cluster bootstrap differences.
    bootstrap = bootstrap_differences(games)

    print("\n--- CLUSTER BOOTSTRAP: MAGNUS MINUS HIKARU ---")
    print(bootstrap.to_string(index=False))

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    summary.to_csv(
        OUTPUT_DIR / "opportunity_statistics_summary.csv",
        index=False
    )

    paired.to_csv(
        OUTPUT_DIR / "opportunity_paired_tests.csv",
        index=False
    )

    bootstrap.to_csv(
        OUTPUT_DIR / "opportunity_bootstrap_comparison.csv",
        index=False
    )

    print("\nAnalysis complete!")

    print("\nFiles saved:")
    print("1. opportunity_statistics_summary.csv")
    print("2. opportunity_paired_tests.csv")
    print("3. opportunity_bootstrap_comparison.csv")


if __name__ == "__main__":
    main()

