
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

INPUT_FILE = DATA_DIR / "time_control_regression_merged.csv"

OUTPUT_FILE = (
    DATA_DIR / "time_control_color_interaction_bootstrap_ci.csv"
)

BOOTSTRAP_REPS = 500
RANDOM_SEED = 42
REGULARIZATION_C = 1.0

GROUPS = [
    "Blitz (inclusive)",
    "Bullet (inclusive)",
    "Mixed format",
    "Other / unclassified",
    "Rapid (verified)",
    "Rapid-dominant (uncertain)",
]

COLORS = ["Black", "White"]
ERAS = ["Early", "Middle", "Recent"]

OUTCOME_LABELS = {
    0: "Hikaru win",
    1: "Draw",
    2: "Magnus win",
}

EXPECTED_OUTCOMES = {
    "Hikaru win": 83,
    "Draw": 184,
    "Magnus win": 145,
}

CATEGORICAL_FEATURES = [
    "group_color",
    "era",
]

NUMERIC_FEATURES = [
    "elo_difference_100",
]

CELL_CATEGORIES = [
    f"{group}||{color}"
    for group in GROUPS
    for color in COLORS
]


# ============================================================
# CORRECT OUTCOME MAPPING
# ============================================================

def map_outcome(row):

    result = str(row["result"]).strip()
    color = str(row["magnus_color"]).strip()

    if result == "1/2-1/2":
        return 1

    if color == "White":

        if result == "1-0":
            return 2

        if result == "0-1":
            return 0

    elif color == "Black":

        if result == "0-1":
            return 2

        if result == "1-0":
            return 0

    return np.nan


# ============================================================
# FEATURE PREPARATION
# ============================================================

def add_model_features(df):

    df = df.copy()

    df["group_color"] = (
        df["analysis_group"].astype(str)
        + "||"
        + df["magnus_color"].astype(str)
    )

    return df


# ============================================================
# LOAD DATA
# ============================================================

def prepare_data():

    print("Loading merged regression dataset...")

    df = pd.read_csv(INPUT_FILE)

    required = [
        "result",
        "event",
        "analysis_group",
        "magnus_color",
        "era",
        "elo_difference_100",
    ]

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df = df.copy()

    df["outcome_code"] = df.apply(
        map_outcome,
        axis=1,
    )

    df["elo_difference_100"] = pd.to_numeric(
        df["elo_difference_100"],
        errors="coerce",
    )

    df = df.dropna(
        subset=[
            "outcome_code",
            "event",
            "analysis_group",
            "magnus_color",
            "era",
            "elo_difference_100",
        ]
    ).copy()

    df["outcome_code"] = df["outcome_code"].astype(int)

    df = df[
        df["analysis_group"].isin(GROUPS)
        & df["magnus_color"].isin(COLORS)
        & df["era"].isin(ERAS)
    ].copy()

    df["event_cluster"] = df["event"].astype(str)

    df = add_model_features(df)

    print(f"\nGames retained: {len(df)}")
    print(f"Unique events: {df['event_cluster'].nunique()}")

    print("\nOutcome distribution:")

    counts = (
        df["outcome_code"]
        .map(OUTCOME_LABELS)
        .value_counts()
    )

    print(counts.to_string())

    actual = {
        label: int(counts.get(label, 0))
        for label in EXPECTED_OUTCOMES
    }

    if actual != EXPECTED_OUTCOMES:

        raise ValueError(
            "Outcome totals do not match established H2H results.\n"
            f"Actual: {actual}\n"
            f"Expected: {EXPECTED_OUTCOMES}"
        )

    print("\nOutcome verification passed.")

    print("\nTime-control groups:")

    print(
        df["analysis_group"]
        .value_counts()
        .to_string()
    )

    return df


# ============================================================
# MODEL
# ============================================================

def make_model():

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(
                    categories=[
                        CELL_CATEGORIES,
                        ERAS,
                    ],
                    handle_unknown="ignore",
                    drop="first",
                ),
                CATEGORICAL_FEATURES,
            ),
            (
                "numeric",
                StandardScaler(),
                NUMERIC_FEATURES,
            ),
        ],
        remainder="drop",
    )

    classifier = LogisticRegression(
        C=REGULARIZATION_C,
        solver="lbfgs",
        max_iter=3000,
        tol=1e-5,
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier),
    ])


# ============================================================
# FIT MODEL
# ============================================================

def fit_model(df):

    if df.empty:
        raise ValueError("Cannot fit an empty dataset.")

    if df["outcome_code"].nunique() != 3:
        raise ValueError(
            "All three outcome classes must be present."
        )

    model = make_model()

    with warnings.catch_warnings(record=True) as caught:

        warnings.simplefilter("always")

        model.fit(
            df[
                CATEGORICAL_FEATURES
                + NUMERIC_FEATURES
            ],
            df["outcome_code"],
        )

        convergence_warnings = [
            warning
            for warning in caught
            if issubclass(
                warning.category,
                ConvergenceWarning,
            )
        ]

    if convergence_warnings:
        raise RuntimeError(
            "Logistic regression convergence warning."
        )

    return model


# ============================================================
# PREDICTED PROBABILITIES
# ============================================================

def calculate_predictions(model, reference_data):

    output = []

    classifier = model.named_steps["classifier"]

    class_positions = {
        class_value: index
        for index, class_value in enumerate(
            classifier.classes_
        )
    }

    for group in GROUPS:

        for color in COLORS:

            scenario = reference_data.copy()

            scenario["analysis_group"] = group
            scenario["magnus_color"] = color

            scenario = add_model_features(scenario)

            probabilities = model.predict_proba(
                scenario[
                    CATEGORICAL_FEATURES
                    + NUMERIC_FEATURES
                ]
            )

            average = probabilities.mean(axis=0)

            output.append({

                "analysis_group": group,
                "magnus_color": color,

                "hikaru_win_probability": average[
                    class_positions[0]
                ],

                "draw_probability": average[
                    class_positions[1]
                ],

                "magnus_win_probability": average[
                    class_positions[2]
                ],

            })

    return pd.DataFrame(output)


# ============================================================
# EVENT-LEVEL RESAMPLING
# ============================================================

def resample_events(df, rng):

    events = df["event_cluster"].unique()

    sampled_events = rng.choice(
        events,
        size=len(events),
        replace=True,
    )

    pieces = []

    for index, event in enumerate(sampled_events):

        piece = df[
            df["event_cluster"] == event
        ].copy()

        piece["event_cluster"] = f"bootstrap_{index}"

        pieces.append(piece)

    return pd.concat(
        pieces,
        ignore_index=True,
    )


# ============================================================
# EVENT-CLUSTERED BOOTSTRAP
# ============================================================

def run_bootstrap(df, original_predictions):

    rng = np.random.default_rng(RANDOM_SEED)

    outcomes = [
        "hikaru_win_probability",
        "draw_probability",
        "magnus_win_probability",
    ]

    differences = {
        group: {
            outcome: []
            for outcome in outcomes
        }
        for group in GROUPS
    }

    successful = 0
    failed = 0
    failure_reasons = {}

    print("\nStarting interaction-model bootstrap...")
    print(f"Repetitions: {BOOTSTRAP_REPS}")
    print(f"L2 regularization C: {REGULARIZATION_C}")

    for iteration in range(BOOTSTRAP_REPS):

        try:

            sample = resample_events(df, rng)

            model = fit_model(sample)

            predictions = calculate_predictions(
                model,
                df,
            )

            for group in GROUPS:

                rows = predictions[
                    predictions["analysis_group"] == group
                ]

                black = rows[
                    rows["magnus_color"] == "Black"
                ].iloc[0]

                white = rows[
                    rows["magnus_color"] == "White"
                ].iloc[0]

                for outcome in outcomes:

                    differences[group][outcome].append(
                        white[outcome] - black[outcome]
                    )

            successful += 1

        except Exception as exc:

            failed += 1

            reason = str(exc).split("\n")[0][:120]

            failure_reasons[reason] = (
                failure_reasons.get(reason, 0) + 1
            )

        if (iteration + 1) % 25 == 0:

            print(
                f"{iteration + 1}/{BOOTSTRAP_REPS}"
                f" | Successful: {successful}"
                f" | Failed: {failed}"
            )

    print("\nBootstrap completed.")

    print(f"Successful: {successful}")
    print(f"Failed: {failed}")

    success_rate = successful / BOOTSTRAP_REPS

    print(f"Success rate: {success_rate:.1%}")

    if failure_reasons:

        print("\nFailure reasons:")

        for reason, count in sorted(
            failure_reasons.items(),
            key=lambda item: item[1],
            reverse=True,
        ):
            print(f"{count}: {reason}")

    if success_rate < 0.80:

        raise RuntimeError(
            "Fewer than 80% of bootstrap repetitions succeeded. "
            "Do not interpret the confidence intervals."
        )

    output_rows = []

    outcome_labels = {
        "hikaru_win_probability": "Hikaru win",
        "draw_probability": "Draw",
        "magnus_win_probability": "Magnus win",
    }

    for group in GROUPS:

        rows = original_predictions[
            original_predictions["analysis_group"] == group
        ]

        black = rows[
            rows["magnus_color"] == "Black"
        ].iloc[0]

        white = rows[
            rows["magnus_color"] == "White"
        ].iloc[0]

        for outcome, label in outcome_labels.items():

            values = np.asarray(
                differences[group][outcome]
            )

            output_rows.append({

                "analysis_group": group,
                "outcome": label,

                "black_probability": black[outcome],
                "white_probability": white[outcome],

                "white_minus_black": (
                    white[outcome] - black[outcome]
                ),

                "ci_lower": np.percentile(
                    values,
                    2.5,
                ),

                "ci_upper": np.percentile(
                    values,
                    97.5,
                ),

                "successful_reps": len(values),

            })

    return pd.DataFrame(output_rows)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 78)
    print("MAGNUS VS HIKARU: INTERACTION-MODEL BOOTSTRAP")
    print("=" * 78)

    df = prepare_data()

    print("\nFitting original interaction model...")

    original_model = fit_model(df)

    print("Original model fitted successfully.")

    print("\nCalculating adjusted predictions...")

    original_predictions = calculate_predictions(
        original_model,
        df,
    )

    results = run_bootstrap(
        df,
        original_predictions,
    )

    results.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    display = results.copy()

    percentage_columns = [
        "black_probability",
        "white_probability",
        "white_minus_black",
        "ci_lower",
        "ci_upper",
    ]

    display[percentage_columns] *= 100

    print("\n" + "=" * 78)
    print("INTERACTION MODEL: WHITE MINUS BLACK")
    print("95% EVENT-CLUSTERED BOOTSTRAP CONFIDENCE INTERVALS")
    print("=" * 78)

    print(
        display.round(2).to_string(index=False)
    )

    print("\nInterpretation guidance:")

    print(
        "A confidence interval excluding zero indicates "
        "evidence of a color difference within that group."
    )

    print(
        "These are pointwise intervals. They do not adjust "
        "for testing multiple groups and outcomes."
    )

    print(
        "This is a regularized interaction model. "
        "Its estimates are not identical to the earlier "
        "unregularized Statsmodels interaction model."
    )

    print("\nSaved results:")
    print(OUTPUT_FILE)

    print("\nANALYSIS COMPLETED")


if __name__ == "__main__":
    main()
