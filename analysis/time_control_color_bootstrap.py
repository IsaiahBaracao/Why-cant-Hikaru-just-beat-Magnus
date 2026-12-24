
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
OUTPUT_FILE = DATA_DIR / "time_control_color_bootstrap_ci.csv"

BOOTSTRAP_REPS = 500
RANDOM_SEED = 42
REGULARIZATION_C = 1.0

GROUPS = [
    "Blitz",
    "Bullet",
    "Mixed",
    "Other",
    "Rapid",
    "Rapid-dominant",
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
    "analysis_group",
    "magnus_color",
    "era",
]

NUMERIC_FEATURES = ["elo_difference_100"]


# ============================================================
# NORMALIZE CATEGORY LABELS
# ============================================================

def normalize_group(value):

    value = str(value).strip().lower()

    if "blitz" in value:
        return "Blitz"

    if "bullet" in value:
        return "Bullet"

    if "mixed" in value:
        return "Mixed"

    if "dominant" in value:
        return "Rapid-dominant"

    if "rapid" in value:
        return "Rapid"

    if "other" in value or "unclassified" in value:
        return "Other"

    return None


def normalize_era(value):

    value = str(value).strip().lower()

    if value.startswith("early"):
        return "Early"

    if value.startswith("middle"):
        return "Middle"

    if value.startswith("recent"):
        return "Recent"

    return None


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
# LOAD AND VALIDATE DATA
# ============================================================

def prepare_data():

    print("Loading merged time-control dataset...")

    df = pd.read_csv(INPUT_FILE)

    required = [
        "result",
        "event",
        "analysis_group",
        "magnus_color",
        "era",
        "elo_difference_100",
    ]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df.copy()

    df["analysis_group"] = df["analysis_group"].apply(
        normalize_group
    )

    df["era"] = df["era"].apply(normalize_era)

    df["outcome_code"] = df.apply(map_outcome, axis=1)

    df["elo_difference_100"] = pd.to_numeric(
        df["elo_difference_100"],
        errors="coerce",
    )

    df = df.dropna(
        subset=[
            "analysis_group",
            "era",
            "outcome_code",
            "event",
            "magnus_color",
            "elo_difference_100",
        ]
    ).copy()

    df = df[
        df["analysis_group"].isin(GROUPS)
        & df["magnus_color"].isin(COLORS)
        & df["era"].isin(ERAS)
    ].copy()

    df["outcome_code"] = df["outcome_code"].astype(int)
    df["event_cluster"] = df["event"].astype(str)

    print(f"\nGames retained: {len(df)}")
    print(f"Unique events: {df['event_cluster'].nunique()}")

    counts = (
        df["outcome_code"]
        .map(OUTCOME_LABELS)
        .value_counts()
    )

    print("\nOutcome distribution:")
    print(counts.to_string())

    actual = {
        label: int(counts.get(label, 0))
        for label in EXPECTED_OUTCOMES
    }

    if actual != EXPECTED_OUTCOMES:
        raise ValueError(
            "Outcome totals do not match the verified 412-game dataset.\n"
            f"Actual: {actual}\n"
            f"Expected: {EXPECTED_OUTCOMES}\n"
            "Check the input file and outcome mapping."
        )

    print("\nOutcome verification passed.")

    print("\nTime-control categories:")
    print(df["analysis_group"].value_counts().to_string())

    return df


# ============================================================
# ADDITIVE MODEL
# ============================================================

def make_model():

    encoder = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(
                    categories=[GROUPS, COLORS, ERAS],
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
        ("preprocessor", encoder),
        ("classifier", classifier),
    ])


def fit_model(df):

    if df["outcome_code"].nunique() != 3:
        raise RuntimeError("A bootstrap sample is missing an outcome class.")

    model = make_model()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        model.fit(
            df[CATEGORICAL_FEATURES + NUMERIC_FEATURES],
            df["outcome_code"],
        )

    if any(
        issubclass(w.category, ConvergenceWarning)
        for w in caught
    ):
        raise RuntimeError("Model convergence warning.")

    return model


# ============================================================
# STANDARDIZED PREDICTIONS
# ============================================================

def calculate_predictions(model, reference_data):

    rows = []

    classifier = model.named_steps["classifier"]

    positions = {
        value: index
        for index, value in enumerate(classifier.classes_)
    }

    for group in GROUPS:
        for color in COLORS:

            scenario = reference_data.copy()

            scenario["analysis_group"] = group
            scenario["magnus_color"] = color

            probabilities = model.predict_proba(
                scenario[CATEGORICAL_FEATURES + NUMERIC_FEATURES]
            )

            average = probabilities.mean(axis=0)

            rows.append({
                "analysis_group": group,
                "magnus_color": color,
                "hikaru_win_probability": average[positions[0]],
                "draw_probability": average[positions[1]],
                "magnus_win_probability": average[positions[2]],
            })

    return pd.DataFrame(rows)


# ============================================================
# EVENT-CLUSTER RESAMPLING
# ============================================================

def resample_events(df, rng):

    events = df["event_cluster"].unique()

    sampled = rng.choice(
        events,
        size=len(events),
        replace=True,
    )

    pieces = []

    for i, event in enumerate(sampled):

        piece = df[
            df["event_cluster"] == event
        ].copy()

        piece["event_cluster"] = f"bootstrap_{i}"

        pieces.append(piece)

    return pd.concat(pieces, ignore_index=True)


# ============================================================
# BOOTSTRAP
# ============================================================

def run_bootstrap(df, original_predictions):

    rng = np.random.default_rng(RANDOM_SEED)

    outcomes = [
        "hikaru_win_probability",
        "draw_probability",
        "magnus_win_probability",
    ]

    differences = {
        group: {outcome: [] for outcome in outcomes}
        for group in GROUPS
    }

    successful = 0
    failed = 0

    print("\nStarting additive event-cluster bootstrap...")
    print(f"Repetitions: {BOOTSTRAP_REPS}")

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

        except Exception:
            failed += 1

        if (iteration + 1) % 25 == 0:
            print(
                f"{iteration + 1}/{BOOTSTRAP_REPS}"
                f" | Successful: {successful}"
                f" | Failed: {failed}"
            )

    success_rate = successful / BOOTSTRAP_REPS

    print(f"\nSuccessful: {successful}")
    print(f"Failed: {failed}")
    print(f"Success rate: {success_rate:.1%}")

    if success_rate < 0.80:
        raise RuntimeError(
            "Bootstrap success rate below 80%. "
            "Do not interpret the intervals."
        )

    output = []

    labels = {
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

        for outcome, label in labels.items():

            values = np.asarray(differences[group][outcome])

            output.append({
                "analysis_group": group,
                "outcome": label,
                "black_probability": black[outcome],
                "white_probability": white[outcome],
                "white_minus_black": white[outcome] - black[outcome],
                "ci_lower": np.percentile(values, 2.5),
                "ci_upper": np.percentile(values, 97.5),
                "successful_reps": len(values),
            })

    return pd.DataFrame(output)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("TIME CONTROL x COLOR: ADDITIVE BOOTSTRAP")
    print("=" * 70)

    df = prepare_data()

    print("\nFitting original additive model...")

    model = fit_model(df)

    original_predictions = calculate_predictions(
        model,
        df,
    )

    results = run_bootstrap(
        df,
        original_predictions,
    )

    results.to_csv(OUTPUT_FILE, index=False)

    display = results.copy()

    percentage_columns = [
        "black_probability",
        "white_probability",
        "white_minus_black",
        "ci_lower",
        "ci_upper",
    ]

    display[percentage_columns] *= 100

    print("\nADDITIVE MODEL RESULTS")
    print("White minus Black, percentage points")
    print(display.round(2).to_string(index=False))

    print("\nSaved:", OUTPUT_FILE)
    print("\nANALYSIS COMPLETED")


if __name__ == "__main__":
    main()
