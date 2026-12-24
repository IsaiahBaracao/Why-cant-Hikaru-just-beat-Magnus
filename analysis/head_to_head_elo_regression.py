
import pandas as pd
import numpy as np
import statsmodels.api as sm
from pathlib import Path
from scipy.stats import chi2

INPUT = "data/processed/head_to_head_historical_ratings.csv"
OUTPUT = Path("data/processed")

df = pd.read_csv(INPUT)

# Determine the era.
df["year"] = pd.to_numeric(
    df["date"].astype(str).str[:4],
    errors="coerce"
)

df["era"] = np.select(
    [
        df["year"] <= 2015,
        df["year"] <= 2020
    ],
    [
        "Early",
        "Middle"
    ],
    default="Recent"
)

# Encode the outcome from Magnus's perspective.
# 0 = Hikaru win
# 1 = Draw
# 2 = Magnus win

def get_outcome(row):
    result = row["result"]
    magnus_color = row["magnus_color"]

    if result == "1/2-1/2":
        return 1

    if result == "1-0":
        return 2 if magnus_color == "White" else 0

    if result == "0-1":
        return 2 if magnus_color == "Black" else 0

    return np.nan


df["outcome"] = df.apply(get_outcome, axis=1)

# Scale Elo difference into 100-point units.
df["elo_difference_100"] = df["elo_difference"] / 100

df = df.dropna(
    subset=[
        "outcome",
        "era",
        "magnus_color",
        "elo_difference_100",
        "event"
    ]
).copy()

df["outcome"] = df["outcome"].astype(int)

print("\n=== HEAD-TO-HEAD ELO REGRESSION ===")
print("Games included:", len(df))
print("\nOutcome counts:")
print(df["outcome"].value_counts().sort_index())

print("\nElo difference by era:")
print(
    df.groupby("era")["elo_difference"]
    .agg(["count", "mean", "median", "std"])
)

# Baseline model: era and color.
baseline = sm.MNLogit.from_formula(
    "outcome ~ C(era) + C(magnus_color)",
    data=df
)

baseline_result = baseline.fit(
    method="newton",
    maxiter=200,
    disp=False,
    cov_type="cluster",
    cov_kwds={"groups": df["event"]}
)

# Elo-adjusted model.
elo_model = sm.MNLogit.from_formula(
    "outcome ~ C(era) + C(magnus_color) + elo_difference_100",
    data=df
)

elo_result = elo_model.fit(
    method="newton",
    maxiter=200,
    disp=False,
    cov_type="cluster",
    cov_kwds={"groups": df["event"]}
)

print("\n=== BASELINE MODEL ===")
print(baseline_result.summary())

print("\n=== ELO-ADJUSTED MODEL ===")
print(elo_result.summary())

# Likelihood-ratio comparison.
lr_stat = 2 * (
    elo_result.llf - baseline_result.llf
)

df_difference = (
    len(elo_result.params.values.flatten())
    - len(baseline_result.params.values.flatten())
)

lr_p = chi2.sf(lr_stat, df_difference)

print("\n=== MODEL COMPARISON ===")
print(f"Baseline log-likelihood: {baseline_result.llf:.4f}")
print(f"Elo model log-likelihood: {elo_result.llf:.4f}")
print(f"Likelihood-ratio statistic: {lr_stat:.4f}")
print(f"Degrees of freedom: {df_difference}")
print(f"LR p-value: {lr_p:.6f}")

# Save model coefficients.
coefficients = []

for outcome_name in elo_result.params.columns:
    for variable in elo_result.params.index:

        coefficient = elo_result.params.loc[
            variable, outcome_name
        ]

        standard_error = elo_result.bse.loc[
            variable, outcome_name
        ]

        p_value = elo_result.pvalues.loc[
            variable, outcome_name
        ]

        coefficients.append({
            "comparison": f"{outcome_name} vs Hikaru win",
            "variable": variable,
            "coefficient": coefficient,
            "standard_error": standard_error,
            "p_value": p_value,
            "odds_ratio": np.exp(coefficient),
            "ci_lower": np.exp(
                coefficient - 1.96 * standard_error
            ),
            "ci_upper": np.exp(
                coefficient + 1.96 * standard_error
            )
        })

coef_df = pd.DataFrame(coefficients)

coef_df.to_csv(
    OUTPUT / "head_to_head_elo_coefficients.csv",
    index=False
)

# Save predicted probabilities.
predictions = elo_result.predict(df)

prediction_df = df[
    ["date", "event", "magnus_color", "era", "elo_difference"]
].copy()

prediction_df["pred_hikaru_win"] = predictions[0]
prediction_df["pred_draw"] = predictions[1]
prediction_df["pred_magnus_win"] = predictions[2]

prediction_df.to_csv(
    OUTPUT / "head_to_head_elo_predictions.csv",
    index=False
)

# Save full report.
with open(
    OUTPUT / "head_to_head_elo_report.txt",
    "w",
    encoding="utf-8"
) as report:

    report.write("HEAD-TO-HEAD ELO REGRESSION\n\n")
    report.write(f"Games included: {len(df)}\n\n")

    report.write("BASELINE MODEL\n")
    report.write(str(baseline_result.summary()))

    report.write("\n\nELO-ADJUSTED MODEL\n")
    report.write(str(elo_result.summary()))

    report.write("\n\nMODEL COMPARISON\n")
    report.write(f"LR statistic: {lr_stat:.4f}\n")
    report.write(f"Degrees of freedom: {df_difference}\n")
    report.write(f"LR p-value: {lr_p:.6f}\n")

print("\n=== FILES SAVED ===")
print("head_to_head_elo_coefficients.csv")
print("head_to_head_elo_predictions.csv")
print("head_to_head_elo_report.txt")

print("\nElo regression completed.")
