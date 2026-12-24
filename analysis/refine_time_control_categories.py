
import pandas as pd
from pathlib import Path

INPUT = "data/processed/head_to_head_time_control_categories.csv"
OUTPUT = Path("data/processed")

df = pd.read_csv(INPUT)

def classify_event(event):
    name = str(event).lower()

    # Explicit bullet events
    if "bullet" in name:
        return "Bullet (explicit)"

    # Explicit blitz events
    if "blitz" in name:
        return "Blitz (explicit)"

    # Explicit rapid events
    if "rapid" in name:
        return "Rapid (explicit)"

    # Events involving multiple speed formats
    if "speedchess" in name or "speed chess" in name:
        return "Mixed speed format"

    # Online speed events with insufficient format detail
    if "titled tue" in name:
        return "Likely online speed (unverified)"

    return "Unclassified"

df["refined_category"] = df["event"].apply(classify_event)

print("\n=== REFINED TIME CONTROL CLASSIFICATION ===")
print("Total games:", len(df))

summary = (
    df.groupby("refined_category")
    .agg(
        games=("event", "size"),
        unique_events=("event", "nunique")
    )
    .reset_index()
)

summary["percentage"] = (
    summary["games"] / len(df) * 100
)

print("\nCategory summary:")
print(summary.to_string(index=False))

print("\n=== EVENTS BY REFINED CATEGORY ===")

for category in summary["refined_category"]:
    print(f"\n{category}")

    events = (
        df.loc[
            df["refined_category"] == category,
            "event"
        ]
        .value_counts()
    )

    for event, count in events.items():
        print(f"  {event}: {count}")

df.to_csv(
    OUTPUT / "head_to_head_time_control_refined.csv",
    index=False
)

summary.to_csv(
    OUTPUT / "head_to_head_time_control_refined_summary.csv",
    index=False
)

print("\nSaved refined classification files.")
