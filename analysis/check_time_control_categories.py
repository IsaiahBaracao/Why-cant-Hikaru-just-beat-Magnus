
import chess.pgn
import pandas as pd
from collections import Counter
from pathlib import Path

filename = "data/raw/Carlsen.pgn"

event_counts = Counter()
category_counts = Counter()
records = []

def classify_event(event):
    name = event.lower()

    if "bullet" in name:
        return "Bullet"
    elif "blitz" in name:
        return "Blitz"
    elif "rapid" in name:
        return "Rapid"
    elif "classical" in name:
        return "Classical (explicit)"
    elif "960" in name or "chess960" in name:
        return "Chess960"
    else:
        return "Unspecified / Other"

with open(filename, encoding="utf-8", errors="replace") as pgn_file:

    while True:
        game = chess.pgn.read_game(pgn_file)

        if game is None:
            break

        white = game.headers.get("White", "")
        black = game.headers.get("Black", "")

        is_head_to_head = (
            ("carlsen" in white.lower() and "nakamura" in black.lower())
            or
            ("nakamura" in white.lower() and "carlsen" in black.lower())
        )

        if not is_head_to_head:
            continue

        event = game.headers.get("Event", "Unknown")
        category = classify_event(event)

        event_counts[event] += 1
        category_counts[category] += 1

        records.append({
            "date": game.headers.get("Date"),
            "event": event,
            "category": category,
            "white": white,
            "black": black,
            "result": game.headers.get("Result"),
            "time_control": game.headers.get("TimeControl", "Unknown")
        })

df = pd.DataFrame(records)

print("\n=== TIME CONTROL CATEGORY ANALYSIS ===")
print("Head-to-head games:", len(df))

print("\n--- CATEGORY COUNTS ---")

for category, count in category_counts.most_common():
    percentage = count / len(df) * 100 if len(df) else 0
    print(f"{category}: {count} ({percentage:.2f}%)")

print("\n--- EVENT NAME FREQUENCIES ---")

for event, count in event_counts.most_common():
    print(f"{event}: {count}")

print("\n--- TIME CONTROL HEADER CHECK ---")

print(df["time_control"].value_counts(dropna=False).to_string())

output = Path("data/processed")
output.mkdir(parents=True, exist_ok=True)

df.to_csv(
    output / "head_to_head_time_control_categories.csv",
    index=False
)

event_summary = (
    df.groupby(["event", "category"])
    .size()
    .reset_index(name="games")
    .sort_values("games", ascending=False)
)

event_summary.to_csv(
    output / "head_to_head_event_summary.csv",
    index=False
)

print("\nSaved:")
print("data/processed/head_to_head_time_control_categories.csv")
print("data/processed/head_to_head_event_summary.csv")

print("\nTime control investigation complete.")
