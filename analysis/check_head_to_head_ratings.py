
import chess.pgn
import pandas as pd
from pathlib import Path

filename = "data/raw/Carlsen.pgn"

records = []

with open(filename, encoding="utf-8", errors="replace") as pgn_file:

    while True:
        game = chess.pgn.read_game(pgn_file)

        if game is None:
            break

        white = game.headers.get("White", "").strip()
        black = game.headers.get("Black", "").strip()

        # Identify Magnus and Hikaru using surnames.
        is_magnus_white = "carlsen" in white.lower()
        is_magnus_black = "carlsen" in black.lower()

        is_hikaru_white = "nakamura" in white.lower()
        is_hikaru_black = "nakamura" in black.lower()

        # Keep only direct encounters.
        if not (
            (is_magnus_white and is_hikaru_black)
            or
            (is_hikaru_white and is_magnus_black)
        ):
            continue

        white_elo = game.headers.get("WhiteElo")
        black_elo = game.headers.get("BlackElo")

        # Identify each player's historical rating.
        magnus_elo = white_elo if is_magnus_white else black_elo
        hikaru_elo = white_elo if is_hikaru_white else black_elo

        records.append({
            "date": game.headers.get("Date"),
            "event": game.headers.get("Event"),
            "white": white,
            "black": black,
            "result": game.headers.get("Result"),
            "magnus_color": "White" if is_magnus_white else "Black",
            "magnus_elo": magnus_elo,
            "hikaru_elo": hikaru_elo,
        })

df = pd.DataFrame(records)

if df.empty:
    print("ERROR: No head-to-head games found.")
else:
    df["magnus_elo"] = pd.to_numeric(
        df["magnus_elo"], errors="coerce"
    )

    df["hikaru_elo"] = pd.to_numeric(
        df["hikaru_elo"], errors="coerce"
    )

    df["elo_difference"] = (
        df["magnus_elo"] - df["hikaru_elo"]
    )

    print("\n=== HISTORICAL ELO EXTRACTION ===")

    print("Head-to-head games:", len(df))
    print("Games with both ratings:", df["elo_difference"].notna().sum())
    print("Games missing ratings:", df["elo_difference"].isna().sum())

    print("\nMagnus Elo:")
    print(df["magnus_elo"].describe())

    print("\nHikaru Elo:")
    print(df["hikaru_elo"].describe())

    print("\nElo Difference (Magnus - Hikaru):")
    print(df["elo_difference"].describe())

    print("\nFirst 10 records:")
    print(df.head(10).to_string(index=False))

    output = Path("data/processed")
    output.mkdir(parents=True, exist_ok=True)

    output_file = output / "head_to_head_historical_ratings.csv"

    df.to_csv(output_file, index=False)

    print(f"\nSaved: {output_file}")
