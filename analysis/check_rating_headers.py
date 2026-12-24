
import chess.pgn
import glob
from collections import Counter

files = glob.glob("data/raw/*.pgn")

rating_headers = [
    "WhiteElo",
    "BlackElo",
    "Elo",
    "WhiteRating",
    "BlackRating"
]

if not files:
    print("ERROR: No PGN files found in data/raw/")

for filename in files:
    print(f"\nChecking: {filename}", flush=True)

    counts = Counter()
    total_games = 0

    with open(filename, encoding="utf-8", errors="replace") as pgn_file:
        while True:
            game = chess.pgn.read_game(pgn_file)

            if game is None:
                break

            total_games += 1

            for header in rating_headers:
                if header in game.headers:
                    counts[header] += 1

    print("Games checked:", total_games)
    print("Rating headers found:")

    if counts:
        for header, count in counts.items():
            print(f"  {header}: {count}")
    else:
        print("  No rating headers found.")

print("\nRating metadata check complete.")
