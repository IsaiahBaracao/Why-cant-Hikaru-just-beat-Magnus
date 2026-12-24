import chess.pgn
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
OUTPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PLAYER_1 = "Magnus Carlsen"
PLAYER_2 = "Hikaru Nakamura"
PGN_FILES = [RAW_DIR / "Carlsen.pgn", RAW_DIR / "Nakamura.pgn"]


def identify_player(name):
    name = name.lower()
    if "carlsen" in name:
        return PLAYER_1
    if "nakamura" in name:
        return PLAYER_2
    return None


def read_pgn(file_path):
    games = []
    print(f"Reading: {file_path.name}")
    with open(file_path, "r", encoding="utf-8-sig", errors="replace") as file:
        while True:
            game = chess.pgn.read_game(file)
            if game is None:
                break
            games.append(game)
    print(f"Games loaded: {len(games)}")
    return games


def extract_head_to_head():
    records = []
    seen_games = set()

    for file_path in PGN_FILES:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Missing PGN file: {file_path}\n"
                "Download and extract the PGN files into data/raw/."
            )

        for game in read_pgn(file_path):
            headers = game.headers
            white = headers.get("White", "")
            black = headers.get("Black", "")
            white_player = identify_player(white)
            black_player = identify_player(black)

            if {white_player, black_player} != {PLAYER_1, PLAYER_2}:
                continue

            result = headers.get("Result", "*")
            moves = tuple(move.uci() for move in game.mainline_moves())

            game_key = (
                headers.get("Date", ""), headers.get("Event", ""),
                white.lower(), black.lower(), result, moves
            )
            if game_key in seen_games:
                continue
            seen_games.add(game_key)

            magnus_color = "White" if white_player == PLAYER_1 else "Black"

            if result == "1/2-1/2":
                outcome = "Draw"
            elif result == "1-0":
                outcome = "Magnus win" if magnus_color == "White" else "Hikaru win"
            elif result == "0-1":
                outcome = "Magnus win" if magnus_color == "Black" else "Hikaru win"
            else:
                outcome = "Unfinished"

            records.append({
                "date": headers.get("Date", ""),
                "event": headers.get("Event", ""),
                "round": headers.get("Round", ""),
                "white": white,
                "black": black,
                "magnus_color": magnus_color,
                "result": result,
                "outcome": outcome,
                "opening": headers.get("Opening", "Unknown"),
                "eco": headers.get("ECO", "Unknown"),
                "time_control": headers.get("TimeControl", "Unknown"),
                "plies_played": len(moves),
            })

    return pd.DataFrame(records)


def calculate_statistics(df):
    completed = df[df["result"].isin(["1-0", "0-1", "1/2-1/2"])].copy()

    magnus_wins = int((completed["outcome"] == "Magnus win").sum())
    hikaru_wins = int((completed["outcome"] == "Hikaru win").sum())
    draws = int((completed["outcome"] == "Draw").sum())
    unfinished = len(df) - len(completed)
    total = len(completed)

    magnus_points = magnus_wins + 0.5 * draws
    magnus_score = magnus_points / total * 100 if total else 0

    summary = pd.DataFrame([{
        "total_records": len(df),
        "completed_games": total,
        "magnus_wins": magnus_wins,
        "hikaru_wins": hikaru_wins,
        "draws": draws,
        "unfinished": unfinished,
        "magnus_score_percentage": round(magnus_score, 2),
    }])

    color_analysis = (
        completed.groupby(["magnus_color", "outcome"])
        .size()
        .unstack(fill_value=0)
    )
    return summary, color_analysis


def main():
    print("\n=== MAGNUS VS HIKARU ANALYTICS ===")
    df = extract_head_to_head()

    if df.empty:
        print("No head-to-head games found. Check PGN files and player names.")
        return

    summary, color_analysis = calculate_statistics(df)

    df.to_csv(OUTPUT_DIR / "head_to_head_games.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "head_to_head_summary.csv", index=False)
    color_analysis.to_csv(OUTPUT_DIR / "head_to_head_by_color.csv")

    print("\nHEAD-TO-HEAD RESULTS")
    print(summary.to_string(index=False))
    print("\nPERFORMANCE BY COLOR")
    print(color_analysis)
    print(f"\nCSV reports saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
