
import chess
import chess.pgn
import chess.engine
import pandas as pd

from analysis.stockfish_setup import get_stockfish_path

from pathlib import Path
from hashlib import sha256


PROJECT_ROOT = Path(__file__).resolve().parent.parent


PGN_PATHS = [
    PROJECT_ROOT / "data" / "raw" / "Carlsen.pgn",
    PROJECT_ROOT / "data" / "raw" / "Nakamura.pgn",
]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

REFERENCE_CSV = PROCESSED_DIR / "head_to_head_games.csv"

OUTPUT_PATH = (
    PROCESSED_DIR / "stockfish_analysis_resumable.csv"
)

DEPTH = 10
THREADS = 4
HASH_MB = 256

PLAYER_1 = "Magnus Carlsen"
PLAYER_2 = "Hikaru Nakamura"


def identify_player(name):
    name = name.lower()

    if "carlsen" in name:
        return PLAYER_1

    if "nakamura" in name:
        return PLAYER_2

    return None


def get_game_id(game):
    headers = game.headers

    white = headers.get("White", "")
    black = headers.get("Black", "")
    result = headers.get("Result", "*")

    moves = tuple(
        move.uci() for move in game.mainline_moves()
    )

    game_key = (
        headers.get("Date", ""),
        headers.get("Event", ""),
        white.lower(),
        black.lower(),
        result,
        moves
    )

    return sha256(
        repr(game_key).encode("utf-8")
    ).hexdigest()


def load_head_to_head_games():

    games = {}
    seen_games = set()

    for pgn_path in PGN_PATHS:

        if not pgn_path.exists():
            raise FileNotFoundError(pgn_path)

        print(f"Reading {pgn_path.name}...")

        with open(
            pgn_path,
            encoding="utf-8-sig",
            errors="replace"
        ) as pgn_file:

            while True:

                game = chess.pgn.read_game(pgn_file)

                if game is None:
                    break

                white = game.headers.get("White", "")
                black = game.headers.get("Black", "")

                white_player = identify_player(white)
                black_player = identify_player(black)

                # Require Magnus and Hikaru as the two opponents.
                if {white_player, black_player} != {
                    PLAYER_1, PLAYER_2
                }:
                    continue

                game_id = get_game_id(game)

                if game_id in seen_games:
                    continue

                seen_games.add(game_id)
                games[game_id] = game

    if not REFERENCE_CSV.exists():
        raise FileNotFoundError(
            "head_to_head_games.csv not found. "
            "Run python main.py first."
        )

    expected_count = len(pd.read_csv(REFERENCE_CSV))

    print(f"\nUnique head-to-head games found: {len(games)}")
    print(f"Reference CSV games: {expected_count}")

    if len(games) != expected_count:
        raise ValueError(
            "Game count mismatch! Analysis stopped to protect "
            "the research dataset."
        )

    return games


def analyze_game(engine, game, game_id):

    board = game.board()
    rows = []

    white = game.headers.get("White", "")
    black = game.headers.get("Black", "")

    date = game.headers.get("Date", "")
    event = game.headers.get("Event", "")
    result = game.headers.get("Result", "*")

    for move_number, move in enumerate(
        game.mainline_moves(), start=1
    ):

        mover = board.turn

        player = (
            identify_player(white)
            if mover == chess.WHITE
            else identify_player(black)
        )

        san = board.san(move)

        before = engine.analyse(
            board,
            chess.engine.Limit(depth=DEPTH)
        )

        board.push(move)

        after = engine.analyse(
            board,
            chess.engine.Limit(depth=DEPTH)
        )

        before_score = before["score"].pov(mover).score(
            mate_score=100000
        )

        after_score = after["score"].pov(mover).score(
            mate_score=100000
        )

        loss = max(0, before_score - after_score)

        rows.append({
            "game_id": game_id,
            "date": date,
            "event": event,
            "white": white,
            "black": black,
            "result": result,
            "player": player,
            "move_number": move_number,
            "move": san,
            "centipawn_loss": loss,
            "depth": DEPTH
        })

    return rows


def main():

    engine_path = get_stockfish_path()

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    games = load_head_to_head_games()

    # Load completed games from previous runs.
    completed_ids = set()

    if OUTPUT_PATH.exists():

        previous = pd.read_csv(
            OUTPUT_PATH,
            usecols=["game_id"]
        )

        completed_ids = set(
            previous["game_id"].dropna().unique()
        )

    remaining = {
        game_id: game
        for game_id, game in games.items()
        if game_id not in completed_ids
    }

    print(f"\nAlready completed: {len(completed_ids)}")
    print(f"Remaining games: {len(remaining)}")

    if not remaining:
        print("\nAll games have already been analyzed!")
        return

    print("\nStarting Stockfish...")

    engine = chess.engine.SimpleEngine.popen_uci(
        str(engine_path)
    )

    engine.configure({
        "Threads": THREADS,
        "Hash": HASH_MB
    })

    try:

        for number, (game_id, game) in enumerate(
            remaining.items(), start=1
        ):

            white = game.headers.get("White", "")
            black = game.headers.get("Black", "")

            print(
                f"\nGame {number}/{len(remaining)} "
                f"({white} vs {black})"
            )

            rows = analyze_game(
                engine,
                game,
                game_id
            )

            # Save immediately after each completed game.
            if rows:

                df = pd.DataFrame(rows)

                df.to_csv(
                    OUTPUT_PATH,
                    mode="a",
                    header=not OUTPUT_PATH.exists(),
                    index=False
                )

            print(
                f"Saved game. "
                f"Moves analyzed: {len(rows)}"
            )

    finally:
        engine.quit()

    print("\nSTOCKFISH ANALYSIS FINISHED")

    df = pd.read_csv(OUTPUT_PATH)

    print(f"Total analyzed moves: {len(df)}")
    print(
        f"Unique games analyzed: "
        f"{df['game_id'].nunique()}"
    )

    print("\nAVERAGE CENTIPAWN LOSS")

    print(
        df.groupby("player")["centipawn_loss"]
        .mean()
        .round(2)
    )

    print(f"\nResults saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
