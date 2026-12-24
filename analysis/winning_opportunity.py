
import chess
import chess.pgn
import chess.engine
import pandas as pd

from analysis.stockfish_setup import get_stockfish_path

from pathlib import Path
from hashlib import sha256


BASE_DIR = Path(__file__).resolve().parent.parent


PGN_PATHS = [
    BASE_DIR / "data" / "raw" / "Carlsen.pgn",
    BASE_DIR / "data" / "raw" / "Nakamura.pgn",
]

DATA_DIR = BASE_DIR / "data" / "processed"

INPUT_FILE = DATA_DIR / "move_error_classification.csv"

OUTPUT_FILE = DATA_DIR / "winning_opportunity_analysis.csv"

SUMMARY_FILE = DATA_DIR / "winning_opportunity_summary.csv"


MAGNUS = "Magnus Carlsen"
HIKARU = "Hikaru Nakamura"

DEPTH = 12
THREADS = 4
HASH_MB = 256

# +200 centipawns = approximately a two-pawn advantage.
WINNING_THRESHOLD = 200


def identify_player(name):

    name = name.lower()

    if "carlsen" in name:
        return MAGNUS

    if "nakamura" in name:
        return HIKARU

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


def evaluate_position(engine, board, player_color):

    result = engine.analyse(
        board,
        chess.engine.Limit(depth=DEPTH)
    )

    score = result["score"].pov(player_color)

    return score.score(mate_score=100000)


def load_target_errors():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE)

    df = df[
        df["classification"].isin(["Mistake", "Blunder"])
    ].copy()

    targets = {}

    for _, row in df.iterrows():

        game_id = row["game_id"]
        ply = int(row["move_number"])

        if game_id not in targets:
            targets[game_id] = {}

        targets[game_id][ply] = row

    print(f"Serious errors to investigate: {len(df)}")
    print(f"Games containing serious errors: {len(targets)}")

    return targets


def load_games(target_ids):

    games = {}
    seen = set()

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

                white = identify_player(
                    game.headers.get("White", "")
                )

                black = identify_player(
                    game.headers.get("Black", "")
                )

                if {white, black} != {MAGNUS, HIKARU}:
                    continue

                game_id = get_game_id(game)

                if game_id not in target_ids:
                    continue

                if game_id in seen:
                    continue

                seen.add(game_id)
                games[game_id] = game

    missing = set(target_ids) - set(games)

    if missing:
        raise ValueError(
            f"{len(missing)} games from the error dataset "
            "could not be matched to the PGN files."
        )

    print(f"Matched games: {len(games)}")

    return games


def analyze_serious_error(
    engine,
    board,
    move,
    next_move,
    player,
    game_id,
    ply,
    game_result
):

    blunderer_color = board.turn

    beneficiary_color = not blunderer_color

    # Evaluate the position before the serious error.
    before_cp = evaluate_position(
        engine,
        board,
        beneficiary_color
    )

    san = board.san(move)

    # Play the serious error.
    board.push(move)

    # Evaluate the position after the error.
    after_cp = evaluate_position(
        engine,
        board,
        beneficiary_color
    )

    # Check the opponent's immediate reply.
    response_cp = None
    response_move = None

    if next_move is not None:

        response_move = board.san(next_move)

        board.push(next_move)

        response_cp = evaluate_position(
            engine,
            board,
            beneficiary_color
        )

        # Restore the board so normal move processing continues.
        board.pop()

    board.pop()

    # A new winning opportunity exists if the position
    # crosses the +200 cp threshold after the mistake.
    opportunity_created = (
        before_cp < WINNING_THRESHOLD
        and after_cp >= WINNING_THRESHOLD
    )

    # Did the opponent maintain the advantage after replying?
    opportunity_preserved = (
        opportunity_created
        and response_cp is not None
        and response_cp >= WINNING_THRESHOLD
    )

    # Identify the beneficiary.
    beneficiary = (
        HIKARU if player == MAGNUS else MAGNUS
    )

    # Determine beneficiary's final game outcome.
    if game_result == "1/2-1/2":
        beneficiary_outcome = "Draw"

    elif game_result == "*":
        beneficiary_outcome = "Unfinished"

    else:

        beneficiary_is_white = beneficiary_color == chess.WHITE

        if game_result == "1-0":
            beneficiary_outcome = (
                "Win" if beneficiary_is_white else "Loss"
            )
        else:
            beneficiary_outcome = (
                "Loss" if beneficiary_is_white else "Win"
            )

    return {
        "game_id": game_id,
        "move_number": ply,
        "blunderer": player,
        "beneficiary": beneficiary,
        "mistake_move": san,
        "opponent_reply": response_move,
        "before_error_cp": before_cp,
        "after_error_cp": after_cp,
        "after_reply_cp": response_cp,
        "opportunity_created": opportunity_created,
        "opportunity_preserved": opportunity_preserved,
        "beneficiary_outcome": beneficiary_outcome,
        "depth": DEPTH
    }


def main():

    print("\n=== WINNING OPPORTUNITY ANALYSIS ===")

    engine_path = get_stockfish_path()

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    targets = load_target_errors()

    games = load_games(targets)

    print("\nStarting Stockfish...")

    engine = chess.engine.SimpleEngine.popen_uci(
        str(engine_path)
    )

    engine.configure({
        "Threads": THREADS,
        "Hash": HASH_MB
    })

    rows = []

    try:

        for game_number, (game_id, game) in enumerate(
            games.items(),
            start=1
        ):

            print(
                f"\nGame {game_number}/{len(games)}: "
                f"{game.headers.get('White')} vs "
                f"{game.headers.get('Black')}"
            )

            board = game.board()

            moves = list(game.mainline_moves())

            game_errors = targets[game_id]

            for index, move in enumerate(moves):

                ply = index + 1

                if ply in game_errors:

                    error_row = game_errors[ply]

                    player = error_row["player"]

                    # Validate the player against the PGN.
                    actual_player = (
                        identify_player(
                            game.headers.get("White", "")
                        )
                        if board.turn == chess.WHITE
                        else identify_player(
                            game.headers.get("Black", "")
                        )
                    )

                    if player != actual_player:
                        raise ValueError(
                            f"Player mismatch in game {game_id}, "
                            f"ply {ply}: CSV says {player}, "
                            f"but PGN says {actual_player}."
                        )

                    # Validate the CSV move against the PGN.
                    actual_san = board.san(move)
                    csv_san = str(
                        error_row["move"]
                    ).strip()

                    if csv_san != actual_san:
                        raise ValueError(
                            f"Move mismatch in game {game_id}, "
                            f"ply {ply}: CSV says {csv_san}, "
                            f"but PGN says {actual_san}."
                        )

                    next_move = (
                        moves[index + 1]
                        if index + 1 < len(moves)
                        else None
                    )

                    result = analyze_serious_error(
                        engine=engine,
                        board=board,
                        move=move,
                        next_move=next_move,
                        player=player,
                        game_id=game_id,
                        ply=ply,
                        game_result=game.headers.get(
                            "Result", "*"
                        )
                    )

                    rows.append(result)

                # Advance the board normally.
                board.push(move)

            print(
                f"Serious errors analyzed: "
                f"{sum(1 for r in rows if r['game_id'] == game_id)}"
            )

    finally:
        engine.quit()

    # Save detailed results.
    results = pd.DataFrame(rows)

    results.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # Summarize by the player who benefited.
    summary = (
        results.groupby("beneficiary")
        .agg(
            serious_errors_received=(
                "game_id", "count"
            ),
            winning_opportunities=(
                "opportunity_created", "sum"
            ),
            opportunities_preserved=(
                "opportunity_preserved", "sum"
            ),
            beneficiary_wins=(
                "beneficiary_outcome",
                lambda x: (x == "Win").sum()
            ),
            beneficiary_draws=(
                "beneficiary_outcome",
                lambda x: (x == "Draw").sum()
            ),
            beneficiary_losses=(
                "beneficiary_outcome",
                lambda x: (x == "Loss").sum()
            )
        )
        .reset_index()
    )

    summary["opportunity_rate"] = (
        summary["winning_opportunities"]
        / summary["serious_errors_received"]
        * 100
    ).round(2)

    summary["preservation_rate"] = (
        summary["opportunities_preserved"]
        / summary["winning_opportunities"].replace(0, pd.NA)
        * 100
    ).round(2)

    summary.to_csv(
        SUMMARY_FILE,
        index=False
    )

    print("\nWINNING OPPORTUNITY SUMMARY")
    print(summary.to_string(index=False))

    print("\nTOTAL SERIOUS ERRORS ANALYZED:")
    print(len(results))

    print("\nNEW WINNING OPPORTUNITIES:")
    print(int(results["opportunity_created"].sum()))

    print("\nOPPORTUNITIES PRESERVED AFTER THE REPLY:")
    print(int(results["opportunity_preserved"].sum()))

    print("\nFILES CREATED:")
    print(OUTPUT_FILE)
    print(SUMMARY_FILE)

    print("\nWINNING OPPORTUNITY ANALYSIS COMPLETE!")


if __name__ == "__main__":
    main()
