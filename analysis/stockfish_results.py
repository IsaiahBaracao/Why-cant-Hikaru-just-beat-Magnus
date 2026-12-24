"""Display the saved Stockfish findings without rerunning the engine.

Run from the repository root:
    python -m analysis.stockfish_results
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"


def _load_csv(filename):
    path = DATA / filename
    if not path.is_file():
        return None
    try:
        return pd.read_csv(path)
    except Exception as exc:
        print(f"Could not read {filename}: {exc}")
        return None


def _number(value, digits=2):
    try:
        return f"{float(value):,.{digits}f}"
    except (TypeError, ValueError):
        return "n/a"


def show_saved_results():
    print("\n" + "=" * 68)
    print("       SAVED STOCKFISH FINDINGS — MAGNUS VS HIKARU")
    print("=" * 68)
    print("These are the project's saved research results.")
    print("They are displayed from CSV files; Stockfish is NOT run by this option.")

    player = _load_csv("error_summary_by_player.csv")
    if player is None or not {"player", "moves", "average_loss", "median_loss",
                              "errors_per_100_moves",
                              "mistakes_and_blunders_per_100_moves"}.issubset(player.columns):
        print("\nThe saved player-level Stockfish summary is missing or incomplete.")
        print("Expected file: data/processed/error_summary_by_player.csv")
        return 1

    print("\n1. MOVE-ACCURACY SUMMARY")
    print("-" * 68)
    print(f"{'Player':<22} {'Moves':>8} {'Avg loss':>12} {'Median':>10} "
          f"{'Errors/100':>12} {'Mistakes+':>12}")
    for _, row in player.iterrows():
        print(f"{str(row['player']):<22} {int(row['moves']):>8,} "
              f"{_number(row['average_loss']):>12} "
              f"{_number(row['median_loss']):>10} "
              f"{_number(row['errors_per_100_moves']):>12} "
              f"{_number(row['mistakes_and_blunders_per_100_moves']):>12}")
    print("\nAverage and median loss are in centipawns. 'Errors/100' and "
          "'Mistakes+' are rates per 100 moves.")

    phase = _load_csv("error_summary_by_phase.csv")
    if phase is not None and {"player", "phase", "serious_errors_per_100_moves"}.issubset(phase.columns):
        print("\n2. SERIOUS ERRORS BY GAME PHASE (per 100 moves)")
        print("-" * 68)
        pivot = phase.pivot_table(index="phase", columns="player",
                                  values="serious_errors_per_100_moves")
        print(pivot.round(2).to_string())

    opp = _load_csv("opportunity_statistics_summary.csv")
    if opp is not None:
        print("\n3. SAVED WINNING-OPPORTUNITY STATISTICS")
        print("-" * 68)
        print(opp.to_string(index=False, max_rows=30))

    print("\n4. INTERPRETATION")
    print("-" * 68)
    print("The saved analysis reports average centipawn loss of about 107.79 "
          "for Magnus and 109.14 for Hikaru. This small difference alone "
          "does not establish a meaningful overall accuracy advantage.")
    print("The opportunity analysis found that Magnus created at least one "
          "qualifying opportunity in 57.99% of eligible games, versus 34.39% "
          "for Hikaru. Conditional preservation/conversion differences were "
          "not established as statistically conclusive. The latest cluster-bootstrap differences were ?2.91 pp for preservation, +5.43 pp for winning after an opportunity, and +7.64 pp for winning after preservation; all three confidence intervals crossed zero.")
    print("\n5. IMPORTANT LIMITATIONS")
    print("- Stockfish findings depend on engine version, depth, settings, and thresholds.")
    print("- The saved move analysis used Stockfish 19 at depth 10.")
    print("- Evaluation loss is position-dependent and is not a pure measure of playing strength.")
    print("- These are historical saved outputs; this menu option does not recompute them.")
    print("\nSource files: data/processed/error_summary_by_player.csv, "
          "error_summary_by_phase.csv, and opportunity_statistics_summary.csv (if present).")
    return 0


if __name__ == "__main__":
    raise SystemExit(show_saved_results())
