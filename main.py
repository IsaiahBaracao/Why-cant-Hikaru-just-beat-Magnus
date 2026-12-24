"""Beginner-friendly entry point for the Magnus vs Hikaru project.

Examples:
    python main.py              Show the interactive menu
    python main.py --charts     Open the saved chart report (no PGNs needed)
    python main.py --analyze    Download missing PGNs, then run the core pipeline
"""
import argparse
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CHART_REPORT = ROOT / "visualization" / "output" / "index.html"


def view_charts():
    if not CHART_REPORT.is_file():
        print("\nThe saved chart report is missing.")
        print("Try regenerating it with: python -m visualization.generate_charts")
        return 1

    print("\nOpening the saved charts and explanations in your web browser...")
    webbrowser.open(CHART_REPORT.resolve().as_uri())
    print(f"Report: {CHART_REPORT}")
    return 0


def run_analysis():
    from analysis.pgn_setup import ensure_pgn_files

    print("\n=== MAGNUS VS HIKARU: CORE ANALYSIS ===")
    print("The project needs the Carlsen and Nakamura PGN archives.")
    print("If they are missing, they will be downloaded from PGN Mentor.")
    print("Note: source archives can be updated over time, so rerunning with")
    print("current archives may not reproduce the historical 412-game snapshot exactly.")

    try:
        ensure_pgn_files()
    except Exception as exc:
        print(f"\nDATA SETUP FAILED\n{exc}")
        return 1

    from analysis.head_to_head import main as run_head_to_head
    from analysis.statistical_analysis import main as run_statistics
    from analysis.opening_analysis import main as run_openings

    try:
        run_head_to_head()
        run_statistics()
        run_openings()
    except Exception as exc:
        print(f"\nANALYSIS FAILED\n{exc}")
        return 1

    print("\nCore analysis finished. Updated CSV files are in data/processed/.")
    print("To open the charts, run: python main.py --charts")
    return 0


def show_menu():
    while True:
        print("\n" + "=" * 54)
        print("       MAGNUS VS HIKARU ANALYTICS")
        print("=" * 54)
        print("1. View the saved charts and explanations (recommended)")
        print("2. Run the core analysis (downloads missing PGN files)")
        print("3. Exit")
        choice = input("\nChoose an option [1-3]: ").strip()

        if choice == "1":
            view_charts()
        elif choice == "2":
            confirm = input(
                "\nThis downloads the current PGN Mentor archives if needed "
                "and updates core CSV outputs.\nContinue? [y/N]: "
            ).strip().lower()
            if confirm in {"y", "yes"}:
                run_analysis()
        elif choice == "3":
            print("Goodbye.")
            return 0
        else:
            print("Please enter 1, 2, or 3.")


def main():
    parser = argparse.ArgumentParser(description="Magnus vs Hikaru chess analytics")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--charts", action="store_true", help="Open the saved charts without PGN files")
    group.add_argument("--analyze", action="store_true", help="Download missing PGNs and run core analysis")
    args = parser.parse_args()

    if args.charts:
        return view_charts()
    if args.analyze:
        return run_analysis()
    return show_menu()


if __name__ == "__main__":
    sys.exit(main())
