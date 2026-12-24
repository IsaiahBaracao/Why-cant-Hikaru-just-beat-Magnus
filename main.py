"""Beginner-friendly entry point for the Magnus vs Hikaru project.

Examples:
    python main.py              Show the interactive menu
    python main.py --charts     Open the saved chart report (no PGNs needed)
    python main.py --analyze    Download missing PGNs, then run the core pipeline
    python main.py --stockfish-results  Display saved Stockfish findings
    python main.py --stockfish   Run a fresh Stockfish engine analysis
"""
import argparse
import hashlib
import os
import subprocess
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REQUIREMENTS = ROOT / "requirements.txt"
VENV_DIR = ROOT / ".venv"
BOOTSTRAP_MARKER = VENV_DIR / ".requirements.sha256"


def prepare_environment():
    """Create a project venv, install requirements, and relaunch inside it."""
    if not REQUIREMENTS.is_file():
        print("ERROR: requirements.txt is missing from the project folder.")
        raise SystemExit(1)

    if os.name == "nt":
        venv_python = VENV_DIR / "Scripts" / "python.exe"
    else:
        venv_python = VENV_DIR / "bin" / "python"

    if not venv_python.is_file():
        print("\n[SETUP] Creating this project's private Python environment...")
        try:
            subprocess.run([sys.executable, "-m", "venv", str(VENV_DIR)], check=True)
        except subprocess.CalledProcessError:
            print("\nCould not create the virtual environment. Install Python with the venv component and try again.")
            raise SystemExit(1)

    requirements_hash = hashlib.sha256(REQUIREMENTS.read_bytes()).hexdigest()
    installed_hash = BOOTSTRAP_MARKER.read_text(encoding="utf-8").strip() if BOOTSTRAP_MARKER.is_file() else ""
    if installed_hash != requirements_hash:
        print("\n[SETUP] Installing or updating required Python packages...")
        print("This may take a few minutes on the first run. An internet connection is required.")
        try:
            subprocess.run(
                [str(venv_python), "-m", "pip", "install", "--disable-pip-version-check", "-r", str(REQUIREMENTS)],
                cwd=ROOT,
                check=True,
            )
            BOOTSTRAP_MARKER.write_text(requirements_hash, encoding="utf-8")
        except subprocess.CalledProcessError:
            print("\n[SETUP FAILED] Package installation did not finish successfully.")
            print("Check your internet connection, then run this program again.")
            raise SystemExit(1)

    # Re-run the entry point with the private environment's interpreter.
    if Path(sys.prefix).resolve() != VENV_DIR.resolve():
        os.execv(str(venv_python), [str(venv_python), str(Path(__file__).resolve()), *sys.argv[1:]])


prepare_environment()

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


def run_stockfish_analysis():
    """Run the resumable Stockfish move-evaluation pipeline."""
    print("\\n=== FRESH STOCKFISH ENGINE ANALYSIS ===")
    try:
        from analysis.pgn_setup import ensure_pgn_files
        ensure_pgn_files()
        from analysis.stockfish_setup import get_stockfish_path
        get_stockfish_path()
        from analysis.stockfish_analysis import main as run_stockfish
        run_stockfish()
    except Exception as exc:
        print(f"\\nSTOCKFISH ANALYSIS FAILED\\n{exc}")
        return 1
    print("\\nStockfish analysis finished. Review data/processed/ for updated outputs.")
    return 0


def show_menu():
    while True:
        print("\n" + "=" * 54)
        print("       MAGNUS VS HIKARU ANALYTICS")
        print("=" * 54)
        print("1. View the saved charts and explanations (recommended)")
        print("2. View saved statistical results, including Stockfish findings")
        print("3. Run the core analysis (downloads missing PGN files)")
        print("4. Run fresh Stockfish engine analysis (time-consuming)")
        print("5. Exit")
        try:
            choice = input("\nChoose an option [1-5]: ").strip()
        except EOFError:
            print("\nNo keyboard input was received. Run RUN.bat from a normal PowerShell or Command Prompt window.")
            return 1

        if choice == "1":
            view_charts()
        elif choice == "2":
            from analysis.stockfish_results import show_saved_results
            show_saved_results()
        elif choice == "3":
            # Run immediately: selecting option 3 is the user's confirmation.
            run_analysis()
        elif choice == "4":
            confirm = input(
                "\nFresh Stockfish analysis can take a long time and requires "
                "the PGN files and Stockfish engine. Continue? [y/N]: "
            ).strip().lower()
            if confirm in {"y", "yes"}:
                run_stockfish_analysis()
        elif choice == "5":
            print("Goodbye.")
            return 0
        else:
            print("Please enter a number from 1 to 5.")


def main():
    parser = argparse.ArgumentParser(description="Magnus vs Hikaru chess analytics")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--charts", action="store_true", help="Open the saved charts without PGN files")
    group.add_argument("--analyze", action="store_true", help="Download missing PGNs and run core analysis")
    group.add_argument("--stockfish-results", action="store_true", help="Display saved Stockfish statistical findings")
    group.add_argument("--stockfish", action="store_true", help="Run fresh Stockfish engine analysis (time-consuming)")
    args = parser.parse_args()

    if args.charts:
        return view_charts()
    if args.analyze:
        return run_analysis()
    if args.stockfish_results:
        from analysis.stockfish_results import show_saved_results
        return show_saved_results()
    if args.stockfish:
        return run_stockfish_analysis()
    return show_menu()


if __name__ == "__main__":
    sys.exit(main())
