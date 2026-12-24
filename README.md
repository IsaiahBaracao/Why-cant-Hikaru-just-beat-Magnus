> **New here?** Start with [`GETTING_STARTED.md`](GETTING_STARTED.md) for the beginner-friendly installation and launch guide. On Windows, run `RUN.bat` from the project folder.

# Magnus vs Hikaru: Chess Rivalry Analysis

## Automatic setup for new users

On Windows, double-click `RUN.bat` to start the project. Alternatively, run `python main.py` from this folder. On the first launch, the program automatically creates a project-local `.venv`, installs every package listed in `requirements.txt`, and restarts inside that environment. It only repeats package installation when `requirements.txt` changes. An internet connection is required for the first installation and later dependency updates. Python 3 must already be installed.

Do not run the analysis modules directly before setup. Start the project through `RUN.bat` or `python main.py`; the launcher prepares the environment before loading analysis code.

A Python research project examining the head-to-head chess rivalry between **Magnus Carlsen** and **Hikaru Nakamura**.

The project combines PGN data processing, Stockfish position evaluation, descriptive statistics, confidence intervals, regression models, and event-clustered bootstrap analysis to investigate factors associated with the players' head-to-head results.

> **Research scope:** The analyses are observational. Statistical associations should not be interpreted as proof of cause and effect.

## Research questions

1. Who has the overall advantage in the head-to-head record?
2. Does Magnus's performance differ when playing White versus Black?
3. How does the head-to-head record vary across historical eras?
4. Do opening families show different descriptive results?
5. How do the players compare on engine-evaluated move loss and serious errors?
6. Which player more frequently creates and preserves winning opportunities after serious opponent errors?
7. Do the available time-control categories show different results?
8. Does the association between color and outcome vary across time-control categories?
9. Do historical Elo ratings help explain game outcomes?

## Current dataset and headline findings

The processed research dataset contains **412 completed head-to-head games** across **159 events**.

| Outcome | Games |
|---|---:|
| Magnus wins | 145 |
| Draws | 184 |
| Hikaru wins | 83 |
| **Total** | **412** |

Magnus's overall score is **57.52%** of available points (one point for a win, half a point for a draw).

Other principal findings from the current analyses:

- Magnus scored **63.38%** when playing White and **51.26%** when playing Black.
- The descriptive head-to-head score was 64.29% in the early era, 59.72% in the middle era, and 54.57% in the recent era. The overall era comparison was not statistically significant.
- Stockfish analysis covered approximately 40,381 move records. The average evaluation losses were close: 107.79 centipawns for Magnus and 109.14 for Hikaru.
- Magnus received qualifying winning opportunities in 57.99% of eligible games, compared with 34.39% for Hikaru. The analysis did not establish a significant difference in preservation or conversion rates conditional on an opportunity.
- The time-control analysis did not establish convincing performance differences between the classified formats after adjustment.
- The additive time-control/color model estimated a positive White-minus-Black association for Magnus across the six categories. The formal color-by-time-control interaction tests were borderline but did not meet the conventional 0.05 significance threshold.

These findings are summarized here for orientation. See the saved CSV and text outputs in `data/processed/` for the underlying results and model tables.

## Project structure

```text
Magnus-vs-Hikaru/
├── analysis/
│   ├── head_to_head.py
│   ├── statistical_analysis.py
│   ├── opening_analysis.py
│   ├── head_to_head_era.py
│   ├── head_to_head_elo_regression.py
│   ├── stockfish_setup.py
│   ├── stockfish_analysis.py
│   ├── error_analysis.py
│   ├── phase_analysis.py
│   ├── advantage_conversion.py
│   ├── winning_opportunity.py
│   ├── opportunity_statistics.py
│   ├── opportunity_conditions.py
│   ├── opportunity_regression.py
│   └── time-control analysis modules
├── data/
│   ├── raw/          # Add the source PGN files locally
│   └── processed/    # Saved datasets and analysis outputs
├── engines/          # Stockfish is installed here locally
├── visualization/
├── main.py
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.11 or newer
- Windows 64-bit is the currently documented and tested environment for the Stockfish setup helper.
- Git
- Internet access when downloading the PGN source files or installing Stockfish.

## Setup

### 1. Clone the repository

```bash
git clone <YOUR-GITHUB-REPOSITORY-URL>
cd Magnus-vs-Hikaru
```

Replace the placeholder with your repository URL.

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

Windows Command Prompt:

```bat
py -m venv .venv
.venv\Scripts\activate.bat
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## First-time user guide (recommended)

You can explore the project's saved findings **without downloading any PGN files**.

### Option A — View the existing charts

After installing the requirements, run:

```bash
python main.py --charts
```

This opens `visualization/output/index.html` in your web browser. The repository already includes the 13 chart images, the interactive-style HTML report, and written interpretations. You can also open the HTML file directly by double-clicking it in File Explorer.

To regenerate the charts from the included processed CSV files:

```bash
python -m visualization.generate_charts
```

This chart-only route does not require the raw PGNs or Stockfish.

### Option B — Run the core analysis from raw games

Run:

```bash
python main.py --analyze
```

The program checks for these files:

```text
data/raw/Carlsen.pgn
data/raw/Nakamura.pgn
```

If either file is missing, it offers an automatic setup by downloading the corresponding player archive from PGN Mentor and extracting the PGN into `data/raw/`. You do not need to manually locate or extract the files.

You can also start the interactive menu with:

```bash
python main.py
```

Choose from the interactive menu:
1. View the saved charts and explanations.
2. View saved statistical results, including Stockfish findings (no engine run required).
3. Run the core analysis (downloads missing PGN files; starts immediately).
4. Run fresh Stockfish engine analysis (requires PGNs and Stockfish; may take a long time).
5. Exit.

You can also display the saved Stockfish tables directly:

```bash
python main.py --stockfish-results
```

To run a new Stockfish evaluation of the games:

```bash
python main.py --stockfish
```

The saved-results option reads the included processed CSV files and does not need raw PGNs or a Stockfish executable. The fresh-analysis option does need both and can take substantial time.

**Important data-version note:** PGN Mentor updates its player archives. The current downloads may therefore contain games or metadata that differ from the historical source snapshot used to produce this project's saved 412-game results. The included processed files and charts preserve the reported research snapshot. Rerunning the core pipeline with a newer archive may update those outputs and may not reproduce exactly 412 games.

PGN Mentor describes its player PGN downloads as free and provides individual player archives. Please review the source's current terms before redistributing downloaded raw files. The downloaded PGNs remain local and are excluded from Git by `.gitignore`.

Source page: https://www.pgnmentor.com/files.html

## Run additional analyses

The project contains separate modules for the additional research stages. Run commands from the repository root using `python -m`.

### Historical performance and ratings

```bash
python -m analysis.head_to_head_era
python -m analysis.head_to_head_elo_regression
```

### View saved Stockfish findings (no engine required)\n\n```bash\npython main.py --stockfish-results\n```\n\nThis displays the saved player-level centipawn-loss and error-rate tables, game-phase comparisons, and available opportunity summary. It does not rerun Stockfish.\n\n### Stockfish installation and move analysis

Stockfish is not committed to the repository. On Windows 64-bit, install it locally with:

```bash
python -m analysis.stockfish_setup
```

Then run:

```bash
python -m analysis.stockfish_analysis
python -m analysis.error_analysis
python -m analysis.phase_analysis
python -m analysis.advantage_conversion
```

Stockfish analysis is computationally intensive. The resumable move-analysis script saves completed game results so an interrupted run can continue.

### Winning-opportunity analysis

After the Stockfish move analysis and error classification outputs are available:

```bash
python -m analysis.winning_opportunity
python -m analysis.opportunity_statistics
python -m analysis.opportunity_conditions
python -m analysis.opportunity_regression
```

The opportunity analysis uses Stockfish and may take considerable time.

### Time-control analysis

Time-control classification and modelling scripts depend on intermediate CSV files created by earlier time-control stages. Follow the classification sequence:

```bash
python -m analysis.check_time_control_categories
python -m analysis.refine_time_control_categories
python -m analysis.expand_time_control_categories
python -m analysis.verify_time_control_events
python -m analysis.verified_time_control_performance
python -m analysis.time_control_sensitivity
```

Then run the regression and bootstrap analyses:

```bash
python -m analysis.time_control_regression
python -m analysis.time_control_ordinal_regression
python -m analysis.time_control_multinomial_regression
python -m analysis.time_control_color_bootstrap
python -m analysis.time_control_color_interaction_bootstrap
```

**Important:** Not every analysis is run by `main.py`. Some modules depend on outputs from earlier stages. The processed CSV files included in the repository preserve the results used in the current research report.


## Generate the charts and visual report

The repository includes a visualization module that reads the existing CSV files in `data/processed/`. It does **not** rerun the PGN extraction, Stockfish engine evaluation, or statistical models.

From the repository root, after installing `requirements.txt`, run:

```bash
python -m visualization.generate_charts
```

The command creates 13 high-resolution PNG charts and two reports in `visualization/output/`:

- `index.html` — side-by-side chart and interpretation report. Open this file in a web browser.
- `CHART_INTERPRETATIONS.md` — Markdown report containing each chart, its interpretation, and its methodological limitation.
- `01_overall_outcomes.png` through `13_elo_coefficients.png` — individual chart images.

The charts cover:
1. Overall wins, draws, and losses.
2. Magnus's performance with White and Black.
3. Performance across historical eras.
4. Results by ECO opening family.
5. Stockfish error-rate comparisons.
6. Serious errors by game phase.
7. Creation of winning opportunities.
8. Opportunity preservation and subsequent wins.
9. Results across time-control categories.
10. Adjusted color and time-control predictions.
11. Bootstrap intervals for the color association.
12. Formal tests of the color-by-time-control interaction.
13. Historical Elo coefficient estimates.

Each chart is accompanied by a plain-language explanation and a limitation note. Interpretations distinguish descriptive differences from statistically supported findings. In particular, the era, opening, time-control, and engine-accuracy comparisons should not be overstated as causal findings.


## Methodological notes and limitations

- The head-to-head dataset is derived from PGN game archives. Duplicate detection uses game headers and move sequences; inconsistent or incomplete metadata can affect matching.
- Unfinished games are excluded from completed-game score calculations.
- The PGN files did not provide usable game-level `TimeControl` headers for the 412 head-to-head games. Time-control groups were therefore classified using event-level information and available clock labels. Some categories are explicitly verified, while others are likely, mixed, or uncertain.
- Historical Elo headers may not represent the same rating pool across standard, rapid, and blitz formats.
- Stockfish evaluations depend on engine version, depth, settings, and position context. Evaluation loss is not a pure measure of player skill.
- The game-stage analysis uses ply-count cutoffs as a proxy; it does not identify opening, middlegame, and endgame from chess-position characteristics.
- Games from the same event may be statistically dependent. Event-clustered procedures were used in selected analyses, including the bootstrap comparisons.
- Bootstrap intervals shown for multiple subgroups are pointwise unless explicitly stated otherwise. Multiple-comparison uncertainty should be considered.
- Regression and opportunity analyses are observational and do not establish causation.

## Reproducibility and saved outputs

The `data/processed/` directory contains the intermediate datasets and CSV/text outputs used in the current analyses, including:

- Head-to-head game records and summaries.
- Historical ratings and era comparisons.
- Stockfish move evaluations and error classifications.
- Winning-opportunity records and summaries.
- Time-control classifications, regression outputs, and sensitivity analyses.
- Additive and interaction event-cluster bootstrap confidence intervals.

The saved outputs are research artifacts. To reproduce the full pipeline from raw data, obtain the PGN files, install the dependencies, install Stockfish where required, and run the analysis modules in their dependency order.

## Author

Isaiah Julian Q. Baracao  
University of the Philippines
