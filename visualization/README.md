# Visualization

Run from the repository root:

```powershell
python -m visualization.generate_charts
```

This reads existing CSV files from `data/processed/` and writes 13 PNG charts plus:
- `output/index.html` — chart-and-interpretation layout
- `output/CHART_INTERPRETATIONS.md` — Markdown interpretation report

No PGN files or Stockfish executable are needed to regenerate these visualizations, provided the processed CSV files are present.
