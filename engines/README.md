# Stockfish engine

The Stockfish executable is not committed to this repository.

On Windows 64-bit, from the project root with the Python environment activated, run:

```powershell
python -m analysis.stockfish_setup
```

The setup module downloads and verifies Stockfish 19 locally. The executable is ignored by Git under `engines/stockfish/`.

The current setup helper is Windows-specific. If you use another operating system, install a compatible Stockfish build yourself and adapt the setup helper before running the engine-dependent analyses.
