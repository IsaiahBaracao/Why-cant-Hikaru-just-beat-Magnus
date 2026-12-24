# Getting Started — Magnus vs Hikaru

Welcome! This guide is for users who want to run the project without manually
installing Python packages one by one.

## 1. Install Python

Install Python 3.10 or newer from the official Python website:

https://www.python.org/downloads/

During installation on Windows, enable **Add Python to PATH** if the installer
offers that option.

After installation, open PowerShell or the VS Code terminal and check:

```powershell
python --version
```

If Windows does not recognize `python`, finish or repair the Python installation
and make sure Python is added to PATH.

## 2. Extract the project

Extract the downloaded ZIP file. Open the extracted project folder — the folder
that contains `main.py`, `requirements.txt`, and `RUN.bat`.

Do not run commands from the outer download folder if those files are inside a
nested project folder.

## 3. Start the program on Windows

**Easiest method:** double-click `RUN.bat`.

Alternatively, open PowerShell or the VS Code terminal in the project folder
and run:

```powershell
.\RUN.bat
```

On first launch, the launcher should create the project's `.venv` environment
and install the packages listed in `requirements.txt`. An internet connection
is required for this initial installation. This can take a few minutes.

On later launches, run `RUN.bat` again. The project uses its own environment
rather than installing packages into your system-wide Python.

## 4. Use the program menu

Follow the numbered choices shown in the terminal. Type the number for the
option you want, then press Enter. For example, type `3` and press Enter to
start the core analysis; no second confirmation is required. The menu includes
options for viewing saved charts and statistical results, running the core
analysis, and running a fresh Stockfish analysis.

- **Saved results** let you inspect results already included with the project.
- **Fresh analysis** recalculates results and may take considerably longer.
  It may also require the PGN game archives and a compatible Stockfish engine.

## 5. If the program cannot find the PGN archives

The project may download the Carlsen and Nakamura PGN archives automatically
when the relevant analysis is started. This requires an internet connection.
If automatic downloading fails, check your connection and consult
`data/raw/README.md` for the data-source details.

Note that public PGN archives can change over time. A fresh run may therefore
not reproduce the exact historical sample or every number in the saved results.

## 6. Common troubleshooting

### `python` is not recognized

Install Python from https://www.python.org/downloads/, enable **Add Python to
PATH**, then close and reopen the terminal.

### A package such as `chess` is missing

Start the project with `RUN.bat` from the project root. Do not launch
`main.py` directly before the first automatic setup has completed.

### `RUN.bat` is not found

Make sure the terminal is in the folder containing `RUN.bat`. In PowerShell,
you can check with:

```powershell
dir main.py
dir RUN.bat
```

If either file is not found, move into the nested project folder first.

### Installation fails

Check your internet connection, confirm that Python is installed, and try
running `RUN.bat` again. If the error persists, copy the full terminal error
message when asking for help.

## 7. Project documentation

For research methods, data limitations, analysis details, and citations, read
`README.md`. Additional instructions may be available in the `analysis/`,
`visualization/`, `data/raw/`, and `engines/` folders.

---

**Tip:** For ordinary use, start with `RUN.bat`. It is the intended Windows
entry point for automatic environment setup.
