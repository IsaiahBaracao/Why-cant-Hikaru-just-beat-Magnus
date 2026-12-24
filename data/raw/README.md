# Raw PGN data

The raw player archives are not committed to this repository.

For a first-time setup, run this from the repository root:

```bash
python main.py --analyze
```

The application automatically downloads missing Carlsen and Nakamura PGN archives from PGN Mentor and saves the extracted files here as:

- `Carlsen.pgn`
- `Nakamura.pgn`

You can also download them manually from:
- https://www.pgnmentor.com/players/Carlsen.zip
- https://www.pgnmentor.com/players/Nakamura.zip

The `.gitignore` excludes `.pgn` files so local copies are not accidentally committed. PGN Mentor may update its archives; newer downloads may not reproduce the exact historical 412-game research snapshot.
