"""Download the PGN Mentor player archives required by this project.

The downloaded archives are saved locally and are not added to Git.
"""
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile, BadZipFile
import io

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"

SOURCES = {
    "Carlsen.pgn": "https://www.pgnmentor.com/players/Carlsen.zip",
    "Nakamura.pgn": "https://www.pgnmentor.com/players/Nakamura.zip",
}
MAX_ARCHIVE_BYTES = 150 * 1024 * 1024
MAX_PGN_BYTES = 500 * 1024 * 1024


def _download(url: str) -> bytes:
    request = Request(url, headers={"User-Agent": "Magnus-vs-Hikaru-research-project/1.0"})
    with urlopen(request, timeout=60) as response:
        data = response.read(MAX_ARCHIVE_BYTES + 1)
    if len(data) > MAX_ARCHIVE_BYTES:
        raise RuntimeError("The downloaded archive exceeded the 150 MB safety limit.")
    return data


def ensure_pgn_files() -> list[Path]:
    """Ensure both required PGN files exist, downloading missing ones."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    results = []

    for expected_name, url in SOURCES.items():
        destination = RAW_DIR / expected_name
        if destination.is_file() and destination.stat().st_size > 0:
            print(f"[OK] Found {expected_name}")
            results.append(destination)
            continue

        print(f"\nDownloading {expected_name} archive from PGN Mentor...")
        try:
            archive_bytes = _download(url)
            with ZipFile(io.BytesIO(archive_bytes)) as archive:
                candidates = [
                    item for item in archive.infolist()
                    if not item.is_dir() and item.filename.lower().endswith(".pgn")
                ]
                if not candidates:
                    raise RuntimeError("The archive did not contain a PGN file.")

                # Prefer a PGN whose filename matches the expected player.
                chosen = next(
                    (item for item in candidates
                     if Path(item.filename).name.lower() == expected_name.lower()),
                    candidates[0],
                )
                if chosen.file_size > MAX_PGN_BYTES:
                    raise RuntimeError("The extracted PGN exceeded the 500 MB safety limit.")
                content = archive.read(chosen)
                if not content.strip():
                    raise RuntimeError("The downloaded PGN file is empty.")

            destination.write_bytes(content)
            print(f"[OK] Saved {expected_name} ({len(content):,} bytes)")
            results.append(destination)
        except (OSError, BadZipFile, RuntimeError, TimeoutError) as exc:
            if destination.exists():
                destination.unlink()
            raise RuntimeError(
                f"Could not obtain {expected_name} automatically.\n"
                f"Source: {url}\nReason: {exc}\n"
                "You can download the ZIP manually, extract its .pgn file, "
                f"and save it as data/raw/{expected_name}."
            ) from exc

    return results
