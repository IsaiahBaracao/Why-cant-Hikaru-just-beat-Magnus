
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENGINE_DIR = PROJECT_ROOT / "engines" / "stockfish"

DOWNLOAD_URL = (
    "https://github.com/official-stockfish/Stockfish/releases/"
    "download/sf_19/stockfish-windows-x86-64-universal.zip"
)


def find_stockfish():
    """Find the Stockfish executable in the installation folder."""
    if ENGINE_DIR.exists():
        for file in ENGINE_DIR.rglob("stockfish*.exe"):
            return file
    return None


def verify_stockfish(engine_path):
    """Check that Stockfish starts and responds to the UCI protocol."""
    try:
        result = subprocess.run(
            [str(engine_path)],
            input="uci\nquit\n",
            capture_output=True,
            text=True,
            timeout=30,
        )

        if "uciok" in result.stdout:
            print("Stockfish verified successfully!")
            return True

    except (OSError, subprocess.TimeoutExpired) as error:
        print(f"Could not verify Stockfish: {error}")

    return False


def install_stockfish():
    """Download and install Stockfish 19 for Windows x86-64."""
    if platform.system() != "Windows":
        raise RuntimeError("This installer is currently for Windows only.")

    if platform.machine().lower() not in ("amd64", "x86_64"):
        raise RuntimeError(
            "This installer requires a 64-bit Intel or AMD processor."
        )

    ENGINE_DIR.mkdir(parents=True, exist_ok=True)

    print("Checking for an existing Stockfish installation...")
    existing_engine = find_stockfish()

    if existing_engine and verify_stockfish(existing_engine):
        print(f"Using existing engine: {existing_engine}")
        return existing_engine

    print("Stockfish not found. Downloading Stockfish 19...")
    zip_path = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=".zip", delete=False
        ) as temp_file:
            zip_path = Path(temp_file.name)

        request = urllib.request.Request(
            DOWNLOAD_URL,
            headers={"User-Agent": "Magnus-vs-Hikaru-Research-Project"},
        )

        with urllib.request.urlopen(request, timeout=60) as response:
            with zip_path.open("wb") as output:
                shutil.copyfileobj(response, output)

        print("Download complete. Extracting files...")

        with zipfile.ZipFile(zip_path, "r") as archive:
            # Reject archive entries that attempt to write outside ENGINE_DIR.
            for member in archive.infolist():
                destination = (ENGINE_DIR / member.filename).resolve()
                if not destination.is_relative_to(ENGINE_DIR.resolve()):
                    raise RuntimeError("Unsafe path found in ZIP archive.")

            archive.extractall(ENGINE_DIR)

        engine_path = find_stockfish()

        if engine_path is None:
            raise RuntimeError(
                "The download completed, but no Stockfish executable was found."
            )

        if not verify_stockfish(engine_path):
            raise RuntimeError("Stockfish did not pass its startup test.")

        print(f"Installation complete: {engine_path}")
        return engine_path

    except Exception:
        # Remove an incomplete installation if setup fails.
        if ENGINE_DIR.exists():
            shutil.rmtree(ENGINE_DIR)
        raise

    finally:
        if zip_path and zip_path.exists():
            zip_path.unlink()


def get_stockfish_path():
    """Get Stockfish, installing it automatically if necessary."""
    return install_stockfish()


if __name__ == "__main__":
    try:
        path = get_stockfish_path()
        print(f"\nReady to use Stockfish at:\n{path}")
    except Exception as error:
        print(f"\nStockfish setup failed: {error}")

