"""Download and extract the UCI Online Retail II dataset."""

from pathlib import Path
import zipfile
import requests

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
ZIP_PATH = DATA_DIR / "online_retail_II.zip"
XLSX_PATH = DATA_DIR / "online_retail_II.xlsx"
UCI_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"


def download_online_retail_ii() -> Path:
    """Download and extract online_retail_II.xlsx from UCI ML Repository."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if XLSX_PATH.exists():
        print(f"Dataset already exists at {XLSX_PATH}")
        return XLSX_PATH

    print(f"Downloading UCI Online Retail II from {UCI_URL}...")
    with requests.get(UCI_URL, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with open(ZIP_PATH, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)

    print(f"Extracting {ZIP_PATH}...")
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(DATA_DIR)

    if not XLSX_PATH.exists():
        # Find extracted xlsx file if named slightly differently
        xlsx_files = list(DATA_DIR.glob("*.xlsx"))
        if xlsx_files:
            xlsx_files[0].rename(XLSX_PATH)
        else:
            raise FileNotFoundError("No .xlsx file found inside downloaded archive.")

    print(f"Ready: {XLSX_PATH} ({XLSX_PATH.stat().st_size / 1e6:.1f} MB)")
    return XLSX_PATH


if __name__ == "__main__":
    download_online_retail_ii()
