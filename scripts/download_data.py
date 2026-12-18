"""Download and extract the Kaggle Data Science Job Postings and Skills dataset."""

from pathlib import Path
import zipfile
import requests

DATASET_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "asaniczka/data-science-job-postings-and-skills"
)
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
ZIP_PATH = RAW_DIR / "data-science-job-postings-and-skills.zip"


def download_dataset() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading from {DATASET_URL} ...")
    with requests.get(DATASET_URL, stream=True, timeout=120, allow_redirects=True) as resp:
        print(f"HTTP status: {resp.status_code}")
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        downloaded = 0
        with open(ZIP_PATH, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
        print(f"Downloaded {downloaded / (1024 * 1024):.2f} MB (expected {total / (1024 * 1024):.2f} MB)")

    print(f"Extracting {ZIP_PATH.name} ...")
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(RAW_DIR)
        for info in zf.infolist():
            print(f"  - {info.filename} ({info.file_size / (1024 * 1024):.2f} MB)")
    print("Done.")


if __name__ == "__main__":
    download_dataset()
