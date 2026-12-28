"""Download and extract the open-source nuScenes v1.0-mini dataset (~4.17 GB)."""

from __future__ import annotations

import shutil
import subprocess
import tarfile
from pathlib import Path

DATASET_URL = "https://www.nuscenes.org/data/v1.0-mini.tgz"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
ARCHIVE_PATH = DATA_DIR / "v1.0-mini.tgz"


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if (DATA_DIR / "v1.0-mini" / "scene.json").exists():
        print(f"Dataset already extracted at {DATA_DIR / 'v1.0-mini'}")
        return

    if not ARCHIVE_PATH.exists():
        print(f"Downloading {DATASET_URL} -> {ARCHIVE_PATH} ...")
        curl = shutil.which("curl")
        if curl:
            subprocess.run(
                [
                    curl, "-L", "-C", "-", "--retry", "10", "--retry-delay", "5",
                    "-o", str(ARCHIVE_PATH), "--progress-bar", DATASET_URL,
                ],
                check=True,
            )
        else:
            import urllib.request
            urllib.request.urlretrieve(DATASET_URL, ARCHIVE_PATH)

    print(f"Extracting {ARCHIVE_PATH} -> {DATA_DIR} ...")
    with tarfile.open(ARCHIVE_PATH, "r:gz") as tf:
        tf.extractall(DATA_DIR)
    print("Done! Dataset ready in data/v1.0-mini")


if __name__ == "__main__":
    main()
