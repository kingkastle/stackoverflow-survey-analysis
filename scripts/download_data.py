"""Download the StackOverflow Developer Survey results used in this project.

Pulls the 2015 and 2025 survey result CSVs from the StackExchange Survey
archive into the local ``data/`` directory. Safe to re-run: existing files
are skipped unless ``--force`` is passed.
"""

import argparse
import os
import sys
import urllib.request

# Raw CSV exports of the StackOverflow Developer Survey, hosted via GitHub LFS.
DATASETS = {
    "2015": "https://media.githubusercontent.com/media/StackExchange/Survey/"
            "refs/heads/main/packages/archive/2015/results.csv",
    "2025": "https://media.githubusercontent.com/media/StackExchange/Survey/"
            "refs/heads/main/packages/archive/2025/results.csv",
}

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def download(year: str, url: str, force: bool = False) -> str:
    """Download a single survey CSV, returning the local path.

    Args:
        year: Survey year, used to name the output file.
        url: Source URL of the CSV.
        force: Re-download even if the file already exists.

    Returns:
        Path to the downloaded file on disk.
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    dest = os.path.join(DATA_DIR, f"survey_results_{year}.csv")

    if os.path.exists(dest) and not force:
        size_mb = os.path.getsize(dest) / 1e6
        print(f"[skip] {dest} already exists ({size_mb:.1f} MB)")
        return dest

    print(f"[download] {year} -> {dest}")
    urllib.request.urlretrieve(url, dest)
    size_mb = os.path.getsize(dest) / 1e6
    print(f"[done] {dest} ({size_mb:.1f} MB)")
    return dest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    args = parser.parse_args()

    for year, url in DATASETS.items():
        download(year, url, force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
