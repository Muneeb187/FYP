from __future__ import annotations

import argparse
import gzip
import shutil
import urllib.request
from pathlib import Path

import pandas as pd

HIGGS_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00280/HIGGS.csv.gz"


def download_file(url: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)

    with urllib.request.urlopen(url) as response, destination.open("wb") as out_file:
        shutil.copyfileobj(response, out_file)

    return destination


def extract_gzip(gz_path: Path, csv_path: Path) -> Path:
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    with gzip.open(gz_path, "rb") as src, csv_path.open("wb") as dst:
        shutil.copyfileobj(src, dst)

    return csv_path


def build_column_names(total_columns: int) -> list[str]:
    if total_columns < 2:
        return ["value"]
    return ["label"] + [f"feature_{idx:02d}" for idx in range(1, total_columns)]


def write_preview_csv(gz_path: Path, preview_path: Path, rows: int) -> Path:
    preview_path.parent.mkdir(parents=True, exist_ok=True)

    chunks = pd.read_csv(gz_path, header=None, chunksize=200_000)
    collected = []
    collected_rows = 0

    for chunk in chunks:
        remaining = rows - collected_rows
        if remaining <= 0:
            break

        part = chunk.head(remaining)
        collected.append(part)
        collected_rows += len(part)

        if collected_rows >= rows:
            break

    if not collected:
        raise ValueError("No rows were read from the bulk dataset.")

    preview = pd.concat(collected, ignore_index=True)
    preview.columns = build_column_names(preview.shape[1])
    preview.to_csv(preview_path, index=False)
    return preview_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download a public million-row dataset (HIGGS: 11M rows, 29 columns). "
            "Optionally extract it or create a CSV preview for dashboard upload."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data") / "bulk",
        help="Directory where bulk dataset files are written.",
    )
    parser.add_argument(
        "--extract",
        action="store_true",
        help="Also extract HIGGS.csv from HIGGS.csv.gz (very large file).",
    )
    parser.add_argument(
        "--preview-rows",
        type=int,
        default=0,
        help="If > 0, write preview CSV with this many rows for quick upload testing.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir: Path = args.output_dir

    gz_path = output_dir / "HIGGS.csv.gz"
    print("Downloading HIGGS dataset (11M rows, 29 columns)...")
    download_file(HIGGS_URL, gz_path)
    print(f"Saved compressed file: {gz_path}")

    if args.extract:
        csv_path = output_dir / "HIGGS.csv"
        print("Extracting compressed dataset. This can take time and disk space...")
        extract_gzip(gz_path, csv_path)
        print(f"Saved extracted file: {csv_path}")

    if args.preview_rows > 0:
        preview_path = output_dir / f"HIGGS_preview_{args.preview_rows}.csv"
        print(f"Building preview CSV with {args.preview_rows} rows...")
        write_preview_csv(gz_path, preview_path, args.preview_rows)
        print(f"Saved preview CSV: {preview_path}")


if __name__ == "__main__":
    main()
