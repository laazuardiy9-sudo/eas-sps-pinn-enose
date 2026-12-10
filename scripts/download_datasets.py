"""
Download and extract the three UCI gas sensor datasets required by EAS SPS:
  - uci308 : Gas Sensor Array under Flow Modulation (https://archive.ics.uci.edu/dataset/308)
  - uci270 : Gas Sensor Array Drift at Different Concentrations (https://archive.ics.uci.edu/dataset/270)
  - uci322 : Gas Sensor Array under Dynamic Gas Mixtures (~600 MB raw) (https://archive.ics.uci.edu/dataset/322)

Usage:
  python scripts/download_datasets.py                  # download all three into ./data/
  python scripts/download_datasets.py --only 308       # download only UCI 308
  python scripts/download_datasets.py --only 308 270   # download UCI 308 and 270
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys
import urllib.request
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]

DATASETS = {
    "308": {
        "folder": "uci308",
        "url": "https://archive.ics.uci.edu/static/public/308/gas+sensor+array+under+flow+modulation.zip",
        "desc": "UCI 308 - Gas Sensor Array under Flow Modulation",
    },
    "270": {
        "folder": "uci270",
        "url": "https://archive.ics.uci.edu/static/public/270/gas+sensor+array+drift+dataset+at+different+concentrations.zip",
        "desc": "UCI 270 - Gas Sensor Array Drift at Different Concentrations",
    },
    "322": {
        "folder": "uci322",
        "url": "https://archive.ics.uci.edu/static/public/322/gas+sensor+array+under+dynamic+gas+mixtures.zip",
        "desc": "UCI 322 - Gas Sensor Array under Dynamic Gas Mixtures (~600 MB)",
    },
}


def _download_with_progress(url: str, dest: pathlib.Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "wb") as out:
        total = resp.headers.get("Content-Length")
        total_bytes = int(total) if total and total.isdigit() else None
        downloaded = 0
        chunk_size = 1024 * 256
        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            out.write(chunk)
            downloaded += len(chunk)
            if total_bytes:
                pct = 100.0 * downloaded / total_bytes
                sys.stdout.write(f"\r  Downloading {dest.name}: {downloaded/1e6:.1f}/{total_bytes/1e6:.1f} MB ({pct:.1f}%)")
            else:
                sys.stdout.write(f"\r  Downloading {dest.name}: {downloaded/1e6:.1f} MB")
            sys.stdout.flush()
    print()


def _extract_recursive_zips(target_dir: pathlib.Path) -> None:
    """Extract nested .zip archives if UCI wraps data files inside an inner zip."""
    for zp in list(target_dir.rglob("*.zip")):
        try:
            with zipfile.ZipFile(zp, "r") as zf:
                zf.extractall(zp.parent)
            zp.unlink()
        except zipfile.BadZipFile:
            pass


def download_dataset(key: str, data_root: pathlib.Path, force: bool = False) -> pathlib.Path:
    info = DATASETS[key]
    target_dir = data_root / info["folder"]
    if target_dir.exists() and any(target_dir.iterdir()) and not force:
        print(f"[SKIP] {info['desc']} already exists at {target_dir}")
        return target_dir

    target_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_root / f"{info['folder']}.zip"
    print(f"[GET ] {info['desc']}")
    _download_with_progress(info["url"], zip_path)

    print(f"  Extracting to {target_dir} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_dir)
    zip_path.unlink(missing_ok=True)
    _extract_recursive_zips(target_dir)
    print(f"[DONE] {info['folder']} ready at {target_dir}")
    return target_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Download UCI gas sensor datasets for EAS SPS.")
    parser.add_argument(
        "--only",
        nargs="+",
        choices=list(DATASETS.keys()),
        default=list(DATASETS.keys()),
        help="Dataset IDs to download (default: 308 270 322)",
    )
    parser.add_argument(
        "--dest",
        type=pathlib.Path,
        default=pathlib.Path(os.environ.get("EAS_DATA", ROOT / "data")),
        help="Destination root directory (default: $EAS_DATA or ./data)",
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if directory is non-empty")
    args = parser.parse_args()

    print(f"Data root: {args.dest}")
    for key in args.only:
        download_dataset(key, args.dest, force=args.force)


if __name__ == "__main__":
    main()
