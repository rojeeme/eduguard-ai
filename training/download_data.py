"""Download and profile UCI dataset 697 reproducibly.

Run from any directory:
    python training/download_data.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


DATASET_URL = "https://archive.ics.uci.edu/static/public/697/data.csv"
DATASET_ID = 697
EXPECTED_ROWS = 4424
EXPECTED_FEATURES = 36
TARGET_COLUMN = "Target"
EXPECTED_CLASSES = ["Dropout", "Enrolled", "Graduate"]
LICENSE = {
    "name": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
    "url": "https://creativecommons.org/licenses/by/4.0/",
}
CITATION = {
    "title": "Predict students' dropout and academic success",
    "authors": ["Realinho, V.", "Machado, J.", "Baptista, L.", "Martins, M. V."],
    "year": 2021,
    "repository": "UCI Machine Learning Repository",
    "doi": "10.24432/C5MC89",
    "url": "https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success",
}

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "raw" / "uci_697.csv"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(output: Path, force: bool = False) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and not force:
        return output

    temporary = output.with_suffix(output.suffix + ".part")
    request = urllib.request.Request(
        DATASET_URL,
        headers={"User-Agent": "EduGuard-AI/1.0 (educational research)"},
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            temporary.write_bytes(response.read())
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def profile(path: Path) -> dict:
    frame = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
    frame.columns = [str(column).strip() for column in frame.columns]
    if TARGET_COLUMN not in frame:
        raise ValueError(f"Missing required target column: {TARGET_COLUMN}")

    feature_count = frame.shape[1] - 1
    classes = sorted(frame[TARGET_COLUMN].dropna().astype(str).unique().tolist())
    problems = []
    if len(frame) != EXPECTED_ROWS:
        problems.append(f"expected {EXPECTED_ROWS} rows, found {len(frame)}")
    if feature_count != EXPECTED_FEATURES:
        problems.append(
            f"expected {EXPECTED_FEATURES} features, found {feature_count}"
        )
    if classes != sorted(EXPECTED_CLASSES):
        problems.append(f"expected classes {EXPECTED_CLASSES}, found {classes}")
    if problems:
        raise ValueError("Dataset validation failed: " + "; ".join(problems))

    return {
        "dataset_id": DATASET_ID,
        "source_url": DATASET_URL,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "file": str(path.relative_to(PROJECT_ROOT)),
        "sha256": sha256(path),
        "rows": int(len(frame)),
        "columns": int(frame.shape[1]),
        "feature_count": int(feature_count),
        "target": TARGET_COLUMN,
        "class_counts": {
            str(key): int(value)
            for key, value in frame[TARGET_COLUMN].value_counts().sort_index().items()
        },
        "missing_values": int(frame.isna().sum().sum()),
        "column_names": frame.columns.tolist(),
        "license": LICENSE,
        "citation": CITATION,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    path = download(args.output.resolve(), args.force)
    manifest = profile(path)
    manifest_path = path.with_name("uci_697_manifest.json")
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Dataset: {path}")
    print(f"SHA256:  {manifest['sha256']}")
    print(f"Profile: {manifest_path}")


if __name__ == "__main__":
    main()
