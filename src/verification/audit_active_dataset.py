"""Audit the canonical POLCOVID dataset before a training run.

This checks the exact split files consumed by the current training scripts.  It
does not alter data and deliberately treats a failure as a reason not to train.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SPLIT_DIR = ROOT / "data" / "polcovid" / "splits"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit canonical POLCOVID splits.")
    parser.add_argument("--split-dir", type=Path, default=DEFAULT_SPLIT_DIR)
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "verification" / "active_split_audit.json")
    args = parser.parse_args()

    names = ("train", "validation", "test")
    tables = {}
    report = {"split_dir": str(args.split_dir.resolve()), "splits": {}, "overlaps": {}}
    required = {"image_path", "patient_id", "class_id"}
    for name in names:
        path = args.split_dir / f"{name}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing canonical split: {path}")
        frame = pd.read_csv(path)
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
        absent_images = int((~frame["image_path"].map(lambda value: Path(str(value)).is_file())).sum())
        duplicate_images = int(frame["image_path"].duplicated().sum())
        tables[name] = frame
        report["splits"][name] = {
            "rows": int(len(frame)), "patients": int(frame.patient_id.nunique()),
            "class_counts": {str(key): int(value) for key, value in frame.class_id.value_counts().sort_index().items()},
            "duplicate_image_paths": duplicate_images, "missing_image_files": absent_images,
            "sha256": digest(path),
        }
        if absent_images or duplicate_images:
            raise ValueError(f"{name} contains {absent_images} missing images and {duplicate_images} duplicate paths")

    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        patient_overlap = set(tables[left].patient_id) & set(tables[right].patient_id)
        image_overlap = set(tables[left].image_path) & set(tables[right].image_path)
        report["overlaps"][f"{left}_{right}"] = {"patients": len(patient_overlap), "images": len(image_overlap)}
        if patient_overlap or image_overlap:
            raise ValueError(f"Leakage detected between {left} and {right}: {len(patient_overlap)} patients, {len(image_overlap)} images")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nAudit passed: {args.output}")


if __name__ == "__main__":
    main()
