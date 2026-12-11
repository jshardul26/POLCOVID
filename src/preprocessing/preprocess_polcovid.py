"""Leakage-free POLCOVID preprocessing honoring hospital-scoped patient IDs and official splits."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "polcovid"
META = DATA / "metadata"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
DEFAULT_SPLITS_DIR = DATA / "splits_official"

SEED = 42
EXPECTED_CLASSES = {"COVID-19": 1, "NORMAL": 0}


def build_clean_splits(
    output_splits_dir: Path = DEFAULT_SPLITS_DIR,
    val_fraction: float = 0.15,
    seed: int = SEED,
) -> None:
    """Clean POLCOVID metadata, enforce composite (hospital_id, patient_id), and preserve official test set."""
    PROCESSED.mkdir(parents=True, exist_ok=True)
    output_splits_dir.mkdir(parents=True, exist_ok=True)

    covid = pd.read_csv(META / "metadata_COVID.tsv", sep="\t", encoding="utf-8")
    normal = pd.read_csv(META / "metadata_NORMAL.tsv", sep="\t", encoding="utf-8")
    covid["source_file"] = "metadata_COVID.tsv"
    normal["source_file"] = "metadata_NORMAL.tsv"

    df = pd.concat([covid, normal], ignore_index=True)
    original_records = len(df)

    df["filename"] = df["filename"].astype(str).str.strip().str.replace("\\", "/", regex=False)
    df["class"] = (
        df["class"]
        .astype(str)
        .str.strip()
        .replace({"COVID": "COVID-19", "COVID19": "COVID-19", "NORMAL": "NORMAL"})
    )
    df = df[df["class"].isin(EXPECTED_CLASSES.keys())].copy()
    df["class_id"] = df["class"].map(EXPECTED_CLASSES)

    for col in ("patient_id", "hospital_id", "age", "smoke_packyears"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in ("sex", "smoke", "subtype", "quality", "set"):
        if col in df.columns:
            df[col] = df[col].replace(
                ["NA", "N/A", "", "nan", "NaN", "None", "NONE"], np.nan
            )
            df[col] = df[col].astype("string").str.strip()

    df["sex"] = df["sex"].str.title()
    df["smoke"] = df["smoke"].str.upper()
    df["quality"] = df["quality"].str.title()
    df["set"] = df["set"].str.lower()

    df["invalid_age"] = df["age"].isna() | (df["age"] <= 0) | (df["age"] > 120)
    df.loc[df["invalid_age"], "age"] = np.nan
    df["duplicate_filename"] = df["filename"].duplicated(keep=False)

    image_paths = {p.name.lower(): p for p in RAW.rglob("*") if p.is_file()}
    df["image_path"] = df["filename"].str.lower().map(image_paths.get)
    df["image_exists"] = df["image_path"].notna()
    df["bad_quality"] = df["quality"].fillna("").eq("Bad")

    df["usable"] = (
        df["image_exists"]
        & df["patient_id"].notna()
        & df["hospital_id"].notna()
        & df["class"].isin(EXPECTED_CLASSES.keys())
        & ~df["duplicate_filename"]
        & ~df["bad_quality"]
    )
    excluded_records = int((~df["usable"]).sum())
    clean = df[df["usable"]].copy()

    # POLCOVID patient_id is only unique within each hospital_id
    clean["unique_patient_id"] = (
        clean["hospital_id"].astype(int).astype(str)
        + "_"
        + clean["patient_id"].astype(int).astype(str)
    )

    # Preserve official Prazuch et al. (2025) hold-out test split; split official train into train/val
    # stratified by (hospital_id, class) at the unique_patient_id level.
    official_test_mask = clean["set"].eq("hold-out test")
    test = clean[official_test_mask].copy()
    train_pool = clean[~official_test_mask].copy()

    patient_table = (
        train_pool.groupby("unique_patient_id")
        .agg(hospital_id=("hospital_id", "first"), class_id=("class_id", "first"))
        .reset_index()
    )
    patient_table["strat_key"] = (
        patient_table["hospital_id"].astype(int).astype(str)
        + "_"
        + patient_table["class_id"].astype(int).astype(str)
    )

    rng = np.random.default_rng(seed)
    val_patients = []
    train_patients = []
    for _key, grp in patient_table.groupby("strat_key"):
        pids = grp["unique_patient_id"].to_numpy().copy()
        rng.shuffle(pids)
        n_val = int(round(len(pids) * val_fraction)) if len(pids) > 1 else 0
        val_patients.extend(pids[:n_val])
        train_patients.extend(pids[n_val:])

    train = train_pool[train_pool["unique_patient_id"].isin(train_patients)].copy()
    validation = train_pool[train_pool["unique_patient_id"].isin(val_patients)].copy()

    train["split"] = "train"
    validation["split"] = "validation"
    test["split"] = "test"

    assert set(train["unique_patient_id"]).isdisjoint(set(validation["unique_patient_id"]))
    assert set(train["unique_patient_id"]).isdisjoint(set(test["unique_patient_id"]))
    assert set(validation["unique_patient_id"]).isdisjoint(set(test["unique_patient_id"]))

    age_median = train["age"].median()
    packyears_median = train["smoke_packyears"].median()

    for frame in (train, validation, test):
        frame["age_missing"] = frame["age"].isna().astype(int)
        frame["sex_missing"] = frame["sex"].isna().astype(int)
        frame["smoke_missing"] = frame["smoke"].isna().astype(int)
        frame["smoke_packyears_missing"] = frame["smoke_packyears"].isna().astype(int)
        frame["age"] = frame["age"].fillna(age_median)
        frame["smoke_packyears"] = frame["smoke_packyears"].fillna(packyears_median)
        frame["sex"] = frame["sex"].fillna("Unknown")
        frame["smoke"] = frame["smoke"].fillna("Unknown")
        frame["subtype"] = frame["subtype"].fillna("Unknown")

    clean_out = pd.concat([train, validation, test], ignore_index=True)

    # Note: target-derived patient_profile is intentionally omitted to prevent leakage.
    master_columns = [
        "filename",
        "image_path",
        "unique_patient_id",
        "patient_id",
        "hospital_id",
        "sex",
        "age",
        "smoke",
        "smoke_packyears",
        "class",
        "class_id",
        "quality",
        "subtype",
        "age_missing",
        "sex_missing",
        "smoke_missing",
        "smoke_packyears_missing",
        "split",
    ]

    clean_out[master_columns].to_csv(PROCESSED / "polcovid_clean_official.csv", index=False)
    train[master_columns].to_csv(output_splits_dir / "train.csv", index=False)
    validation[master_columns].to_csv(output_splits_dir / "validation.csv", index=False)
    test[master_columns].to_csv(output_splits_dir / "test.csv", index=False)

    print("POLCOVID OFFICIAL-SPLIT PREPROCESSING COMPLETE")
    print(f"Original records: {original_records} | Clean usable: {len(clean_out)} | Excluded: {excluded_records}")
    print(f"Unique (hospital_id, patient_id): {clean_out['unique_patient_id'].nunique()}")
    print(f"Train:      {len(train)} records (COVID={(train['class_id']==1).sum()}, NORMAL={(train['class_id']==0).sum()})")
    print(f"Validation: {len(validation)} records (COVID={(validation['class_id']==1).sum()}, NORMAL={(validation['class_id']==0).sum()})")
    print(f"Test (official hold-out): {len(test)} records (COVID={(test['class_id']==1).sum()}, NORMAL={(test['class_id']==0).sum()})")
    print(f"Saved splits to: {output_splits_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess POLCOVID with hospital-scoped patient IDs and official hold-out split")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_SPLITS_DIR,
        help="Destination directory for split CSVs (defaults to data/splits_official so existing CNN splits remain intact)",
    )
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    build_clean_splits(output_splits_dir=args.output_dir, val_fraction=args.val_fraction, seed=args.seed)


if __name__ == "__main__":
    main()
