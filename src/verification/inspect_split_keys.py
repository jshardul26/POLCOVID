from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
META = ROOT / "data" / "polcovid" / "metadata"

covid = pd.read_csv(META / "metadata_COVID.tsv", sep="\t")
normal = pd.read_csv(META / "metadata_NORMAL.tsv", sep="\t")

df = pd.concat([covid, normal], ignore_index=True)

print("\n" + "=" * 70)
print("POLCOVID PRIMARY-KEY INSPECTION")
print("=" * 70)

print(f"\nTotal records: {len(df)}")

candidate_keys = {
    "patient_id": [
        "patient_id"
    ],

    "patient_id + hospital_id": [
        "patient_id",
        "hospital_id"
    ],

    "patient_id + set": [
        "patient_id",
        "set"
    ],

    "patient_id + source_file": [
        "patient_id",
        "source_file"
    ],

    "patient_id + hospital_id + set": [
        "patient_id",
        "hospital_id",
        "set"
    ],

    "patient_id + hospital_id + source_file": [
        "patient_id",
        "hospital_id",
        "source_file"
    ],

    "patient_id + set + source_file": [
        "patient_id",
        "set",
        "source_file"
    ],

    "patient_id + hospital_id + set + source_file": [
        "patient_id",
        "hospital_id",
        "set",
        "source_file"
    ],

    "filename": [
        "filename"
    ]
}

print("\n" + "-" * 70)
print("COLUMN AVAILABILITY")
print("-" * 70)

for column in [
    "patient_id",
    "hospital_id",
    "set",
    "source_file",
    "filename",
    "class"
]:
    if column in df.columns:
        print(
            f"{column:<20} "
            f"FOUND | unique={df[column].nunique(dropna=False)} | "
            f"missing={df[column].isna().sum()}"
        )
    else:
        print(f"{column:<20} NOT FOUND")

print("\n" + "-" * 70)
print("UNIQUE COMBINATION ANALYSIS")
print("-" * 70)

for name, columns in candidate_keys.items():

    if not all(column in df.columns for column in columns):
        print(f"\n{name}")
        print("STATUS: SKIPPED — column missing")
        continue

    unique_count = (
        df[columns]
        .drop_duplicates()
        .shape[0]
    )

    duplicate_rows = len(df) - unique_count

    duplicated_groups = (
        df.groupby(columns, dropna=False)
        .size()
    )

    groups_with_multiple_records = (
        duplicated_groups > 1
    ).sum()

    maximum_records_per_group = (
        duplicated_groups.max()
    )

    print(f"\n{name}")
    print(f"Columns:                  {columns}")
    print(f"Unique combinations:      {unique_count}")
    print(f"Duplicate records:        {duplicate_rows}")
    print(
        f"Groups with >1 records:   "
        f"{groups_with_multiple_records}"
    )
    print(
        f"Maximum records/group:    "
        f"{maximum_records_per_group}"
    )

print("\n" + "=" * 70)
print("PATIENT CLASS ANALYSIS")
print("=" * 70)

patient_class = (
    df.groupby("patient_id")["class"]
    .nunique()
)

print(
    f"\nPatients:                 "
    f"{patient_class.shape[0]}"
)

print(
    f"Patients with one class:  "
    f"{(patient_class == 1).sum()}"
)

print(
    f"Patients with >1 class:   "
    f"{(patient_class > 1).sum()}"
)

print("\n" + "=" * 70)
print("END OF INSPECTION")
print("=" * 70)