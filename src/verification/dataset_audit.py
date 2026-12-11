from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = ROOT / "data" / "splits"
OUTPUT_DIR = ROOT / "reports" / "eda"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

files = {
    "train": INPUT_DIR / "train.csv",
    "validation": INPUT_DIR / "validation.csv",
    "test": INPUT_DIR / "test.csv"
}

frames = {}

for name, path in files.items():
    if path.exists():
        frames[name] = pd.read_csv(path)

summary = []

for name, df in frames.items():
    summary.append({
        "split": name,
        "records": len(df),
        "patients": df["patient_id"].nunique(),
        "covid": int((df["label"] == 1).sum()),
        "normal": int((df["label"] == 0).sum()),
        "missing_age": int(df["age"].isna().sum()),
        "missing_sex": int(df["sex"].isna().sum()),
        "missing_hospital": int(df["hospital_id"].isna().sum()),
        "duplicate_filenames": int(df["filename"].duplicated().sum()),
        "missing_images": int((~df["image_exists"]).sum())
    })

summary_df = pd.DataFrame(summary)
summary_df.to_csv(OUTPUT_DIR / "dataset_summary.csv", index=False)

all_df = pd.concat(frames.values(), ignore_index=True)

patient_split_counts = (
    all_df.groupby("patient_id")["set"]
    .nunique()
    .reset_index(name="split_count")
)

overlap = patient_split_counts[patient_split_counts["split_count"] > 1]

overlap.to_csv(OUTPUT_DIR / "patient_split_overlap.csv", index=False)

print("\nDATASET SUMMARY")
print(summary_df.to_string(index=False))

print(f"\nTotal records: {len(all_df)}")
print(f"Unique patients: {all_df['patient_id'].nunique()}")
print(f"Duplicate filenames: {all_df['filename'].duplicated().sum()}")
print(f"Patients appearing in multiple splits: {len(overlap)}")

print("\nCLASS DISTRIBUTION")
print(all_df["class"].value_counts(dropna=False))

print("\nHOSPITAL DISTRIBUTION")
print(all_df["hospital_id"].value_counts(dropna=False))
