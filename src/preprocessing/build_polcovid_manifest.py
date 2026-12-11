from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "polcovid"
METADATA_DIR = DATA_DIR / "metadata"
OUTPUT_DIR = DATA_DIR / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

covid = pd.read_csv(METADATA_DIR / "metadata_COVID.tsv", sep="\t", encoding="utf-8")
normal = pd.read_csv(METADATA_DIR / "metadata_NORMAL.tsv", sep="\t", encoding="utf-8")

covid["label"] = 1
normal["label"] = 0

df = pd.concat([covid, normal], ignore_index=True)

df["filename"] = df["filename"].astype(str).str.strip()
df["class"] = df["class"].astype(str).str.strip()
df["sex"] = df["sex"].replace("NA", pd.NA)
df["age"] = pd.to_numeric(df["age"], errors="coerce")
df["hospital_id"] = pd.to_numeric(df["hospital_id"], errors="coerce")
df["patient_id"] = pd.to_numeric(df["patient_id"], errors="coerce")

image_paths = []

for _, row in df.iterrows():
    filename = row["filename"]
    candidates = [
        DATA_DIR / "raw" / "covid" / filename,
        DATA_DIR / "raw" / "normal" / filename
    ]

    path = next((p for p in candidates if p.exists()), None)
    image_paths.append(str(path.relative_to(ROOT)) if path else "")

df["image_path"] = image_paths
df["image_exists"] = df["image_path"] != ""

df.to_csv(OUTPUT_DIR / "polcovid_master.csv", index=False)

print(f"Total records: {len(df)}")
print(f"COVID records: {(df['label'] == 1).sum()}")
print(f"NORMAL records: {(df['label'] == 0).sum()}")
print(f"Images found: {df['image_exists'].sum()}")
print(f"Images missing: {(~df['image_exists']).sum()}")
print(f"Output: {OUTPUT_DIR / 'polcovid_master.csv'}")
