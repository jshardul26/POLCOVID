from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data" / "polcovid" / "processed" / "polcovid_master.csv"
OUTPUT_DIR = ROOT / "data" / "splits"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT)

df = df[df["image_exists"] == True].copy()
df["set"] = df["set"].astype("string").str.strip().str.lower()

train = df[df["set"] == "train"].copy()
test = df[df["set"] == "hold-out test"].copy()

train.to_csv(OUTPUT_DIR / "train.csv", index=False)
test.to_csv(OUTPUT_DIR / "test.csv", index=False)

print(f"Train: {len(train)}")
print(f"Test: {len(test)}")
print(f"Unique train patients: {train['patient_id'].nunique()}")
print(f"Unique test patients: {test['patient_id'].nunique()}")
