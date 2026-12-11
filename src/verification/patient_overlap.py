from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TRAIN = pd.read_csv(ROOT / "data" / "splits" / "train.csv")
TEST = pd.read_csv(ROOT / "data" / "splits" / "test.csv")

train_patients = set(TRAIN["patient_id"].dropna())
test_patients = set(TEST["patient_id"].dropna())
overlap = sorted(train_patients & test_patients)

rows = pd.concat([
    TRAIN[TRAIN["patient_id"].isin(overlap)].assign(split="train"),
    TEST[TEST["patient_id"].isin(overlap)].assign(split="test")
])

rows.to_csv(ROOT / "reports" / "leakage" / "patient_overlap.csv", index=False)

print(f"Overlapping patients: {len(overlap)}")
print(f"Images from overlapping patients: {len(rows)}")
print("\nOverlapping patient IDs:")
print(overlap)
