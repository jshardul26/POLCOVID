from pathlib import Path

import pandas as pd

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data" / "polcovid"

PROCESSED = DATA / "processed"

SPLITS = DATA / "splits"

REPORTS = ROOT / "reports" / "eda"

FIGURES = ROOT / "reports" / "figures"

REPORTS.mkdir(parents=True, exist_ok=True)

FIGURES.mkdir(parents=True, exist_ok=True)

master = pd.read_csv(PROCESSED / "polcovid_clean.csv")

train = pd.read_csv(SPLITS / "train.csv")

validation = pd.read_csv(SPLITS / "validation.csv")

test = pd.read_csv(SPLITS / "test.csv")

frames = {

    "master": master,

    "train": train,

    "validation": validation,

    "test": test

}

summary = pd.DataFrame({

    "dataset": list(frames.keys()),

    "records": [len(df) for df in frames.values()],

    "patients": [df["patient_id"].nunique() for df in frames.values()],

    "covid": [(df["class"] == "COVID-19").sum() for df in frames.values()],

    "normal": [(df["class"] == "NORMAL").sum() for df in frames.values()]

})

summary.to_csv(REPORTS / "dataset_summary.csv", index=False)

class_distribution = (

    master.groupby(["split", "class"])

    .size()

    .reset_index(name="records")

)

class_distribution.to_csv(

    REPORTS / "class_distribution.csv",

    index=False

)

hospital_distribution = (

    master.groupby(["split", "hospital_id"])

    .size()

    .reset_index(name="records")

)

hospital_distribution.to_csv(

    REPORTS / "hospital_distribution.csv",

    index=False

)

sex_distribution = (

    master.groupby(["split", "sex"])

    .size()

    .reset_index(name="records")

)

sex_distribution.to_csv(

    REPORTS / "sex_distribution.csv",

    index=False

)

subtype_distribution = (

    master.groupby(["split", "subtype"])

    .size()

    .reset_index(name="records")

)

subtype_distribution.to_csv(

    REPORTS / "subtype_distribution.csv",

    index=False

)

age_summary = (

    master.groupby("split")["age"]

    .agg(["count", "min", "max", "mean", "median", "std"])

    .reset_index()

)

age_summary.to_csv(

    REPORTS / "age_summary.csv",

    index=False

)

patient_images = (

    master.groupby(["patient_id", "class"])

    .size()

    .reset_index(name="image_count")

)

patient_images.to_csv(

    REPORTS / "patient_image_counts.csv",

    index=False

)

patient_class_counts = (

    master.groupby("patient_id")["class"]

    .nunique()

)

mixed_patients = patient_class_counts[

    patient_class_counts > 1

].index

mixed_patient_records = master[

    master["patient_id"].isin(mixed_patients)

].copy()

mixed_patient_records.to_csv(

    REPORTS / "mixed_class_patients.csv",

    index=False

)

metadata_missingness = master[

    [

        "patient_id",

        "hospital_id",

        "sex",

        "age",

        "smoke",

        "smoke_packyears",

        "class",

        "quality",

        "subtype"

    ]

].isna().sum().reset_index()

metadata_missingness.columns = ["column", "missing_values"]

metadata_missingness.to_csv(

    REPORTS / "metadata_missingness.csv",

    index=False

)

extensions = (

    master["filename"]

    .astype(str)

    .str.lower()

    .str.extract(r"(\.[^.]+)$")[0]

    .fillna("unknown")

    .value_counts()

    .reset_index()

)

extensions.columns = ["extension", "records"]

extensions.to_csv(

    REPORTS / "image_formats.csv",

    index=False

)

plt.figure()

master["class"].value_counts().plot(kind="bar")

plt.title("COVID-19 vs NORMAL")

plt.xlabel("Class")

plt.ylabel("Records")

plt.tight_layout()

plt.savefig(FIGURES / "class_distribution.png")

plt.close()

plt.figure()

master["age"].plot(kind="hist", bins=20)

plt.title("Age Distribution")

plt.xlabel("Age")

plt.ylabel("Records")

plt.tight_layout()

plt.savefig(FIGURES / "age_distribution.png")

plt.close()

plt.figure()

master.groupby(["split", "class"]).size().unstack().plot(kind="bar")

plt.title("Class Distribution Across Splits")

plt.xlabel("Split")

plt.ylabel("Records")

plt.tight_layout()

plt.savefig(FIGURES / "split_class_distribution.png")

plt.close()

plt.figure()

master["hospital_id"].value_counts().sort_index().plot(kind="bar")

plt.title("Hospital Distribution")

plt.xlabel("Hospital ID")

plt.ylabel("Records")

plt.tight_layout()

plt.savefig(FIGURES / "hospital_distribution.png")

plt.close()

plt.figure()

master["sex"].value_counts().plot(kind="bar")

plt.title("Sex Distribution")

plt.xlabel("Sex")

plt.ylabel("Records")

plt.tight_layout()

plt.savefig(FIGURES / "sex_distribution.png")

plt.close()

plt.figure()

master["subtype"].value_counts().plot(kind="bar")

plt.title("Subtype Distribution")

plt.xlabel("Subtype")

plt.ylabel("Records")

plt.tight_layout()

plt.savefig(FIGURES / "subtype_distribution.png")

plt.close()

print("\nPOLCOVID EDA COMPLETE")

print(f"Records analyzed: {len(master)}")

print(f"Unique patients: {master['patient_id'].nunique()}")

print(f"Mixed-class patients: {len(mixed_patients)}")

print(f"Reports: {REPORTS}")

print(f"Figures: {FIGURES}")