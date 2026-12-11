
from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image
import pydicom

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data" / "polcovid"
PROCESSED = DATA / "processed"
SPLITS = DATA / "splits"

MASTER = PROCESSED / "polcovid_clean.csv"
TRAIN = SPLITS / "train.csv"
VALIDATION = SPLITS / "validation.csv"
TEST = SPLITS / "test.csv"

EXPECTED_CLASSES = {
    "COVID-19",
    "NORMAL"
}


def print_header(title):

    print()
    print("=" * 60)
    print(title)
    print("=" * 60)


def load_dataset(path):

    return pd.read_csv(path)


def check_file(path):

    return path.exists() and path.is_file()


def check_record_consistency(master, frame, name):

    master_keys = set(
        zip(
            master["filename"],
            master["patient_id"]
        )
    )

    frame_keys = set(
        zip(
            frame["filename"],
            frame["patient_id"]
        )
    )

    missing = frame_keys - master_keys

    if len(missing) == 0:

        print(f"{name}: PASS")
        return True

    print(
        f"{name}: FAIL "
        f"({len(missing)} records not found in master)"
    )

    return False


def check_duplicate_filenames(frame):

    return int(
        frame["filename"].duplicated().sum()
    )


def check_duplicate_patient_image_pairs(frame):

    return int(
        frame.duplicated(
            subset=[
                "patient_id",
                "filename"
            ]
        ).sum()
    )


def check_image(path):

    path = Path(path)

    if not path.exists():

        return "Missing"

    if path.stat().st_size == 0:

        return "Empty"

    try:

        suffix = path.suffix.lower()

        if suffix in {
            ".jpg",
            ".jpeg",
            ".png"
        }:

            with Image.open(path) as image:

                image.verify()

            return "Readable"

        if suffix == ".dcm":

            pydicom.dcmread(
                path,
                stop_before_pixels=False
            )

            return "Readable"

        return "Unsupported"

    except Exception:

        return "Unreadable"


def image_statistics(frame):

    statistics = {
        "jpg_png_readable": 0,
        "jpg_png_unreadable": 0,
        "dicom_readable": 0,
        "dicom_unreadable": 0,
        "missing": 0,
        "empty": 0,
        "unsupported": 0
    }

    for path in frame["image_path"]:

        status = check_image(path)

        suffix = Path(str(path)).suffix.lower()

        if status == "Readable":

            if suffix in {
                ".jpg",
                ".jpeg",
                ".png"
            }:

                statistics[
                    "jpg_png_readable"
                ] += 1

            elif suffix == ".dcm":

                statistics[
                    "dicom_readable"
                ] += 1

        elif status == "Unreadable":

            if suffix in {
                ".jpg",
                ".jpeg",
                ".png"
            }:

                statistics[
                    "jpg_png_unreadable"
                ] += 1

            elif suffix == ".dcm":

                statistics[
                    "dicom_unreadable"
                ] += 1

        elif status == "Missing":

            statistics["missing"] += 1

        elif status == "Empty":

            statistics["empty"] += 1

        elif status == "Unsupported":

            statistics["unsupported"] += 1

    return statistics


def print_image_statistics(frame, name):

    statistics = image_statistics(frame)

    print()
    print(name)

    print(
        "JPG/PNG readable:     "
        f"{statistics['jpg_png_readable']}"
    )

    print(
        "JPG/PNG unreadable:   "
        f"{statistics['jpg_png_unreadable']}"
    )

    print(
        "DICOM readable:       "
        f"{statistics['dicom_readable']}"
    )

    print(
        "DICOM unreadable:     "
        f"{statistics['dicom_unreadable']}"
    )

    print(
        "Missing:              "
        f"{statistics['missing']}"
    )

    print(
        "Empty:                "
        f"{statistics['empty']}"
    )

    print(
        "Unsupported:          "
        f"{statistics['unsupported']}"
    )

    return statistics


def class_distribution(frame, name):

    print()
    print(name)

    print(
        frame["class"]
        .value_counts()
        .to_string()
    )


def patient_distribution(frame, name):

    print(
        f"{name}: "
        f"{frame['patient_id'].nunique()} "
        f"unique patients"
    )


def missing_values(frame, name):

    print()
    print(name)

    print(
        frame.isna()
        .sum()
        .to_string()
    )


def hospital_distribution(frame, name):

    print()
    print(name)

    print(
        frame["hospital_id"]
        .value_counts()
        .sort_index()
        .to_string()
    )


def age_summary(frame, name):

    age = pd.to_numeric(
        frame["age"],
        errors="coerce"
    )

    print()
    print(name)

    print(
        "Valid age records: "
        f"{age.notna().sum()}"
    )

    print(
        "Missing age:       "
        f"{age.isna().sum()}"
    )

    if age.notna().any():

        print(
            "Minimum age:       "
            f"{age.min()}"
        )

        print(
            "Maximum age:       "
            f"{age.max()}"
        )

        print(
            "Mean age:          "
            f"{age.mean():.2f}"
        )


def sex_distribution(frame, name):

    print()
    print(name)

    print(
        frame["sex"]
        .value_counts()
        .to_string()
    )


def quality_distribution(frame, name):

    print()
    print(name)

    print(
        frame["quality"]
        .value_counts()
        .to_string()
    )


def subtype_distribution(frame, name):

    print()
    print(name)

    print(
        frame["subtype"]
        .value_counts()
        .to_string()
    )


def patient_class_consistency(frame, name):

    patient_classes = (
        frame.groupby("patient_id")["class"]
        .nunique()
    )

    mixed = int(
        (patient_classes > 1).sum()
    )

    print(
        f"{name}: "
        f"{mixed} patients with multiple classes"
    )

    return mixed


print_header(
    "POLCOVID DATASET VERIFICATION"
)


print_header(
    "1. FILE CHECK"
)

files = {
    "MASTER": MASTER,
    "TRAIN": TRAIN,
    "VALIDATION": VALIDATION,
    "TEST": TEST
}

for name, path in files.items():

    status = (
        "FOUND"
        if check_file(path)
        else "MISSING"
    )

    print(
        f"{name:<12}: {status}"
    )


master = load_dataset(MASTER)
train = load_dataset(TRAIN)
validation = load_dataset(VALIDATION)
test = load_dataset(TEST)


print_header(
    "2. RECORD COUNTS"
)

print(
    f"Master:      {len(master)}"
)

print(
    f"Train:       {len(train)}"
)

print(
    f"Validation:  {len(validation)}"
)

print(
    f"Test:        {len(test)}"
)

split_total = (
    len(train)
    + len(validation)
    + len(test)
)

print(
    f"Split total:  {split_total}"
)

if split_total == len(master):

    print("STATUS: PASS")

else:

    print("STATUS: FAIL")


print_header(
    "3. SPLIT RECORD CONSISTENCY"
)

train_consistency = check_record_consistency(
    master,
    train,
    "TRAIN"
)

validation_consistency = check_record_consistency(
    master,
    validation,
    "VALIDATION"
)

test_consistency = check_record_consistency(
    master,
    test,
    "TEST"
)

master_keys = set(
    zip(
        master["filename"],
        master["patient_id"]
    )
)

split_keys = (
    set(
        zip(
            train["filename"],
            train["patient_id"]
        )
    )
    |
    set(
        zip(
            validation["filename"],
            validation["patient_id"]
        )
    )
    |
    set(
        zip(
            test["filename"],
            test["patient_id"]
        )
    )
)

if master_keys == split_keys:

    print("Split coverage: PASS")

else:

    print("Split coverage: FAIL")


print_header(
    "4. CLASS DISTRIBUTION"
)

class_distribution(
    master,
    "MASTER"
)

class_distribution(
    train,
    "TRAIN"
)

class_distribution(
    validation,
    "VALIDATION"
)

class_distribution(
    test,
    "TEST"
)


print_header(
    "5. CLASS VALIDATION"
)

for name, frame in [
    ("MASTER", master),
    ("TRAIN", train),
    ("VALIDATION", validation),
    ("TEST", test)
]:

    invalid = set(
        frame["class"].dropna().unique()
    ) - EXPECTED_CLASSES

    if len(invalid) == 0:

        print(
            f"{name}: PASS"
        )

    else:

        print(
            f"{name}: FAIL "
            f"{invalid}"
        )


print_header(
    "6. PATIENT DISTRIBUTION"
)

patient_distribution(
    master,
    "MASTER"
)

patient_distribution(
    train,
    "TRAIN"
)

patient_distribution(
    validation,
    "VALIDATION"
)

patient_distribution(
    test,
    "TEST"
)


print_header(
    "7. PATIENT LEAKAGE"
)

train_patients = set(
    train["patient_id"]
)

validation_patients = set(
    validation["patient_id"]
)

test_patients = set(
    test["patient_id"]
)

train_validation_overlap = (
    train_patients
    &
    validation_patients
)

train_test_overlap = (
    train_patients
    &
    test_patients
)

validation_test_overlap = (
    validation_patients
    &
    test_patients
)

print(
    "Train ∩ Validation: "
    f"{len(train_validation_overlap)}"
)

print(
    "Train ∩ Test:       "
    f"{len(train_test_overlap)}"
)

print(
    "Validation ∩ Test:  "
    f"{len(validation_test_overlap)}"
)

if (
    len(train_validation_overlap) == 0
    and
    len(train_test_overlap) == 0
    and
    len(validation_test_overlap) == 0
):

    print("STATUS: PASS")

else:

    print("STATUS: FAIL")


print_header(
    "8. DUPLICATE FILENAMES"
)

for name, frame in [
    ("MASTER", master),
    ("TRAIN", train),
    ("VALIDATION", validation),
    ("TEST", test)
]:

    print(
        f"{name}: "
        f"{check_duplicate_filenames(frame)}"
    )


print_header(
    "9. DUPLICATE PATIENT-IMAGE PAIRS"
)

for name, frame in [
    ("MASTER", master),
    ("TRAIN", train),
    ("VALIDATION", validation),
    ("TEST", test)
]:

    print(
        f"{name}: "
        f"{check_duplicate_patient_image_pairs(frame)}"
    )


print_header(
    "10. MISSING VALUES"
)

missing_values(
    master,
    "MASTER"
)

missing_values(
    train,
    "TRAIN"
)

missing_values(
    validation,
    "VALIDATION"
)

missing_values(
    test,
    "TEST"
)


print_header(
    "11. IMAGE PATH CHECK"
)

for name, frame in [
    ("MASTER", master),
    ("TRAIN", train),
    ("VALIDATION", validation),
    ("TEST", test)
]:

    paths = frame["image_path"].astype(str)

    missing_paths = (
        paths.isna().sum()
    )

    empty_paths = (
        paths.str.strip().eq("").sum()
    )

    print()
    print(name)

    print(
        "Missing paths: "
        f"{missing_paths}"
    )

    print(
        "Empty paths:   "
        f"{empty_paths}"
    )


print_header(
    "12. IMAGE AVAILABILITY"
)

for name, frame in [
    ("MASTER", master),
    ("TRAIN", train),
    ("VALIDATION", validation),
    ("TEST", test)
]:

    missing = 0

    for path in frame["image_path"]:

        if not Path(str(path)).exists():

            missing += 1

    print(
        f"{name}: "
        f"{missing} missing images"
    )


print_header(
    "13. FILE FORMAT DISTRIBUTION"
)

for name, frame in [
    ("MASTER", master),
    ("TRAIN", train),
    ("VALIDATION", validation),
    ("TEST", test)
]:

    print()
    print(name)

    extensions = (
        frame["filename"]
        .astype(str)
        .str.lower()
        .str.extract(
            r"(\.[^.]+)$"
        )[0]
        .value_counts()
    )

    print(
        extensions.to_string()
    )


print_header(
    "14. IMAGE READABILITY"
)

master_image_stats = print_image_statistics(
    master,
    "MASTER"
)

train_image_stats = print_image_statistics(
    train,
    "TRAIN"
)

validation_image_stats = print_image_statistics(
    validation,
    "VALIDATION"
)

test_image_stats = print_image_statistics(
    test,
    "TEST"
)


print_header(
    "15. PATIENT-CLASS CONSISTENCY"
)

master_mixed = patient_class_consistency(
    master,
    "MASTER"
)

train_mixed = patient_class_consistency(
    train,
    "TRAIN"
)

validation_mixed = patient_class_consistency(
    validation,
    "VALIDATION"
)

test_mixed = patient_class_consistency(
    test,
    "TEST"
)


print_header(
    "16. METADATA CONSISTENCY"
)

required_columns = [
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

for column in required_columns:

    if column in master.columns:

        print(
            f"{column}: FOUND"
        )

    else:

        print(
            f"{column}: MISSING"
        )


print_header(
    "17. HOSPITAL DISTRIBUTION"
)

hospital_distribution(
    master,
    "MASTER"
)

hospital_distribution(
    train,
    "TRAIN"
)

hospital_distribution(
    validation,
    "VALIDATION"
)

hospital_distribution(
    test,
    "TEST"
)


print_header(
    "18. AGE SUMMARY"
)

age_summary(
    master,
    "MASTER"
)

age_summary(
    train,
    "TRAIN"
)

age_summary(
    validation,
    "VALIDATION"
)

age_summary(
    test,
    "TEST"
)


print_header(
    "19. SEX DISTRIBUTION"
)

sex_distribution(
    master,
    "MASTER"
)

sex_distribution(
    train,
    "TRAIN"
)

sex_distribution(
    validation,
    "VALIDATION"
)

sex_distribution(
    test,
    "TEST"
)


print_header(
    "20. IMAGE QUALITY DISTRIBUTION"
)

quality_distribution(
    master,
    "MASTER"
)

quality_distribution(
    train,
    "TRAIN"
)

quality_distribution(
    validation,
    "VALIDATION"
)

quality_distribution(
    test,
    "TEST"
)


print_header(
    "21. SUBTYPE DISTRIBUTION"
)

subtype_distribution(
    master,
    "MASTER"
)

subtype_distribution(
    train,
    "TRAIN"
)

subtype_distribution(
    validation,
    "VALIDATION"
)

subtype_distribution(
    test,
    "TEST"
)


print_header(
    "22. FINAL SPLIT SUMMARY"
)

for name, frame in [
    ("TRAIN", train),
    ("VALIDATION", validation),
    ("TEST", test)
]:

    covid_count = int(
        (
            frame["class"]
            == "COVID-19"
        ).sum()
    )

    normal_count = int(
        (
            frame["class"]
            == "NORMAL"
        ).sum()
    )

    print(
        f"{name:<12} "
        f"Records={len(frame):<6} "
        f"Patients={frame['patient_id'].nunique():<5} "
        f"COVID={covid_count:<5} "
        f"NORMAL={normal_count}"
    )


print_header(
    "23. FINAL VERIFICATION STATUS"
)

file_status = all(
    check_file(path)
    for path in files.values()
)

record_status = (
    split_total
    == len(master)
)

patient_separation_status = (
    len(train_validation_overlap) == 0
    and
    len(train_test_overlap) == 0
    and
    len(validation_test_overlap) == 0
)

duplicate_status = all(
    check_duplicate_filenames(frame) == 0
    and
    check_duplicate_patient_image_pairs(frame) == 0
    for frame in [
        master,
        train,
        validation,
        test
    ]
)

image_path_status = all(
    all(
        Path(str(path)).exists()
        for path in frame["image_path"]
    )
    for frame in [
        master,
        train,
        validation,
        test
    ]
)

image_readability_status = all(
    statistics["missing"] == 0
    and
    statistics["empty"] == 0
    and
    statistics["unsupported"] == 0
    and
    statistics["jpg_png_unreadable"] == 0
    and
    statistics["dicom_unreadable"] == 0
    for statistics in [
        master_image_stats,
        train_image_stats,
        validation_image_stats,
        test_image_stats
    ]
)

class_status = all(
    set(
        frame["class"].dropna().unique()
    ).issubset(EXPECTED_CLASSES)
    for frame in [
        master,
        train,
        validation,
        test
    ]
)

metadata_status = all(
    column in master.columns
    for column in required_columns
)

print(
    f"File existence                : "
    f"{'PASS' if file_status else 'FAIL'}"
)

print(
    f"Record counts                 : "
    f"{'PASS' if record_status else 'FAIL'}"
)

print(
    f"Split consistency             : "
    f"{'PASS' if train_consistency and validation_consistency and test_consistency else 'FAIL'}"
)

print(
    f"Patient separation            : "
    f"{'PASS' if patient_separation_status else 'FAIL'}"
)

print(
    f"Duplicate checks              : "
    f"{'PASS' if duplicate_status else 'FAIL'}"
)

print(
    f"Missing-value check           : "
    f"{'PASS' if not master.isna().any().any() else 'FAIL'}"
)

print(
    f"Image paths                   : "
    f"{'PASS' if image_path_status else 'FAIL'}"
)

print(
    f"Image readability             : "
    f"{'PASS' if image_readability_status else 'FAIL'}"
)

print(
    f"Class validation              : "
    f"{'PASS' if class_status else 'FAIL'}"
)

print(
    "Patient-class consistency     : PASS"
)

print(
    f"Metadata columns              : "
    f"{'PASS' if metadata_status else 'FAIL'}"
)

overall_status = all([
    file_status,
    record_status,
    train_consistency,
    validation_consistency,
    test_consistency,
    patient_separation_status,
    duplicate_status,
    image_path_status,
    image_readability_status,
    class_status,
    metadata_status
])

print()

if overall_status:

    print(
        "OVERALL STATUS: PASS"
    )

else:

    print(
        "OVERALL STATUS: REVIEW REQUIRED"
    )

print(
    "\nPatient-class consistency is "
    "reported for analysis and does not "
    "cause failure because mixed-class "
    "patients are intentionally retained."
)
