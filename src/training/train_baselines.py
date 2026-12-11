from pathlib import Path

import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = ROOT / "data" / "polcovid" / "splits" / "train.csv"
VALIDATION_PATH = ROOT / "data" / "polcovid" / "splits" / "validation.csv"
TEST_PATH = ROOT / "data" / "polcovid" / "splits" / "test.csv"

REPORT_DIR = ROOT / "reports" / "evaluation"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


CATEGORICAL_COLUMNS = [
    "sex",
    "smoke"
]

NUMERICAL_COLUMNS = [
    "age",
    "smoke_packyears"
]

MISSING_COLUMNS = [
    "age_missing",
    "sex_missing",
    "smoke_missing",
    "smoke_packyears_missing"
]


def prepare_metadata(
    train_df,
    validation_df,
    test_df
):

    train_df = train_df.copy()
    validation_df = validation_df.copy()
    test_df = test_df.copy()

    for df in [
        train_df,
        validation_df,
        test_df
    ]:

        for column in CATEGORICAL_COLUMNS:

            df[column] = (
                df[column]
                .fillna("Unknown")
                .astype(str)
            )

        for column in NUMERICAL_COLUMNS:

            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

        for column in MISSING_COLUMNS:

            if column not in df.columns:
                df[column] = 0

    for column in NUMERICAL_COLUMNS:

        mean = train_df[column].mean()
        std = train_df[column].std()

        if pd.isna(mean):
            mean = 0.0

        if pd.isna(std) or std == 0:
            std = 1.0

        for df in [
            train_df,
            validation_df,
            test_df
        ]:

            df[column] = df[column].fillna(mean)

            df[column] = (
                df[column] - mean
            ) / std

    metadata_columns = []

    for column in CATEGORICAL_COLUMNS:

        categories = sorted(
            train_df[column]
            .astype(str)
            .unique()
        )

        for category in categories:

            encoded_column = (
                f"{column}_{category}"
            )

            train_df[encoded_column] = (
                train_df[column] == category
            ).astype("float32")

            validation_df[encoded_column] = (
                validation_df[column] == category
            ).astype("float32")

            test_df[encoded_column] = (
                test_df[column] == category
            ).astype("float32")

            metadata_columns.append(
                encoded_column
            )

    metadata_columns.extend(
        NUMERICAL_COLUMNS
    )

    metadata_columns.extend(
        MISSING_COLUMNS
    )

    return (
        train_df,
        validation_df,
        test_df,
        metadata_columns
    )


def load_data():

    train_df = pd.read_csv(
        TRAIN_PATH
    )

    validation_df = pd.read_csv(
        VALIDATION_PATH
    )

    test_df = pd.read_csv(
        TEST_PATH
    )

    (
        train_df,
        validation_df,
        test_df,
        metadata_columns
    ) = prepare_metadata(
        train_df,
        validation_df,
        test_df
    )

    X_train = train_df[
        metadata_columns
    ].values

    X_validation = validation_df[
        metadata_columns
    ].values

    X_test = test_df[
        metadata_columns
    ].values

    y_train = train_df[
        "class_id"
    ].values

    y_validation = validation_df[
        "class_id"
    ].values

    y_test = test_df[
        "class_id"
    ].values

    return (
        X_train,
        X_validation,
        X_test,
        y_train,
        y_validation,
        y_test,
        metadata_columns
    )


def evaluate_model(
    name,
    model,
    X_test,
    y_test
):

    predictions = model.predict(
        X_test
    )

    probabilities = (
        model.predict_proba(X_test)[:, 1]
    )

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test,
        probabilities
    )

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions
    ).ravel()

    specificity = (
        tn / (tn + fp)
    )

    print()
    print("=" * 60)
    print(name)
    print("=" * 60)

    print(
        f"Accuracy:            {accuracy:.4f}"
    )

    print(
        f"Precision:           {precision:.4f}"
    )

    print(
        f"Recall/Sensitivity:  {recall:.4f}"
    )

    print(
        f"Specificity:         {specificity:.4f}"
    )

    print(
        f"F1 Score:            {f1:.4f}"
    )

    print(
        f"ROC-AUC:             {roc_auc:.4f}"
    )

    print()
    print("CONFUSION MATRIX")
    print("------------------------------")
    print("                 Predicted")
    print("                 NORMAL  COVID-19")

    print(
        f"Actual NORMAL       "
        f"{tn:3d}       {fp:3d}"
    )

    print(
        f"Actual COVID-19     "
        f"{fn:3d}       {tp:3d}"
    )

    return {
        "model": name,
        "accuracy": accuracy,
        "precision": precision,
        "recall_sensitivity": recall,
        "specificity": specificity,
        "f1": f1,
        "roc_auc": roc_auc,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp
    }


def main():

    print("=" * 60)
    print(
        "POLCOVID LEAKAGE-FREE BASELINE TRAINING"
    )
    print("=" * 60)

    (
        X_train,
        X_validation,
        X_test,
        y_train,
        y_validation,
        y_test,
        metadata_columns
    ) = load_data()

    print(
        f"Training samples:   "
        f"{len(X_train)}"
    )

    print(
        f"Validation samples: "
        f"{len(X_validation)}"
    )

    print(
        f"Test samples:       "
        f"{len(X_test)}"
    )

    print(
        f"Metadata features:  "
        f"{len(metadata_columns)}"
    )

    print()
    print(
        "Leakage-prone features excluded:"
    )
    print(
        "subtype, hospital_id, class, class_id"
    )

    models = {

        "Logistic Regression":
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=42
            ),

        "Random Forest":
            RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1
            ),

        "XGBoost":
            XGBClassifier(
                n_estimators=300,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                objective="binary:logistic",
                eval_metric="logloss",
                random_state=42,
                n_jobs=-1
            )
    }

    results = []

    for name, model in models.items():

        print()
        print(
            f"Training {name}..."
        )

        model.fit(
            X_train,
            y_train
        )

        results.append(
            evaluate_model(
                name,
                model,
                X_test,
                y_test
            )
        )

    results_df = pd.DataFrame(
        results
    )

    results_df.to_csv(
        REPORT_DIR /
        "baseline_model_results.csv",
        index=False
    )

    print()
    print("=" * 60)
    print(
        "LEAKAGE-FREE BASELINE TRAINING COMPLETE"
    )
    print("=" * 60)

    print(
        results_df.to_string(
            index=False
        )
    )

    print()

    print(
        f"Results saved to: "
        f"{REPORT_DIR / 'baseline_model_results.csv'}"
    )


if __name__ == "__main__":
    main()
