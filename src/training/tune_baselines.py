from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None


ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = ROOT / "data" / "polcovid" / "splits" / "train.csv"
VALIDATION_PATH = ROOT / "data" / "polcovid" / "splits" / "validation.csv"
TEST_PATH = ROOT / "data" / "polcovid" / "splits" / "test.csv"

REPORT_DIR = ROOT / "reports" / "evaluation"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

EXCLUDED_COLUMNS = [
    "subtype",
    "hospital_id",
    "class",
    "class_id",
    "filename",
    "image_path",
    "patient_id",
    "unique_patient_id",
    "patient_profile",
    "quality",
    "split",
    "set",
    "hospital",
    "hospital_eng",
    "origin",
    "subtype_missing",
    "hospital_missing",
]


def prepare_data(train_df, validation_df, test_df):

    feature_columns = [
        column
        for column in train_df.columns
        if column not in EXCLUDED_COLUMNS
    ]

    train_df = train_df.copy()
    validation_df = validation_df.copy()
    test_df = test_df.copy()

    categorical_columns = [
        column
        for column in feature_columns
        if train_df[column].dtype == "object"
    ]

    numerical_columns = [
        column
        for column in feature_columns
        if column not in categorical_columns
    ]

    for column in categorical_columns:

        train_df[column] = (
            train_df[column]
            .fillna("Unknown")
            .astype(str)
        )

        validation_df[column] = (
            validation_df[column]
            .fillna("Unknown")
            .astype(str)
        )

        test_df[column] = (
            test_df[column]
            .fillna("Unknown")
            .astype(str)
        )

        categories = sorted(
            train_df[column].unique()
        )

        train_df[column] = pd.Categorical(
            train_df[column],
            categories=categories
        ).codes

        validation_df[column] = pd.Categorical(
            validation_df[column],
            categories=categories
        ).codes

        test_df[column] = pd.Categorical(
            test_df[column],
            categories=categories
        ).codes

    for column in numerical_columns:

        train_df[column] = pd.to_numeric(
            train_df[column],
            errors="coerce"
        )

        validation_df[column] = pd.to_numeric(
            validation_df[column],
            errors="coerce"
        )

        test_df[column] = pd.to_numeric(
            test_df[column],
            errors="coerce"
        )

        median = train_df[column].median()

        if pd.isna(median):
            median = 0.0

        train_df[column] = train_df[column].fillna(median)
        validation_df[column] = validation_df[column].fillna(median)
        test_df[column] = test_df[column].fillna(median)

    X_train = train_df[feature_columns].astype(float)
    X_validation = validation_df[feature_columns].astype(float)
    X_test = test_df[feature_columns].astype(float)

    y_train = train_df["class_id"].astype(int)
    y_validation = validation_df["class_id"].astype(int)
    y_test = test_df["class_id"].astype(int)

    return (
        X_train,
        X_validation,
        X_test,
        y_train,
        y_validation,
        y_test,
        feature_columns
    )


def get_metrics(y_true, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    return {
        "accuracy": accuracy_score(
            y_true,
            predictions
        ),
        "precision": precision_score(
            y_true,
            predictions,
            zero_division=0
        ),
        "recall_sensitivity": recall_score(
            y_true,
            predictions,
            zero_division=0
        ),
        "specificity": specificity,
        "f1": f1_score(
            y_true,
            predictions,
            zero_division=0
        ),
        "roc_auc": roc_auc_score(
            y_true,
            probabilities
        ),
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp
    }


def find_best_threshold(y_true, probabilities):

    best_threshold = 0.5
    best_score = -np.inf

    thresholds = np.arange(
        0.10,
        0.91,
        0.01
    )

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        score = f1_score(
            y_true,
            predictions,
            zero_division=0
        )

        if score > best_score:
            best_score = score
            best_threshold = threshold

    return best_threshold, best_score


def tune_logistic_regression(
    X_train,
    y_train,
    X_validation,
    y_validation
):

    best_model = None
    best_score = -np.inf
    best_config = None

    C_values = [
        0.001,
        0.003,
        0.01,
        0.03,
        0.1,
        0.3,
        1.0,
        3.0,
        10.0,
        30.0,
        100.0
    ]

    class_weights = [
        None,
        "balanced"
    ]

    solvers = [
        "lbfgs",
        "liblinear"
    ]

    for C in C_values:

        for class_weight in class_weights:

            for solver in solvers:

                if solver == "lbfgs" and class_weight == "balanced":
                    pass

                model = Pipeline(
                    [
                        (
                            "scaler",
                            StandardScaler()
                        ),
                        (
                            "classifier",
                            LogisticRegression(
                                C=C,
                                class_weight=class_weight,
                                solver=solver,
                                max_iter=5000,
                                random_state=42
                            )
                        )
                    ]
                )

                model.fit(
                    X_train,
                    y_train
                )

                probabilities = model.predict_proba(
                    X_validation
                )[:, 1]

                score = roc_auc_score(
                    y_validation,
                    probabilities
                )

                if score > best_score:

                    best_score = score
                    best_model = model

                    best_config = {
                        "C": C,
                        "class_weight": class_weight,
                        "solver": solver
                    }

    return (
        best_model,
        best_config,
        best_score
    )


def tune_random_forest(
    X_train,
    y_train,
    X_validation,
    y_validation
):

    best_model = None
    best_score = -np.inf
    best_config = None

    n_estimators_values = [
        100
    ]

    max_depth_values = [
        4,
        6,
        8,
        None
    ]

    min_samples_split_values = [
       
        10
    ]

    min_samples_leaf_values = [
        
        4
    ]

    max_features_values = [
        "sqrt",
        "log2",
        0.5,
        None
    ]

    class_weight_values = [
        None,
        "balanced",
        "balanced_subsample"
    ]

    for n_estimators in n_estimators_values:

        for max_depth in max_depth_values:

            for min_samples_split in min_samples_split_values:

                for min_samples_leaf in min_samples_leaf_values:

                    for max_features in max_features_values:

                        for class_weight in class_weight_values:

                            model = RandomForestClassifier(
                                n_estimators=n_estimators,
                                max_depth=max_depth,
                                min_samples_split=min_samples_split,
                                min_samples_leaf=min_samples_leaf,
                                max_features=max_features,
                                class_weight=class_weight,
                                random_state=42,
                                n_jobs=-1
                            )

                            model.fit(
                                X_train,
                                y_train
                            )

                            probabilities = model.predict_proba(
                                X_validation
                            )[:, 1]

                            score = roc_auc_score(
                                y_validation,
                                probabilities
                            )

                            if score > best_score:

                                best_score = score
                                best_model = model

                                best_config = {
                                    "n_estimators": n_estimators,
                                    "max_depth": max_depth,
                                    "min_samples_split": min_samples_split,
                                    "min_samples_leaf": min_samples_leaf,
                                    "max_features": max_features,
                                    "class_weight": class_weight
                                }

    return (
        best_model,
        best_config,
        best_score
    )


def tune_xgboost(
    X_train,
    y_train,
    X_validation,
    y_validation
):

    if XGBClassifier is None:
        return None, None, None

    best_model = None
    best_score = -np.inf
    best_config = None

    n_estimators_values = [
        100
    ]

    max_depth_values = [
        2,
        3,
        4
    ]

    learning_rate_values = [
        0.01,
        0.02,
        0.03,
        0.05,
        0.08,
        0.1
    ]

    subsample_values = [
        0.7,
        0.8,
        0.9,
        1.0
    ]

    colsample_values = [
        0.7,
        0.8,
        0.9,
        1.0
    ]

    min_child_weight_values = [
        1,
        3,
        5
    ]

    gamma_values = [
        0,
        0.1,
        0.3
    ]

    for n_estimators in n_estimators_values:

        for max_depth in max_depth_values:

            for learning_rate in learning_rate_values:

                for subsample in subsample_values:

                    for colsample_bytree in colsample_values:

                        for min_child_weight in min_child_weight_values:

                            for gamma in gamma_values:

                                model = XGBClassifier(
                                    n_estimators=n_estimators,
                                    max_depth=max_depth,
                                    learning_rate=learning_rate,
                                    subsample=subsample,
                                    colsample_bytree=colsample_bytree,
                                    min_child_weight=min_child_weight,
                                    gamma=gamma,
                                    objective="binary:logistic",
                                    eval_metric="logloss",
                                    random_state=42,
                                    n_jobs=-1
                                )

                                model.fit(
                                    X_train,
                                    y_train
                                )

                                probabilities = model.predict_proba(
                                    X_validation
                                )[:, 1]

                                score = roc_auc_score(
                                    y_validation,
                                    probabilities
                                )

                                if score > best_score:

                                    best_score = score
                                    best_model = model

                                    best_config = {
                                        "n_estimators": n_estimators,
                                        "max_depth": max_depth,
                                        "learning_rate": learning_rate,
                                        "subsample": subsample,
                                        "colsample_bytree": colsample_bytree,
                                        "min_child_weight": min_child_weight,
                                        "gamma": gamma
                                    }

    return (
        best_model,
        best_config,
        best_score
    )


def evaluate_final_model(
    model,
    X_validation,
    y_validation,
    X_test,
    y_test
):

    validation_probabilities = model.predict_proba(
        X_validation
    )[:, 1]

    test_probabilities = model.predict_proba(
        X_test
    )[:, 1]

    threshold, validation_f1 = find_best_threshold(
        y_validation,
        validation_probabilities
    )

    metrics = get_metrics(
        y_test,
        test_probabilities,
        threshold
    )

    metrics["selected_threshold"] = threshold
    metrics["validation_f1"] = validation_f1

    return metrics


def main():

    print("=" * 60)
    print("POLCOVID EXTENDED BASELINE HYPERPARAMETER TUNING")
    print("=" * 60)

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
        X_train,
        X_validation,
        X_test,
        y_train,
        y_validation,
        y_test,
        feature_columns
    ) = prepare_data(
        train_df,
        validation_df,
        test_df
    )

    print(
        f"Training samples:   {len(X_train)}"
    )

    print(
        f"Validation samples: {len(X_validation)}"
    )

    print(
        f"Test samples:       {len(X_test)}"
    )

    print(
        f"Metadata features:  {len(feature_columns)}"
    )

    print()
    print(
        "Test set remains untouched during tuning."
    )
    print()

    results = []

    print(
        "Tuning Logistic Regression..."
    )

    (
        logistic_model,
        logistic_config,
        logistic_validation_auc
    ) = tune_logistic_regression(
        X_train,
        y_train,
        X_validation,
        y_validation
    )

    logistic_metrics = evaluate_final_model(
        logistic_model,
        X_validation,
        y_validation,
        X_test,
        y_test
    )

    logistic_metrics["model"] = (
        "Tuned Logistic Regression"
    )

    logistic_metrics["validation_roc_auc"] = (
        logistic_validation_auc
    )

    logistic_metrics["configuration"] = str(
        logistic_config
    )

    results.append(
        logistic_metrics
    )

    print(
        f"Best validation ROC-AUC: "
        f"{logistic_validation_auc:.4f}"
    )

    print(
        f"Selected threshold: "
        f"{logistic_metrics['selected_threshold']:.2f}"
    )

    print(
        f"Test ROC-AUC: "
        f"{logistic_metrics['roc_auc']:.4f}"
    )

    print()
    print(
        "Tuning Random Forest..."
    )

    (
        random_forest_model,
        random_forest_config,
        random_forest_validation_auc
    ) = tune_random_forest(
        X_train,
        y_train,
        X_validation,
        y_validation
    )

    random_forest_metrics = evaluate_final_model(
        random_forest_model,
        X_validation,
        y_validation,
        X_test,
        y_test
    )

    random_forest_metrics["model"] = (
        "Tuned Random Forest"
    )

    random_forest_metrics["validation_roc_auc"] = (
        random_forest_validation_auc
    )

    random_forest_metrics["configuration"] = str(
        random_forest_config
    )

    results.append(
        random_forest_metrics
    )

    print(
        f"Best validation ROC-AUC: "
        f"{random_forest_validation_auc:.4f}"
    )

    print(
        f"Selected threshold: "
        f"{random_forest_metrics['selected_threshold']:.2f}"
    )

    print(
        f"Test ROC-AUC: "
        f"{random_forest_metrics['roc_auc']:.4f}"
    )

    print()
    print(
        "Tuning XGBoost..."
    )

    (
        xgboost_model,
        xgboost_config,
        xgboost_validation_auc
    ) = tune_xgboost(
        X_train,
        y_train,
        X_validation,
        y_validation
    )

    if xgboost_model is not None:

        xgboost_metrics = evaluate_final_model(
            xgboost_model,
            X_validation,
            y_validation,
            X_test,
            y_test
        )

        xgboost_metrics["model"] = (
            "Tuned XGBoost"
        )

        xgboost_metrics["validation_roc_auc"] = (
            xgboost_validation_auc
        )

        xgboost_metrics["configuration"] = str(
            xgboost_config
        )

        results.append(
            xgboost_metrics
        )

        print(
            f"Best validation ROC-AUC: "
            f"{xgboost_validation_auc:.4f}"
        )

        print(
            f"Selected threshold: "
            f"{xgboost_metrics['selected_threshold']:.2f}"
        )

        print(
            f"Test ROC-AUC: "
            f"{xgboost_metrics['roc_auc']:.4f}"
        )

    results_df = pd.DataFrame(
        results
    )

    columns = [
        "model",
        "validation_roc_auc",
        "validation_f1",
        "selected_threshold",
        "accuracy",
        "precision",
        "recall_sensitivity",
        "specificity",
        "f1",
        "roc_auc",
        "true_negative",
        "false_positive",
        "false_negative",
        "true_positive",
        "configuration"
    ]

    results_df = results_df[
        columns
    ]

    output_path = (
        REPORT_DIR /
        "tuned_baseline_model_results.csv"
    )

    results_df.to_csv(
        output_path,
        index=False
    )

    print()
    print("=" * 60)
    print("EXTENDED BASELINE TUNING COMPLETE")
    print("=" * 60)
    print()

    print(
        results_df[
            [
                "model",
                "validation_roc_auc",
                "selected_threshold",
                "accuracy",
                "precision",
                "recall_sensitivity",
                "specificity",
                "f1",
                "roc_auc"
            ]
        ].to_string(
            index=False
        )
    )

    print()
    print(
        f"Results saved to: {output_path}"
    )


if __name__ == "__main__":
    main()