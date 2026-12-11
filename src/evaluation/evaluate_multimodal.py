from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from src.data_pipeline.dataset import create_dataloaders
from src.models.multimodal_model import POLCOVIDMultimodalModel


ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = ROOT / "data" / "polcovid" / "splits" / "train.csv"
VALIDATION_PATH = ROOT / "data" / "polcovid" / "splits" / "validation.csv"
TEST_PATH = ROOT / "data" / "polcovid" / "splits" / "test.csv"

CHECKPOINT_PATH = (
    ROOT / "models" / "checkpoints" / "best_multimodal_model.pt"
)

REPORT_DIR = ROOT / "reports" / "evaluation"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def evaluate():

    print("=" * 60)
    print("POLCOVID MULTIMODAL TEST EVALUATION")
    print("=" * 60)

    print(f"Device: {DEVICE}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")

    _, _, test_loader, metadata_dim = create_dataloaders(
        TRAIN_PATH,
        VALIDATION_PATH,
        TEST_PATH,
        batch_size=32
    )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE
    )

    model = POLCOVIDMultimodalModel(
        metadata_dim=metadata_dim,
        num_classes=2
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    all_labels = []
    all_predictions = []
    all_probabilities = []

    with torch.no_grad():

        for images, metadata, labels in test_loader:

            images = images.to(DEVICE)
            metadata = metadata.to(DEVICE)

            outputs = model(
                images,
                metadata
            )

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            predictions = outputs.argmax(
                dim=1
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_probabilities.extend(
                probabilities[:, 1].cpu().numpy()
            )

    labels = np.array(all_labels)
    predictions = np.array(all_predictions)
    probabilities = np.array(all_probabilities)

    accuracy = accuracy_score(
        labels,
        predictions
    )

    precision = precision_score(
        labels,
        predictions,
        pos_label=1,
        zero_division=0
    )

    sensitivity = recall_score(
        labels,
        predictions,
        pos_label=1,
        zero_division=0
    )

    f1 = f1_score(
        labels,
        predictions,
        pos_label=1,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        labels,
        probabilities
    )

    matrix = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = matrix.ravel()

    specificity = tn / (tn + fp)

    print()
    print("=" * 60)
    print("FINAL TEST RESULTS")
    print("=" * 60)

    print(f"Test records:       {len(labels)}")
    print(f"Accuracy:            {accuracy:.4f}")
    print(f"Precision:           {precision:.4f}")
    print(f"Recall/Sensitivity:  {sensitivity:.4f}")
    print(f"Specificity:         {specificity:.4f}")
    print(f"F1 Score:            {f1:.4f}")
    print(f"ROC-AUC:             {roc_auc:.4f}")

    print()
    print("CONFUSION MATRIX")
    print("-" * 30)
    print("                 Predicted")
    print("                 NORMAL  COVID-19")
    print(f"Actual NORMAL    {tn:6d}  {fp:8d}")
    print(f"Actual COVID-19  {fn:6d}  {tp:8d}")

    results = pd.DataFrame({
        "metric": [
            "accuracy",
            "precision",
            "recall_sensitivity",
            "specificity",
            "f1_score",
            "roc_auc"
        ],
        "value": [
            accuracy,
            precision,
            sensitivity,
            specificity,
            f1,
            roc_auc
        ]
    })

    results.to_csv(
        REPORT_DIR / "multimodal_test_metrics.csv",
        index=False
    )

    confusion_results = pd.DataFrame(
        matrix,
        index=["NORMAL", "COVID-19"],
        columns=["NORMAL", "COVID-19"]
    )

    confusion_results.to_csv(
        REPORT_DIR / "multimodal_confusion_matrix.csv"
    )

    predictions_df = pd.DataFrame({
        "true_label": labels,
        "predicted_label": predictions,
        "covid_probability": probabilities
    })

    predictions_df.to_csv(
        REPORT_DIR / "multimodal_test_predictions.csv",
        index=False
    )

    print()
    print("=" * 60)
    print("EVALUATION COMPLETE")
    print("=" * 60)
    print(f"Metrics: {REPORT_DIR / 'multimodal_test_metrics.csv'}")
    print(f"Confusion matrix: {REPORT_DIR / 'multimodal_confusion_matrix.csv'}")
    print(f"Predictions: {REPORT_DIR / 'multimodal_test_predictions.csv'}")


if __name__ == "__main__":
    evaluate()