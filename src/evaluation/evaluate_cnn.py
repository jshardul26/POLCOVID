from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from src.data_pipeline.image_preprocessing import (
    load_dicom,
    normalize_image,
    resize_image
)
from src.data_pipeline.transforms import test_transform
from src.models.cnn_model import POLCOVIDCNN


ROOT = Path(__file__).resolve().parents[2]

TEST_PATH = (
    ROOT
    / "data"
    / "polcovid"
    / "splits"
    / "test.csv"
)

CHECKPOINT_PATH = (
    ROOT
    / "models"
    / "checkpoints"
    / "best_cnn_model.pt"
)

OUTPUT_DIR = (
    ROOT
    / "reports"
    / "evaluation"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

BATCH_SIZE = 32
NUM_WORKERS = 4

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


class POLCOVIDTestDataset(Dataset):

    def __init__(
        self,
        dataframe,
        transform=None
    ):

        self.dataframe = dataframe.reset_index(
            drop=True
        )

        self.transform = transform

    def __len__(self):

        return len(self.dataframe)

    def __getitem__(self, index):

        row = self.dataframe.iloc[index]

        image_path = str(
            row["image_path"]
        )

        if image_path.lower().endswith(".dcm"):

            image = load_dicom(
                image_path
            )

            image = normalize_image(
                image
            )

            image = resize_image(
                image
            )

            image = Image.fromarray(
                (image * 255).astype(
                    "uint8"
                )
            )

        else:

            image = Image.open(
                image_path
            ).convert("L")

        image = image.convert("L")

        if self.transform:

            image = self.transform(
                image
            )

        label = int(
            row["class_id"]
        )

        return image, label


def create_test_loader():

    test_df = pd.read_csv(
        TEST_PATH
    )

    dataset = POLCOVIDTestDataset(
        test_df,
        transform=test_transform
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=DEVICE.type == "cuda",
        persistent_workers=NUM_WORKERS > 0
    )

    return loader


def calculate_metrics(
    labels,
    predictions,
    probabilities
):

    accuracy = accuracy_score(
        labels,
        predictions
    )

    precision = precision_score(
        labels,
        predictions,
        zero_division=0
    )

    sensitivity = recall_score(
        labels,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        labels,
        predictions,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        labels,
        probabilities
    )

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1]
    ).ravel()

    specificity = tn / (
        tn + fp
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall_sensitivity": sensitivity,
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
    print("POLCOVID IMAGE-ONLY CNN TEST EVALUATION")
    print("=" * 60)

    print(
        f"Device: {DEVICE}"
    )

    print(
        f"Checkpoint: {CHECKPOINT_PATH}"
    )

    test_loader = create_test_loader()

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE
    )

    model = POLCOVIDCNN(
        num_classes=2
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    all_labels = []
    all_predictions = []
    all_probabilities = []

    print()
    print("=" * 60)
    print("EVALUATING UNTOUCHED TEST SET")
    print("=" * 60)

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(
                DEVICE,
                non_blocking=True
            )

            outputs = model(
                images
            )

            probabilities = torch.softmax(
                outputs,
                dim=1
            )[:, 1]

            predictions = outputs.argmax(
                dim=1
            )

            all_labels.extend(
                labels.numpy()
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_probabilities.extend(
                probabilities.cpu().numpy()
            )

    labels = np.array(
        all_labels
    )

    predictions = np.array(
        all_predictions
    )

    probabilities = np.array(
        all_probabilities
    )

    metrics = calculate_metrics(
        labels,
        predictions,
        probabilities
    )

    matrix = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1]
    )

    print()
    print("=" * 60)
    print("FINAL CNN TEST RESULTS")
    print("=" * 60)

    print(
        f"Test records:       {len(labels)}"
    )

    print(
        f"Accuracy:            "
        f"{metrics['accuracy']:.4f}"
    )

    print(
        f"Precision:           "
        f"{metrics['precision']:.4f}"
    )

    print(
        f"Recall/Sensitivity:  "
        f"{metrics['recall_sensitivity']:.4f}"
    )

    print(
        f"Specificity:         "
        f"{metrics['specificity']:.4f}"
    )

    print(
        f"F1 Score:            "
        f"{metrics['f1']:.4f}"
    )

    print(
        f"ROC-AUC:             "
        f"{metrics['roc_auc']:.4f}"
    )

    print()
    print("CONFUSION MATRIX")
    print("-" * 30)

    print(
        "                 Predicted"
    )

    print(
        "                 NORMAL  COVID-19"
    )

    print(
        f"Actual NORMAL       "
        f"{matrix[0, 0]:4d}      "
        f"{matrix[0, 1]:4d}"
    )

    print(
        f"Actual COVID-19    "
        f"{matrix[1, 0]:4d}      "
        f"{matrix[1, 1]:4d}"
    )

    metrics_dataframe = pd.DataFrame(
        [metrics]
    )

    metrics_dataframe.insert(
        0,
        "model",
        "Image-only CNN"
    )

    metrics_path = (
        OUTPUT_DIR
        / "cnn_test_metrics.csv"
    )

    metrics_dataframe.to_csv(
        metrics_path,
        index=False
    )

    confusion_dataframe = pd.DataFrame(
        matrix,
        index=[
            "Actual NORMAL",
            "Actual COVID-19"
        ],
        columns=[
            "Predicted NORMAL",
            "Predicted COVID-19"
        ]
    )

    confusion_path = (
        OUTPUT_DIR
        / "cnn_confusion_matrix.csv"
    )

    confusion_dataframe.to_csv(
        confusion_path
    )

    predictions_dataframe = pd.DataFrame({
        "actual_label": labels,
        "predicted_label": predictions,
        "covid_probability": probabilities
    })

    predictions_path = (
        OUTPUT_DIR
        / "cnn_test_predictions.csv"
    )

    predictions_dataframe.to_csv(
        predictions_path,
        index=False
    )

    print()
    print("=" * 60)
    print("CNN EVALUATION COMPLETE")
    print("=" * 60)

    print(
        f"Metrics: {metrics_path}"
    )

    print(
        f"Confusion matrix: "
        f"{confusion_path}"
    )

    print(
        f"Predictions: "
        f"{predictions_path}"
    )


if __name__ == "__main__":
    main()