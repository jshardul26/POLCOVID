"""Shared evaluation metrics and visualization helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute binary classification metrics and confusion-matrix counts."""
    y_true = np.asarray(y_true, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    predictions = (probabilities >= threshold).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall_sensitivity": float(recall_score(y_true, predictions, zero_division=0)),
        "specificity": specificity,
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def plot_roc_comparison(
    y_true: np.ndarray,
    model_probabilities: Dict[str, np.ndarray],
    output_path: Path,
) -> None:
    """Save ROC curve comparison plot for all evaluated models."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9, 7))
    for name, probs in model_probabilities.items():
        fpr, tpr, _ = roc_curve(y_true, probs)
        auc_val = roc_auc_score(y_true, probs)
        lw = 2.6 if "Hybrid" in name or "CNN" in name else 1.4
        ls = "-" if "Hybrid" in name else ("--" if "CNN" in name or "Multimodal" in name else ":")
        plt.plot(fpr, tpr, linewidth=lw, linestyle=ls, label=f"{name} (AUC = {auc_val:.4f})")

    plt.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1.0, label="Chance")
    plt.xlabel("False Positive Rate (1 - Specificity)")
    plt.ylabel("True Positive Rate (Sensitivity)")
    plt.title("POLCOVID Test Set ROC Curves — Baselines, CNN, and Hybrid Fusion")
    plt.legend(loc="lower right", fontsize=8.5)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_confusion_matrices(
    y_true: np.ndarray,
    model_predictions: Dict[str, np.ndarray],
    output_path: Path,
) -> None:
    """Save a grid of confusion matrices across evaluated models."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    names = list(model_predictions.keys())
    n_models = len(names)
    ncols = 3
    nrows = int(np.ceil(n_models / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.8 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, name in enumerate(names):
        ax = axes_flat[idx]
        cm = confusion_matrix(y_true, model_predictions[name], labels=[0, 1])
        ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.set_title(name, fontsize=10)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["NORMAL", "COVID-19"], fontsize=8)
        ax.set_yticklabels(["NORMAL", "COVID-19"], fontsize=8)
        ax.set_xlabel("Predicted", fontsize=8)
        ax.set_ylabel("Actual", fontsize=8)

        thresh = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]}",
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=11,
                    fontweight="bold",
                )

    for idx in range(n_models, len(axes_flat)):
        axes_flat[idx].axis("off")

    plt.suptitle("Confusion Matrices on Untouched POLCOVID Test Set", fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
