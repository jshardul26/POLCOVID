"""Evaluate one validated POLCOVID experiment exactly once on the held-out test split."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from src.data_pipeline.dataset import POLCOVIDDataset, prepare_metadata
from src.data_pipeline.transforms import test_transform
from src.evaluation.metrics import compute_classification_metrics
from src.models.cnn_model import POLCOVIDCNN
from src.models.multimodal_model import POLCOVIDMultimodalModel
from src.training.train_experiment import ImageDataset, predict

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ROOT / "data" / "polcovid" / "splits"


def bootstrap_auc(labels, probabilities, iterations, seed):
    rng = np.random.default_rng(seed); labels = np.asarray(labels); probabilities = np.asarray(probabilities)
    indices = np.arange(len(labels)); samples = []
    for _ in range(iterations):
        draw = rng.choice(indices, len(indices), replace=True)
        if len(np.unique(labels[draw])) == 2: samples.append(roc_auc_score(labels[draw], probabilities[draw]))
    return [float(value) for value in np.percentile(samples, [2.5, 97.5])]


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--run-dir", required=True, type=Path); parser.add_argument("--bootstrap", type=int, default=2000); parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args(); checkpoint = torch.load(args.run_dir / "best.pt", map_location="cpu", weights_only=False)
    model_type = checkpoint["model_type"]; device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_raw, val_raw, test_raw = (pd.read_csv(SPLITS / name) for name in ("train.csv", "validation.csv", "test.csv"))
    if model_type == "multimodal":
        _, _, test_frame, columns = prepare_metadata(train_raw, val_raw, test_raw); dataset = POLCOVIDDataset(test_frame, test_transform, columns); model = POLCOVIDMultimodalModel(len(columns))
    else:
        dataset = ImageDataset(test_raw, test_transform); model = POLCOVIDCNN()
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda")
    model.load_state_dict(checkpoint["model_state_dict"]); model.to(device)
    labels, logits = predict(model, loader, device, model_type == "multimodal"); probability = torch.softmax(torch.tensor(logits / checkpoint["temperature"]), 1).numpy()[:, 1]
    patient = pd.DataFrame({"patient_id": test_raw.patient_id, "label": labels, "probability": probability}).groupby("patient_id", as_index=False).agg(label=("label", "first"), probability=("probability", "mean"))
    metrics = compute_classification_metrics(patient.label.values, patient.probability.values, checkpoint["threshold"])
    metrics["auc_95_ci"] = bootstrap_auc(patient.label, patient.probability, args.bootstrap, checkpoint["seed"]); metrics["n_patients"] = int(len(patient)); metrics["n_images"] = int(len(test_raw)); metrics["threshold"] = checkpoint["threshold"]
    output = args.run_dir / "test_evaluation"; output.mkdir(exist_ok=True); patient.assign(predicted_label=(patient.probability >= checkpoint["threshold"]).astype(int)).to_csv(output / "patient_predictions.csv", index=False)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2)); print(f"Saved held-out test report: {output}")


if __name__ == "__main__": main()
