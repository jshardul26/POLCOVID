"""Reproducible POLCOVID training for image-only and multimodal experiments.

The untouched test split is never read by this program.  Selection, threshold
selection, and probability calibration use validation data only.
"""
from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from src.data_pipeline.dataset import POLCOVIDDataset, prepare_metadata
from src.data_pipeline.transforms import train_transform, validation_transform
from src.models.cnn_model import POLCOVIDCNN
from src.models.multimodal_model import POLCOVIDMultimodalModel


ROOT = Path(__file__).resolve().parents[2]
SPLITS = ROOT / "data" / "polcovid" / "splits"


class ImageDataset(Dataset):
    """Image-only view that shares the established image loading routine."""
    def __init__(self, frame: pd.DataFrame, transform):
        self.base = POLCOVIDDataset(frame, transform=transform, metadata_columns=[])
    def __len__(self): return len(self.base)
    def __getitem__(self, index):
        image, _, label = self.base[index]
        return image, label


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def choose_threshold(labels: np.ndarray, probabilities: np.ndarray) -> float:
    candidates = np.unique(np.clip(probabilities, 0.0, 1.0))
    scores = [f1_score(labels, probabilities >= value, zero_division=0) for value in candidates]
    return float(candidates[int(np.argmax(scores))])


def fit_temperature(logits: np.ndarray, labels: np.ndarray, device: torch.device) -> float:
    """Fit scalar temperature on validation logits only."""
    tensor_logits = torch.tensor(logits, dtype=torch.float32, device=device)
    tensor_labels = torch.tensor(labels, dtype=torch.long, device=device)
    log_temperature = torch.zeros(1, device=device, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.05, max_iter=50)
    criterion = nn.CrossEntropyLoss()
    def closure():
        optimizer.zero_grad(); loss = criterion(tensor_logits / log_temperature.exp().clamp(0.05, 20.0), tensor_labels)
        loss.backward(); return loss
    optimizer.step(closure)
    return float(log_temperature.detach().exp().clamp(0.05, 20.0).item())


def forward_batch(model, batch, device, multimodal):
    if multimodal:
        images, metadata, labels = batch
        return model(images.to(device, non_blocking=True), metadata.to(device, non_blocking=True)), labels.to(device, non_blocking=True)
    images, labels = batch
    return model(images.to(device, non_blocking=True)), labels.to(device, non_blocking=True)


def predict(model, loader, device, multimodal):
    model.eval(); labels_all = []; logits_all = []
    with torch.no_grad():
        for batch in loader:
            logits, labels = forward_batch(model, batch, device, multimodal)
            labels_all.extend(labels.cpu().numpy()); logits_all.append(logits.cpu().numpy())
    logits = np.concatenate(logits_all)
    return np.asarray(labels_all, dtype=np.int64), logits


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("cnn", "multimodal"), required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--run-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.epochs < 1 or args.patience < 1: raise ValueError("epochs and patience must be positive")
    set_seed(args.seed); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = args.run_dir or ROOT / "models" / "runs" / f"{args.model}_seed{args.seed}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    if run_dir.exists() and any(run_dir.iterdir()): raise FileExistsError(f"Run directory is non-empty: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    train_raw, val_raw = (pd.read_csv(SPLITS / name) for name in ("train.csv", "validation.csv"))
    multimodal = args.model == "multimodal"
    if multimodal:
        train_frame, val_frame, _, metadata_columns = prepare_metadata(train_raw, val_raw, val_raw.copy())
        train_set = POLCOVIDDataset(train_frame, train_transform, metadata_columns); val_set = POLCOVIDDataset(val_frame, validation_transform, metadata_columns)
        model = POLCOVIDMultimodalModel(len(metadata_columns)).to(device)
    else:
        train_set = ImageDataset(train_raw, train_transform); val_set = ImageDataset(val_raw, validation_transform); metadata_columns = []
        model = POLCOVIDCNN().to(device)
    kwargs = {"batch_size": args.batch_size, "num_workers": args.workers, "pin_memory": device.type == "cuda"}
    if args.workers: kwargs.update(persistent_workers=True, prefetch_factor=2)
    train_loader = DataLoader(train_set, shuffle=True, **kwargs); val_loader = DataLoader(val_set, shuffle=False, **kwargs)
    counts = train_raw.class_id.value_counts().sort_index(); weights = torch.tensor([len(train_raw) / (2 * counts.get(i, 1)) for i in range(2)], device=device, dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=weights); optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_auc = -np.inf; remaining = args.patience; history = []
    for epoch in range(1, args.epochs + 1):
        model.train(); loss_sum = 0.0; n = 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits, labels = forward_batch(model, batch, device, multimodal); loss = criterion(logits, labels)
            scaler.scale(loss).backward(); scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(optimizer); scaler.update()
            loss_sum += loss.item() * len(labels); n += len(labels)
        labels, logits = predict(model, val_loader, device, multimodal); probabilities = torch.softmax(torch.tensor(logits), 1).numpy()[:, 1]; auc = roc_auc_score(labels, probabilities)
        scheduler.step(auc); record = {"epoch": epoch, "train_loss": loss_sum / n, "val_auc": float(auc), "lr": optimizer.param_groups[0]["lr"]}; history.append(record)
        print(f"epoch {epoch}/{args.epochs} train_loss={record['train_loss']:.4f} val_auc={auc:.4f}")
        if auc > best_auc + 1e-6:
            best_auc = auc; remaining = args.patience
            torch.save({"model_state_dict": model.state_dict(), "model_type": args.model, "metadata_columns": metadata_columns, "seed": args.seed, "epoch": epoch, "val_auc": float(auc)}, run_dir / "best.pt")
        else:
            remaining -= 1
            if remaining == 0: print("early stopping"); break
    checkpoint = torch.load(run_dir / "best.pt", map_location=device, weights_only=False); model.load_state_dict(checkpoint["model_state_dict"])
    labels, logits = predict(model, val_loader, device, multimodal); raw_probabilities = torch.softmax(torch.tensor(logits), 1).numpy()[:, 1]
    temperature = fit_temperature(logits, labels, device); probabilities = torch.softmax(torch.tensor(logits / temperature), 1).numpy()[:, 1]; threshold = choose_threshold(labels, probabilities)
    checkpoint.update({"temperature": temperature, "threshold": threshold}); torch.save(checkpoint, run_dir / "best.pt")
    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
    pd.DataFrame({"patient_id": val_raw.patient_id, "label": labels, "raw_probability": raw_probabilities, "probability": probabilities}).to_csv(run_dir / "validation_predictions.csv", index=False)
    config = vars(args) | {"run_dir": str(run_dir), "device": str(device), "best_val_auc": float(best_auc), "temperature": temperature, "threshold": threshold, "metadata_feature_count": len(metadata_columns), "test_split_read": False}
    (run_dir / "run_config.json").write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")
    print(f"saved validated run to {run_dir}; threshold={threshold:.3f}, temperature={temperature:.3f}")


if __name__ == "__main__": main()
