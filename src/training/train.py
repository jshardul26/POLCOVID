from pathlib import Path

import random
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from src.data_pipeline.dataset import create_dataloaders
from src.models.multimodal_model import POLCOVIDMultimodalModel


ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = ROOT / "data" / "polcovid" / "splits" / "train.csv"
VALIDATION_PATH = ROOT / "data" / "polcovid" / "splits" / "validation.csv"
TEST_PATH = ROOT / "data" / "polcovid" / "splits" / "test.csv"

CHECKPOINT_DIR = ROOT / "models" / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 4

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

USE_AMP = DEVICE.type == "cuda"


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def calculate_class_weights(train_path):

    dataframe = np.genfromtxt(
        train_path,
        delimiter=",",
        names=True,
        dtype=None,
        encoding="utf-8"
    )

    class_ids = dataframe["class_id"]

    class_counts = np.bincount(class_ids)

    total = len(class_ids)
    number_of_classes = len(class_counts)

    weights = total / (
        number_of_classes * class_counts
    )

    return torch.tensor(
        weights,
        dtype=torch.float32,
        device=DEVICE
    )


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scaler
):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    progress = tqdm(
        loader,
        desc="Training",
        leave=False
    )

    for images, metadata, labels in progress:

        images = images.to(
            DEVICE,
            non_blocking=True
        )

        metadata = metadata.to(
            DEVICE,
            non_blocking=True
        )

        labels = labels.to(
            DEVICE,
            non_blocking=True
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        with torch.amp.autocast(
            device_type="cuda",
            enabled=USE_AMP
        ):

            outputs = model(
                images,
                metadata
            )

            loss = criterion(
                outputs,
                labels
            )

        scaler.scale(loss).backward()

        scaler.step(optimizer)
        scaler.update()

        running_loss += (
            loss.item() * labels.size(0)
        )

        predictions = outputs.argmax(dim=1)

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

        progress.set_postfix(
            loss=f"{loss.item():.4f}",
            acc=f"{correct / total:.4f}"
        )

    epoch_loss = running_loss / total
    epoch_accuracy = correct / total

    return epoch_loss, epoch_accuracy


def validate(
    model,
    loader,
    criterion
):

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    progress = tqdm(
        loader,
        desc="Validation",
        leave=False
    )

    with torch.no_grad():

        for images, metadata, labels in progress:

            images = images.to(
                DEVICE,
                non_blocking=True
            )

            metadata = metadata.to(
                DEVICE,
                non_blocking=True
            )

            labels = labels.to(
                DEVICE,
                non_blocking=True
            )

            with torch.amp.autocast(
                device_type="cuda",
                enabled=USE_AMP
            ):

                outputs = model(
                    images,
                    metadata
                )

                loss = criterion(
                    outputs,
                    labels
                )

            running_loss += (
                loss.item() * labels.size(0)
            )

            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

            progress.set_postfix(
                loss=f"{loss.item():.4f}",
                acc=f"{correct / total:.4f}"
            )

    epoch_loss = running_loss / total
    epoch_accuracy = correct / total

    return epoch_loss, epoch_accuracy


def main():

    set_seed(SEED)

    print("=" * 60)
    print("POLCOVID LEAKAGE-FREE MULTIMODAL CNN TRAINING")
    print("=" * 60)

    print(f"Device: {DEVICE}")
    print("Input: Chest X-ray images + leakage-free metadata")
    print("Excluded: hospital_id, subtype, class, class_id")
    print(f"AMP: {USE_AMP}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"DataLoader workers: {NUM_WORKERS}")

    train_loader, validation_loader, test_loader, metadata_dim = (
        create_dataloaders(
            TRAIN_PATH,
            VALIDATION_PATH,
            TEST_PATH,
            batch_size=BATCH_SIZE,
            num_workers=NUM_WORKERS
        )
    )

    print(f"Metadata features: {metadata_dim}")
    print(f"Training batches: {len(train_loader)}")
    print(f"Validation batches: {len(validation_loader)}")
    print(f"Test batches: {len(test_loader)}")

    model = POLCOVIDMultimodalModel(
        metadata_dim=metadata_dim,
        num_classes=2
    ).to(DEVICE)

    if DEVICE.type == "cuda":
        model = model.to(
            memory_format=torch.channels_last
        )

    class_weights = calculate_class_weights(
        TRAIN_PATH
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=USE_AMP
    )

    best_validation_loss = float("inf")

    for epoch in range(1, EPOCHS + 1):

        print()
        print(f"Epoch {epoch:02d}/{EPOCHS}")

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler
        )

        validation_loss, validation_accuracy = validate(
            model,
            validation_loader,
            criterion
        )

        scheduler.step(validation_loss)

        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy:.4f} | "
            f"Val Loss: {validation_loss:.4f} | "
            f"Val Acc: {validation_accuracy:.4f} | "
            f"LR: {optimizer.param_groups[0]['lr']:.6f}"
        )

        if validation_loss < best_validation_loss:

            best_validation_loss = validation_loss

            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "metadata_dim": metadata_dim,
                "validation_loss": validation_loss,
                "validation_accuracy": validation_accuracy,
                "seed": SEED
            }

            torch.save(
                checkpoint,
                CHECKPOINT_DIR / "best_multimodal_model.pt"
            )

            print("  Best leakage-free multimodal checkpoint saved.")

    print("=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)

    print(
        f"Best validation loss: "
        f"{best_validation_loss:.4f}"
    )

    print(
        f"Checkpoint: "
        f"{CHECKPOINT_DIR / 'best_multimodal_model.pt'}"
    )


if __name__ == "__main__":
    main()