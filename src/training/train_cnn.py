import argparse
from pathlib import Path

import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from PIL import Image

from src.data_pipeline.image_preprocessing import (
    load_dicom,
    normalize_image,
    resize_image
)
from src.data_pipeline.transforms import (
    train_transform,
    validation_transform,
    test_transform
)
from src.models.cnn_model import POLCOVIDCNN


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


class POLCOVIDCNNDataset(Dataset):

    def __init__(self, dataframe, transform=None):

        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):

        return len(self.dataframe)

    def __getitem__(self, index):

        row = self.dataframe.iloc[index]

        image_path = str(row["image_path"])

        if image_path.lower().endswith(".dcm"):

            image = load_dicom(image_path)
            image = normalize_image(image)
            image = resize_image(image)

            image = Image.fromarray(
                (image * 255).astype("uint8")
            )

        else:

            image = Image.open(
                image_path
            ).convert("L")

        image = image.convert("L")

        if self.transform:

            image = self.transform(image)

        label = int(row["class_id"])

        return image, label


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def create_dataloaders(
    train_path=TRAIN_PATH,
    validation_path=VALIDATION_PATH,
    test_path=TEST_PATH,
):

    train_df = pd.read_csv(train_path)
    validation_df = pd.read_csv(validation_path)
    test_df = pd.read_csv(test_path)

    train_dataset = POLCOVIDCNNDataset(
        train_df,
        transform=train_transform
    )

    validation_dataset = POLCOVIDCNNDataset(
        validation_df,
        transform=validation_transform
    )

    test_dataset = POLCOVIDCNNDataset(
        test_df,
        transform=test_transform
    )

    loader_kwargs = {
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "pin_memory": DEVICE.type == "cuda"
    }

    if NUM_WORKERS > 0:

        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        **loader_kwargs
    )

    validation_loader = DataLoader(
        validation_dataset,
        shuffle=False,
        **loader_kwargs
    )

    test_loader = DataLoader(
        test_dataset,
        shuffle=False,
        **loader_kwargs
    )

    return (
        train_loader,
        validation_loader,
        test_loader
    )


def calculate_class_weights(train_path=TRAIN_PATH):

    dataframe = pd.read_csv(train_path)

    class_counts = np.bincount(
        dataframe["class_id"].astype(int)
    )

    total = len(dataframe)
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
    scaler,
    epoch
):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    progress = tqdm(
        loader,
        desc=f"Epoch {epoch:02d}/{EPOCHS} Training"
    )

    for images, labels in progress:

        images = images.to(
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

        if USE_AMP:

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16
            ):

                outputs = model(images)

                loss = criterion(
                    outputs,
                    labels
                )

            scaler.scale(loss).backward()

            scaler.step(optimizer)

            scaler.update()

        else:

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            loss.backward()

            optimizer.step()

        running_loss += (
            loss.item() * labels.size(0)
        )

        predictions = outputs.argmax(
            dim=1
        )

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
    criterion,
    epoch
):

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    progress = tqdm(
        loader,
        desc=f"Epoch {epoch:02d}/{EPOCHS} Validation"
    )

    with torch.no_grad():

        for images, labels in progress:

            images = images.to(
                DEVICE,
                non_blocking=True
            )

            labels = labels.to(
                DEVICE,
                non_blocking=True
            )

            if USE_AMP:

                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16
                ):

                    outputs = model(images)

                    loss = criterion(
                        outputs,
                        labels
                    )

            else:

                outputs = model(images)

                loss = criterion(
                    outputs,
                    labels
                )

            running_loss += (
                loss.item() * labels.size(0)
            )

            predictions = outputs.argmax(
                dim=1
            )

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

    parser = argparse.ArgumentParser(description="Train POLCOVID Image-only ResNet-18 CNN")
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=ROOT / "data" / "polcovid" / "splits",
        help="Directory containing train.csv, validation.csv, test.csv",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=CHECKPOINT_DIR / "best_cnn_model.pt",
        help="Output path for best CNN checkpoint",
    )
    args = parser.parse_args()

    train_path = args.splits_dir / "train.csv"
    validation_path = args.splits_dir / "validation.csv"
    test_path = args.splits_dir / "test.csv"
    checkpoint_path = args.checkpoint_path
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    set_seed(SEED)

    print("=" * 60)
    print("POLCOVID IMAGE-ONLY CNN TRAINING")
    print("=" * 60)

    print(f"Device: {DEVICE}")
    print(f"Splits dir: {args.splits_dir}")
    print(f"Checkpoint path: {checkpoint_path}")
    print("Input: Chest X-ray images only")
    print("Metadata: NONE")
    print("Leakage-prone features: NONE")
    print(f"AMP: {USE_AMP}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"DataLoader workers: {NUM_WORKERS}")

    (
        train_loader,
        validation_loader,
        test_loader
    ) = create_dataloaders(train_path, validation_path, test_path)

    print(f"Training batches: {len(train_loader)}")
    print(f"Validation batches: {len(validation_loader)}")
    print(f"Test batches: {len(test_loader)}")

    model = POLCOVIDCNN(
        num_classes=2
    ).to(DEVICE)

    class_weights = calculate_class_weights(train_path)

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

    for epoch in range(
        1,
        EPOCHS + 1
    ):

        print()
        print(
            f"Epoch {epoch:02d}/{EPOCHS}"
        )

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            epoch
        )

        validation_loss, validation_accuracy = validate(
            model,
            validation_loader,
            criterion,
            epoch
        )

        scheduler.step(
            validation_loss
        )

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
                "validation_loss": validation_loss,
                "validation_accuracy": validation_accuracy,
                "seed": SEED
            }

            torch.save(
                checkpoint,
                checkpoint_path
            )

            print(
                "  Best CNN checkpoint saved."
            )

    print()
    print("=" * 60)
    print("CNN TRAINING COMPLETE")
    print("=" * 60)

    print(
        f"Best validation loss: "
        f"{best_validation_loss:.4f}"
    )

    print(
        f"Checkpoint: "
        f"{checkpoint_path}"
    )


if __name__ == "__main__":
    main()