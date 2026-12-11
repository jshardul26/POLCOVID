"""Reusable CNN loader and deep embedding / probability extractor."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.data_pipeline.image_preprocessing import load_dicom, normalize_image, resize_image
from src.data_pipeline.transforms import test_transform
from src.models.cnn_model import POLCOVIDCNN


class CNNInferenceDataset(Dataset):
    """Dataset for deterministic CNN inference reusing the project's image preprocessing."""

    def __init__(self, image_paths: list[str], labels: Optional[np.ndarray] = None) -> None:
        self.image_paths = image_paths
        self.labels = labels

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int):
        image_path = str(self.image_paths[index])
        if image_path.lower().endswith(".dcm"):
            image_arr = load_dicom(image_path)
            image_arr = normalize_image(image_arr)
            image_arr = resize_image(image_arr)
            image = Image.fromarray((image_arr * 255).astype("uint8"))
        else:
            image = Image.open(image_path).convert("L")

        image = image.convert("L")
        tensor = test_transform(image)
        label = int(self.labels[index]) if self.labels is not None else -1
        return tensor, label


def load_pretrained_cnn(
    checkpoint_path: Path,
    device: torch.device,
    logger: Optional[logging.Logger] = None,
) -> POLCOVIDCNN:
    """Load the existing trained POLCOVIDCNN checkpoint in eval mode."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"CNN checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = POLCOVIDCNN(num_classes=2).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    if logger is not None:
        logger.info(
            "Loaded CNN checkpoint %s (epoch=%s, val_loss=%.4f, val_acc=%.4f)",
            checkpoint_path.name,
            checkpoint.get("epoch", "?"),
            float(checkpoint.get("validation_loss", float("nan"))),
            float(checkpoint.get("validation_accuracy", float("nan"))),
        )
    return model


def extract_cnn_features(
    model: POLCOVIDCNN,
    image_paths: list[str],
    device: torch.device,
    batch_size: int = 32,
    num_workers: int = 4,
    use_amp: bool = True,
    labels: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Run CNN inference and extract penultimate 512-dim embeddings, logits, and probabilities."""
    dataset = CNNInferenceDataset(image_paths=image_paths, labels=labels)
    loader_kwargs = {
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2

    loader = DataLoader(dataset, **loader_kwargs)

    embeddings_list = []
    logits_list = []

    def _hook(_module, inputs, _output):
        embeddings_list.append(inputs[0].detach().cpu().numpy())

    hook_handle = model.backbone.fc.register_forward_hook(_hook)

    amp_enabled = use_amp and device.type == "cuda"
    t0 = time.perf_counter()
    try:
        with torch.no_grad():
            for images, _ in loader:
                images = images.to(device, non_blocking=True)
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=amp_enabled):
                    logits = model(images)
                logits_list.append(logits.float().cpu().numpy())
    finally:
        hook_handle.remove()

    elapsed_sec = time.perf_counter() - t0
    logits_arr = np.concatenate(logits_list, axis=0).astype(np.float32)
    embeddings_arr = np.concatenate(embeddings_list, axis=0).astype(np.float32)

    exp_logits = np.exp(logits_arr - np.max(logits_arr, axis=1, keepdims=True))
    probs_2d = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
    covid_prob = np.clip(probs_2d[:, 1], 1e-6, 1.0 - 1e-6).astype(np.float32)
    logit_margin = (logits_arr[:, 1] - logits_arr[:, 0]).astype(np.float32)

    return {
        "embeddings": embeddings_arr,
        "logits": logits_arr,
        "probabilities": covid_prob,
        "logit_margin": logit_margin,
        "inference_time_sec": np.array([elapsed_sec], dtype=np.float64),
    }


def load_or_extract_split_cnn_features(
    split_name: str,
    df: pd.DataFrame,
    checkpoint_path: Path,
    cache_dir: Path,
    device: torch.device,
    batch_size: int = 32,
    num_workers: int = 4,
    use_amp: bool = True,
    force_recompute: bool = False,
    logger: Optional[logging.Logger] = None,
) -> Dict[str, np.ndarray]:
    """Load cached CNN features if verified against split length/paths, else extract and cache."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{split_name}_cnn_features.npz"
    image_paths = df["image_path"].astype(str).tolist()
    labels = df["class_id"].to_numpy(dtype=np.int64)

    if cache_path.exists() and not force_recompute:
        data = np.load(cache_path, allow_pickle=False)
        if len(data["probabilities"]) == len(image_paths):
            if logger is not None:
                logger.info(
                    "Loaded cached CNN features for '%s' (%d samples) from %s",
                    split_name,
                    len(image_paths),
                    cache_path,
                )
            return {k: data[k] for k in data.files}

    model = load_pretrained_cnn(checkpoint_path, device, logger=logger)
    if logger is not None:
        logger.info("Extracting CNN features for '%s' (%d images)...", split_name, len(image_paths))

    features = extract_cnn_features(
        model=model,
        image_paths=image_paths,
        device=device,
        batch_size=batch_size,
        num_workers=num_workers,
        use_amp=use_amp,
        labels=labels,
    )
    np.savez_compressed(cache_path, **features)
    if logger is not None:
        logger.info(
            "Cached CNN features for '%s' to %s (%.2fs)",
            split_name,
            cache_path,
            float(features["inference_time_sec"][0]),
        )
    return features
