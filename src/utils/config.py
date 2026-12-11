"""Configuration, reproducibility, logging, and hardware utilities."""

from __future__ import annotations

import logging
import os
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure root logger with concise timestamps."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger("polcovid_hybrid")


def load_config(config_path: Path | str | None = None) -> Dict[str, Any]:
    """Load YAML configuration file."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_path(path_str: str | Path) -> Path:
    """Resolve a path relative to PROJECT_ROOT if not already absolute."""
    path = Path(path_str)
    return path if path.is_absolute() else PROJECT_ROOT / path


def set_seed(seed: int = 42) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(preferred: str = "auto", logger: logging.Logger | None = None) -> torch.device:
    """Select execution device and log available GPU VRAM when CUDA is present."""
    if preferred == "cpu":
        device = torch.device("cpu")
    elif preferred == "cuda":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if logger is not None:
        if device.type == "cuda":
            props = torch.cuda.get_device_properties(device)
            free_bytes, total_bytes = torch.cuda.mem_get_info(device)
            logger.info(
                "Using GPU: %s | Total VRAM: %.2f GB | Free VRAM: %.2f GB",
                props.name,
                total_bytes / (1024**3),
                free_bytes / (1024**3),
            )
        else:
            logger.info("Using CPU execution")
    return device
