"""Traditional ML baseline model definitions, training, checkpointing, and loading."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier


BASELINE_DISPLAY_NAMES = {
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
    "adaboost": "AdaBoost",
    "xgboost": "XGBoost",
    "mlp": "Metadata MLP",
}


def build_baseline_models(
    baselines_cfg: Dict[str, Any],
    seed: int = 42,
    y_train: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Construct the traditional ML baseline models from configuration."""
    models_cfg = baselines_cfg.get("models", {})

    pos_weight = 1.0
    if y_train is not None:
        pos = int((y_train == 1).sum())
        neg = int((y_train == 0).sum())
        if pos > 0:
            pos_weight = neg / pos

    lr_cfg = models_cfg.get("logistic_regression", {})
    dt_cfg = models_cfg.get("decision_tree", {})
    rf_cfg = models_cfg.get("random_forest", {})
    gb_cfg = models_cfg.get("gradient_boosting", {})
    ada_cfg = models_cfg.get("adaboost", {})
    xgb_cfg = models_cfg.get("xgboost", {})
    mlp_cfg = models_cfg.get("mlp", {})

    return {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=float(lr_cfg.get("C", 1.0)),
                        max_iter=int(lr_cfg.get("max_iter", 2000)),
                        class_weight=lr_cfg.get("class_weight", "balanced"),
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "decision_tree": DecisionTreeClassifier(
            max_depth=dt_cfg.get("max_depth", 5),
            min_samples_leaf=int(dt_cfg.get("min_samples_leaf", 15)),
            class_weight=dt_cfg.get("class_weight", "balanced"),
            random_state=seed,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=int(rf_cfg.get("n_estimators", 300)),
            max_depth=rf_cfg.get("max_depth", 8),
            min_samples_leaf=int(rf_cfg.get("min_samples_leaf", 5)),
            class_weight=rf_cfg.get("class_weight", "balanced"),
            random_state=seed,
            n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=int(gb_cfg.get("n_estimators", 150)),
            learning_rate=float(gb_cfg.get("learning_rate", 0.05)),
            max_depth=int(gb_cfg.get("max_depth", 3)),
            subsample=float(gb_cfg.get("subsample", 0.8)),
            random_state=seed,
        ),
        "adaboost": AdaBoostClassifier(
            n_estimators=int(ada_cfg.get("n_estimators", 150)),
            learning_rate=float(ada_cfg.get("learning_rate", 0.1)),
            algorithm="SAMME",
            random_state=seed,
        ),
        "xgboost": XGBClassifier(
            n_estimators=int(xgb_cfg.get("n_estimators", 200)),
            max_depth=int(xgb_cfg.get("max_depth", 3)),
            learning_rate=float(xgb_cfg.get("learning_rate", 0.05)),
            subsample=float(xgb_cfg.get("subsample", 0.8)),
            colsample_bytree=float(xgb_cfg.get("colsample_bytree", 0.8)),
            min_child_weight=int(xgb_cfg.get("min_child_weight", 3)),
            scale_pos_weight=pos_weight,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=seed,
            n_jobs=-1,
        ),
        "mlp": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=tuple(mlp_cfg.get("hidden_layer_sizes", [64, 32])),
                        alpha=float(mlp_cfg.get("alpha", 0.01)),
                        max_iter=int(mlp_cfg.get("max_iter", 500)),
                        early_stopping=bool(mlp_cfg.get("early_stopping", True)),
                        random_state=seed,
                    ),
                ),
            ]
        ),
    }


def generate_patient_oof_predictions(
    model: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    patient_ids: np.ndarray,
    n_splits: int = 5,
) -> np.ndarray:
    """Generate leakage-free patient-grouped out-of-fold predictions on the training split."""
    cv = StratifiedGroupKFold(n_splits=n_splits)
    oof_probs = np.zeros(len(y_train), dtype=np.float32)

    for train_idx, val_idx in cv.split(X_train, y_train, groups=patient_ids):
        fold_model = clone(model)
        fold_model.fit(X_train[train_idx], y_train[train_idx])
        oof_probs[val_idx] = fold_model.predict_proba(X_train[val_idx])[:, 1].astype(np.float32)

    return oof_probs


def train_and_save_baselines(
    X_train: np.ndarray,
    y_train: np.ndarray,
    patient_ids_train: np.ndarray,
    baselines_cfg: Dict[str, Any],
    checkpoint_dir: Path,
    preprocessing_state: Dict[str, Any],
    seed: int = 42,
    logger: logging.Logger | None = None,
) -> Tuple[Dict[str, Any], Dict[str, float], Dict[str, np.ndarray]]:
    """Train all traditional ML baselines, save checkpoints, and compute train OOF probs."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    models = build_baseline_models(baselines_cfg, seed=seed, y_train=y_train)
    cv_folds = int(baselines_cfg.get("cv_folds", 5))

    trained_models: Dict[str, Any] = {}
    train_times: Dict[str, float] = {}
    oof_train_probs: Dict[str, np.ndarray] = {}

    for key, estimator in models.items():
        if logger is not None:
            logger.info("Training baseline model: %s", BASELINE_DISPLAY_NAMES[key])

        oof_probs = generate_patient_oof_predictions(
            estimator,
            X_train,
            y_train,
            patient_ids_train,
            n_splits=cv_folds,
        )
        oof_train_probs[key] = oof_probs

        t0 = time.perf_counter()
        estimator.fit(X_train, y_train)
        elapsed = time.perf_counter() - t0

        trained_models[key] = estimator
        train_times[key] = elapsed

        ckpt_path = checkpoint_dir / f"{key}.joblib"
        joblib.dump(
            {
                "model_key": key,
                "display_name": BASELINE_DISPLAY_NAMES[key],
                "model": estimator,
                "train_time_sec": elapsed,
                "feature_names": preprocessing_state["feature_names"],
                "seed": seed,
            },
            ckpt_path,
        )
        if logger is not None:
            logger.info(
                "  Saved %s to %s (train_time=%.3fs)",
                BASELINE_DISPLAY_NAMES[key],
                ckpt_path,
                elapsed,
            )

    manifest_path = checkpoint_dir / "baselines_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "models": list(trained_models.keys()),
                "display_names": BASELINE_DISPLAY_NAMES,
                "train_times_sec": train_times,
                "feature_names": preprocessing_state["feature_names"],
                "preprocessing_state": preprocessing_state,
                "seed": seed,
            },
            handle,
            indent=2,
        )

    return trained_models, train_times, oof_train_probs


def load_baseline_models(checkpoint_dir: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Load saved baseline checkpoints and manifest."""
    manifest_path = checkpoint_dir / "baselines_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Baseline manifest not found: {manifest_path}")

    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)

    models: Dict[str, Any] = {}
    for key in manifest["models"]:
        ckpt_path = checkpoint_dir / f"{key}.joblib"
        payload = joblib.load(ckpt_path)
        models[key] = payload["model"]

    return models, manifest


def predict_baseline_probabilities(
    models: Dict[str, Any],
    X: np.ndarray,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    """Run inference for every baseline model and record per-model inference time."""
    probs: Dict[str, np.ndarray] = {}
    infer_times: Dict[str, float] = {}
    for key, model in models.items():
        t0 = time.perf_counter()
        p = np.clip(model.predict_proba(X)[:, 1], 1e-6, 1.0 - 1e-6).astype(np.float32)
        infer_times[key] = time.perf_counter() - t0
        probs[key] = p
    return probs, infer_times
