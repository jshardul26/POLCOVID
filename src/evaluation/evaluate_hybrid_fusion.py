"""Evaluate all ML baselines, CNN, Multimodal NN, and all 4 Hybrid Fusion models on untouched test split."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch  # import torch before scipy/sklearn on Windows
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from torch.utils.data import DataLoader

from src.data_pipeline.dataset import POLCOVIDDataset, prepare_metadata
from src.data_pipeline.tabular_data import load_tabular_splits
from src.data_pipeline.transforms import test_transform
from src.evaluation.metrics import (
    compute_classification_metrics,
    plot_confusion_matrices,
    plot_roc_comparison,
)
from src.models.baselines.ml_baselines import (
    BASELINE_DISPLAY_NAMES,
    load_baseline_models,
    predict_baseline_probabilities,
)
from src.models.cnn.feature_extractor import load_or_extract_split_cnn_features
from src.models.fusion.hybrid_fusion import (
    load_all_fusion_checkpoints,
    predict_hybrid_fusion,
)
from src.models.multimodal_model import POLCOVIDMultimodalModel
from src.utils.config import get_device, load_config, resolve_path, set_seed, setup_logging


def _evaluate_existing_multimodal_checkpoint(
    checkpoint_path: Path,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    device: torch.device,
    batch_size: int = 32,
    num_workers: int = 4,
) -> tuple[np.ndarray, float] | tuple[None, None]:
    """Evaluate existing end-to-end POLCOVIDMultimodalModel on the exact test split."""
    if not checkpoint_path.exists():
        return None, None

    _, _, prep_test_df, metadata_cols = prepare_metadata(train_df, val_df, test_df)
    dataset = POLCOVIDDataset(
        prep_test_df,
        transform=test_transform,
        metadata_columns=metadata_cols,
    )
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

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = POLCOVIDMultimodalModel(metadata_dim=len(metadata_cols), num_classes=2).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    probs_list: List[np.ndarray] = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for images, metadata, _ in loader:
            images = images.to(device, non_blocking=True)
            metadata = metadata.to(device, non_blocking=True)
            outputs = model(images, metadata)
            probs = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
            probs_list.append(probs)
    infer_time = time.perf_counter() - t0
    return np.concatenate(probs_list, axis=0).astype(np.float32), infer_time


def run_full_evaluation(
    config_path: str | None = None,
    force_recompute_cnn: bool = False,
) -> pd.DataFrame:
    """Load saved checkpoints and compare baselines, CNN, and all 4 Hybrid Fusion models."""
    logger = setup_logging()
    cfg = load_config(config_path)
    set_seed(int(cfg["project"]["seed"]))

    hw_cfg = cfg["hardware"]
    device = get_device(hw_cfg.get("device", "auto"), logger=logger)
    batch_size = int(hw_cfg.get("batch_size", 32))
    num_workers = int(hw_cfg.get("num_workers", 4))
    use_amp = bool(hw_cfg.get("use_amp", False))

    paths_cfg = cfg["paths"]
    train_csv = resolve_path(paths_cfg["train_csv"])
    val_csv = resolve_path(paths_cfg["validation_csv"])
    test_csv = resolve_path(paths_cfg["test_csv"])
    cnn_ckpt = resolve_path(paths_cfg["cnn_checkpoint"])
    multimodal_ckpt = resolve_path(paths_cfg["multimodal_checkpoint"])
    baseline_dir = resolve_path(paths_cfg["baseline_checkpoint_dir"])
    fusion_dir = resolve_path(paths_cfg["fusion_checkpoint_dir"])
    cache_dir = resolve_path(paths_cfg["cnn_cache_dir"])
    eval_dir = resolve_path(paths_cfg["evaluation_dir"])
    figures_dir = resolve_path(paths_cfg["figures_dir"])

    eval_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    splits = load_tabular_splits(train_csv, val_csv, test_csv, cfg["data"])
    y_test = splits.y_test

    baseline_models, baseline_manifest = load_baseline_models(baseline_dir)
    train_times_map = baseline_manifest.get("train_times_sec", {})
    ml_probs_test, ml_infer_times = predict_baseline_probabilities(baseline_models, splits.X_test)

    cnn_test = load_or_extract_split_cnn_features(
        split_name="test",
        df=splits.test_df,
        checkpoint_path=cnn_ckpt,
        cache_dir=cache_dir,
        device=device,
        batch_size=batch_size,
        num_workers=num_workers,
        use_amp=use_amp,
        force_recompute=force_recompute_cnn,
        logger=logger,
    )
    cnn_probs_test = cnn_test["probabilities"].astype(np.float32)
    cnn_logits_test = cnn_test["logit_margin"].astype(np.float32)
    cnn_emb_test = cnn_test["embeddings"].astype(np.float32)
    cnn_infer_time = float(cnn_test["inference_time_sec"][0])

    fusion_bundles, fusion_manifest = load_all_fusion_checkpoints(fusion_dir)
    best_fusion_key = fusion_manifest["best_fusion_key"]
    selected_ml_keys = fusion_manifest["selected_ml_keys"]

    mm_probs_test, mm_infer_time = _evaluate_existing_multimodal_checkpoint(
        checkpoint_path=multimodal_ckpt,
        train_df=splits.train_df,
        val_df=splits.val_df,
        test_df=splits.test_df,
        device=device,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    rows: List[Dict[str, Any]] = []
    roc_dict: Dict[str, np.ndarray] = {}
    cm_preds_dict: Dict[str, np.ndarray] = {}
    confusion_json: Dict[str, Any] = {}

    def _record_model(
        display_name: str,
        probs: np.ndarray,
        threshold: float,
        train_time_s: float | None,
        infer_time_s: float | None,
        modality: str,
    ) -> None:
        m = compute_classification_metrics(y_test, probs, threshold=threshold)
        cm = confusion_matrix(y_test, (probs >= threshold).astype(int), labels=[0, 1])
        rows.append(
            {
                "model": display_name,
                "modality": modality,
                "threshold": threshold,
                "accuracy": m["accuracy"],
                "precision": m["precision"],
                "recall": m["recall_sensitivity"],
                "specificity": m["specificity"],
                "f1_score": m["f1"],
                "roc_auc": m["roc_auc"],
                "pr_auc": m["pr_auc"],
                "true_negative": m["true_negative"],
                "false_positive": m["false_positive"],
                "false_negative": m["false_negative"],
                "true_positive": m["true_positive"],
                "train_time_sec": round(train_time_s, 4) if train_time_s is not None else np.nan,
                "inference_time_sec": round(infer_time_s, 4) if infer_time_s is not None else np.nan,
            }
        )
        roc_dict[display_name] = probs
        cm_preds_dict[display_name] = (probs >= threshold).astype(int)
        confusion_json[display_name] = {
            "labels": ["NORMAL (0)", "COVID-19 (1)"],
            "matrix": cm.tolist(),
        }

    for key in baseline_manifest["models"]:
        tag = "*" if key in selected_ml_keys else ""
        _record_model(
            display_name=f"{BASELINE_DISPLAY_NAMES.get(key, key)}{tag}",
            probs=ml_probs_test[key],
            threshold=0.50,
            train_time_s=float(train_times_map.get(key, 0.0)),
            infer_time_s=float(ml_infer_times[key]),
            modality="Metadata Only",
        )

    _record_model(
        display_name="CNN (ResNet-18)",
        probs=cnn_probs_test,
        threshold=0.50,
        train_time_s=None,
        infer_time_s=cnn_infer_time,
        modality="Image Only",
    )

    if mm_probs_test is not None:
        _record_model(
            display_name="Multimodal NN (Existing)",
            probs=mm_probs_test,
            threshold=0.50,
            train_time_s=None,
            infer_time_s=mm_infer_time,
            modality="Image + Metadata (End-to-End)",
        )

    pred_df = pd.DataFrame(
        {
            "filename": splits.test_df["filename"],
            "patient_id": splits.test_df["patient_id"],
            "actual_label": y_test,
            "cnn_probability": cnn_probs_test,
        }
    )
    for key in baseline_manifest["models"]:
        pred_df[f"ml_prob_{key}"] = ml_probs_test[key]

    top_ml_infer_sum = sum(ml_infer_times[k] for k in selected_ml_keys)

    for fusion_key, bundle in fusion_bundles.items():
        fusion_probs, head_infer = predict_hybrid_fusion(
            fusion_bundle=bundle,
            X_tab=splits.X_test,
            ml_probs=ml_probs_test,
            cnn_probs=cnn_probs_test,
            cnn_logits_margin=cnn_logits_test,
            cnn_embeddings=cnn_emb_test,
        )
        total_infer = cnn_infer_time + top_ml_infer_sum + head_infer
        cv_t = float(bundle.get("threshold", 0.50))
        star = " [BEST]" if fusion_key == best_fusion_key else ""

        _record_model(
            display_name=f"{bundle['display_name']} (t=0.50){star}",
            probs=fusion_probs,
            threshold=0.50,
            train_time_s=float(bundle["train_time_sec"]),
            infer_time_s=total_infer,
            modality=f"Hybrid Top-{len(selected_ml_keys)} ML + CNN",
        )
        if abs(cv_t - 0.50) > 1e-6:
            _record_model(
                display_name=f"{bundle['display_name']} (t={cv_t:.2f}){star}",
                probs=fusion_probs,
                threshold=cv_t,
                train_time_s=float(bundle["train_time_sec"]),
                infer_time_s=total_infer,
                modality=f"Hybrid Top-{len(selected_ml_keys)} ML + CNN",
            )

        pred_df[f"{fusion_key}_prob"] = fusion_probs
        pred_df[f"{fusion_key}_pred_050"] = (fusion_probs >= 0.50).astype(int)
        pred_df[f"{fusion_key}_pred_cv"] = (fusion_probs >= cv_t).astype(int)

        if fusion_key == best_fusion_key:
            cm_best = confusion_matrix(y_test, (fusion_probs >= cv_t).astype(int), labels=[0, 1])
            pd.DataFrame(
                cm_best,
                index=["Actual NORMAL", "Actual COVID-19"],
                columns=["Predicted NORMAL", "Predicted COVID-19"],
            ).to_csv(eval_dir / "hybrid_fusion_confusion_matrix.csv")

    results_df = pd.DataFrame(rows)
    comparison_path = eval_dir / "hybrid_model_comparison.csv"
    results_df.to_csv(comparison_path, index=False)
    pred_df.to_csv(eval_dir / "hybrid_fusion_test_predictions.csv", index=False)

    # Per-hospital subgroup audit (checks hospital confounding vs within-hospital discrimination)
    if "hospital_id" in splits.test_df.columns:
        pred_df["hospital_id"] = splits.test_df["hospital_id"].to_numpy()
        best_prob_col = f"{best_fusion_key}_prob"
        subgroup_rows: List[Dict[str, Any]] = []
        for hid, grp in pred_df.groupby("hospital_id"):
            y_h = grp["actual_label"].to_numpy()
            n_pos = int((y_h == 1).sum())
            n_neg = int((y_h == 0).sum())
            cnn_acc_h = float(accuracy_score(y_h, (grp["cnn_probability"] >= 0.5).astype(int)))
            hyb_acc_h = float(accuracy_score(y_h, (grp[best_prob_col] >= 0.5).astype(int)))
            cnn_auc_h = float(roc_auc_score(y_h, grp["cnn_probability"])) if n_pos > 0 and n_neg > 0 else np.nan
            hyb_auc_h = float(roc_auc_score(y_h, grp[best_prob_col])) if n_pos > 0 and n_neg > 0 else np.nan
            subgroup_rows.append(
                {
                    "hospital_id": int(hid),
                    "n_samples": len(grp),
                    "n_covid": n_pos,
                    "n_normal": n_neg,
                    "cnn_accuracy": cnn_acc_h,
                    "best_hybrid_accuracy": hyb_acc_h,
                    "cnn_roc_auc": cnn_auc_h,
                    "best_hybrid_roc_auc": hyb_auc_h,
                }
            )
        pd.DataFrame(subgroup_rows).to_csv(
            eval_dir / "per_hospital_subgroup_metrics.csv", index=False
        )

    with (eval_dir / "all_confusion_matrices.json").open("w", encoding="utf-8") as handle:
        json.dump(confusion_json, handle, indent=2)

    plot_roc_comparison(y_test, roc_dict, figures_dir / "hybrid_model_comparison_roc.png")
    plot_confusion_matrices(y_test, cm_preds_dict, figures_dir / "hybrid_confusion_matrices.png")

    logger.info("")
    logger.info("=" * 70)
    logger.info("FINAL TEST SET MODEL COMPARISON (n=%d samples)", len(y_test))
    logger.info("Top-%d ML Baselines Selected on Validation: %s", len(selected_ml_keys), selected_ml_keys)
    logger.info("Best Overall Fusion Model (Val CV): %s", best_fusion_key)
    logger.info("=" * 70)
    display_cols = [
        "model",
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1_score",
        "roc_auc",
        "pr_auc",
        "train_time_sec",
        "inference_time_sec",
    ]
    print("\n" + results_df[display_cols].to_string(index=False) + "\n")
    logger.info("(* = selected Top-%d ML base model for fusion)", len(selected_ml_keys))
    logger.info("Saved comparison table to %s", comparison_path)
    return results_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate all 4 Hybrid ML+CNN Fusion models")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file")
    parser.add_argument("--force-recompute-cnn", action="store_true", help="Re-extract CNN features")
    args = parser.parse_args()
    run_full_evaluation(config_path=args.config, force_recompute_cnn=args.force_recompute_cnn)


if __name__ == "__main__":
    main()
