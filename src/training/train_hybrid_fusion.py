"""End-to-end reproducible training pipeline for Traditional ML Baselines + 4 Hybrid ML-CNN Fusion models."""

from __future__ import annotations

import argparse
import json

import torch  # noqa: F401 - import torch before scipy/sklearn on Windows
import pandas as pd

from src.utils.config import get_device, load_config, resolve_path, set_seed, setup_logging
from src.data_pipeline.tabular_data import load_tabular_splits
from src.evaluation.evaluate_hybrid_fusion import run_full_evaluation
from src.models.baselines.ml_baselines import (
    predict_baseline_probabilities,
    train_and_save_baselines,
)
from src.models.cnn.feature_extractor import load_or_extract_split_cnn_features
from src.models.fusion.hybrid_fusion import (
    save_all_fusion_checkpoints,
    train_all_four_fusion_models,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train Traditional ML Baselines and 4 Hybrid ML+CNN Fusion Models"
    )
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file")
    parser.add_argument(
        "--force-recompute-cnn",
        action="store_true",
        help="Re-extract CNN features instead of using cached NPZ files",
    )
    parser.add_argument(
        "--skip-eval",
        action="store_true",
        help="Skip final test-set evaluation after training",
    )
    args = parser.parse_args()

    logger = setup_logging()
    cfg = load_config(args.config)
    seed = int(cfg["project"]["seed"])
    set_seed(seed)

    logger.info("=" * 70)
    logger.info("POLCOVID 4-MODEL HYBRID ML + CNN FUSION TRAINING PIPELINE")
    logger.info("=" * 70)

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
    baseline_dir = resolve_path(paths_cfg["baseline_checkpoint_dir"])
    fusion_dir = resolve_path(paths_cfg["fusion_checkpoint_dir"])
    fusion_ckpt = resolve_path(paths_cfg["fusion_checkpoint"])
    final_dir = resolve_path(paths_cfg["final_model_dir"])
    cache_dir = resolve_path(paths_cfg["cnn_cache_dir"])
    eval_dir = resolve_path(paths_cfg["evaluation_dir"])

    eval_dir.mkdir(parents=True, exist_ok=True)
    final_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load leakage-free patient-disjoint tabular splits
    splits = load_tabular_splits(train_csv, val_csv, test_csv, cfg["data"])
    logger.info(
        "Loaded splits | train=%d (%d unique patients) | val=%d (%d unique patients) | test=%d (%d unique patients)",
        len(splits.y_train),
        splits.train_df["unique_patient_id"].nunique(),
        len(splits.y_val),
        splits.val_df["unique_patient_id"].nunique(),
        len(splits.y_test),
        splits.test_df["unique_patient_id"].nunique(),
    )
    logger.info("Leakage-free metadata features (%d): %s", len(splits.feature_names), splits.feature_names)

    # 2. Extract / load cached CNN features & probabilities from existing best_cnn_model.pt
    # NOTE: CNN is NOT retrained; validation/test CNN outputs are strictly out-of-sample.
    cnn_val = load_or_extract_split_cnn_features(
        split_name="validation",
        df=splits.val_df,
        checkpoint_path=cnn_ckpt,
        cache_dir=cache_dir,
        device=device,
        batch_size=batch_size,
        num_workers=num_workers,
        use_amp=use_amp,
        force_recompute=args.force_recompute_cnn,
        logger=logger,
    )
    load_or_extract_split_cnn_features(
        split_name="test",
        df=splits.test_df,
        checkpoint_path=cnn_ckpt,
        cache_dir=cache_dir,
        device=device,
        batch_size=batch_size,
        num_workers=num_workers,
        use_amp=use_amp,
        force_recompute=args.force_recompute_cnn,
        logger=logger,
    )

    # 3. Train traditional ML baselines on train split & save checkpoints
    baseline_models, _train_times, _oof_train = train_and_save_baselines(
        X_train=splits.X_train,
        y_train=splits.y_train,
        patient_ids_train=splits.train_df["unique_patient_id"].to_numpy(),
        baselines_cfg=cfg["baselines"],
        checkpoint_dir=baseline_dir,
        preprocessing_state=splits.preprocessing_state,
        seed=seed,
        logger=logger,
    )

    # 4. Generate strictly out-of-sample ML predictions on validation split
    ml_probs_val, _ = predict_baseline_probabilities(baseline_models, splits.X_val)

    # 5. Select Top-K best-performing ML baselines on validation & train all 4 Hybrid Fusion models
    logger.info("-" * 70)
    logger.info("Training 4 Hybrid Fusion models using Top-K ML baselines + CNN on validation CV...")
    val_patients = splits.val_df["unique_patient_id"].to_numpy()
    all_fusions = train_all_four_fusion_models(
        X_tab_val=splits.X_val,
        y_val=splits.y_val,
        patient_ids_val=val_patients,
        ml_probs_val=ml_probs_val,
        cnn_probs_val=cnn_val["probabilities"],
        cnn_logits_val=cnn_val["logit_margin"],
        cnn_embeddings_val=cnn_val["embeddings"],
        fusion_cfg=cfg["fusion"],
        seed=seed,
        logger=logger,
    )

    cv_df = pd.DataFrame(all_fusions.cv_summary_rows)
    cv_out_path = eval_dir / "fusion_validation_cv_comparison.csv"
    cv_df.to_csv(cv_out_path, index=False)
    logger.info("Saved validation CV comparison to %s", cv_out_path)

    # 6. Save all 4 trained hybrid fusion checkpoints + overall best + config snapshot
    save_all_fusion_checkpoints(
        all_result=all_fusions,
        preprocessing_state=splits.preprocessing_state,
        fusion_dir=fusion_dir,
        best_checkpoint_path=fusion_ckpt,
        final_dir=final_dir,
        extra_metadata={
            "seed": seed,
            "cnn_checkpoint": str(paths_cfg["cnn_checkpoint"]),
            "selected_ml_keys": all_fusions.selected_ml_keys,
        },
    )
    with (final_dir / "training_config_snapshot.json").open("w", encoding="utf-8") as handle:
        json.dump(cfg, handle, indent=2)

    logger.info(
        "Saved all 4 fusion checkpoints to %s | Best overall: %s",
        fusion_dir,
        all_fusions.best_fusion_key,
    )

    if not args.skip_eval:
        run_full_evaluation(config_path=args.config, force_recompute_cnn=False)


if __name__ == "__main__":
    main()
