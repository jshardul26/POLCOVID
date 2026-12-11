"""Verification tests for leakage prevention, 4-fusion training logic, and checkpoint schemas."""

from __future__ import annotations

import torch  # import torch before scipy/sklearn on Windows
import numpy as np

from src.data_pipeline.tabular_data import load_tabular_splits
from src.models.baselines.ml_baselines import load_baseline_models, predict_baseline_probabilities
from src.models.fusion.hybrid_fusion import (
    FUSION_DISPLAY_NAMES,
    predict_hybrid_fusion,
    train_all_four_fusion_models,
)
from src.utils.config import load_config, resolve_path


def test_leakage_free_splits_and_patient_disjointness() -> None:
    cfg = load_config()
    splits = load_tabular_splits(
        resolve_path(cfg["paths"]["train_csv"]),
        resolve_path(cfg["paths"]["validation_csv"]),
        resolve_path(cfg["paths"]["test_csv"]),
        cfg["data"],
    )
    assert splits.X_train.shape[1] == 12
    assert splits.X_val.shape[1] == 12
    assert splits.X_test.shape[1] == 12
    for leaked_col in cfg["data"]["excluded_leakage_columns"]:
        assert leaked_col not in splits.feature_names

    for col in ("patient_id", "unique_patient_id"):
        tr_p = set(splits.train_df[col])
        va_p = set(splits.val_df[col])
        te_p = set(splits.test_df[col])
        assert tr_p.isdisjoint(va_p)
        assert tr_p.isdisjoint(te_p)
        assert va_p.isdisjoint(te_p)


def test_four_fusion_models_dry_run_on_cached_features() -> None:
    cfg = load_config()
    splits = load_tabular_splits(
        resolve_path(cfg["paths"]["train_csv"]),
        resolve_path(cfg["paths"]["validation_csv"]),
        resolve_path(cfg["paths"]["test_csv"]),
        cfg["data"],
    )
    baseline_models, _ = load_baseline_models(
        resolve_path(cfg["paths"]["baseline_checkpoint_dir"])
    )
    ml_val, _ = predict_baseline_probabilities(baseline_models, splits.X_val)
    ml_test, _ = predict_baseline_probabilities(baseline_models, splits.X_test)

    val_cache = np.load(resolve_path(cfg["paths"]["cnn_cache_dir"]) / "validation_cnn_features.npz")
    test_cache = np.load(resolve_path(cfg["paths"]["cnn_cache_dir"]) / "test_cnn_features.npz")

    result = train_all_four_fusion_models(
        X_tab_val=splits.X_val,
        y_val=splits.y_val,
        patient_ids_val=splits.val_df["patient_id"].to_numpy(),
        ml_probs_val=ml_val,
        cnn_probs_val=val_cache["probabilities"],
        cnn_logits_val=val_cache["logit_margin"],
        cnn_embeddings_val=val_cache["embeddings"],
        fusion_cfg=cfg["fusion"],
        seed=42,
    )
    assert set(result.fusion_models.keys()) == set(FUSION_DISPLAY_NAMES.keys())
    assert len(result.selected_ml_keys) == int(cfg["fusion"]["top_k_baselines"])

    for key, res in result.fusion_models.items():
        bundle = {
            "family": res.family,
            "model": res.model,
            "ml_keys_order": res.ml_keys_order,
        }
        probs, _ = predict_hybrid_fusion(
            fusion_bundle=bundle,
            X_tab=splits.X_test,
            ml_probs=ml_test,
            cnn_probs=test_cache["probabilities"],
            cnn_logits_margin=test_cache["logit_margin"],
            cnn_embeddings=test_cache["embeddings"],
        )
        assert probs.shape == (len(splits.y_test),), f"Shape mismatch for {key}"
        assert np.all((probs >= 0.0) & (probs <= 1.0))


if __name__ == "__main__":
    test_leakage_free_splits_and_patient_disjointness()
    test_four_fusion_models_dry_run_on_cached_features()
    print("ALL 4-FUSION VERIFICATION TESTS PASSED.")
