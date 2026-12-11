"""Reusable inference helper supporting all 4 Hybrid ML + CNN Fusion checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import torch  # noqa: F401 - import torch before scipy/sklearn on Windows
import pandas as pd

from src.utils.config import get_device, load_config, resolve_path, setup_logging
from src.data_pipeline.tabular_data import transform_metadata_with_state
from src.models.baselines.ml_baselines import load_baseline_models, predict_baseline_probabilities
from src.models.cnn.feature_extractor import extract_cnn_features, load_pretrained_cnn
from src.models.fusion.hybrid_fusion import load_hybrid_fusion_checkpoint, predict_hybrid_fusion


def predict_sample(
    image_path: str | Path,
    metadata: Dict[str, Any],
    fusion_model: str = "best",
    config_path: str | None = None,
    use_cv_threshold: bool = True,
) -> Dict[str, Any]:
    """Predict COVID-19 probability and class for one CXR + clinical metadata record."""
    logger = setup_logging()
    cfg = load_config(config_path)
    device = get_device(cfg["hardware"].get("device", "auto"), logger=logger)
    paths_cfg = cfg["paths"]

    baseline_models, _ = load_baseline_models(resolve_path(paths_cfg["baseline_checkpoint_dir"]))
    if fusion_model == "best":
        ckpt_path = resolve_path(paths_cfg["fusion_checkpoint"])
    else:
        ckpt_path = resolve_path(paths_cfg["fusion_checkpoint_dir"]) / f"{fusion_model}.joblib"
    fusion_bundle = load_hybrid_fusion_checkpoint(ckpt_path)
    cnn_model = load_pretrained_cnn(resolve_path(paths_cfg["cnn_checkpoint"]), device, logger=logger)

    state = fusion_bundle["preprocessing_state"]
    meta_df = pd.DataFrame([metadata])
    for col in state["missing_columns"]:
        base_col = col.replace("_missing", "")
        if col not in meta_df.columns:
            val = metadata.get(base_col)
            meta_df[col] = 1 if (val is None or pd.isna(val) or str(val).strip() == "") else 0

    X_tab = transform_metadata_with_state(meta_df, state)
    ml_probs, _ = predict_baseline_probabilities(baseline_models, X_tab)

    cnn_feats = extract_cnn_features(
        model=cnn_model,
        image_paths=[str(image_path)],
        device=device,
        batch_size=1,
        num_workers=0,
        use_amp=bool(cfg["hardware"].get("use_amp", False)),
    )

    hybrid_probs, _ = predict_hybrid_fusion(
        fusion_bundle=fusion_bundle,
        X_tab=X_tab,
        ml_probs=ml_probs,
        cnn_probs=cnn_feats["probabilities"],
        cnn_logits_margin=cnn_feats["logit_margin"],
        cnn_embeddings=cnn_feats["embeddings"],
    )

    threshold = float(fusion_bundle.get("threshold", 0.5)) if use_cv_threshold else 0.5
    prob = float(hybrid_probs[0])
    pred_id = int(prob >= threshold)
    return {
        "fusion_key": fusion_bundle.get("fusion_key", fusion_model),
        "fusion_architecture": fusion_bundle["candidate_name"],
        "selected_ml_base_models": fusion_bundle["ml_keys_order"],
        "predicted_class_id": pred_id,
        "predicted_label": "COVID-19" if pred_id == 1 else "NORMAL",
        "covid_probability": prob,
        "threshold_used": threshold,
        "cnn_probability": float(cnn_feats["probabilities"][0]),
        "ml_probabilities": {k: float(ml_probs[k][0]) for k in fusion_bundle["ml_keys_order"]},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run single-sample Hybrid ML + CNN prediction")
    parser.add_argument("--image", required=True, help="Path to chest X-ray (.dcm, .jpg, .png)")
    parser.add_argument("--age", type=float, default=None)
    parser.add_argument("--sex", type=str, default="Unknown")
    parser.add_argument("--smoke", type=str, default="Unknown")
    parser.add_argument("--smoke-packyears", type=float, default=None)
    parser.add_argument(
        "--fusion-model",
        type=str,
        default="best",
        choices=[
            "best",
            "late_fusion_blend",
            "gated_logit_fusion",
            "stacking_meta_fusion",
            "feature_level_fusion",
        ],
        help="Which saved fusion model checkpoint to use",
    )
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()

    result = predict_sample(
        image_path=args.image,
        metadata={
            "age": args.age,
            "sex": args.sex,
            "smoke": args.smoke,
            "smoke_packyears": args.smoke_packyears,
        },
        fusion_model=args.fusion_model,
        config_path=args.config,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
