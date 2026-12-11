"""Cached multimodal inference, Grad-CAM visualization, and metrics service for PulmoFusion AI."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch  # Import torch before scipy/sklearn on Windows
import torch.nn.functional as F
import cv2
import numpy as np
import pandas as pd
from PIL import Image

from src.data_pipeline.image_preprocessing import load_dicom, normalize_image, resize_image
from src.data_pipeline.tabular_data import transform_metadata_with_state
from src.data_pipeline.transforms import test_transform
from src.models.baselines.ml_baselines import (
    BASELINE_DISPLAY_NAMES,
    load_baseline_models,
    predict_baseline_probabilities,
)
from src.models.cnn.feature_extractor import load_pretrained_cnn
from src.models.fusion.hybrid_fusion import (
    FUSION_DISPLAY_NAMES,
    load_all_fusion_checkpoints,
    predict_hybrid_fusion,
)
from src.utils.config import get_device, load_config, resolve_path, setup_logging


LOGGER = setup_logging()

SUITE_CONFIGS = {
    "official": "configs/config_official.yaml",
    "legacy": "configs/config.yaml",
}

_SUITE_CACHE: Dict[str, Dict[str, Any]] = {}


def _get_suite_assets(suite: str = "official") -> Dict[str, Any]:
    """Load and cache models, config, and manifest for the requested model suite."""
    suite_key = suite if suite in SUITE_CONFIGS else "official"
    if suite_key in _SUITE_CACHE:
        return _SUITE_CACHE[suite_key]

    cfg = load_config(SUITE_CONFIGS[suite_key])
    device = get_device(cfg["hardware"].get("device", "auto"), logger=LOGGER)
    paths_cfg = cfg["paths"]

    cnn_model = load_pretrained_cnn(resolve_path(paths_cfg["cnn_checkpoint"]), device, logger=LOGGER)
    baseline_models, baseline_manifest = load_baseline_models(
        resolve_path(paths_cfg["baseline_checkpoint_dir"])
    )
    fusion_bundles, fusion_manifest = load_all_fusion_checkpoints(
        resolve_path(paths_cfg["fusion_checkpoint_dir"])
    )

    test_df = pd.read_csv(resolve_path(paths_cfg["test_csv"]))
    assets = {
        "suite": suite_key,
        "cfg": cfg,
        "device": device,
        "cnn_model": cnn_model,
        "baseline_models": baseline_models,
        "baseline_manifest": baseline_manifest,
        "fusion_bundles": fusion_bundles,
        "fusion_manifest": fusion_manifest,
        "test_df": test_df,
    }
    _SUITE_CACHE[suite_key] = assets
    return assets


def _load_cxr_for_cnn(image_path: Path) -> tuple[Image.Image, torch.Tensor, np.ndarray]:
    """Preprocess DICOM/JPG/PNG into PIL image, CNN tensor (1,1,224,224), and uint8 224x224 preview."""
    suffix = image_path.suffix.lower()
    if suffix == ".dcm":
        arr = load_dicom(str(image_path))
        arr = normalize_image(arr)
        arr = resize_image(arr, size=(224, 224))
        pil_img = Image.fromarray((arr * 255).astype("uint8")).convert("L")
    else:
        pil_img = Image.open(image_path).convert("L")

    preview_gray = np.asarray(pil_img.resize((224, 224), Image.Resampling.BILINEAR), dtype=np.uint8)
    tensor = test_transform(pil_img).unsqueeze(0)
    return pil_img, tensor, preview_gray


def _encode_png_base64(rgb_or_gray: np.ndarray) -> str:
    """Convert an HxW or HxWx3 uint8 array into a base64 data URI."""
    img = Image.fromarray(rgb_or_gray)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _compute_cnn_and_gradcam(
    cnn_model: torch.nn.Module,
    input_tensor: torch.Tensor,
    preview_gray: np.ndarray,
    device: torch.device,
) -> Dict[str, Any]:
    """Run CNN forward + backward Grad-CAM on backbone.layer4 for class 1 (COVID-19)."""
    activations: List[torch.Tensor] = []
    gradients: List[torch.Tensor] = []
    embeddings: List[torch.Tensor] = []

    target_layer = cnn_model.backbone.layer4[-1]

    def _fwd_hook(_mod, _inp, out):
        activations.append(out)

    def _bwd_hook(_mod, _grad_in, grad_out):
        gradients.append(grad_out[0])

    def _fc_hook(_mod, inp, _out):
        embeddings.append(inp[0].detach())

    h1 = target_layer.register_forward_hook(_fwd_hook)
    h2 = target_layer.register_full_backward_hook(_bwd_hook)
    h3 = cnn_model.backbone.fc.register_forward_hook(_fc_hook)

    try:
        cnn_model.zero_grad(set_to_none=True)
        x = input_tensor.to(device).requires_grad_(True)
        with torch.enable_grad():
            logits = cnn_model(x)
            score_covid = logits[0, 1]
            score_covid.backward()

        acts = activations[0].detach()[0]  # (C, H, W)
        grads = gradients[0].detach()[0]  # (C, H, W)
        weights = grads.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * acts).sum(dim=0))
        cam_np = cam.cpu().numpy()
        if cam_np.max() > cam_np.min():
            cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min())
        else:
            cam_np = np.zeros_like(cam_np)
        cam_resized = cv2.resize(cam_np.astype(np.float32), (224, 224))
        heatmap_bgr = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
        base_rgb = cv2.cvtColor(preview_gray, cv2.COLOR_GRAY2RGB)
        overlay_rgb = np.uint8(np.clip(0.58 * base_rgb + 0.42 * heatmap_rgb, 0, 255))

        logits_np = logits.detach().float().cpu().numpy()
        emb_np = embeddings[0].float().cpu().numpy()
        exp_l = np.exp(logits_np - np.max(logits_np, axis=1, keepdims=True))
        probs_2d = exp_l / np.sum(exp_l, axis=1, keepdims=True)
        covid_prob = float(np.clip(probs_2d[0, 1], 1e-6, 1.0 - 1e-6))
        logit_margin = float(logits_np[0, 1] - logits_np[0, 0])
    finally:
        h1.remove()
        h2.remove()
        h3.remove()
        cnn_model.zero_grad(set_to_none=True)

    return {
        "embedding": emb_np.astype(np.float32),
        "probability": np.array([covid_prob], dtype=np.float32),
        "logit_margin": np.array([logit_margin], dtype=np.float32),
        "preview_b64": _encode_png_base64(preview_gray),
        "gradcam_b64": _encode_png_base64(overlay_rgb),
    }


def run_web_prediction(
    image_path: Path,
    metadata: Dict[str, Any],
    fusion_model_key: str = "best",
    suite: str = "official",
) -> Dict[str, Any]:
    """Run full ML + CNN + 4 Hybrid Fusion inference and Grad-CAM for a single patient case."""
    assets = _get_suite_assets(suite)
    fusion_manifest = assets["fusion_manifest"]
    fusion_bundles = assets["fusion_bundles"]

    selected_key = (
        fusion_manifest["best_fusion_key"]
        if fusion_model_key == "best" or fusion_model_key not in fusion_bundles
        else fusion_model_key
    )
    active_bundle = fusion_bundles[selected_key]
    state = active_bundle["preprocessing_state"]

    meta_df = pd.DataFrame([metadata])
    for col in state["missing_columns"]:
        base_col = col.replace("_missing", "")
        if col not in meta_df.columns or pd.isna(meta_df[col].iloc[0]):
            val = metadata.get(base_col)
            meta_df[col] = 1 if (val is None or pd.isna(val) or str(val).strip() == "") else 0

    X_tab = transform_metadata_with_state(meta_df, state)
    ml_probs_dict, _ = predict_baseline_probabilities(assets["baseline_models"], X_tab)

    _pil, input_tensor, preview_gray = _load_cxr_for_cnn(image_path)
    cnn_out = _compute_cnn_and_gradcam(
        assets["cnn_model"], input_tensor, preview_gray, assets["device"]
    )

    all_fusion_results: List[Dict[str, Any]] = []
    selected_result: Optional[Dict[str, Any]] = None
    selected_ml_keys = set(fusion_manifest["selected_ml_keys"])

    for f_key, bundle in fusion_bundles.items():
        probs, _ = predict_hybrid_fusion(
            fusion_bundle=bundle,
            X_tab=X_tab,
            ml_probs=ml_probs_dict,
            cnn_probs=cnn_out["probability"],
            cnn_logits_margin=cnn_out["logit_margin"],
            cnn_embeddings=cnn_out["embedding"],
        )
        p = float(probs[0])
        thr = float(bundle.get("threshold", 0.5))
        pred_id = int(p >= thr)
        rec = {
            "fusion_key": f_key,
            "display_name": bundle.get("display_name", FUSION_DISPLAY_NAMES.get(f_key, f_key)),
            "candidate_name": bundle["candidate_name"],
            "probability": p,
            "threshold": thr,
            "predicted_class_id": pred_id,
            "predicted_label": "COVID-19" if pred_id == 1 else "NORMAL",
            "is_best_cv": f_key == fusion_manifest["best_fusion_key"],
            "is_selected": f_key == selected_key,
        }
        all_fusion_results.append(rec)
        if f_key == selected_key:
            selected_result = rec

    assert selected_result is not None
    ml_breakdown = [
        {
            "key": k,
            "display_name": BASELINE_DISPLAY_NAMES.get(k, k),
            "probability": float(ml_probs_dict[k][0]),
            "selected_for_fusion": k in selected_ml_keys,
        }
        for k in assets["baseline_manifest"]["models"]
    ]

    return {
        "suite": assets["suite"],
        "selected_fusion": selected_result,
        "all_fusions": all_fusion_results,
        "cnn_probability": float(cnn_out["probability"][0]),
        "cnn_predicted_label": "COVID-19" if float(cnn_out["probability"][0]) >= 0.5 else "NORMAL",
        "ml_breakdown": ml_breakdown,
        "selected_ml_keys": fusion_manifest["selected_ml_keys"],
        "preview_image": cnn_out["preview_b64"],
        "gradcam_image": cnn_out["gradcam_b64"],
    }


def get_public_demo_samples(suite: str = "official", limit: int = 4) -> List[Dict[str, Any]]:
    """Return anonymized demo sample descriptors without exposing dataset/ground-truth internals."""
    raw = get_sample_test_cases(suite=suite, limit=limit)
    demo = []
    labels = ["Case A", "Case B", "Case C", "Case D", "Case E", "Case F"]
    for idx, s in enumerate(raw):
        tag = labels[idx] if idx < len(labels) else f"Case {idx + 1}"
        age_str = f"{int(round(s['age']))} yrs" if s["age"] is not None else "Age N/A"
        demo.append(
            {
                "id": s["filename"],
                "display_label": f"Sample {tag} ({s['sex']}, {age_str})",
                "age": s["age"],
                "sex": s["sex"],
                "smoke": s["smoke"],
                "smoke_packyears": s["smoke_packyears"],
            }
        )
    return demo


def run_clinical_screening(
    image_path: Path,
    metadata: Dict[str, Any],
) -> Dict[str, Any]:
    """Run best Hybrid ML + CNN screening and return patient/clinician-friendly response."""
    res = run_web_prediction(
        image_path=image_path,
        metadata=metadata,
        fusion_model_key="best",
        suite="official",
    )
    sel = res["selected_fusion"]
    prob = float(sel["probability"])
    thr = float(sel["threshold"])
    is_positive = bool(sel["predicted_class_id"] == 1)
    confidence = prob if is_positive else (1.0 - prob)

    ml_probs = [m["probability"] for m in res["ml_breakdown"] if m.get("selected_for_fusion")]
    clinical_prob = float(np.mean(ml_probs)) if ml_probs else 0.5

    if is_positive:
        status_title = "COVID-19 Pattern Detected"
        risk_level = "Elevated" if prob >= 0.70 else "Moderate"
        recommendation = (
            "Radiographic and clinical indicators suggest findings consistent with COVID-19 pneumonia. "
            "Correlate with clinical symptoms, oxygen saturation, and confirmatory RT-PCR testing."
        )
    else:
        status_title = "No COVID-19 Pattern Detected"
        risk_level = "Low"
        recommendation = (
            "No characteristic COVID-19 radiographic pattern was identified by the screening model. "
            "Interpret alongside physical examination and clinical history."
        )

    return {
        "status_title": status_title,
        "predicted_label": "Positive" if is_positive else "Negative",
        "is_positive": is_positive,
        "risk_level": risk_level,
        "covid_probability_pct": round(prob * 100.0, 1),
        "confidence_pct": round(confidence * 100.0, 1),
        "imaging_score_pct": round(float(res["cnn_probability"]) * 100.0, 1),
        "clinical_score_pct": round(clinical_prob * 100.0, 1),
        "threshold_pct": round(thr * 100.0, 1),
        "recommendation": recommendation,
        "preview_image": res["preview_image"],
        "gradcam_image": res["gradcam_image"],
    }


def get_sample_test_cases(suite: str = "official", limit: int = 12) -> List[Dict[str, Any]]:
    """Return balanced sample cases from test.csv for quick demo selection."""
    cfg = load_config(SUITE_CONFIGS.get(suite, SUITE_CONFIGS["official"]))
    test_df = pd.read_csv(resolve_path(cfg["paths"]["test_csv"]))
    pos = test_df[test_df["class_id"] == 1].head(limit // 2)
    neg = test_df[test_df["class_id"] == 0].head(limit - len(pos))
    combined = pd.concat([pos, neg], ignore_index=True)

    samples: List[Dict[str, Any]] = []
    for _, row in combined.iterrows():
        samples.append(
            {
                "filename": str(row["filename"]),
                "actual_class": str(row["class"]),
                "hospital_id": int(row["hospital_id"]),
                "age": None if pd.isna(row["age"]) else round(float(row["age"]), 1),
                "sex": str(row["sex"]),
                "smoke": str(row["smoke"]),
                "smoke_packyears": (
                    None
                    if pd.isna(row["smoke_packyears"])
                    else round(float(row["smoke_packyears"]), 1)
                ),
                "age_missing": int(row.get("age_missing", 0)),
                "sex_missing": int(row.get("sex_missing", 0)),
                "smoke_missing": int(row.get("smoke_missing", 0)),
                "smoke_packyears_missing": int(row.get("smoke_packyears_missing", 0)),
            }
        )
    return samples


def resolve_safe_test_sample(filename: str, suite: str = "official") -> tuple[Path, Dict[str, Any]]:
    """Look up a whitelisted test sample path & metadata row by exact filename."""
    cfg = load_config(SUITE_CONFIGS.get(suite, SUITE_CONFIGS["official"]))
    test_df = pd.read_csv(resolve_path(cfg["paths"]["test_csv"]))
    matches = test_df[test_df["filename"] == filename]
    if matches.empty:
        raise ValueError(f"Unknown sample filename: {filename}")
    row = matches.iloc[0]
    return Path(str(row["image_path"])), row.to_dict()


def load_evaluation_summary(suite: str = "official") -> Dict[str, Any]:
    """Load CSV evaluation metrics, CV table, and hospital subgroup metrics for display."""
    cfg = load_config(SUITE_CONFIGS.get(suite, SUITE_CONFIGS["official"]))
    eval_dir = resolve_path(cfg["paths"]["evaluation_dir"])
    fig_dir = resolve_path(cfg["paths"]["figures_dir"])
    fusion_dir = resolve_path(cfg["paths"]["fusion_checkpoint_dir"])

    comp_df = pd.read_csv(eval_dir / "hybrid_model_comparison.csv")
    cv_df = pd.read_csv(eval_dir / "fusion_validation_cv_comparison.csv")
    hosp_path = eval_dir / "per_hospital_subgroup_metrics.csv"
    hosp_df = pd.read_csv(hosp_path) if hosp_path.exists() else pd.DataFrame()

    manifest = {}
    manifest_path = fusion_dir / "fusion_manifest.json"
    if manifest_path.exists():
        import json

        with manifest_path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)

    roc_exists = (fig_dir / "hybrid_model_comparison_roc.png").exists()
    cm_exists = (fig_dir / "hybrid_confusion_matrices.png").exists()

    return {
        "suite": suite,
        "comparison": comp_df.fillna("").to_dict(orient="records"),
        "cv_comparison": cv_df.fillna("").to_dict(orient="records"),
        "hospital_metrics": hosp_df.fillna("").to_dict(orient="records"),
        "manifest": manifest,
        "roc_figure": f"/report-figure/{suite}/hybrid_model_comparison_roc.png" if roc_exists else None,
        "cm_figure": f"/report-figure/{suite}/hybrid_confusion_matrices.png" if cm_exists else None,
    }


def load_dataset_audit_summary() -> Dict[str, Any]:
    """Load official dataset split counts, hospital distribution, and EDA stats."""
    official_dir = resolve_path("data/polcovid/splits_official")
    legacy_dir = resolve_path("data/polcovid/splits")

    def _split_stats(split_dir: Path) -> List[Dict[str, Any]]:
        rows = []
        for split in ("train", "validation", "test"):
            p = split_dir / f"{split}.csv"
            if p.exists():
                df = pd.read_csv(p)
                rows.append(
                    {
                        "split": split.title(),
                        "records": int(len(df)),
                        "covid": int((df["class_id"] == 1).sum()),
                        "normal": int((df["class_id"] == 0).sum()),
                        "hospitals": int(df["hospital_id"].nunique()),
                    }
                )
        return rows

    all_clean_path = resolve_path("data/polcovid/processed/polcovid_clean_official.csv")
    hospital_rows: List[Dict[str, Any]] = []
    if all_clean_path.exists():
        df = pd.read_csv(all_clean_path)
        for hid, grp in df.groupby("hospital_id"):
            hospital_rows.append(
                {
                    "hospital_id": int(hid),
                    "total": int(len(grp)),
                    "covid": int((grp["class_id"] == 1).sum()),
                    "normal": int((grp["class_id"] == 0).sum()),
                    "dcm_count": int(grp["filename"].str.lower().str.endswith(".dcm").sum()),
                    "jpg_count": int(grp["filename"].str.lower().str.endswith(".jpg").sum()),
                }
            )

    eda_figs = []
    fig_dir = resolve_path("reports/figures")
    for fname, title in [
        ("class_distribution.png", "Class Distribution (COVID-19 vs NORMAL)"),
        ("hospital_distribution.png", "Records Across 15 Polish Medical Centers"),
        ("age_distribution.png", "Patient Age Distribution"),
        ("sex_distribution.png", "Patient Sex Distribution"),
        ("split_class_distribution.png", "Split Class Balance"),
        ("subtype_distribution.png", "Radiological Subtype Breakdown"),
    ]:
        if (fig_dir / fname).exists():
            eda_figs.append({"url": f"/eda-figure/{fname}", "title": title})

    return {
        "official_splits": _split_stats(official_dir),
        "legacy_splits": _split_stats(legacy_dir),
        "hospitals": hospital_rows,
        "eda_figures": eda_figs,
    }
