"""Four Hybrid ML + CNN Fusion models with leakage-safe patient-grouped CV tuning."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from xgboost import XGBClassifier


FUSION_DISPLAY_NAMES = {
    "late_fusion_blend": "Hybrid-1: Late Fusion Blend",
    "gated_logit_fusion": "Hybrid-2: Gated Logit Fusion",
    "stacking_meta_fusion": "Hybrid-3: Stacking Meta-Learner",
    "feature_level_fusion": "Hybrid-4: Feature-Level Fusion",
}


def _safe_logit(probs: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Compute numerically stable log-odds from probabilities."""
    clipped = np.clip(probs, eps, 1.0 - eps)
    return logit(clipped).astype(np.float32)


def select_top_ml_baselines(
    ml_probs_val: Dict[str, np.ndarray],
    y_val: np.ndarray,
    top_k: int = 4,
    logger: Optional[logging.Logger] = None,
) -> Tuple[List[str], List[Tuple[str, float]]]:
    """Rank ML baselines strictly on out-of-sample validation ROC-AUC and return Top-K keys."""
    scored: List[Tuple[str, float]] = []
    for key, probs in ml_probs_val.items():
        auc = float(roc_auc_score(y_val, probs))
        scored.append((key, auc))
    scored.sort(key=lambda item: item[1], reverse=True)
    selected = [k for k, _ in scored[: max(1, min(top_k, len(scored)))]]

    if logger is not None:
        logger.info("Out-of-sample validation ranking of ML baselines:")
        for key, auc in scored:
            tag = "SELECTED" if key in selected else "excluded"
            logger.info("  %-22s | Val ROC-AUC=%.4f [%s]", key, auc, tag)
    return selected, scored


def build_stacking_meta_features(
    ml_probs: Dict[str, np.ndarray],
    cnn_probs: np.ndarray,
    cnn_logits_margin: Optional[np.ndarray] = None,
    ml_keys_order: Optional[List[str]] = None,
) -> Tuple[np.ndarray, List[str]]:
    """Build compact meta-feature matrix from out-of-sample Top-ML + CNN predictions."""
    keys = ml_keys_order or sorted(ml_probs.keys())
    ml_mat = np.column_stack([np.asarray(ml_probs[k], dtype=np.float32) for k in keys])
    ml_logits = _safe_logit(ml_mat)

    cnn_p = np.asarray(cnn_probs, dtype=np.float32).reshape(-1, 1)
    cnn_l = (
        np.asarray(cnn_logits_margin, dtype=np.float32).reshape(-1, 1)
        if cnn_logits_margin is not None
        else _safe_logit(cnn_p)
    )

    ml_mean = ml_mat.mean(axis=1, keepdims=True)
    ml_std = ml_mat.std(axis=1, keepdims=True)
    cnn_confidence = np.abs(cnn_p - 0.5) * 2.0

    # Column 0 is always cnn_logit so residual/gated meta-learners can anchor on it cleanly
    meta_X = np.hstack(
        [
            cnn_l,
            cnn_p,
            ml_logits,
            ml_mat,
            ml_mean,
            ml_std,
            cnn_confidence,
        ]
    ).astype(np.float32)

    feature_names = (
        ["cnn_logit", "cnn_prob"]
        + [f"ml_logit_{k}" for k in keys]
        + [f"ml_prob_{k}" for k in keys]
        + ["ml_mean_prob", "ml_std_prob", "cnn_confidence"]
    )
    return meta_X, feature_names


class LateFusionCalibratedBlend(BaseEstimator):
    """Fusion Model 1: Calibrated Late Fusion combining CNN logit and Top-ML ensemble logits."""

    def __init__(self, cnn_weight: float = 0.90, reg_c: float = 1.0) -> None:
        self.cnn_weight = cnn_weight
        self.reg_c = reg_c
        self.cnn_calibrator_: Optional[LogisticRegression] = None
        self.ml_calibrator_: Optional[LogisticRegression] = None

    def fit(self, X_late: np.ndarray, y: np.ndarray) -> "LateFusionCalibratedBlend":
        cnn_feat = X_late[:, [0]]
        ml_feat = X_late[:, 1:]
        self.cnn_calibrator_ = LogisticRegression(C=self.reg_c, max_iter=1000)
        self.cnn_calibrator_.fit(cnn_feat, y)

        self.ml_calibrator_ = LogisticRegression(C=self.reg_c, max_iter=1000)
        self.ml_calibrator_.fit(ml_feat, y)
        return self

    def predict_proba(self, X_late: np.ndarray) -> np.ndarray:
        assert self.cnn_calibrator_ is not None and self.ml_calibrator_ is not None
        p_cnn = self.cnn_calibrator_.predict_proba(X_late[:, [0]])[:, 1]
        p_ml = self.ml_calibrator_.predict_proba(X_late[:, 1:])[:, 1]
        p_blend = np.clip(self.cnn_weight * p_cnn + (1.0 - self.cnn_weight) * p_ml, 1e-6, 1.0 - 1e-6)
        return np.column_stack([1.0 - p_blend, p_blend])


class ConfidenceGatedLogitFusion(BaseEstimator):
    """Fusion Model 2: Uncertainty-gated log-odds fusion preserving confident CNN predictions."""

    def __init__(
        self,
        alpha: float = 0.5,
        tau: float = 1.5,
        use_per_model_weights: bool = False,
        reg_c: float = 0.1,
    ) -> None:
        self.alpha = alpha
        self.tau = tau
        self.use_per_model_weights = use_per_model_weights
        self.reg_c = reg_c
        self.ml_scaler_: Optional[StandardScaler] = None
        self.ml_clf_: Optional[LogisticRegression] = None

    def fit(self, X_late: np.ndarray, y: np.ndarray) -> "ConfidenceGatedLogitFusion":
        ml_feat = X_late[:, [1]] if not self.use_per_model_weights else X_late[:, 2:]
        self.ml_scaler_ = StandardScaler()
        ml_scaled = self.ml_scaler_.fit_transform(ml_feat)
        if self.use_per_model_weights:
            self.ml_clf_ = LogisticRegression(C=self.reg_c, max_iter=1000, random_state=42)
            self.ml_clf_.fit(ml_scaled, y)
        return self

    def predict_proba(self, X_late: np.ndarray) -> np.ndarray:
        assert self.ml_scaler_ is not None
        z_cnn = X_late[:, 0]
        ml_feat = X_late[:, [1]] if not self.use_per_model_weights else X_late[:, 2:]
        ml_scaled = self.ml_scaler_.transform(ml_feat)

        if self.use_per_model_weights:
            assert self.ml_clf_ is not None
            z_ml = self.ml_clf_.decision_function(ml_scaled)
            z_ml = z_ml / (np.std(z_ml) + 1e-6)
        else:
            z_ml = ml_scaled[:, 0]

        gate = np.exp(-np.abs(z_cnn) / self.tau)
        z_hybrid = z_cnn + self.alpha * gate * z_ml
        p_hybrid = np.clip(expit(z_hybrid), 1e-6, 1.0 - 1e-6)
        return np.column_stack([1.0 - p_hybrid, p_hybrid])


class ResidualStackingMetaLearner(BaseEstimator):
    """Fusion Model 3A: Stacking meta-learner adding a learned ML residual onto CNN log-odds."""

    def __init__(
        self,
        n_ml_models: int,
        reg_c: float = 0.1,
        alpha: float = 0.5,
        tau: float = 1.8,
        random_state: int = 42,
    ) -> None:
        self.n_ml_models = n_ml_models
        self.reg_c = reg_c
        self.alpha = alpha
        self.tau = tau
        self.random_state = random_state
        self.scaler_: Optional[StandardScaler] = None
        self.meta_clf_: Optional[LogisticRegression] = None
        self.res_mean_: float = 0.0
        self.res_std_: float = 1.0

    def _extract_ml_logits(self, X_stack: np.ndarray) -> np.ndarray:
        # Columns [2 : 2 + n_ml_models] are ml_logits from build_stacking_meta_features
        return X_stack[:, 2 : 2 + self.n_ml_models]

    def fit(self, X_stack: np.ndarray, y: np.ndarray) -> "ResidualStackingMetaLearner":
        ml_logits = self._extract_ml_logits(X_stack)
        self.scaler_ = StandardScaler()
        ml_scaled = self.scaler_.fit_transform(ml_logits)
        self.meta_clf_ = LogisticRegression(
            C=self.reg_c, max_iter=1000, random_state=self.random_state
        )
        self.meta_clf_.fit(ml_scaled, y)
        raw_res = self.meta_clf_.decision_function(ml_scaled)
        self.res_mean_ = float(np.mean(raw_res))
        self.res_std_ = float(np.std(raw_res)) + 1e-6
        return self

    def predict_proba(self, X_stack: np.ndarray) -> np.ndarray:
        assert self.scaler_ is not None and self.meta_clf_ is not None
        z_cnn = X_stack[:, 0]
        ml_scaled = self.scaler_.transform(self._extract_ml_logits(X_stack))
        z_res = (self.meta_clf_.decision_function(ml_scaled) - self.res_mean_) / self.res_std_
        gate = np.exp(-np.abs(z_cnn) / self.tau)
        p_out = np.clip(expit(z_cnn + self.alpha * gate * z_res), 1e-6, 1.0 - 1e-6)
        return np.column_stack([1.0 - p_out, p_out])


class XGBResidualStackingMetaLearner(BaseEstimator):
    """Fusion Model 3B: Gradient-boosted residual stacking initialized at CNN log-odds."""

    def __init__(
        self,
        n_estimators: int = 30,
        learning_rate: float = 0.02,
        max_depth: int = 2,
        tau: float = 2.0,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.tau = tau
        self.random_state = random_state
        self.xgb_: Optional[XGBClassifier] = None

    def _build_tree_features(self, X_stack: np.ndarray) -> np.ndarray:
        z_cnn = X_stack[:, 0]
        gate = np.exp(-np.abs(z_cnn) / self.tau).reshape(-1, 1)
        return np.hstack([X_stack[:, [0]], gate, X_stack[:, 2:]])

    def fit(self, X_stack: np.ndarray, y: np.ndarray) -> "XGBResidualStackingMetaLearner":
        base_margin = X_stack[:, 0]
        X_tree = self._build_tree_features(X_stack)
        self.xgb_ = XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            reg_alpha=1.0,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=self.random_state,
            n_jobs=-1,
        )
        self.xgb_.fit(X_tree, y, base_margin=base_margin)
        return self

    def predict_proba(self, X_stack: np.ndarray) -> np.ndarray:
        assert self.xgb_ is not None
        base_margin = X_stack[:, 0]
        X_tree = self._build_tree_features(X_stack)
        return self.xgb_.predict_proba(X_tree, base_margin=base_margin)


class GatedFeatureLevelFusion(BaseEstimator):
    """Fusion Model 4: Combines PCA-compressed CNN embeddings, clinical metadata, and Top-ML logits."""

    def __init__(
        self,
        emb_dim: int = 512,
        n_components: int = 8,
        reg_c: float = 0.02,
        alpha: float = 0.4,
        tau: float = 1.8,
        random_state: int = 42,
    ) -> None:
        self.emb_dim = emb_dim
        self.n_components = n_components
        self.reg_c = reg_c
        self.alpha = alpha
        self.tau = tau
        self.random_state = random_state
        self.emb_norm_: Optional[Normalizer] = None
        self.emb_pca_: Optional[PCA] = None
        self.aux_scaler_: Optional[StandardScaler] = None
        self.aux_clf_: Optional[LogisticRegression] = None
        self.z_mean_: float = 0.0
        self.z_std_: float = 1.0

    def _split_inputs(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Layout: [cnn_embeddings (emb_dim), cnn_logit (1), X_tabular + ml_logits (...)]
        emb = X[:, : self.emb_dim]
        z_cnn = X[:, self.emb_dim]
        tab_and_ml = X[:, self.emb_dim + 1 :]
        return emb, z_cnn, tab_and_ml

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GatedFeatureLevelFusion":
        emb, _z_cnn, tab_and_ml = self._split_inputs(X)
        self.emb_norm_ = Normalizer(norm="l2")
        emb_n = self.emb_norm_.fit_transform(emb)
        n_comp = min(self.n_components, emb_n.shape[0] - 1, emb_n.shape[1])
        self.emb_pca_ = PCA(n_components=n_comp, random_state=self.random_state)
        emb_red = self.emb_pca_.fit_transform(emb_n)

        aux = np.hstack([emb_red, tab_and_ml])
        self.aux_scaler_ = StandardScaler()
        aux_scaled = self.aux_scaler_.fit_transform(aux)

        self.aux_clf_ = LogisticRegression(
            C=self.reg_c, max_iter=1500, random_state=self.random_state
        )
        self.aux_clf_.fit(aux_scaled, y)
        raw_z = self.aux_clf_.decision_function(aux_scaled)
        self.z_mean_ = float(np.mean(raw_z))
        self.z_std_ = float(np.std(raw_z)) + 1e-6
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert (
            self.emb_norm_ is not None
            and self.emb_pca_ is not None
            and self.aux_scaler_ is not None
            and self.aux_clf_ is not None
        )
        emb, z_cnn, tab_and_ml = self._split_inputs(X)
        emb_red = self.emb_pca_.transform(self.emb_norm_.transform(emb))
        aux_scaled = self.aux_scaler_.transform(np.hstack([emb_red, tab_and_ml]))
        z_aux = (self.aux_clf_.decision_function(aux_scaled) - self.z_mean_) / self.z_std_
        gate = np.exp(-np.abs(z_cnn) / self.tau)
        p_out = np.clip(expit(z_cnn + self.alpha * gate * z_aux), 1e-6, 1.0 - 1e-6)
        return np.column_stack([1.0 - p_out, p_out])


class PrivilegedFeatureLevelFusion(BaseEstimator):
    """Alternative Feature-Level Fusion keeping CNN logit unscaled alongside scaled PCA+Meta+ML."""

    def __init__(
        self,
        emb_dim: int = 512,
        n_components: int = 8,
        aux_gamma: float = 0.1,
        reg_c: float = 0.5,
        random_state: int = 42,
    ) -> None:
        self.emb_dim = emb_dim
        self.n_components = n_components
        self.aux_gamma = aux_gamma
        self.reg_c = reg_c
        self.random_state = random_state
        self.emb_norm_: Optional[Normalizer] = None
        self.emb_pca_: Optional[PCA] = None
        self.aux_scaler_: Optional[StandardScaler] = None
        self.clf_: Optional[LogisticRegression] = None

    def _split_inputs(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        emb = X[:, : self.emb_dim]
        z_cnn = X[:, self.emb_dim]
        tab_and_ml = X[:, self.emb_dim + 1 :]
        return emb, z_cnn, tab_and_ml

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PrivilegedFeatureLevelFusion":
        emb, z_cnn, tab_and_ml = self._split_inputs(X)
        self.emb_norm_ = Normalizer(norm="l2")
        emb_n = self.emb_norm_.fit_transform(emb)
        n_comp = min(self.n_components, emb_n.shape[0] - 1, emb_n.shape[1])
        self.emb_pca_ = PCA(n_components=n_comp, random_state=self.random_state)
        emb_red = self.emb_pca_.fit_transform(emb_n)

        aux = np.hstack([emb_red, tab_and_ml])
        self.aux_scaler_ = StandardScaler()
        aux_scaled = self.aux_scaler_.fit_transform(aux)
        X_comb = np.column_stack([z_cnn, self.aux_gamma * aux_scaled])
        self.clf_ = LogisticRegression(C=self.reg_c, max_iter=1500, random_state=self.random_state)
        self.clf_.fit(X_comb, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert (
            self.emb_norm_ is not None
            and self.emb_pca_ is not None
            and self.aux_scaler_ is not None
            and self.clf_ is not None
        )
        emb, z_cnn, tab_and_ml = self._split_inputs(X)
        emb_red = self.emb_pca_.transform(self.emb_norm_.transform(emb))
        aux_scaled = self.aux_scaler_.transform(np.hstack([emb_red, tab_and_ml]))
        X_comb = np.column_stack([z_cnn, self.aux_gamma * aux_scaled])
        return self.clf_.predict_proba(X_comb)


# Backward-compatible alias if any external code imports FeatureLevelSplitTransformer
class FeatureLevelSplitTransformer(BaseEstimator, TransformerMixin):
    """Legacy transformer alias kept for compatibility."""

    def __init__(self, emb_dim: int = 512, n_components: int = 16, random_state: int = 42) -> None:
        self.emb_dim = emb_dim
        self.n_components = n_components
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "FeatureLevelSplitTransformer":
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return X


@dataclass
class FusionModelResult:
    """Trained checkpoint metadata for one of the 4 Hybrid Fusion models."""

    fusion_key: str
    display_name: str
    candidate_name: str
    family: str
    model: Any
    threshold: float
    ml_keys_order: List[str]
    cv_roc_auc: float
    cv_pr_auc: float
    cv_f1_05: float
    cv_f1_opt: float
    train_time_sec: float


@dataclass
class AllFusionsResult:
    """Container holding all 4 trained Hybrid Fusion models and validation CV records."""

    fusion_models: Dict[str, FusionModelResult]
    best_fusion_key: str
    selected_ml_keys: List[str]
    ml_validation_scores: List[Tuple[str, float]]
    cv_summary_rows: List[Dict[str, Any]]


def _build_late_inputs(
    ml_probs: Dict[str, np.ndarray],
    cnn_probs: np.ndarray,
    cnn_logits_margin: np.ndarray,
    ml_keys_order: List[str],
) -> np.ndarray:
    ml_mat = np.column_stack([np.asarray(ml_probs[k], dtype=np.float32) for k in ml_keys_order])
    ml_logits = _safe_logit(ml_mat)
    ml_mean_logit = _safe_logit(ml_mat.mean(axis=1, keepdims=True))
    cnn_l = np.asarray(cnn_logits_margin, dtype=np.float32).reshape(-1, 1)
    return np.hstack([cnn_l, ml_mean_logit, ml_logits]).astype(np.float32)


def _build_feature_level_inputs(
    cnn_embeddings: np.ndarray,
    X_tabular: np.ndarray,
    ml_probs: Dict[str, np.ndarray],
    cnn_probs: np.ndarray,
    cnn_logits_margin: np.ndarray,
    ml_keys_order: List[str],
) -> np.ndarray:
    ml_mat = np.column_stack([np.asarray(ml_probs[k], dtype=np.float32) for k in ml_keys_order])
    ml_logits = _safe_logit(ml_mat)
    cnn_l = np.asarray(cnn_logits_margin, dtype=np.float32).reshape(-1, 1)
    # Layout matches GatedFeatureLevelFusion & PrivilegedFeatureLevelFusion:
    # [cnn_embeddings (emb_dim), cnn_logit (1), X_tabular, ml_logits]
    return np.hstack([cnn_embeddings, cnn_l, X_tabular, ml_logits]).astype(np.float32)


def _evaluate_cv_candidate(
    estimator: Any,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
) -> Tuple[np.ndarray, float, float, float]:
    cv = StratifiedGroupKFold(n_splits=n_splits)
    oof_probs = np.zeros(len(y), dtype=np.float32)
    for tr_idx, va_idx in cv.split(X, y, groups=groups):
        fold_est = clone(estimator)
        fold_est.fit(X[tr_idx], y[tr_idx])
        oof_probs[va_idx] = fold_est.predict_proba(X[va_idx])[:, 1].astype(np.float32)

    auc = float(roc_auc_score(y, oof_probs))
    pr_auc = float(average_precision_score(y, oof_probs))
    f1 = float(f1_score(y, (oof_probs >= 0.5).astype(int), zero_division=0))
    return oof_probs, auc, pr_auc, f1


def _find_optimal_threshold(
    y_true: np.ndarray,
    oof_probs: np.ndarray,
    t_min: float = 0.25,
    t_max: float = 0.75,
    t_step: float = 0.01,
) -> Tuple[float, float]:
    best_t = 0.5
    best_f1 = float(f1_score(y_true, (oof_probs >= 0.5).astype(int), zero_division=0))
    for t in np.arange(t_min, t_max + 1e-9, t_step):
        score = float(f1_score(y_true, (oof_probs >= t).astype(int), zero_division=0))
        if score > best_f1 + 1e-6:
            best_f1 = score
            best_t = float(round(t, 2))
    return best_t, best_f1


def train_all_four_fusion_models(
    X_tab_val: np.ndarray,
    y_val: np.ndarray,
    patient_ids_val: np.ndarray,
    ml_probs_val: Dict[str, np.ndarray],
    cnn_probs_val: np.ndarray,
    cnn_logits_val: np.ndarray,
    cnn_embeddings_val: np.ndarray,
    fusion_cfg: Dict[str, Any],
    seed: int = 42,
    logger: Optional[logging.Logger] = None,
) -> AllFusionsResult:
    """Tune via validation CV and train all 4 distinct Hybrid ML + CNN Fusion models."""
    top_k = int(fusion_cfg.get("top_k_baselines", 4))
    cv_folds = int(fusion_cfg.get("cv_folds", 5))
    t_min = float(fusion_cfg.get("threshold_grid_min", 0.25))
    t_max = float(fusion_cfg.get("threshold_grid_max", 0.75))
    t_step = float(fusion_cfg.get("threshold_grid_step", 0.01))

    selected_ml_keys, ml_scores = select_top_ml_baselines(
        ml_probs_val, y_val, top_k=top_k, logger=logger
    )
    n_ml = len(selected_ml_keys)

    X_late = _build_late_inputs(ml_probs_val, cnn_probs_val, cnn_logits_val, selected_ml_keys)
    X_stack, _ = build_stacking_meta_features(
        ml_probs_val, cnn_probs_val, cnn_logits_val, selected_ml_keys
    )
    X_feat = _build_feature_level_inputs(
        cnn_embeddings_val,
        X_tab_val,
        ml_probs_val,
        cnn_probs_val,
        cnn_logits_val,
        selected_ml_keys,
    )

    emb_dim = cnn_embeddings_val.shape[1]

    family_specs: List[Tuple[str, str, np.ndarray, List[Tuple[str, Any]]]] = [
        (
            "late_fusion_blend",
            "late_fusion",
            X_late,
            [
                (f"Late Fusion Blend (w_cnn={w:.2f})", LateFusionCalibratedBlend(cnn_weight=w, reg_c=1.0))
                for w in [0.75, 0.85, 0.90, 0.95]
            ],
        ),
        (
            "gated_logit_fusion",
            "late_fusion",
            X_late,
            [
                (
                    f"Gated Logit Fusion (mean ML a={a:.1f}, tau={t:.1f})",
                    ConfidenceGatedLogitFusion(alpha=a, tau=t, use_per_model_weights=False),
                )
                for a, t in [(0.3, 1.5), (0.5, 1.5), (0.5, 2.0), (0.6, 2.5)]
            ]
            + [
                (
                    f"Gated Logit Fusion (weighted ML a={a:.1f}, tau={t:.1f})",
                    ConfidenceGatedLogitFusion(
                        alpha=a, tau=t, use_per_model_weights=True, reg_c=0.1
                    ),
                )
                for a, t in [(0.4, 1.5), (0.6, 2.0)]
            ],
        ),
        (
            "stacking_meta_fusion",
            "stacking",
            X_stack,
            [
                (
                    f"Residual Stacking (LogReg C={c}, a={a})",
                    ResidualStackingMetaLearner(
                        n_ml_models=n_ml,
                        reg_c=c,
                        alpha=a,
                        tau=1.8,
                        random_state=seed,
                    ),
                )
                for a in [0.25, 0.50, 0.75]
                for c in [0.05, 0.1, 0.25]
            ]
            + [
                (
                    f"Residual Stacking (XGB base_margin n={n_est}, lr={lr})",
                    XGBResidualStackingMetaLearner(
                        n_estimators=n_est,
                        learning_rate=lr,
                        max_depth=2,
                        tau=2.0,
                        random_state=seed,
                    ),
                )
                for n_est, lr in [(20, 0.02), (40, 0.02), (60, 0.02)]
            ],
        ),
        (
            "feature_level_fusion",
            "feature_level",
            X_feat,
            [
                (
                    f"Gated Feature Fusion (PCA-{nc}+Meta+TopML C={c}, a={a})",
                    GatedFeatureLevelFusion(
                        emb_dim=emb_dim,
                        n_components=nc,
                        reg_c=c,
                        alpha=a,
                        tau=1.8,
                        random_state=seed,
                    ),
                )
                for nc in [4, 8]
                for a in [0.25, 0.40, 0.55]
                for c in [0.02, 0.05]
            ]
            + [
                (
                    f"Privileged Feature Fusion (PCA-{nc}+Meta+TopML g={g})",
                    PrivilegedFeatureLevelFusion(
                        emb_dim=emb_dim,
                        n_components=nc,
                        aux_gamma=g,
                        reg_c=0.5,
                        random_state=seed,
                    ),
                )
                for nc, g in [(8, 0.05), (8, 0.10)]
            ],
        ),
    ]

    if logger is not None:
        cnn_val_auc = float(roc_auc_score(y_val, cnn_probs_val))
        cnn_val_f1 = float(f1_score(y_val, (cnn_probs_val >= 0.5).astype(int), zero_division=0))
        logger.info(
            "Validation out-of-sample CNN reference: ROC-AUC=%.4f | F1@0.5=%.4f",
            cnn_val_auc,
            cnn_val_f1,
        )

    cv_rows: List[Dict[str, Any]] = []
    trained_fusions: Dict[str, FusionModelResult] = {}
    best_overall_key = ""
    best_overall_score = -1.0

    for fusion_key, family, X_cand, candidates in family_specs:
        best_cand = None
        best_cand_score = -1.0

        if logger is not None:
            logger.info("--- Tuning %s (%s) ---", FUSION_DISPLAY_NAMES[fusion_key], fusion_key)

        for cand_name, estimator in candidates:
            oof_probs, auc, pr_auc, f1_05 = _evaluate_cv_candidate(
                estimator, X_cand, y_val, patient_ids_val, n_splits=cv_folds
            )
            opt_t, opt_f1 = _find_optimal_threshold(y_val, oof_probs, t_min, t_max, t_step)
            acc_05 = float(((oof_probs >= 0.5).astype(int) == y_val).mean())
            acc_opt = float(((oof_probs >= opt_t).astype(int) == y_val).mean())
            rank_score = auc + 0.15 * pr_auc + 0.10 * f1_05

            cv_rows.append(
                {
                    "fusion_key": fusion_key,
                    "candidate": cand_name,
                    "family": family,
                    "cv_roc_auc": auc,
                    "cv_pr_auc": pr_auc,
                    "cv_accuracy_05": acc_05,
                    "cv_f1_05": f1_05,
                    "cv_opt_threshold": opt_t,
                    "cv_f1_opt": opt_f1,
                    "cv_accuracy_opt": acc_opt,
                }
            )

            if logger is not None:
                logger.info(
                    "  %-56s | AUC=%.4f | PR-AUC=%.4f | Acc@0.5=%.4f | F1@0.5=%.4f | F1@%.2f=%.4f",
                    cand_name,
                    auc,
                    pr_auc,
                    acc_05,
                    f1_05,
                    opt_t,
                    opt_f1,
                )

            if rank_score > best_cand_score:
                best_cand_score = rank_score
                best_cand = (cand_name, estimator, opt_t, auc, pr_auc, f1_05, opt_f1)

        assert best_cand is not None
        cand_name, best_est, opt_t, auc, pr_auc, f1_05, opt_f1 = best_cand

        t0 = time.perf_counter()
        fitted_model = clone(best_est)
        fitted_model.fit(X_cand, y_val)
        fit_time = time.perf_counter() - t0

        trained_fusions[fusion_key] = FusionModelResult(
            fusion_key=fusion_key,
            display_name=FUSION_DISPLAY_NAMES[fusion_key],
            candidate_name=cand_name,
            family=family,
            model=fitted_model,
            threshold=opt_t,
            ml_keys_order=list(selected_ml_keys),
            cv_roc_auc=auc,
            cv_pr_auc=pr_auc,
            cv_f1_05=f1_05,
            cv_f1_opt=opt_f1,
            train_time_sec=fit_time,
        )

        if best_cand_score > best_overall_score:
            best_overall_score = best_cand_score
            best_overall_key = fusion_key

        if logger is not None:
            logger.info(
                "  >> Best for %s: %s (AUC=%.4f, t=%.2f, fit=%.3fs)",
                fusion_key,
                cand_name,
                auc,
                opt_t,
                fit_time,
            )

    return AllFusionsResult(
        fusion_models=trained_fusions,
        best_fusion_key=best_overall_key,
        selected_ml_keys=selected_ml_keys,
        ml_validation_scores=ml_scores,
        cv_summary_rows=cv_rows,
    )


def predict_hybrid_fusion(
    fusion_bundle: Dict[str, Any],
    X_tab: np.ndarray,
    ml_probs: Dict[str, np.ndarray],
    cnn_probs: np.ndarray,
    cnn_logits_margin: np.ndarray,
    cnn_embeddings: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    """Run inference using a trained hybrid fusion bundle."""
    family = fusion_bundle["family"]
    model = fusion_bundle["model"]
    ml_keys_order = fusion_bundle["ml_keys_order"]

    if family == "late_fusion":
        X_in = _build_late_inputs(ml_probs, cnn_probs, cnn_logits_margin, ml_keys_order)
    elif family == "stacking":
        X_in, _ = build_stacking_meta_features(
            ml_probs, cnn_probs, cnn_logits_margin, ml_keys_order
        )
    elif family == "feature_level":
        if cnn_embeddings is None:
            raise ValueError("cnn_embeddings is required for feature_level fusion inference")
        X_in = _build_feature_level_inputs(
            cnn_embeddings, X_tab, ml_probs, cnn_probs, cnn_logits_margin, ml_keys_order
        )
    else:
        raise ValueError(f"Unknown fusion family: {family}")

    t0 = time.perf_counter()
    probs = model.predict_proba(X_in)[:, 1].astype(np.float32)
    infer_time = time.perf_counter() - t0
    return probs, infer_time


def _bundle_from_result(
    res: FusionModelResult,
    preprocessing_state: Dict[str, Any],
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "fusion_key": res.fusion_key,
        "display_name": res.display_name,
        "candidate_name": res.candidate_name,
        "family": res.family,
        "model": res.model,
        "threshold": res.threshold,
        "ml_keys_order": res.ml_keys_order,
        "cv_roc_auc": res.cv_roc_auc,
        "cv_pr_auc": res.cv_pr_auc,
        "cv_f1_05": res.cv_f1_05,
        "cv_f1_opt": res.cv_f1_opt,
        "train_time_sec": res.train_time_sec,
        "preprocessing_state": preprocessing_state,
        "extra_metadata": extra_metadata or {},
    }


def save_all_fusion_checkpoints(
    all_result: AllFusionsResult,
    preprocessing_state: Dict[str, Any],
    fusion_dir: Path,
    best_checkpoint_path: Path,
    final_dir: Path,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """Save all 4 trained fusion models plus the best overall fusion bundle."""
    fusion_dir.mkdir(parents=True, exist_ok=True)
    best_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    final_dir.mkdir(parents=True, exist_ok=True)

    manifest_entries: Dict[str, Any] = {}
    for fusion_key, res in all_result.fusion_models.items():
        bundle = _bundle_from_result(res, preprocessing_state, extra_metadata)
        ckpt_path = fusion_dir / f"{fusion_key}.joblib"
        joblib.dump(bundle, ckpt_path)
        manifest_entries[fusion_key] = {
            "display_name": res.display_name,
            "candidate_name": res.candidate_name,
            "family": res.family,
            "threshold": res.threshold,
            "cv_roc_auc": res.cv_roc_auc,
            "cv_pr_auc": res.cv_pr_auc,
            "train_time_sec": res.train_time_sec,
            "ml_keys_order": res.ml_keys_order,
            "checkpoint": str(ckpt_path),
        }

    best_bundle = _bundle_from_result(
        all_result.fusion_models[all_result.best_fusion_key],
        preprocessing_state,
        extra_metadata,
    )
    joblib.dump(best_bundle, best_checkpoint_path)
    joblib.dump(best_bundle, final_dir / "hybrid_fusion_model.joblib")

    with (fusion_dir / "fusion_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "best_fusion_key": all_result.best_fusion_key,
                "selected_ml_keys": all_result.selected_ml_keys,
                "ml_validation_scores": [
                    {"model": k, "val_roc_auc": s} for k, s in all_result.ml_validation_scores
                ],
                "fusion_models": manifest_entries,
            },
            handle,
            indent=2,
        )


def load_all_fusion_checkpoints(fusion_dir: Path) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """Load all 4 saved fusion model bundles and their manifest."""
    manifest_path = fusion_dir / "fusion_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Fusion manifest not found: {manifest_path}")
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)

    bundles: Dict[str, Dict[str, Any]] = {}
    for fusion_key in manifest["fusion_models"].keys():
        ckpt_path = fusion_dir / f"{fusion_key}.joblib"
        bundles[fusion_key] = joblib.load(ckpt_path)
    return bundles, manifest


def load_hybrid_fusion_checkpoint(checkpoint_path: Path) -> Dict[str, Any]:
    """Load a single saved hybrid fusion bundle."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Hybrid fusion checkpoint not found: {checkpoint_path}")
    return joblib.load(checkpoint_path)
