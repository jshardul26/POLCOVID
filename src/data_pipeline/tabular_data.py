"""Leakage-free clinical tabular dataset loading and preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd


@dataclass
class TabularSplits:
    """Container for leakage-free train, validation, and test tabular data."""

    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    feature_names: List[str]
    preprocessing_state: Dict[str, Any]


def _attach_unique_patient_id(df: pd.DataFrame, patient_col: str) -> pd.DataFrame:
    """Ensure composite (hospital_id, patient_id) key exists because POLCOVID patient_id is per-hospital."""
    out = df.copy()
    if "unique_patient_id" not in out.columns:
        if "hospital_id" in out.columns and patient_col in out.columns:
            out["unique_patient_id"] = (
                out["hospital_id"].astype(str) + "_" + out[patient_col].astype(str)
            )
        else:
            out["unique_patient_id"] = out[patient_col].astype(str)
    return out


def _validate_patient_disjointness(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    patient_col: str,
) -> None:
    """Assert zero patient overlap across train, validation, and test splits."""
    key_col = "unique_patient_id" if "unique_patient_id" in train_df.columns else patient_col
    tr_p = set(train_df[key_col].dropna().unique())
    va_p = set(val_df[key_col].dropna().unique())
    te_p = set(test_df[key_col].dropna().unique())

    if tr_p & va_p:
        raise AssertionError(f"Patient leakage between train and val: {len(tr_p & va_p)} patients")
    if tr_p & te_p:
        raise AssertionError(f"Patient leakage between train and test: {len(tr_p & te_p)} patients")
    if va_p & te_p:
        raise AssertionError(f"Patient leakage between val and test: {len(va_p & te_p)} patients")


def fit_transform_metadata(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    categorical_columns: List[str],
    numerical_columns: List[str],
    missing_columns: List[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], Dict[str, Any]]:
    """Fit imputation, standardization, and one-hot encoding strictly on train_df."""
    tr = train_df.copy()
    va = val_df.copy()
    te = test_df.copy()

    for df in (tr, va, te):
        for col in categorical_columns:
            df[col] = df[col].fillna("Unknown").astype(str)
        for col in numerical_columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        for col in missing_columns:
            if col not in df.columns:
                df[col] = 0
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(np.float32)

    numeric_stats: Dict[str, Dict[str, float]] = {}
    for col in numerical_columns:
        mean = float(tr[col].mean())
        std = float(tr[col].std())
        if np.isnan(mean):
            mean = 0.0
        if np.isnan(std) or std == 0.0:
            std = 1.0
        numeric_stats[col] = {"mean": mean, "std": std}
        for df in (tr, va, te):
            df[col] = ((df[col].fillna(mean) - mean) / std).astype(np.float32)

    categories_map: Dict[str, List[str]] = {}
    feature_names: List[str] = []
    for col in categorical_columns:
        cats = sorted(tr[col].astype(str).unique().tolist())
        categories_map[col] = cats
        for cat in cats:
            enc_col = f"{col}_{cat}"
            for df in (tr, va, te):
                df[enc_col] = (df[col] == cat).astype(np.float32)
            feature_names.append(enc_col)

    feature_names.extend(numerical_columns)
    feature_names.extend(missing_columns)

    state = {
        "categorical_columns": list(categorical_columns),
        "numerical_columns": list(numerical_columns),
        "missing_columns": list(missing_columns),
        "numeric_stats": numeric_stats,
        "categories_map": categories_map,
        "feature_names": feature_names,
    }

    return (
        tr[feature_names].to_numpy(dtype=np.float32),
        va[feature_names].to_numpy(dtype=np.float32),
        te[feature_names].to_numpy(dtype=np.float32),
        feature_names,
        state,
    )


def transform_metadata_with_state(
    df: pd.DataFrame,
    state: Dict[str, Any],
) -> np.ndarray:
    """Transform a new metadata dataframe using previously fitted preprocessing_state."""
    frame = df.copy()
    for col in state["categorical_columns"]:
        if col not in frame.columns:
            frame[col] = "Unknown"
        frame[col] = frame[col].fillna("Unknown").astype(str)

    for col in state["numerical_columns"]:
        if col not in frame.columns:
            frame[col] = np.nan
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
        stats = state["numeric_stats"][col]
        frame[col] = ((frame[col].fillna(stats["mean"]) - stats["mean"]) / stats["std"]).astype(
            np.float32
        )

    for col in state["missing_columns"]:
        if col not in frame.columns:
            frame[col] = 0
        frame[col] = pd.to_numeric(frame[col], errors="coerce").fillna(0).astype(np.float32)

    for col, cats in state["categories_map"].items():
        for cat in cats:
            enc_col = f"{col}_{cat}"
            frame[enc_col] = (frame[col] == cat).astype(np.float32)

    return frame[state["feature_names"]].to_numpy(dtype=np.float32)


def load_tabular_splits(
    train_path: Path,
    val_path: Path,
    test_path: Path,
    data_cfg: Dict[str, Any],
) -> TabularSplits:
    """Load CSV splits, verify patient disjointness & leakage exclusion, and encode features."""
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    patient_col = data_cfg["patient_id_column"]
    target_col = data_cfg["target_column"]
    train_df = _attach_unique_patient_id(train_df, patient_col)
    val_df = _attach_unique_patient_id(val_df, patient_col)
    test_df = _attach_unique_patient_id(test_df, patient_col)
    _validate_patient_disjointness(train_df, val_df, test_df, patient_col)

    categorical_cols = list(data_cfg["categorical_columns"])
    numerical_cols = list(data_cfg["numerical_columns"])
    missing_cols = list(data_cfg["missing_columns"])
    excluded = set(data_cfg.get("excluded_leakage_columns", []))

    requested_raw = set(categorical_cols + numerical_cols + missing_cols)
    leaked = requested_raw & excluded
    if leaked:
        raise ValueError(f"Leakage-prone columns requested as features: {sorted(leaked)}")

    X_train, X_val, X_test, feature_names, state = fit_transform_metadata(
        train_df,
        val_df,
        test_df,
        categorical_cols,
        numerical_cols,
        missing_cols,
    )

    y_train = train_df[target_col].to_numpy(dtype=np.int64)
    y_val = val_df[target_col].to_numpy(dtype=np.int64)
    y_test = test_df[target_col].to_numpy(dtype=np.int64)

    return TabularSplits(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        feature_names=feature_names,
        preprocessing_state=state,
    )
