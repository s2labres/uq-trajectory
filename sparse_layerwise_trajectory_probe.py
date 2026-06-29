"""
Sparse Layerwise Trajectory Probe

Probe architecture:

  Elastic-net / L1 logistic regression on **flattened layerwise trajectory
  curves** extracted from raw activations (.pt files).

  Each example is converted from an activation tensor L x H into an L x 11
  tensor of geometric curve channels.  The probe matrix is:

    trajectory features (11 channels x L layers)
    + MSP x trajectory interactions

  No explicit feature selection — L1 / elastic-net regularisation performs
  implicit selection.

Trajectory channels (11):

    update_norm_over_mean
        Layer update magnitude relative to the mean across all layers.
        Highlights which layers contribute disproportionately large steps.

    cumulative_path_fraction
        Fraction of total path length traversed up to each layer.
        Reveals whether the model front-loads or back-loads its computation.

    consecutive_cosine
        Cosine similarity between consecutive layer updates.
        High values = smooth trajectory; low/negative = abrupt direction changes.

    curvature
        1 - consecutive_cosine. Measures how sharply the trajectory bends
        at each layer.

    update_state_alignment
        Cosine between the current layer's update and the cumulative state
        so far. Positive = reinforcing prior computation; negative = conflicting.

    dir_to_final
        Cosine between the cumulative state at each layer and the final
        cumulative state. Tracks convergence toward the eventual answer.

    update_to_final
        Cosine between each layer's update and the final cumulative state.
        Measures whether individual layers push toward or away from the answer.

    signed_final_support
        Projection of each layer's update onto the final-state direction,
        normalised by update norm. Positive = supporting; negative = opposing.

    contradictory_support
        Clipped negative component of signed_final_support.
        Captures layers that actively work against the final answer.

    orthogonal_mass_fraction
        Fraction of each update's energy orthogonal to the final-state
        direction. High values = the layer does work unrelated to the answer.

    cumulative_coherence
        Ratio of cumulative displacement norm to cumulative path length.
        Measures how efficiently the trajectory progresses (1 = straight line,
        0 = fully self-cancelling).

Two evaluation modes:

  pooled_loo (default)
      Train on N-1 datasets pooled, test on held-out dataset.

  single_source
      Train on one dataset, test on all others individually.

Output files:
  sparse_layerwise_probe_pooled_loo.json
  sparse_layerwise_probe_single_source.json
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import re
import sys
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Shared utilities
_PREPARE_DIR = str(Path(__file__).resolve().parent.parent / "prepare")
if _PREPARE_DIR not in sys.path:
    sys.path.insert(0, _PREPARE_DIR)
from shared_probe_utils import (
    MODELS,
    N_PERMUTATIONS,
    setup_logging as _setup_logging,
    close_logging,
    set_seed,
    compute_aurc,
    compute_aurc_from_error_prob,
    permutation_test_against_msp,
)


def setup_logging(log_dir: Path, tag: str) -> Path:
    return _setup_logging(log_dir, tag, prefix="sparse_layerwise_probe")


# PATHS & CONSTANTS

GEOMETRY_PROBES_DIR = Path(__file__).resolve().parent
ACTIVATIONS_DIR = GEOMETRY_PROBES_DIR.parent / "activations"

DATASETS = [
    "mmlu_10k",
    "cosmosqa_10k",
    "hellaswag_10k",
    "halu_dialogue",
    "halu_summarization",
]

CONFIG_KEY = "base_icl0"

EPS = 1e-10
RANDOM_STATE = 42

# Elastic-net / L1 grid (same as the notebook)
SPARSE_LAYERWISE_GRID = [
    {"penalty": "l1", "C": C, "l1_ratio": None}
    for C in [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
] + [
    {"penalty": "elasticnet", "C": C, "l1_ratio": l1_ratio}
    for C in [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
    for l1_ratio in [0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
]

LAYERWISE_INTERACTION_CHANNELS = {
    "update_norm_over_mean",
    "cumulative_path_fraction",
    "consecutive_cosine",
    "curvature",
    "update_state_alignment",
    "dir_to_final",
    "update_to_final",
    "signed_final_support",
    "contradictory_support",
    "orthogonal_mass_fraction",
    "cumulative_coherence",
}

# If activation files have varying layer counts, resample to this.
# None = use native layer count.
TARGET_LAYERS = None

# CURVE EXTRACTION

def to_numpy_activation(value: Any) -> np.ndarray:
    import torch
    if torch.is_tensor(value):
        arr = value.detach().cpu().float().numpy()
    else:
        arr = np.asarray(value, dtype=np.float32)
    arr = np.squeeze(arr)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"Expected activation shape L x H, got {arr.shape}")
    return arr.astype(np.float32, copy=False)


def safe_cosine_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    num = np.sum(a * b, axis=1)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return np.clip(num / (den + EPS), -1.0, 1.0)


def safe_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p) - np.log1p(-p)


def resample_curve(curve: np.ndarray, target_layers: int | None) -> np.ndarray:
    if target_layers is None or curve.shape[0] == target_layers:
        return curve.astype(np.float32, copy=False)
    old_x = np.linspace(0.0, 1.0, curve.shape[0])
    new_x = np.linspace(0.0, 1.0, int(target_layers))
    cols = [np.interp(new_x, old_x, curve[:, j]) for j in range(curve.shape[1])]
    return np.stack(cols, axis=1).astype(np.float32)


def extract_layerwise_curves(
    acts: np.ndarray, target_layers: int | None = None,
) -> tuple[np.ndarray, list[str]]:
    acts = np.asarray(acts, dtype=np.float32)
    L, _ = acts.shape
    norms = np.linalg.norm(acts, axis=1).astype(np.float64)
    mean_norm = float(norms.mean())
    total_norm = float(norms.sum())

    cumulative = np.cumsum(acts.astype(np.float64), axis=0)
    cumulative_norms = np.linalg.norm(cumulative, axis=1)
    path_so_far = np.cumsum(norms)
    coherence = cumulative_norms / (path_so_far + EPS)

    if L > 1:
        cos_prev = safe_cosine_rows(acts[:-1], acts[1:])
        consecutive_cosine = np.concatenate([[1.0], cos_prev])
        curvature = np.concatenate([[0.0], 1.0 - cos_prev])
        update_state_alignment = np.zeros(L, dtype=np.float64)
        update_state_alignment[1:] = safe_cosine_rows(acts[1:], cumulative[:-1])
    else:
        consecutive_cosine = np.ones(L, dtype=np.float64)
        curvature = np.zeros(L, dtype=np.float64)
        update_state_alignment = np.zeros(L, dtype=np.float64)

    final_state = cumulative[-1]
    final_norm = float(np.linalg.norm(final_state))
    final_unit = final_state / (final_norm + EPS)

    repeated_final = np.repeat(final_state[None, :], L, axis=0)
    dir_to_final = safe_cosine_rows(cumulative, repeated_final)
    update_to_final = safe_cosine_rows(acts, repeated_final)

    proj = acts.astype(np.float64) @ final_unit
    signed_support = proj / (norms + EPS)
    contradictory_support = np.clip(-signed_support, 0.0, None)
    orthogonal = np.sqrt(np.clip(norms ** 2 - proj ** 2, 0.0, None)) / (norms + EPS)

    curve_names = [
        "update_norm_over_mean",
        "cumulative_path_fraction",
        "consecutive_cosine",
        "curvature",
        "update_state_alignment",
        "dir_to_final",
        "update_to_final",
        "signed_final_support",
        "contradictory_support",
        "orthogonal_mass_fraction",
        "cumulative_coherence",
    ]
    curve = np.stack(
        [
            norms / (mean_norm + EPS),
            path_so_far / (total_norm + EPS),
            consecutive_cosine,
            curvature,
            update_state_alignment,
            dir_to_final,
            update_to_final,
            signed_support,
            contradictory_support,
            orthogonal,
            coherence,
        ],
        axis=1,
    )
    curve = np.nan_to_num(curve, nan=0.0, posinf=0.0, neginf=0.0)
    return resample_curve(curve, target_layers), curve_names


# DATA LOADING

def activation_path(model_dir: Path, model_name: str, dataset: str) -> Path:
    return model_dir / f"{model_name}_{dataset}_{CONFIG_KEY}_activations.pt"


def labels_path(model_dir: Path, model_name: str, dataset: str) -> Path:
    return model_dir / "labels" / f"labels_{model_name}_{dataset}_{CONFIG_KEY}.json"


def infer_datasets(model_dir: Path, model_name: str) -> list[str]:
    if not model_dir.exists():
        return []
    pattern = re.compile(
        rf"^{re.escape(model_name)}_(.+)_{re.escape(CONFIG_KEY)}_activations\.pt$"
    )
    datasets = []
    for path in sorted(model_dir.glob(f"*_{CONFIG_KEY}_activations.pt")):
        match = pattern.match(path.name)
        if match:
            datasets.append(match.group(1))
    return datasets


def load_labels(labels_file: Path) -> dict[str, Any]:
    with labels_file.open() as f:
        obj = json.load(f)
    if "per_sample" not in obj:
        raise ValueError(f"Expected `per_sample` in {labels_file}")
    return obj["per_sample"]


def load_splits(model_name: str) -> dict[str, dict[str, set[str]]]:
    splits_file = ACTIVATIONS_DIR / model_name / "unified_splits.pkl"
    if not splits_file.exists():
        raise FileNotFoundError(f"unified_splits.pkl not found at {splits_file}")
    with splits_file.open("rb") as f:
        loaded = pickle.load(f)
    return {
        dataset: {k: {str(x) for x in ids} for k, ids in split_dict.items()}
        for dataset, split_dict in loaded.items()
    }


@dataclass
class CurveDataset:
    dataset: str
    ids: np.ndarray
    y_err: np.ndarray
    curves: np.ndarray        # N x L x K
    curve_names: list[str]
    msp: np.ndarray           # N
    logits: list[np.ndarray | None]


def load_curve_dataset(
    model_dir: Path,
    model_name: str,
    dataset: str,
    max_samples: int | None = None,
) -> CurveDataset:
    import torch

    act_file = activation_path(model_dir, model_name, dataset)
    lab_file = labels_path(model_dir, model_name, dataset)
    if not act_file.exists():
        raise FileNotFoundError(act_file)
    if not lab_file.exists():
        raise FileNotFoundError(lab_file)

    print(f"  [{dataset}] loading activations")
    act_data = torch.load(act_file, map_location="cpu", weights_only=False)
    outputs = (
        act_data["outputs"]
        if isinstance(act_data, dict) and "outputs" in act_data
        else act_data
    )
    act_lookup = {str(item["id"]): item for item in outputs}
    labels = load_labels(lab_file)

    curves, msps, logits_list = [], [], []
    y_err, ids = [], []
    curve_names = None

    for sample_id, label_info in labels.items():
        sample_id = str(sample_id)
        if sample_id not in act_lookup:
            continue
        label_entry = label_info.get(CONFIG_KEY, {})
        probs = label_entry.get("probs", [])
        correct = label_entry.get("correct")
        raw_logits = label_entry.get("logits")
        if not probs or correct is None:
            continue

        item = act_lookup[sample_id]
        acts = to_numpy_activation(item["activations"])
        curve, names = extract_layerwise_curves(acts, TARGET_LAYERS)
        if curve_names is None:
            curve_names = names

        p = np.asarray(probs, dtype=float)
        p = p[np.isfinite(p)]
        p = p[p > 0]
        if len(p) == 0:
            p = np.array([0.25, 0.25, 0.25, 0.25], dtype=float)
        p = p / max(float(p.sum()), EPS)
        msp_val = float(np.max(p))

        curves.append(curve)
        msps.append(msp_val)
        logits_list.append(raw_logits)
        y_err.append(0 if bool(correct) else 1)
        ids.append(sample_id)

        if max_samples is not None and len(ids) >= int(max_samples):
            break

    if not curves:
        raise RuntimeError(f"No usable samples loaded for {dataset}")

    # Resample if variable layer counts
    first_L = curves[0].shape[0]
    if any(c.shape[0] != first_L for c in curves):
        curves = [resample_curve(c, first_L) for c in curves]

    print(
        f"  [{dataset}] loaded {len(ids)} examples, "
        f"curves=({len(ids)}, {curves[0].shape[0]}, {curves[0].shape[1]}), "
        f"error_rate={np.mean(y_err):.3f}"
    )
    return CurveDataset(
        dataset=dataset,
        ids=np.asarray(ids, dtype=object),
        y_err=np.asarray(y_err, dtype=np.int64),
        curves=np.stack(curves).astype(np.float32),
        curve_names=list(curve_names or []),
        msp=np.asarray(msps, dtype=np.float32),
        logits=logits_list,
    )


def masks_from_splits(
    ids: np.ndarray, splits: dict[str, set[str]],
) -> dict[str, np.ndarray]:
    ids_str = np.asarray([str(x) for x in ids], dtype=object)
    return {
        "train": np.array([x in splits["train_ids"] for x in ids_str], dtype=bool),
        "val": np.array([x in splits["val_ids"] for x in ids_str], dtype=bool),
        "test": np.array([x in splits["test_ids"] for x in ids_str], dtype=bool),
    }


# PROBE MATRIX

def clean_feature_name(name: str) -> str:
    return re.sub(r"[^0-9a-zA-Z_]+", "_", str(name)).strip("_")


def flatten_layerwise_features(
    curves: np.ndarray, curve_names: list[str],
) -> pd.DataFrame:
    curves = np.asarray(curves, dtype=np.float32)
    if curves.ndim != 3:
        raise ValueError(f"Expected N x L x K, got {curves.shape}")
    n, L, K = curves.shape
    if len(curve_names) != K:
        curve_names = [f"curve_{j}" for j in range(K)]

    width = max(2, len(str(max(L - 1, 0))))
    columns, arrays = [], []
    for j, raw_name in enumerate(curve_names):
        name = clean_feature_name(raw_name)
        for layer in range(L):
            columns.append(f"traj__{name}__layer_{layer:0{width}d}")
            arrays.append(curves[:, layer, j])

    x = np.stack(arrays, axis=1).astype(np.float32)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return pd.DataFrame(x, columns=columns)


def is_layerwise_interaction_candidate(feature_name: str) -> bool:
    parts = feature_name.split("__")
    if len(parts) < 3 or parts[0] != "traj":
        return False
    return parts[1] in LAYERWISE_INTERACTION_CHANNELS


def msp_array(msp: np.ndarray) -> np.ndarray:
    msp = np.asarray(msp, dtype=float)
    if np.isfinite(msp).any():
        fill = float(np.nanmedian(msp[np.isfinite(msp)]))
    else:
        fill = 0.0
    return np.nan_to_num(msp, nan=fill, posinf=fill, neginf=fill).astype(np.float32)


def build_layerwise_probe_frame(
    curves: np.ndarray,
    curve_names: list[str],
    msp: np.ndarray,
) -> pd.DataFrame:
    layerwise = flatten_layerwise_features(curves, curve_names).reset_index(drop=True)
    msp_clean = msp_array(msp)
    interaction_cols = [
        c for c in layerwise.columns if is_layerwise_interaction_candidate(c)
    ]
    interaction_data = layerwise[interaction_cols].to_numpy(np.float32) * msp_clean[:, None]
    interaction_names = [f"msp_x__{c}" for c in interaction_cols]
    interactions = pd.DataFrame(interaction_data, columns=interaction_names)
    return pd.concat([layerwise, interactions], axis=1)


# EVALUATION METRICS

def selective_risk_curve(
    y_true, confidence,
) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(pd.Series(y_true).astype(int))
    c = np.asarray(pd.Series(confidence), dtype=float)
    mask = np.isfinite(y) & np.isfinite(c)
    y, c = y[mask], c[mask]
    if len(y) == 0:
        return np.array([], dtype=float), np.array([], dtype=float)
    order = np.argsort(-c, kind="mergesort")
    sorted_err = y[order]
    coverage = np.arange(1, len(sorted_err) + 1, dtype=float) / len(sorted_err)
    selective_risk = np.cumsum(sorted_err) / np.arange(1, len(sorted_err) + 1)
    return coverage, selective_risk


def _compute_aurc_yt(y_true, confidence) -> float:
    _, sr = selective_risk_curve(y_true, confidence)
    return float(sr.mean()) if len(sr) else float("nan")


def compute_aurc_star(y_true) -> float:
    y = np.asarray(pd.Series(y_true).astype(int))
    y = y[np.isfinite(y)]
    if len(y) == 0:
        return float("nan")
    sorted_err = np.sort(y)
    selective_risk = np.cumsum(sorted_err) / np.arange(1, len(sorted_err) + 1)
    return float(selective_risk.mean())


def compute_eaurc(y_true, confidence) -> float:
    aurc = _compute_aurc_yt(y_true, confidence)
    aurc_star = compute_aurc_star(y_true)
    if np.isnan(aurc) or np.isnan(aurc_star):
        return float("nan")
    return aurc - aurc_star


def compute_partial_aurc(
    y_true, confidence, min_coverage: float = 0.95,
) -> float:
    coverage, sr = selective_risk_curve(y_true, confidence)
    if len(sr) == 0:
        return float("nan")
    start = int(np.searchsorted(coverage, min_coverage, side="left"))
    start = min(max(start, 0), len(sr) - 1)
    return float(sr[start:].mean())


def safe_auroc(y_true, scores) -> float:
    y = np.asarray(pd.Series(y_true).astype(int))
    s = np.asarray(pd.Series(scores), dtype=float)
    mask = np.isfinite(y) & np.isfinite(s)
    y, s = y[mask], s[mask]
    if len(y) == 0 or len(np.unique(y)) < 2 or len(np.unique(s)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def evaluate_error_scores(y_true, err_prob) -> dict[str, float]:
    err_prob = np.clip(np.asarray(err_prob, dtype=float), 1e-6, 1 - 1e-6)
    confidence = 1.0 - err_prob
    return {
        "aurc": _compute_aurc_yt(y_true, confidence),
        "eaurc": compute_eaurc(y_true, confidence),
        "paurc_90": compute_partial_aurc(y_true, confidence, 0.90),
        "paurc_95": compute_partial_aurc(y_true, confidence, 0.95),
        "paurc_99": compute_partial_aurc(y_true, confidence, 0.99),
        "auroc": safe_auroc(y_true, err_prob),
    }


def model_selection_objective(metrics: dict) -> tuple:
    auroc = metrics.get("auroc", float("nan"))
    auroc_term = float("inf") if pd.isna(auroc) else -float(auroc)
    return (
        float(metrics["aurc"]),
        float(metrics["paurc_95"]),
        float(metrics["paurc_99"]),
        auroc_term,
    )


# SPARSE PROBE: FIT, SELECT, PREDICT

def fit_feature_transform(
    frame: pd.DataFrame,
) -> tuple[np.ndarray, list[str], pd.Series, StandardScaler]:
    columns = list(frame.columns)
    med = frame.median(numeric_only=True).reindex(columns).fillna(0.0)
    x = frame[columns].fillna(med).to_numpy(float)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    scaler = StandardScaler().fit(x)
    return scaler.transform(x).astype(np.float32), columns, med, scaler


def apply_feature_transform(
    frame: pd.DataFrame,
    columns: list[str],
    med: pd.Series,
    scaler: StandardScaler,
) -> np.ndarray:
    x = frame.reindex(columns=columns).fillna(med).to_numpy(float)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return scaler.transform(x).astype(np.float32)


def make_sparse_logistic(cfg: dict[str, Any]) -> LogisticRegression:
    kwargs = dict(
        C=float(cfg["C"]),
        penalty=cfg["penalty"],
        solver="saga",
        max_iter=8000,
        tol=1e-3,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    if cfg["penalty"] == "elasticnet":
        kwargs["l1_ratio"] = float(cfg["l1_ratio"])
    return LogisticRegression(**kwargs)


def fit_sparse_probe_with_config(
    frame: pd.DataFrame, y: np.ndarray, cfg: dict[str, Any],
) -> dict[str, Any]:
    x, columns, med, scaler = fit_feature_transform(frame)
    clf = make_sparse_logistic(cfg)
    clf.fit(x, np.asarray(y, dtype=int))
    return {
        "clf": clf, "columns": columns, "med": med,
        "scaler": scaler, "cfg": dict(cfg),
    }


def predict_sparse_probe(
    bundle: dict[str, Any], frame: pd.DataFrame,
) -> np.ndarray:
    x = apply_feature_transform(
        frame, bundle["columns"], bundle["med"], bundle["scaler"],
    )
    return bundle["clf"].predict_proba(x)[:, 1]


def coefficient_table(
    bundle: dict[str, Any], top_k: int | None = None,
) -> pd.DataFrame:
    coef = bundle["clf"].coef_.ravel()
    tab = pd.DataFrame({"feature": bundle["columns"], "coefficient": coef})
    tab["abs_coefficient"] = tab["coefficient"].abs()
    tab = tab.sort_values("abs_coefficient", ascending=False).reset_index(drop=True)
    tab = tab[tab["abs_coefficient"] > 1e-8]
    if top_k is not None:
        tab = tab.head(int(top_k))
    return tab


def select_sparse_layerwise_probe(
    train_frame: pd.DataFrame,
    y_train: np.ndarray,
    val_frame: pd.DataFrame,
    y_val: np.ndarray,
    grid: list[dict[str, Any]] = SPARSE_LAYERWISE_GRID,
) -> tuple[dict[str, Any], dict[str, Any]]:
    x_train, columns, med, scaler = fit_feature_transform(train_frame)
    x_val = apply_feature_transform(val_frame, columns, med, scaler)

    best_bundle = None
    best_record = None
    for i, cfg in enumerate(grid):
        clf = make_sparse_logistic(cfg)
        clf.fit(x_train, np.asarray(y_train, dtype=int))
        val_prob = clf.predict_proba(x_val)[:, 1]
        metrics = evaluate_error_scores(y_val, val_prob)
        obj = model_selection_objective(metrics)
        n_nonzero = int(np.sum(np.abs(clf.coef_.ravel()) > 1e-8))
        record = {
            **cfg, **metrics,
            "n_nonzero": n_nonzero,
            "selection_objective": obj,
        }
        if best_record is None or obj < best_record["selection_objective"]:
            best_record = record
            best_bundle = {
                "clf": clf, "columns": columns, "med": med,
                "scaler": scaler, "cfg": dict(cfg),
            }
        if (i + 1) % 20 == 0:
            print(f"    grid {i+1}/{len(grid)}, "
                  f"best_aurc={best_record['aurc']:.5f}")

    assert best_bundle is not None and best_record is not None
    return best_bundle, best_record


def selected_cfg(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "penalty": record["penalty"],
        "C": record["C"],
        "l1_ratio": record.get("l1_ratio"),
    }


def fit_eval_sparse_layerwise(
    train_frame: pd.DataFrame,
    y_train: np.ndarray,
    val_frame: pd.DataFrame,
    y_val: np.ndarray,
    trainval_frame: pd.DataFrame,
    y_trainval: np.ndarray,
    test_frame: pd.DataFrame,
    y_test: np.ndarray,
) -> tuple[dict[str, float], dict[str, Any], dict[str, Any]]:
    _, best = select_sparse_layerwise_probe(
        train_frame, y_train, val_frame, y_val,
    )
    final_bundle = fit_sparse_probe_with_config(
        trainval_frame, y_trainval, selected_cfg(best),
    )
    test_prob = predict_sparse_probe(final_bundle, test_frame)
    metrics = evaluate_error_scores(y_test, test_prob)
    metrics["n_nonzero"] = int(
        (coefficient_table(final_bundle)["abs_coefficient"] > 0).sum()
    )
    return metrics, best, final_bundle


# HELPERS: build frames from CurveDataset + masks

def _frame_for_mask(data: CurveDataset, mask: np.ndarray) -> pd.DataFrame:
    return build_layerwise_probe_frame(
        data.curves[mask],
        data.curve_names,
        data.msp[mask],
    )


def _build_probe_metadata(
    best_record: dict[str, Any], bundle: dict[str, Any],
) -> dict[str, Any]:
    coef = bundle["clf"].coef_.ravel()
    columns = bundle["columns"]
    all_coefficients = {
        col: float(c) for col, c in zip(columns, coef)
    }
    n_nonzero = int(np.sum(np.abs(coef) > 1e-8))
    return {
        "probe_type": "sparse_layerwise_trajectory",
        "best_penalty": best_record["penalty"],
        "best_C": float(best_record["C"]),
        "best_l1_ratio": best_record.get("l1_ratio"),
        "n_nonzero": n_nonzero,
        "val_aurc": float(best_record["aurc"]),
        "coefficients": all_coefficients,
    }


# POOLED LOO

def run_pooled_loo(
    all_data: dict[str, CurveDataset],
    all_splits: dict[str, dict[str, set[str]]],
    model_name: str,
    seed: int = RANDOM_STATE,
) -> dict[str, dict[str, Any]]:
    datasets = list(all_data.keys())
    assert len(datasets) >= 2, \
        f"Need >= 2 datasets for pooled LOO, got {len(datasets)}"

    results = {}
    set_seed(seed)

    for held_out in datasets:
        print(f"\n  {'='*70}")
        print(f"  Held-out: {held_out}")
        train_sources = [d for d in datasets if d != held_out]

        # Pool train / val from other datasets
        train_frames, val_frames = [], []
        y_train_parts, y_val_parts = [], []
        msp_train_parts, msp_val_parts = [], []

        for src in train_sources:
            d = all_data[src]
            masks = masks_from_splits(d.ids, all_splits[src])
            train_frames.append(_frame_for_mask(d, masks["train"]))
            val_frames.append(_frame_for_mask(d, masks["val"]))
            y_train_parts.append(d.y_err[masks["train"]])
            y_val_parts.append(d.y_err[masks["val"]])
            msp_train_parts.append(d.msp[masks["train"]])
            msp_val_parts.append(d.msp[masks["val"]])

        y_train = np.concatenate(y_train_parts)
        y_val = np.concatenate(y_val_parts)
        y_trainval = np.concatenate([y_train, y_val])

        train_frame = pd.concat(train_frames, ignore_index=True)
        val_frame = pd.concat(val_frames, ignore_index=True)
        trainval_frame = pd.concat([train_frame, val_frame], ignore_index=True)

        print(f"  Pooled train={len(y_train)}, val={len(y_val)}, "
              f"sources={train_sources}")

        assert len(np.unique(y_train)) >= 2, \
            f"Single-class in pooled train for held_out={held_out}"
        assert len(np.unique(y_val)) >= 2, \
            f"Single-class in pooled val for held_out={held_out}"

        # Held-out test
        ho = all_data[held_out]
        ho_masks = masks_from_splits(ho.ids, all_splits[held_out])
        test_mask = ho_masks["test"]
        y_test = ho.y_err[test_mask]
        test_frame = _frame_for_mask(ho, test_mask)
        msp_test = ho.msp[test_mask]

        assert len(np.unique(y_test)) >= 2, \
            f"Single-class test split for held_out={held_out}"

        # Fit probe
        probe_metrics, best_record, final_bundle = fit_eval_sparse_layerwise(
            train_frame, y_train,
            val_frame, y_val,
            trainval_frame, y_trainval,
            test_frame, y_test,
        )
        probe_meta = _build_probe_metadata(best_record, final_bundle)

        # Predictions
        err_prob = predict_sparse_probe(final_bundle, test_frame)
        correct_test = (1 - y_test).astype(np.int64)

        aurc_msp, aurc_probe, delta_probe, p_value = \
            permutation_test_against_msp(
                err_prob, msp_test, correct_test, seed=seed + 2,
            )

        r_corr = (
            float(np.corrcoef(err_prob, y_test)[0, 1])
            if y_test.std() > 0 and np.std(err_prob) > 0 else 0.0
        )

        sig = "*" if p_value < 0.05 else ""
        print(f"  [OOD] AURC MSP={aurc_msp:.4f}, Probe={aurc_probe:.4f}, "
              f"D={delta_probe:+.4f}{sig}  r_corr={r_corr:+.3f}")
        print(f"  Best cfg: penalty={best_record['penalty']}, "
              f"C={best_record['C']}, "
              f"l1_ratio={best_record.get('l1_ratio')}, "
              f"nonzero={probe_meta['n_nonzero']}")

        # IID evaluation on training-source test splits
        iid_results = {}
        for src in train_sources:
            d = all_data[src]
            src_masks = masks_from_splits(d.ids, all_splits[src])
            src_test_mask = src_masks["test"]
            if src_test_mask.sum() == 0:
                continue

            src_test_frame = _frame_for_mask(d, src_test_mask)
            y_src_test = d.y_err[src_test_mask]
            msp_src = d.msp[src_test_mask]
            correct_src = (1 - y_src_test).astype(np.int64)

            err_prob_src = predict_sparse_probe(final_bundle, src_test_frame)
            aurc_msp_src = compute_aurc(msp_src, correct_src)
            aurc_probe_src = compute_aurc_from_error_prob(
                err_prob_src, correct_src,
            )
            r_corr_src = (
                float(np.corrcoef(err_prob_src, y_src_test)[0, 1])
                if y_src_test.std() > 0 and np.std(err_prob_src) > 0 else 0.0
            )

            iid_results[src] = {
                "n_test": int(src_test_mask.sum()),
                "aurc_msp": float(aurc_msp_src),
                "aurc_probe": float(aurc_probe_src),
                "delta_probe": float(aurc_probe_src - aurc_msp_src),
                "r_corr_yerr": float(r_corr_src),
                "test_ids": d.ids[src_test_mask].tolist(),
                "y_err": [int(x) for x in y_src_test],
                "probe_score": [float(x) for x in err_prob_src],
                "msp": [float(x) for x in msp_src],
            }

        print("  [IID] (training sources):")
        for k, v in iid_results.items():
            print(f"       {k}: r={v['r_corr_yerr']:+.3f}  "
                  f"probe:{v['delta_probe']:+.4f}")

        test_ids_out = ho.ids[test_mask].tolist()
        results[held_out] = {
            "held_out": held_out,
            "n_train_pooled": len(y_trainval),
            "n_test": int(test_mask.sum()),
            "aurc_msp": float(aurc_msp),
            "aurc_probe": float(aurc_probe),
            "delta_probe": float(delta_probe),
            "p_value_probe": float(p_value),
            "r_corr_yerr": float(r_corr),
            **probe_meta,
            "iid_results": iid_results,
            "test_ids": test_ids_out,
            "y_err": [int(x) for x in y_test],
            "probe_score": [float(x) for x in err_prob],
            "msp": [float(x) for x in msp_test],
        }

    return results


# SINGLE SOURCE TRANSFER

def run_single_source_transfer(
    all_data: dict[str, CurveDataset],
    all_splits: dict[str, dict[str, set[str]]],
    model_name: str,
    seed: int = RANDOM_STATE,
) -> dict[str, dict[str, dict[str, Any]]]:
    datasets = list(all_data.keys())
    assert len(datasets) >= 2, \
        f"Need >= 2 datasets for transfer evaluation, got {len(datasets)}"

    results = {}
    set_seed(seed)

    for source in datasets:
        print(f"\n  {'='*70}")
        print(f"  Source: {source}")
        d = all_data[source]
        masks = masks_from_splits(d.ids, all_splits[source])

        train_frame = _frame_for_mask(d, masks["train"])
        val_frame = _frame_for_mask(d, masks["val"])
        y_train = d.y_err[masks["train"]]
        y_val = d.y_err[masks["val"]]
        y_trainval = np.concatenate([y_train, y_val])
        trainval_frame = pd.concat([train_frame, val_frame], ignore_index=True)

        print(f"  Train={len(y_train)}, Val={len(y_val)}")

        assert len(np.unique(y_train)) >= 2, \
            f"Single-class in train for source={source}"
        assert len(np.unique(y_val)) >= 2, \
            f"Single-class in val for source={source}"

        # Select + fit
        _, best_record = select_sparse_layerwise_probe(
            train_frame, y_train, val_frame, y_val,
        )
        final_bundle = fit_sparse_probe_with_config(
            trainval_frame, y_trainval, selected_cfg(best_record),
        )
        probe_meta = _build_probe_metadata(best_record, final_bundle)

        print(f"  Best cfg: penalty={best_record['penalty']}, "
              f"C={best_record['C']}, "
              f"l1_ratio={best_record.get('l1_ratio')}, "
              f"nonzero={probe_meta['n_nonzero']}")

        # Evaluate on all targets
        source_results = {}
        for target in datasets:
            is_iid = (target == source)
            tag = "IID" if is_iid else "OOD"

            tgt = all_data[target]
            tgt_masks = masks_from_splits(tgt.ids, all_splits[target])
            tgt_test_mask = tgt_masks["test"]
            assert tgt_test_mask.sum() > 0, \
                f"Empty test split for target={target}"

            tgt_test_frame = _frame_for_mask(tgt, tgt_test_mask)
            y_tgt_test = tgt.y_err[tgt_test_mask]
            msp_tgt = tgt.msp[tgt_test_mask]
            correct_tgt = (1 - y_tgt_test).astype(np.int64)

            assert len(np.unique(y_tgt_test)) >= 2, \
                f"Single-class test for source={source}, target={target}"

            err_prob_tgt = predict_sparse_probe(final_bundle, tgt_test_frame)
            aurc_msp_tgt, aurc_probe_tgt, delta_tgt, p_tgt = \
                permutation_test_against_msp(
                    err_prob_tgt, msp_tgt, correct_tgt, seed=seed + 2,
                )
            r_corr_tgt = (
                float(np.corrcoef(err_prob_tgt, y_tgt_test)[0, 1])
                if y_tgt_test.std() > 0 and np.std(err_prob_tgt) > 0 else 0.0
            )

            sig = "*" if p_tgt < 0.05 else ""
            print(f"  [{tag}] {target}: r={r_corr_tgt:+.3f}  "
                  f"probe:{delta_tgt:+.4f}{sig}")

            test_ids_tgt = tgt.ids[tgt_test_mask].tolist()
            source_results[target] = {
                "source": source,
                "target": target,
                "is_iid": is_iid,
                "n_train": int(masks["train"].sum() + masks["val"].sum()),
                "n_test": int(tgt_test_mask.sum()),
                "aurc_msp": float(aurc_msp_tgt),
                "aurc_probe": float(aurc_probe_tgt),
                "delta_probe": float(delta_tgt),
                "p_value_probe": float(p_tgt),
                "r_corr_yerr": float(r_corr_tgt),
                **probe_meta,
                "test_ids": test_ids_tgt,
                "y_err": [int(x) for x in y_tgt_test],
                "probe_score": [float(x) for x in err_prob_tgt],
                "msp": [float(x) for x in msp_tgt],
            }

        results[source] = source_results

    return results


# PRINT TABLES

def print_pooled_loo_table(results: dict[str, Any]):
    if not results:
        return
    w = 110
    print(f"\n{'='*w}")
    print("POOLED LOO  [probe=sparse_layerwise_trajectory]")
    print(f"  {'='*w}")
    print(f"  {'Held-Out':<22} {'n':>5} {'MSP':>8} {'Probe':>8} "
          f"{'D Probe':>9} {'p-val':>7} {'r-corr':>8} {'nonzero':>8}")
    print(f"  {'-'*(w-2)}")
    for ho, r in results.items():
        sig = "*" if r["p_value_probe"] < 0.05 else " "
        print(f"  {ho:<22} {r['n_test']:>5} {r['aurc_msp']:>8.4f} "
              f"{r['aurc_probe']:>8.4f} {r['delta_probe']:>+8.4f}{sig} "
              f"{r['p_value_probe']:>7.3f} {r['r_corr_yerr']:>+8.3f} "
              f"{r['n_nonzero']:>8}")
    print(f"  {'-'*(w-2)}")
    deltas = [r["delta_probe"] for r in results.values()]
    n_beats = sum(d < 0 for d in deltas)
    n_sig = sum(r["p_value_probe"] < 0.05 for r in results.values())
    print(f"  Summary: {n_beats}/{len(results)} beat MSP, "
          f"{n_sig} significant, "
          f"mean D={np.mean(deltas):+.4f} +/- {np.std(deltas):.4f}")
    print(f"  Mean r-corr = "
          f"{np.mean([r['r_corr_yerr'] for r in results.values()]):.3f}")
    print(f"  {'='*w}")


def print_single_source_table(results: dict[str, dict[str, Any]]):
    if not results:
        return
    sources = list(results.keys())
    targets = sorted({tgt for src in sources for tgt in results[src]})
    w = 90
    print(f"\n{'='*w}")
    print("SINGLE-SOURCE TRANSFER  [probe=sparse_layerwise_trajectory]")
    print("\nD Probe AURC (negative = beats MSP):")
    header = f"  {'Source':<22}"
    for tgt in targets:
        header += f" {tgt[:12]:>13}"
    print(header)
    print(f"  {'-'*(w-2)}")
    for src in sources:
        row = f"  {src:<22}"
        for tgt in targets:
            if tgt not in results[src]:
                row += f" {'---':>13}"
                continue
            r = results[src][tgt]
            val = r["delta_probe"]
            sig = "*" if r["p_value_probe"] < 0.05 else " "
            mrk = "<>" if r["is_iid"] else "  "
            row += f" {val:>+11.4f}{sig}{mrk}"
        print(row)
    print(f"  {'-'*(w-2)}")
    ood = [
        (src, tgt, r)
        for src in sources
        for tgt, r in results[src].items()
        if not r["is_iid"]
    ]
    deltas = [r["delta_probe"] for _, _, r in ood]
    n_beats = sum(d < 0 for d in deltas)
    n_sig = sum(r["p_value_probe"] < 0.05 for _, _, r in ood)
    print(f"  OOD summary: {n_beats}/{len(ood)} beat MSP, "
          f"{n_sig} significant, "
          f"mean D={np.mean(deltas):+.4f}  <>=IID")
    print(f"  {'='*w}")


# PROCESS MODEL

def process_model(
    model_name: str,
    eval_mode: str = "pooled_loo",
    output_base_dir: Optional[Path] = None,
) -> dict[str, Any]:
    print("\n" + "=" * 100)
    print(f"MODEL: {model_name}  eval_mode={eval_mode}")
    print("=" * 100)

    set_seed(RANDOM_STATE)

    model_dir = ACTIVATIONS_DIR / model_name
    if not model_dir.exists():
        raise FileNotFoundError(f"Model dir not found: {model_dir}")

    available = infer_datasets(model_dir, model_name)
    datasets_to_run = [d for d in available if d in DATASETS]
    if not datasets_to_run:
        raise FileNotFoundError(
            f"No matching datasets found for {model_name} in {model_dir}"
        )

    print(f"  Datasets: {datasets_to_run}")

    # Load splits
    all_splits = load_splits(model_name)

    # Load all curve datasets in parallel
    from concurrent.futures import ThreadPoolExecutor
    def _load_ds(ds):
        return ds, load_curve_dataset(model_dir, model_name, ds)
    all_data: dict[str, CurveDataset] = {}
    with ThreadPoolExecutor(max_workers=min(len(datasets_to_run), 5)) as pool:
        for ds, data in pool.map(_load_ds, datasets_to_run):
            all_data[ds] = data

    if len(all_data) < 2:
        raise RuntimeError(
            f"Need >= 2 datasets for {model_name}, only loaded {len(all_data)}"
        )

    print(f"  Grid size: {len(SPARSE_LAYERWISE_GRID)} configs")
    first_loaded = next(iter(all_data.values()))
    n_layers = first_loaded.curves.shape[1]
    n_channels = first_loaded.curves.shape[2]
    print(f"  Layers={n_layers}, channels={n_channels}, "
          f"trajectory features={n_layers * n_channels}, "
          f"full features (w/ MSP interactions)="
          f"{n_layers * n_channels * 2}")

    # Output directory
    if output_base_dir is None:
        output_base_dir = ACTIVATIONS_DIR
    output_dir = output_base_dir / model_name / "geometry"
    output_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "random_state": RANDOM_STATE,
        "config_key": CONFIG_KEY,
        "grid_size": len(SPARSE_LAYERWISE_GRID),
        "n_layers": n_layers,
        "n_channels": n_channels,
        "n_permutations": N_PERMUTATIONS,
        "probe_type": "sparse_layerwise_trajectory",
    }

    if eval_mode == "single_source":
        results = run_single_source_transfer(
            all_data, all_splits, model_name, seed=RANDOM_STATE,
        )
        assert results, \
            f"single_source returned no results for {model_name}"

        print_single_source_table(results)

        ood = [
            r
            for src in results
            for tgt, r in results[src].items()
            if not r["is_iid"]
        ]
        deltas = [r["delta_probe"] for r in ood]
        n_beats = sum(d < 0 for d in deltas)
        n_sig = sum(r["p_value_probe"] < 0.05 for r in ood)

        out_file = output_dir / f"sparse_layerwise_probe_single_source_{CONFIG_KEY}.json"
        with open(out_file, "w") as f:
            json.dump(
                {
                    "model": model_name,
                    "eval_mode": "single_source",
                    "config": config,
                    "transfer_matrix": results,
                    "summary_ood": {
                        "n_ood_pairs": len(ood),
                        "n_beats_msp": n_beats,
                        "n_significant": n_sig,
                        "mean_delta": float(np.mean(deltas)) if deltas else 0.0,
                        "std_delta": float(np.std(deltas)) if deltas else 0.0,
                        "mean_r_corr": float(np.mean([r["r_corr_yerr"] for r in ood])) if ood else 0.0,
                    },
                },
                f,
                indent=2,
            )
        print(f"\n  Saved: {out_file}")

    else:  # pooled_loo
        results = run_pooled_loo(
            all_data, all_splits, model_name, seed=RANDOM_STATE,
        )
        assert results, \
            f"pooled_loo returned no results for {model_name}"

        print_pooled_loo_table(results)

        deltas = [r["delta_probe"] for r in results.values()]
        n_beats = sum(d < 0 for d in deltas)
        n_sig = sum(r["p_value_probe"] < 0.05 for r in results.values())

        out_file = output_dir / f"sparse_layerwise_probe_pooled_loo_{CONFIG_KEY}.json"
        with open(out_file, "w") as f:
            json.dump(
                {
                    "model": model_name,
                    "eval_mode": "pooled_loo",
                    "config": config,
                    "per_held_out": results,
                    "summary": {
                        "n_held_out": len(results),
                        "n_beats_msp": n_beats,
                        "n_significant": n_sig,
                        "mean_delta": float(np.mean(deltas)) if deltas else 0.0,
                        "std_delta": float(np.std(deltas)) if deltas else 0.0,
                        "mean_r_corr": float(
                            np.mean([r["r_corr_yerr"] for r in results.values()])
                        ),
                    },
                },
                f,
                indent=2,
            )
        print(f"\n  Saved: {out_file}")

    return results


# CLI

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Sparse Layerwise Trajectory Probe — Extended Channels",
    )
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument(
        "--eval-mode",
        type=str,
        default="pooled_loo",
        choices=["pooled_loo", "single_source"],
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Base output dir (default: ../activations relative to geometry-probes)",
    )
    parser.add_argument("--no-log", action="store_true")
    args = parser.parse_args()

    output_base = Path(args.output_dir) if args.output_dir else None
    tag = args.eval_mode

    log_path = None
    if not args.no_log:
        log_dir = Path(__file__).parent / "logs"
        log_path = setup_logging(log_dir, tag)
        print(f"Logging to: {log_path}")
        print(f"Run started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Arguments: {vars(args)}\n")

    all_results: dict[str, Any] = {}

    for model in args.models:
        result = process_model(
            model, eval_mode=args.eval_mode, output_base_dir=output_base,
        )
        if result:
            all_results[model] = result

    # Cross-model summary
    if all_results:
        w = 90
        print("\n" + "=" * w)
        print(f"CROSS-MODEL SUMMARY  [eval_mode={args.eval_mode}]")
        print("=" * w)
        print(f"{'Model':<35}  {'beats|sig|mean D':>22}")
        print("-" * w)

        for model_name, r in all_results.items():
            if args.eval_mode == "single_source":
                deltas = []
                sig_count = 0
                for src in r:
                    for tgt in r[src]:
                        if not r[src][tgt]["is_iid"]:
                            deltas.append(r[src][tgt]["delta_probe"])
                            if r[src][tgt].get("p_value_probe", 1.0) < 0.05:
                                sig_count += 1
                n = len(deltas)
                beats = sum(d < 0 for d in deltas)
                cell = (
                    f"{beats}/{n} {sig_count}/{n} {np.mean(deltas):+.4f}"
                    if n > 0 else "N/A"
                )
            else:
                deltas = [r[ds]["delta_probe"] for ds in r]
                n = len(deltas)
                beats = sum(d < 0 for d in deltas)
                sig_count = sum(
                    r[ds].get("p_value_probe", 1.0) < 0.05 for ds in r
                )
                cell = f"{beats}/{n} {sig_count}/{n} {np.mean(deltas):+.4f}"

            print(f"{model_name:<35}  {cell:>22}")
        print("=" * w)

    if log_path is not None:
        print(f"\nRun completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Log: {log_path}")
        close_logging()
