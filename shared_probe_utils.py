"""Shared utilities for probe scripts.

Contains logging, AURC computation, permutation testing, seeding, the
canonical model list, and result display functions used across probe scripts.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional, Tuple
from datetime import datetime

import numpy as np


# MODELS & CONSTANTS

MODELS = [
    "Llama-3.2-3B-Instruct",
    "deepseek-llm-7b-chat",
    "Qwen2.5-7B-Instruct",
    "Llama-3.1-8B-Instruct",
    "Qwen2.5-14B-Instruct",
    "deepseek-llm-67b-chat",
    "Qwen2-72B-Instruct",
    "Qwen2.5-72B-Instruct",
    "Llama-3.3-70B-Instruct",
]

N_PERMUTATIONS = 1000


# LOGGING TEE

class TeeLogger:
    def __init__(self, log_path: Path, stream_name: str = 'stdout'):
        self.stream_name = stream_name
        self.terminal = sys.stdout if stream_name == 'stdout' else sys.stderr
        self.log_file = open(log_path, 'a', encoding='utf-8')

    def write(self, message):
        self.terminal.write(message)
        self.log_file.write(message)
        self.log_file.flush()

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()

    def close(self):
        self.log_file.close()
        if self.stream_name == 'stdout':
            sys.stdout = self.terminal
        else:
            sys.stderr = self.terminal


_tee_stdout: Optional[TeeLogger] = None
_tee_stderr: Optional[TeeLogger] = None


def setup_logging(log_dir: Path, tag: str, prefix: str = "probe") -> Path:
    global _tee_stdout, _tee_stderr
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"{prefix}_{tag}_{ts}.log"
    _tee_stdout = TeeLogger(log_path, 'stdout')
    sys.stdout = _tee_stdout
    _tee_stderr = TeeLogger(log_path, 'stderr')
    sys.stderr = _tee_stderr
    return log_path


def close_logging():
    global _tee_stdout, _tee_stderr
    for t in [_tee_stdout, _tee_stderr]:
        if t is not None:
            t.close()
    _tee_stdout = _tee_stderr = None


# SEEDING

def set_seed(seed: int = 42, use_torch: bool = False):
    np.random.seed(seed)
    if use_torch:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


# AURC

def compute_aurc(scores: np.ndarray, correct: np.ndarray) -> float:
    """Compute AURC using the standard selective-classification convention.

    Samples are ordered by descending score (highest confidence kept first).
    Risk at each coverage level is the error rate (fraction incorrect) among
    retained samples.

    Args:
        scores:  Confidence scores — higher means more confident / keep first.
        correct: Binary array — 1 if prediction is correct, 0 if wrong.
    """
    N = len(scores)
    if N == 0:
        return float('nan')
    order = np.argsort(-np.asarray(scores), kind="mergesort")
    sorted_err = (1 - np.asarray(correct, dtype=int))[order]
    selective_risk = np.cumsum(sorted_err) / np.arange(1, N + 1)
    return float(selective_risk.mean())


def compute_aurc_from_error_prob(
    error_prob: np.ndarray, correct: np.ndarray,
) -> float:
    """Convenience wrapper: converts an error probability to a confidence score
    (1 - error_prob) and calls compute_aurc.
    """
    return compute_aurc(1.0 - np.asarray(error_prob, dtype=float), correct)


# PERMUTATION TEST

def permutation_test_against_msp(
    score: np.ndarray,
    msp_test: np.ndarray,
    correct_test: np.ndarray,
    n_permutations: int = N_PERMUTATIONS,
    seed: int = 42,
) -> Tuple[float, float, float, float]:
    """Permutation test comparing `score` against MSP baseline.

    `score` is treated as an error-probability signal (high = likely wrong),
    so confidence = 1 - score is used internally.

    Returns (aurc_msp, aurc_score, observed_delta, p_value).
    Negative delta means the probe beats MSP.
    """
    rng = np.random.default_rng(seed)
    aurc_msp = compute_aurc(msp_test, correct_test)
    aurc_score = compute_aurc_from_error_prob(score, correct_test)
    obs_delta = aurc_score - aurc_msp
    count = sum(
        1 for _ in range(n_permutations)
        if (compute_aurc_from_error_prob(
                rng.permutation(score), correct_test)
            - aurc_msp) <= obs_delta
    )
    return aurc_msp, aurc_score, obs_delta, count / n_permutations


# RESULT DISPLAY

DATASETS = [
    "mmlu_10k",
    "cosmosqa_10k",
    "hellaswag_10k",
    "halu_dialogue",
    "halu_summarization",
]

ABBREV = {
    "mmlu_10k": "MMLU",
    "cosmosqa_10k": "CosmosQA",
    "hellaswag_10k": "HellaSwag",
    "halu_dialogue": "HaluDial",
    "halu_summarization": "HaluSum",
}

MODEL_DISPLAY = {
    "Llama-3.2-3B-Instruct":  "Llama-3.2-3B",
    "Llama-3.1-8B-Instruct":  "Llama-3.1-8B",
    "Llama-3.3-70B-Instruct": "Llama-3.3-70B",
    "Qwen2.5-7B-Instruct":    "Qwen2.5-7B",
    "Qwen2.5-14B-Instruct":   "Qwen2.5-14B",
    "Qwen2-72B-Instruct":     "Qwen2-72B",
    "Qwen2.5-72B-Instruct":   "Qwen2.5-72B",
    "deepseek-llm-7b-chat":   "DeepSeek-7B",
    "deepseek-llm-67b-chat":  "DeepSeek-67B",
    "Yi-1.5-6B-Chat":         "Yi-1.5-6B",
    "Yi-1.5-9B-Chat":         "Yi-1.5-9B",
    "Yi-1.5-34B-Chat":        "Yi-1.5-34B",
}


def _style_pooled_loo(df, title):
    """Style a pooled-LOO delta table with fixed dataset columns."""
    import pandas as pd

    ood_positions = df.attrs.get("ood_positions", [])
    ds_cols = [c for c in df.columns if c != ("", "Model")]

    def highlight(data):
        styles = pd.DataFrame("", index=data.index, columns=data.columns)
        avg_indices = {
            idx for idx in data.index
            if str(data.loc[idx, ("", "Model")]).startswith("\u25ba")
        }
        for idx in data.index:
            is_avg = idx in avg_indices
            is_overall = "OVERALL" in str(data.loc[idx, ("", "Model")])
            # Determine which column is OOD for this row
            is_ood_col = {}
            if not is_avg and idx < len(ood_positions):
                ood_col_idx = ood_positions[idx]
                for j, col in enumerate(ds_cols):
                    is_ood_col[col] = (j == ood_col_idx)

            for col in ds_cols:
                try:
                    val = float(data.loc[idx, col])
                except (ValueError, TypeError):
                    continue
                if np.isnan(val):
                    continue
                is_ood = is_ood_col.get(col, False)
                if is_avg:
                    if abs(val) < 0.005:
                        pass
                    elif is_overall:
                        clr = "#2E7D32" if val < 0 else "#B8860B"
                        styles.loc[idx, col] = (
                            f"background-color: {clr}; color: white; font-weight: bold"
                        )
                    else:
                        clr = "#4CAF50" if val < 0 else "#DAA520"
                        styles.loc[idx, col] = (
                            f"background-color: {clr}; color: white; font-weight: bold"
                        )
                elif is_ood:
                    if abs(val) >= 0.005:
                        clr = "#87CEEB" if val < 0 else "#FFD580"
                        fw = "font-weight: bold" if val < 0 else ""
                        styles.loc[idx, col] = (
                            f"background-color: {clr}; color: black; {fw}"
                        )
                else:
                    if val < -0.005:
                        styles.loc[idx, col] = (
                            "background-color: #90EE90; color: black; font-weight: bold"
                        )
                    elif val > 0.005:
                        styles.loc[idx, col] = (
                            "background-color: #FFD580; color: black"
                        )

            if is_avg:
                bg = "#424242" if is_overall else "#9E9E9E"
                styles.loc[idx, ("", "Model")] = (
                    f"background-color: {bg}; color: white; font-weight: bold"
                )
        return styles

    def fmt_delta(v):
        try:
            v = float(v)
        except (TypeError, ValueError):
            return "-"
        return "0.00" if abs(v) < 0.005 else f"{v:+.2f}"

    return (
        df.style
        .apply(highlight, axis=None)
        .format({col: fmt_delta for col in ds_cols}, na_rep="-")
        .set_caption(title)
        .set_table_styles([
            {"selector": "th", "props": [("text-align", "center"), ("font-weight", "bold")]},
            {"selector": "td", "props": [("text-align", "center")]},
        ])
        .hide(axis="index")
    )


def _style_single_source(df, title):
    """Style a single-source IID delta table."""
    import pandas as pd

    delta_cols = [c for c in df.columns if c[0] == "IID"]

    def highlight(data):
        styles = pd.DataFrame("", index=data.index, columns=data.columns)
        for idx in data.index:
            mv = str(data.loc[idx, ("", "Model")])
            is_avg = mv.startswith("\u25ba")
            is_overall = "OVERALL" in mv
            for col in delta_cols:
                try:
                    val = float(data.loc[idx, col])
                except (ValueError, TypeError):
                    continue
                if np.isnan(val):
                    continue
                if is_avg:
                    if abs(val) >= 0.005:
                        clr = (
                            ("#2E7D32" if is_overall else "#4CAF50") if val < 0
                            else ("#B8860B" if is_overall else "#DAA520")
                        )
                        styles.loc[idx, col] = (
                            f"background-color: {clr}; color: white; font-weight: bold"
                        )
                else:
                    if val < -0.005:
                        styles.loc[idx, col] = (
                            "background-color: #90EE90; color: black; font-weight: bold"
                        )
                    elif val > 0.005:
                        styles.loc[idx, col] = (
                            "background-color: #FFD580; color: black"
                        )
            if is_avg:
                for c in [("", "Model")]:
                    if c in data.columns:
                        bg = "#424242" if is_overall else "#9E9E9E"
                        styles.loc[idx, c] = (
                            f"background-color: {bg}; color: white; font-weight: bold"
                        )
        return styles

    def fmt_delta(v):
        try:
            v = float(v)
        except (TypeError, ValueError):
            return "-"
        return "0.00" if abs(v) < 0.005 else f"{v:+.2f}"

    return (
        df.style
        .apply(highlight, axis=None)
        .format({col: fmt_delta for col in delta_cols}, na_rep="-")
        .set_caption(title)
        .set_table_styles([
            {"selector": "th", "props": [("text-align", "center"), ("font-weight", "bold")]},
            {"selector": "td", "props": [("text-align", "center")]},
        ])
        .hide(axis="index")
    )


def _get_model_family(model_name: str) -> str:
    """Infer model family from model name."""
    name = model_name.lower()
    if 'llama' in name:
        return 'Llama'
    if 'yi-' in name:
        return 'Yi'
    if 'deepseek' in name:
        return 'DeepSeek'
    if 'qwen' in name:
        return 'Qwen'
    return 'Other'


_FAMILY_ORDER = ["Llama", "Yi", "DeepSeek", "Qwen"]


def _add_model_averages(df):
    """Add per-model-family average rows and an overall average row."""
    import pandas as pd

    model_col = df.columns[0]
    data_cols = list(df.columns[1:])

    def _compute_avg(mask, label):
        row = [label]
        for col in data_cols:
            if isinstance(col, tuple) and col[1].replace("\u200b", "") == "DS":
                row.append("")
            else:
                v = pd.to_numeric(df.loc[mask, col], errors="coerce").mean()
                row.append(v if not np.isnan(v) else np.nan)
        return row

    avg_rows = []

    # Per-family averages
    for family in _FAMILY_ORDER:
        mask = df[model_col].apply(
            lambda m: _get_model_family(str(m)) == family
        )
        if mask.any():
            avg_rows.append(_compute_avg(mask, f"\u25ba {family} AVG"))

    # Overall average
    mask_all = pd.Series(True, index=df.index)
    avg_rows.append(_compute_avg(mask_all, "\u25ba OVERALL AVG"))

    return pd.DataFrame(avg_rows, columns=df.columns)


def create_pooled_loo_table(
    probe_name: str,
    probe_config: dict,
    activations_dir: str,
    models: list | None = None,
):
    """Create pooled-LOO table showing IID + OOD delta_probe for one probe.

    Args:
        probe_name: Display name (e.g. "Residual Probe").
        probe_config: Dict with keys 'subdir', 'pooled_loo' (filename).
        activations_dir: Path to the activations directory.
        models: List of model names. Uses MODELS if None.

    Returns:
        Styled DataFrame or None if no results found.
    """
    import json
    import pandas as pd

    if models is None:
        models = MODELS

    all_rows = []
    ood_positions = []  # track which column is OOD per row
    for model in models:
        path = Path(activations_dir) / model / probe_config["subdir"] / probe_config["pooled_loo"]
        if not path.exists():
            continue
        with open(path) as f:
            data = json.load(f)

        per_held_out = data.get("per_held_out", {})
        for ood_dataset in DATASETS:
            if ood_dataset not in per_held_out:
                continue
            held = per_held_out[ood_dataset]
            iid_results = held.get("iid_results", {})

            row = [model]
            ood_col = None
            for i, ds_name in enumerate(DATASETS):
                if ds_name == ood_dataset:
                    dp = held.get("delta_probe", np.nan)
                    ood_col = i
                else:
                    iid_entry = iid_results.get(ds_name, {})
                    dp = iid_entry.get("delta_probe", np.nan)
                row.append(dp * 100 if not np.isnan(dp) else np.nan)
            all_rows.append(row)
            ood_positions.append(ood_col)

    if not all_rows:
        print(f"No pooled_loo results for {probe_name}")
        return None

    columns = [("", "Model")]
    for ds in DATASETS:
        columns.append(("", ABBREV[ds]))

    df = pd.DataFrame(all_rows, columns=pd.MultiIndex.from_tuples(columns))
    # Store OOD positions as an attribute for styling
    df.attrs["ood_positions"] = ood_positions
    avg_row = _add_model_averages(df)
    df_final = pd.concat([df, avg_row], ignore_index=True)
    df_final.attrs["ood_positions"] = ood_positions

    title = (
        f"{probe_name} | Pooled LOO | "
        f"\u0394\u00d7100 (pp AURC vs MSP) | Green=beats MSP | Blue=OOD"
    )
    return _style_pooled_loo(df_final, title)


def create_single_source_iid_table(
    probe_name: str,
    probe_config: dict,
    activations_dir: str,
    models: list | None = None,
):
    """Create single-source IID table (source == target only) for one probe.

    Args:
        probe_name: Display name (e.g. "Residual Probe").
        probe_config: Dict with keys 'subdir', 'single_source' (filename).
        activations_dir: Path to the activations directory.
        models: List of model names. Uses MODELS if None.

    Returns:
        Styled DataFrame or None if no results found.
    """
    import json
    import pandas as pd

    if models is None:
        models = MODELS

    all_rows = []
    for model in models:
        path = (
            Path(activations_dir) / model
            / probe_config["subdir"] / probe_config["single_source"]
        )
        if not path.exists():
            continue
        with open(path) as f:
            data = json.load(f)

        tm = data.get("transfer_matrix", {})
        row = [model]
        found = False
        for ds in DATASETS:
            entry = tm.get(ds, {}).get(ds, {})
            dp = entry.get("delta_probe", np.nan)
            row.append(dp * 100 if not np.isnan(dp) else np.nan)
            if not np.isnan(dp):
                found = True
        if found:
            all_rows.append(row)

    if not all_rows:
        print(f"No single_source results for {probe_name}")
        return None

    delta_label = "\u0394Probe"
    columns = [("", "Model")]
    for ds in DATASETS:
        columns.append(("IID", ABBREV[ds]))

    df = pd.DataFrame(all_rows, columns=pd.MultiIndex.from_tuples(columns))
    avg_row = _add_model_averages(df)
    df_final = pd.concat([df, avg_row], ignore_index=True)

    title = (
        f"{probe_name} | Single-Source IID | "
        f"\u0394\u00d7100 (pp AURC vs MSP) | Green=beats MSP"
    )
    return _style_single_source(df_final, title)
