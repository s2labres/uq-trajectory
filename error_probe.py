"""
Direct Error Probe — LayerWeightedMLP

Probe architecture:

  MLP        — LayerWeightedMLP with input-conditioned layer attention.
               Trained directly on binary error labels using BCE +
               pairwise ranking. The probe output is an error logit.
               Layer weights remain interpretable via the global prior.

Scoring: Direct Error Probability
      - Learns logit P(error | activations)
      - Final score = sigmoid(probe_logit(x))
      - Model selection for the MLP is based on validation AURC

Two evaluation modes:

  pooled_loo (default)
      - Train on N-1 datasets pooled together, test on held-out dataset
      - For each held-out dataset, train a fresh probe on remaining data
      - Tests OOD generalization from many sources to one target

  single_source
      - Train on one dataset, test on all others individually
      - Creates a full source→target transfer matrix
      - Tests OOD generalization from one source to many targets

Evaluated via:
  - Val AURC of the direct error-probability score
  - Test AURC of the direct error-probability score
  - Permutation test p-value
  - r-corr (Pearson correlation of probe output with y_err on test)

Output files are named with probe type and eval mode:
  error_probe_pooled_loo_{probe_type}_{layer_mode}_...json
  error_probe_single_source_{probe_type}_{layer_mode}_...json
"""

import json
import pickle
import os
import sys
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Set, Optional, Any
from datetime import datetime
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

# Shared utilities
_SCRIPT_DIR = Path(__file__).resolve().parent
for _UTILS_DIR in (_SCRIPT_DIR.parent / "prepare", _SCRIPT_DIR):
    _UTILS_DIR_STR = str(_UTILS_DIR)
    if _UTILS_DIR_STR not in sys.path:
        sys.path.insert(0, _UTILS_DIR_STR)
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
    return _setup_logging(log_dir, tag, prefix="error_probe")


from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)


# CONFIGURATION

CONFIG_KEY        = "base_icl0"
RANDOM_STATE      = 42
LABELS_FOLDER     = "labels"

LAYER_MODES = {
    'early': 0.40,
    'mid':   0.60,
    'late':  0.80,
    'last':  1.00,
}

LAYER_MODE_COMBINATIONS = {
    'late':           ['late'],
    'mid_late':       ['mid', 'late'],
    'late_last':      ['late', 'last'],
    'mid_last':       ['mid', 'last'],           # skip late, just endpoints
    'mid_late_last':  ['mid', 'late', 'last'],   # 3 discrete layers
    'early_mid_late': ['early', 'mid', 'late'],
}

# Range-based layer selection: all layers between start and end fractions (inclusive)
# Format: (start_fraction, end_fraction)
LAYER_RANGE_MODES = {
    'all':              (0.00, 1.00),   # every layer
    'range_mid_last':   (0.50, 1.00),   # all layers from 50% to 100%
    'range_late_last':  (0.75, 1.00),   # all layers from 75% to 100%
    'range_mid_late':   (0.50, 0.80),   # all layers from 50% to 80%
}

DEFAULT_LAYER_MODE  = 'late'

# MLP training defaults
MLP_PROJ_DIM    = 256
MLP_EPOCHS      = 100
MLP_BATCH_SIZE  = 256
MLP_LR          = 3e-4
MLP_WEIGHT_DECAY = 1e-3
MLP_PATIENCE    = 15
MLP_ATTN_HIDDEN = 64
MLP_BCE_WEIGHT = 1.0
MLP_PAIRWISE_WEIGHT = 1.0
MLP_ENV_ROBUST_WEIGHT = 0.5
MLP_MIN_EPOCHS = 10


# LAYER SELECTION

def is_range_mode(layer_mode: str) -> bool:
    """Check if layer_mode is a range-based mode."""
    return layer_mode in LAYER_RANGE_MODES


def resolve_layer_modes(layer_mode: str) -> List[str]:
    """Resolve discrete layer mode to list of layer names.

    For range modes, returns a placeholder list (actual selection done in select_layers).
    """
    if is_range_mode(layer_mode):
        return ['range']  # Placeholder; actual layers determined dynamically
    if layer_mode not in LAYER_MODE_COMBINATIONS:
        all_modes = list(LAYER_MODE_COMBINATIONS.keys()) + list(LAYER_RANGE_MODES.keys())
        raise ValueError(f"Unknown layer_mode '{layer_mode}'. "
                         f"Choose from: {all_modes}")
    return LAYER_MODE_COMBINATIONS[layer_mode]


def select_layers_by_range(
    A: np.ndarray, start_frac: float, end_frac: float
) -> Tuple[np.ndarray, List[int]]:
    """Select all layers within a fractional range (inclusive).

    Args:
        A: Activations of shape (N, L, H)
        start_frac: Start fraction (e.g., 0.5 for 50%)
        end_frac: End fraction (e.g., 1.0 for 100%)

    Returns:
        Selected activations (N, n_selected, H) and list of layer indices.
    """
    N, L, H = A.shape
    start_idx = max(0, int(L * start_frac) - 1)
    end_idx = min(L - 1, int(L * end_frac) - 1)

    indices = list(range(start_idx, end_idx + 1))
    selected = A[:, indices, :]  # (N, n_selected, H)
    return selected, indices


def select_layers(
    A: np.ndarray, layer_modes: List[str], layer_mode: str = None
) -> Tuple[np.ndarray, List[int]]:
    """Return (N, n_layers, H) tensor of selected layer activations + indices.

    Unlike the flat concatenation in v1, we keep the layer dimension intact
    so the MLP architectures can apply per-layer operations.
    Returns shape (N, n_selected_layers, H).

    Args:
        A: Activations of shape (N, L, H)
        layer_modes: List of discrete layer names (e.g., ['mid', 'late']).
                     For range modes, this should be ['range'] placeholder.
        layer_mode: Original layer_mode string. Required for range-based selection.
                    If provided and is a range mode, layer_modes is ignored.
    """
    # Handle range-based selection
    if layer_mode is not None and is_range_mode(layer_mode):
        start_frac, end_frac = LAYER_RANGE_MODES[layer_mode]
        return select_layers_by_range(A, start_frac, end_frac)

    # Handle discrete layer selection
    N, L, H = A.shape
    selected = []
    indices  = []
    for mode in layer_modes:
        fraction = LAYER_MODES[mode]
        idx = max(0, min(int(L * fraction) - 1, L - 1))
        selected.append(A[:, idx, :])   # (N, H)
        indices.append(idx)
    # Stack along new layer axis: (N, n_layers, H)
    return np.stack(selected, axis=1), indices


# LAYER-WEIGHTED MLP ARCHITECTURE

class LayerWeightedMLP(nn.Module):
    """Direct error probe with learnable layer importance weights.

    Architecture:
        1. Shared linear projection: h_l (H,) -> z_l (proj_dim,)  [same weights for all layers]
        2. Learnable layer_scores -> softmax weights w_l
        3. Weighted sum: pooled = sum_l (w_l * z_l)
        4. MLP head: pooled -> scalar r(x)

    The shared projection ensures the model can't overfit to layer-specific
    idiosyncrasies — it must find a direction in activation space that works
    across all selected layers, then learn how much each layer contributes.

    Layer weights are interpretable post-training:
        weights = softmax(layer_scores)  ->  which layers matter most?
    """

    def __init__(
        self,
        n_layers:  int,
        hidden_dim: int,
        proj_dim:   int  = MLP_PROJ_DIM,
        attn_hidden: int = MLP_ATTN_HIDDEN,
        dropout:    float = 0.1,
    ):
        super().__init__()
        self.n_layers   = n_layers
        self.proj_dim   = proj_dim

        # Shared projection applied to each layer independently
        self.layer_proj = nn.Linear(hidden_dim, proj_dim)

        # Learnable layer importance (initialised to uniform)
        self.layer_scores = nn.Parameter(torch.zeros(n_layers))

        # Input-conditioned attention over layers.
        self.layer_gate = nn.Sequential(
            nn.Linear(proj_dim, attn_hidden),
            nn.Tanh(),
            nn.Linear(attn_hidden, 1),
        )

        # Regression head over pooled signal + dispersion summary.
        head_dim = 2 * proj_dim
        self.head = nn.Sequential(
            nn.LayerNorm(head_dim),
            nn.Linear(head_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, n_layers, hidden_dim) — pre-normalised activations

        Returns:
            r:       (batch,)       — scalar probe output
            weights: (n_layers,)   — softmax layer importance weights
        """
        # Project each layer: (batch, n_layers, hidden_dim) -> (batch, n_layers, proj_dim)
        z = torch.tanh(self.layer_proj(x))

        # Layer importance weights are input-conditioned with a global prior.
        gate_logits = self.layer_gate(z).squeeze(-1) + self.layer_scores.view(1, -1)
        weights = torch.softmax(gate_logits, dim=1)  # (batch, n_layers)

        # Weighted first- and second-order summaries across layers.
        pooled = (z * weights.unsqueeze(-1)).sum(dim=1)
        centered = z - pooled.unsqueeze(1)
        dispersion = (weights.unsqueeze(-1) * centered.pow(2)).sum(dim=1)
        features = torch.cat([pooled, torch.sqrt(dispersion + 1e-6)], dim=-1)

        # Regression head: (batch, 1) -> (batch,)
        r = self.head(features).squeeze(-1)
        return r, weights.mean(dim=0)

    def get_layer_weights(self) -> np.ndarray:
        """Return the global layer-prior weights as numpy array."""
        with torch.no_grad():
            return torch.softmax(self.layer_scores, dim=0).cpu().numpy()


# PER-LAYER NORMALISER (for MLP input)

class PerLayerNormaliser:
    """Fit a StandardScaler per layer, apply independently.

    Works on (N, n_layers, H) tensors — the natural format for the MLP.
    """

    def __init__(self):
        self.scalers: List[StandardScaler] = []

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """X: (N, n_layers, H) -> (N, n_layers, H)"""
        N, L, H = X.shape
        self.scalers = [StandardScaler() for _ in range(L)]
        result = np.zeros_like(X)
        for l, sc in enumerate(self.scalers):
            result[:, l, :] = sc.fit_transform(X[:, l, :])
        return result

    def transform(self, X: np.ndarray) -> np.ndarray:
        N, L, H = X.shape
        result = np.zeros_like(X)
        for l, sc in enumerate(self.scalers):
            result[:, l, :] = sc.transform(X[:, l, :])
        return result


# DATA LOADING

def load_activations_and_labels(
    act_file: str, labels_file: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray,
           List[str], Dict[str, bool], bool]:
    with open(labels_file) as f:
        label_samples = json.load(f)["per_sample"]
    act_data   = torch.load(act_file, map_location="cpu", weights_only=False)
    act_lookup = {str(act["id"]): act for act in act_data["outputs"]}

    A_list, y_err_list, probs_list, logits_list, ids_list = [], [], [], [], []
    correct_lookup: Dict[str, bool] = {}
    has_true_logits = True

    for sample_id, label_info in label_samples.items():
        if sample_id not in act_lookup:
            continue
        label_entry = label_info.get(CONFIG_KEY, {})
        probs    = label_entry.get("probs", [])
        correct  = label_entry.get("correct")
        logits   = label_entry.get("logits", None)
        if not probs or correct is None:
            continue

        acts = act_lookup[sample_id]["activations"].squeeze().float()
        acts = acts.unsqueeze(0) if acts.ndim == 1 else acts

        if logits is not None:
            sample_logits = logits
        elif "logits_options" in act_lookup[sample_id]:
            raw = act_lookup[sample_id]["logits_options"]
            if hasattr(raw, 'numpy'):
                raw = raw.numpy()
            sample_logits = list(raw[:len(probs)])
        else:
            sample_logits   = [np.log(max(p, 1e-10)) for p in probs]
            has_true_logits = False

        A_list.append(acts.numpy())
        y_err_list.append(0 if correct else 1)
        probs_list.append(probs)
        logits_list.append(sample_logits)
        ids_list.append(sample_id)
        correct_lookup[sample_id] = correct

    if not A_list:
        return (np.zeros((0,1,1), dtype=np.float32), np.zeros((0,), dtype=np.int64),
                np.zeros((0,4), dtype=np.float32), np.zeros((0,4), dtype=np.float32),
                [], {}, True)

    max_k         = max(len(p) for p in probs_list)
    probs_padded  = [p  + [0.0]    * (max_k - len(p))  for p  in probs_list]
    logits_padded = [lg + [-100.0] * (max_k - len(lg)) for lg in logits_list]

    return (
        np.stack(A_list),
        np.array(y_err_list,    dtype=np.int64),
        np.array(probs_padded,  dtype=np.float32),
        np.array(logits_padded, dtype=np.float32),
        ids_list, correct_lookup, has_true_logits,
    )


def get_available_datasets(model_dir: Path, model_name: str) -> List[str]:
    datasets = []
    for file in os.listdir(model_dir):
        if file.endswith('_activations.pt') and CONFIG_KEY in file:
            parts = (file.replace('_activations.pt', '')
                         .replace(f'{model_name}_', '')
                         .replace(f'_{CONFIG_KEY}', ''))
            datasets.append(parts)
    return datasets


# SPLITS

def load_splits(output_dir: Path, dataset: str) -> Optional[Dict[str, Set[str]]]:
    splits_file = output_dir / 'unified_splits.pkl'
    if not splits_file.exists():
        return None
    with open(splits_file, 'rb') as f:
        splits_loaded = pickle.load(f)
    if dataset not in splits_loaded:
        return None
    return {k: set(v) for k, v in splits_loaded[dataset].items()}


def resolve_splits(
    splits: Dict[str, Set[str]],
) -> Tuple[Set[str], Set[str], Set[str]]:
    train_ids = splits['train_ids']
    val_ids   = splits['val_ids']
    test_ids  = splits['test_ids']
    return train_ids, val_ids, test_ids


# SOFTMAX FEATURES

def compute_softmax_features(probs: np.ndarray) -> np.ndarray:
    """Extract 8 softmax-derived uncertainty features for the baseline model.

    Features: MSP, runner-up prob, entropy, normalised entropy,
    top-1 margin, top-2 margin, logit(MSP), log-odds ratio top-1/top-2.
    """
    N        = probs.shape[0]
    features = np.zeros((N, 8), dtype=np.float32)
    for i in range(N):
        p  = np.clip(probs[i], 1e-10, 1.0)
        sp = np.sort(p)[::-1]
        msp = sp[0]
        p2 = sp[1] if len(sp) > 1 else 1e-10
        p3 = sp[2] if len(sp) > 2 else p2
        entropy = -np.sum(p * np.log(p))
        norm_entropy = entropy / (np.log(len(p) + 1e-10) + 1e-10)
        logit_msp = np.log(msp) - np.log(max(1.0 - msp, 1e-10))
        features[i] = [
            msp,
            p2,
            entropy,
            norm_entropy,
            msp - p2,
            msp - p3,
            logit_msp,
            np.log((msp + 1e-10) / (p2 + 1e-10)),
        ]
    return features


# DIRECT ERROR SCORING

def logits_to_error_prob(logits: np.ndarray) -> np.ndarray:
    logits = np.clip(logits, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-logits))


def pairwise_ranking_loss(scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    pos = scores[labels > 0.5]
    neg = scores[labels <= 0.5]
    if pos.numel() == 0 or neg.numel() == 0:
        return scores.new_zeros(())
    return F.softplus(-(pos[:, None] - neg[None, :])).mean()


# PROBE: MLP (direct binary error labels)

def train_mlp_probe(
    h_stacked_train: np.ndarray,   # (N, n_layers, H)
    y_err_train: np.ndarray,
    h_stacked_val: np.ndarray,
    correct_val: np.ndarray,
    seed: int = 42,
    epochs: int = MLP_EPOCHS,
    batch_size: int = MLP_BATCH_SIZE,
    lr: float = MLP_LR,
    weight_decay: float = MLP_WEIGHT_DECAY,
    patience: int = MLP_PATIENCE,
    env_h_train: Optional[Dict[str, np.ndarray]] = None,
    env_y_err_train: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, Any]:
    """LayerWeightedMLP trained directly as an error classifier.

    Args:
        h_stacked_train: Pooled training activations (N, n_layers, H)
        y_err_train: Binary error labels (N,), where 1 means incorrect
        h_stacked_val: Validation activations
        correct_val: Validation correct labels
        seed: Random seed
        epochs: Number of training epochs
        batch_size: Batch size (per environment if using balanced batching)
        lr: Learning rate
        weight_decay: Weight decay
        patience: Early stopping patience
        env_h_train: Optional dict of per-environment activations for balanced batching
        env_y_err_train: Optional dict of per-environment binary error labels

    The model predicts an error logit z(x) directly. Training mixes:
      - BCE on z(x)
      - pairwise ranking loss between errors and correct predictions
    """
    set_seed(seed, use_torch=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    _, n_layers, H = h_stacked_train.shape

    # Per-layer normalisation (fit on pooled train, apply to all)
    normaliser = PerLayerNormaliser()
    h_train_n  = normaliser.fit_transform(h_stacked_train).astype(np.float32)
    h_val_n    = normaliser.transform(h_stacked_val).astype(np.float32)

    # Check if using balanced per-environment batching
    use_balanced = (
        env_h_train is not None
        and env_y_err_train is not None
    )

    if use_balanced:
        # Create per-environment DataLoaders
        env_loaders = {}
        env_names = list(env_h_train.keys())
        for env_name in env_names:
            h_env_n = normaliser.transform(env_h_train[env_name]).astype(np.float32)
            y_env_bin = env_y_err_train[env_name].astype(np.float32)
            ds = TensorDataset(
                torch.from_numpy(h_env_n),
                torch.from_numpy(y_env_bin),
            )
            env_batch_size = max(1, min(batch_size, len(ds)))
            env_loaders[env_name] = DataLoader(
                ds, batch_size=env_batch_size, shuffle=True, drop_last=False
            )
        print(f"      Using balanced batching across {len(env_names)} environments")
    else:
        # Standard pooled DataLoader
        train_ds = TensorDataset(
            torch.from_numpy(h_train_n),
            torch.from_numpy(y_err_train.astype(np.float32)),
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=min(batch_size, len(train_ds)),
            shuffle=True,
            drop_last=False,
        )

    model = LayerWeightedMLP(n_layers=n_layers, hidden_dim=H).to(device)
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=epochs, eta_min=lr * 0.01)

    # Val tensors
    h_val_t = torch.from_numpy(h_val_n).to(device)

    best = dict(val_aurc=float('inf'), state=None, epoch=0,
                val_error_aurc=float('inf'),
                normaliser=normaliser)

    no_improve = 0

    def next_env_batch(
        env_name: str,
        env_iters: Dict[str, Any],
    ) -> Tuple[torch.Tensor, ...]:
        try:
            return next(env_iters[env_name])
        except StopIteration:
            env_iters[env_name] = iter(env_loaders[env_name])
            return next(env_iters[env_name])

    def compute_training_loss(
        error_logit: torch.Tensor,
        y_err: torch.Tensor,
    ) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(error_logit, y_err)
        rank = pairwise_ranking_loss(error_logit, y_err)
        return (
            MLP_BCE_WEIGHT * bce
            + MLP_PAIRWISE_WEIGHT * rank
        )

    for epoch in range(epochs):
        model.train()

        if use_balanced:
            env_iters = {env: iter(loader) for env, loader in env_loaders.items()}
            steps_per_epoch = max(1, max(len(loader) for loader in env_loaders.values()))
            for _ in range(steps_per_epoch):
                env_losses = []
                for env in env_names:
                    xb, yb_err = next_env_batch(env, env_iters)
                    xb = xb.to(device)
                    yb_err = yb_err.to(device)
                    error_logit, _ = model(xb)
                    env_losses.append(compute_training_loss(error_logit, yb_err))

                env_losses_t = torch.stack(env_losses)
                loss = env_losses_t.mean()
                if len(env_losses) > 1:
                    loss = loss + MLP_ENV_ROBUST_WEIGHT * env_losses_t.std(unbiased=False)

                optimiser.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimiser.step()
        else:
            for xb, yb_err in train_loader:
                xb = xb.to(device)
                yb_err = yb_err.to(device)
                error_logit, _ = model(xb)
                loss = compute_training_loss(error_logit, yb_err)
                optimiser.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimiser.step()

        scheduler.step()

        # Validate on the direct error probability.
        model.eval()
        with torch.no_grad():
            r_val, _ = model(h_val_t)
        r_val_np = r_val.cpu().numpy()
        error_prob_val = logits_to_error_prob(r_val_np)
        aurc = compute_aurc_from_error_prob(error_prob_val, correct_val)

        if aurc < best['val_error_aurc']:
            best.update(
                val_aurc=aurc, epoch=epoch + 1,
                val_error_aurc=aurc,
                state={k: v.cpu().clone() for k, v in model.state_dict().items()},
            )
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience and (epoch + 1) >= MLP_MIN_EPOCHS:
                break

    # Reload best state
    model.load_state_dict(best['state'])
    best['model']  = model
    best['device'] = device

    # Store training-set r statistics for test-time normalisation
    model.eval()
    with torch.no_grad():
        r_tr_all, _ = model(torch.from_numpy(h_train_n).to(device))
    r_tr_np = r_tr_all.cpu().numpy()
    best['r_train_mean'] = float(r_tr_np.mean())
    best['r_train_std']  = float(r_tr_np.std())

    # Layer weights
    best['layer_weights'] = model.get_layer_weights()

    print(f"      MLP best epoch={best['epoch']}, val_error_aurc={best['val_error_aurc']:.4f}")
    weights = best['layer_weights']
    if len(weights) > 1:
        top2 = np.argsort(weights)[::-1][:2]
        print(f"      Layer weights: top-2 layers {top2.tolist()} "
              f"({weights[top2[0]]:.3f}, {weights[top2[1]]:.3f}), "
              f"entropy={(-weights * np.log(weights + 1e-8)).sum():.3f}")
    else:
        print(f"      Layer weights: single layer, weight={weights[0]:.3f}")

    return best


def apply_mlp_probe(
    probe: Dict, h_stacked: np.ndarray, sf: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply trained MLP probe. Returns (normalised_logit, raw_error_logit)."""
    model  = probe['model']
    device = probe['device']
    h_n    = probe['normaliser'].transform(h_stacked).astype(np.float32)
    model.eval()
    with torch.no_grad():
        r_raw_t, _ = model(torch.from_numpy(h_n).to(device))
    r_raw = r_raw_t.cpu().numpy()
    r_n = (r_raw - probe['r_train_mean']) / (probe['r_train_std'] + 1e-8)
    return r_n, r_raw


# POOLED LOO — GENERIC RUNNER


def run_pooled_loo_single_probe(
    dataset_data: Dict[str, Dict[str, Any]],
    layer_modes: List[str],
    model_name: str,
    probe_type: str = 'error_mlp',
    seed: int = 42,
    layer_mode: str = None,
) -> Dict[str, Dict[str, Any]]:
    """Run pooled LOO evaluation using direct error-probability scoring.

    For each held-out dataset:
      1. Pool train/val data from the other N-1 datasets.
      2. Train the LayerWeightedMLP probe on binary error labels.
      3. Evaluate on the held-out test split using sigmoid(probe_logit).
    """
    datasets   = list(dataset_data.keys())
    n_datasets = len(datasets)
    if n_datasets < 2:
        print("  Need ≥ 2 datasets for pooled LOO")
        return {}

    results = {}
    set_seed(seed, use_torch=True)

    for held_out in datasets:
        print(f"\n  Held-out: {held_out}  [probe={probe_type}]")
        train_sources = [d for d in datasets if d != held_out]
        print(f"  Training on: {train_sources}")

        # ── Collect per-environment and pooled train / val ──────────────────
        env_h_train, env_y_err_train = {}, {}
        pooled_h_train, pooled_y_err_train = [], []
        pooled_h_val, pooled_correct_val, pooled_sf_val = [], [], []
        total_train = total_val = 0

        for source in train_sources:
            data      = dataset_data[source]
            A         = data['A']
            y_err     = data['y_err']
            probs     = data['probs']
            ids       = data['ids']
            splits    = data['splits']

            train_ids, val_ids, _ = resolve_splits(splits)
            train_mask = np.array([sid in train_ids for sid in ids])
            val_mask   = np.array([sid in val_ids   for sid in ids])
            h_src, _   = select_layers(A, layer_modes, layer_mode=layer_mode)

            h_tr     = h_src[train_mask]
            y_err_tr = y_err[train_mask]

            env_h_train[source]    = h_tr
            env_y_err_train[source] = y_err_tr

            h_va     = h_src[val_mask]
            y_err_va = y_err[val_mask]
            probs_va = probs[val_mask]

            pooled_h_train.append(h_tr)
            pooled_y_err_train.append(y_err_tr)
            pooled_h_val.append(h_va)
            pooled_correct_val.append((1 - y_err_va).astype(np.int64))
            pooled_sf_val.append(compute_softmax_features(probs_va))
            total_train += len(h_tr)
            total_val   += len(h_va)

        h_train_pooled     = np.concatenate(pooled_h_train,    axis=0)
        y_err_train_pooled = np.concatenate(pooled_y_err_train, axis=0)
        h_val_pooled       = np.concatenate(pooled_h_val,       axis=0)
        correct_val_pooled = np.concatenate(pooled_correct_val, axis=0)
        sf_val_pooled      = np.concatenate(pooled_sf_val,      axis=0)

        print(f"    Pooled train={total_train}, val={total_val}, "
              f"shape={h_train_pooled.shape}, n_envs={len(train_sources)}")

        # ── Direct binary error labels ─────────────────────────────────────
        print(f"    Direct error probe: train error rate="
              f"{y_err_train_pooled.mean():.4f}")

        # ── Train probe ─────────────────────────────────────────────────────
        probe = train_mlp_probe(
            h_train_pooled, y_err_train_pooled,
            h_val_pooled,   correct_val_pooled,
            seed=seed,
            env_h_train=env_h_train,
            env_y_err_train=env_y_err_train,
        )

        # ── Val sanity check ────────────────────────────────────────────────
        s_val_raw = apply_mlp_probe(probe, h_val_pooled, sf_val_pooled)[1]
        msp_val   = sf_val_pooled[:, 0]
        aurc_msp_val   = compute_aurc(msp_val, correct_val_pooled)
        aurc_probe_val = compute_aurc_from_error_prob(
            logits_to_error_prob(s_val_raw), correct_val_pooled
        )
        print(f"    Val AURC: MSP={aurc_msp_val:.4f}, Probe={aurc_probe_val:.4f}")

        # ── Evaluate on held-out test split ─────────────────────────────────
        held      = dataset_data[held_out]
        h_held, _ = select_layers(held['A'], layer_modes, layer_mode=layer_mode)
        _, _, test_ids_held = resolve_splits(held['splits'])
        test_mask   = np.array([sid in test_ids_held for sid in held['ids']])
        h_test      = h_held[test_mask]
        sf_test     = compute_softmax_features(held['probs'][test_mask])
        msp_test    = sf_test[:, 0]
        y_err_test  = held['y_err'][test_mask]
        correct_test = np.array(
            [int(held['correct_lookup'][sid]) for sid, k in zip(held['ids'], test_mask) if k],
            dtype=np.int64)

        r_test_n, r_test_raw = apply_mlp_probe(probe, h_test, sf_test)

        aurc_msp = compute_aurc(msp_test, correct_test)
        probe_score = logits_to_error_prob(r_test_raw)
        _, aurc_probe, delta_probe, p_value_probe = permutation_test_against_msp(
            probe_score, msp_test, correct_test, seed=seed + 2)
        r_corr_yerr   = float(np.corrcoef(r_test_n, y_err_test)[0, 1]
                              if y_err_test.std() > 0 else 0.0)
        msp_corr_yerr = float(np.corrcoef(1 - msp_test, y_err_test)[0, 1]
                              if y_err_test.std() > 0 else 0.0)

        sig = "*" if p_value_probe < 0.05 else ""
        print(f"    [OOD] AURC MSP={aurc_msp:.4f}, Probe={aurc_probe:.4f}, "
              f"Δ={delta_probe:+.4f}{sig}  r_corr={r_corr_yerr:+.3f}")

        # ── IID evaluation on training-source test splits ───────────────────
        layer_weights_out = probe['layer_weights'].tolist() if 'layer_weights' in probe else None
        if layer_weights_out and len(layer_weights_out) > 1:
            top_k = min(3, len(layer_weights_out))
            top_idx = np.argsort(probe['layer_weights'])[::-1][:top_k]
            print(f"    Layer importance top-{top_k}: {top_idx.tolist()} "
                  f"{probe['layer_weights'][top_idx].tolist()}")

        iid_results = {}
        for source in train_sources:
            src      = dataset_data[source]
            h_s, _   = select_layers(src['A'], layer_modes, layer_mode=layer_mode)
            _, _, te  = resolve_splits(src['splits'])
            tmask     = np.array([sid in te for sid in src['ids']])
            sf_s      = compute_softmax_features(src['probs'][tmask])
            msp_s     = sf_s[:, 0]
            y_err_s   = src['y_err'][tmask]
            correct_s = np.array(
                [int(src['correct_lookup'][sid]) for sid, k in zip(src['ids'], tmask) if k],
                dtype=np.int64)

            r_s_n, r_s_raw = apply_mlp_probe(probe, h_s[tmask], sf_s)
            aurc_msp_s     = compute_aurc(msp_s, correct_s)
            probe_score_s  = logits_to_error_prob(r_s_raw)
            aurc_probe_s   = compute_aurc_from_error_prob(probe_score_s, correct_s)
            r_corr_s       = float(np.corrcoef(r_s_n, y_err_s)[0, 1]
                                   if y_err_s.std() > 0 else 0.0)
            test_ids_s = [sid for sid, k in zip(src['ids'], tmask) if k]
            iid_results[source] = {
                'n_test':      int(tmask.sum()),
                'aurc_msp':    float(aurc_msp_s),
                'aurc_probe':  float(aurc_probe_s),
                'delta_probe': float(aurc_probe_s - aurc_msp_s),
                'r_corr_yerr': float(r_corr_s),
                'test_ids':    test_ids_s,
                'y_err':       [int(x) for x in y_err_s],
                'probe_score': [float(x) for x in probe_score_s],
                'msp':         [float(x) for x in msp_s],
            }

        print("    [IID] (training sources):")
        for k, v in iid_results.items():
            print(f"         {k}: r={v['r_corr_yerr']:+.3f}  "
                  f"probe:{v['delta_probe']:+.4f}")

        test_ids_out = [sid for sid, k in zip(held['ids'], test_mask) if k]
        results[held_out] = {
            'held_out':       held_out,
            'probe_type':     probe_type,
            'layer_modes':    layer_modes,
            'n_train_pooled': total_train,
            'n_val_pooled':   total_val,
            'n_test':         int(test_mask.sum()),
            'aurc_msp':       float(aurc_msp),
            'aurc_probe':     float(aurc_probe),
            'delta_probe':    float(delta_probe),
            'p_value_probe':  float(p_value_probe),
            'r_corr_yerr':    float(r_corr_yerr),
            'msp_corr_yerr':  float(msp_corr_yerr),
            'val_aurc':       float(probe['val_aurc']),
            'best_epoch':     probe.get('epoch'),
            'layer_weights':  layer_weights_out,
            'iid_results':    iid_results,
            'test_ids':       test_ids_out,
            'y_err':          [int(x) for x in y_err_test],
            'probe_score':    [float(x) for x in probe_score],
            'msp':            [float(x) for x in msp_test],
        }

    return results


def run_single_source_transfer(
    dataset_data: Dict[str, Dict[str, Any]],
    layer_modes: List[str],
    model_name: str,
    probe_type: str = 'error_mlp',
    seed: int = 42,
    layer_mode: str = None,
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Single-source transfer: train on one dataset, evaluate on all others.

    Uses the direct error-probability score only.

    Returns:
        Nested dict: results[source][target] = metrics dict.
        source == target entries are IID; all others are OOD.
    """
    datasets   = list(dataset_data.keys())
    n_datasets = len(datasets)
    if n_datasets < 2:
        print("  Need ≥ 2 datasets for transfer evaluation")
        return {}

    results = {}
    set_seed(seed, use_torch=True)

    for source in datasets:
        print(f"\n  Source: {source}  [probe={probe_type}]")
        src_data = dataset_data[source]

        train_ids, val_ids, _ = resolve_splits(src_data['splits'])
        train_mask = np.array([sid in train_ids for sid in src_data['ids']])
        val_mask   = np.array([sid in val_ids   for sid in src_data['ids']])
        h_src, _   = select_layers(src_data['A'], layer_modes, layer_mode=layer_mode)

        h_train     = h_src[train_mask]
        y_err_train = src_data['y_err'][train_mask]

        h_val       = h_src[val_mask]
        y_err_val   = src_data['y_err'][val_mask]
        correct_val = (1 - y_err_val).astype(np.int64)
        sf_val      = compute_softmax_features(src_data['probs'][val_mask])
        print(f"    Train={len(h_train)}, Val={len(h_val)}, shape={h_train.shape}")

        # ── Direct binary error labels ─────────────────────────────────────
        print(f"    Direct error probe: train error rate={y_err_train.mean():.4f}")

        # ── Train probe ─────────────────────────────────────────────────────
        probe = train_mlp_probe(
            h_train, y_err_train, h_val, correct_val,
            seed=seed,
        )

        # ── Val sanity check ────────────────────────────────────────────────
        s_val_raw  = apply_mlp_probe(probe, h_val, sf_val)[1]
        msp_val    = sf_val[:, 0]
        aurc_msp_v = compute_aurc(msp_val, correct_val)
        aurc_probe_v = compute_aurc_from_error_prob(
            logits_to_error_prob(s_val_raw), correct_val)
        print(f"    Probe val AURC={aurc_probe_v:.4f}  (MSP={aurc_msp_v:.4f})")

        layer_weights_out = probe['layer_weights'].tolist() if 'layer_weights' in probe else None
        if layer_weights_out and len(layer_weights_out) > 1:
            top_k  = min(3, len(layer_weights_out))
            top_idx = np.argsort(probe['layer_weights'])[::-1][:top_k]
            print(f"    Layer importance top-{top_k}: {top_idx.tolist()} "
                  f"{probe['layer_weights'][top_idx].tolist()}")

        # ── Evaluate on all target datasets ─────────────────────────────────
        source_results = {}
        for target in datasets:
            is_iid = (target == source)
            tag    = "IID" if is_iid else "OOD"
            tgt    = dataset_data[target]
            h_t, _ = select_layers(tgt['A'], layer_modes, layer_mode=layer_mode)
            _, _, te_t = resolve_splits(tgt['splits'])
            tmask  = np.array([sid in te_t for sid in tgt['ids']])

            sf_t      = compute_softmax_features(tgt['probs'][tmask])
            msp_t     = sf_t[:, 0]
            y_err_t   = tgt['y_err'][tmask]
            correct_t = np.array(
                [int(tgt['correct_lookup'][sid]) for sid, k in zip(tgt['ids'], tmask) if k],
                dtype=np.int64)

            r_t_n, r_t_raw = apply_mlp_probe(probe, h_t[tmask], sf_t)

            aurc_msp_t = compute_aurc(msp_t, correct_t)
            probe_score_t = logits_to_error_prob(r_t_raw)
            _, aurc_probe_t, delta_probe_t, p_probe_t = permutation_test_against_msp(
                probe_score_t, msp_t, correct_t, seed=seed + 2)
            r_corr_t = float(np.corrcoef(r_t_n, y_err_t)[0, 1]
                             if y_err_t.std() > 0 else 0.0)

            sig = "*" if p_probe_t < 0.05 else ""
            print(f"    [{tag}] {target}: r={r_corr_t:+.3f}  "
                  f"probe:{delta_probe_t:+.4f}{sig}")

            test_ids_t = [sid for sid, k in zip(tgt['ids'], tmask) if k]
            source_results[target] = {
                'source':        source,
                'target':        target,
                'is_iid':        is_iid,
                'probe_type':    probe_type,
                'layer_modes':   layer_modes,
                'n_train':       len(h_train),
                'n_val':         len(h_val),
                'n_test':        int(tmask.sum()),
                'aurc_msp':      float(aurc_msp_t),
                'aurc_probe':    float(aurc_probe_t),
                'delta_probe':   float(delta_probe_t),
                'p_value_probe': float(p_probe_t),
                'r_corr_yerr':   float(r_corr_t),
                'val_aurc':      float(probe['val_aurc']),
                'best_epoch':    probe.get('epoch'),
                'layer_weights': layer_weights_out,
                'test_ids':      test_ids_t,
                'y_err':         [int(x) for x in y_err_t],
                'probe_score':   [float(x) for x in probe_score_t],
                'msp':           [float(x) for x in msp_t],
            }

        results[source] = source_results

    return results


def print_single_source_table(results: Dict[str, Dict[str, Any]], probe_type: str, layer_modes: List[str]):
    """Print source→target transfer matrix (Δ Probe only)."""
    if not results:
        return
    sources = list(results.keys())
    targets = list(results[sources[0]].keys())
    w = 90
    print(f"\n{'='*w}")
    print(f"SINGLE-SOURCE TRANSFER  [probe={probe_type}, layers={layer_modes}]")
    print("\nΔ Probe AURC (negative = beats MSP):")
    header = f"  {'Source':<22}"
    for tgt in targets:
        header += f" {tgt[:12]:>13}"
    print(header)
    print(f"  {'-'*(w-2)}")
    for src in sources:
        row = f"  {src:<22}"
        for tgt in targets:
            r   = results[src][tgt]
            val = r['delta_probe']
            sig = "*" if r['p_value_probe'] < 0.05 else " "
            mrk = "◆" if r['is_iid'] else " "
            row += f" {val:>+11.4f}{sig}{mrk}"
        print(row)
    print(f"  {'-'*(w-2)}")
    ood = [(src, tgt, r) for src in sources for tgt, r in results[src].items() if not r['is_iid']]
    deltas  = [r['delta_probe'] for _, _, r in ood]
    n_beats = sum(d < 0 for d in deltas)
    n_sig   = sum(r['p_value_probe'] < 0.05 for _, _, r in ood)
    print(f"  OOD summary: {n_beats}/{len(ood)} beat MSP, {n_sig} significant, "
          f"mean Δ={np.mean(deltas):+.4f}  ◆=IID")
    print(f"  {'='*w}")


def print_pooled_loo_table(results: Dict[str, Any], probe_type: str, layer_modes: List[str]):
    """Print pooled-LOO results table."""
    if not results:
        return
    w = 110
    print(f"\n{'='*w}")
    print(f"POOLED LOO  [probe={probe_type}, layers={layer_modes}]")
    print(f"  {'='*w}")
    print(f"  {'Held-Out':<22} {'n':>5} {'MSP':>8} {'Probe':>8} "
          f"{'Δ Probe':>9} {'p-val':>7} {'r-corr':>8}")
    print(f"  {'-'*(w-2)}")
    for ho, r in results.items():
        sig = "*" if r['p_value_probe'] < 0.05 else " "
        print(f"  {ho:<22} {r['n_test']:>5} {r['aurc_msp']:>8.4f} "
              f"{r['aurc_probe']:>8.4f} {r['delta_probe']:>+8.4f}{sig} "
              f"{r['p_value_probe']:>7.3f} {r['r_corr_yerr']:>+8.3f}")
    print(f"  {'-'*(w-2)}")
    deltas  = [r['delta_probe'] for r in results.values()]
    n_beats = sum(d < 0 for d in deltas)
    n_sig   = sum(r['p_value_probe'] < 0.05 for r in results.values())
    print(f"  Summary: {n_beats}/{len(results)} beat MSP, {n_sig} significant, "
          f"mean Δ={np.mean(deltas):+.4f} ± {np.std(deltas):.4f}")
    print(f"  Mean r-corr = {np.mean([r['r_corr_yerr'] for r in results.values()]):.3f}")
    print(f"  {'='*w}")



def process_model(
    model_name: str,
    s2lab_dir: Path,
    layer_mode: str,
    eval_mode: str = 'pooled_loo',
) -> Dict[str, Any]:
    """Load data for one model and run direct error-probe evaluation."""
    layer_modes = resolve_layer_modes(layer_mode)

    print("\n" + "=" * 100)
    print(f"MODEL: {model_name}  layer_mode={layer_mode} {layer_modes}  eval_mode={eval_mode}")
    print("=" * 100)

    set_seed(RANDOM_STATE, use_torch=True)
    model_dir  = s2lab_dir / model_name
    output_dir = model_dir / "baselines"
    labels_dir = model_dir / LABELS_FOLDER

    if not model_dir.exists():
        print(f"  Model directory not found: {model_dir}")
        return {}

    active = get_available_datasets(model_dir, model_name)
    print(f"Active datasets: {active}")

    from concurrent.futures import ThreadPoolExecutor

    def _load_dataset(dataset):
        act_file    = str(model_dir / f"{model_name}_{dataset}_{CONFIG_KEY}_activations.pt")
        labels_file = str(labels_dir / f"labels_{model_name}_{dataset}_{CONFIG_KEY}.json")
        if not os.path.exists(act_file) or not os.path.exists(labels_file):
            return dataset, None

        A, y_err, probs, logits, ids, correct_lookup, _ = \
            load_activations_and_labels(act_file, labels_file)
        if len(A) == 0:
            return dataset, None
        print(f"  {dataset}: {len(A)} samples, {A.shape[1]} layers, dim={A.shape[2]}")

        splits = load_splits(model_dir, dataset)
        if splits is None:
            raise FileNotFoundError(
                f"unified_splits.pkl not found or missing dataset '{dataset}' "
                f"in {model_dir}"
            )

        return dataset, {
            'A': A, 'y_err': y_err, 'probs': probs, 'logits': logits,
            'ids': ids, 'correct_lookup': correct_lookup, 'splits': splits,
        }

    dataset_data: Dict[str, Dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=min(len(active), 5)) as pool:
        for dataset, data in pool.map(_load_dataset, active):
            if data is not None:
                dataset_data[dataset] = data

    if len(dataset_data) < 2:
        print("  Need ≥ 2 datasets — skipping")
        return {}

    output_dir.mkdir(parents=True, exist_ok=True)

    mlp_config = {
        'config_key':          CONFIG_KEY,
        'layer_mode':          layer_mode,
        'layer_modes':         layer_modes,
        'n_permutations':      N_PERMUTATIONS,
        'mlp_proj_dim':        MLP_PROJ_DIM,
        'mlp_epochs':          MLP_EPOCHS,
        'mlp_batch_size':      MLP_BATCH_SIZE,
        'mlp_lr':              MLP_LR,
        'mlp_weight_decay':    MLP_WEIGHT_DECAY,
        'mlp_patience':        MLP_PATIENCE,
        'mlp_attn_hidden':     MLP_ATTN_HIDDEN,
        'mlp_bce_weight':      MLP_BCE_WEIGHT,
        'mlp_pairwise_weight': MLP_PAIRWISE_WEIGHT,
        'mlp_env_robust_weight': MLP_ENV_ROBUST_WEIGHT,
    }

    if eval_mode == 'single_source':
        results = run_single_source_transfer(
            dataset_data, layer_modes, model_name,
            seed=RANDOM_STATE, layer_mode=layer_mode,
        )
        if not results:
            return {}

        print_single_source_table(results, 'error_mlp', layer_modes)

        ood = [r for src in results for tgt, r in results[src].items() if not r['is_iid']]
        deltas  = [r['delta_probe'] for r in ood]
        n_beats = sum(d < 0 for d in deltas)
        n_sig   = sum(r['p_value_probe'] < 0.05 for r in ood)
        r_corrs = [r['r_corr_yerr'] for r in ood]

        out_file = output_dir / f"error_probe_single_source_{layer_mode}_{CONFIG_KEY}.json"
        with open(out_file, 'w') as f:
            json.dump({
                'model':          model_name,
                'eval_mode':      'single_source',
                'config':         mlp_config,
                'transfer_matrix': results,
                'summary_ood': {
                    'n_ood_pairs':         len(ood),
                    'n_beats_msp':   n_beats,
                    'n_significant': n_sig,
                    'mean_delta':    float(np.mean(deltas)) if deltas else 0.0,
                    'std_delta':     float(np.std(deltas))  if deltas else 0.0,
                    'mean_r_corr':         float(np.mean(r_corrs)) if r_corrs else 0.0,
                },
            }, f, indent=2)
        print(f"\n  Saved: {out_file}")

    else:
        results = run_pooled_loo_single_probe(
            dataset_data, layer_modes, model_name,
            seed=RANDOM_STATE, layer_mode=layer_mode,
        )
        if not results:
            return {}

        print_pooled_loo_table(results, 'error_mlp', layer_modes)

        deltas  = [r['delta_probe'] for r in results.values()]
        n_beats = sum(d < 0 for d in deltas)
        n_sig   = sum(r['p_value_probe'] < 0.05 for r in results.values())

        out_file = output_dir / f"error_probe_pooled_loo_{layer_mode}_{CONFIG_KEY}.json"
        with open(out_file, 'w') as f:
            json.dump({
                'model':        model_name,
                'eval_mode':    'pooled_loo',
                'config':       mlp_config,
                'per_held_out': results,
                'summary': {
                    'n_held_out':          len(results),
                    'n_beats_msp':   n_beats,
                    'n_significant': n_sig,
                    'mean_delta':    float(np.mean(deltas)) if deltas else 0.0,
                    'std_delta':     float(np.std(deltas))  if deltas else 0.0,
                    'mean_r_corr':         float(np.mean([r['r_corr_yerr'] for r in results.values()])),
                },
            }, f, indent=2)
        print(f"\n  Saved: {out_file}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Direct Error Probe — LayerWeightedMLP")
    parser.add_argument('--models',     nargs='+',  default=MODELS)
    parser.add_argument('--s2lab-dir',  type=str,   default='../activations',
                        help="Path to activations directory")
    parser.add_argument('--layer-mode', type=str,   default=DEFAULT_LAYER_MODE,
                        choices=list(LAYER_MODE_COMBINATIONS.keys()) + list(LAYER_RANGE_MODES.keys()))
    parser.add_argument('--eval-mode',  type=str,   default='pooled_loo',
                        choices=['pooled_loo', 'single_source'])
    parser.add_argument('--no-log',     action='store_true')
    args = parser.parse_args()

    s2lab_dir = Path(args.s2lab_dir)
    tag       = f"{args.eval_mode}_{args.layer_mode}"

    log_path = None
    if not args.no_log:
        log_dir  = Path(__file__).parent / "logs"
        log_path = setup_logging(log_dir, tag)
        print(f"Logging to: {log_path}")
        print(f"Run started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Arguments: {vars(args)}\n")

    all_model_results: Dict[str, Any] = {}

    for model in args.models:
        result = process_model(
            model, s2lab_dir, args.layer_mode,
            eval_mode=args.eval_mode,
        )
        if result:
            all_model_results[model] = result

    # Cross-model summary
    if all_model_results:
        w = 90
        print("\n" + "=" * w)
        print(f"CROSS-MODEL SUMMARY  [eval_mode={args.eval_mode}, layer_mode={args.layer_mode}]")
        print("=" * w)
        print(f"{'Model':<35}  {'beats|sig|mean Δ':>22}")
        print("-" * w)

        for model_name, r in all_model_results.items():
            if args.eval_mode == 'single_source':
                deltas = []
                sig_count = 0
                for src in r:
                    for tgt in r[src]:
                        if not r[src][tgt]['is_iid']:
                            deltas.append(r[src][tgt]['delta_probe'])
                            if r[src][tgt].get('p_value_probe', 1.0) < 0.05:
                                sig_count += 1
                n     = len(deltas)
                beats = sum(d < 0 for d in deltas)
                cell  = f"{beats}/{n} {sig_count}/{n} {np.mean(deltas):+.4f}" if n > 0 else "N/A"
            else:
                deltas    = [r[ds]['delta_probe'] for ds in r]
                n         = len(deltas)
                beats     = sum(d < 0 for d in deltas)
                sig_count = sum(r[ds].get('p_value_probe', 1.0) < 0.05 for ds in r)
                cell      = f"{beats}/{n} {sig_count}/{n} {np.mean(deltas):+.4f}"

            print(f"{model_name:<35}  {cell:>22}")
        print("=" * w)

    if log_path is not None:
        print(f"\nRun completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Log: {log_path}")
        close_logging()
