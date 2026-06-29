"""Regenerate unified_splits.pkl for all models.

Creates stratified 65/15/20 train/val/test splits per dataset per model.
"""

import json
import pickle
import re
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

ACTIVATIONS_ROOT = Path("/activations")
CONFIG_KEY = "base_icl0"
SEED = 42


def get_valid_ids_and_labels(labels_file: Path) -> tuple[list[str], np.ndarray]:
    with open(labels_file) as f:
        samples = json.load(f)["per_sample"]
    ids, y_err = [], []
    for sid, info in samples.items():
        entry = info.get(CONFIG_KEY, {})
        probs = entry.get("probs", [])
        correct = entry.get("correct")
        if not probs or correct is None:
            continue
        ids.append(str(sid))
        y_err.append(0 if correct else 1)
    return ids, np.array(y_err, dtype=np.int64)


def make_splits(ids: list[str], y_err: np.ndarray, seed: int = SEED) -> dict:
    idx = np.arange(len(ids))
    idx_trainval, idx_test = train_test_split(
        idx, test_size=0.20, stratify=y_err, random_state=seed,
    )
    idx_train, idx_val = train_test_split(
        idx_trainval, test_size=0.15 / 0.80, stratify=y_err[idx_trainval], random_state=seed,
    )
    ids_arr = np.array(ids)
    return {
        "train_ids": list(ids_arr[idx_train]),
        "val_ids": list(ids_arr[idx_val]),
        "test_ids": list(ids_arr[idx_test]),
        "train_pool_ids": list(ids_arr[idx_trainval]),
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Generate unified_splits.pkl")
    parser.add_argument("--models", nargs="*", default=None,
                        help="Models to process (default: all in activations dir)")
    args = parser.parse_args()

    if args.models:
        model_dirs = [ACTIVATIONS_ROOT / m for m in args.models]
    else:
        model_dirs = sorted(d for d in ACTIVATIONS_ROOT.iterdir() if d.is_dir())

    for model_dir in model_dirs:
        if not model_dir.is_dir():
            print(f"SKIP {model_dir.name}: not found")
            continue
        model_name = model_dir.name
        labels_dir = model_dir / "labels"
        if not labels_dir.exists():
            print(f"SKIP {model_name}: no labels dir")
            continue

        # Remove old splits
        old_splits = model_dir / "unified_splits.pkl"
        if old_splits.exists():
            old_splits.unlink()
            print(f"  Removed old {old_splits}")

        pattern = re.compile(
            rf"^labels_{re.escape(model_name)}_(.+)_{re.escape(CONFIG_KEY)}\.json$"
        )
        all_splits = {}
        for lf in sorted(labels_dir.glob(f"labels_{model_name}_*_{CONFIG_KEY}.json")):
            m = pattern.match(lf.name)
            if not m:
                continue
            dataset = m.group(1)
            ids, y_err = get_valid_ids_and_labels(lf)
            if len(ids) == 0:
                print(f"  SKIP {model_name}/{dataset}: no valid samples")
                continue
            splits = make_splits(ids, y_err)
            all_splits[dataset] = splits
            n_tr = len(splits["train_ids"])
            n_va = len(splits["val_ids"])
            n_te = len(splits["test_ids"])
            print(f"  {model_name}/{dataset}: {len(ids)} total -> "
                  f"train={n_tr}, val={n_va}, test={n_te}")

        if all_splits:
            out = model_dir / "unified_splits.pkl"
            with open(out, "wb") as f:
                pickle.dump(all_splits, f)
            print(f"  Saved: {out}\n")


if __name__ == "__main__":
    main()
