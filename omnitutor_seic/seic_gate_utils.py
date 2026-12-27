"""Pure-Python / NumPy gate scaling & grouped cross-validation utilities (zero PyTorch dependency)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


class LowDimStandardizer:
    """Train-fold-only Z-score normalizer for low-dimensional causal trajectories (e.g. 6-d physical or 14-d VLM+phys)."""

    def __init__(self) -> None:
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None

    def fit(self, seqs: Sequence[np.ndarray]) -> "LowDimStandardizer":
        mat = np.concatenate([np.asarray(s, dtype=np.float32) for s in seqs], axis=0)
        mat = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
        self.mean = mat.mean(axis=0).astype(np.float32)
        self.std = np.maximum(mat.std(axis=0).astype(np.float32), 1e-4)
        return self

    def transform(self, s: np.ndarray) -> np.ndarray:
        assert self.mean is not None and self.std is not None
        arr = np.nan_to_num(np.asarray(s, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        return np.clip((arr - self.mean) / self.std, -10.0, 10.0).astype(np.float32)


def make_stratified_group_folds(
    records: Sequence[Dict[str, Any]],
    n_folds: int = 5,
    seed: int = 42,
) -> List[List[int]]:
    """Assign problem-deduplicated groups to n_folds stratified by interaction_type."""
    rng = np.random.default_rng(seed)
    groups: Dict[str, List[int]] = {}
    for idx, rec in enumerate(records):
        groups.setdefault(rec["group_id"], []).append(idx)

    by_nt: Dict[str, List[str]] = {}
    for gid, idxs in sorted(groups.items()):
        nt = records[idxs[0]]["interaction_type"]
        by_nt.setdefault(nt, []).append(gid)

    fold_indices: List[List[int]] = [[] for _ in range(n_folds)]
    fold_sizes = [0] * n_folds
    for nt in sorted(by_nt.keys()):
        gids = list(by_nt[nt])
        rng.shuffle(gids)
        for gid in gids:
            f = int(np.argmin(fold_sizes))
            fold_indices[f].extend(groups[gid])
            fold_sizes[f] += len(groups[gid])
    return [sorted(fi) for fi in fold_indices]


def split_train_fit_val(
    train_recs: Sequence[Dict[str, Any]],
    *,
    n_subfolds: int = 5,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Partition train_recs by problem group_id into strictly disjoint (fit_recs, val_recs)
    so checkpoint selection NEVER touches the exchangeable conformal calibration fold."""
    sub = make_stratified_group_folds(train_recs, n_folds=max(2, int(n_subfolds)), seed=seed)
    val_idx = set(sub[0])
    val_recs = [train_recs[i] for i in sub[0]]
    fit_recs = [train_recs[i] for i in range(len(train_recs)) if i not in val_idx]
    g_fit = {r["group_id"] for r in fit_recs}
    g_val = {r["group_id"] for r in val_recs}
    assert g_fit.isdisjoint(g_val), "Fit/Val group leak!"
    return fit_recs, val_recs
