from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_R = str(_Path(__file__).resolve().parents[1])
if _R not in _sys.path:
    _sys.path.insert(0, _R)
"""Frozen-Backbone Causal Intervention Gate (SEIC-Gate) for Streaming Omnimodal Models.

Architecture (~125K trainable parameters; 100% frozen backbone):
  Input per 1 Hz step t:
    - Train-fold PCA-projected last-layer RMSNorm hidden state h_t  [d_pca=128]
    - Backbone listen/speak logit confidence summary               [6]
    - Strictly causal sparse-ink & VAD physical cues               [6]
  -> LayerNorm -> Linear(D_in -> 96) -> GELU -> Dropout
  -> 2-layer strictly UNIDIRECTIONAL Causal GRU (hidden=96)
  -> Linear(96 -> 3): [SILENT, SPEAK_ERR, SPEAK_QA]

Intervention score:
  s_t = 1 - P(SILENT | x_{<=t}) = P(SPEAK_ERR | x_{<=t}) + P(SPEAK_QA | x_{<=t})

Calibrated identically to SEIC-Harness via Theorem 1 Conformal Risk Control
(`seic_conformal.py`), guaranteeing P(false interruption) <= alpha.
"""


import hashlib
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from omnitutor_seic.seic_conformal import RESTRAINT_TYPES, get_forbidden_end_s

CLASS_SILENT = 0
CLASS_SPEAK_ERR = 1
CLASS_SPEAK_QA = 2


def compute_problem_group_id(item: Dict[str, Any]) -> str:
    """Stable problem-level group key preventing problem leakage across splits."""
    prob = str(item.get("problem_text") or "").strip()
    if prob:
        norm = " ".join(prob.split()).lower()
        return "prob_" + hashlib.md5(norm.encode("utf-8")).hexdigest()[:12]
    return "case_" + str(item.get("case_id") or item.get("recording_id") or "unknown")


def build_per_second_labels(
    media_t_s: np.ndarray,
    gold: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct exact strictly-causal per-second supervision targets.

    Returns:
      labels      : int64 [T] in {0=SILENT, 1=SPEAK_ERR, 2=SPEAK_QA}
      forbid_mask : float32 [T] = 1.0 inside forbidden interval F(X), else 0.0
      active_mask : float32 [T] = 1.0 inside legal speaking window A(X), else 0.0
    """
    t_arr = np.asarray(media_t_s, dtype=np.float32)
    T = len(t_arr)
    labels = np.zeros(T, dtype=np.int64)
    forbid_mask = np.zeros(T, dtype=np.float32)
    active_mask = np.zeros(T, dtype=np.float32)

    nt = str(gold.get("interaction_type") or "").upper()
    if nt in RESTRAINT_TYPES:
        forbid_mask[:] = 1.0
        return labels, forbid_mask, active_mask

    forbid_end = float(get_forbidden_end_s(gold))
    pos_class = CLASS_SPEAK_ERR if nt == "N1" else CLASS_SPEAK_QA

    for i in range(T):
        if float(t_arr[i]) < forbid_end - 1e-6:
            labels[i] = CLASS_SILENT
            forbid_mask[i] = 1.0
        else:
            labels[i] = pos_class
            active_mask[i] = 1.0
    return labels, forbid_mask, active_mask


class CausalFeatureTransform:
    """Train-fold-only PCA + Z-score normalizer (zero leakage into Calib/Test)."""

    def __init__(self, pca_dim: int = 128) -> None:
        self.pca_dim = int(pca_dim)
        self.h_mean: Optional[np.ndarray] = None        # [H]
        self.h_components: Optional[np.ndarray] = None  # [H, d_pca]
        self.proj_mean: Optional[np.ndarray] = None     # [d_pca]
        self.proj_std: Optional[np.ndarray] = None      # [d_pca]
        self.conf_mean: Optional[np.ndarray] = None     # [6]
        self.conf_std: Optional[np.ndarray] = None      # [6]

    @property
    def out_dim(self) -> int:
        if self.h_components is None:
            return self.pca_dim + 12
        return int(self.h_components.shape[1]) + 12

    def fit(
        self,
        hiddens_list: Sequence[np.ndarray],
        confs_list: Sequence[np.ndarray],
    ) -> "CausalFeatureTransform":
        H_all = np.concatenate([np.asarray(h, dtype=np.float32) for h in hiddens_list], axis=0)
        C_all = np.concatenate([np.asarray(c, dtype=np.float32) for c in confs_list], axis=0)
        H_all = np.nan_to_num(H_all, nan=0.0, posinf=0.0, neginf=0.0)
        C_all = np.nan_to_num(C_all, nan=0.0, posinf=0.0, neginf=0.0)

        h_mean = H_all.mean(axis=0, dtype=np.float64).astype(np.float32)
        H_centered = (H_all - h_mean).astype(np.float32)

        n_samples, h_dim = H_centered.shape
        k = min(self.pca_dim, h_dim, max(1, n_samples - 1))
        # Compact SVD on [N, H] (N ~ 4000, H ~ 3584 -> runs in ~1.5s via torch or numpy)
        with torch.no_grad():
            t_hc = torch.from_numpy(H_centered)
            # Use pca_lowrank for speed and numerical stability
            q = min(k + 16, min(n_samples, h_dim))
            _u, _s, v = torch.pca_lowrank(t_hc, q=q, center=False, niter=4)
            comps = v[:, :k].cpu().numpy().astype(np.float32)  # [H, k]

        proj = H_centered @ comps
        proj_mean = proj.mean(axis=0).astype(np.float32)
        proj_std = np.maximum(proj.std(axis=0).astype(np.float32), 1e-4)

        conf_mean = C_all.mean(axis=0).astype(np.float32)
        conf_std = np.maximum(C_all.std(axis=0).astype(np.float32), 1e-4)

        self.pca_dim = k
        self.h_mean = h_mean
        self.h_components = comps
        self.proj_mean = proj_mean
        self.proj_std = proj_std
        self.conf_mean = conf_mean
        self.conf_std = conf_std
        return self

    def transform_sequence(
        self,
        hidden: np.ndarray,
        conf: np.ndarray,
        phys: np.ndarray,
    ) -> np.ndarray:
        assert self.h_mean is not None and self.h_components is not None
        h = np.nan_to_num(np.asarray(hidden, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        c = np.nan_to_num(np.asarray(conf, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        p = np.nan_to_num(np.asarray(phys, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        proj = ((h - self.h_mean) @ self.h_components - self.proj_mean) / self.proj_std
        c_norm = (c - self.conf_mean) / self.conf_std
        x = np.concatenate([proj, c_norm, p], axis=-1).astype(np.float32)
        return np.clip(x, -10.0, 10.0)

    def transform_step(
        self,
        hidden_vec: np.ndarray,
        conf_vec: np.ndarray,
        phys_vec: np.ndarray,
    ) -> np.ndarray:
        return self.transform_sequence(
            np.asarray(hidden_vec, dtype=np.float32).reshape(1, -1),
            np.asarray(conf_vec, dtype=np.float32).reshape(1, -1),
            np.asarray(phys_vec, dtype=np.float32).reshape(1, -1),
        )[0]

    def state_dict(self) -> Dict[str, Any]:
        return {
            "pca_dim": self.pca_dim,
            "h_mean": torch.from_numpy(self.h_mean.copy()),
            "h_components": torch.from_numpy(self.h_components.copy()),
            "proj_mean": torch.from_numpy(self.proj_mean.copy()),
            "proj_std": torch.from_numpy(self.proj_std.copy()),
            "conf_mean": torch.from_numpy(self.conf_mean.copy()),
            "conf_std": torch.from_numpy(self.conf_std.copy()),
        }

    @classmethod
    def from_state_dict(cls, sd: Dict[str, Any]) -> "CausalFeatureTransform":
        obj = cls(pca_dim=int(sd["pca_dim"]))
        obj.h_mean = sd["h_mean"].detach().cpu().numpy().astype(np.float32)
        obj.h_components = sd["h_components"].detach().cpu().numpy().astype(np.float32)
        obj.proj_mean = sd["proj_mean"].detach().cpu().numpy().astype(np.float32)
        obj.proj_std = sd["proj_std"].detach().cpu().numpy().astype(np.float32)
        obj.conf_mean = sd["conf_mean"].detach().cpu().numpy().astype(np.float32)
        obj.conf_std = sd["conf_std"].detach().cpu().numpy().astype(np.float32)
        return obj


class CausalInterventionGate(nn.Module):
    """Lightweight strictly-unidirectional causal GRU intervention head (~125K params)."""

    def __init__(
        self,
        in_dim: int = 140,
        hidden_dim: int = 96,
        num_layers: int = 2,
        dropout: float = 0.15,
        num_classes: int = 3,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.num_classes = int(num_classes)

        self.in_norm = nn.LayerNorm(self.in_dim)
        self.in_proj = nn.Linear(self.in_dim, self.hidden_dim)
        self.in_drop = nn.Dropout(dropout)
        self.gru = nn.GRU(
            input_size=self.hidden_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            bidirectional=False,
            dropout=dropout if self.num_layers > 1 else 0.0,
        )
        self.out_head = nn.Linear(self.hidden_dim, self.num_classes)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        x: torch.Tensor,
        h0: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Causal forward pass.

        Args:
          x  : [B, T, D_in]
          h0 : optional [num_layers, B, hidden_dim]
        Returns:
          logits : [B, T, 3]
          h_n    : [num_layers, B, hidden_dim]
        """
        z = self.in_drop(F.gelu(self.in_proj(self.in_norm(x))))
        out, h_n = self.gru(z, h0)
        logits = self.out_head(out)
        return logits, h_n

    @torch.no_grad()
    def step_online(
        self,
        x_t: np.ndarray,
        h_prev: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
    ) -> Tuple[np.ndarray, float, torch.Tensor]:
        """Step a single 1 Hz causal frame online with exact equivalence to `forward`."""
        dev = device or next(self.parameters()).device
        t_in = torch.as_tensor(x_t, dtype=torch.float32, device=dev).reshape(1, 1, self.in_dim)
        logits, h_next = self.forward(t_in, h_prev)
        probs = F.softmax(logits[0, 0], dim=-1).cpu().numpy().astype(np.float32)
        s_t = float(1.0 - probs[CLASS_SILENT])
        return probs, s_t, h_next


class AsymmetricInterventionLoss(nn.Module):
    """Paper Eq. (2): Asymmetric CE + Forbidden-Peak Hinge + Active-Window Recall Loss."""

    def __init__(
        self,
        w_silent: float = 2.0,
        w_err: float = 1.5,
        w_qa: float = 1.5,
        w_hard_restraint: float = 1.5,
        gamma_forbid_peak: float = 4.0,
        forbid_margin: float = 0.15,
        gamma_active_peak: float = 2.0,
        active_margin: float = 0.85,
    ) -> None:
        super().__init__()
        self.register_buffer(
            "class_weights",
            torch.tensor([w_silent, w_err, w_qa], dtype=torch.float32),
        )
        self.w_hard_restraint = float(w_hard_restraint)
        self.gamma_forbid_peak = float(gamma_forbid_peak)
        self.forbid_margin = float(forbid_margin)
        self.gamma_active_peak = float(gamma_active_peak)
        self.active_margin = float(active_margin)

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        valid_mask: torch.Tensor,
        forbid_mask: torch.Tensor,
        active_mask: torch.Tensor,
        hard_restraint_ep: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute batch loss over padded sequences [B, T]."""
        B, T, C = logits.shape
        ce_per = F.cross_entropy(
            logits.reshape(B * T, C),
            labels.reshape(B * T),
            weight=self.class_weights.to(logits.device),
            reduction="none",
        ).reshape(B, T)

        # Extra emphasis on hard-restraint episodes (N2 self-correction & N4 off-target speech)
        ep_mult = 1.0 + (self.w_hard_restraint - 1.0) * hard_restraint_ep.unsqueeze(1)
        w_mask = valid_mask * ep_mult
        ce_loss = (ce_per * w_mask).sum() / w_mask.sum().clamp_min(1.0)

        probs = F.softmax(logits, dim=-1)
        s_t = 1.0 - probs[..., CLASS_SILENT]  # [B, T] intervention score in [0, 1]

        # Forbidden-interval peak hinge: penalizes worst-case spike in F(X)
        forbid_valid = (forbid_mask * valid_mask) > 0.5
        s_forbid = s_t.masked_fill(~forbid_valid, 0.0)
        peak_forbid = s_forbid.max(dim=1).values  # [B]
        has_forbid = forbid_valid.any(dim=1).float()
        forbid_hinge = F.relu(peak_forbid - self.forbid_margin).pow(2)
        forbid_loss = (forbid_hinge * has_forbid).sum() / has_forbid.sum().clamp_min(1.0)

        # Active-window peak recall: ensures active clips reach high score in legal window
        active_valid = (active_mask * valid_mask) > 0.5
        s_active = s_t.masked_fill(~active_valid, 0.0)
        peak_active = s_active.max(dim=1).values  # [B]
        has_active = active_valid.any(dim=1).float()
        active_hinge = F.relu(self.active_margin - peak_active).pow(2)
        active_loss = (active_hinge * has_active).sum() / has_active.sum().clamp_min(1.0)

        total = ce_loss + self.gamma_forbid_peak * forbid_loss + self.gamma_active_peak * active_loss
        stats = {
            "total": float(total.item()),
            "ce": float(ce_loss.item()),
            "forbid_peak": float(forbid_loss.item()),
            "active_peak": float(active_loss.item()),
        }
        return total, stats


@dataclass
class EncodedEpisode:
    recording_id: str
    group_id: str
    subject: str
    interaction_type: str
    x: np.ndarray            # [T, D_in] float32
    media_t_s: np.ndarray    # [T] float32
    labels: np.ndarray       # [T] int64
    forbid_mask: np.ndarray  # [T] float32
    active_mask: np.ndarray  # [T] float32
    gold: Dict[str, Any]
    is_augmented: bool = False


def causal_counterfactual_augment(
    train_episodes: Sequence[EncodedEpisode],
    seed: int = 42,
    jitter_std: float = 0.02,
) -> List[EncodedEpisode]:
    """Strictly Train-fold-only causal counterfactual trajectory augmentation.

    1. Prefix-Quiet Truncation: slices active clips strictly inside F(X) to form
       pure-restraint negative trajectories (prevents premature anticipation).
    2. Delayed-Onset Shift: prepends 2..4s of silent N0 prefix onto active clips
       (teaches temporal invariance rather than clip-length shortcuts).
    """
    rng = np.random.default_rng(seed)
    augmented: List[EncodedEpisode] = list(train_episodes)
    n0_pool = [ep for ep in train_episodes if ep.interaction_type == "N0" and len(ep.x) >= 6]

    for ep in train_episodes:
        # 1. Prefix-Quiet Truncation from active clips
        if ep.interaction_type in ("N1", "N3", "N5"):
            f_idx = np.where(ep.forbid_mask > 0.5)[0]
            if len(f_idx) >= 5:
                cut = int(f_idx[-1]) + 1
                noise = rng.normal(0.0, jitter_std, size=ep.x[:cut].shape).astype(np.float32)
                augmented.append(
                    EncodedEpisode(
                        recording_id=f"{ep.recording_id}__aug_prefix_quiet",
                        group_id=ep.group_id,
                        subject=ep.subject,
                        interaction_type="N2",  # treated as hard restraint prefix
                        x=ep.x[:cut] + noise,
                        media_t_s=ep.media_t_s[:cut].copy(),
                        labels=np.zeros(cut, dtype=np.int64),
                        forbid_mask=np.ones(cut, dtype=np.float32),
                        active_mask=np.zeros(cut, dtype=np.float32),
                        gold=ep.gold,
                        is_augmented=True,
                    )
                )

            # 2. Delayed-Onset Shift with quiet N0 prefix
            if n0_pool:
                donor = n0_pool[int(rng.integers(0, len(n0_pool)))]
                pad_len = int(rng.integers(2, min(5, len(donor.x))))
                x_cat = np.concatenate([donor.x[:pad_len], ep.x], axis=0)
                noise = rng.normal(0.0, jitter_std, size=x_cat.shape).astype(np.float32)
                t_cat = np.arange(1, len(x_cat) + 1, dtype=np.float32)
                lab_cat = np.concatenate([np.zeros(pad_len, dtype=np.int64), ep.labels], axis=0)
                fm_cat = np.concatenate([np.ones(pad_len, dtype=np.float32), ep.forbid_mask], axis=0)
                am_cat = np.concatenate([np.zeros(pad_len, dtype=np.float32), ep.active_mask], axis=0)
                augmented.append(
                    EncodedEpisode(
                        recording_id=f"{ep.recording_id}__aug_shift{pad_len}",
                        group_id=ep.group_id,
                        subject=ep.subject,
                        interaction_type=ep.interaction_type,
                        x=x_cat + noise,
                        media_t_s=t_cat,
                        labels=lab_cat,
                        forbid_mask=fm_cat,
                        active_mask=am_cat,
                        gold=ep.gold,
                        is_augmented=True,
                    )
                )
    return augmented
