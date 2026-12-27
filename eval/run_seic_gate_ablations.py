from __future__ import annotations
import sys as _sys_init
from pathlib import Path as _Path_init
_REPO_ROOT_INIT = _Path_init(__file__).resolve().parents[1]
for _p_init in (str(_REPO_ROOT_INIT), str(_REPO_ROOT_INIT / "omnitutor_seic")):
    if _p_init not in _sys_init.path:
        _sys_init.path.insert(0, _p_init)
import os
#!/usr/bin/env python3
"""Complete 7-Variant SEIC-Gate Ablation & Dual-FIR Conformal Audit on Verified-278.

Runs exact 5-fold problem-grouped nested Cross-Validation (Train 60% / Calib 20% / Test 20%,
identical seed=42 and fold indices to `seic_gate_train.py`) across:
  1. full_seic_gate     : 2-layer unidirectional GRU (96) + 128d Hidden + 6d Conf + 6d Phys + Peak Hinges + Train CF Aug
  2. no_hidden          : 12d [Conf(6) + Phys(6)] only (ablates frozen backbone hidden representations)
  3. no_phys            : 134d [Hidden(128) + Conf(6)] only (ablates sparse-ink & causal VAD physical cues)
  4. no_conf            : 134d [Hidden(128) + Phys(6)] only (ablates pre-decoding speak/listen logit & entropy cues)
  5. no_peak_hinge      : gamma_forbid_peak=0, gamma_active_peak=0 (weighted frame CE only, ablates Eq. 6 peak hinges)
  6. static_mlp         : Frame-independent 3-layer MLP (hidden=112, ~125K params matched) w/o temporal GRU memory
  7. no_cf_aug          : Disables train-fold counterfactual trajectory augmentation

Reports BOTH:
  - `fir_ep`   : All-episode forbidden-interval violation rate across all 278 clips (Theorem 1 unconditional risk)
  - `fir_res`  : Restraint-episode violation rate across N0+N2+N4 (n=118, Corollary 1 conditional restraint risk)
  - `fir_n0n4` : Pure silent/side-talk false interruption rate across N0+N4 (n=65, Table 2 FIR column)
under BOTH all-episode calibration (`lambda_all`, Theorem 1) and restraint-only calibration (`lambda_res`, Corollary 1).
"""

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(2)

EVAL_DIR = Path(__file__).resolve().parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from omnitutor_seic.seic_conformal import (  # noqa: E402
    RESTRAINT_TYPES,
    calibrate_conformal_threshold,
    compute_episode_forbidden_peak,
    evaluate_episode_under_threshold,
)
from omnitutor_seic.seic_gate_model import (  # noqa: E402
    CLASS_SILENT,
    AsymmetricInterventionLoss,
    CausalFeatureTransform,
    CausalInterventionGate,
    EncodedEpisode,
    build_per_second_labels,
    causal_counterfactual_augment,
)
from omnitutor_seic.seic_gate_train import (  # noqa: E402
    _collate_batch,
    load_dataset_records,
    load_raw_features,
    make_stratified_group_folds,
    predict_episode_scores,
)


class StaticMLPGate(nn.Module):
    """Parameter-matched (~126K) frame-independent MLP gate without temporal GRU state."""

    def __init__(self, in_dim: int = 140, hidden_dim: int = 248, dropout: float = 0.15, num_classes: int = 3) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.net = nn.Sequential(
            nn.LayerNorm(self.in_dim),
            nn.Linear(self.in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, x: torch.Tensor, h0: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        return self.net(x), h0


def slice_features(x: np.ndarray, pca_dim: int, mode: str) -> np.ndarray:
    # x columns: [0:pca_dim] hidden, [pca_dim:pca_dim+6] conf, [pca_dim+6:pca_dim+12] phys
    if mode == "no_hidden":
        return x[:, pca_dim:].copy()
    if mode == "no_conf":
        return np.concatenate([x[:, :pca_dim], x[:, pca_dim + 6 :]], axis=-1)
    if mode == "no_phys":
        return x[:, : pca_dim + 6].copy()
    return x


def encode_split_variant(
    recs: Sequence[Dict[str, Any]],
    raw_cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    transform: CausalFeatureTransform,
    pca_dim: int,
    feat_mode: str,
) -> List[EncodedEpisode]:
    out: List[EncodedEpisode] = []
    for r in recs:
        hid, conf, phys, media_t = raw_cache[r["recording_id"]]
        x_full = transform.transform_sequence(hid, conf, phys)
        x = slice_features(x_full, pca_dim, feat_mode)
        labels, fm, am = build_per_second_labels(media_t, r["gold"])
        out.append(
            EncodedEpisode(
                recording_id=r["recording_id"],
                group_id=r["group_id"],
                subject=r["subject"],
                interaction_type=r["interaction_type"],
                x=x,
                media_t_s=media_t,
                labels=labels,
                forbid_mask=fm,
                active_mask=am,
                gold=r["gold"],
                is_augmented=False,
            )
        )
    return out


def summarize_detailed(evals: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if not evals:
        return {}
    fir_ep = float(np.mean([1.0 if e["false_interruption"] else 0.0 for e in evals]))
    res_e = [e for e in evals if e["interaction_type"] in RESTRAINT_TYPES]
    n0n4_e = [e for e in evals if e["interaction_type"] in ("N0", "N4")]
    fir_res = float(np.mean([1.0 if e["false_interruption"] else 0.0 for e in res_e])) if res_e else 0.0
    fir_n0n4 = float(np.mean([1.0 if e["false_interruption"] else 0.0 for e in n0n4_e])) if n0n4_e else 0.0

    by_nt: Dict[str, List[float]] = {k: [] for k in ("N0", "N1", "N2", "N3", "N4", "N5")}
    lat_by_nt: Dict[str, List[float]] = {k: [] for k in ("N1", "N3", "N5")}
    for e in evals:
        nt = e["interaction_type"]
        if nt in by_nt:
            by_nt[nt].append(1.0 if e["timing_pass"] else 0.0)
        if nt in lat_by_nt and e.get("latency_s") is not None:
            lat_by_nt[nt].append(float(e["latency_s"]))

    raw_rates = {k: float(np.mean(v)) * 100.0 for k, v in by_nt.items() if v}
    rates = {k: round(raw_rates[k], 6) for k in raw_rates}
    s_act = float(np.mean([raw_rates[k] for k in ("N1", "N3", "N5") if k in raw_rates]))
    s_res = float(np.mean([raw_rates[k] for k in ("N0", "N2", "N4") if k in raw_rates]))
    h_tim = (2.0 * s_act * s_res / (s_act + s_res)) if (s_act + s_res) > 0 else 0.0
    return {
        "n": len(evals),
        "h_timing": round(h_tim, 6),
        "s_act_timing": round(s_act, 6),
        "s_res_timing": round(s_res, 6),
        "fir_ep": round(fir_ep * 100.0, 6),
        "fir_res": round(fir_res * 100.0, 6),
        "fir_n0n4": round(fir_n0n4 * 100.0, 6),
        "rates": rates,
        "mean_latency_s": {k: (round(float(np.mean(v)), 3) if v else None) for k, v in lat_by_nt.items()},
        "median_latency_s": {k: (round(float(np.median(v)), 3) if v else None) for k, v in lat_by_nt.items()},
    }


def run_variant(
    name: str,
    splits: List[Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]],
    raw_cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    *,
    feat_mode: str = "full",
    arch: str = "gru",
    use_peak_hinge: bool = True,
    augment: bool = True,
    pca_dim: int = 128,
    hidden_dim: int = 96,
    epochs: int = 45,
    batch_size: int = 32,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, Any]:
    t0 = time.monotonic()
    alphas = (0.02, 0.05, 0.10, 0.15, 0.20)
    pooled_allcal: Dict[str, List[Dict[str, Any]]] = {f"{a:.2f}": [] for a in alphas}
    pooled_rescal: Dict[str, List[Dict[str, Any]]] = {f"{a:.2f}": [] for a in alphas}
    num_params = 0

    from omnitutor_seic.seic_gate_train import split_train_fit_val

    for fold_i, (sname, train_recs, calib_recs, test_recs) in enumerate(splits):
        fit_recs, val_recs = split_train_fit_val(train_recs, n_subfolds=5, seed=seed)
        g_fit = {r["group_id"] for r in fit_recs}
        g_val = {r["group_id"] for r in val_recs}
        g_ca = {r["group_id"] for r in calib_recs}
        g_te = {r["group_id"] for r in test_recs}
        assert g_fit.isdisjoint(g_val) and g_fit.isdisjoint(g_ca) and g_val.isdisjoint(g_ca)
        assert g_fit.isdisjoint(g_te) and g_val.isdisjoint(g_te) and g_ca.isdisjoint(g_te)

        torch.manual_seed(seed)
        np.random.seed(seed)

        tr_hiddens = [raw_cache[r["recording_id"]][0] for r in fit_recs]
        tr_confs = [raw_cache[r["recording_id"]][1] for r in fit_recs]
        transform = CausalFeatureTransform(pca_dim=pca_dim).fit(tr_hiddens, tr_confs)

        tr_eps = encode_split_variant(fit_recs, raw_cache, transform, transform.pca_dim, feat_mode)
        va_eps = encode_split_variant(val_recs, raw_cache, transform, transform.pca_dim, feat_mode)
        ca_eps = encode_split_variant(calib_recs, raw_cache, transform, transform.pca_dim, feat_mode)
        te_eps = encode_split_variant(test_recs, raw_cache, transform, transform.pca_dim, feat_mode)

        if augment:
            tr_eps = causal_counterfactual_augment(tr_eps, seed=seed)

        in_dim = tr_eps[0].x.shape[1]
        if arch == "mlp":
            model: nn.Module = StaticMLPGate(in_dim=in_dim, hidden_dim=248, dropout=0.15).to(device)
        else:
            model = CausalInterventionGate(in_dim=in_dim, hidden_dim=hidden_dim, num_layers=2, dropout=0.15).to(device)
        num_params = model.num_parameters()

        criterion = AsymmetricInterventionLoss(
            gamma_forbid_peak=(4.0 if use_peak_hinge else 0.0),
            gamma_active_peak=(2.0 if use_peak_hinge else 0.0),
        ).to(device)
        optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=max(1, epochs))

        rng = np.random.default_rng(seed)
        best_state = None
        best_val_score = -1.0

        for ep_idx in range(epochs):
            model.train()
            order = rng.permutation(len(tr_eps))
            for start in range(0, len(order), batch_size):
                batch = [tr_eps[i] for i in order[start : start + batch_size]]
                x, y, vm, fm, am, hr = _collate_batch(batch, device)
                optim.zero_grad(set_to_none=True)
                logits, _ = model(x)
                loss, _ = criterion(logits, y, vm, fm, am, hr)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optim.step()
            sched.step()

            # Checkpoint selection STRICTLY on internal val_recs (calib_recs untouched!)
            if (ep_idx + 1) % 5 == 0 or ep_idx == epochs - 1:
                val_preds = predict_episode_scores(model, va_eps, device)
                val_peaks = [compute_episode_forbidden_peak(p["step_scores"], p["gold"]) for p in val_preds]
                lam10 = calibrate_conformal_threshold(val_peaks, 0.10)
                val_evals = [evaluate_episode_under_threshold(p["step_scores"], p["gold"], lam10) for p in val_preds]
                h10 = summarize_detailed(val_evals).get("h_timing", 0.0)
                if h10 >= best_val_score:
                    best_val_score = h10
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if best_state is not None:
            model.load_state_dict(best_state)

        cal_preds = predict_episode_scores(model, ca_eps, device)
        cal_peaks_all = [compute_episode_forbidden_peak(p["step_scores"], p["gold"]) for p in cal_preds]
        cal_peaks_res = [
            compute_episode_forbidden_peak(p["step_scores"], p["gold"])
            for p in cal_preds
            if p["interaction_type"] in RESTRAINT_TYPES
        ]
        te_preds = predict_episode_scores(model, te_eps, device)

        for a in alphas:
            ak = f"{a:.2f}"
            lam_all = calibrate_conformal_threshold(cal_peaks_all, a)
            lam_res = calibrate_conformal_threshold(cal_peaks_res, a)
            for p in te_preds:
                pooled_allcal[ak].append(evaluate_episode_under_threshold(p["step_scores"], p["gold"], lam_all))
                pooled_rescal[ak].append(evaluate_episode_under_threshold(p["step_scores"], p["gold"], lam_res))

    wall_s = round(time.monotonic() - t0, 2)
    res_obj = {
        "variant": name,
        "in_dim": in_dim,
        "num_params": num_params,
        "wall_sec": wall_s,
        "theorem1_all_calib": {ak: summarize_detailed(evs) for ak, evs in pooled_allcal.items()},
        "corollary1_restraint_calib": {ak: summarize_detailed(evs) for ak, evs in pooled_rescal.items()},
    }
    m05 = res_obj["theorem1_all_calib"]["0.05"]
    r05 = res_obj["corollary1_restraint_calib"]["0.05"]
    print(
        f"[{name:16s}] params={num_params:6d} wall={wall_s:5.1f}s | "
        f"Thm1(a=0.05): H_tim={m05['h_timing']:5.2f}% S_act={m05['s_act_timing']:5.2f}% S_res={m05['s_res_timing']:5.2f}% FIR_ep={m05['fir_ep']:4.2f}% FIR_res={m05['fir_res']:4.2f}% FIR_n0n4={m05['fir_n0n4']:4.2f}% | "
        f"Cor1(a=0.05): H_tim={r05['h_timing']:5.2f}% FIR_res={r05['fir_res']:4.2f}% FIR_n0n4={r05['fir_n0n4']:4.2f}%",
        flush=True,
    )
    return res_obj


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Run 7-variant SEIC-Gate 5-fold nested-CV ablations on Verified-278.")
    ap.add_argument("--root", type=Path, default=Path(os.environ.get("OMNITUTOR_ROOT", "./data")))
    ap.add_argument("--variant", default="all", help="Variant name or 'all'")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: <root>/runs/v8_clean/seic_gate_ablations_v278)")
    args = ap.parse_args()
    root = args.root
    records = load_dataset_records(
        root / "manifests_v278/eval_inputs_verified278.jsonl",
        root / "manifests_v278/gold_private.jsonl",
        root / "runs/seic_gate_feats_minicpm",
    )
    raw_cache = {r["recording_id"]: load_raw_features(r) for r in records}
    folds = make_stratified_group_folds(records, n_folds=5, seed=42)
    splits = []
    for k in range(5):
        te = [records[i] for i in folds[k]]
        ca = [records[i] for i in folds[(k + 1) % 5]]
        tr = [records[i] for f in range(5) if f not in (k, (k + 1) % 5) for i in folds[f]]
        splits.append((f"fold{k}", tr, ca, te))

    variants = [
        ("full_seic_gate", dict(feat_mode="full", arch="gru", use_peak_hinge=True, augment=True)),
        ("no_hidden", dict(feat_mode="no_hidden", arch="gru", use_peak_hinge=True, augment=True)),
        ("no_phys", dict(feat_mode="no_phys", arch="gru", use_peak_hinge=True, augment=True)),
        ("no_conf", dict(feat_mode="no_conf", arch="gru", use_peak_hinge=True, augment=True)),
        ("no_peak_hinge", dict(feat_mode="full", arch="gru", use_peak_hinge=False, augment=True)),
        ("static_mlp", dict(feat_mode="full", arch="mlp", use_peak_hinge=True, augment=True)),
        ("no_cf_aug", dict(feat_mode="full", arch="gru", use_peak_hinge=True, augment=False)),
    ]

    results = {}
    for vname, kwargs in variants:
        results[vname] = run_variant(vname, splits, raw_cache, **kwargs)

    out_dir = args.out_dir or (root / "runs/v8_clean/seic_gate_ablations_v278")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "ablation_summary.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"SAVED -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
