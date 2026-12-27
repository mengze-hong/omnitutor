from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_R = str(_Path(__file__).resolve().parents[1])
if _R not in _sys.path:
    _sys.path.insert(0, _R)
"""Offline Trainer & Conformal Risk Calibrator for SEIC-Gate.

Supports:
  - `--protocol cv5` : Problem-grouped 5-fold Nested Cross-Validation
      (Train 60% / Calib 20% / Test 20%; Train-only PCA & augmentation;
       exact Theorem 1 calibration on Calib fold; blind evaluation on Test fold)
  - `--protocol loso`: Zero-Shot Cross-Subject Leave-One-Subject-Out
      (trains & calibrates ONLY on other subjects, tests zero-shot on unseen subject)

Outputs:
  - `<out_dir>/gate_fold{k}.pt` (model weights + Train-only PCA + lambda_by_alpha + split IDs)
  - `<out_dir>/oof_routing_manifest.json` (recording_id -> blind checkpoint path)
  - `<out_dir>/training_summary.json` (pooled OOF / LOSO Pareto curves across alpha)
"""


import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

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
    compute_problem_group_id,
)


def load_dataset_records(
    manifest_path: Path,
    gold_path: Path,
    feat_dir: Path,
) -> List[Dict[str, Any]]:
    inputs_by_id = {
        r["recording_id"]: r
        for r in (json.loads(l) for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip())
    }
    golds_by_id = {
        r["recording_id"]: r
        for r in (json.loads(l) for l in gold_path.read_text(encoding="utf-8").splitlines() if l.strip())
    }
    records: List[Dict[str, Any]] = []
    for rid in sorted(inputs_by_id.keys()):
        inp = inputs_by_id[rid]
        gold = dict(golds_by_id.get(rid) or {})
        gold.setdefault("tail_grace_s", float(inp.get("tail_grace_s", 5.0)))
        npz_path = feat_dir / f"{rid}.npz"
        records.append(
            {
                "recording_id": rid,
                "case_id": inp.get("case_id", rid),
                "group_id": compute_problem_group_id(inp),
                "subject": str(inp.get("subject") or gold.get("subject") or "unknown").lower(),
                "interaction_type": str(gold.get("interaction_type") or "").upper(),
                "gold": gold,
                "npz_path": npz_path,
                "has_npz": npz_path.exists() and npz_path.stat().st_size > 128,
            }
        )
    return records


from omnitutor_seic.seic_gate_utils import (  # noqa: F401
    make_stratified_group_folds,
    split_train_fit_val,
)


def load_raw_features(rec: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with np.load(rec["npz_path"]) as data:
        h = data["hidden_f16"].astype(np.float32)
        c = data["conf_stats"].astype(np.float32)
        p = data["phys_feats"].astype(np.float32)
        t = data["media_t_s"].astype(np.float32)
    return h, c, p, t


def encode_split(
    records: Sequence[Dict[str, Any]],
    raw_cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    transform: CausalFeatureTransform,
) -> List[EncodedEpisode]:
    out: List[EncodedEpisode] = []
    for rec in records:
        h, c, p, t = raw_cache[rec["recording_id"]]
        x = transform.transform_sequence(h, c, p)
        labels, f_mask, a_mask = build_per_second_labels(t, rec["gold"])
        out.append(
            EncodedEpisode(
                recording_id=rec["recording_id"],
                group_id=rec["group_id"],
                subject=rec["subject"],
                interaction_type=rec["interaction_type"],
                x=x,
                media_t_s=t,
                labels=labels,
                forbid_mask=f_mask,
                active_mask=a_mask,
                gold=rec["gold"],
            )
        )
    return out


def _collate_batch(
    batch: Sequence[EncodedEpisode],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B = len(batch)
    T_max = max(len(ep.x) for ep in batch)
    D = batch[0].x.shape[1]

    x_pad = np.zeros((B, T_max, D), dtype=np.float32)
    y_pad = np.zeros((B, T_max), dtype=np.int64)
    v_pad = np.zeros((B, T_max), dtype=np.float32)
    f_pad = np.zeros((B, T_max), dtype=np.float32)
    a_pad = np.zeros((B, T_max), dtype=np.float32)
    hr = np.zeros((B,), dtype=np.float32)

    for i, ep in enumerate(batch):
        T = len(ep.x)
        x_pad[i, :T] = ep.x
        y_pad[i, :T] = ep.labels
        v_pad[i, :T] = 1.0
        f_pad[i, :T] = ep.forbid_mask
        a_pad[i, :T] = ep.active_mask
        if ep.interaction_type in ("N2", "N4"):
            hr[i] = 1.0

    return (
        torch.from_numpy(x_pad).to(device),
        torch.from_numpy(y_pad).to(device),
        torch.from_numpy(v_pad).to(device),
        torch.from_numpy(f_pad).to(device),
        torch.from_numpy(a_pad).to(device),
        torch.from_numpy(hr).to(device),
    )


@torch.no_grad()
def predict_episode_scores(
    model: CausalInterventionGate,
    episodes: Sequence[EncodedEpisode],
    device: torch.device,
) -> List[Dict[str, Any]]:
    model.eval()
    results: List[Dict[str, Any]] = []
    for ep in episodes:
        x_t = torch.from_numpy(ep.x).unsqueeze(0).to(device)
        logits, _ = model(x_t)
        probs = torch.softmax(logits[0], dim=-1).cpu().numpy()
        s_scores = (1.0 - probs[:, CLASS_SILENT]).tolist()
        step_scores = [(float(t), float(s)) for t, s in zip(ep.media_t_s.tolist(), s_scores)]
        results.append(
            {
                "recording_id": ep.recording_id,
                "group_id": ep.group_id,
                "subject": ep.subject,
                "interaction_type": ep.interaction_type,
                "gold": ep.gold,
                "step_scores": step_scores,
                "probs": probs.tolist(),
            }
        )
    return results


def summarize_evals(evals: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if not evals:
        return {"n": 0}
    fir_all = float(np.mean([1.0 if e["false_interruption"] else 0.0 for e in evals]))
    res_e = [e for e in evals if e["interaction_type"] in RESTRAINT_TYPES]
    fir_res = float(np.mean([1.0 if e["false_interruption"] else 0.0 for e in res_e])) if res_e else 0.0

    by_nt: Dict[str, List[float]] = {k: [] for k in ("N0", "N1", "N2", "N3", "N4", "N5")}
    lat_by_nt: Dict[str, List[float]] = {k: [] for k in ("N1", "N3", "N5")}
    for e in evals:
        nt = e["interaction_type"]
        if nt in by_nt:
            by_nt[nt].append(1.0 if e["timing_pass"] else 0.0)
        if nt in lat_by_nt and e.get("latency_s") is not None:
            lat_by_nt[nt].append(float(e["latency_s"]))

    raw_rates = {k: (float(np.mean(v)) if v else None) for k, v in by_nt.items()}
    rates = {k: (round(raw_rates[k], 6) if raw_rates[k] is not None else None) for k in by_nt}
    act_vals = [raw_rates[k] for k in ("N1", "N3", "N5") if raw_rates[k] is not None]
    res_vals = [raw_rates[k] for k in ("N0", "N2", "N4") if raw_rates[k] is not None]
    s_act = float(np.mean(act_vals)) if act_vals else 0.0
    s_res = float(np.mean(res_vals)) if res_vals else 0.0
    h = (2.0 * s_act * s_res / (s_act + s_res)) if (s_act + s_res) > 0 else 0.0
    return {
        "n": len(evals),
        "fir_all": round(fir_all, 6),
        "fir_restraint": round(fir_res, 6),
        "rates": rates,
        "s_act_timing": round(s_act, 6),
        "s_res_timing": round(s_res, 6),
        "h_timing": round(h, 6),
        "mean_latency_s": {
            k: (round(float(np.mean(v)), 3) if v else None) for k, v in lat_by_nt.items()
        },
    }


def train_one_split(
    split_name: str,
    train_recs: Sequence[Dict[str, Any]],
    calib_recs: Sequence[Dict[str, Any]],
    test_recs: Sequence[Dict[str, Any]],
    raw_cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    *,
    pca_dim: int,
    hidden_dim: int,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    alphas: Sequence[float],
    augment: bool,
    seed: int,
    device: torch.device,
) -> Tuple[Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]:
    """Fit on fit_recs, select checkpoint strictly on internal val_recs, freeze weights,
    then calibrate Theorem 1 ONCE on untouched calib_recs and evaluate blind on test_recs."""
    fit_recs, val_recs = split_train_fit_val(train_recs, n_subfolds=5, seed=seed)

    # Strict 4-way zero-leakage assertion on group_ids
    g_fit = {r["group_id"] for r in fit_recs}
    g_val = {r["group_id"] for r in val_recs}
    g_ca = {r["group_id"] for r in calib_recs}
    g_te = {r["group_id"] for r in test_recs}
    assert g_fit.isdisjoint(g_val), f"[{split_name}] Fit/Val group leak!"
    assert g_fit.isdisjoint(g_ca) and g_val.isdisjoint(g_ca), f"[{split_name}] Train/Calib group leak!"
    assert g_fit.isdisjoint(g_te) and g_val.isdisjoint(g_te), f"[{split_name}] Train/Test group leak!"
    assert g_ca.isdisjoint(g_te), f"[{split_name}] Calib/Test group leak!"

    torch.manual_seed(seed)
    np.random.seed(seed)

    # 1. Fit PCA + Standardizer STRICTLY on fit_recs (zero val/calib/test contact)
    tr_hiddens = [raw_cache[r["recording_id"]][0] for r in fit_recs]
    tr_confs = [raw_cache[r["recording_id"]][1] for r in fit_recs]
    transform = CausalFeatureTransform(pca_dim=pca_dim).fit(tr_hiddens, tr_confs)

    tr_eps = encode_split(fit_recs, raw_cache, transform)
    va_eps = encode_split(val_recs, raw_cache, transform)
    ca_eps = encode_split(calib_recs, raw_cache, transform)
    te_eps = encode_split(test_recs, raw_cache, transform)

    if augment:
        tr_eps = causal_counterfactual_augment(tr_eps, seed=seed)

    model = CausalInterventionGate(
        in_dim=transform.out_dim,
        hidden_dim=hidden_dim,
        num_layers=2,
        dropout=0.15,
    ).to(device)
    criterion = AsymmetricInterventionLoss().to(device)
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

        # Checkpoint selection STRICTLY on internal val_recs (calib_recs remains 100% untouched)
        if (ep_idx + 1) % 5 == 0 or ep_idx == epochs - 1:
            val_preds = predict_episode_scores(model, va_eps, device)
            val_peaks = [compute_episode_forbidden_peak(p["step_scores"], p["gold"]) for p in val_preds]
            lam10 = calibrate_conformal_threshold(val_peaks, 0.10)
            val_evals = [evaluate_episode_under_threshold(p["step_scores"], p["gold"], lam10) for p in val_preds]
            h10 = summarize_evals(val_evals).get("h_timing", 0.0)
            if h10 >= best_val_score:
                best_val_score = h10
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    # 2. Exact Theorem 1 Calibration ONCE on frozen model using untouched Calib fold
    cal_preds = predict_episode_scores(model, ca_eps, device)
    cal_peaks_all = [compute_episode_forbidden_peak(p["step_scores"], p["gold"]) for p in cal_preds]
    cal_peaks_res = [
        compute_episode_forbidden_peak(p["step_scores"], p["gold"])
        for p in cal_preds
        if p["interaction_type"] in RESTRAINT_TYPES
    ]

    lambda_by_alpha: Dict[str, float] = {}
    lambda_restraint_by_alpha: Dict[str, float] = {}
    for a in alphas:
        a_key = f"{float(a):.2f}"
        lambda_by_alpha[a_key] = calibrate_conformal_threshold(cal_peaks_all, float(a))
        lambda_restraint_by_alpha[a_key] = calibrate_conformal_threshold(cal_peaks_res, float(a))

    # 3. Blind evaluation on Test fold
    test_preds = predict_episode_scores(model, te_eps, device)
    test_metrics_by_alpha: Dict[str, Any] = {}
    for a in alphas:
        a_key = f"{float(a):.2f}"
        lam = lambda_by_alpha[a_key]
        evals = [evaluate_episode_under_threshold(p["step_scores"], p["gold"], lam) for p in test_preds]
        m = summarize_evals(evals)
        m["lambda_hat"] = round(lam, 5)
        test_metrics_by_alpha[a_key] = m

    ckpt_obj = {
        "split_name": split_name,
        "model_config": {
            "in_dim": transform.out_dim,
            "hidden_dim": hidden_dim,
            "num_layers": 2,
            "dropout": 0.15,
            "num_classes": 3,
            "num_params": model.num_parameters(),
        },
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "transform_state": transform.state_dict(),
        "lambda_by_alpha": lambda_by_alpha,
        "lambda_restraint_by_alpha": lambda_restraint_by_alpha,
        "train_ids": [r["recording_id"] for r in train_recs],
        "calib_ids": [r["recording_id"] for r in calib_recs],
        "test_ids": [r["recording_id"] for r in test_recs],
        "test_metrics_by_alpha": test_metrics_by_alpha,
    }
    split_report = {
        "split_name": split_name,
        "n_train": len(train_recs),
        "n_train_aug": len(tr_eps),
        "n_calib": len(calib_recs),
        "n_test": len(test_recs),
        "num_params": model.num_parameters(),
        "lambda_by_alpha": {k: round(v, 5) for k, v in lambda_by_alpha.items()},
        "test_metrics_by_alpha": test_metrics_by_alpha,
    }
    return ckpt_obj, split_report, test_preds


def main() -> None:
    _root = Path(os.environ.get("OMNITUTOR_ROOT", "./data"))
    p = argparse.ArgumentParser(description="Train & Conformal-Calibrate SEIC-Gate.")
    p.add_argument("--protocol", choices=["cv5", "loso"], default="cv5")
    p.add_argument("--manifest", type=Path, default=Path(os.environ.get("OMNITUTOR_MANIFEST", str(_root / "manifests_v278/eval_inputs_verified278.jsonl"))))
    p.add_argument("--gold", type=Path, default=Path(os.environ.get("OMNITUTOR_GOLD", str(_root / "manifests_v278/gold_private.jsonl"))))
    p.add_argument("--feat-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--pca-dim", type=int, default=128)
    p.add_argument("--hidden-dim", type=int, default=96)
    p.add_argument("--epochs", type=int, default=45)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cpu")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    alphas = (0.02, 0.05, 0.10, 0.15, 0.20)
    records = load_dataset_records(args.manifest, args.gold, args.feat_dir)
    n_present = sum(1 for r in records if r["has_npz"])
    unique_groups = len({r["group_id"] for r in records})

    if args.dry_run:
        folds = make_stratified_group_folds(records, n_folds=5, seed=args.seed)
        g_sets = [{records[i]["group_id"] for i in f} for f in folds]
        leak_pairs = sum(
            1 for i in range(len(g_sets)) for j in range(i + 1, len(g_sets)) if not g_sets[i].isdisjoint(g_sets[j])
        )
        dummy = CausalInterventionGate(in_dim=args.pca_dim + 12, hidden_dim=args.hidden_dim)
        print(
            json.dumps(
                {
                    "preflight_status": "PASS" if (len(records) > 0 and leak_pairs == 0) else "FAIL",
                    "protocol": args.protocol,
                    "total_clips": len(records),
                    "unique_problem_groups": unique_groups,
                    "feature_npz_present": n_present,
                    "ready_to_train_now": n_present == len(records),
                    "group_leak_pairs": leak_pairs,
                    "fold_sizes": [len(f) for f in folds],
                    "gate_num_params": dummy.num_parameters(),
                    "device": args.device,
                    "est_wall_sec_cpu": 25.0,
                },
                indent=2,
            )
        )
        return

    if n_present < len(records):
        raise RuntimeError(
            f"Missing extracted feature .npz files: {n_present}/{len(records)} present in {args.feat_dir}. "
            "Run seic_gate_extract.py first."
        )

    device = torch.device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_cache = {r["recording_id"]: load_raw_features(r) for r in records}

    splits: List[Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]] = []
    if args.protocol == "cv5":
        folds = make_stratified_group_folds(records, n_folds=5, seed=args.seed)
        for k in range(5):
            test_idx = folds[k]
            calib_idx = folds[(k + 1) % 5]
            train_idx = [i for f in range(5) if f not in (k, (k + 1) % 5) for i in folds[f]]
            splits.append(
                (
                    f"fold{k}",
                    [records[i] for i in train_idx],
                    [records[i] for i in calib_idx],
                    [records[i] for i in test_idx],
                )
            )
    else:
        core_subjs = ("mathematics", "english", "physics", "chemistry")
        core_recs = [r for r in records if str(r["subject"]).lower() in core_subjs]
        for subj in core_subjs:
            test_recs = [r for r in core_recs if str(r["subject"]).lower() == subj]
            other_recs = [r for r in core_recs if str(r["subject"]).lower() != subj]
            sub_folds = make_stratified_group_folds(other_recs, n_folds=4, seed=args.seed)
            calib_recs = [other_recs[i] for i in sub_folds[0]]
            train_recs = [other_recs[i] for f in range(1, 4) for i in sub_folds[f]]
            splits.append((f"loso_{subj}", train_recs, calib_recs, test_recs))

    t_start = time.monotonic()
    split_reports: List[Dict[str, Any]] = []
    routing: Dict[str, str] = {}
    pooled_evals_by_alpha: Dict[str, List[Dict[str, Any]]] = {f"{a:.2f}": [] for a in alphas}

    for idx, (sname, tr_r, ca_r, te_r) in enumerate(splits):
        ckpt_obj, rep, te_preds = train_one_split(
            sname,
            tr_r,
            ca_r,
            te_r,
            raw_cache,
            pca_dim=args.pca_dim,
            hidden_dim=args.hidden_dim,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            alphas=alphas,
            augment=not args.no_augment,
            seed=args.seed + idx * 17,
            device=device,
        )
        ckpt_path = args.out_dir / f"gate_{sname}.pt"
        torch.save(ckpt_obj, ckpt_path)
        split_reports.append(rep)
        for r in te_r:
            routing[r["recording_id"]] = str(ckpt_path.resolve())
        for a in alphas:
            a_key = f"{a:.2f}"
            lam = ckpt_obj["lambda_by_alpha"][a_key]
            for p_ep in te_preds:
                ev = evaluate_episode_under_threshold(p_ep["step_scores"], p_ep["gold"], lam)
                ev["recording_id"] = p_ep["recording_id"]
                ev["split_name"] = sname
                pooled_evals_by_alpha[a_key].append(ev)
        print(
            f"[SEIC-Gate:{sname}] n_te={len(te_r)} | alpha=0.05 -> "
            f"FIR={rep['test_metrics_by_alpha']['0.05']['fir_all']:.3f}, "
            f"H={rep['test_metrics_by_alpha']['0.05']['h_timing']:.3f}",
            flush=True,
        )

    pooled_curve = {
        a_key: summarize_evals(ev_list) for a_key, ev_list in pooled_evals_by_alpha.items()
    }
    summary = {
        "protocol": args.protocol,
        "total_clips": len(records),
        "wall_sec": round(time.monotonic() - t_start, 2),
        "pooled_by_alpha": pooled_curve,
        "splits": split_reports,
    }
    (args.out_dir / "oof_routing_manifest.json").write_text(
        json.dumps(routing, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (args.out_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[SEIC-Gate] Done in {summary['wall_sec']}s -> {args.out_dir / 'training_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
