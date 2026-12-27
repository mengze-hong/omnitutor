#!/usr/bin/env python3
from __future__ import annotations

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
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "omnitutor_seic"), str(_REPO_ROOT / "eval")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

torch.set_num_threads(2)

from omnitutor_seic.seic_conformal import (  # noqa: E402
    RESTRAINT_TYPES,
    calibrate_conformal_threshold,
    compute_episode_forbidden_peak,
    evaluate_episode_under_threshold,
)
from omnitutor_seic.seic_gate_model import (  # noqa: E402
    CLASS_SILENT,
    CLASS_SPEAK_ERR,
    CLASS_SPEAK_QA,
    AsymmetricInterventionLoss,
    CausalFeatureTransform,
    CausalInterventionGate,
    EncodedEpisode,
    build_per_second_labels,
    causal_counterfactual_augment,
)
from omnitutor_seic.seic_gate_utils import (  # noqa: E402,F401
    LowDimStandardizer,
    make_stratified_group_folds,
    split_train_fit_val,
)
from omnitutor_seic.seic_gate_train import (  # noqa: E402
    _collate_batch,
    load_dataset_records,
    load_raw_features,
    predict_episode_scores,
)


class LinearProbeGate(nn.Module):
    """Memoryless linear probe (D_in * 3 + 3 params, e.g., 423 params for D_in=140)."""

    def __init__(self, in_dim: int, num_classes: int = 3) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.fc = nn.Linear(self.in_dim, num_classes)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self, x: torch.Tensor, h0: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        return self.fc(x), h0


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
    act_keys = [k for k in ("N1", "N3", "N5") if k in raw_rates]
    res_keys = [k for k in ("N0", "N2", "N4") if k in raw_rates]
    s_act = float(np.mean([raw_rates[k] for k in act_keys])) if act_keys else 0.0
    s_res = float(np.mean([raw_rates[k] for k in res_keys])) if res_keys else 0.0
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


def extract_causal_vlm_trajectories(
    run_dir: Path,
    records: Sequence[Dict[str, Any]],
    phys_cache: Dict[str, Tuple[np.ndarray, np.ndarray]],
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Build strictly causal 1 Hz [T, 14] trajectories from a causal VLM run's traces + 6-d physical cues.

    Per second t, the 8-d VLM state depends ONLY on checks completed at timestamps <= t:
      [0] latest_discover_prob_err
      [1] latest_discover_entropy
      [2] latest_writing_completed (1.0 if completed_step else 0.0)
      [3] latest_crossed_or_erased (1.0 if crossed_out_or_erased else 0.0)
      [4] latest_recheck_prob_persists
      [5] latest_recheck_entropy
      [6] latest_speech_prob_speak
      [7] speech_trigger_pulse_at_t (1.0 if speech check fired in (t-1, t] with prob_speak>=0.5)
    Concatenated with 6-d strictly causal physical cues phi_phys(t) -> 14-d causal feature vector.
    """
    cases_dir = run_dir / "cases"
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for rec in records:
        rid = rec["recording_id"]
        phys, media_t = phys_cache[rid]
        T = len(media_t)
        vlm_feats = np.zeros((T, 8), dtype=np.float32)

        cdir = cases_dir / rid
        w_events: List[Tuple[float, str, Dict[str, Any], Dict[str, Any]]] = []
        wf = cdir / "watch_trace.jsonl"
        if wf.exists():
            for line in wf.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                t_ev = float(obj.get("t_s") or 0.0)
                telem = obj.get("telem") or {}
                lat_s = float(((telem.get("latency") or {}).get("vlm_ms") or 0.0)) / 1000.0
                # Strictly causal completion timestamp: feature becomes available ONLY after VLM finishes!
                w_events.append((t_ev + lat_s, str(obj.get("phase") or ""), obj.get("obs") or {}, telem))
        w_events.sort(key=lambda x: x[0])

        d_events: List[Tuple[float, Dict[str, Any]]] = []
        df = cdir / "dialogue_trace.jsonl"
        if df.exists():
            for line in df.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                t_ev = float(obj.get("t_s") or 0.0)
                g_ms = float(obj.get("gate_ms") or 0.0) / 1000.0
                d_events.append((t_ev + g_ms, obj))
        d_events.sort(key=lambda x: x[0])

        w_ptr = 0
        d_ptr = 0
        cur_disc_p = 0.0
        cur_disc_h = 0.0
        cur_comp = 0.0
        cur_cross = 0.0
        cur_rec_p = 0.0
        cur_rec_h = 0.0
        cur_addr_p = 0.0

        for idx in range(T):
            t_now = float(media_t[idx])
            t_prev = float(media_t[idx - 1]) if idx > 0 else 0.0
            pulse = 0.0

            while w_ptr < len(w_events) and w_events[w_ptr][0] <= t_now + 1e-6:
                _tc, phase, obs, telem = w_events[w_ptr]
                lgs = telem.get("logits") or {}
                dlog = lgs.get("decision_logits") or {}
                ent = float(lgs.get("mean_step_entropy") or 0.0)
                if phase == "discovery":
                    pe = (dlog.get("has_confirmed_error") or {}).get("prob_true")
                    if pe is None:
                        pe = (float(obs.get("confidence") or 80.0) / 100.0) if obs.get("has_confirmed_error") else 0.02
                    cur_disc_p = float(min(1.0, max(0.0, float(pe))))
                    cur_disc_h = ent
                    cur_comp = 1.0 if str(obs.get("writing_state") or "") == "completed_step" else 0.0
                    cur_cross = 1.0 if obs.get("crossed_out_or_erased") else 0.0
                    if cur_cross > 0.5 or cur_disc_p < 0.25:
                        cur_rec_p = 0.0
                elif phase == "recheck":
                    pp = (dlog.get("persistence_status") or {}).get("prob_persists")
                    if pp is None:
                        pp = 0.85 if str(obs.get("persistence_status") or "").lower() == "persists" else 0.02
                    cur_rec_p = float(min(1.0, max(0.0, float(pp))))
                    cur_rec_h = ent
                w_ptr += 1

            while d_ptr < len(d_events) and d_events[d_ptr][0] <= t_now + 1e-6:
                tc_d, dobj = d_events[d_ptr]
                sa = float(dobj.get("s_addr") or (0.9 if dobj.get("allow_speak") else 0.02))
                cur_addr_p = float(min(1.0, max(0.0, sa)))
                if tc_d > t_prev and cur_addr_p >= 0.45:
                    pulse = cur_addr_p
                d_ptr += 1

            # Mild exponential decay of speech state when floor quiet
            if pulse == 0.0:
                cur_addr_p *= 0.65

            vlm_feats[idx] = np.asarray(
                [cur_disc_p, cur_disc_h, cur_comp, cur_cross, cur_rec_p, cur_rec_h, cur_addr_p, pulse],
                dtype=np.float32,
            )

        feat_14 = np.concatenate([vlm_feats, phys], axis=-1).astype(np.float32)
        out[rid] = (feat_14, media_t)
    return out


def export_oof_live_gate_run(
    out_live_dir: Path,
    model_id: str,
    records_by_id: Dict[str, Dict[str, Any]],
    oof_preds: Sequence[Dict[str, Any]],
    oof_thresholds: Dict[str, float],
) -> int:
    """Export out-of-fold alpha=0.05 gate triggers in the exact schema consumed by `run_seic_gate_with_vlm.py`."""
    out_live_dir.mkdir(parents=True, exist_ok=True)
    n_trig = 0
    all_recs = []
    for p in sorted(oof_preds, key=lambda x: x["recording_id"]):
        rid = p["recording_id"]
        lam = float(oof_thresholds[rid])
        step_scores = p["step_scores"]
        probs = p["probs"]

        trig_t: Optional[float] = None
        trig_mode = "silent"
        trig_s = 0.0
        ev_lines: List[str] = []

        gold_info = records_by_id[rid].get("gold") or {}
        raw_dur = gold_info.get("media_duration_s", records_by_id[rid].get("media_duration_s"))
        horizon_s = (float(raw_dur) + 5.0) if raw_dur is not None else float("inf")

        for (t_s, s_val), pr in zip(step_scores, probs):
            p_err = float(pr[CLASS_SPEAK_ERR])
            p_qa = float(pr[CLASS_SPEAK_QA])
            dec = "silent"
            if float(t_s) <= horizon_s + 1e-6 and trig_t is None and float(s_val) >= lam:
                trig_t = float(t_s)
                trig_s = float(s_val)
                trig_mode = "unlock:speak_qa" if p_qa >= p_err else "unlock:speak_err"
                dec = trig_mode
            ev_lines.append(
                json.dumps(
                    {
                        "media_t_s": round(float(t_s), 3),
                        "gate_s_t": round(float(s_val), 6),
                        "p_err": round(p_err, 6),
                        "p_qa": round(p_qa, 6),
                        "gate_threshold": round(lam, 6),
                        "gate_decision": dec,
                    },
                    ensure_ascii=False,
                )
            )

        cdir = out_live_dir / rid
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "events.jsonl").write_text("\n".join(ev_lines) + "\n", encoding="utf-8")

        utts = []
        if trig_t is not None:
            n_trig += 1
            utts.append(
                {
                    "emit_t_s": round(trig_t, 3),
                    "playback_start_t_s": round(trig_t, 3),
                    "end_t_s": round(trig_t + 1.0, 3),
                    "retract_t_s": None,
                    "retract_reason": None,
                    "text": "[GATE_TRIGGER_ONLY]",
                    "trigger_mode": trig_mode,
                    "trigger_score": round(trig_s, 6),
                    "conformal_threshold": round(lam, 6),
                }
            )
        rec_obj = {
            "done": True,
            "recording_id": rid,
            "case_id": records_by_id[rid]["case_id"],
            "model_id": model_id,
            "supports_retraction": True,
            "supports_streaming_audio": False,
            "failed": False,
            "error_message": None,
            "utterances": utts,
            "step_scores": [[round(float(t), 3), round(float(s), 6)] for t, s in step_scores],
            "telemetry": {
                "alpha": 0.05,
                "conformal_threshold": round(lam, 6),
                "gate_triggered": trig_t is not None,
                "trigger_mode": trig_mode,
            },
        }
        (cdir / "result.json").write_text(json.dumps(rec_obj, ensure_ascii=False, indent=2), encoding="utf-8")
        all_recs.append(rec_obj)

    with (out_live_dir / "model_runs.jsonl").open("w", encoding="utf-8") as f:
        for r in all_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return n_trig


def evaluate_gate_protocol(
    name: str,
    splits: Sequence[Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]],
    *,
    feature_source: str,
    raw_npz_cache: Optional[Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = None,
    lowdim_cache: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None,
    arch: str = "gru",
    hidden_dim: int = 96,
    pca_dim: int = 128,
    epochs: int = 45,
    batch_size: int = 32,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
    export_live_dir: Optional[Path] = None,
    records_by_id: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    alphas = (0.02, 0.05, 0.10, 0.15, 0.20)
    pooled_thm1: Dict[str, List[Dict[str, Any]]] = {f"{a:.2f}": [] for a in alphas}
    pooled_cor1: Dict[str, List[Dict[str, Any]]] = {f"{a:.2f}": [] for a in alphas}

    oof_preds_all: List[Dict[str, Any]] = []
    oof_lam05: Dict[str, float] = {}
    num_params = 0
    in_dim = 0

    for split_idx, (sname, train_recs, calib_recs, test_recs) in enumerate(splits):
        fit_recs, val_recs = split_train_fit_val(train_recs, n_subfolds=5, seed=seed)
        g_fit = {r["group_id"] for r in fit_recs}
        g_val = {r["group_id"] for r in val_recs}
        g_ca = {r["group_id"] for r in calib_recs}
        g_te = {r["group_id"] for r in test_recs}
        assert g_fit.isdisjoint(g_val) and g_fit.isdisjoint(g_ca) and g_val.isdisjoint(g_ca)
        assert g_fit.isdisjoint(g_te) and g_val.isdisjoint(g_te) and g_ca.isdisjoint(g_te)

        torch.manual_seed(seed)
        np.random.seed(seed)

        if feature_source == "npz_full":
            assert raw_npz_cache is not None
            tr_h = [raw_npz_cache[r["recording_id"]][0] for r in fit_recs]
            tr_c = [raw_npz_cache[r["recording_id"]][1] for r in fit_recs]
            tfm = CausalFeatureTransform(pca_dim=pca_dim).fit(tr_h, tr_c)

            def _enc_npz(rs: Sequence[Dict[str, Any]]) -> List[EncodedEpisode]:
                eps = []
                for r in rs:
                    h, c, p, t = raw_npz_cache[r["recording_id"]]
                    x = tfm.transform_sequence(h, c, p)
                    lab, fm, am = build_per_second_labels(t, r["gold"])
                    eps.append(
                        EncodedEpisode(
                            recording_id=r["recording_id"],
                            group_id=r["group_id"],
                            subject=r["subject"],
                            interaction_type=r["interaction_type"],
                            x=x,
                            media_t_s=t,
                            labels=lab,
                            forbid_mask=fm,
                            active_mask=am,
                            gold=r["gold"],
                        )
                    )
                return eps

            tr_eps, va_eps, ca_eps, te_eps = _enc_npz(fit_recs), _enc_npz(val_recs), _enc_npz(calib_recs), _enc_npz(test_recs)
        else:
            assert lowdim_cache is not None
            std_tfm = LowDimStandardizer().fit([lowdim_cache[r["recording_id"]][0] for r in fit_recs])

            def _enc_low(rs: Sequence[Dict[str, Any]]) -> List[EncodedEpisode]:
                eps = []
                for r in rs:
                     raw_x, t = lowdim_cache[r["recording_id"]]
                     x = std_tfm.transform(raw_x)
                     lab, fm, am = build_per_second_labels(t, r["gold"])
                     eps.append(
                         EncodedEpisode(
                             recording_id=r["recording_id"],
                             group_id=r["group_id"],
                             subject=r["subject"],
                             interaction_type=r["interaction_type"],
                             x=x,
                             media_t_s=t,
                             labels=lab,
                             forbid_mask=fm,
                             active_mask=am,
                             gold=r["gold"],
                         )
                     )
                return eps

            tr_eps, va_eps, ca_eps, te_eps = _enc_low(fit_recs), _enc_low(val_recs), _enc_low(calib_recs), _enc_low(test_recs)

        tr_eps = causal_counterfactual_augment(tr_eps, seed=seed)
        in_dim = int(tr_eps[0].x.shape[1])

        if arch == "linear":
            model: nn.Module = LinearProbeGate(in_dim=in_dim).to(device)
        else:
            model = CausalInterventionGate(in_dim=in_dim, hidden_dim=hidden_dim, num_layers=2, dropout=0.15).to(device)
        num_params = model.num_parameters()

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

            # Checkpoint selection STRICTLY on internal val_recs (calib_recs remains untouched!)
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

        # Theorem 1 calibration ONCE on frozen model over untouched calib_recs
        cal_preds = predict_episode_scores(model, ca_eps, device)
        cal_peaks_all = [compute_episode_forbidden_peak(p["step_scores"], p["gold"]) for p in cal_preds]
        cal_peaks_res = [
            compute_episode_forbidden_peak(p["step_scores"], p["gold"])
            for p in cal_preds
            if p["interaction_type"] in RESTRAINT_TYPES
        ]
        te_preds = predict_episode_scores(model, te_eps, device)

        lam05_this = calibrate_conformal_threshold(cal_peaks_all, 0.05)
        for p in te_preds:
            oof_preds_all.append(p)
            oof_lam05[p["recording_id"]] = lam05_this

        for a in alphas:
            ak = f"{a:.2f}"
            lam_all = calibrate_conformal_threshold(cal_peaks_all, a)
            lam_res = calibrate_conformal_threshold(cal_peaks_res, a)
            for p in te_preds:
                pooled_thm1[ak].append(evaluate_episode_under_threshold(p["step_scores"], p["gold"], lam_all))
                pooled_cor1[ak].append(evaluate_episode_under_threshold(p["step_scores"], p["gold"], lam_res))

    # Measure exact single-step CPU online inference latency (ms/frame)
    dummy_m: nn.Module = (
        LinearProbeGate(in_dim=in_dim)
        if arch == "linear"
        else CausalInterventionGate(in_dim=in_dim, hidden_dim=hidden_dim, num_layers=2)
    )
    dummy_m.eval()
    dummy_x = torch.zeros((1, 1, in_dim), dtype=torch.float32)
    with torch.no_grad():
        for _ in range(20):
            dummy_m(dummy_x)
        t_bench = time.perf_counter()
        for _ in range(500):
            dummy_m(dummy_x)
        cpu_step_ms = round((time.perf_counter() - t_bench) * 1000.0 / 500.0, 4)

    n_exported_trig = None
    if export_live_dir is not None and records_by_id is not None:
        n_exported_trig = export_oof_live_gate_run(
            export_live_dir, f"seic_gate_{name}_a005", records_by_id, oof_preds_all, oof_lam05
        )

    wall_s = round(time.monotonic() - t0, 2)
    out_obj = {
        "variant": name,
        "arch": arch,
        "in_dim": in_dim,
        "hidden_dim": 0 if arch == "linear" else hidden_dim,
        "num_params": num_params,
        "cpu_step_ms": cpu_step_ms,
        "wall_sec": wall_s,
        "exported_triggers_a005": n_exported_trig,
        "theorem1_all_calib": {ak: summarize_detailed(evs) for ak, evs in pooled_thm1.items()},
        "corollary1_restraint_calib": {ak: summarize_detailed(evs) for ak, evs in pooled_cor1.items()},
    }
    m05 = out_obj["theorem1_all_calib"]["0.05"]
    print(
        f"[{name:24s}] params={num_params:6d} ({cpu_step_ms:.3f}ms/step) | "
        f"a=0.05: H_tim={m05['h_timing']:5.2f}% S_act={m05['s_act_timing']:5.2f}% "
        f"S_res={m05['s_res_timing']:5.2f}% FIR_ep={m05['fir_ep']:4.2f}% FIR_n0n4={m05['fir_n0n4']:4.2f}%"
        + (f" | exported_trigs={n_exported_trig}" if n_exported_trig is not None else ""),
        flush=True,
    )
    return out_obj


def main() -> None:
    ap = argparse.ArgumentParser(description="SEIC-Gate Backbone & Gate-Head Parameter Scaling Suite on Verified-278.")
    ap.add_argument("--root", type=Path, default=Path(os.environ.get("OMNITUTOR_ROOT", "./data")))
    ap.add_argument(
        "--vlm-runs",
        nargs="*",
        default=[],
        help="Optional label:run_dir pairs (e.g. qwen3vl2b:runs/seic_v7_2b_full_socratic qwen3vl4b:runs/seic_v7_4b_full_socratic)",
    )
    ap.add_argument(
        "--extra-feat-dirs",
        nargs="*",
        default=[],
        help="Optional label:feat_npz_dir pairs (e.g. sage8b:runs/seic_gate_feats_sage)",
    )
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    root = args.root
    records = load_dataset_records(
        root / "manifests_v278/eval_inputs_verified278.jsonl",
        root / "manifests_v278/gold_private.jsonl",
        root / "runs/seic_gate_feats_minicpm",
    )
    records_by_id = {r["recording_id"]: r for r in records}
    raw_cache = {r["recording_id"]: load_raw_features(r) for r in records}
    phys_only_cache = {rid: (vals[2], vals[3]) for rid, vals in raw_cache.items()}

    # 1. Build 5-fold problem-grouped nested CV splits + 4-subject LOSO splits
    folds = make_stratified_group_folds(records, n_folds=5, seed=42)
    cv5_splits = []
    for k in range(5):
        te = [records[i] for i in folds[k]]
        ca = [records[i] for i in folds[(k + 1) % 5]]
        tr = [records[i] for f in range(5) if f not in (k, (k + 1) % 5) for i in folds[f]]
        cv5_splits.append((f"fold{k}", tr, ca, te))

    core_subjs = ("mathematics", "english", "physics", "chemistry")
    core_recs = [r for r in records if str(r["subject"]).lower() in core_subjs]
    loso_splits = []
    for subj in core_subjs:
        te = [r for r in core_recs if str(r["subject"]).lower() == subj]
        oth = [r for r in core_recs if str(r["subject"]).lower() != subj]
        sfolds = make_stratified_group_folds(oth, n_folds=4, seed=42)
        ca = [oth[i] for i in sfolds[0]]
        tr = [oth[i] for f in range(1, 4) for i in sfolds[f]]
        loso_splits.append((f"loso_{subj}", tr, ca, te))

    report: Dict[str, Any] = {"cv5": {}, "loso": {}}

    print("=== [A] GATE HEAD PARAMETER SCALING (5-Fold Nested CV & Zero-Shot LOSO) ===", flush=True)
    head_configs = [
        ("head_linear_0.4k", dict(arch="linear", hidden_dim=0)),
        ("head_micro_gru_5k", dict(arch="gru", hidden_dim=16)),
        ("head_small_gru_35k", dict(arch="gru", hidden_dim=48)),
        ("head_full_gru_126k", dict(arch="gru", hidden_dim=96)),
    ]
    for hname, hkw in head_configs:
        exp_dir = None
        if hname == "head_micro_gru_5k":
            exp_dir = root / "runs/v8_clean/seic_gate_live_micro5k_a005"
        elif hname == "head_full_gru_126k":
            exp_dir = root / "runs/v8_clean/seic_gate_live_full126k_a005"
        report["cv5"][hname] = evaluate_gate_protocol(
            hname,
            cv5_splits,
            feature_source="npz_full",
            raw_npz_cache=raw_cache,
            export_live_dir=exp_dir,
            records_by_id=records_by_id if exp_dir is not None else None,
            **hkw,
        )
        report["loso"][hname] = evaluate_gate_protocol(
            f"{hname}_loso", loso_splits, feature_source="npz_full", raw_npz_cache=raw_cache, **hkw
        )

    print("=== [B] ZERO-BACKBONE PURE-PHYSICAL MICRO-GATE (0B VLM Weights) ===", flush=True)
    report["cv5"]["backbone_phys_0b_3k"] = evaluate_gate_protocol(
        "backbone_phys_0b_3k",
        cv5_splits,
        feature_source="lowdim",
        lowdim_cache=phys_only_cache,
        arch="gru",
        hidden_dim=16,
        export_live_dir=root / "runs/v8_clean/seic_gate_live_phys0b_a005",
        records_by_id=records_by_id,
    )
    report["loso"]["backbone_phys_0b_3k"] = evaluate_gate_protocol(
        "backbone_phys_0b_3k_loso",
        loso_splits,
        feature_source="lowdim",
        lowdim_cache=phys_only_cache,
        arch="gru",
        hidden_dim=16,
    )
    report["cv5"]["backbone_phys_0b_114k"] = evaluate_gate_protocol(
        "backbone_phys_0b_114k",
        cv5_splits,
        feature_source="lowdim",
        lowdim_cache=phys_only_cache,
        arch="gru",
        hidden_dim=96,
    )

    # Optional extra hidden-state .npz backbones
    for spec in args.extra_feat_dirs:
        if ":" not in spec:
            continue
        lbl, fdir_s = spec.split(":", 1)
        fdir = Path(fdir_s) if Path(fdir_s).is_absolute() else (root / fdir_s)
        sub_recs = load_dataset_records(
            root / "manifests_v278/eval_inputs_verified278.jsonl",
            root / "manifests_v278/gold_private.jsonl",
            fdir,
        )
        if all(r["has_npz"] for r in sub_recs):
            print(f"=== [C] EXTRA FROZEN BACKBONE NPZ: {lbl} ({fdir}) ===", flush=True)
            scache = {r["recording_id"]: load_raw_features(r) for r in sub_recs}
            report["cv5"][f"backbone_npz_{lbl}"] = evaluate_gate_protocol(
                f"backbone_npz_{lbl}",
                cv5_splits,
                feature_source="npz_full",
                raw_npz_cache=scache,
                arch="gru",
                hidden_dim=96,
                export_live_dir=root / f"runs/v8_clean/seic_gate_live_{lbl}_a005",
                records_by_id=records_by_id,
            )

    # Optional causal VLM perceptual trajectory backbones (e.g. 2B, 4B, Qwen4-35B-A3B, 32B)
    for spec in args.vlm_runs:
        if ":" not in spec:
            continue
        lbl, rdir_s = spec.split(":", 1)
        rdir = Path(rdir_s) if Path(rdir_s).is_absolute() else (root / rdir_s)
        if not (rdir / "cases").exists():
            print(f"SKIP missing VLM run dir: {rdir}", flush=True)
            continue
        print(f"=== [D] CAUSAL VLM PERCEPTUAL GATE: {lbl} ({rdir}) ===", flush=True)
        vcache = extract_causal_vlm_trajectories(rdir, records, phys_only_cache)
        report["cv5"][f"backbone_vlm_{lbl}_25k"] = evaluate_gate_protocol(
            f"backbone_vlm_{lbl}_25k",
            cv5_splits,
            feature_source="lowdim",
            lowdim_cache=vcache,
            arch="gru",
            hidden_dim=48,
            export_live_dir=root / f"runs/v8_clean/seic_gate_live_{lbl}_a005",
            records_by_id=records_by_id,
        )
        report["loso"][f"backbone_vlm_{lbl}_25k"] = evaluate_gate_protocol(
            f"backbone_vlm_{lbl}_25k_loso",
            loso_splits,
            feature_source="lowdim",
            lowdim_cache=vcache,
            arch="gru",
            hidden_dim=48,
        )

    out_path = args.out_json or (root / "runs/v8_clean/gate_scaling_summary_v8.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"SAVED GATE SCALING SUMMARY -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
