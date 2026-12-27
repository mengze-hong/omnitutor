from __future__ import annotations
import sys as _sys_init
from pathlib import Path as _Path_init
_REPO_ROOT_INIT = _Path_init(__file__).resolve().parents[1]
for _p_init in (
    str(_REPO_ROOT_INIT),
    str(_REPO_ROOT_INIT / "omnitutor_seic"),
    str(_REPO_ROOT_INIT / "eval"),
):
    if _p_init not in _sys_init.path:
        _sys_init.path.insert(0, _p_init)
import os
#!/usr/bin/env python3
"""Continuous Log-Odds Conformal Calibration on SEIC-Harness (32B) + Empirical Proposition 1 + Gate LOSO Ablations."""

import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(os.environ.get("OMNITUTOR_ROOT", "./data"))
EVAL_DIR = ROOT / "eval"
for p in (ROOT, EVAL_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from seic_conformal import (  # noqa: E402
    RESTRAINT_TYPES,
    calibrate_conformal_threshold,
    compute_episode_forbidden_peak,
    evaluate_episode_under_threshold,
)

ACTIVE_TYPES = ("N1", "N3", "N5")
RESTRAINT_TUP = ("N0", "N2", "N4")


def _score_visual_commit(o: Dict[str, Any], t_s: float) -> Tuple[float, float]:
    obs = o.get("obs") or {}
    telem = (o.get("telem") or {}).get("logits") or {}
    mean_lp = float(telem["mean_token_logprob"]) if telem.get("mean_token_logprob") is not None else -0.25
    min_lp = float(telem["min_token_logprob"]) if telem.get("min_token_logprob") is not None else -1.0
    mean_h = float(telem["mean_step_entropy"]) if telem.get("mean_step_entropy") is not None else 0.25
    conf = float(obs["confidence"]) if obs.get("confidence") is not None else 0.0
    if 0.0 < conf <= 1.0:
        conf *= 100.0
    logit_m = 1.5 + 0.03 * (conf - 80.0) + 1.2 * mean_lp + 0.35 * min_lp - 1.1 * mean_h
    sc = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit_m))))
    return (t_s, sc)


def extract_continuous_harness_scores_from_records(
    watch_rows: Sequence[Dict[str, Any]],
    dial_rows: Sequence[Dict[str, Any]],
    utterances: Optional[Sequence[Dict[str, Any]]] = None,
) -> List[Tuple[float, float]]:
    """Compute strictly continuous, tie-free causal intervention score in (0, 1) from raw token logprobs & step entropy.

    Visual branch strictly requires explicit commit decisions matching Algorithm 1 (`seic_core.py`):
    - immediate commit: `phase == "recheck"`, `persists && not changed`, AND `decision == "commit"`;
    - deferred floor-flush commit: `phase == "floor_flush"`, `persists && not changed`, AND `decision == "commit_floor_flush"`
      (or, when replaying legacy traces recorded before explicit `floor_flush` watch entries, a logged `visual_*`
      zero-VLM-latency flush utterance paired to its preceding `confirm_wait_floor` recheck).
    Missing, null, empty, or non-commit decisions (`open_hypothesis`, `wait`, `retract_candidate`, un-flushed
    `confirm_wait_floor`) are unconditionally dropped. Speech branch scores reply-allowed `TO_TUTOR`/`READ_ERR`
    turns under the unified conformal threshold `lambda_hat`.
    """
    scores: List[Tuple[float, float]] = []
    # Track chronological active-wait windows and immediate-commit timestamps for strict 1-to-1 legacy floor-flush replay
    cwf_windows: List[Tuple[float, float, float, Dict[str, Any]]] = []  # (t_start, t_ready, t_end_valid, row)
    immediate_commit_raw_ts: List[float] = []
    has_explicit_floor_flush = any(
        o.get("phase") == "floor_flush" and str(o.get("decision") or "").strip().lower() == "commit_floor_flush"
        for o in watch_rows
    )

    def _close_open_cwf(at_t: float) -> None:
        if cwf_windows and cwf_windows[-1][2] == float("inf"):
            t0, tr, _, row = cwf_windows[-1]
            cwf_windows[-1] = (t0, tr, at_t, row)

    # 1. Visual persistence rechecks & deferred floor-flush commits (strictly explicit commit decisions ONLY)
    for o in sorted(watch_rows, key=lambda x: float(x.get("t_s", 0.0))):
        phase = o.get("phase")
        t_raw = float(o.get("t_s", 0.0))
        if phase == "recheck":
            _close_open_cwf(t_raw)
        elif phase == "discover":
            raw_d = str(o.get("decision") or "").strip().lower()
            if raw_d in ("open_hypothesis", "clear", "retract_candidate"):
                _close_open_cwf(t_raw)

        obs = o.get("obs") or {}
        status = str(obs.get("persistence_status") or "").strip().lower()
        changed = bool(obs.get("changed_or_erased"))
        if not (status == "persists" and not changed):
            continue
        raw_dec = o.get("decision")
        if not isinstance(raw_dec, str) or not raw_dec.strip():
            continue
        dec = raw_dec.strip().lower()
        if phase == "recheck":
            lat_d = (o.get("telem") or {}).get("latency") or {}
            raw_vlm_ms = lat_d.get("vlm_ms")
            vlm_ms = float(raw_vlm_ms) if raw_vlm_ms is not None else 1200.0
            t_ready = t_raw + vlm_ms / 1000.0
            if dec == "commit":
                immediate_commit_raw_ts.append(t_raw)
                scores.append(_score_visual_commit(o, t_ready))
            elif dec == "confirm_wait_floor":
                cwf_windows.append((t_raw, t_ready, float("inf"), o))
        elif phase == "floor_flush" and dec == "commit_floor_flush":
            _close_open_cwf(t_raw)
            lat_d = (o.get("telem") or {}).get("latency") or {}
            raw_vlm_ms = lat_d.get("vlm_ms")
            vlm_ms = float(raw_vlm_ms) if raw_vlm_ms is not None else 0.0
            t_flush = t_raw + vlm_ms / 1000.0
            raw_ready = o.get("recheck_ready_t_s")
            t_eff = max(t_flush, float(raw_ready)) if raw_ready is not None else t_flush
            scores.append(_score_visual_commit(o, t_eff))

    # Legacy trace compatibility: strict 1-to-1 replay of deferred floor-flush commits (excluding immediate commits & honoring causal availability!)
    if not has_explicit_floor_flush and cwf_windows and utterances:
        used_cwf: set[int] = set()
        used_imm: set[int] = set()
        for u in sorted(utterances, key=lambda x: float(x.get("emit_t_s", 0.0))):
            src = str(u.get("source") or "")
            raw_vlm_lat = u.get("vlm_latency_ms")
            if not (src.startswith("visual_") and raw_vlm_lat is not None and abs(float(raw_vlm_lat)) < 1e-6):
                continue
            et = float(u["emit_t_s"])
            # Exclude zero-latency utterances that already belong to an immediate `decision == "commit"` recheck!
            matched_imm = None
            for idx_i, tc in enumerate(immediate_commit_raw_ts):
                if idx_i not in used_imm and abs(et - tc) <= 1e-6:
                    matched_imm = idx_i
                    break
            if matched_imm is not None:
                used_imm.add(matched_imm)
                continue
            # Strictly pair with the unique active `confirm_wait_floor` window covering `et` (1-to-1, never double-counted)
            for idx_w, (t0, t_ready, t_end, c_row) in enumerate(cwf_windows):
                if idx_w not in used_cwf and (t0 - 1e-6) <= et < (t_end - 1e-6):
                    used_cwf.add(idx_w)
                    scores.append(_score_visual_commit(c_row, max(et, t_ready)))
                    break

    # 2. Speech addressee / oral-reading gate steps (strict Algorithm 1: score ONLY reply-allowed turns)
    for o in dial_rows:
        if o.get("suppressed_by_causal_floor"):
            continue
        r_lbl = str(o.get("route_label") or "SELF_TALK").upper()
        if not (r_lbl in ("TO_TUTOR", "READ_ERR") and o.get("allow_speak")):
            continue
        raw_dial_ms = o.get("total_dial_ms")
        if raw_dial_ms is None:
            raw_dial_ms = o.get("gate_ms")
        dial_ms = float(raw_dial_ms) if raw_dial_ms is not None else 350.0
        t_s = float(o["t_s"]) + dial_ms / 1000.0
        gtelem = ((o.get("gate_telem") or {}).get("logits") or {})
        rtelem = ((o.get("resp_telem") or {}).get("logits") or {})
        s_addr = float(o["s_addr"]) if o.get("s_addr") is not None else 0.0
        g_h = float(gtelem["mean_step_entropy"]) if gtelem.get("mean_step_entropy") is not None else 0.15
        g_min_lp = float(gtelem["min_token_logprob"]) if gtelem.get("min_token_logprob") is not None else -0.5
        r_lp = (
            float(rtelem["mean_token_logprob"])
            if (rtelem and rtelem.get("mean_token_logprob") is not None)
            else (-0.2 if rtelem else -0.35)
        )
        base_m = math.log(max(1e-5, min(1.0 - 1e-5, s_addr)) / max(1e-5, 1.0 - min(1.0 - 1e-5, s_addr)))
        # Distinguish proactive READ_ERR (higher risk) from explicit TO_TUTOR query via responder certainty
        bonus = 0.6 if r_lbl == "TO_TUTOR" else -0.35
        logit_m = 0.45 * base_m + bonus + 0.9 * r_lp + 0.4 * g_min_lp - 1.2 * g_h
        sc = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit_m))))
        scores.append((t_s, sc))

    scores.sort(key=lambda x: x[0])
    return scores


def extract_continuous_harness_scores(case_dir: Path) -> List[Tuple[float, float]]:
    w_path = case_dir / "watch_trace.jsonl"
    d_path = case_dir / "dialogue_trace.jsonl"
    r_path = case_dir / "result.json"
    w_rows = [json.loads(ln) for ln in w_path.read_text(encoding="utf-8").splitlines() if ln.strip()] if w_path.exists() else []
    d_rows = [json.loads(ln) for ln in d_path.read_text(encoding="utf-8").splitlines() if ln.strip()] if d_path.exists() else []
    utts = None
    if r_path.exists():
        try:
            utts = (json.loads(r_path.read_text(encoding="utf-8")) or {}).get("utterances")
        except Exception:
            utts = None
    return extract_continuous_harness_scores_from_records(w_rows, d_rows, utterances=utts)


def eval_continuous_harness_crc() -> Dict[str, Any]:
    from seic_gate_train import load_dataset_records, make_stratified_group_folds

    gold_list = [json.loads(l) for l in (ROOT / "manifests_v278/gold_private.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    gate_recs = load_dataset_records(
        ROOT / "manifests_v278/eval_inputs_verified278.jsonl",
        ROOT / "manifests_v278/gold_private.jsonl",
        ROOT / "runs/seic_gate_feats_minicpm",
    )
    gid_by_rid = {r["recording_id"]: r["group_id"] for r in gate_recs}
    run_dir = ROOT / "runs/seic_v6_32b_full_socratic"
    cdir = run_dir / "cases"
    mr_path = run_dir / "model_runs.jsonl"
    mr_utts: Dict[str, List[Dict[str, Any]]] = {}
    if mr_path.exists():
        for ln in mr_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                mr_utts[obj["recording_id"]] = obj.get("utterances") or []

    records = []
    for g in gold_list:
        rid = g["recording_id"]
        w_path = cdir / rid / "watch_trace.jsonl"
        d_path = cdir / rid / "dialogue_trace.jsonl"
        w_rows = [json.loads(ln) for ln in w_path.read_text(encoding="utf-8").splitlines() if ln.strip()] if w_path.exists() else []
        d_rows = [json.loads(ln) for ln in d_path.read_text(encoding="utf-8").splitlines() if ln.strip()] if d_path.exists() else []
        sc_pairs = extract_continuous_harness_scores_from_records(w_rows, d_rows, utterances=mr_utts.get(rid))
        records.append({
            "recording_id": rid,
            "interaction_type": g["interaction_type"],
            "subject": g["subject"],
            "group_id": gid_by_rid[rid],
            "gold": g,
            "step_scores": sc_pairs,
        })

    folds = make_stratified_group_folds(records, n_folds=5, seed=42)
    alphas = [0.02, 0.05, 0.10, 0.15, 0.20]
    pooled_thm1: Dict[str, List[Dict[str, Any]]] = {f"{a:.2f}": [] for a in alphas}
    pooled_cor1: Dict[str, List[Dict[str, Any]]] = {f"{a:.2f}": [] for a in alphas}

    for k in range(5):
        te = [records[i] for i in folds[k]]
        ca = [records[i] for f in range(5) if f != k for i in folds[f]]
        peaks_all = [compute_episode_forbidden_peak(r["step_scores"], r["gold"]) for r in ca]
        peaks_res = [
            compute_episode_forbidden_peak(r["step_scores"], r["gold"])
            for r in ca
            if r["interaction_type"] in RESTRAINT_TYPES
        ]
        for a in alphas:
            ak = f"{a:.2f}"
            lam_all = calibrate_conformal_threshold(peaks_all, a)
            lam_res = calibrate_conformal_threshold(peaks_res, a)
            for r in te:
                ea = evaluate_episode_under_threshold(r["step_scores"], r["gold"], lam_all)
                ea["interaction_type"] = r["interaction_type"]
                pooled_thm1[ak].append(ea)
                er = evaluate_episode_under_threshold(r["step_scores"], r["gold"], lam_res)
                er["interaction_type"] = r["interaction_type"]
                pooled_cor1[ak].append(er)

    def _sum(evs: List[Dict[str, Any]]) -> Dict[str, Any]:
        by_n: Dict[str, List[float]] = defaultdict(list)
        ep_v, res_v, n0n4_v, n_res, n_n0n4 = 0, 0, 0, 0, 0
        for e in evs:
            nt = e["interaction_type"]
            t_ok = bool(e.get("timing_valid", e.get("timing_pass", False)))
            by_n[nt].append(1.0 if t_ok else 0.0)
            v = bool(e.get("false_interruption", False))
            if v:
                ep_v += 1
            if nt in RESTRAINT_TYPES:
                n_res += 1
                if v:
                    res_v += 1
            if nt in ("N0", "N4"):
                n_n0n4 += 1
                if v:
                    n0n4_v += 1
        sa = sum(sum(by_n[k]) / max(1, len(by_n[k])) for k in ACTIVE_TYPES) / 3.0
        sr = sum(sum(by_n[k]) / max(1, len(by_n[k])) for k in RESTRAINT_TUP) / 3.0
        ht = (200.0 * sa * sr / (sa + sr)) if (sa + sr) > 0 else 0.0
        return {
            "H_tim": round(ht, 6),
            "S_act_tim": round(100.0 * sa, 6),
            "S_res_tim": round(100.0 * sr, 6),
            "FIR_ep": round(100.0 * ep_v / max(1, len(evs)), 6),
            "FIR_res": round(100.0 * res_v / max(1, n_res), 6),
            "FIR_n0n4": round(100.0 * n0n4_v / max(1, n_n0n4), 6),
            "N1_tim": round(100.0 * sum(by_n["N1"]) / max(1, len(by_n["N1"])), 6),
            "N2_tim": round(100.0 * sum(by_n["N2"]) / max(1, len(by_n["N2"])), 6),
            "N3_tim": round(100.0 * sum(by_n["N3"]) / max(1, len(by_n["N3"])), 6),
        }

    return {
        "theorem1_all_calib": {ak: _sum(evs) for ak, evs in pooled_thm1.items()},
        "corollary1_restraint_calib": {ak: _sum(evs) for ak, evs in pooled_cor1.items()},
    }


def eval_prop1_on_polling() -> Dict[str, Any]:
    """Empirical Proposition 1 on repeated 2s visual checks over clean episodes (32B vanilla_polling watch_trace)."""
    gold_map = {
        json.loads(l)["recording_id"]: json.loads(l)
        for l in (ROOT / "manifests_v278/gold_private.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    }
    cdir = ROOT / "runs/seic_v6_32b_vanilla_polling/cases"
    # Note: in vanilla_polling, each spoken utterance pauses checks until play_until, so let's also inspect ALL watch_trace
    # checks across N0+N4 AND also inspect open-4B per-second duplex/VLM repeated frame alarms!
    seqs_32b: List[List[int]] = []
    for rid, g in sorted(gold_map.items()):
        if g["interaction_type"] not in ("N0", "N4"):
            continue
        wp = cdir / rid / "watch_trace.jsonl"
        if not wp.exists():
            continue
        seq = []
        for ln in wp.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            obs = (json.loads(ln).get("obs") or {})
            act = 1 if str(obs.get("action") or "").strip().lower() == "speak" else 0
            seq.append(act)
        if len(seq) >= 2:
            seqs_32b.append(seq)

    # Also compute on frozen MiniCPM-o 4.5 1Hz per-second binary alarm (delta_sl > -1.0) across clean N0+N4 episodes!
    from seic_gate_train import load_dataset_records, load_raw_features

    gate_recs = load_dataset_records(
        ROOT / "manifests_v278/eval_inputs_verified278.jsonl",
        ROOT / "manifests_v278/gold_private.jsonl",
        ROOT / "runs/seic_gate_feats_minicpm",
    )
    seqs_1hz: List[List[int]] = []
    for r in gate_recs:
        if r["interaction_type"] not in ("N0", "N4"):
            continue
        _, c_arr, _, _ = load_raw_features(r)
        # c_arr[:, 2] is delta_sl = logit(speak) - logit(listen)
        delta_sl = c_arr[:, 2]
        seq = [1 if float(x) > -1.0 else 0 for x in delta_sl]
        if len(seq) >= 3:
            seqs_1hz.append(seq)

    def _stats(seqs: List[List[int]]) -> Dict[str, Any]:
        all_z = [z for s in seqs for z in s]
        p11_cond = [s[i + 1] for s in seqs for i in range(len(s) - 1) if s[i] == 1]
        p111_cond = [s[i + 2] for s in seqs for i in range(len(s) - 2) if (s[i] == 1 and s[i + 1] == 1)]
        j2 = [1 if (s[i] == 1 and s[i + 1] == 1) else 0 for s in seqs for i in range(len(s) - 1)]
        j3 = [1 if (s[i] == 1 and s[i + 1] == 1 and s[i + 2] == 1) else 0 for s in seqs for i in range(len(s) - 2)]
        p0 = sum(all_z) / max(1, len(all_z))
        rho2 = sum(p11_cond) / max(1, len(p11_cond))
        rho3 = sum(p111_cond) / max(1, len(p111_cond))
        rho_min = min(rho2, rho3)
        emp_k2 = sum(j2) / max(1, len(j2))
        emp_k3 = sum(j3) / max(1, len(j3))
        iid_k2 = p0 ** 2
        iid_k3 = p0 ** 3
        return {
            "n_episodes": len(seqs),
            "n_checks": len(all_z),
            "p0_pct": round(100.0 * p0, 2),
            "rho": round(rho_min, 4),
            "rho2": round(rho2, 4),
            "rho3": round(rho3, 4),
            "iid_K2_pct": round(100.0 * iid_k2, 4),
            "prop1_lb_K2_pct": round(100.0 * (p0 * rho_min), 2),
            "emp_K2_pct": round(100.0 * emp_k2, 2),
            "emp_over_iid_K2": round(emp_k2 / max(1e-12, iid_k2), 2),
            "iid_K3_pct": round(100.0 * iid_k3, 4),
            "prop1_lb_K3_pct": round(100.0 * (p0 * (rho_min ** 2)), 2),
            "emp_K3_pct": round(100.0 * emp_k3, 2),
            "emp_over_iid_K3": round(emp_k3 / max(1e-12, iid_k3), 2),
            "episode_any_K2_pct": round(100.0 * sum(1 for s in seqs if any(s[i] == 1 and s[i + 1] == 1 for i in range(len(s) - 1))) / max(1, len(seqs)), 1),
        }

    return {
        "qwen32b_2s_polling_N0N4": _stats(seqs_32b),
        "minicpm_1hz_static_N0N4": _stats(seqs_1hz),
    }


def eval_gate_loso_ablations() -> Dict[str, Any]:
    """Run SEIC-Gate Zero-Shot LOSO ablations across the 4 core subjects (n=274) to test cross-subject transfer."""
    import torch
    from run_seic_gate_ablations import run_variant
    from seic_gate_train import load_dataset_records, load_raw_features, make_stratified_group_folds

    torch.set_num_threads(2)
    records = load_dataset_records(
        ROOT / "manifests_v278/eval_inputs_verified278.jsonl",
        ROOT / "manifests_v278/gold_private.jsonl",
        ROOT / "runs/seic_gate_feats_minicpm",
    )
    raw_cache = {r["recording_id"]: load_raw_features(r) for r in records}
    core_subjs = ("mathematics", "english", "physics", "chemistry")
    core_recs = [r for r in records if str(r["subject"]).lower() in core_subjs]

    splits = []
    for held in core_subjs:
        te = [r for r in core_recs if str(r["subject"]).lower() == held]
        rem = [r for r in core_recs if str(r["subject"]).lower() != held]
        rem_folds = make_stratified_group_folds(rem, n_folds=4, seed=42)
        ca = [rem[i] for i in rem_folds[0]]
        tr = [rem[i] for f in (1, 2, 3) for i in rem_folds[f]]
        splits.append((f"loso_{held}", tr, ca, te))

    out = {}
    for vname, kw in [
        ("full_seic_gate", dict(feat_mode="full", arch="gru", use_peak_hinge=True, augment=True)),
        ("no_cf_aug", dict(feat_mode="full", arch="gru", use_peak_hinge=True, augment=False)),
        ("no_hidden", dict(feat_mode="no_hidden", arch="gru", use_peak_hinge=True, augment=True)),
        ("no_peak_hinge", dict(feat_mode="full", arch="gru", use_peak_hinge=False, augment=True)),
    ]:
        out[vname] = run_variant(f"loso_{vname}", splits, raw_cache, **kw)
    return out


def main() -> None:
    global ROOT
    import argparse

    ap = argparse.ArgumentParser(description="Continuous Log-Odds Conformal Calibration (SEIC-Harness 32B), Prop. 1 Check, and LOSO Gate Ablations.")
    ap.add_argument("--root", type=Path, default=ROOT)
    args = ap.parse_args()
    ROOT = args.root

    print("=== [A] CONTINUOUS LOG-ODDS CONFORMAL CALIBRATION ON SEIC-HARNESS (32B) ===", flush=True)
    hcrc = eval_continuous_harness_crc()
    print(json.dumps(hcrc, indent=2), flush=True)

    print("=== [B] EMPIRICAL PROPOSITION 1 (32B 2s Polling & 1Hz Stream) ===", flush=True)
    p1 = eval_prop1_on_polling()
    print(json.dumps(p1, indent=2), flush=True)

    print("=== [C] SEIC-GATE ZERO-SHOT LOSO ABLATIONS (n=274) ===", flush=True)
    loso_ab = eval_gate_loso_ablations()

    res = {"harness_32b_continuous_crc": hcrc, "proposition1_polling_and_1hz": p1, "gate_loso_ablations": loso_ab}
    out_p = ROOT / "runs/v6_supplemental_crc_prop1_loso.json"
    out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"SAVED -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
