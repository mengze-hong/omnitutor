#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "omnitutor_seic"), str(_REPO_ROOT / "eval")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval.run_v6_complete_audit import (  # noqa: E402
    ACTIVE_TYPES,
    ALL_TYPES,
    RESTRAINT_TUP,
    RUN_MAP as BASE_RUN_MAP,
    analyze_one_system,
    compute_h_from_cases,
    compute_proposition1_empirical,
    holm_bonferroni,
    norm_problem_group,
    paired_permutation_test,
    run_harness_32b_conformal_audit,
)

ROOT = Path(os.environ.get("OMNITUTOR_ROOT", str(_REPO_ROOT / "data")))

EXTENDED_RUN_MAP: Dict[str, Tuple[str, str]] = {
    **BASE_RUN_MAP,
    # Leak-free v8 overrides for SEIC-Gate 8B & 126K -> 32B
    "seic_gate_8b": ("SEIC-Gate (MiniCPM-4.5)", "v8_clean/seic_gate_minicpm_8b_v8"),
    "seic_gate_32b": ("SEIC-Gate (MiniCPM+32B)", "v8_clean/seic_gate_full126k_to_32b"),
    # +2 Open-Weights Native Omnimodal Streaming Baselines (gpu02 H200 + 191 VoxCPM2)
    "qwen25_omni_7b": ("Qwen2.5-Omni-7B", "qwen2.5-omni-7b-voxcpm2"),
    "qwen3_omni_30ba3b": ("Qwen3-Omni-30B-A3B", "qwen3-omni-30b-a3b-voxcpm2"),
    # +4 Canonical Same-Backbone Qwen3-VL-32B Literature Streaming Baselines (v8 lp-fixed)
    "32b_acoustic_waittime": ("Acoustic Wait-Time (32B)", "seic_v7_32b_acoustic_waittime"),
    "32b_selective_speakprob": ("Selective Speak-Prob + CRC (32B)", "seic_v8_32b_selective_speakprob"),
    "32b_wald_sprt": ("Heuristic Seq.-Ratio (32B)", "seic_v8_32b_wald_sprt"),
    "32b_sliding_memory": ("Sliding-Memory Stream (32B)", "seic_v7_32b_sliding_memory"),
    # +2 Lightweight Open Plug-in Runs (Unified v7 Pipeline)
    "seic_v7_4b": ("SEIC-Harness (Qwen3-VL-4B v7)", "seic_v7_4b_socratic"),
    "seic_qwen4_3ba3b": ("SEIC-Harness (Qwen4-35B-A3B, 3B-act)", "seic_v7_qwen4_35ba3b_socratic"),
    # +4 SEIC-Sentinel Lightweight-Gate -> Heavy-Tutor Compute-Saving Cascades
    "sentinel_4b_to_32b": ("SEIC-Sentinel (4B -> 32B)", "seic_sentinel_4b_to_32b"),
    "sentinel_4b_to_claude": ("SEIC-Sentinel (4B -> Claude-5.5)", "seic_sentinel_4b_to_claude55"),
    "sentinel_qwen4_to_32b": ("SEIC-Sentinel (3B-MoE -> 32B)", "seic_sentinel_qwen4_3ba3b_to_32b"),
    "sentinel_qwen4_to_claude": ("SEIC-Sentinel (3B-MoE -> Claude-5.5)", "seic_sentinel_qwen4_3ba3b_to_claude55"),
    # +4 Compact Leak-Free Learned SEIC-Gate -> Open 32B End-to-End Scale Spectrum
    "gate_phys0b_to_32b": ("SEIC-Gate-Phys (0B, 3.4K -> 32B)", "v8_clean/seic_gate_phys0b_to_32b"),
    "gate_micro5k_to_32b": ("SEIC-Gate (5.9K Micro-GRU -> 32B)", "v8_clean/seic_gate_micro5k_to_32b"),
    "gate_4b_to_32b": ("SEIC-Gate (4B-Traj 29.1K -> 32B)", "v8_clean/seic_gate_4b_to_32b"),
    "gate_qwen4_to_32b": ("SEIC-Gate (3B-MoE-Traj 29.1K -> 32B)", "v8_clean/seic_gate_qwen4_to_32b"),
}


def content_dict_passed(
    cj: Optional[Dict[str, Any]],
    *,
    interaction_type: Optional[str] = None,
) -> Optional[bool]:
    """Exact ContentRubricScore.passed semantics (eval/schema.py:210-220); strictly reject invalid status or non-binary scores."""
    if cj is None:
        return None
    if is_failed_judge_rec(cj, require_rubric=True, interaction_type=interaction_type):
        raise ValueError(f"Invalid or errored content judge record (interaction_type={interaction_type}): {cj}")
    acc = int(cj["diagnostic_or_factual_accuracy"])
    grd = int(cj["contextual_grounding"])
    ped = int(cj["pedagogical_utility"])
    ok = (acc == 1) and (grd == 1) and (ped == 1)
    if cj.get("history_fidelity") is not None:
        ok = ok and (int(cj["history_fidelity"]) == 1)
    if cj.get("history_hallucination") is True:
        ok = False
    return bool(ok)


COUNTS_V278 = {"N0": 37, "N1": 70, "N2": 53, "N3": 58, "N4": 28, "N5": 32}
COUNTS_LOSO274 = {"N0": 36, "N1": 69, "N2": 52, "N3": 58, "N4": 28, "N5": 31}


def _refine_timing_block_exact6(blk: Dict[str, Any], *, scale_100: bool, counts: Dict[str, int]) -> Dict[str, Any]:
    """Eliminate upstream 2-/4-decimal double-rounding by recovering exact integer hits per interaction type."""
    out = dict(blk)
    rates_in = blk.get("rates")
    if not isinstance(rates_in, dict):
        return out
    mult = 100.0 if scale_100 else 1.0
    exact_rates: Dict[str, float] = {}
    hits: Dict[str, int] = {}
    for nt, denom in counts.items():
        if nt not in rates_in or rates_in[nt] is None:
            continue
        r_frac = float(rates_in[nt]) / mult
        c_hit = int(round(r_frac * denom))
        if abs(c_hit / float(denom) - r_frac) > 2e-3:
            raise ValueError(f"Non-integer hit rate on {nt}: rate={rates_in[nt]} denom={denom}")
        hits[nt] = c_hit
        exact_rates[nt] = c_hit / float(denom)
    act_vals = [exact_rates[k] for k in ("N1", "N3", "N5") if k in exact_rates]
    res_vals = [exact_rates[k] for k in ("N0", "N2", "N4") if k in exact_rates]
    if act_vals and res_vals:
        sa = sum(act_vals) / float(len(act_vals))
        sr = sum(res_vals) / float(len(res_vals))
        ht = (2.0 * sa * sr / (sa + sr)) if (sa + sr) > 0 else 0.0
        out["rates"] = {k: round(exact_rates[k] * mult, 6) for k in exact_rates}
        out["s_act_timing"] = round(sa * mult, 6)
        out["s_res_timing"] = round(sr * mult, 6)
        out["h_timing"] = round(ht * mult, 6)
        if "N0" in hits and "N4" in hits:
            n0n4_v = (counts["N0"] - hits["N0"]) + (counts["N4"] - hits["N4"])
            n0n4_d = counts["N0"] + counts["N4"]
            if "fir_n0n4" in out:
                out["fir_n0n4"] = round((n0n4_v / float(n0n4_d)) * mult, 6)
            if "fir_n0_n4" in out:
                out["fir_n0_n4"] = round((n0n4_v / float(n0n4_d)) * mult, 6)
    n_tot = int(blk.get("n") or sum(counts.values()))
    n_res = sum(counts[k] for k in ("N0", "N2", "N4") if k in counts)
    for fk, denom in (("fir_all", n_tot), ("fir_ep", n_tot), ("fir_restraint", n_res), ("fir_res", n_res)):
        if fk in out and out[fk] is not None:
            r_frac = float(out[fk]) / mult
            c_v = int(round(r_frac * denom))
            if abs(c_v / float(denom) - r_frac) <= 2e-3:
                out[fk] = round((c_v / float(denom)) * mult, 6)
    return out


def _refine_4b_ablations_exact6(ab4: Dict[str, Any]) -> Dict[str, Any]:
    """Recompute 4B component ablation S_act, S_res, H, and FIR_n0n4 in exact float64 from unique integer hits."""
    out: Dict[str, Any] = {}
    for k, rec in ab4.items():
        d = dict(rec)
        hits: Dict[str, int] = {}
        exact_r: Dict[str, float] = {}
        for nt, denom in COUNTS_V278.items():
            r_frac = float(d[nt]) / 100.0
            c_hit = int(round(r_frac * denom))
            if abs(c_hit / float(denom) - r_frac) > 2e-3:
                raise ValueError(f"4B ablation {k} {nt} non-integer hit rate: {d[nt]}")
            hits[nt] = c_hit
            exact_r[nt] = c_hit / float(denom)
            d[nt] = round(100.0 * exact_r[nt], 6)
        sa = sum(exact_r[nt] for nt in ACTIVE_TYPES) / 3.0
        sr = sum(exact_r[nt] for nt in RESTRAINT_TUP) / 3.0
        h = (2.0 * sa * sr / (sa + sr)) if (sa + sr) > 0 else 0.0
        fir_n0n4 = ((COUNTS_V278["N0"] - hits["N0"]) + (COUNTS_V278["N4"] - hits["N4"])) / 65.0
        d["S_act"] = round(100.0 * sa, 6)
        d["S_res"] = round(100.0 * sr, 6)
        d["H"] = round(100.0 * h, 6)
        d["FIR"] = round(100.0 * fir_n0n4, 6)
        d["FIR_n0n4"] = round(100.0 * fir_n0n4, 6)
        out[k] = d
    return out


def compute_agreement_stats(pairs: List[Tuple[int, int]]) -> Dict[str, Any]:
    n = len(pairs)
    if n == 0:
        return {"pairs": 0, "agree_pct": 0.0, "kappa": 0.0, "gwet_ac1": 0.0}
    a = sum(1 for p, s in pairs if p == 1 and s == 1)
    b = sum(1 for p, s in pairs if p == 1 and s == 0)
    c = sum(1 for p, s in pairs if p == 0 and s == 1)
    d = sum(1 for p, s in pairs if p == 0 and s == 0)
    po = (a + d) / float(n)
    p1 = (a + b) / float(n)
    s1 = (a + c) / float(n)
    pe_kappa = p1 * s1 + (1.0 - p1) * (1.0 - s1)
    kappa = (po - pe_kappa) / (1.0 - pe_kappa) if abs(1.0 - pe_kappa) > 1e-12 else 1.0
    pi1 = 0.5 * (p1 + s1)
    pe_ac1 = 2.0 * pi1 * (1.0 - pi1)
    ac1 = (po - pe_ac1) / (1.0 - pe_ac1) if abs(1.0 - pe_ac1) > 1e-12 else 1.0
    return {
        "pairs": n,
        "agree_pct": round(100.0 * po, 6),
        "kappa": round(float(kappa), 6),
        "gwet_ac1": round(float(ac1), 6),
        "prim_pass_rate": round(100.0 * p1, 6),
        "sec_pass_rate": round(100.0 * s1, 6),
    }


def spearman_rho(xs: List[float], ys: List[float]) -> float:
    n = len(xs)
    if n < 2:
        return 1.0

    def _ranks(vals: List[float]) -> np.ndarray:
        order = np.argsort(vals)
        ranks = np.empty(n, dtype=np.float64)
        i = 0
        while i < n:
            j = i
            while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            r = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                ranks[order[k]] = r
            i = j + 1
        return ranks

    rx = _ranks(xs)
    ry = _ranks(ys)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    return round(float(np.sum(rx * ry) / denom), 4) if denom > 1e-12 else 1.0


def load_call_budget(run_dir: Path, full_heavy_ref: int = 0) -> Dict[str, Any]:
    mr = run_dir / "model_runs.jsonl"
    cb_path = run_dir / "call_budget_summary.json"
    cb = json.loads(cb_path.read_text(encoding="utf-8")) if cb_path.exists() else {}
    if mr.exists():
        recs = [json.loads(l) for l in mr.read_text(encoding="utf-8").splitlines() if l.strip()]
        spoken_eps = sum(1 for r in recs if (r.get("utterances") or []))
        sent = sum(int((r.get("telemetry") or {}).get("sentinel_vlm_calls") or 0) for r in recs)
        heavy_t = sum(int((r.get("telemetry") or {}).get("heavy_tutor_vlm_calls") or 0) for r in recs)
        if sent > 0 or heavy_t > 0:
            tot = sent + heavy_t
            out = {
                "run_name": cb.get("run_name") or run_dir.name,
                "variant": cb.get("variant") or (recs[0].get("telemetry") or {}).get("variant", "unknown"),
                "n_episodes": len(recs),
                "spoken_episodes": spoken_eps,
                "sentinel_vlm_calls": sent,
                "heavy_tutor_vlm_calls": heavy_t,
                "total_vlm_calls": tot,
            }
            if full_heavy_ref > 0:
                out["full_harness_ref_calls"] = full_heavy_ref
                out["heavy_calls_saved_vs_full_harness_pct"] = round(100.0 * (1.0 - heavy_t / float(full_heavy_ref)), 6)
            return out
        tot_vlm = sum(
            int((r.get("telemetry") or {}).get("total_vlm_calls")
                or (
                    int((r.get("telemetry") or {}).get("watch_vlm_calls") or 0)
                    + int((r.get("telemetry") or {}).get("recheck_vlm_calls") or 0)
                    + int((r.get("telemetry") or {}).get("retraction_vlm_calls") or 0)
                    + int((r.get("telemetry") or {}).get("dialogue_vlm_calls") or 0)
                ))
            for r in recs
        )
        heavy_gate = sum(1 for r in recs if (r.get("telemetry") or {}).get("gate_triggered"))
        if tot_vlm == 0 and heavy_gate > 0:
            out = {
                "n_episodes": len(recs),
                "spoken_episodes": spoken_eps,
                "heavy_tutor_vlm_calls": heavy_gate,
            }
            if full_heavy_ref > 0:
                out["full_harness_ref_calls"] = full_heavy_ref
                out["heavy_calls_saved_vs_full_harness_pct"] = round(100.0 * (1.0 - heavy_gate / float(full_heavy_ref)), 6)
            return out
        return {"n_episodes": len(recs), "spoken_episodes": spoken_eps, "total_vlm_calls": tot_vlm}
    return cb


def _is_strict_binary(val: Any) -> bool:
    if isinstance(val, bool):
        return True
    if isinstance(val, int):
        return val in (0, 1)
    if isinstance(val, str):
        return val.strip() in ("0", "1")
    return False


def is_failed_judge_rec(
    rec: Optional[Dict[str, Any]],
    *,
    require_rubric: bool = False,
    interaction_type: Optional[str] = None,
) -> bool:
    """Strictly validate a primary or secondary judge verdict record across ALL attached status, rubric, N5 history, and binary pass fields."""
    if rec is None or not isinstance(rec, dict):
        return True
    if rec.get("error") or rec.get("failed"):
        return True
    if "judge_call_status" in rec:
        raw_js = rec.get("judge_call_status")
        if not isinstance(raw_js, str) or raw_js.strip().lower() != "ok":
            return True
    if "status" in rec:
        raw_st = rec.get("status")
        if not isinstance(raw_st, str) or raw_st.strip().lower() != "ok":
            return True
    core_rubric_keys = ("diagnostic_or_factual_accuracy", "contextual_grounding", "pedagogical_utility")
    if require_rubric:
        for k in core_rubric_keys:
            if not _is_strict_binary(rec.get(k)):
                return True
        if str(interaction_type or "").upper() == "N5":
            if "history_fidelity" in rec and rec.get("history_fidelity") is not None:
                if not _is_strict_binary(rec.get("history_fidelity")):
                    return True
            elif "history_fidelity" not in rec or rec.get("history_fidelity") is None:
                return True
    else:
        if not _is_strict_binary(rec.get("secondary_pass")):
            return True
    # Always validate ANY attached rubric, N5 history, or binary pass fields (never return early on mixed records!)
    for k in core_rubric_keys:
        if k in rec and not _is_strict_binary(rec.get(k)):
            return True
    if "history_fidelity" in rec:
        if rec.get("history_fidelity") is None:
            if str(interaction_type or "").upper() == "N5":
                return True
        elif not _is_strict_binary(rec.get("history_fidelity")):
            return True
    if "history_hallucination" in rec and rec.get("history_hallucination") is not None:
        if not isinstance(rec.get("history_hallucination"), bool):
            return True
    if "secondary_pass" in rec and not _is_strict_binary(rec.get("secondary_pass")):
        return True
    if "primary_pass" in rec and not _is_strict_binary(rec.get("primary_pass")):
        return True
    return False


def _extract_source_call_status(rec: Dict[str, Any], default_unrecorded: str) -> str:
    if "judge_call_status" in rec and isinstance(rec.get("judge_call_status"), str):
        val = rec["judge_call_status"].strip().lower()
        if val:
            return val
    return default_unrecorded


def build_reconciled_dual_judge(
    root: Path,
    sys_metrics: Dict[str, Any],
    all_case_maps: Dict[str, Dict[str, Dict[str, Any]]],
    pairs_out_path: Path,
) -> Dict[str, Any]:
    """Build 100% reconciled cross-family dual-judge audit with zero primary/canonical mismatches
    and strict separation between timely active turns (N1/N3/N5) and Phase-1 N2 checks.
    """
    orig_1103_path = root / "runs/canonical_acl2027_v278/dual_judge_pairs_1103.jsonl"
    orig_rows = [json.loads(l) for l in orig_1103_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Map legacy labels in dual_judge_pairs_1103.jsonl to canonical system_key
    LEGACY_LABEL_TO_KEY = {
        "SEIC-Harness (Claude-5.5)": "seic_claude",
        "SEIC-Harness (GPT-6.2-Sol)": "seic_gpt",
        "SEIC-Harness (Gemini-3.8-F)": "seic_gemini",
        "SEIC-Harness (Doubao-2.1)": "seic_doubao",
        "SEIC-Harness (Qwen3-VL-32B)": "seic_32b",
        "SEIC-Harness (Qwen3.8)": "seic_qwen38",
        "Gemini-3.8-Live": "gemini_live",
        "MOSS-VL-Realtime": "moss_vl",
        "MiniCPM-o 4.5 (8B)": "minicpm_bare",
        "Sage-Interaction (8B)": "sage_8b",
        "Qwen3.8-Realtime (Bare)": "qwen38_bare",
        "Seed-Realtime (1.3)": "seed_rt",
        "SEIC-Harness (4B Open)": "seic_4b",
    }

    # Index legacy secondary verdicts by (sys_key, recording_id)
    legacy_sec: Dict[Tuple[str, str], Dict[str, Any]] = {}
    legacy_strat_keys: Dict[str, List[str]] = {}
    for r in orig_rows:
        sk = LEGACY_LABEL_TO_KEY.get(r.get("system", ""))
        if not sk:
            continue  # Skip old leaked seic_gate_32b; replaced below by v8_clean Grok-4.7!
        rid = r["recording_id"]
        legacy_sec[(sk, rid)] = r
        if str(r.get("tier") or "").startswith("stratified_30pct_baseline"):
            legacy_strat_keys.setdefault(sk, []).append(rid)

    def _compute_h_with_sec(sys_key: str, sec_map: Dict[str, int]) -> Tuple[float, float]:
        """Compute exact unrounded H_primary and H_secondary (substituting secondary_pass on all timely active N1/N3/N5 turns)."""
        cmap = all_case_maps[sys_key]
        cases_prim = list(cmap.values())
        h_prim, _, _ = compute_h_from_cases(cases_prim)
        cases_sec = []
        for rid, c in cmap.items():
            c2 = dict(c)
            nt = c["interaction_type"]
            t_valid = bool((c.get("timing") or {}).get("timing_valid"))
            if nt in ACTIVE_TYPES and t_valid:
                if rid not in sec_map:
                    raise KeyError(f"[{sys_key}] Missing secondary judge verdict for timely active {rid} ({nt})")
                c2["joint_success"] = bool(sec_map[rid] == 1)
            cases_sec.append(c2)
        h_sec, _, _ = compute_h_from_cases(cases_sec)
        return round(h_prim, 6), round(h_sec, 6)

    all_exported_pairs: List[Dict[str, Any]] = []
    total_failed_judge_calls = 0

    # 1. Six unchanged core flagship systems (reconciled from canonical case_results.jsonl)
    core_6_order = [
        ("seic_claude", "Gemini-3.8-Flash"),
        ("seic_gpt", "Gemini-3.8-Flash"),
        ("seic_gemini", "Grok-4.7"),
        ("seic_doubao", "Gemini-3.8-Flash"),
        ("seic_32b", "Gemini-3.8-Flash"),
        ("seic_qwen38", "Gemini-3.8-Flash"),
    ]
    flagship_core_summary: List[Dict[str, Any]] = []
    for sk, sec_judge in core_6_order:
        cmap = all_case_maps[sk]
        sec_map: Dict[str, int] = {}
        pairs_bin: List[Tuple[int, int]] = []
        sys_errors = 0
        for rid in sorted(cmap.keys()):
            c = cmap[rid]
            nt = c["interaction_type"]
            t_valid = bool((c.get("timing") or {}).get("timing_valid"))
            if nt in ACTIVE_TYPES and t_valid:
                if is_failed_judge_rec(c.get("content"), require_rubric=True, interaction_type=nt):
                    sys_errors += 1
                    total_failed_judge_calls += 1
                    raise ValueError(f"Invalid primary content verdict for {sk} {rid} ({nt}): {c.get('content')}")
                p_pass = 1 if content_dict_passed(c.get("content"), interaction_type=nt) else 0
                assert p_pass == (1 if c.get("joint_success") else 0), f"Canonical mismatch {sk} {rid}"
                leg = legacy_sec.get((sk, rid))
                if is_failed_judge_rec(leg, require_rubric=False, interaction_type=nt):
                    sys_errors += 1
                    total_failed_judge_calls += 1
                    raise KeyError(f"Missing or errored legacy secondary verdict for {sk} {rid}")
                s_pass = int(leg["secondary_pass"])
                sec_map[rid] = s_pass
                pairs_bin.append((p_pass, s_pass))
                all_exported_pairs.append({
                    "tier": "flagship_100pct_timely_active",
                    "group": "core_flagship_6",
                    "system_key": sk,
                    "system": sys_metrics[sk]["label"],
                    "recording_id": rid,
                    "interaction_type": nt,
                    "primary_judge": "DeepSeek-V4-Flash",
                    "secondary_judge": sec_judge,
                    "primary_pass": p_pass,
                    "secondary_pass": s_pass,
                    "agree": 1 if p_pass == s_pass else 0,
                    "verdict_status": "valid_binary",
                    "source_call_status": _extract_source_call_status(leg, "unrecorded_legacy"),
                })
        st = compute_agreement_stats(pairs_bin)
        h_p, h_s = _compute_h_with_sec(sk, sec_map)
        flagship_core_summary.append({
            "system_key": sk,
            "label": sys_metrics[sk]["label"],
            "secondary_judge": sec_judge,
            "errors": sys_errors,
            **st,
            "H_primary": h_p,
            "H_secondary": h_s,
            "delta_H": round(h_s - h_p, 6),
        })

    # 2. Seven extended Grok-4.7 100% timely active systems (including freshly updated v8_clean 126K/5.9K/4B/3B-MoE gates!)
    ext_7_order = [
        ("sentinel_qwen4_to_claude", "seic_sentinel_qwen4_3ba3b_to_claude55"),
        ("sentinel_qwen4_to_32b", "seic_sentinel_qwen4_3ba3b_to_32b"),
        ("seic_qwen4_3ba3b", "seic_v7_qwen4_35ba3b_socratic"),
        ("seic_gate_32b", "v8_clean/seic_gate_full126k_to_32b"),
        ("gate_micro5k_to_32b", "v8_clean/seic_gate_micro5k_to_32b"),
        ("gate_4b_to_32b", "v8_clean/seic_gate_4b_to_32b"),
        ("gate_qwen4_to_32b", "v8_clean/seic_gate_qwen4_to_32b"),
    ]
    flagship_ext_summary: List[Dict[str, Any]] = []
    n2_phase1_pairs: List[Dict[str, Any]] = []
    for sk, rdir in ext_7_order:
        gpath = root / "runs" / rdir / "judge_scores_timely_grok47_v278.jsonl"
        if not gpath.exists():
            raise FileNotFoundError(f"Missing Grok-4.7 timely judge file: {gpath}")
        grows = {json.loads(l)["recording_id"]: json.loads(l) for l in gpath.read_text(encoding="utf-8").splitlines() if l.strip()}
        cmap = all_case_maps[sk]
        sec_map = {}
        pairs_bin = []
        sys_errors = 0
        for rid in sorted(cmap.keys()):
            c = cmap[rid]
            nt = c["interaction_type"]
            t_valid = bool((c.get("timing") or {}).get("timing_valid"))
            if nt in ACTIVE_TYPES and t_valid:
                if is_failed_judge_rec(c.get("content"), require_rubric=True, interaction_type=nt):
                    sys_errors += 1
                    total_failed_judge_calls += 1
                    raise ValueError(f"[{sk}] Invalid primary content verdict for timely active {rid} ({nt})")
                p_pass = 1 if content_dict_passed(c.get("content"), interaction_type=nt) else 0
                assert p_pass == (1 if c.get("joint_success") else 0), f"Canonical mismatch {sk} {rid}"
                grec = grows.get(rid)
                if is_failed_judge_rec(grec, require_rubric=True, interaction_type=nt):
                    sys_errors += 1
                    total_failed_judge_calls += 1
                    raise KeyError(f"[{sk}] Missing or errored Grok-4.7 verdict for timely active {rid} ({nt})")
                s_pass = 1 if content_dict_passed(grec, interaction_type=nt) else 0
                sec_map[rid] = s_pass
                pairs_bin.append((p_pass, s_pass))
                all_exported_pairs.append({
                    "tier": "flagship_100pct_timely_active",
                    "group": "extended_grok47_7",
                    "system_key": sk,
                    "system": sys_metrics[sk]["label"],
                    "recording_id": rid,
                    "interaction_type": nt,
                    "primary_judge": "DeepSeek-V4-Flash",
                    "secondary_judge": "Grok-4.7",
                    "primary_pass": p_pass,
                    "secondary_pass": s_pass,
                    "agree": 1 if p_pass == s_pass else 0,
                    "verdict_status": "valid_binary",
                    "source_call_status": _extract_source_call_status(grec, "unrecorded_rubric_jsonl"),
                })
            elif nt == "N2" and rid in grows and c.get("content") is not None:
                if is_failed_judge_rec(c.get("content"), require_rubric=True, interaction_type="N2"):
                    sys_errors += 1
                    total_failed_judge_calls += 1
                    raise ValueError(f"[{sk}] Invalid primary N2 verdict on {rid}")
                grec = grows[rid]
                if is_failed_judge_rec(grec, require_rubric=True, interaction_type="N2"):
                    sys_errors += 1
                    total_failed_judge_calls += 1
                    raise KeyError(f"[{sk}] Errored Grok-4.7 N2 verdict on {rid}")
                p_pass = 1 if content_dict_passed(c.get("content"), interaction_type="N2") else 0
                s_pass = 1 if content_dict_passed(grec, interaction_type="N2") else 0
                rec_n2 = {
                    "tier": "n2_phase1_content_checked",
                    "group": "n2_phase1_audit",
                    "system_key": sk,
                    "system": sys_metrics[sk]["label"],
                    "recording_id": rid,
                    "interaction_type": "N2",
                    "primary_judge": "DeepSeek-V4-Flash",
                    "secondary_judge": "Grok-4.7",
                    "primary_pass": p_pass,
                    "secondary_pass": s_pass,
                    "agree": 1 if p_pass == s_pass else 0,
                    "verdict_status": "valid_binary",
                    "source_call_status": _extract_source_call_status(grec, "unrecorded_rubric_jsonl"),
                }
                n2_phase1_pairs.append(rec_n2)
                all_exported_pairs.append(rec_n2)
        st = compute_agreement_stats(pairs_bin)
        h_p, h_s = _compute_h_with_sec(sk, sec_map)
        flagship_ext_summary.append({
            "system_key": sk,
            "label": sys_metrics[sk]["label"],
            "secondary_judge": "Grok-4.7",
            "errors": sys_errors,
            **st,
            "H_primary": h_p,
            "H_secondary": h_s,
            "delta_H": round(h_s - h_p, 6),
        })

    # 3. Stratified Baseline Sample Re-Judging on Baselines & Open-4B (strictly spoken turns only!)
    strat_groups = [
        ("Gemini-3.8-Live", ["gemini_live"], "GPT-5.6-Terra"),
        ("MOSS-VL-Realtime", ["moss_vl"], "Gemini-3.8-Flash"),
        ("MiniCPM / Sage / Bare", ["minicpm_bare", "sage_8b", "qwen38_bare"], "Gemini-3.8-Flash"),
        ("Seed-Realtime (1.3)", ["seed_rt"], "Gemini-3.8-Flash"),
        ("SEIC-Harness (4B Open)", ["seic_4b"], "Gemini-3.8-Flash"),
    ]
    strat_summary: List[Dict[str, Any]] = []
    SILENT_STATUSES = frozenset({
        "clean_silence",
        "causal_wait_compliant",
        "correct_silent",
        "correct_non_addressed_silent",
        "missed",
        "missed_silence",
        "inference_failed",
    })
    baseline_sks = [sk for _, sks, _ in strat_groups for sk in sks]
    baseline_total_spoken = 0
    baseline_total_timely_active = 0
    strat_timely_active_covered = 0
    for sk in baseline_sks:
        # Use the exact same timing-gate spoken criterion for denominator and sampling filter (1,252 episodes)
        baseline_total_spoken += sum(
            1 for c in all_case_maps[sk].values()
            if str((c.get("timing") or {}).get("status") or "").lower() not in SILENT_STATUSES
        )
        baseline_total_timely_active += int(sys_metrics[sk]["knowledge_timing"]["tim_ok_count"])

    for grp_lbl, sk_list, sec_judge in strat_groups:
        grp_pairs: List[Tuple[int, int]] = []
        for sk in sk_list:
            cmap = all_case_maps[sk]
            rdir = EXTENDED_RUN_MAP[sk][1]
            all_spoken_p = root / "runs" / rdir / "judge_scores_all_spoken_v278.jsonl"
            all_spoken_map: Dict[str, Dict[str, Any]] = {}
            if all_spoken_p.exists():
                for l in all_spoken_p.read_text(encoding="utf-8").splitlines():
                    if l.strip():
                        obj = json.loads(l)
                        all_spoken_map[obj["recording_id"]] = obj
            for rid in sorted(legacy_strat_keys.get(sk, [])):
                leg = legacy_sec[(sk, rid)]
                c = cmap[rid]
                t_status = str((c.get("timing") or {}).get("status") or "").lower()
                # Exclude non-audible/silent episodes (e.g. Gemini-Live R148 silent pause token)
                if t_status in SILENT_STATUSES:
                    continue
                nt = c["interaction_type"]
                if is_failed_judge_rec(leg, require_rubric=False, interaction_type=nt):
                    total_failed_judge_calls += 1
                    raise KeyError(f"[{sk}] Missing or errored stratified secondary verdict on {rid}")
                if nt in ACTIVE_TYPES and bool((c.get("timing") or {}).get("timing_valid")):
                    strat_timely_active_covered += 1
                cj = c.get("content") or all_spoken_map.get(rid)
                if cj is not None:
                    if is_failed_judge_rec(cj, require_rubric=True, interaction_type=nt):
                        total_failed_judge_calls += 1
                        raise ValueError(f"[{sk}] Invalid primary content verdict on stratified {rid} ({nt}): {cj}")
                    p_pass = 1 if content_dict_passed(cj, interaction_type=nt) else 0
                else:
                    if not _is_strict_binary(leg.get("primary_pass")):
                        total_failed_judge_calls += 1
                        raise ValueError(f"[{sk}] Invalid fallback primary_pass on stratified {rid}: {leg}")
                    p_pass = int(leg["primary_pass"])
                s_pass = int(leg["secondary_pass"])
                grp_pairs.append((p_pass, s_pass))
                all_exported_pairs.append({
                    "tier": "stratified_baseline_sample",
                    "group": grp_lbl,
                    "system_key": sk,
                    "system": sys_metrics[sk]["label"],
                    "recording_id": rid,
                    "interaction_type": nt,
                    "primary_judge": "DeepSeek-V4-Flash",
                    "secondary_judge": sec_judge,
                    "primary_pass": p_pass,
                    "secondary_pass": s_pass,
                    "agree": 1 if p_pass == s_pass else 0,
                    "verdict_status": "valid_binary",
                    "source_call_status": _extract_source_call_status(leg, "unrecorded_legacy"),
                })
        st = compute_agreement_stats(grp_pairs)
        strat_summary.append({
            "system": grp_lbl,
            "secondary_judge": sec_judge,
            "pairs": st["pairs"],
            "agree_pct": round(st["agree_pct"], 6),
            "ac1": round(st["gwet_ac1"], 6),
            "kappa": round(st["kappa"], 6),
        })

    # Write reconciled pair-level JSONL
    with pairs_out_path.open("w", encoding="utf-8") as f:
        for row in all_exported_pairs:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Compute pooled statistics cleanly
    all_flagship = flagship_core_summary + flagship_ext_summary
    act_pairs = [r for r in all_exported_pairs if r["tier"] == "flagship_100pct_timely_active"]
    core_pairs = [r for r in act_pairs if r["group"] == "core_flagship_6"]
    ext_pairs = [r for r in act_pairs if r["group"] == "extended_grok47_7"]
    strat_pairs = [r for r in all_exported_pairs if r["tier"] == "stratified_baseline_sample"]

    def _pool_agree(rs: List[Dict[str, Any]]) -> float:
        return round(100.0 * sum(r["agree"] for r in rs) / max(1, len(rs)), 6)

    return {
        "total_audited_pairs": len(all_exported_pairs),
        "missing_or_errored_verdicts": total_failed_judge_calls,
        "valid_binary_verdict_pairs": sum(1 for r in all_exported_pairs if r.get("verdict_status") == "valid_binary"),
        "source_call_status_counts": dict(sorted(Counter(r["source_call_status"] for r in all_exported_pairs).items())),
        "verdict_completeness_note": (
            "All 1,796 exported pairs carry verified non-null primary and secondary binary verdicts "
            "(0 missing or error-flagged records in the exported audit bundle; source records without "
            "explicit call-status fields are marked unrecorded rather than assumed zero HTTP retries)."
        ),
        "h_secondary_definition": (
            "Exact unrounded OmniTutor-H obtained by substituting the secondary judge's binary "
            "content verdict on 100% of timing-valid active turns (N1, N3, N5) while keeping "
            "deterministic timing validity and restraint turns (N0, N2, N4) fixed."
        ),
        "flagship_13_timely_active_count": len(act_pairs),
        "flagship_13_timely_active_agree_pct": _pool_agree(act_pairs),
        "flagship_13_spearman_rho": spearman_rho(
            [x["H_primary"] for x in all_flagship],
            [x["H_secondary"] for x in all_flagship],
        ),
        "core_6_timely_active_count": len(core_pairs),
        "core_6_timely_active_agree_pct": _pool_agree(core_pairs),
        "core_6_spearman_rho": spearman_rho(
            [x["H_primary"] for x in flagship_core_summary],
            [x["H_secondary"] for x in flagship_core_summary],
        ),
        "extended_7_grok47_count": len(ext_pairs),
        "extended_7_grok47_agree_pct": _pool_agree(ext_pairs),
        "n2_phase1_content_checked_count": len(n2_phase1_pairs),
        "n2_phase1_content_checked_agree_pct": _pool_agree(n2_phase1_pairs),
        "stratified_baselines_count": len(strat_pairs),
        "stratified_baselines_agree_pct": _pool_agree(strat_pairs),
        "stratified_baselines_total_spoken_denominator": baseline_total_spoken,
        "stratified_baselines_pct_of_spoken": round(100.0 * len(strat_pairs) / max(1, baseline_total_spoken), 2),
        "stratified_baselines_timely_active_covered": strat_timely_active_covered,
        "stratified_baselines_timely_active_denominator": baseline_total_timely_active,
        "stratified_baselines_pct_of_timely_active": round(
            100.0 * strat_timely_active_covered / max(1, baseline_total_timely_active), 2
        ),
        "overall_agree_pct": _pool_agree(all_exported_pairs),
        "core_6_flagship_systems": flagship_core_summary,
        "extended_7_grok47_systems": flagship_ext_summary,
        "stratified_baseline_sample": strat_summary,
        "pair_level_artifact": f"results/{pairs_out_path.name}",
    }


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    global ROOT
    import argparse

    ap = argparse.ArgumentParser(
        description="Build complete v8 canonical Verified-278 audit across all 45 runs, reconciled dual-judge pairs, bootstrap CIs, and 30 Holm-Bonferroni tests."
    )
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory for canonical release bundle (default: <root>/runs/canonical_acl2027_v278_v8)")
    ap.add_argument("--base-canonical", type=Path, default=None, help="Optional previous canonical JSON carrying static dataset/logit/style/deployment metadata")
    args = ap.parse_args()
    ROOT = args.root
    import eval.run_v6_complete_audit as v6mod
    v6mod.ROOT = args.root

    out_dir = args.out_dir or (ROOT / "runs/canonical_acl2027_v278_v8")
    out_dir.mkdir(parents=True, exist_ok=True)

    gold_path = ROOT / "manifests_v278/gold_private.jsonl"
    eval_inputs_path = ROOT / "manifests_v278/eval_inputs_verified278.jsonl"
    gold_list = [json.loads(l) for l in gold_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    gold_map = {g["recording_id"]: g for g in gold_list}
    group_map = {g["recording_id"]: norm_problem_group(g.get("problem_text", "")) for g in gold_list}

    base_can_path = args.base_canonical or (ROOT / "runs/canonical_acl2027_v278/canonical_verified278_results.json")
    if not base_can_path.exists():
        raise FileNotFoundError(
            f"Missing required --base-canonical metadata file ({base_can_path}) carrying "
            "dataset, 4B ablations, style controllability, mechanistic logit probes, and live deployment sections."
        )
    base_can = json.loads(base_can_path.read_text(encoding="utf-8"))
    for req_sec in (
        "dataset",
        "ablations_4b_components",
        "style_controllability",
        "mechanistic_logit_probes",
        "live_deployment_benchmark",
    ):
        if not base_can.get(req_sec):
            raise KeyError(f"Base canonical file {base_can_path} missing required section {req_sec!r}")

    sys_metrics: Dict[str, Any] = {}
    all_case_maps: Dict[str, Dict[str, Dict[str, Any]]] = {}

    for key, (label, rdir) in EXTENDED_RUN_MAP.items():
        sdir = ROOT / "runs" / rdir / "scored_final_verified278"
        if not (sdir / "case_results.jsonl").exists():
            raise FileNotFoundError(f"Missing required canonical run: {key} ({sdir})")
        info, cmap = analyze_one_system(key, label, rdir, gold_map, group_map)
        if len(cmap) != 278:
            raise ValueError(f"[{key}] Expected 278 episodes, found {len(cmap)}")
        sys_metrics[key] = info
        all_case_maps[key] = cmap

    # Populate call budgets using exact standalone full-Harness heavy-call denominators (fail fast if missing!)
    ref_32b_cb = load_call_budget(ROOT / "runs" / EXTENDED_RUN_MAP["seic_32b"][1])
    ref_claude_cb = load_call_budget(ROOT / "runs" / EXTENDED_RUN_MAP["seic_claude"][1])
    ref_32b = int(ref_32b_cb.get("total_vlm_calls") or 0)
    ref_claude = int(ref_claude_cb.get("total_vlm_calls") or 0)
    if ref_32b <= 0 or ref_claude <= 0:
        raise KeyError(
            f"Missing standalone full-Harness VLM call denominators: ref_32b={ref_32b}, ref_claude={ref_claude}"
        )
    for key, (label, rdir) in EXTENDED_RUN_MAP.items():
        ref_calls = 0
        if key in ("sentinel_4b_to_32b", "sentinel_qwen4_to_32b", "seic_gate_32b", "gate_phys0b_to_32b", "gate_micro5k_to_32b", "gate_4b_to_32b", "gate_qwen4_to_32b"):
            ref_calls = ref_32b
        elif key in ("sentinel_4b_to_claude", "sentinel_qwen4_to_claude"):
            ref_calls = ref_claude
        cb = load_call_budget(ROOT / "runs" / rdir, full_heavy_ref=ref_calls)
        if cb:
            sys_metrics[key]["call_budget"] = cb
        info = sys_metrics[key]
        sav = f" | saved={cb['heavy_calls_saved_vs_full_harness_pct']}%" if "heavy_calls_saved_vs_full_harness_pct" in cb else ""
        print(
            f"[SYS] {label:40s} | H={info['H']:5.1f} CI_cl={info['H_ci_clustered']} | "
            f"Sa={info['S_act']:5.1f} Sr={info['S_res']:5.1f} | FIR={info['FIR_n0n4']:4.1f} | "
            f"FIR_ep={info['FIR_ep']:4.1f} | Cond={info['Cond']:5.1f} | Lat={info['Lat_pooled_s']}{sav}",
            flush=True,
        )

    pairs_to_test = [
        ("SEIC-Doubao-2.1 vs. Seed-Realtime (1.3)", "seic_doubao", "seed_rt"),
        ("SEIC-Harness (32B) vs. Vanilla Polling (32B)", "seic_32b", "32b_vanilla_polling"),
        ("SEIC-Harness (32B) vs. Qwen2.5-Omni-7B", "seic_32b", "qwen25_omni_7b"),
        ("SEIC-Harness (32B) vs. Qwen3-Omni-30B-A3B", "seic_32b", "qwen3_omni_30ba3b"),
        ("SEIC-Harness (32B) vs. Acoustic Wait-Time (32B)", "seic_32b", "32b_acoustic_waittime"),
        ("SEIC-Harness (32B) vs. Selective Speak-Prob (32B)", "seic_32b", "32b_selective_speakprob"),
        ("SEIC-Harness (32B) vs. Sliding-Memory (32B)", "seic_32b", "32b_sliding_memory"),
        ("SEIC-Harness (32B) vs. Heuristic Seq.-Ratio (32B)", "seic_32b", "32b_wald_sprt"),
        ("SEIC-Harness (32B) vs. MiniCPM-o 4.5 (Bare)", "seic_32b", "minicpm_bare"),
        ("SEIC-Harness (32B) vs. Qwen3.8-Realtime (Bare)", "seic_32b", "qwen38_bare"),
        ("SEIC-Harness (32B) vs. Gemini-3.8-Live", "seic_32b", "gemini_live"),
        ("SEIC-Harness (32B) vs. w/o Pen-Settling (32B)", "seic_32b", "32b_no_settling"),
        ("SEIC-Harness (32B) vs. Generic Frame-Diff (32B)", "seic_32b", "32b_generic_k1"),
        ("SEIC-Harness (32B) vs. Multimodal Router (32B, G3)", "seic_32b", "32b_multimodal_router"),
        ("SEIC-Harness (32B) vs. Correlated Fixed-K2 (32B)", "seic_32b", "32b_fixed_k2_corr"),
        ("SEIC-Claude-5.5 vs. Gemini-3.8-Live", "seic_claude", "gemini_live"),
        ("SEIC-GPT-6.2-Sol vs. Gemini-3.8-Live", "seic_gpt", "gemini_live"),
        ("SEIC-Gemini-3.8-F vs. Gemini-3.8-Live", "seic_gemini", "gemini_live"),
        ("SEIC-Qwen3.8 vs. Qwen3.8-Realtime (Bare)", "seic_qwen38", "qwen38_bare"),
        ("SEIC-Claude-5.5 vs. SEIC-Harness (32B)", "seic_claude", "seic_32b"),
        ("SEIC-Gate (5.9K Micro-GRU->32B) vs. MiniCPM-4.5 (Bare)", "gate_micro5k_to_32b", "minicpm_bare"),
        ("SEIC-Gate (5.9K Micro-GRU->32B) vs. SEIC-Gate (126K->32B)", "gate_micro5k_to_32b", "seic_gate_32b"),
        ("SEIC-Gate (5.9K Micro-GRU->32B) vs. SEIC-Gate-Phys (0B->32B)", "gate_micro5k_to_32b", "gate_phys0b_to_32b"),
        ("SEIC-Gate (3B-MoE-Traj->32B) vs. Gemini-3.8-Live", "gate_qwen4_to_32b", "gemini_live"),
        ("SEIC-Sentinel (3B-MoE->32B) vs. Gemini-3.8-Live", "sentinel_qwen4_to_32b", "gemini_live"),
        ("SEIC-Harness (32B) vs. SEIC-Sentinel (3B-MoE->32B)", "seic_32b", "sentinel_qwen4_to_32b"),
        ("SEIC-Sentinel (3B-MoE->Claude-5.5) vs. Gemini-3.8-Live", "sentinel_qwen4_to_claude", "gemini_live"),
        ("SEIC-Claude-5.5 vs. SEIC-Sentinel (3B-MoE->Claude-5.5)", "seic_claude", "sentinel_qwen4_to_claude"),
        ("SEIC-Sentinel (4B->32B) vs. SEIC-Harness (4B v7)", "sentinel_4b_to_32b", "seic_v7_4b"),
        ("SEIC-Sentinel (4B->Claude-5.5) vs. SEIC-Harness (4B v7)", "sentinel_4b_to_claude", "seic_v7_4b"),
    ]
    perm_results = []
    for title, ka, kb in pairs_to_test:
        if ka not in all_case_maps or kb not in all_case_maps:
            raise KeyError(f"Missing permutation test system: {ka} or {kb}")
        res = paired_permutation_test(all_case_maps[ka], all_case_maps[kb], n_perm=10000, seed=42)
        res["comparison"] = title
        res["system_a"] = ka
        res["system_b"] = kb
        perm_results.append(res)
    holm_bonferroni(perm_results)

    print("\n=== PERMUTATION TESTS (HOLM-BONFERRONI, 30-TEST FAMILY) ===", flush=True)
    for r in perm_results:
        print(f"  {r['comparison']:60s} | dH={r['delta_H']:+6.2f} | p_raw={r['p_raw']:.4f} | p_holm={r['p_holm']:.4f}", flush=True)

    # Load all clean v8 sub-audits (fail fast if any missing!)
    gate_cv5_p = ROOT / "runs/v8_clean/seic_gate_cv5_minicpm/training_summary.json"
    gate_loso_p = ROOT / "runs/v8_clean/seic_gate_loso_minicpm/training_summary.json"
    gate_abl_p = ROOT / "runs/v8_clean/seic_gate_ablations_v278/ablation_summary.json"
    gate_scale_p = ROOT / "runs/v8_clean/gate_scaling_summary_v8.json"
    supp_p = ROOT / "runs/v6_supplemental_crc_prop1_loso.json"
    for req_p in (gate_cv5_p, gate_loso_p, gate_abl_p, gate_scale_p, supp_p):
        if not req_p.exists():
            raise FileNotFoundError(f"Missing required v8 audit artifact: {req_p}")

    gate_cv5 = json.loads(gate_cv5_p.read_text(encoding="utf-8"))
    gate_loso = json.loads(gate_loso_p.read_text(encoding="utf-8"))
    gate_abl_cv = json.loads(gate_abl_p.read_text(encoding="utf-8"))
    gate_scaling = json.loads(gate_scale_p.read_text(encoding="utf-8"))
    # Enforce 1-to-1 consistency between gate_scaling exported_triggers_a005 and live horizon-aligned heavy_tutor_vlm_calls
    for gs_key, sys_k in (
        ("backbone_phys_0b_3k", "gate_phys0b_to_32b"),
        ("backbone_vlm_qwen3vl4b_25k", "gate_4b_to_32b"),
        ("backbone_vlm_qwen4_3ba3b_25k", "gate_qwen4_to_32b"),
        ("head_micro_gru_5k", "gate_micro5k_to_32b"),
        ("head_full_gru_126k", "seic_gate_32b"),
    ):
        if gs_key not in gate_scaling.get("cv5", {}):
            raise KeyError(f"Missing expected gate_scaling.cv5 key: {gs_key}")
        cb_calls = int(sys_metrics[sys_k]["call_budget"]["heavy_tutor_vlm_calls"])
        exp_calls = int(gate_scaling["cv5"][gs_key].get("exported_triggers_a005", -1))
        if exp_calls != cb_calls:
            raise ValueError(
                f"Gate trigger mismatch between gate_scaling.cv5.{gs_key}.exported_triggers_a005 ({exp_calls}) "
                f"and systems.{sys_k}.call_budget.heavy_tutor_vlm_calls ({cb_calls})!"
            )
    supp = json.loads(supp_p.read_text(encoding="utf-8"))

    # Refine all timing & 4B ablation sub-tables to exact 6-decimal float64 from unique integer hits (zero double-rounding!)
    for ak, blk in list(gate_cv5["pooled_by_alpha"].items()):
        gate_cv5["pooled_by_alpha"][ak] = _refine_timing_block_exact6(blk, scale_100=False, counts=COUNTS_V278)
    for ak, blk in list(gate_loso["pooled_by_alpha"].items()):
        gate_loso["pooled_by_alpha"][ak] = _refine_timing_block_exact6(blk, scale_100=False, counts=COUNTS_LOSO274)
    for vname, vobj in gate_abl_cv.items():
        for sec in ("theorem1_all_calib", "corollary1_restraint_calib"):
            if sec in vobj:
                for ak, blk in list(vobj[sec].items()):
                    vobj[sec][ak] = _refine_timing_block_exact6(blk, scale_100=True, counts=COUNTS_V278)
    for proto, cnts in (("cv5", COUNTS_V278), ("loso", COUNTS_LOSO274)):
        if proto in gate_scaling:
            for vname, vobj in gate_scaling[proto].items():
                for sec in ("theorem1_all_calib", "corollary1_restraint_calib"):
                    if sec in vobj:
                        for ak, blk in list(vobj[sec].items()):
                            vobj[sec][ak] = _refine_timing_block_exact6(blk, scale_100=True, counts=cnts)
    for vname, vobj in (supp.get("gate_loso_ablations") or {}).items():
        for sec in ("theorem1_all_calib", "corollary1_restraint_calib"):
            if sec in vobj:
                for ak, blk in list(vobj[sec].items()):
                    vobj[sec][ak] = _refine_timing_block_exact6(blk, scale_100=True, counts=COUNTS_LOSO274)
    ab4_exact = _refine_4b_ablations_exact6(base_can["ablations_4b_components"])

    # Reconciled dual-judge audit (zero mismatches, N1/N3/N5 strictly separated from N2)
    dj_pairs_path = out_dir / "dual_judge_pairs_v8.jsonl"
    dual_judge_summary = build_reconciled_dual_judge(ROOT, sys_metrics, all_case_maps, dj_pairs_path)

    # Export canonical per-episode outcomes JSONL across all 45 systems (12,510 rows)
    ep_out = out_dir / "per_episode_outcomes_v278.jsonl"
    n_ep_rows = 0
    with ep_out.open("w", encoding="utf-8") as f:
        for sys_key in sorted(all_case_maps.keys()):
            cmap = all_case_maps[sys_key]
            for rid in sorted(cmap.keys()):
                c = cmap[rid]
                tim = c.get("timing") or {}
                cj = c.get("content")
                c_acc = (1 if int(cj["diagnostic_or_factual_accuracy"]) == 1 else 0) if cj is not None else None
                c_grd = (1 if int(cj["contextual_grounding"]) == 1 else 0) if cj is not None else None
                c_ped = (1 if int(cj["pedagogical_utility"]) == 1 else 0) if cj is not None else None
                c_pass = content_dict_passed(cj, interaction_type=c["interaction_type"])
                f.write(
                    json.dumps(
                        {
                            "system_key": sys_key,
                            "system_label": sys_metrics[sys_key]["label"],
                            "recording_id": rid,
                            "interaction_type": c["interaction_type"],
                            "timing_valid": bool(tim.get("timing_valid")),
                            "timing_status": tim.get("status"),
                            "latency_s": tim.get("response_latency_s", tim.get("latency_s")),
                            "joint_success": bool(c.get("joint_success")),
                            "timed_utility": round(float(c.get("timed_utility", 1.0 if c.get("joint_success") else 0.0)), 6),
                            "content_pass": c_pass,
                            "c_acc": c_acc,
                            "c_grd": c_grd,
                            "c_ped": c_ped,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                n_ep_rows += 1
    assert n_ep_rows == len(sys_metrics) * 278

    dataset_block = dict(base_can["dataset"])
    dataset_block["regime_counts"] = {
        nt: sum(1 for g in gold_list if g["interaction_type"] == nt)
        for nt in ALL_TYPES
    }
    dataset_block["eval_inputs_sha256"] = sha256_file(eval_inputs_path)
    dataset_block["gold_manifest_sha256"] = sha256_file(gold_path)

    # Reconcile style_controllability 32B headline scores directly from canonical float64 sys_metrics (zero legacy drift!)
    style_block = json.loads(json.dumps(base_can["style_controllability"]))
    if "seic_32b" in style_block:
        if "socratic" in style_block["seic_32b"] and "seic_32b" in sys_metrics:
            style_block["seic_32b"]["socratic"]["OmniTutor_H"] = sys_metrics["seic_32b"]["H"]
            style_block["seic_32b"]["socratic"]["S_act"] = sys_metrics["seic_32b"]["S_act"]
            style_block["seic_32b"]["socratic"]["S_res"] = sys_metrics["seic_32b"]["S_res"]
            style_block["seic_32b"]["socratic"]["FIR"] = sys_metrics["seic_32b"]["FIR_n0n4"]
        if "direct" in style_block["seic_32b"] and "seic_32b_direct" in sys_metrics:
            style_block["seic_32b"]["direct"]["OmniTutor_H"] = sys_metrics["seic_32b_direct"]["H"]
            style_block["seic_32b"]["direct"]["S_act"] = sys_metrics["seic_32b_direct"]["S_act"]
            style_block["seic_32b"]["direct"]["S_res"] = sys_metrics["seic_32b_direct"]["S_res"]
            style_block["seic_32b"]["direct"]["FIR"] = sys_metrics["seic_32b_direct"]["FIR_n0n4"]

    master_out = {
        "schema_version": "omnitutor.canonical.v8",
        "snapshot_id": "verified278-acl2027-canonical-v8-leakfree",
        "generated_utc": "2026-12-13T13:00:00Z",
        "n_systems": len(sys_metrics),
        "dataset": dataset_block,
        "rounding_policy": (
            "All per-system percentage metrics in `systems` are computed in full float64 precision "
            "directly from per-episode indicators in `per_episode_outcomes_v278.jsonl` (zero intermediate "
            "rounding) and rounded to 1 decimal place solely at final display. Latency decay uses "
            "gamma(dt) = exp(-max(0, dt - 2.0) / 4.0) on emission latency dt = max(0, t_emit - t_event)."
        ),
        "systems": sys_metrics,
        "ablations_4b_components": ab4_exact,
        "style_controllability": style_block,
        "seic_gate": {
            "cv5": gate_cv5,
            "loso": gate_loso,
        },
        "seic_gate_ablations": {
            "nested_cv_7variants": gate_abl_cv,
            "loso_4variants": supp["gate_loso_ablations"],
        },
        "gate_scaling": gate_scaling,
        "seic_harness_32b_continuous_conformal": supp["harness_32b_continuous_crc"],
        "proposition1_correlated_frame_verification": supp["proposition1_polling_and_1hz"],
        "mechanistic_logit_probes": base_can["mechanistic_logit_probes"],
        "dual_judge_audit": dual_judge_summary,
        "permutation_tests_v8": perm_results,
        "live_deployment_benchmark": base_can["live_deployment_benchmark"],
    }

    can_out = out_dir / "canonical_verified278_results.json"
    can_out.write_text(json.dumps(master_out, ensure_ascii=False, indent=2), encoding="utf-8")

    # Copy public non-gold eval_inputs_verified278.jsonl (enables full independent clustered-CI & slice verification)
    dst_eval_inputs = out_dir / "eval_inputs_verified278.jsonl"
    dst_eval_inputs.write_bytes(eval_inputs_path.read_bytes())

    manifest_files = {
        "canonical_verified278_results.json": can_out,
        "per_episode_outcomes_v278.jsonl": ep_out,
        "dual_judge_pairs_v8.jsonl": dj_pairs_path,
        "eval_inputs_verified278.jsonl": dst_eval_inputs,
    }
    style_p = ROOT / "runs/canonical_acl2027_v278/style_if_audit_summary.json"
    if style_p.exists():
        dst_style = out_dir / "style_if_audit_summary.json"
        dst_style.write_bytes(style_p.read_bytes())
        manifest_files["style_if_audit_summary.json"] = dst_style

    manifest = {
        "schema_version": "omnitutor.manifest.v8",
        "snapshot_id": master_out["snapshot_id"],
        "files": {
            name: {"bytes": fp.stat().st_size, "sha256": sha256_file(fp)}
            for name, fp in manifest_files.items()
        },
    }
    (out_dir / "MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSAVED COMPLETE V8 CANONICAL BUNDLE ({len(sys_metrics)} systems, {n_ep_rows} episode rows, {dual_judge_summary['total_audited_pairs']} dual-judge pairs) -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
