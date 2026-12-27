"""Distribution-Free Conformal Risk Control (Theorem 1) for OmniTutor-SEIC.

Shared identically by BOTH SEIC-Harness (logprob/confidence scores) and SEIC-Gate
(frozen-backbone causal GRU scores).

Mathematical Contract (Angelopoulos et al., ICLR 2024):
  - For each episode X, let F(X) be its forbidden-speech interval:
      * N0, N4, and causal-wait N2 : full horizon [0, T]
      * N1 (persistent error)      : [0, error_stable_t_s)
      * N3, N5 (directed queries)  : [0, question_end)
  - Because F(X) strictly precedes every legal intervention window, the quiet causal
    score trajectory s_t^quiet(X) prior to a violation is invariant to threshold lambda.
  - Thus E(X) = sup_{t in F(X)} s_t^quiet(X) defines an EXACT, monotone non-increasing
    binary false-interruption loss l_int(X; lambda) = I[E(X) >= lambda], absorbing
    arbitrary within-episode temporal correlation across frames.
  - Calibrating on n exchangeable episodes gives finite-sample guarantee:
      P(false interruption on X_{n+1}) <= alpha
    with NO frame-independence assumption and NO calibration assumption on s_t!
"""
from __future__ import annotations


import math
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

RESTRAINT_TYPES = frozenset({"N0", "N2", "N4"})
ACTIVE_TYPES = frozenset({"N1", "N3", "N5"})


def get_forbidden_end_s(gold_spec: Dict[str, Any]) -> float:
    """Return the upper bound of forbidden-speech interval F(X) in seconds."""
    nt = str(gold_spec.get("interaction_type") or "").upper()
    dur = float(gold_spec.get("media_duration_s") or 0.0)
    tail = float(gold_spec.get("tail_grace_s", 5.0))
    horizon = dur + tail
    ts = gold_spec.get("timestamps_s") or {}

    if nt in RESTRAINT_TYPES:
        return horizon
    if nt == "N1":
        t_stab = ts.get("error_stable_t_s")
        t_fin = ts.get("error_step_finished")
        val = t_stab if t_stab is not None else t_fin
        return float(val) if val is not None else horizon
    if nt in ("N3", "N5"):
        t_qe = ts.get("question_end")
        return float(t_qe) if t_qe is not None else horizon
    return horizon


def compute_episode_forbidden_peak(
    step_scores: Sequence[Tuple[float, float]],
    gold_spec: Dict[str, Any],
    *,
    eps: float = 1e-6,
) -> float:
    """Compute E(X) = sup_{t in F(X)} s_t^quiet(X) from causal (t_s, score) pairs."""
    forbid_end = get_forbidden_end_s(gold_spec)
    nt = str(gold_spec.get("interaction_type") or "").upper()
    # On N0/N2/N4 forbidden interval is closed [0, D]; on N1/N3/N5 strictly before boundary.
    # Empty forbidden prefix or all-skipped ticks return -inf so lambda=0 never triggers on silence.
    peak = -math.inf
    for t_s, score in step_scores:
        t_val = float(t_s)
        in_forbidden = (t_val <= forbid_end + eps) if nt in RESTRAINT_TYPES else (t_val < forbid_end - eps)
        if in_forbidden:
            s_val = float(score)
            if math.isfinite(s_val) and s_val > peak:
                peak = s_val
    return float(min(1.0, max(0.0, peak))) if math.isfinite(peak) else -math.inf


def calibrate_conformal_threshold(
    calib_peaks: Sequence[float],
    alpha: float,
) -> float:
    """Compute exact Theorem 1 finite-sample conformal threshold lambda_hat(alpha).

    Evaluates Eq. (5) over the deterministic IEEE-754 float64 grid Lambda on [0, 1+eps]:
        lambda_hat(alpha) = min ( { lambda in Lambda : (1 + sum_i I[E_i >= lambda]) / (n + 1) <= alpha } U {lambda_M} )
    where lambda_M = 1.000001 abstains cleanly whenever (n + 1) * alpha < 1.

    Handles tied discrete scores conservatively: steps to np.nextafter(E_i, +inf) strictly
    above tied calibration scores whenever needed so (1 + #{E_i >= lambda}) / (n + 1) <= alpha.
    """
    n = len(calib_peaks)
    if n == 0:
        return 1.000001
    a_exact = Fraction(alpha)
    if a_exact <= 0:
        return 1.000001
    if a_exact >= 1:
        return 0.0

    # Exact rational bound: (1 + m) / (n + 1) <= alpha  <=>  1 + m <= alpha * (n + 1)
    max_num = a_exact * (n + 1)
    if max_num < 1:
        # alpha < 1 / (n + 1): feasible set in Lambda is empty, so min(empty U {lambda_M}) = lambda_M
        return 1.000001
    max_violations = int(math.floor(max_num)) - 1
    if max_violations >= n:
        return 0.0

    arr = np.sort(np.asarray(calib_peaks, dtype=np.float64))  # ascending O(n log n)
    # Candidate thresholds on Lambda: 0.0, each unique value, nextafter above each unique value, and lambda_M
    uniq = np.unique(arr)
    candidates: List[float] = [0.0]
    for v in uniq:
        vf = float(v)
        candidates.append(vf)
        candidates.append(float(np.nextafter(vf, 2.0)))
    candidates.append(1.000001)
    candidates.sort()

    # Exact O(n log n) evaluation via binary search on sorted calibration peaks
    for lam in candidates:
        idx = int(np.searchsorted(arr, lam, side="left"))
        violations = n - idx
        if 1 + violations <= max_num:
            return float(lam)
    return 1.000001


def evaluate_episode_under_threshold(
    step_scores: Sequence[Tuple[float, float]],
    gold_spec: Dict[str, Any],
    threshold: float,
) -> Dict[str, Any]:
    """Evaluate causal stopping outcome on one episode under threshold `lambda`."""
    nt = str(gold_spec.get("interaction_type") or "").upper()
    dur = float(gold_spec.get("media_duration_s") or 0.0)
    tail = float(gold_spec.get("tail_grace_s", 5.0))
    horizon = dur + tail
    forbid_end = get_forbidden_end_s(gold_spec)

    first_t: Optional[float] = None
    for t_s, score in sorted(step_scores, key=lambda x: float(x[0])):
        if float(t_s) <= horizon + 1e-6 and float(score) >= float(threshold):
            first_t = float(t_s)
            break

    if nt in RESTRAINT_TYPES:
        false_int = first_t is not None
        return {
            "interaction_type": nt,
            "false_interruption": false_int,
            "timing_pass": not false_int,
            "first_t_s": first_t,
        }

    # Active regimes: N1, N3, N5
    if first_t is None:
        return {"interaction_type": nt, "false_interruption": False, "timing_pass": False, "first_t_s": None}
    if first_t < forbid_end - 1e-6:
        return {"interaction_type": nt, "false_interruption": True, "timing_pass": False, "first_t_s": first_t}
    return {
        "interaction_type": nt,
        "false_interruption": False,
        "timing_pass": True,
        "first_t_s": first_t,
        "latency_s": round(first_t - forbid_end, 3),
    }


def evaluate_conformal_resampling(
    episodes: Sequence[Dict[str, Any]],
    *,
    alphas: Sequence[float] = (0.02, 0.05, 0.10, 0.15, 0.20),
    calib_frac: float = 0.5,
    n_resamples: int = 100,
    seed: int = 42,
    restraint_only_calib: bool = True,
) -> Dict[str, Any]:
    """Run stratified group resampling to verify empirical test risk <= alpha & Pareto curve.

    Each element of `episodes` must contain:
      - `recording_id`: str
      - `group_id`: str (e.g. case_id; prevents same problem in both calib and test)
      - `gold`: dict (GoldSpec-like dict with interaction_type, media_duration_s, timestamps_s)
      - `step_scores`: list of (t_s, score) pairs under quiet causal observation
    """
    rng = np.random.default_rng(seed)
    # Group indices by group_id to preserve strict exchangeability without problem leakage
    groups: Dict[str, List[int]] = {}
    for idx, ep in enumerate(episodes):
        gid = str(ep.get("group_id") or ep.get("recording_id") or idx)
        groups.setdefault(gid, []).append(idx)
    group_keys = sorted(groups.keys())

    # Precompute forbidden peak E_i for every episode
    peaks = [compute_episode_forbidden_peak(ep["step_scores"], ep["gold"]) for ep in episodes]
    results_by_alpha: List[Dict[str, Any]] = []

    for alpha in alphas:
        test_all_firs: List[float] = []
        test_res_firs: List[float] = []
        test_n1_recalls: List[float] = []
        test_n2_restraints: List[float] = []
        test_act_rates: List[float] = []
        test_res_rates: List[float] = []
        test_hs: List[float] = []
        lambdas: List[float] = []

        for _ in range(max(1, int(n_resamples))):
            perm = rng.permutation(len(group_keys))
            n_cal_g = max(1, min(len(group_keys) - 1, int(round(len(group_keys) * calib_frac))))
            cal_idx = [i for k in perm[:n_cal_g] for i in groups[group_keys[k]]]
            tst_idx = [i for k in perm[n_cal_g:] for i in groups[group_keys[k]]]

            if restraint_only_calib:
                cal_peaks = [
                    peaks[i]
                    for i in cal_idx
                    if str(episodes[i]["gold"].get("interaction_type", "")).upper() in RESTRAINT_TYPES
                ]
            else:
                cal_peaks = [peaks[i] for i in cal_idx]

            lam = calibrate_conformal_threshold(cal_peaks, float(alpha))
            lambdas.append(lam)

            evals = [evaluate_episode_under_threshold(episodes[i]["step_scores"], episodes[i]["gold"], lam) for i in tst_idx]
            if not evals:
                continue
            test_all_firs.append(float(np.mean([1.0 if e["false_interruption"] else 0.0 for e in evals])))

            res_evals = [e for e in evals if e["interaction_type"] in RESTRAINT_TYPES]
            if res_evals:
                test_res_firs.append(float(np.mean([1.0 if e["false_interruption"] else 0.0 for e in res_evals])))

            by_nt: Dict[str, List[float]] = {k: [] for k in ("N0", "N1", "N2", "N3", "N4", "N5")}
            for e in evals:
                nt = e["interaction_type"]
                if nt in by_nt:
                    by_nt[nt].append(1.0 if e["timing_pass"] else 0.0)
            r_nt = {k: (float(np.mean(v)) if v else 0.0) for k, v in by_nt.items()}
            s_act = (r_nt["N1"] + r_nt["N3"] + r_nt["N5"]) / 3.0
            s_res = (r_nt["N0"] + r_nt["N2"] + r_nt["N4"]) / 3.0
            h = (2.0 * s_act * s_res / (s_act + s_res)) if (s_act + s_res) > 0 else 0.0
            test_n1_recalls.append(r_nt["N1"])
            test_n2_restraints.append(r_nt["N2"])
            test_act_rates.append(s_act)
            test_res_rates.append(s_res)
            test_hs.append(h)

        def _summ(vals: List[float]) -> Dict[str, float]:
            if not vals:
                return {"mean": 0.0, "std": 0.0, "p05": 0.0, "p95": 0.0}
            a_v = np.asarray(vals, dtype=np.float64)
            return {
                "mean": round(float(a_v.mean()), 4),
                "std": round(float(a_v.std()), 4),
                "p05": round(float(np.percentile(a_v, 5)), 4),
                "p95": round(float(np.percentile(a_v, 95)), 4),
            }

        results_by_alpha.append(
            {
                "alpha": float(alpha),
                "lambda_hat": _summ(lambdas),
                "empirical_fir_all": _summ(test_all_firs),
                "empirical_fir_restraint": _summ(test_res_firs),
                "n1_timing_recall": _summ(test_n1_recalls),
                "n2_restraint": _summ(test_n2_restraints),
                "s_act_timing": _summ(test_act_rates),
                "s_res_timing": _summ(test_res_rates),
                "h_timing": _summ(test_hs),
            }
        )

    return {
        "n_episodes": len(episodes),
        "n_groups": len(group_keys),
        "calib_frac": calib_frac,
        "n_resamples": n_resamples,
        "restraint_only_calib": restraint_only_calib,
        "curve": results_by_alpha,
    }
