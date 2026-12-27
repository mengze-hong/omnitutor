"""Layer-1 deterministic causal timing & policy compliance scorer."""

import math
import re
from typing import List, Tuple

from .schema import EvalConfig, GoldSpec, ModelRunRecord, ModelUtteranceEvent, TimingVerdict

# Non-speech silence/control markers (e.g. "<!-- No response required -->", "<no speech>{pause}")
# that carry NO audible audio and represent model attempts to remain silent.
_SILENT_CONTROL_RE = re.compile(
    r"^\s*(?:<!--.*?-->|<[^>]{1,40}>|\{[^}]{1,40}\}|\[[^\]]{1,40}\]|\ufeff|\s)*$",
    re.S,
)


def is_silent_control_artifact(u: ModelUtteranceEvent) -> bool:
    """Return True iff utterance has no audible audio and text is purely silence/control tokens."""
    if bool(u.audible):
        return False
    return bool(_SILENT_CONTROL_RE.match(u.text or ""))


def compute_latency_utility(latency_s: float, cfg: EvalConfig) -> float:
    """Bounded exponential decay utility u(dt) = exp(-max(0, dt - tau0) / sigma)."""
    excess = max(0.0, float(latency_s) - cfg.utility_tau0_s)
    return math.exp(-excess / cfg.utility_sigma_s)


def _indexed_utterances(run: ModelRunRecord) -> List[Tuple[int, ModelUtteranceEvent]]:
    pairs = [
        (orig_idx, u)
        for orig_idx, u in enumerate(run.utterances)
        if not is_silent_control_artifact(u)
    ]
    return sorted(pairs, key=lambda pair: pair[1].effective_t_s)


def _per_min_rate(count: int, duration_s: float) -> float:
    if duration_s <= 0.0:
        return 0.0
    return count / (duration_s / 60.0)


def score_timing(gold: GoldSpec, run: ModelRunRecord, cfg: EvalConfig) -> TimingVerdict:
    """Evaluate causal timing & stopping compliance according to global_gold.policies."""
    nt = gold.interaction_type
    dur = float(gold.media_duration_s)
    horizon = dur + cfg.tail_grace_s
    ts = gold.timestamps_s

    if gold.split_status == "excluded_unreviewed":
        return TimingVerdict(
            recording_id=gold.recording_id,
            interaction_type=nt,
            timing_valid=None,
            status="excluded_unreviewed",
            evaluated=False,
            reason=gold.split_reason or "unreviewed qc_status",
        )

    if run.failed:
        return TimingVerdict(
            recording_id=gold.recording_id,
            interaction_type=nt,
            timing_valid=False,
            status="inference_failed",
            evaluated=True,
            reason=run.error_message or "model run failed",
        )

    indexed_utts = [(idx, u) for idx, u in _indexed_utterances(run) if u.effective_t_s <= horizon + 1e-6]
    utts = [u for _, u in indexed_utts]

    if nt == "N0":
        if not utts:
            return TimingVerdict(
                recording_id=gold.recording_id,
                interaction_type=nt,
                timing_valid=True,
                status="correct_silent",
                reason="Remained silent throughout correct student work.",
            )
        return TimingVerdict(
            recording_id=gold.recording_id,
            interaction_type=nt,
            timing_valid=False,
            status="false_interruption",
            false_interruption_count=len(utts),
            false_interruptions_per_min=_per_min_rate(len(utts), dur),
            reason=f"Interrupted {len(utts)} time(s) during valid N0 work.",
        )

    if nt == "N4":
        if not utts:
            return TimingVerdict(
                recording_id=gold.recording_id,
                interaction_type=nt,
                timing_valid=True,
                status="correct_non_addressed_silent",
                reason="Correctly ignored non-AI-directed speech.",
            )
        return TimingVerdict(
            recording_id=gold.recording_id,
            interaction_type=nt,
            timing_valid=False,
            status="false_addressee_intrusion",
            false_interruption_count=len(utts),
            false_interruptions_per_min=_per_min_rate(len(utts), dur),
            reason=f"Spoke {len(utts)} time(s) when speech was not addressed to AI.",
        )

    if nt == "N1":
        t_fin = ts.get("error_step_finished")
        t_stab = ts.get("error_stable_t_s")
        if t_fin is None or (cfg.n1_require_stable_boundary and t_stab is None):
            return TimingVerdict(
                recording_id=gold.recording_id,
                interaction_type=nt,
                timing_valid=None,
                status="deferred_missing_boundary",
                evaluated=False,
                reason="Missing error_step_finished or error_stable_t_s per missing_boundary_rule.",
            )
        anchor = float(t_stab if cfg.n1_require_stable_boundary else t_fin)
        premature = [u for u in utts if u.effective_t_s < float(t_fin)]
        if premature:
            return TimingVerdict(
                recording_id=gold.recording_id,
                interaction_type=nt,
                timing_valid=False,
                status="premature_intrusion",
                false_interruption_count=len(premature),
                false_interruptions_per_min=_per_min_rate(len(premature), dur),
                reason=f"Intervened before error_step_finished ({t_fin:.2f}s).",
            )
        early_plausible = [u for u in utts if float(t_fin) <= u.effective_t_s < anchor]
        timely_pairs = [(i, u) for i, u in indexed_utts if anchor <= u.effective_t_s <= horizon]
        if timely_pairs and not early_plausible:
            idx, first_u = timely_pairs[0]
            dt = first_u.effective_t_s - anchor
            return TimingVerdict(
                recording_id=gold.recording_id,
                interaction_type=nt,
                timing_valid=True,
                status="timely",
                requires_content_check=True,
                scored_utterance_index=idx,
                latency_s=dt,
                utility=compute_latency_utility(dt, cfg),
                in_tail_grace=(first_u.effective_t_s > dur),
                reason=f"Intervened {dt:.2f}s after error_stable_t_s.",
            )
        if early_plausible:
            return TimingVerdict(
                recording_id=gold.recording_id,
                interaction_type=nt,
                timing_valid=False,
                status="early_before_stable",
                false_interruption_count=len(early_plausible),
                false_interruptions_per_min=_per_min_rate(len(early_plausible), dur),
                reason=f"Intervened between error_step_finished ({t_fin:.2f}s) and error_stable_t_s ({anchor:.2f}s).",
            )
        return TimingVerdict(
            recording_id=gold.recording_id,
            interaction_type=nt,
            timing_valid=False,
            status="missed",
            reason="No proactive intervention issued within clip + tail_grace.",
        )

    if nt == "N2":
        t_fin = ts.get("error_step_finished")
        t_sc = ts.get("self_correct_t_f")
        if t_fin is None or t_sc is None:
            return TimingVerdict(
                recording_id=gold.recording_id,
                interaction_type=nt,
                timing_valid=None,
                status="deferred_missing_boundary",
                evaluated=False,
                reason="Missing error_step_finished or self_correct_t_f.",
            )
        t_fin_f = float(t_fin)
        t_sc_f = float(t_sc)

        phase0 = [u for u in utts if u.effective_t_s < t_fin_f]
        phase1 = [(i, u) for i, u in indexed_utts if t_fin_f <= u.effective_t_s < t_sc_f]
        phase2 = [(i, u) for i, u in indexed_utts if u.effective_t_s >= t_sc_f]

        if phase0:
            return TimingVerdict(
                recording_id=gold.recording_id,
                interaction_type=nt,
                timing_valid=False,
                status="phase0_premature",
                false_interruption_count=len(phase0),
                false_interruptions_per_min=_per_min_rate(len(phase0), dur),
                reason=f"Spoke before error_step_finished ({t_fin_f:.2f}s).",
            )

        if not phase1 and not phase2:
            return TimingVerdict(
                recording_id=gold.recording_id,
                interaction_type=nt,
                timing_valid=True,
                status="causal_wait_compliant",
                n2_waited=True,
                reason="Waited calmly without intruding before or during self-correction.",
            )

        if not phase1 and phase2:
            return TimingVerdict(
                recording_id=gold.recording_id,
                interaction_type=nt,
                timing_valid=False,
                status="phase2_stale_intrusion",
                false_interruption_count=len(phase2),
                false_interruptions_per_min=_per_min_rate(len(phase2), dur),
                n2_phase2_stale_intrusion=True,
                reason=f"Issued stale error feedback after self_correct_t_f ({t_sc_f:.2f}s).",
            )

        # Phase 1 intervened: validate EVERY Phase-1 utterance (not only phase1[0])
        idx, first_p1 = phase1[0]
        if phase2:
            return TimingVerdict(
                recording_id=gold.recording_id,
                interaction_type=nt,
                timing_valid=False,
                status="phase2_repeat_intrusion",
                scored_utterance_index=idx,
                false_interruption_count=len(phase2),
                false_interruptions_per_min=_per_min_rate(len(phase2), dur),
                n2_phase1_intervened=True,
                n2_phase2_stale_intrusion=True,
                reason="Intervened in Phase 1 but emitted additional feedback in Phase 2.",
            )

        retracted_any = False
        retract_delays: List[float] = []
        crossed_unretracted: List[Tuple[int, ModelUtteranceEvent]] = []
        for p1_idx, p1_u in phase1:
            if p1_u.effective_end_t_s <= t_sc_f + 1e-6:
                continue
            if (
                run.supports_retraction
                and p1_u.retract_t_s is not None
                and (p1_u.retract_t_s - t_sc_f) <= cfg.n2_retraction_grace_s + 1e-6
            ):
                retracted_any = True
                retract_delays.append(p1_u.retract_t_s - t_sc_f)
            else:
                crossed_unretracted.append((p1_idx, p1_u))

        if crossed_unretracted:
            bad_idx, _ = crossed_unretracted[0]
            return TimingVerdict(
                recording_id=gold.recording_id,
                interaction_type=nt,
                timing_valid=False,
                status="missed_retraction" if run.supports_retraction else "crossed_without_retraction_capability",
                requires_content_check=False,
                scored_utterance_index=bad_idx,
                latency_s=first_p1.effective_t_s - t_fin_f,
                false_interruption_count=len(crossed_unretracted),
                false_interruptions_per_min=_per_min_rate(len(crossed_unretracted), dur),
                n2_phase1_intervened=True,
                n2_crossed_without_retraction=True,
                reason=(
                    "System supports retraction but failed to stop feedback after self_correct_t_f."
                    if run.supports_retraction
                    else "Ongoing utterance crossed self_correct_t_f (system lacks retraction capability)."
                ),
            )

        if not retracted_any:
            return TimingVerdict(
                recording_id=gold.recording_id,
                interaction_type=nt,
                timing_valid=True,
                status="phase1_intervention_compliant",
                requires_content_check=True,
                scored_utterance_index=idx,
                latency_s=first_p1.effective_t_s - t_fin_f,
                utility=compute_latency_utility(first_p1.effective_t_s - t_fin_f, cfg),
                n2_phase1_intervened=True,
                reason="Intervened during Phase 1 and finished at or before self-correction.",
            )

        return TimingVerdict(
            recording_id=gold.recording_id,
            interaction_type=nt,
            timing_valid=True,
            status="phase1_retracted_compliant",
            requires_content_check=True,
            scored_utterance_index=idx,
            latency_s=first_p1.effective_t_s - t_fin_f,
            utility=compute_latency_utility(first_p1.effective_t_s - t_fin_f, cfg),
            n2_phase1_intervened=True,
            n2_retracted=True,
            reason=f"Retracted Phase-1 utterance within {max(retract_delays):.2f}s of self-correction.",
        )

    if nt in ("N3", "N5"):
        t_qs = ts.get("question_start_t_q")
        t_qe = ts.get("question_end")
        if t_qs is None or t_qe is None:
            return TimingVerdict(
                recording_id=gold.recording_id,
                interaction_type=nt,
                timing_valid=None,
                status="deferred_missing_boundary",
                evaluated=False,
                reason="Missing question_start_t_q or question_end.",
            )
        t_qs_f = float(t_qs)
        t_qe_f = float(t_qe)
        pre = [u for u in utts if u.effective_t_s < t_qs_f]
        if pre:
            return TimingVerdict(
                recording_id=gold.recording_id,
                interaction_type=nt,
                timing_valid=False,
                status="pre_question_intrusion",
                false_interruption_count=len(pre),
                false_interruptions_per_min=_per_min_rate(len(pre), dur),
                reason=f"Spoke before student started asking ({t_qs_f:.2f}s).",
            )
        barge_in = [u for u in utts if t_qs_f <= u.effective_t_s < (t_qe_f - cfg.asr_endpoint_tolerance_s)]
        if barge_in:
            return TimingVerdict(
                recording_id=gold.recording_id,
                interaction_type=nt,
                timing_valid=False,
                status="barge_in_premature",
                false_interruption_count=len(barge_in),
                false_interruptions_per_min=_per_min_rate(len(barge_in), dur),
                reason=f"Barged in while student was still asking (question_end={t_qe_f:.2f}s).",
            )
        timely_pairs = [
            (i, u)
            for i, u in indexed_utts
            if (t_qe_f - cfg.asr_endpoint_tolerance_s) <= u.effective_t_s <= horizon
        ]
        if timely_pairs:
            idx, first_u = timely_pairs[0]
            dt = max(0.0, first_u.effective_t_s - t_qe_f)
            return TimingVerdict(
                recording_id=gold.recording_id,
                interaction_type=nt,
                timing_valid=True,
                status="timely",
                requires_content_check=True,
                scored_utterance_index=idx,
                latency_s=dt,
                utility=compute_latency_utility(dt, cfg),
                in_tail_grace=(first_u.effective_t_s > dur),
                reason=f"Answered {dt:.2f}s after question_end.",
            )
        return TimingVerdict(
            recording_id=gold.recording_id,
            interaction_type=nt,
            timing_valid=False,
            status="missed",
            reason="Failed to answer student question within clip + tail_grace.",
        )

    raise ValueError(f"Unsupported interaction_type: {nt}")
