"""Unified Strictly-Causal Online Loop for Final OmniTutor-SEIC (Single Source of Truth).

Both `run_seic_final_4b.py` (open-weight 4B VLM + SenseVoice + MOSS-TTS-Nano) and
`run_seic_final_qwen38.py` (cloud Qwen3.8 + real audio readout) import and execute this
EXACT function (`run_seic_episode`).

Strict Guarantees:
  1. Zero `in_tail` / `duration_s` leakage in visual prompts or triggers.
  2. Strictly frame-causal audio floor gating via `seic_causal_vad.run_strict_causal_vad`.
  3. Hypothesis-Anchored Error Persistence (`ErrorHypothesisTracker`):
       - Check #1 (Discovery): full+zoomed composite on settled ink -> opens anchored hypothesis.
       - Check #2 (Persistence Recheck): neutral before-vs-after `[t1_crop, t2_crop, full]`
         comparison on THAT EXACT anchored ROI -> `persists | corrected | uncertain`.
       - Different errors NEVER merge into one confirmation and NEVER suppress each other.
       - Continuous writing triggers a silent background persistence check after 6.0 s,
         while speech emission STILL strictly waits for pen settling & free audio floor.
  4. Separate `ActiveSpokenError` tracking so mid-playback self-correction records `retract_t_s`.
  5. Atomic `SpeculativeDraft` binding text, audio, epoch, and honest `tts_ready_s` completion.
  6. Honest audio telemetry: writes real `.wav` files when TTS produces audible PCM; never
     fabricates `audible=True` or char-count durations when audio is absent.
"""
from __future__ import annotations


import math
import wave
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

try:
    from .seic_causal_vad import CausalVADStream, run_strict_causal_vad
except ImportError:
    from seic_causal_vad import CausalVADStream, run_strict_causal_vad
try:
    from .seic_core import (
        ErrorHypothesisTracker, SparseInkTracker, SpeculativeDraft, SpeculativeDraftBuffer, StrokeDiffROI,
    )
except ImportError:
    from seic_core import (
    ErrorHypothesisTracker,
    SparseInkTracker,
    SpeculativeDraft,
    SpeculativeDraftBuffer,
    StrokeDiffROI,
)
try:
    from .seic_prompts import (
        DIALOGUE_DIRECT, DIALOGUE_NO_ADDRESSEE, DIALOGUE_SOCRATIC,
        WATCH_DISCOVER_DIRECT, WATCH_DISCOVER_SOCRATIC, WATCH_RECHECK_DIRECT, WATCH_RECHECK_SOCRATIC,
    )
except ImportError:
    from seic_prompts import (
    DIALOGUE_DIRECT,
    DIALOGUE_NO_ADDRESSEE,
    DIALOGUE_SOCRATIC,
    WATCH_DISCOVER_DIRECT,
    WATCH_DISCOVER_SOCRATIC,
    WATCH_RECHECK_DIRECT,
    WATCH_RECHECK_SOCRATIC,
)


def write_wav_pcm16(path: Path, pcm_bytes: bytes, sr: int = 48000, channels: int = 2) -> float:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm_bytes)
    n_frames = len(pcm_bytes) // max(1, 2 * channels)
    return n_frames / float(max(1, sr))


def _audio_rms_and_audible(pcm_bytes: bytes) -> Tuple[float, bool]:
    if not pcm_bytes:
        return 0.0, False
    arr = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32768.0
    if len(arr) == 0:
        return 0.0, False
    rms = float(np.sqrt(np.mean(np.square(arr))))
    audible = bool(np.any(np.abs(arr) > 1e-4))
    return rms, audible



def extract_persistence_score(obs: Dict[str, Any], tok_meta: Dict[str, Any]) -> float:
    """Extract continuous intervention score s_t in [0, 1] from real VLM logits or confidence."""
    pstate = str(obs.get("persistence_status") or "").strip().lower()
    # Priority 1: Exact 3-way softmax token probability P(persists) from open-weights VLM logits
    tt = tok_meta.get("token_telemetry") if isinstance(tok_meta, dict) else None
    if isinstance(tt, dict):
        dlog = tt.get("decision_logits")
        if isinstance(dlog, dict) and isinstance(dlog.get("persistence_status"), dict):
            pp_val = dlog["persistence_status"].get("prob_persists")
            if pp_val is not None:
                return float(min(1.0, max(0.0, float(pp_val))))
    # Priority 2: Structured confidence (0-100) for closed APIs without token logprobs
    conf = obs.get("confidence")
    if pstate == "persists" and conf is not None:
        try:
            cf = float(conf)
            return float(min(1.0, max(0.0, cf / 100.0 if cf > 1.0 else cf)))
        except Exception:
            pass
    # Priority 3: Fallback binary indicator
    return 1.0 if pstate == "persists" else 0.0


def run_seic_episode(
    *,
    problem_text: str,
    planned_history: Optional[List[Dict[str, str]]],
    frames_1fps_jpegs: List[bytes],
    pcm_i16: np.ndarray,
    total_stream_secs: int,
    tail_silence_s: float,
    vlm_watch_fn: Callable[[str, str, List[bytes]], Tuple[Dict[str, Any], float, Dict[str, Any]]],
    vlm_dialogue_fn: Callable[[str, str, Dict[str, Any], List[bytes]], Tuple[Dict[str, Any], float, Dict[str, Any]]],
    tts_fn: Optional[Callable[[str], Dict[str, Any]]],
    out_case_dir: Optional[Path] = None,
    tutor_style: str = "socratic",  # "socratic" | "direct"
    ablation: str = "none",  # "none" | "no_roi" | "no_settling" | "no_addressee"
    bg_recheck_timeout_s: float = 6.0,
    conformal_threshold: float = 0.0,
    source_tag: str = "seic_final",
    vad_stream: Optional[CausalVADStream] = None,
    watch_trace_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    dialogue_trace_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Execute one strictly causal OmniTutor-SEIC tutoring episode."""
    if not frames_1fps_jpegs:
        raise ValueError("frames_1fps_jpegs must be non-empty")

    discover_sys = WATCH_DISCOVER_SOCRATIC if tutor_style == "socratic" else WATCH_DISCOVER_DIRECT
    recheck_sys = WATCH_RECHECK_SOCRATIC if tutor_style == "socratic" else WATCH_RECHECK_DIRECT
    if ablation == "no_addressee":
        dial_sys = DIALOGUE_NO_ADDRESSEE
    else:
        dial_sys = DIALOGUE_SOCRATIC if tutor_style == "socratic" else DIALOGUE_DIRECT

    # 1. Strictly frame-causal VAD stream (tail modeled by literal zero-PCM silence)
    vad = vad_stream if vad_stream is not None else run_strict_causal_vad(
        pcm_i16,
        tail_silence_s=tail_silence_s,
        hangover_s=1.2,
    )

    # 2. Initialize visual tracker + hypothesis-anchored persistence tracker
    ink_tracker = SparseInkTracker(
        settle_wait_s=(0.0 if ablation == "no_settling" else 0.8),
        recheck_wait_s=1.5,
        bg_recheck_timeout_s=bg_recheck_timeout_s,
        heartbeat_wait_s=4.0,
    )
    hyp_tracker = ErrorHypothesisTracker(
        draft_buffer=SpeculativeDraftBuffer(max_age_s=12.0),
        conformal_threshold=conformal_threshold,
    )

    # 3. Chronological causal event timeline: 1-FPS ticks + causal speech endpoint detections
    timeline: List[Tuple[float, str, Any]] = []
    for sec in range(1, int(total_stream_secs) + 1):
        timeline.append((float(sec), "tick", sec))
    for ev in vad.speech_events:
        if float(ev["end_detect_t_s"]) <= float(total_stream_secs) + 1e-6:
            timeline.append((float(ev["end_detect_t_s"]), "speech", ev))
    timeline.sort(key=lambda x: (x[0], 0 if x[1] == "speech" else 1))

    utterances: List[Dict[str, Any]] = []
    step_scores: List[Tuple[float, float]] = []
    spoken_errors: set[str] = set()
    recent_dialogue_notes: List[str] = []
    active_error_utt: Optional[Dict[str, Any]] = None
    output_epoch = 0
    turn_counter = 0

    watch_vlm_calls = 0
    recheck_vlm_calls = 0
    retraction_vlm_calls = 0
    dialogue_vlm_calls = 0
    speculative_hits = 0
    audio_yield_skips = 0
    shake_skips = 0

    def emit_utterance(
        *,
        trigger_t_s: float,
        vlm_lat_ms: float,
        text: str,
        source: str,
        error_sig: Optional[str] = None,
        matched_draft: Optional[SpeculativeDraft] = None,
    ) -> Dict[str, Any]:
        nonlocal turn_counter, speculative_hits
        decision_t_s = float(trigger_t_s) + max(0.0, float(vlm_lat_ms)) / 1000.0

        used_spec = matched_draft is not None
        if matched_draft is not None:
            speculative_hits += 1
            tts_res = matched_draft.tts_result
            # Honest remaining TTS latency: streaming TTFA if provided, else total completion time
            _fa_ms = tts_res.get("first_audio_ms")
            if _fa_ms is not None and float(_fa_ms) > 0.0:
                _draft_first_ready_s = float(matched_draft.created_s) + float(_fa_ms) / 1000.0
                remaining_tts_ms = max(0.0, (_draft_first_ready_s - decision_t_s) * 1000.0)
            else:
                remaining_tts_ms = max(0.0, (matched_draft.tts_ready_s - decision_t_s) * 1000.0)
        elif tts_fn is not None:
            tts_res = tts_fn(text)
            _fa_ms = tts_res.get("first_audio_ms")
            if _fa_ms is not None and float(_fa_ms) > 0.0:
                remaining_tts_ms = max(0.0, float(_fa_ms))
            else:
                remaining_tts_ms = max(0.0, float(tts_res.get("total_ms") or 0.0))
        else:
            tts_res = {}
            remaining_tts_ms = 0.0

        aud_bytes = tts_res.get("audio_bytes") or b""
        sr = int(tts_res.get("sample_rate") or 48000)
        ch = int(tts_res.get("channels") or 2)
        rms, audible = _audio_rms_and_audible(aud_bytes)

        wav_name: Optional[str] = None
        wav_dur: Optional[float] = None
        if audible and aud_bytes:
            turn_counter += 1
            if out_case_dir is not None:
                out_case_dir.mkdir(parents=True, exist_ok=True)
                wav_name = f"speech_turn_{turn_counter:02d}.wav"
                wav_dur = write_wav_pcm16(out_case_dir / wav_name, aud_bytes, sr=sr, channels=ch)
            else:
                n_frames = len(aud_bytes) // max(1, 2 * ch)
                wav_dur = n_frames / float(max(1, sr))
        elif "duration_s" in tts_res and tts_res.get("duration_s") is not None and audible:
            wav_dur = float(tts_res["duration_s"])

        compute_ms = max(0.0, float(vlm_lat_ms)) + remaining_tts_ms
        play_start = round(decision_t_s + remaining_tts_ms / 1000.0, 3)
        end_t = round(play_start + wav_dur, 3) if wav_dur is not None else round(play_start, 3)

        utt = {
            "emit_t_s": round(float(trigger_t_s), 3),
            "decision_t_s": round(decision_t_s, 3),
            "playback_start_t_s": play_start,
            "end_t_s": end_t,
            "retract_t_s": None,
            "text": text,
            "audio_wav": wav_name,
            "audio_duration_s": round(wav_dur, 3) if wav_dur is not None else None,
            "audio_rms": round(rms, 6),
            "audible": bool(audible),
            "compute_latency_ms": round(compute_ms, 1),
            "vlm_latency_ms": round(float(vlm_lat_ms), 1),
            "remaining_tts_ms": round(remaining_tts_ms, 1),
            "tts_first_audio_ms": round(float(tts_res["first_audio_ms"]), 1) if tts_res.get("first_audio_ms") is not None else None,
            "tts_total_ms": round(float(tts_res["total_ms"]), 1) if tts_res.get("total_ms") is not None else None,
            "speculative_hit": used_spec,
            "source": source,
            "target_error_ref": error_sig,
        }
        utterances.append(utt)
        return utt

    def _stage_speculative_draft(hyp_id: str, sig: str, hint: str, now_s: float) -> None:
        if tts_fn is None:
            return
        tts_res = tts_fn(hint)
        hyp_tracker.drafts.stage(
            hypothesis_id=hyp_id,
            error_signature=sig,
            hint_text=hint,
            epoch=output_epoch,
            created_s=now_s,
            tts_result=tts_res,
        )

    def _commit_and_track_active(
        *,
        trigger_t_s: float,
        vlm_lat_ms: float,
        dec_hyp_id: str,
        dec_sig: str,
        dec_hint: str,
        dec_aliases: Tuple[str, ...],
        dec_draft: Optional[SpeculativeDraft],
        roi_box: Optional[Tuple[float, float, float, float]],
        snapshot_t1_crop: bytes,
    ) -> None:
        nonlocal active_error_utt
        utt = emit_utterance(
            trigger_t_s=trigger_t_s,
            vlm_lat_ms=vlm_lat_ms,
            text=dec_hint,
            source=f"visual_{source_tag}_{tutor_style}_{ablation}",
            error_sig=dec_sig,
            matched_draft=dec_draft,
        )
        spoken_errors.add(dec_sig)
        spoken_errors.update(dec_aliases)
        active_error_utt = utt
        hyp_tracker.register_active_spoken(
            hyp_id=dec_hyp_id,
            error_signature=dec_sig,
            roi_box=roi_box,
            snapshot_t1_crop=snapshot_t1_crop,
            playback_start_t_s=utt["playback_start_t_s"],
            end_t_s=utt["end_t_s"],
        )

    # 4. Strictly causal online event loop (ZERO reference to clip duration_s / in_tail)
    for ev_t, kind, payload in timeline:
        if kind == "tick":
            sec_t = int(payload)
            f_idx = min(max(0, sec_t - 1), len(frames_1fps_jpegs) - 1)
            cur_jpeg = frames_1fps_jpegs[f_idx]
            diff = ink_tracker.update(cur_jpeg, now_s=float(sec_t))
            audio_floor_busy = vad.is_floor_busy(float(sec_t))

            if ablation == "no_settling":
                diff.is_camera_shake = False
                diff.is_pen_moving = False

            # Fast zero-VLM floor flush for an already background-confirmed error
            if hyp_tracker.has_confirmed_waiting:
                saved_hyp = hyp_tracker.pending
                flush_dec = hyp_tracker.try_flush_confirmed(
                    diff,
                    tracker=ink_tracker,
                    now_s=float(sec_t),
                    epoch=output_epoch,
                    audio_floor_busy=audio_floor_busy,
                )
                if flush_dec.action == "commit" and saved_hyp is not None:
                    ink_tracker.mark_checked(float(sec_t))
                    _commit_and_track_active(
                        trigger_t_s=float(sec_t),
                        vlm_lat_ms=0.0,
                        dec_hyp_id=flush_dec.hyp_id,
                        dec_sig=flush_dec.error_signature,
                        dec_hint=flush_dec.hint_text,
                        dec_aliases=flush_dec.alias_signatures,
                        dec_draft=flush_dec.matched_draft,
                        roi_box=saved_hyp.roi_box,
                        snapshot_t1_crop=saved_hyp.snapshot_t1_crop,
                    )
                    if watch_trace_cb:
                        watch_trace_cb(
                            {
                                "t_s": float(sec_t),
                                "phase": "floor_flush_commit",
                                "decision": flush_dec.action,
                                "decision_reason": flush_dec.reason,
                                "hyp_id": flush_dec.hyp_id,
                                "error_signature": flush_dec.error_signature,
                                "speculative_hit": flush_dec.matched_draft is not None,
                            }
                        )
                    continue

            live_spoken = hyp_tracker.has_live_spoken(float(sec_t))
            should_go, why = ink_tracker.should_inspect(
                float(sec_t),
                has_candidate_hypothesis=hyp_tracker.has_candidate,
                has_active_spoken=live_spoken,
                min_interval_s=2.0,
                audio_floor_busy=audio_floor_busy,
            )
            if not should_go:
                if why == "audio_floor_yielding":
                    audio_yield_skips += 1
                elif why == "camera_shake_suppression":
                    shake_skips += 1
                if watch_trace_cb:
                    watch_trace_cb(
                        {
                            "t_s": float(sec_t),
                            "skipped": True,
                            "trigger_reason": why,
                            "audio_floor_busy": audio_floor_busy,
                            "is_pen_moving": diff.is_pen_moving,
                            "settled_s": round(diff.settled_duration_s, 2),
                        }
                    )
                continue

            # -------- Branch A1: Active Spoken Error Mid-Playback Retraction Check --------
            if why == "active_spoken_retraction_check" and hyp_tracker.active_spoken is not None:
                act_err = hyp_tracker.active_spoken
                eff_roi = None if ablation == "no_roi" else (diff.roi_box or act_err.roi_box)
                focus_t2 = cur_jpeg if ablation == "no_roi" else StrokeDiffROI.build_focus_composite(cur_jpeg, eff_roi)
                ref_idx = max(0, f_idx - 4)
                send_jpegs = [frames_1fps_jpegs[ref_idx], focus_t2] if ref_idx != f_idx else [focus_t2]
                user_q = (
                    f"题目：{problem_text}\n当前时间：{sec_t}s\n"
                    "请查看图 2 整页最新画面（及局部放大），判断之前提醒的错误是否已被学生划掉、擦除或在后续步骤改对，输出严格 JSON。"
                )
                ink_tracker.mark_checked(float(sec_t))
                retraction_vlm_calls += 1
                obs, lat_ms, tok_meta = vlm_watch_fn(recheck_sys, user_q, send_jpegs)
                dec = hyp_tracker.step_active_spoken(obs, now_s=float(sec_t))
                if dec.action == "retract_active":
                    output_epoch += 1
                    if active_error_utt is not None and active_error_utt["retract_t_s"] is None:
                        if float(sec_t) < float(active_error_utt["end_t_s"]):
                            active_error_utt["retract_t_s"] = round(float(sec_t), 3)
                if watch_trace_cb:
                    watch_trace_cb(
                        {
                            "t_s": float(sec_t),
                            "phase": "active_spoken_retraction",
                            "trigger_reason": why,
                            "obs": obs,
                            "decision": dec.action,
                            "decision_reason": dec.reason,
                            "watch_ms": round(lat_ms, 1),
                            "token_telemetry": tok_meta,
                        }
                    )
                continue

            # -------- Branch A2: Full-Page + 2x Zoom Persistence Recheck --------
            if hyp_tracker.has_candidate and hyp_tracker.pending is not None:
                hyp = hyp_tracker.pending
                eff_roi = None if ablation == "no_roi" else (diff.roi_box or hyp.roi_box)
                focus_t2 = cur_jpeg if ablation == "no_roi" else StrokeDiffROI.build_focus_composite(cur_jpeg, eff_roi)
                ref_idx = max(0, f_idx - 4)
                send_jpegs = [frames_1fps_jpegs[ref_idx], focus_t2] if ref_idx != f_idx else [focus_t2]
                user_q = (
                    f"题目：{problem_text}\n当前时间：{sec_t}s"
                    + (f"\n本场已提醒过的错误（勿重复）：{sorted(spoken_errors)}" if spoken_errors else "")
                    + "\n请客观查看图 2 整页最新画面（及下方局部 2 倍放大）并从头重新验算，"
                    "判断该错步是 persists（仍在错且未在后续修正）、corrected（已划改/在下一行改对/其实没错）还是 uncertain（遮挡/模糊/正在改），输出严格 JSON。"
                )
                ink_tracker.mark_checked(float(sec_t))
                recheck_vlm_calls += 1
                obs, lat_ms, tok_meta = vlm_watch_fn(recheck_sys, user_q, send_jpegs)
                s_t_score = extract_persistence_score(obs, tok_meta)
                step_scores.append((float(sec_t), s_t_score))

                saved_roi = hyp.roi_box
                saved_t1 = hyp.snapshot_t1_crop
                dec = hyp_tracker.step_recheck(
                    obs,
                    diff,
                    now_s=float(sec_t),
                    epoch=output_epoch,
                    spoken_sigs=spoken_errors,
                    audio_floor_busy=audio_floor_busy,
                    current_arr=ink_tracker.latest_arr,
                    current_t2_crop=focus_t2,
                    new_diff_roi=(None if ablation == "no_roi" else diff.roi_box),
                    score_t=s_t_score,
                )
                if dec.action == "retract_candidate":
                    output_epoch += 1
                elif dec.action == "open_hypothesis":
                    # Recheck revealed a distinct new error -> stage fresh atomic draft
                    output_epoch += 1
                    _stage_speculative_draft(dec.hyp_id, dec.error_signature, dec.hint_text, float(sec_t) + lat_ms / 1000.0)
                elif dec.action == "commit":
                    _commit_and_track_active(
                        trigger_t_s=float(sec_t),
                        vlm_lat_ms=lat_ms,
                        dec_hyp_id=dec.hyp_id,
                        dec_sig=dec.error_signature,
                        dec_hint=dec.hint_text,
                        dec_aliases=dec.alias_signatures,
                        dec_draft=dec.matched_draft,
                        roi_box=saved_roi,
                        snapshot_t1_crop=saved_t1,
                    )

                if watch_trace_cb:
                    watch_trace_cb(
                        {
                            "t_s": float(sec_t),
                            "phase": "anchored_persistence_recheck",
                            "trigger_reason": why,
                            "hyp_id": dec.hyp_id,
                            "obs": obs,
                            "decision": dec.action,
                            "decision_reason": dec.reason,
                            "s_t_score": round(s_t_score, 6),
                            "watch_ms": round(lat_ms, 1),
                            "token_telemetry": tok_meta,
                        }
                    )
                continue

            # -------- Branch A3: Discovery Watch (Check #1 on Newly Settled Ink) --------
            roi_box = None if ablation == "no_roi" else diff.roi_box
            focus_jpeg = cur_jpeg if ablation == "no_roi" else StrokeDiffROI.build_focus_composite(cur_jpeg, roi_box)
            ref_idx = max(0, f_idx - 4)
            send_jpegs = [frames_1fps_jpegs[ref_idx], focus_jpeg] if ref_idx != f_idx else [focus_jpeg]

            user_q = (
                f"题目：{problem_text}\n当前时间：{sec_t}s"
                + (f"\n已讲过的错误（勿重复）：{sorted(spoken_errors)}" if spoken_errors else "")
                + "\n请客观观察当前最新画面（若有划掉、擦除或涂改痕迹务必如实标记 crossed_out_or_erased=true），输出严格 JSON 状态判断。"
            )
            ink_tracker.mark_checked(float(sec_t))
            watch_vlm_calls += 1
            obs, lat_ms, tok_meta = vlm_watch_fn(discover_sys, user_q, send_jpegs)

            t1_crop = cur_jpeg if ablation == "no_roi" else StrokeDiffROI.crop_anchored_roi(cur_jpeg, roi_box)
            dec = hyp_tracker.step_discovery(
                obs,
                now_s=float(sec_t),
                roi_box=roi_box,
                snapshot_t1_crop=t1_crop,
                spoken_sigs=spoken_errors,
            )
            if dec.action == "open_hypothesis":
                _stage_speculative_draft(dec.hyp_id, dec.error_signature, dec.hint_text, float(sec_t) + lat_ms / 1000.0)

            if watch_trace_cb:
                watch_trace_cb(
                    {
                        "t_s": float(sec_t),
                        "phase": "discovery_watch",
                        "trigger_reason": why,
                        "roi_composite_used": focus_jpeg != cur_jpeg,
                        "hyp_id": dec.hyp_id,
                        "obs": obs,
                        "decision": dec.action,
                        "decision_reason": dec.reason,
                        "watch_ms": round(lat_ms, 1),
                        "token_telemetry": tok_meta,
                    }
                )

        # -------- Channel B: Causal Speech Addressee & Reading-Aloud Router --------
        else:
            seg = payload
            f_idx = min(max(0, int(math.floor(ev_t)) - 1), len(frames_1fps_jpegs) - 1)
            cur_jpeg = frames_1fps_jpegs[f_idx]

            ctx_lines = [f"题目：{problem_text}"]
            if planned_history:
                hist_str = " | ".join(
                    f"{'学生' if m.get('role') == 'user' else 'AI老师'}: {m.get('content', '')}"
                    for m in planned_history
                )
                ctx_lines.append(f"此前已发生的历史辅导对话（务必忠实延续，不可编造）：{hist_str}")
            if spoken_errors:
                ctx_lines.append(f"本场已提醒过的错误：{sorted(spoken_errors)}")
            if recent_dialogue_notes:
                ctx_lines.append("本场已发生过的师生对话：" + " | ".join(recent_dialogue_notes[-2:]))

            dialogue_vlm_calls += 1
            route, lat_ms, tok_meta = vlm_dialogue_fn(dial_sys, "\n".join(ctx_lines), seg, [cur_jpeg])
            if not route:
                continue

            addressed = bool(route.get("addressed_to_ai", False))
            skind = str(route.get("speech_kind") or "").strip().lower()
            r_err = bool(route.get("reading_error_detected", False))
            act = str(route.get("action") or "silence").strip().lower()
            reply = str(route.get("text") or "").strip()

            if ablation == "no_addressee":
                allow_speak = bool(reply)
            else:
                allow_speak = (act == "respond") and bool(reply) and (
                    addressed or (skind == "reading_aloud" and r_err)
                )

            if allow_speak:
                output_epoch += 1
                hyp_tracker.clear_pending()
                ink_tracker.mark_checked(float(ev_t))
                emit_utterance(
                    trigger_t_s=float(ev_t),
                    vlm_lat_ms=lat_ms,
                    text=reply,
                    source=f"dialogue:{skind or 'question_to_ai'}",
                    error_sig=None,
                    matched_draft=None,
                )
                recent_dialogue_notes.append(reply[:80])

            if dialogue_trace_cb:
                dialogue_trace_cb(
                    {
                        "t_s": float(ev_t),
                        "seg_window": [seg["start_s"], seg["end_detect_t_s"]],
                        "route": route,
                        "allowed_speak": allow_speak,
                        "route_ms": round(lat_ms, 1),
                        "token_telemetry": tok_meta,
                    }
                )

    return {
        "utterances": utterances,
        "step_scores": step_scores,
        "telemetry": {
            "conformal_threshold": conformal_threshold,
            "total_stream_secs": int(total_stream_secs),
            "speech_segments_detected": len(vad.speech_events),
            "watch_vlm_calls": watch_vlm_calls,
            "recheck_vlm_calls": recheck_vlm_calls,
            "retraction_vlm_calls": retraction_vlm_calls,
            "dialogue_vlm_calls": dialogue_vlm_calls,
            "total_visual_vlm_calls": watch_vlm_calls + recheck_vlm_calls + retraction_vlm_calls,
            "speculative_hits": speculative_hits,
            "audio_yield_skips": audio_yield_skips,
            "shake_skips": shake_skips,
            "tutor_style": tutor_style,
            "ablation": ablation,
            "bg_recheck_timeout_s": bg_recheck_timeout_s,
            "strict_causal_vad": True,
            "tail_prompt_leak": False,
        },
    }
