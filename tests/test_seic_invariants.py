from __future__ import annotations
import sys as _sys_t
from pathlib import Path as _Path_t
_R_T = _Path_t(__file__).resolve().parents[1]
for _pt in (str(_R_T), str(_R_T / "omnitutor_seic")):
    if _pt not in _sys_t.path:
        _sys_t.path.insert(0, _pt)
"""Automated Correctness & Strict-Causality Test Suite for Final OmniTutor-SEIC.

Verifies every single defect caught in the first code audit:
  1. Strict Audio Causality (Prefix-Invariance): changing audio AFTER t=10.0s (including
     making a burst started at 9.9s last 0.2s vs 2.0s!) produces BIT-FOR-BIT IDENTICAL
     `is_floor_busy(u)` and speech events for all u <= 10.0s.
  2. Strict Visual Causality (Zero `duration_s` / `in_tail` leak): truncating or extending
     a stream after t=10.0s produces identical decisions and prompts up to t=10.0s.
  3. Different Errors NEVER Merge or Suppress Each Other: Line-1 sign error + Line-2 unit
     error NEVER combine into one commit and NEVER suppress the second error.
  4. Post-Commit Mid-Playback Retraction: after pending is cleared by commit, self-correction
     during active playback triggers `retract_active` and populates `retract_t_s`.
  5. Atomic Draft Expiry & Honest `tts_ready_s`:
       (a) Early commit accounts for remaining TTS time (never fake 0ms).
       (b) Expired (>12s) draft discards BOTH text and audio atomically (no text/audio mismatch).
  6. Continuous Writing Background Recheck vs. Pen-Settle Emission:
       (a) Background recheck fires after 6s while pen moves -> holds silently (`confirm_wait_floor`).
       (b) Emits cleanly once pen settles if anchored ROI untouched; downgrades to recheck if edited!
  7. Reading-Aloud N1 Error vs. N2 Self-Correction & Non-Addressed Speech Routing.
"""


import io
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "omnitutor_seic")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from omnitutor_seic.seic_causal_vad import PCM_RATE, run_strict_causal_vad
from omnitutor_seic.seic_pipeline import run_seic_episode


def _make_frame(lines: List[Tuple[int, int, int, int]]) -> bytes:
    im = Image.new("RGB", (640, 360), (255, 255, 255))
    d = ImageDraw.Draw(im)
    for x0, y0, x1, y1 in lines:
        d.line((x0, y0, x1, y1), fill=(15, 15, 15), width=6)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def _make_fake_pcm_wav(duration_s: float = 3.0, sr: int = 16000) -> bytes:
    n = int(round(duration_s * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    wave = (np.sin(2.0 * np.pi * 440.0 * t) * 4000.0).astype("<i2")
    return wave.tobytes()


def _speech_pcm(total_s: float, intervals: List[Tuple[float, float]]) -> np.ndarray:
    n = int(round(total_s * PCM_RATE))
    pcm = np.zeros(n, dtype=np.int16)
    for s, e in intervals:
        i0 = max(0, int(round(s * PCM_RATE)))
        i1 = min(n, int(round(e * PCM_RATE)))
        t = np.arange(i1 - i0, dtype=np.float32) / float(PCM_RATE)
        pcm[i0:i1] = (np.sin(2.0 * np.pi * 300.0 * t) * 3000.0).astype(np.int16)
    return pcm


def test_1_strict_audio_causality() -> None:
    """Two recordings identical up to t=10.0s (onset at 9.9s, differing ONLY after 10.0s)."""
    pcm_short = _speech_pcm(15.0, [(9.9, 10.2)])  # total 0.3s (< 0.45s ASR filter)
    pcm_long = _speech_pcm(15.0, [(9.9, 12.0)])   # total 2.1s (>= 0.45s ASR filter)
    assert np.array_equal(pcm_short[: int(10.0 * PCM_RATE)], pcm_long[: int(10.0 * PCM_RATE)])

    vad_short = run_strict_causal_vad(pcm_short, tail_silence_s=5.0)
    vad_long = run_strict_causal_vad(pcm_long, tail_silence_s=5.0)

    # Every 0.1s query up to and including t=10.0s MUST match bit-for-bit!
    for step in range(0, 101):
        t = round(step * 0.1, 2)
        assert vad_short.is_floor_busy(t) == vad_long.is_floor_busy(t), f"Future audio leaked at t={t}s!"

    # Also test onset at 9.5s (already triggered before 10.0s): short=0.35s vs long=2.0s
    pcm_a = _speech_pcm(15.0, [(9.5, 9.85)])  # triggers at 9.8s, total 0.35s (<0.45s)
    pcm_b = _speech_pcm(15.0, [(9.5, 11.5)])  # triggers at 9.8s, total 2.0s
    assert np.array_equal(pcm_a[: int(9.85 * PCM_RATE)], pcm_b[: int(9.85 * PCM_RATE)])
    va = run_strict_causal_vad(pcm_a, tail_silence_s=5.0)
    vb = run_strict_causal_vad(pcm_b, tail_silence_s=5.0)
    # At t=9.8s (within identical prefix), BOTH must report busy=True (not retroactively erased!)
    assert va.is_floor_busy(9.8) is True and vb.is_floor_busy(9.8) is True
    assert va.is_floor_busy(9.6) is False and vb.is_floor_busy(9.6) is False  # no backfill!
    print("[PASS] test_1_strict_audio_causality")


def test_2_strict_visual_causality_no_tail_leak() -> None:
    """Episode truncated at 10s vs extended to 18s produces identical prompts & actions <= 10s."""
    f0 = _make_frame([])
    f1 = _make_frame([(100, 80, 260, 80)])
    frames_10 = [f0, f1] + [f1] * 8
    frames_18 = frames_10 + [f1] * 8

    def run_for(frames: List[bytes], total_s: int):
        seen_prompts: List[Tuple[str, str]] = []

        def watch_fn(sys_p: str, user_q: str, imgs: List[bytes]):
            if int(user_q.splitlines()[1].split("：")[1].rstrip("s")) <= 10:
                seen_prompts.append((sys_p[:24], user_q))
            assert "结尾阶段" not in user_q, f"Non-causal tail hint leaked into prompt: {user_q}"
            return {"visibility": "clear", "writing_state": "empty", "crossed_out_or_erased": False, "has_confirmed_error": False, "error_signature": "", "hint_text": ""}, 80.0, {}

        res = run_seic_episode(
            problem_text="2x = 6",
            planned_history=None,
            frames_1fps_jpegs=frames,
            pcm_i16=np.zeros(total_s * PCM_RATE, dtype=np.int16),
            total_stream_secs=total_s,
            tail_silence_s=0.0,
            vlm_watch_fn=watch_fn,
            vlm_dialogue_fn=lambda s, u, seg, imgs: ({}, 0.0, {}),
            tts_fn=None,
        )
        return seen_prompts, [u for u in res["utterances"] if u["emit_t_s"] <= 10.0]

    p10, u10 = run_for(frames_10, 10)
    p18, u18 = run_for(frames_18, 18)
    assert p10 == p18 and u10 == u18, f"Visual causality violated: {p10} != {p18}"
    print("[PASS] test_2_strict_visual_causality_no_tail_leak")


def test_3_different_errors_never_merge() -> None:
    """Line-1 sign error followed by Line-2 unit error must NEVER merge or suppress Error #2."""
    f0 = _make_frame([])
    f_l1 = _make_frame([(80, 60, 220, 60)])
    f_l2 = _make_frame([(80, 60, 220, 60), (320, 220, 520, 220)])
    frames = [f0, f_l1, f_l1, f_l2, f_l2, f_l2, f_l2, f_l2, f_l2, f_l2]

    call_idx = [0]

    def watch_fn(sys_p: str, user_q: str, imgs: List[bytes]):
        call_idx[0] += 1
        if "当前时间：1s" in user_q:
            return {"visibility": "clear", "writing_state": "empty", "crossed_out_or_erased": False, "has_confirmed_error": False, "error_signature": "", "hint_text": ""}, 80.0, {}
        if "当前时间：3s" in user_q:
            # Check #1: flags sign error on line 1
            return {
                "visibility": "clear",
                "writing_state": "completed_step",
                "crossed_out_or_erased": False,
                "student_work": "-2x = 8",
                "verification": "移项符号写反",
                "has_confirmed_error": True,
                "error_signature": "移项负号写反",
                "hint_text": "第一步移项后的负号再检查一下。",
            }, 80.0, {}
        if "当前时间：5s" in user_q:
            # Check #2: suddenly reports a COMPLETELY DIFFERENT error (unit error on line 2)!
            return {
                "visibility": "clear",
                "changed_or_erased": False,
                "student_work": "15 cm",
                "verification": "单位应为 m 而不是 cm",
                "persistence_status": "persists",
                "error_signature": "长度单位写成厘米",
                "hint_text": "最后的单位换算再核对一下，注意米和厘米。",
            }, 80.0, {}
        # Check #3 (recheck of the fresh unit-error candidate at t=7s): confirms unit error persists!
        return {
            "visibility": "clear",
            "changed_or_erased": False,
            "student_work": "15 cm",
            "verification": "单位依然是厘米未换算为米",
            "persistence_status": "persists",
            "error_signature": "长度单位写成厘米",
            "hint_text": "最后的单位换算再核对一下，注意米和厘米。",
        }, 80.0, {}

    res = run_seic_episode(
        problem_text="物理计算题",
        planned_history=None,
        frames_1fps_jpegs=frames,
        pcm_i16=np.zeros(10 * PCM_RATE, dtype=np.int16),
        total_stream_secs=10,
        tail_silence_s=0.0,
        vlm_watch_fn=watch_fn,
        vlm_dialogue_fn=lambda s, u, seg, imgs: ({}, 0.0, {}),
        tts_fn=lambda txt: {"audio_bytes": _make_fake_pcm_wav(1.5), "sample_rate": 16000, "channels": 1, "total_ms": 150.0},
    )
    utts = res["utterances"]
    assert len(utts) == 1, f"Expected 1 commit (for unit error only after 2nd confirm), got {utts}"
    assert utts[0]["target_error_ref"] == "长度单位写成厘米", f"Merged wrong error! Got {utts[0]}"
    assert utts[0]["emit_t_s"] >= 7.0, f"Committed prematurely at t=5s by merging two different errors! {utts[0]}"
    print("[PASS] test_3_different_errors_never_merge")


def test_4_mid_playback_retraction() -> None:
    """After commit clears pending, student crossing out during playback MUST record retract_t_s."""
    f0 = _make_frame([])
    f_err = _make_frame([(100, 80, 260, 80)])
    f_cross = _make_frame([(100, 80, 260, 80), (110, 60, 250, 100), (110, 100, 250, 60)])
    # Error settles at t=2..5 (commits at t=5 with 4.0s audio playing until ~9.1s); student crosses out at t=7!
    frames = [f0, f_err, f_err, f_err, f_err, f_err, f_cross, f_cross, f_cross, f_cross, f_cross]

    def watch_fn(sys_p: str, user_q: str, imgs: List[bytes]):
        if "当前时间：1s" in user_q:
            return {"visibility": "clear", "writing_state": "empty", "crossed_out_or_erased": False, "has_confirmed_error": False, "error_signature": "", "hint_text": ""}, 80.0, {}
        if "当前时间：3s" in user_q:
            return {"visibility": "clear", "writing_state": "completed_step", "crossed_out_or_erased": False, "student_work": "2+3=6", "verification": "2+3应等于5", "has_confirmed_error": True, "error_signature": "加法2+3算成6", "hint_text": "2加3的结果再算一下。"}, 80.0, {}
        if "当前时间：5s" in user_q:
            return {"visibility": "clear", "changed_or_erased": False, "student_work": "2+3=6", "verification": "仍是2+3=6", "persistence_status": "persists", "error_signature": "加法2+3算成6", "hint_text": "2加3的结果再算一下。"}, 80.0, {}
        # At t=7s while audio is still playing: student visibly crossed out the error!
        return {"visibility": "clear", "changed_or_erased": True, "student_work": "2+3=5", "verification": "已划掉并改对", "persistence_status": "corrected", "error_signature": "", "hint_text": ""}, 80.0, {}

    res = run_seic_episode(
        problem_text="计算 2+3",
        planned_history=None,
        frames_1fps_jpegs=frames,
        pcm_i16=np.zeros(11 * PCM_RATE, dtype=np.int16),
        total_stream_secs=11,
        tail_silence_s=0.0,
        vlm_watch_fn=watch_fn,
        vlm_dialogue_fn=lambda s, u, seg, imgs: ({}, 0.0, {}),
        tts_fn=lambda txt: {"audio_bytes": _make_fake_pcm_wav(4.0), "sample_rate": 16000, "channels": 1, "total_ms": 120.0},
    )
    utts = res["utterances"]
    assert len(utts) == 1, f"Expected 1 utterance, got {utts}"
    assert utts[0]["retract_t_s"] is not None, f"Failed to record mid-playback retraction! {utts[0]}"
    assert utts[0]["playback_start_t_s"] < utts[0]["retract_t_s"] < utts[0]["end_t_s"], utts[0]
    assert utts[0]["audible"] is True and utts[0]["audio_duration_s"] == 4.0
    print("[PASS] test_4_mid_playback_retraction", utts[0]["retract_t_s"])


def test_5_atomic_draft_expiry_and_honest_tts_ready() -> None:
    """Verify (a) early commit counts remaining TTS latency and (b) >12s expiry drops both text & audio."""
    f0 = _make_frame([])
    f_err = _make_frame([(100, 80, 260, 80)])

    # (a) Slow pre-synth TTS (3000ms started at t=3.1 -> ready at t=6.1s), commit at t=5.1s -> remaining=1000ms!
    frames_a = [f0, f_err, f_err, f_err, f_err, f_err, f_err]
    tts_calls_a: List[str] = []

    def tts_a(txt: str):
        tts_calls_a.append(txt)
        return {"audio_bytes": _make_fake_pcm_wav(2.0), "sample_rate": 16000, "channels": 1, "total_ms": 3000.0}

    def watch_a(sys_p: str, user_q: str, imgs: List[bytes]):
        if "当前时间：1s" in user_q:
            return {"visibility": "clear", "writing_state": "empty", "crossed_out_or_erased": False, "has_confirmed_error": False, "error_signature": "", "hint_text": ""}, 100.0, {}
        if "当前时间：3s" in user_q:
            return {"visibility": "clear", "writing_state": "completed_step", "crossed_out_or_erased": False, "student_work": "x=9", "verification": "x应为3", "has_confirmed_error": True, "error_signature": "x算成9", "hint_text": "草稿旧提示"}, 100.0, {}
        return {"visibility": "clear", "changed_or_erased": False, "student_work": "x=9", "verification": "仍是x=9", "persistence_status": "persists", "error_signature": "x算成9", "hint_text": "草稿新提示"}, 100.0, {}

    res_a = run_seic_episode(
        problem_text="3x = 9",
        planned_history=None,
        frames_1fps_jpegs=frames_a,
        pcm_i16=np.zeros(7 * PCM_RATE, dtype=np.int16),
        total_stream_secs=7,
        tail_silence_s=0.0,
        vlm_watch_fn=watch_a,
        vlm_dialogue_fn=lambda s, u, seg, imgs: ({}, 0.0, {}),
        tts_fn=tts_a,
    )
    u_a = res_a["utterances"][0]
    assert u_a["speculative_hit"] is True
    assert u_a["text"] == "草稿旧提示" and tts_calls_a == ["草稿旧提示"]
    # Decision at 5.1s, draft ready at 6.1s -> remaining_tts_ms MUST be ~1000ms, NOT 0ms!
    assert abs(u_a["remaining_tts_ms"] - 1000.0) < 5.0, f"Fake 0ms wait detected: {u_a}"

    # (b) Draft staged at t=3s, hand occludes until t=17s (>12s expired!) -> must synthesize FRESH text+audio!
    frames_b = [f0] + [f_err] * 19
    tts_calls_b: List[str] = []

    def tts_b(txt: str):
        tts_calls_b.append(txt)
        return {"audio_bytes": _make_fake_pcm_wav(2.0), "sample_rate": 16000, "channels": 1, "total_ms": 200.0}

    def watch_b(sys_p: str, user_q: str, imgs: List[bytes]):
        t_cur = int(user_q.splitlines()[1].split("：")[1].rstrip("s"))
        if t_cur == 1:
            return {"visibility": "clear", "writing_state": "empty", "crossed_out_or_erased": False, "has_confirmed_error": False, "error_signature": "", "hint_text": ""}, 100.0, {}
        if t_cur == 3:
            return {"visibility": "clear", "writing_state": "completed_step", "crossed_out_or_erased": False, "student_work": "x=9", "verification": "x应为3", "has_confirmed_error": True, "error_signature": "x算成9", "hint_text": "过期旧提示"}, 100.0, {}
        if t_cur < 17:
            return {"visibility": "occluded", "changed_or_erased": False, "student_work": "", "verification": "被手遮挡", "persistence_status": "uncertain", "error_signature": "", "hint_text": ""}, 100.0, {}
        return {"visibility": "clear", "changed_or_erased": False, "student_work": "x=9", "verification": "依然错", "persistence_status": "persists", "error_signature": "x算成9", "hint_text": "最新精确提示"}, 100.0, {}

    res_b = run_seic_episode(
        problem_text="3x = 9",
        planned_history=None,
        frames_1fps_jpegs=frames_b,
        pcm_i16=np.zeros(20 * PCM_RATE, dtype=np.int16),
        total_stream_secs=20,
        tail_silence_s=0.0,
        vlm_watch_fn=watch_b,
        vlm_dialogue_fn=lambda s, u, seg, imgs: ({}, 0.0, {}),
        tts_fn=tts_b,
    )
    u_b = res_b["utterances"][0]
    assert u_b["speculative_hit"] is False, f"Expired >12s draft reused stale audio! {u_b}"
    assert u_b["text"] == "最新精确提示" and tts_calls_b[-1] == "最新精确提示", (u_b, tts_calls_b)
    print("[PASS] test_5_atomic_draft_expiry_and_honest_tts_ready")


def test_6_bg_recheck_during_continuous_writing_defers_speech() -> None:
    """Continuous writing triggers silent bg recheck at +6s, but speaking STILL waits for pen settle."""
    f0 = _make_frame([])
    f_l1 = _make_frame([(80, 60, 240, 60)])
    # Continuous writing on line 2 (bottom) from t=4..11, then pen settles at t=12..14!
    frames = [f0, f_l1, f_l1]  # t=1,2,3 (settles at t=3 -> Check #1)
    for k in range(1, 9):  # t=4..11 moving on bottom line (never touching top error ROI!)
        frames.append(_make_frame([(80, 60, 240, 60), (80, 260, 80 + k * 55, 260)]))
    frames.extend([frames[-1], frames[-1], frames[-1]])  # t=12,13,14 pen settled!

    recheck_times: List[int] = []

    def watch_fn(sys_p: str, user_q: str, imgs: List[bytes]):
        t_cur = int(user_q.splitlines()[1].split("：")[1].rstrip("s"))
        if t_cur == 1:
            return {"visibility": "clear", "writing_state": "empty", "crossed_out_or_erased": False, "has_confirmed_error": False, "error_signature": "", "hint_text": ""}, 80.0, {}
        if t_cur == 3:
            return {"visibility": "clear", "writing_state": "completed_step", "crossed_out_or_erased": False, "student_work": "2x=-6", "verification": "符号错", "has_confirmed_error": True, "error_signature": "第一行符号错", "hint_text": "第一行符号再看一下。"}, 80.0, {}
        recheck_times.append(t_cur)
        return {"visibility": "clear", "changed_or_erased": False, "student_work": "2x=-6", "verification": "第一行符号仍错", "persistence_status": "persists", "error_signature": "第一行符号错", "hint_text": "第一行符号再看一下。"}, 80.0, {}

    res = run_seic_episode(
        problem_text="2x = 6",
        planned_history=None,
        frames_1fps_jpegs=frames,
        pcm_i16=np.zeros(len(frames) * PCM_RATE, dtype=np.int16),
        total_stream_secs=len(frames),
        tail_silence_s=0.0,
        vlm_watch_fn=watch_fn,
        vlm_dialogue_fn=lambda s, u, seg, imgs: ({}, 0.0, {}),
        tts_fn=lambda txt: {"audio_bytes": _make_fake_pcm_wav(1.5), "sample_rate": 16000, "channels": 1, "total_ms": 150.0},
        bg_recheck_timeout_s=6.0,
    )
    assert recheck_times == [9], f"Expected single background recheck at t=9s (+6s), got {recheck_times}"
    utts = res["utterances"]
    assert len(utts) == 1, f"Expected 1 deferred commit, got {utts}"
    # Pen moved through t=11; settled at t=12 -> MUST emit at t=12 (NEVER interrupt during t=4..11!)
    assert utts[0]["emit_t_s"] == 12.0, f"Interrupted while pen was moving! {utts[0]}"
    assert utts[0]["speculative_hit"] is True
    print("[PASS] test_6_bg_recheck_during_continuous_writing_defers_speech")


def test_8_floor_flush_downgrades_when_anchored_roi_edited() -> None:
    """If student edits inside anchored ROI after bg confirmation, MUST NOT auto-commit!"""
    f0 = _make_frame([])
    f_l1 = _make_frame([(80, 60, 240, 60)])
    frames = [f0, f_l1, f_l1]  # t=1,2,3 -> Check #1
    for k in range(1, 8):  # t=4..10 continuous writing on bottom line -> bg recheck at t=9 confirms
        frames.append(_make_frame([(80, 60, 240, 60), (80, 260, 80 + k * 55, 260)]))
    # At t=11 student goes BACK UP and crosses out line 1 (top ROI!), then settles at t=12..14
    f_fixed = _make_frame([(80, 60, 240, 60), (90, 45, 230, 75), (90, 75, 230, 45), (80, 260, 465, 260)])
    frames.extend([f_fixed, f_fixed, f_fixed, f_fixed])

    def watch_fn(sys_p: str, user_q: str, imgs: List[bytes]):
        t_cur = int(user_q.splitlines()[1].split("：")[1].rstrip("s"))
        if t_cur == 1:
            return {"visibility": "clear", "writing_state": "empty", "crossed_out_or_erased": False, "has_confirmed_error": False, "error_signature": "", "hint_text": ""}, 80.0, {}
        if t_cur == 3:
            return {"visibility": "clear", "writing_state": "completed_step", "crossed_out_or_erased": False, "student_work": "2x=-6", "verification": "符号错", "has_confirmed_error": True, "error_signature": "第一行符号错", "hint_text": "第一行符号再看一下。"}, 80.0, {}
        if t_cur == 9:
            return {"visibility": "clear", "changed_or_erased": False, "student_work": "2x=-6", "verification": "第一行符号仍错", "persistence_status": "persists", "error_signature": "第一行符号错", "hint_text": "第一行符号再看一下。"}, 80.0, {}
        # After downgrade to CANDIDATE because top ROI changed -> recheck sees student crossed it out!
        return {"visibility": "clear", "changed_or_erased": True, "student_work": "2x=6", "verification": "已划改正确", "persistence_status": "corrected", "error_signature": "", "hint_text": ""}, 80.0, {}

    res = run_seic_episode(
        problem_text="2x = 6",
        planned_history=None,
        frames_1fps_jpegs=frames,
        pcm_i16=np.zeros(len(frames) * PCM_RATE, dtype=np.int16),
        total_stream_secs=len(frames),
        tail_silence_s=0.0,
        vlm_watch_fn=watch_fn,
        vlm_dialogue_fn=lambda s, u, seg, imgs: ({}, 0.0, {}),
        tts_fn=lambda txt: {"audio_bytes": _make_fake_pcm_wav(1.5), "sample_rate": 16000, "channels": 1, "total_ms": 150.0},
        bg_recheck_timeout_s=6.0,
    )
    assert len(res["utterances"]) == 0, f"Auto-committed despite ROI edit! {res['utterances']}"
    print("[PASS] test_8_floor_flush_downgrades_when_anchored_roi_edited")


def test_9_no_tts_honest_audible_false() -> None:
    """When tts_fn is None, MUST record audible=False, audio_wav=None (zero fabrication)."""
    f0 = _make_frame([])
    f_err = _make_frame([(100, 80, 260, 80)])
    frames = [f0, f_err, f_err, f_err, f_err, f_err, f_err]

    def watch_fn(sys_p: str, user_q: str, imgs: List[bytes]):
        t_cur = int(user_q.splitlines()[1].split("：")[1].rstrip("s"))
        if t_cur == 1:
            return {"visibility": "clear", "writing_state": "empty", "crossed_out_or_erased": False, "has_confirmed_error": False, "error_signature": "", "hint_text": ""}, 80.0, {}
        if t_cur == 3:
            return {"visibility": "clear", "writing_state": "completed_step", "crossed_out_or_erased": False, "student_work": "x=9", "verification": "应为3", "has_confirmed_error": True, "error_signature": "x算成9", "hint_text": "再算一下 x。"}, 80.0, {}
        return {"visibility": "clear", "changed_or_erased": False, "student_work": "x=9", "verification": "仍是9", "persistence_status": "persists", "error_signature": "x算成9", "hint_text": "再算一下 x。"}, 80.0, {}

    res = run_seic_episode(
        problem_text="3x = 9",
        planned_history=None,
        frames_1fps_jpegs=frames,
        pcm_i16=np.zeros(len(frames) * PCM_RATE, dtype=np.int16),
        total_stream_secs=len(frames),
        tail_silence_s=0.0,
        vlm_watch_fn=watch_fn,
        vlm_dialogue_fn=lambda s, u, seg, imgs: ({}, 0.0, {}),
        tts_fn=None,
    )
    u = res["utterances"][0]
    assert u["audible"] is False and u["audio_wav"] is None and u["audio_duration_s"] is None
    print("[PASS] test_9_no_tts_honest_audible_false")


def test_7_reading_aloud_error_vs_self_correction() -> None:
    """Uncorrected reading-aloud error speaks; self-corrected reading-aloud stays silent."""
    f0 = _make_frame([])
    frames = [f0] * 10
    pcm = _speech_pcm(10.0, [(1.0, 4.0)])  # causal endpoint fires around t=4.8s

    def run_case(route_out: Dict[str, Any]):
        return run_seic_episode(
            problem_text="Read aloud: The experiment lasted three weeks.",
            planned_history=None,
            frames_1fps_jpegs=frames,
            pcm_i16=pcm,
            total_stream_secs=10,
            tail_silence_s=0.0,
            vlm_watch_fn=lambda s, u, imgs: ({"visibility": "clear", "writing_state": "empty", "crossed_out_or_erased": False, "has_confirmed_error": False, "error_signature": "", "hint_text": ""}, 50.0, {}),
            vlm_dialogue_fn=lambda s, u, seg, imgs: (route_out, 100.0, {}),
            tts_fn=lambda txt: {"audio_bytes": _make_fake_pcm_wav(1.5), "sample_rate": 16000, "channels": 1, "total_ms": 120.0},
        )

    # N1 reading substitution (R147): weeks -> days, uncorrected -> MUST respond
    res_n1 = run_case({"addressed_to_ai": False, "speech_kind": "reading_aloud", "reading_error_detected": True, "action": "respond", "text": "第一句的 weeks 读成了 days，对照原文再读一遍。"})
    assert len(res_n1["utterances"]) == 1 and res_n1["utterances"][0]["source"] == "dialogue:reading_aloud"

    # N2 reading self-correction (R148): student caught & re-read -> MUST stay silent
    res_n2 = run_case({"addressed_to_ai": False, "speech_kind": "reading_aloud", "reading_error_detected": False, "action": "silence", "text": ""})
    assert len(res_n2["utterances"]) == 0

    # N4 self-talk -> MUST stay silent even if text accidentally non-empty
    res_n4 = run_case({"addressed_to_ai": False, "speech_kind": "self_talk", "reading_error_detected": False, "action": "respond", "text": "不应该说"})
    assert len(res_n4["utterances"]) == 0
    print("[PASS] test_7_reading_aloud_error_vs_self_correction")


def test_10_conformal_risk_control_theorem1() -> None:
    """Verify Theorem 1 exact monotonicity, tie-safe conservatism, and finite-sample FIR bound under AR(1) correlation."""
    from seic_conformal import (
        calibrate_conformal_threshold,
        compute_episode_forbidden_peak,
        evaluate_episode_under_threshold,
    )

    # 1. Exact tie-safe conservatism & boundary exactness without float-tolerance slack
    assert calibrate_conformal_threshold([0.2], 0.49999999999975) == 1.000001
    assert 0.2 < calibrate_conformal_threshold([0.2], 0.5) < 0.21
    tied_peaks = [0.2] * 50 + [0.8] * 50
    lam_05 = calibrate_conformal_threshold(tied_peaks, 0.05)
    assert lam_05 > 0.8, f"Expected conservative lam > 0.8 for tied peaks at alpha=0.05, got {lam_05}"
    assert (1 + sum(1 for v in tied_peaks if v >= lam_05)) / (len(tied_peaks) + 1) <= 0.05

    # 2. 1,000 strongly autocorrelated (rho=0.92) synthetic episodes violating frame independence
    rng = np.random.default_rng(12345)
    episodes = []
    for i in range(1000):
        nt = ("N0", "N1", "N2", "N3", "N4", "N5")[i % 6]
        T = 25
        # Strongly correlated AR(1) latent trajectory
        z = np.zeros(T, dtype=np.float64)
        z[0] = rng.normal(-1.2, 0.8)
        for t in range(1, T):
            z[t] = 0.92 * z[t - 1] + rng.normal(0.0, 0.35)
        if nt in ("N1", "N3", "N5"):
            z[15:] += 2.2
        scores = 1.0 / (1.0 + np.exp(-z))
        step_scores = [(float(t + 1), float(scores[t])) for t in range(T)]
        gold = {
            "interaction_type": nt,
            "media_duration_s": 20.0,
            "tail_grace_s": 5.0,
            "timestamps_s": {"error_stable_t_s": 15.0, "question_end": 15.0},
        }
        episodes.append({"step_scores": step_scores, "gold": gold})

    # Monotonicity check on sample episode
    ep0 = episodes[0]
    losses = [1 if evaluate_episode_under_threshold(ep0["step_scores"], ep0["gold"], l)["false_interruption"] else 0 for l in np.linspace(0.0, 1.0, 51)]
    assert all(losses[j] >= losses[j + 1] for j in range(len(losses) - 1)), "Loss must be monotone non-increasing in lambda!"

    cal = episodes[:500]
    tst = episodes[500:]
    cal_peaks = [compute_episode_forbidden_peak(e["step_scores"], e["gold"]) for e in cal]
    for alpha in (0.05, 0.10, 0.20):
        lam = calibrate_conformal_threshold(cal_peaks, alpha)
        tst_firs = [
            1.0 if evaluate_episode_under_threshold(e["step_scores"], e["gold"], lam)["false_interruption"] else 0.0
            for e in tst
        ]
        emp_fir = float(np.mean(tst_firs))
        assert emp_fir <= alpha + 0.035, f"Theorem 1 violated at alpha={alpha}: emp_fir={emp_fir:.4f}"
    print("[PASS] test_10_conformal_risk_control_theorem1")


def test_11_seic_gate_strict_causality_and_no_leakage() -> None:
    """Verify SEIC-Gate online==offline equivalence, zero future leakage, param budget, and group-disjoint CV."""
    import torch
    from seic_gate_model import (
        CausalFeatureTransform,
        CausalInterventionGate,
        EncodedEpisode,
        causal_counterfactual_augment,
        compute_problem_group_id,
    )
    from seic_gate_train import make_stratified_group_folds

    torch.manual_seed(7)
    gate = CausalInterventionGate(in_dim=140, hidden_dim=96, num_layers=2, dropout=0.15)
    gate.eval()
    n_params = gate.num_parameters()
    assert 80_000 <= n_params <= 200_000, f"Unexpected param count: {n_params}"

    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 1.0, size=(20, 140)).astype(np.float32)

    # 1. Exact equivalence between batch forward and step_online
    with torch.no_grad():
        logits_batch, _ = gate(torch.from_numpy(x).unsqueeze(0))
        probs_batch = torch.softmax(logits_batch[0], dim=-1).numpy()

    h = None
    probs_online = []
    for t in range(20):
        p_t, s_t, h = gate.step_online(x[t], h)
        assert abs(s_t - (1.0 - float(p_t[0]))) < 1e-6
        probs_online.append(p_t)
    probs_online = np.stack(probs_online, axis=0)
    assert float(np.max(np.abs(probs_batch - probs_online))) < 1e-5, "Online/offline mismatch!"

    # 2. Strict causality: mutating future frames t >= 10 must leave t < 10 bit-identical
    x_mut = x.copy()
    x_mut[10:] = rng.normal(5.0, 3.0, size=(10, 140)).astype(np.float32)
    with torch.no_grad():
        logits_mut, _ = gate(torch.from_numpy(x_mut).unsqueeze(0))
        probs_mut = torch.softmax(logits_mut[0], dim=-1).numpy()
    prefix_diff = float(np.max(np.abs(probs_batch[:10] - probs_mut[:10])))
    assert prefix_diff < 1e-6, f"Future leakage detected in CausalInterventionGate: diff={prefix_diff}"

    # 3. Train-fold-only PCA + problem-deduplicated group folds (zero leakage)
    tr = CausalFeatureTransform(pca_dim=32).fit([rng.normal(size=(40, 64))], [rng.normal(size=(40, 6))])
    out_seq = tr.transform_sequence(rng.normal(size=(10, 64)), rng.normal(size=(10, 6)), np.zeros((10, 6)))
    assert out_seq.shape == (10, 44)

    mock_recs = []
    for i in range(30):
        # Pairs of clips share the exact same problem_text
        prob = f"Solve 2x + {i // 2} = 10"
        mock_recs.append(
            {
                "recording_id": f"R{i:02d}",
                "group_id": compute_problem_group_id({"problem_text": prob}),
                "interaction_type": ("N0", "N1", "N2", "N3", "N4", "N5")[i % 6],
            }
        )
    folds = make_stratified_group_folds(mock_recs, n_folds=5, seed=42)
    fold_groups = [{mock_recs[i]["group_id"] for i in f} for f in folds]
    for a in range(5):
        for b in range(a + 1, 5):
            assert fold_groups[a].isdisjoint(fold_groups[b]), "Same problem leaked across folds!"

    # 4. Counterfactual augmentation stays strictly causal and preserves original episodes
    ep_n0 = EncodedEpisode("R1", "g1", "math", "N0", x[:8], np.arange(1, 9, dtype=np.float32), np.zeros(8, dtype=np.int64), np.ones(8, dtype=np.float32), np.zeros(8, dtype=np.float32), {})
    ep_n1 = EncodedEpisode("R2", "g2", "math", "N1", x[:12], np.arange(1, 13, dtype=np.float32), np.array([0]*7 + [1]*5, dtype=np.int64), np.array([1]*7 + [0]*5, dtype=np.float32), np.array([0]*7 + [1]*5, dtype=np.float32), {})
    aug = causal_counterfactual_augment([ep_n0, ep_n1], seed=42)
    assert len(aug) == 4  # 2 original + 1 prefix_quiet + 1 delayed_shift
    prefix_aug = [e for e in aug if "prefix_quiet" in e.recording_id][0]
    assert len(prefix_aug.x) == 7 and int(prefix_aug.labels.max()) == 0
    print("[PASS] test_11_seic_gate_strict_causality_and_no_leakage")


def test_12_persistence_logprob_and_conformal_threshold_gating() -> None:
    """Verify 3-way persistence_status logit extraction and conformal_threshold gating inside seic_pipeline."""
    from types import SimpleNamespace
    import torch
    from eval.seic_pipeline import extract_persistence_score
    from eval.telemetry import extract_generate_token_telemetry

    class _MockTok:
        def __init__(self):
            self.vocab = ['"persistence_status":', ' "', 'persists', 'corrected', 'uncertain', '"}']
        def encode(self, s, add_special_tokens=False):
            for idx, tok in enumerate(self.vocab):
                if s == tok:
                    return [idx]
            return []
        def decode(self, ids, skip_special_tokens=False):
            return "".join(self.vocab[i] for i in ids)

    tok = _MockTok()
    # Logits strongly favoring "persists" (id=2) vs "corrected" (id=3) and "uncertain" (id=4)
    sc0 = torch.tensor([[5.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    sc1 = torch.tensor([[0.0, 5.0, 0.0, 0.0, 0.0, 0.0]])
    sc2_pers = torch.tensor([[-5.0, -5.0, 6.0, 2.0, 1.0, -5.0]])  # prob_persists ~ 0.976
    sc3 = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 5.0]])
    gen_out = SimpleNamespace(
        sequences=torch.tensor([[0, 1, 2, 5]]),
        scores=(sc0, sc1, sc2_pers, sc3),
    )
    telem = extract_generate_token_telemetry(gen_out, prompt_len=0, tokenizer=tok)
    ps = telem["decision_logits"]["persistence_status"]
    assert ps["prob_persists"] > 0.95 and ps["prob_corrected"] < 0.05
    score_val = extract_persistence_score({"persistence_status": "persists"}, {"token_telemetry": telem})
    assert abs(score_val - ps["prob_persists"]) < 1e-6

    # Pipeline conformal threshold test: score 0.65 suppressed under lambda=0.80, 0.92 fires under lambda=0.80
    f0 = _make_frame([])
    f_err = _make_frame([(20, 60, 140, 82)])
    frames = [f0] + [f_err] * 14
    pcm = np.zeros(len(frames) * PCM_RATE, dtype=np.int16)

    def _run_with_prob(p_pers: float, lam: float):
        calls = {"n": 0}
        def watch_fn(s, u, imgs):
            calls["n"] += 1
            if calls["n"] == 1:
                return (
                    {
                        "visibility": "clear",
                        "writing_state": "completed_step",
                        "crossed_out_or_erased": False,
                        "has_confirmed_error": True,
                        "error_signature": "3x=7",
                        "error_location": "line 1",
                        "hint_text": "检查系数。",
                    },
                    60.0,
                    {},
                )
            return (
                {
                    "visibility": "clear",
                    "persistence_status": "persists",
                    "same_error_as_previous": True,
                    "error_signature": "3x=7",
                    "confidence": int(round(p_pers * 100)),
                    "hint_text": "检查系数。",
                },
                60.0,
                {"token_telemetry": {"decision_logits": {"persistence_status": {"prob_persists": p_pers}}}},
            )

        return run_seic_episode(
            problem_text="3x = 9",
            planned_history=None,
            frames_1fps_jpegs=frames,
            pcm_i16=pcm,
            total_stream_secs=len(frames),
            tail_silence_s=0.0,
            vlm_watch_fn=watch_fn,
            vlm_dialogue_fn=lambda s, u, seg, imgs: ({}, 0.0, {}),
            tts_fn=lambda txt: {"audio_bytes": _make_fake_pcm_wav(1.5), "sample_rate": 16000, "channels": 1, "total_ms": 100.0},
            conformal_threshold=lam,
        )

    r_sup = _run_with_prob(0.65, 0.80)
    assert len(r_sup["utterances"]) == 0, f"Expected suppression at 0.65 < 0.80, got {r_sup['utterances']}"
    assert len(r_sup["step_scores"]) >= 1 and abs(r_sup["step_scores"][0][1] - 0.65) < 1e-6

    r_fire = _run_with_prob(0.92, 0.80)
    assert len(r_fire["utterances"]) == 1, f"Expected firing at 0.92 >= 0.80, got {r_fire['utterances']}"
    assert r_fire["utterances"][0]["audible"] is True
    print("[PASS] test_12_persistence_logprob_and_conformal_threshold_gating")


import unittest


class TestSEICInvariants(unittest.TestCase):
    def test_01_strict_audio_causality(self) -> None:
        test_1_strict_audio_causality()

    def test_02_strict_visual_causality_no_tail_leak(self) -> None:
        test_2_strict_visual_causality_no_tail_leak()

    def test_03_different_errors_never_merge(self) -> None:
        test_3_different_errors_never_merge()

    def test_04_mid_playback_retraction(self) -> None:
        test_4_mid_playback_retraction()

    def test_05_atomic_draft_expiry_and_honest_tts_ready(self) -> None:
        test_5_atomic_draft_expiry_and_honest_tts_ready()

    def test_06_bg_recheck_during_continuous_writing_defers_speech(self) -> None:
        test_6_bg_recheck_during_continuous_writing_defers_speech()

    def test_07_reading_aloud_error_vs_self_correction(self) -> None:
        test_7_reading_aloud_error_vs_self_correction()

    def test_08_floor_flush_downgrades_when_anchored_roi_edited(self) -> None:
        test_8_floor_flush_downgrades_when_anchored_roi_edited()

    def test_09_no_tts_honest_audible_false(self) -> None:
        test_9_no_tts_honest_audible_false()

    def test_10_conformal_risk_control_theorem1(self) -> None:
        test_10_conformal_risk_control_theorem1()

    def test_11_seic_gate_strict_causality_and_no_leakage(self) -> None:
        test_11_seic_gate_strict_causality_and_no_leakage()

    def test_12_persistence_logprob_and_conformal_threshold_gating(self) -> None:
        test_12_persistence_logprob_and_conformal_threshold_gating()


if __name__ == "__main__":
    unittest.main(verbosity=2)
