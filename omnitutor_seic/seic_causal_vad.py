"""Strictly Frame-Causal Voice Activity Detector & Audio Floor Gate for OmniTutor-SEIC.

Causality Contract (Prefix-Invariance):
  For any time t and any two audio streams pcm_A, pcm_B whose samples in [0, t] are
  identical, at every query time u <= t:
    1. `stream_A.is_floor_busy(u) == stream_B.is_floor_busy(u)`
    2. All speech-end events with `end_detect_t_s <= t` are identical (timestamps & PCM).

How this is guaranteed mathematically:
  - Processes 16 kHz mono int16 PCM strictly left-to-right in 100 ms frames.
  - Noise floor initializes ONLY from frame 0 (never peeking at future frames).
  - Speech onset activates AT frame i after 3 consecutive above-threshold frames (300 ms);
    it NEVER backfills floor_busy into past frames i-2, i-1.
  - Floor-busy state is recorded per frame as `in_speech` plus causal hangover (1.2 s)
    and NEVER retroactively erased even if the speech burst later ends up shorter than
    the ASR minimum-duration filter (0.45 s).
  - Tail silence is modeled by appending literal zero-PCM silence rather than using
    knowledge of clip `duration_s`.
"""
from __future__ import annotations


import math
from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np

PCM_RATE = 16000
FRAME_MS = 100
FRAME_LEN = PCM_RATE // 10  # 1600 samples = 100 ms


@dataclass
class CausalVADStream:
    """Precomputed strictly causal frame timeline for deterministic online replay."""

    frame_busy: List[bool]  # frame_busy[i] is observable at t = (i + 1) * 0.1 s
    speech_events: List[Dict[str, Any]]  # fired at exact causal `end_detect_t_s`

    def is_floor_busy(self, t_s: float) -> bool:
        """Return causal audio-floor-busy state observable at time `t_s` (using ONLY <= t_s)."""
        if not self.frame_busy or t_s <= 0.0:
            return False
        # Frame i finishes at (i + 1) * 0.1 s; find latest completed frame at or before t_s.
        idx = int(math.floor(float(t_s) * 10.0 + 1e-9)) - 1
        if idx < 0:
            return False
        if idx >= len(self.frame_busy):
            return bool(self.frame_busy[-1])
        return bool(self.frame_busy[idx])


def run_strict_causal_vad(
    pcm_i16: np.ndarray,
    *,
    tail_silence_s: float = 0.0,
    hangover_s: float = 1.2,
    onset_frames: int = 3,
    silence_endpoint_frames: int = 8,
    min_asr_speech_s: float = 0.45,
    max_utterance_s: float = 14.0,
) -> CausalVADStream:
    """Run strictly frame-causal VAD over 16 kHz mono int16 PCM plus optional tail silence."""
    pcm = np.asarray(pcm_i16, dtype=np.int16).reshape(-1)
    if tail_silence_s > 0.0:
        pad_n = int(round(float(tail_silence_s) * PCM_RATE))
        if pad_n > 0:
            pcm = np.concatenate([pcm, np.zeros(pad_n, dtype=np.int16)])

    n_frames = len(pcm) // FRAME_LEN
    if n_frames <= 0:
        return CausalVADStream(frame_busy=[], speech_events=[])

    # Causal baseline noise floor: initialized strictly on frame 0 (zero lookahead)
    seg0 = pcm[:FRAME_LEN].astype(np.float32)
    rms0 = float(np.sqrt(np.mean(np.square(seg0))))
    noise_floor = min(rms0, 220.0)

    hangover_frames = max(0, int(round(hangover_s * 10.0)))
    in_speech = False
    consec_above = 0
    consec_below = 0
    seg_onset_frame = 0
    busy_cooldown_frames = 0

    frame_busy: List[bool] = []
    speech_events: List[Dict[str, Any]] = []

    for i in range(n_frames):
        seg = pcm[i * FRAME_LEN : (i + 1) * FRAME_LEN].astype(np.float32)
        rms = float(np.sqrt(np.mean(np.square(seg))))
        thresh = max(260.0, noise_floor * 2.8)

        if not in_speech:
            if rms >= thresh:
                consec_above += 1
                if consec_above >= onset_frames:
                    in_speech = True
                    # PCM slice includes the onset frames (already in the past at frame i),
                    # while floor-busy activates strictly starting AT frame i (never backfilled).
                    seg_onset_frame = max(0, i - (onset_frames - 1))
                    consec_below = 0
            else:
                consec_above = 0
                noise_floor = 0.9 * noise_floor + 0.1 * min(rms, 300.0)
        else:
            if rms < thresh * 0.85:
                consec_below += 1
                if consec_below >= silence_endpoint_frames:
                    speech_end_frame = i - (silence_endpoint_frames - 1)
                    dur_s = (speech_end_frame - seg_onset_frame) * 0.1
                    end_detect_t_s = round((i + 1) * 0.1, 2)
                    if dur_s >= min_asr_speech_s:
                        # Strictly causal PCM window: ends no later than frame i+1
                        s_i = max(0, (seg_onset_frame - 3) * FRAME_LEN)
                        e_i = min((i + 1) * FRAME_LEN, (speech_end_frame + 2) * FRAME_LEN)
                        max_samples = int(round(max_utterance_s * PCM_RATE))
                        if e_i - s_i > max_samples:
                            s_i = e_i - max_samples
                        speech_events.append(
                            {
                                "start_s": round(seg_onset_frame * 0.1, 2),
                                "speech_end_s": round(speech_end_frame * 0.1, 2),
                                "end_s": end_detect_t_s,  # backward-compatible alias
                                "end_detect_t_s": end_detect_t_s,
                                "pcm_bytes": pcm[s_i:e_i].astype("<i2").tobytes(),
                            }
                        )
                    in_speech = False
                    consec_above = 0
                    consec_below = 0
            else:
                consec_below = 0

        # Causal floor-busy update AT frame i (never backfilled, never retroactively deleted)
        if in_speech:
            busy_cooldown_frames = hangover_frames
            frame_busy.append(True)
        elif busy_cooldown_frames > 0:
            busy_cooldown_frames -= 1
            frame_busy.append(True)
        else:
            frame_busy.append(False)

    return CausalVADStream(frame_busy=frame_busy, speech_events=speech_events)
