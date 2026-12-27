"""OmniTutor-SEIC Final Unified Control Core (Single Source of Truth).

Core Scientific Principle: Hypothesis-Anchored Error Persistence Tracking
  Separates three distinct real-time decisions:
    1. WHERE & WHEN TO LOOK (`SparseInkTracker` + `StrokeDiffROI`):
       Illumination-normalized patch ink tracking rejects camera shake, waits for pen
       settling on newly written strokes, and anchors a zoomed ROI crop on the suspect step.
    2. WHETHER THE SAME ERROR PERSISTS (`ErrorHypothesisTracker`):
       Replaces naive independent-probability formulas with explicit per-hypothesis
       before-vs-after tracking:
         - Check #1 (Discovery): anchors ROI box + cropped snapshot (`t1`) + student work +
           error signature, and starts an atomic speculative TTS draft as a pure latency
           optimization.
         - Check #2 (Anchored Persistence Recheck): compares `[t1 anchored crop, t2 anchored
           crop]` neutrally -> `persists` | `corrected` | `uncertain`.
         - Different errors NEVER merge into one confirmation and NEVER suppress each other.
         - During sustained continuous writing, a pre-registered background recheck timeout
           (`bg_recheck_timeout_s = 6.0`) permits silent verification of the anchored error,
           while speech emission STILL strictly waits for pen settling & free audio floor.
    3. WHEN TO SPEAK OR RETRACT (`ActiveSpokenError` + `SpeculativeDraftBuffer`):
       - Tracks active spoken utterances independently from pending candidates so visual
         self-correction during audio playback cleanly records `retract_t_s`.
       - Binds `(hypothesis_id, error_signature, hint_text, epoch, created_s, tts_ready_s,
         tts_result)` atomically so text and audio can never mismatch and remaining TTS wait
         is accounted for honestly.
"""
from __future__ import annotations


import io
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from PIL import Image, ImageDraw

# Pure-CPU low-res tracking grid (< 2ms/frame)
MAX_TRACK_EDGE = 256
GRID_ROWS = 8
GRID_COLS = 12
INK_PIXEL_THRESH = 22.0


def _decode_gray_array(jpeg_bytes: bytes, max_edge: int = MAX_TRACK_EDGE) -> Optional[np.ndarray]:
    if not jpeg_bytes or len(jpeg_bytes) < 16:
        return None
    try:
        with Image.open(io.BytesIO(jpeg_bytes)) as im:
            gray = im.convert("L")
            w, h = gray.size
            if w <= 0 or h <= 0:
                return None
            scale = min(1.0, float(max_edge) / float(max(w, h)))
            nw = max(24, int(round(w * scale)))
            nh = max(24, int(round(h * scale)))
            return np.asarray(gray.resize((nw, nh), Image.Resampling.BILINEAR), dtype=np.float32)
    except Exception:
        return None


def _patch_ink_stats(
    diff_arr: np.ndarray, ink_thresh: float = INK_PIXEL_THRESH
) -> Tuple[float, float, float, Optional[Tuple[float, float, float, float]]]:
    """Return (global_ratio, max_patch_ratio, active_patch_frac, padded_roi_box)."""
    h, w = diff_arr.shape
    mask = (diff_arr >= ink_thresh).astype(np.float32)
    global_ratio = float(mask.mean())

    max_patch = 0.0
    active_boxes = []
    for r in range(GRID_ROWS):
        y0 = int(r * h / GRID_ROWS)
        y1 = max(y0 + 1, int((r + 1) * h / GRID_ROWS))
        for c in range(GRID_COLS):
            x0 = int(c * w / GRID_COLS)
            x1 = max(x0 + 1, int((c + 1) * w / GRID_COLS))
            ratio = float(mask[y0:y1, x0:x1].mean())
            if ratio > max_patch:
                max_patch = ratio
            if ratio >= 0.008:
                active_boxes.append((x0 / w, y0 / h, x1 / w, y1 / h))

    active_patch_frac = float(len(active_boxes)) / float(GRID_ROWS * GRID_COLS)
    if not active_boxes:
        return global_ratio, max_patch, active_patch_frac, None

    bx0 = max(0.0, min(b[0] for b in active_boxes) - 0.08)
    by0 = max(0.0, min(b[1] for b in active_boxes) - 0.10)
    bx1 = min(1.0, max(b[2] for b in active_boxes) + 0.08)
    by1 = min(1.0, max(b[3] for b in active_boxes) + 0.10)

    if bx1 - bx0 < 0.34:
        cx = 0.5 * (bx0 + bx1)
        bx0 = max(0.0, min(1.0 - 0.34, cx - 0.17))
        bx1 = min(1.0, bx0 + 0.34)
    if by1 - by0 < 0.24:
        cy = 0.5 * (by0 + by1)
        by0 = max(0.0, min(1.0 - 0.24, cy - 0.12))
        by1 = min(1.0, by0 + 0.24)

    return (
        global_ratio,
        max_patch,
        active_patch_frac,
        (round(bx0, 4), round(by0, 4), round(bx1, 4), round(by1, 4)),
    )


def roi_iou(
    box_a: Optional[Tuple[float, float, float, float]],
    box_b: Optional[Tuple[float, float, float, float]],
) -> float:
    if not box_a or not box_b:
        return 0.0
    ix0 = max(box_a[0], box_b[0])
    iy0 = max(box_a[1], box_b[1])
    ix1 = min(box_a[2], box_b[2])
    iy1 = min(box_a[3], box_b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return (inter / union) if union > 1e-9 else 0.0


def _norm_tokens(text: str) -> Set[str]:
    """Extract normalized math/alphanumeric tokens + CJK unigrams/bigrams for content matching."""
    s = re.sub(r"\s+", "", (text or "").lower())
    if not s:
        return set()
    toks: Set[str] = set()
    # Numbers, variables, English words, math symbols
    for m in re.findall(r"[a-z]+|\d+(?:\.\d+)?|[+\-*/=<>^]", s):
        toks.add(m)
    cjk = re.findall(r"[\u4e00-\u9fff]", s)
    # Filter generic filler words that appear in every error description
    stop_cjk = set("错误步骤写成了的有一处在第步处请检")
    filtered_cjk = [c for c in cjk if c not in stop_cjk]
    for c in filtered_cjk:
        toks.add(c)
    for i in range(len(filtered_cjk) - 1):
        toks.add(filtered_cjk[i] + filtered_cjk[i + 1])
    return toks


def content_similarity(sig_a: str, work_a: str, sig_b: str, work_b: str) -> float:
    """Deterministic lexical/token similarity in [0, 1] between two error descriptions."""
    sa = re.sub(r"[\s，。、；：！？,.;:!?]+", "", (sig_a or "").lower())
    sb = re.sub(r"[\s，。、；：！？,.;:!?]+", "", (sig_b or "").lower())
    if sa and sb and (sa == sb or (len(sa) >= 3 and sa in sb) or (len(sb) >= 3 and sb in sa)):
        return 1.0
    ta = _norm_tokens(f"{sig_a} {work_a}")
    tb = _norm_tokens(f"{sig_b} {work_b}")
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    union = len(ta | tb)
    return float(inter) / float(union) if union > 0 else 0.0


@dataclass
class StrokeDiffResult:
    valid: bool
    step_ink_ratio: float
    step_max_patch: float
    cum_ink_ratio: float
    cum_max_patch: float
    is_pen_moving: bool
    has_uninspected_ink: bool
    settled_duration_s: float
    roi_box: Optional[Tuple[float, float, float, float]]
    step_active_patch_frac: float = 0.0
    is_camera_shake: bool = False


class SparseInkTracker:
    """Causal illumination-normalized ink tracker: anti-shake + pen-lift settling + bg recheck."""

    def __init__(
        self,
        *,
        ink_thresh: float = INK_PIXEL_THRESH,
        moving_patch_thresh: float = 0.015,
        cum_patch_thresh: float = 0.008,
        shake_patch_frac: float = 0.55,
        settle_wait_s: float = 0.8,
        recheck_wait_s: float = 1.5,
        bg_recheck_timeout_s: float = 6.0,
        heartbeat_wait_s: float = 4.0,
    ) -> None:
        self.ink_thresh = ink_thresh
        self.moving_patch_thresh = moving_patch_thresh
        self.cum_patch_thresh = cum_patch_thresh
        self.shake_patch_frac = shake_patch_frac
        self.settle_wait_s = settle_wait_s
        self.recheck_wait_s = recheck_wait_s
        self.bg_recheck_timeout_s = bg_recheck_timeout_s
        self.heartbeat_wait_s = heartbeat_wait_s

        self._prev_arr: Optional[np.ndarray] = None
        self._prev_ts: Optional[float] = None
        self._last_checked_arr: Optional[np.ndarray] = None
        self._last_check_ts: Optional[float] = None
        self._settled_s: float = 0.0
        self._saw_motion_since_check: bool = False
        self._latest_arr: Optional[np.ndarray] = None
        self._latest_result: Optional[StrokeDiffResult] = None

    @property
    def latest_arr(self) -> Optional[np.ndarray]:
        return None if self._latest_arr is None else self._latest_arr.copy()

    def roi_ink_changed(
        self,
        ref_arr: Optional[np.ndarray],
        roi_box: Optional[Tuple[float, float, float, float]],
        change_ratio_thresh: float = 0.012,
    ) -> bool:
        """Return True if pixels inside `roi_box` changed significantly vs `ref_arr`."""
        if ref_arr is None or self._latest_arr is None or ref_arr.shape != self._latest_arr.shape:
            return True
        h, w = self._latest_arr.shape
        if roi_box is not None:
            x0, y0, x1, y1 = roi_box
            cx0, cy0 = max(0, int(x0 * w)), max(0, int(y0 * h))
            cx1, cy1 = min(w, max(cx0 + 1, int(x1 * w))), min(h, max(cy0 + 1, int(y1 * h)))
            diff = np.abs(self._latest_arr[cy0:cy1, cx0:cx1] - ref_arr[cy0:cy1, cx0:cx1])
        else:
            diff = np.abs(self._latest_arr - ref_arr)
        ratio = float((diff >= self.ink_thresh).mean())
        return ratio >= change_ratio_thresh

    def update(self, jpeg_bytes: bytes, now_s: Optional[float] = None) -> StrokeDiffResult:
        ts = time.monotonic() if now_s is None else float(now_s)
        arr = _decode_gray_array(jpeg_bytes)
        if arr is None:
            res = StrokeDiffResult(False, 0.0, 0.0, 0.0, 0.0, False, False, 0.0, None)
            self._latest_result = res
            return res

        arr_hp = arr - float(arr.mean())

        if self._prev_arr is not None and self._prev_arr.shape == arr_hp.shape:
            step_ratio, step_max_p, step_active_frac, _ = _patch_ink_stats(
                np.abs(arr_hp - self._prev_arr), self.ink_thresh
            )
        else:
            step_ratio, step_max_p, step_active_frac = 0.0, 0.0, 0.0

        is_shake = bool(step_active_frac >= self.shake_patch_frac)
        is_moving = bool(step_max_p >= self.moving_patch_thresh or is_shake)
        if is_moving and not is_shake:
            self._saw_motion_since_check = True

        dt = max(0.0, ts - self._prev_ts) if self._prev_ts is not None else 0.0
        self._settled_s = 0.0 if is_moving else (self._settled_s + dt)

        if self._last_checked_arr is not None and self._last_checked_arr.shape == arr_hp.shape:
            cum_ratio, cum_max_p, _, roi = _patch_ink_stats(
                np.abs(arr_hp - self._last_checked_arr), self.ink_thresh
            )
        else:
            cum_ratio, cum_max_p, roi = 1.0, 1.0, None

        has_new_ink = bool(
            self._last_checked_arr is None
            or cum_max_p >= self.cum_patch_thresh
            or self._saw_motion_since_check
        )

        self._prev_arr = arr_hp
        self._prev_ts = ts
        self._latest_arr = arr_hp
        res = StrokeDiffResult(
            valid=True,
            step_ink_ratio=step_ratio,
            step_max_patch=step_max_p,
            cum_ink_ratio=cum_ratio,
            cum_max_patch=cum_max_p,
            is_pen_moving=is_moving,
            has_uninspected_ink=has_new_ink,
            settled_duration_s=self._settled_s,
            roi_box=roi,
            step_active_patch_frac=step_active_frac,
            is_camera_shake=is_shake,
        )
        self._latest_result = res
        return res

    def should_inspect(
        self,
        now_s: Optional[float] = None,
        *,
        has_candidate_hypothesis: bool = False,
        has_active_spoken: bool = False,
        min_interval_s: float = 2.0,
        audio_floor_busy: bool = False,
    ) -> Tuple[bool, str]:
        """Decide whether to invoke a background visual check (separate from speech emission!)."""
        ts = time.monotonic() if now_s is None else float(now_s)
        res = self._latest_result
        if res is not None and res.valid and res.is_camera_shake:
            return False, "camera_shake_suppression"

        elapsed = (ts - self._last_check_ts) if self._last_check_ts is not None else 999.0

        # Priority 1: Fast retraction check while an error alert is actively playing!
        # Even if pen is moving (e.g. student crossing out the error!), check after 1.0s of ink activity.
        if has_active_spoken and elapsed >= 1.0:
            if res is not None and res.valid and (res.is_pen_moving or res.has_uninspected_ink):
                return True, "active_spoken_retraction_check"

        if audio_floor_busy:
            return False, "audio_floor_yielding"

        if self._last_checked_arr is None or self._last_check_ts is None:
            return True, "initial_frame"

        # Priority 2: Anchored persistence recheck for an open error candidate.
        # Splits background verification from foreground speaking:
        #   - When pen settles -> recheck after `recheck_wait_s` (1.5s).
        #   - During sustained continuous writing -> allow silent background recheck after
        #     `bg_recheck_timeout_s` (6.0s), while speech emission STILL waits for pen settle!
        if has_candidate_hypothesis:
            if res is not None and res.valid and res.is_pen_moving:
                if elapsed >= self.bg_recheck_timeout_s:
                    return True, "persistence_recheck_bg_timeout"
                return False, "pen_moving_wait_settle"
            settled_ok = res is None or (not res.valid) or (res.settled_duration_s >= self.settle_wait_s)
            if elapsed >= self.recheck_wait_s and settled_ok:
                return True, "persistence_recheck_settled"
            return False, "awaiting_settled_recheck"

        # Priority 3: Standard discovery watch on newly written strokes
        if elapsed < min_interval_s:
            return False, "min_interval_cooldown"
        if res is None or not res.valid:
            return True, "untracked_fallback"
        if res.has_uninspected_ink and not res.is_pen_moving and res.settled_duration_s >= self.settle_wait_s:
            return True, "pen_lift_settled"
        if res.has_uninspected_ink and elapsed >= self.heartbeat_wait_s:
            return True, "writing_heartbeat"
        return False, "idle_or_moving"

    def mark_checked(self, now_s: Optional[float] = None) -> None:
        if self._latest_arr is not None:
            self._last_checked_arr = self._latest_arr
        self._last_check_ts = time.monotonic() if now_s is None else float(now_s)
        self._saw_motion_since_check = False


class StrokeDiffROI:
    """Dual-scale discovery composite + exact anchored ROI crop for before-vs-after rechecks."""

    @staticmethod
    def build_focus_composite(
        jpeg_bytes: bytes,
        roi_box: Optional[Tuple[float, float, float, float]],
        *,
        max_width: int = 768,
        jpeg_quality: int = 84,
    ) -> bytes:
        if not roi_box or not jpeg_bytes:
            return jpeg_bytes
        x0, y0, x1, y1 = roi_box
        area = max(0.0, (x1 - x0) * (y1 - y0))
        if area < 0.003 or area > 0.55:
            return jpeg_bytes

        try:
            with Image.open(io.BytesIO(jpeg_bytes)) as src:
                rgb = src.convert("RGB")
                orig_w, orig_h = rgb.size
                if orig_w < 120 or orig_h < 120:
                    return jpeg_bytes

                top_w = min(max_width, orig_w)
                top_h = max(1, int(round(orig_h * (top_w / orig_w))))
                top_img = rgb.resize((top_w, top_h), Image.Resampling.LANCZOS)

                cx0, cy0 = max(0, int(x0 * orig_w)), max(0, int(y0 * orig_h))
                cx1, cy1 = min(orig_w, int(x1 * orig_w)), min(orig_h, int(y1 * orig_h))
                if cx1 - cx0 < 32 or cy1 - cy0 < 24:
                    return jpeg_bytes

                crop = rgb.crop((cx0, cy0, cx1, cy1))
                cw, ch = crop.size
                zoom_scale = min(top_w / cw, 2.4)
                zw, zh = max(1, int(round(cw * zoom_scale))), max(1, int(round(ch * zoom_scale)))
                zoomed = crop.resize((zw, zh), Image.Resampling.LANCZOS)

                bar_h = 12
                canvas = Image.new("RGB", (top_w, top_h + bar_h + zh), (242, 245, 248))
                canvas.paste(top_img, (0, 0))
                draw = ImageDraw.Draw(canvas)
                draw.rectangle(
                    (int(x0 * top_w), int(y0 * top_h), int(x1 * top_w), int(y1 * top_h)),
                    outline=(65, 100, 139),
                    width=2,
                )
                draw.rectangle((0, top_h, top_w, top_h + bar_h), fill=(65, 100, 139))
                canvas.paste(zoomed, (max(0, (top_w - zw) // 2), top_h + bar_h))

                out = io.BytesIO()
                canvas.save(out, format="JPEG", quality=jpeg_quality)
                data = out.getvalue()
                return data if len(data) <= 220_000 else jpeg_bytes
        except Exception:
            return jpeg_bytes

    @staticmethod
    def crop_anchored_roi(
        jpeg_bytes: bytes,
        roi_box: Optional[Tuple[float, float, float, float]],
        *,
        max_width: int = 640,
        jpeg_quality: int = 85,
    ) -> bytes:
        """Crop & upscale the exact anchored `roi_box` (or resized full frame if None)."""
        if not jpeg_bytes:
            return jpeg_bytes
        try:
            with Image.open(io.BytesIO(jpeg_bytes)) as src:
                rgb = src.convert("RGB")
                orig_w, orig_h = rgb.size
                if roi_box is not None:
                    x0, y0, x1, y1 = roi_box
                    cx0, cy0 = max(0, int(x0 * orig_w)), max(0, int(y0 * orig_h))
                    cx1, cy1 = min(orig_w, int(x1 * orig_w)), min(orig_h, int(y1 * orig_h))
                    if cx1 - cx0 >= 32 and cy1 - cy0 >= 24:
                        rgb = rgb.crop((cx0, cy0, cx1, cy1))
                w, h = rgb.size
                scale = min(float(max_width) / float(max(1, w)), 2.2)
                nw, nh = max(32, int(round(w * scale))), max(24, int(round(h * scale)))
                resized = rgb.resize((nw, nh), Image.Resampling.LANCZOS)
                out = io.BytesIO()
                resized.save(out, format="JPEG", quality=jpeg_quality)
                return out.getvalue()
        except Exception:
            return jpeg_bytes


@dataclass
class SpeculativeDraft:
    """Atomically binds hypothesis ID, text, synthesized audio, epoch, and ready timestamp."""

    hypothesis_id: str
    error_signature: str
    hint_text: str
    epoch: int
    created_s: float
    tts_ready_s: float
    tts_result: Dict[str, Any]


class SpeculativeDraftBuffer:
    """Single atomic draft store (text + audio always created, matched, or discarded together)."""

    def __init__(self, max_age_s: float = 12.0) -> None:
        self.max_age_s = float(max_age_s)
        self._draft: Optional[SpeculativeDraft] = None

    @property
    def active(self) -> Optional[SpeculativeDraft]:
        return self._draft

    def stage(
        self,
        *,
        hypothesis_id: str,
        error_signature: str,
        hint_text: str,
        epoch: int,
        created_s: float,
        tts_result: Dict[str, Any],
    ) -> SpeculativeDraft:
        tts_ms = float(tts_result.get("total_ms") or 0.0)
        d = SpeculativeDraft(
            hypothesis_id=str(hypothesis_id),
            error_signature=str(error_signature),
            hint_text=str(hint_text),
            epoch=int(epoch),
            created_s=float(created_s),
            tts_ready_s=float(created_s) + max(0.0, tts_ms) / 1000.0,
            tts_result=dict(tts_result),
        )
        self._draft = d
        return d

    def pop_matching(self, *, hypothesis_id: str, epoch: int, now_s: float) -> Optional[SpeculativeDraft]:
        d = self._draft
        self._draft = None
        if d is None:
            return None
        if d.hypothesis_id != str(hypothesis_id) or d.epoch != int(epoch):
            return None
        if float(now_s) - d.created_s > self.max_age_s:
            return None
        return d

    def clear(self) -> None:
        self._draft = None


@dataclass
class ErrorHypothesis:
    hyp_id: str
    error_signature: str
    student_work: str
    verification: str
    hint_text: str
    roi_box: Optional[Tuple[float, float, float, float]]
    snapshot_t1_crop: bytes
    first_seen_s: float
    status: str = "CANDIDATE"  # "CANDIDATE" | "CONFIRMED_WAITING_FLOOR"
    confirmed_arr: Optional[np.ndarray] = None
    aliases: Set[str] = field(default_factory=set)


@dataclass
class ActiveSpokenError:
    hyp_id: str
    error_signature: str
    roi_box: Optional[Tuple[float, float, float, float]]
    snapshot_t1_crop: bytes
    playback_start_t_s: float
    end_t_s: float
    retracted: bool = False


@dataclass
class TrackerDecision:
    action: str  # "wait" | "open_hypothesis" | "confirm_wait_floor" | "commit" | "retract_candidate" | "retract_active"
    reason: str
    hyp_id: str = ""
    error_signature: str = ""
    hint_text: str = ""
    alias_signatures: Tuple[str, ...] = ()
    matched_draft: Optional[SpeculativeDraft] = None
    score_t: float = 0.0


class ErrorHypothesisTracker:
    """Hypothesis-Anchored Error Persistence Tracker (zero fake Bayesian probability).

    Tracks pending error hypotheses and actively playing error alerts separately:
      - Discovery (`step_discovery`): opens an anchored `ErrorHypothesis` on Check #1.
      - Persistence Recheck (`step_recheck`): evaluates neutral `[t1_crop, t2_crop]` verdict
        (`persists` | `corrected` | `uncertain`) on THAT EXACT anchored error, ensuring two
        different errors NEVER merge into one confirmation and NEVER suppress each other.
      - Floor Flush (`try_flush_confirmed`): commits a `CONFIRMED_WAITING_FLOOR` hypothesis
        as soon as the pen settles & audio floor clears, PROVIDED pixels inside its anchored
        ROI did not change since confirmation.
      - Active Spoken Retraction (`step_active_spoken`): independently tracks an already-
        committed spoken alert until `end_t_s` so mid-playback self-correction records
        `retract_t_s`.
    """

    def __init__(
        self,
        *,
        draft_buffer: Optional[SpeculativeDraftBuffer] = None,
        conformal_threshold: float = 0.0,
    ) -> None:
        self.drafts = draft_buffer or SpeculativeDraftBuffer(max_age_s=12.0)
        self.conformal_threshold = float(conformal_threshold)
        self._seq: int = 0
        self.pending: Optional[ErrorHypothesis] = None
        self.active_spoken: Optional[ActiveSpokenError] = None

    @property
    def has_candidate(self) -> bool:
        return self.pending is not None and self.pending.status == "CANDIDATE"

    @property
    def has_confirmed_waiting(self) -> bool:
        return self.pending is not None and self.pending.status == "CONFIRMED_WAITING_FLOOR"

    def has_live_spoken(self, now_s: float) -> bool:
        if self.active_spoken is None or self.active_spoken.retracted:
            return False
        if float(now_s) >= self.active_spoken.end_t_s:
            self.active_spoken = None
            return False
        return True

    def clear_pending(self) -> None:
        self.pending = None
        self.drafts.clear()

    def register_active_spoken(
        self,
        *,
        hyp_id: str,
        error_signature: str,
        roi_box: Optional[Tuple[float, float, float, float]],
        snapshot_t1_crop: bytes,
        playback_start_t_s: float,
        end_t_s: float,
    ) -> None:
        self.active_spoken = ActiveSpokenError(
            hyp_id=hyp_id,
            error_signature=error_signature,
            roi_box=roi_box,
            snapshot_t1_crop=snapshot_t1_crop,
            playback_start_t_s=float(playback_start_t_s),
            end_t_s=float(end_t_s),
            retracted=False,
        )

    def _next_id(self) -> str:
        self._seq += 1
        return f"H{self._seq}"

    @staticmethod
    def _matches_spoken(sig: str, work: str, spoken_sigs: Set[str]) -> bool:
        if not sig and not work:
            return False
        if sig in spoken_sigs:
            return True
        for prev in spoken_sigs:
            if content_similarity(sig, work, prev, "") >= 0.45:
                return True
        return False

    def _is_same_hypothesis(
        self,
        hyp: ErrorHypothesis,
        new_sig: str,
        new_work: str,
        *,
        changed_or_erased: bool,
        used_localized_roi: bool,
    ) -> bool:
        """Check whether recheck observation confirms the SAME error rather than a different one."""
        if not new_sig and not new_work:
            return used_localized_roi and (not changed_or_erased)
        sim = content_similarity(hyp.error_signature, hyp.student_work, new_sig, new_work)
        if sim >= 0.15:
            return True
        # Zero lexical/token overlap: if a completely distinct error signature is reported,
        # treat as a DIFFERENT error (never merge line-1 sign error with line-2 unit error!).
        return False

    def step_discovery(
        self,
        obs: Dict[str, Any],
        *,
        now_s: float,
        roi_box: Optional[Tuple[float, float, float, float]],
        snapshot_t1_crop: bytes,
        spoken_sigs: Set[str],
    ) -> TrackerDecision:
        """Process a Check #1 discovery VLM observation."""
        wstate = str(obs.get("writing_state") or "").strip().lower()
        crossed = bool(obs.get("crossed_out_or_erased"))
        vis = str(obs.get("visibility") or "").strip().lower()
        has_err = bool(obs.get("has_confirmed_error"))
        sig = str(obs.get("error_signature") or "").strip()
        work = str(obs.get("student_work") or "").strip()
        ver = str(obs.get("verification") or "").strip()
        hint = str(obs.get("hint_text") or "").strip()

        if crossed or wstate == "self_correcting":
            return TrackerDecision(action="wait", reason="discovery_self_correcting")

        if vis != "clear" or wstate != "completed_step" or not has_err or not sig or not hint:
            return TrackerDecision(action="wait", reason=f"discovery_no_error:{wstate}")

        if self._matches_spoken(sig, work, spoken_sigs):
            return TrackerDecision(action="wait", reason="already_spoken")

        hyp_id = self._next_id()
        self.pending = ErrorHypothesis(
            hyp_id=hyp_id,
            error_signature=sig,
            student_work=work,
            verification=ver,
            hint_text=hint,
            roi_box=roi_box,
            snapshot_t1_crop=snapshot_t1_crop,
            first_seen_s=float(now_s),
            status="CANDIDATE",
            aliases={sig},
        )
        return TrackerDecision(
            action="open_hypothesis",
            reason="candidate_anchored",
            hyp_id=hyp_id,
            error_signature=sig,
            hint_text=hint,
        )

    def step_recheck(
        self,
        obs: Dict[str, Any],
        diff_res: Optional[StrokeDiffResult],
        *,
        now_s: float,
        epoch: int,
        spoken_sigs: Set[str],
        audio_floor_busy: bool,
        current_arr: Optional[np.ndarray],
        current_t2_crop: bytes,
        new_diff_roi: Optional[Tuple[float, float, float, float]] = None,
        score_t: Optional[float] = None,
    ) -> TrackerDecision:
        """Process a Check #2 neutral before-vs-after persistence observation for `self.pending`."""
        hyp = self.pending
        if hyp is None:
            return TrackerDecision(action="wait", reason="no_pending_hypothesis")

        vis = str(obs.get("visibility") or "").strip().lower()
        changed = bool(obs.get("changed_or_erased"))
        pstate = str(obs.get("persistence_status") or "").strip().lower()
        new_sig = str(obs.get("error_signature") or "").strip()
        new_work = str(obs.get("student_work") or "").strip()
        new_ver = str(obs.get("verification") or "").strip()
        new_hint = str(obs.get("hint_text") or "").strip()

        # 1. Corrected or Check #1 was a false alarm -> immediately retract silently
        if pstate == "corrected" or (changed and pstate != "persists"):
            old_id, old_sig = hyp.hyp_id, hyp.error_signature
            self.clear_pending()
            return TrackerDecision(
                action="retract_candidate",
                reason="anchored_error_corrected_or_cleared",
                hyp_id=old_id,
                error_signature=old_sig,
            )

        # 2. Occluded / blurry / mid-edit -> keep tracking the hypothesis without committing or wiping
        if pstate == "uncertain" or vis in ("occluded", "blurry") or pstate != "persists":
            return TrackerDecision(
                action="wait",
                reason=f"anchored_recheck_uncertain:{pstate or vis}",
                hyp_id=hyp.hyp_id,
                error_signature=hyp.error_signature,
            )

        # 3. Check #2 says `persists`: verify it is the SAME error (never merge two different errors!)
        used_local_roi = hyp.roi_box is not None
        if not self._is_same_hypothesis(
            hyp,
            new_sig,
            new_work,
            changed_or_erased=changed,
            used_localized_roi=used_local_roi,
        ):
            # Recheck surfaced a DIFFERENT error instead of confirming hyp -> close hyp cleanly,
            # NEVER pollute spoken_sigs with both, and open a fresh candidate for the new error!
            self.clear_pending()
            if new_sig and new_hint and not self._matches_spoken(new_sig, new_work, spoken_sigs):
                fresh_id = self._next_id()
                self.pending = ErrorHypothesis(
                    hyp_id=fresh_id,
                    error_signature=new_sig,
                    student_work=new_work,
                    verification=new_ver,
                    hint_text=new_hint,
                    roi_box=new_diff_roi or hyp.roi_box,
                    snapshot_t1_crop=current_t2_crop,
                    first_seen_s=float(now_s),
                    status="CANDIDATE",
                    aliases={new_sig},
                )
                return TrackerDecision(
                    action="open_hypothesis",
                    reason="different_error_opened_fresh_candidate",
                    hyp_id=fresh_id,
                    error_signature=new_sig,
                    hint_text=new_hint,
                )
            return TrackerDecision(action="retract_candidate", reason="hypothesis_mismatch_retracted")

        # 4. Same anchored error confirmed persisting -> check Conformal Risk Control threshold!
        eff_score = 1.0 if score_t is None else float(min(1.0, max(0.0, score_t)))
        if eff_score < self.conformal_threshold:
            return TrackerDecision(
                action="wait",
                reason="below_conformal_threshold",
                hyp_id=hyp.hyp_id,
                error_signature=hyp.error_signature,
                hint_text=hyp.hint_text,
                score_t=eff_score,
            )

        if new_sig:
            hyp.aliases.add(new_sig)
        if new_hint:
            hyp.hint_text = new_hint
        hyp.status = "CONFIRMED_WAITING_FLOOR"
        hyp.confirmed_arr = None if current_arr is None else current_arr.copy()

        # Check foreground speech-emission floor (strictly separated from background verification!)
        pen_busy = bool(diff_res is not None and (diff_res.is_pen_moving or diff_res.is_camera_shake))
        if pen_busy or audio_floor_busy:
            return TrackerDecision(
                action="confirm_wait_floor",
                reason="confirmed_waiting_pen_or_audio_floor",
                hyp_id=hyp.hyp_id,
                error_signature=hyp.error_signature,
                hint_text=hyp.hint_text,
                score_t=eff_score,
            )

        dec = self._commit_pending(epoch=epoch, now_s=now_s, reason="anchored_persistence_confirmed")
        dec.score_t = eff_score
        return dec

    def try_flush_confirmed(
        self,
        diff_res: Optional[StrokeDiffResult],
        *,
        tracker: SparseInkTracker,
        now_s: float,
        epoch: int,
        audio_floor_busy: bool,
    ) -> TrackerDecision:
        """Emit a previously background-confirmed error once pen settles & audio floor clears.

        If pixels inside the anchored error ROI changed since confirmation (student went back
        to edit that line!), downgrade back to CANDIDATE so a fresh visual check runs first.
        """
        hyp = self.pending
        if hyp is None or hyp.status != "CONFIRMED_WAITING_FLOOR":
            return TrackerDecision(action="wait", reason="none_waiting_floor")
        if audio_floor_busy:
            return TrackerDecision(action="wait", reason="audio_floor_yielding", hyp_id=hyp.hyp_id)
        if diff_res is not None and (diff_res.is_pen_moving or diff_res.is_camera_shake):
            return TrackerDecision(action="wait", reason="pen_still_moving", hyp_id=hyp.hyp_id)
        if diff_res is not None and diff_res.settled_duration_s < tracker.settle_wait_s:
            return TrackerDecision(action="wait", reason="pen_settling", hyp_id=hyp.hyp_id)

        # Safety check: did the student touch the anchored error region while we waited?
        if tracker.roi_ink_changed(hyp.confirmed_arr, hyp.roi_box):
            hyp.status = "CANDIDATE"
            hyp.confirmed_arr = None
            return TrackerDecision(
                action="wait",
                reason="anchored_roi_edited_downgrade_to_recheck",
                hyp_id=hyp.hyp_id,
                error_signature=hyp.error_signature,
            )

        return self._commit_pending(epoch=epoch, now_s=now_s, reason="confirmed_floor_now_clear")

    def _commit_pending(self, *, epoch: int, now_s: float, reason: str) -> TrackerDecision:
        hyp = self.pending
        assert hyp is not None
        draft = self.drafts.pop_matching(hypothesis_id=hyp.hyp_id, epoch=epoch, now_s=now_s)
        # Atomic binding: if draft matches, emit draft's exact text with draft's exact audio;
        # if expired/mismatched, draft is None so caller synthesizes fresh audio for hyp.hint_text!
        final_hint = draft.hint_text if draft is not None else hyp.hint_text
        aliases = tuple(sorted(hyp.aliases | {hyp.error_signature}))
        hyp_id, err_sig = hyp.hyp_id, hyp.error_signature
        self.pending = None
        return TrackerDecision(
            action="commit",
            reason=reason,
            hyp_id=hyp_id,
            error_signature=err_sig,
            hint_text=final_hint,
            alias_signatures=aliases,
            matched_draft=draft,
        )

    def step_active_spoken(
        self,
        obs: Dict[str, Any],
        *,
        now_s: float,
    ) -> TrackerDecision:
        """Check whether an actively playing error alert should be retracted mid-playback."""
        if not self.has_live_spoken(now_s):
            return TrackerDecision(action="wait", reason="no_live_spoken")
        act = self.active_spoken
        assert act is not None

        changed = bool(obs.get("changed_or_erased")) or bool(obs.get("crossed_out_or_erased"))
        wstate = str(obs.get("writing_state") or "").strip().lower()
        pstate = str(obs.get("persistence_status") or "").strip().lower()
        if pstate == "corrected" or changed or wstate == "self_correcting":
            act.retracted = True
            return TrackerDecision(
                action="retract_active",
                reason="mid_playback_self_correction_detected",
                hyp_id=act.hyp_id,
                error_signature=act.error_signature,
            )
        return TrackerDecision(action="wait", reason="active_spoken_error_still_present", hyp_id=act.hyp_id)
