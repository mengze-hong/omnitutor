from __future__ import annotations
import sys as _sys_init
from pathlib import Path as _Path_init
_REPO_ROOT_INIT = _Path_init(__file__).resolve().parents[1]
for _p_init in (str(_REPO_ROOT_INIT), str(_REPO_ROOT_INIT / "omnitutor_seic")):
    if _p_init not in _sys_init.path:
        _sys_init.path.insert(0, _p_init)
import os
#!/usr/bin/env python3
"""Strictly Causal Decoupled Evaluation: Frozen SEIC-Gate (When) + Local VLM (What) + VoxCPM2 (Audio).

Proves pure modularity of OmniTutor-SEIC:
  - Uses the EXACT out-of-fold Theorem 1 conformal gate triggers (126K causal GRU @ alpha=0.05)
    from `seic_gate_live_minicpm_a005` (zero leakage, identical 93.6% restraint / 6.2% FIR).
  - For every silent clip (156/278): 0 VLM calls, 0 TTS calls, strictly silent.
  - For every triggered clip (122/278): extracts ONLY video frames <= t_trig and audio <= t_trig,
    builds dual-scale 2x ink ROI via causal SparseInkTracker, transcribes causal audio prefix via
    GPU SenseVoice, queries local GPU-2 Qwen3-VL-32B with logprobs=True, synthesizes real 24kHz WAV
    via VoxCPM2, and logs complete 4-part telemetry (input, output, latency, logprobs).
"""

import argparse
import base64
import io
import json
import math
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

EVAL_DIR = Path(__file__).resolve().parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from seic_causal_vad import run_strict_causal_vad
from seic_core import SparseInkTracker


SYS_PROMPT_ERR = (
    "你是一位严谨、温和、高效的实时启发式（Socratic）作业伴学老师。\n"
    "时序门控刚刚在学生的作答画面里检测到一处持续未改的错误。请仔细阅读题目和学生最新画面（若下方有蓝线隔开的 2 倍放大特写，请重点核对放大区域的符号、系数、单位或拼写）。\n"
    "规则：\n"
    "1. 从头对照原题独立验算学生的每一步，定位具体哪一步、哪个符号/公式/单词/图形出了错。\n"
    "2. 严格遵守启发引导红线：绝不说出正确展开式、正确中间数值、正确拼写或最终答案！只点出具体出错位置或涉及的通用规则，并用 1 个简短反问引导学生自己修改。\n"
    "3. 控制在 1 到 2 句自然口语（中文 20-55 字，或英文 15-38 词），纯口语输出，不要 Markdown、列表、JSON 或生硬公式符号。\n"
    "4. 语言自适应：若题目或画面内容为英文学科练习则用自然英文回复，否则默认用自然中文回复。"
)

SYS_PROMPT_QA = (
    "你是一位严谨、温和、高效的实时启发式（Socratic）作业伴学老师。\n"
    "学生刚刚开口向你提问、结合上文追问，或进行了口语朗读。你会收到题目、可选的历史辅导记录、截止此刻的因果语音转写，以及学生当前最新作业画面。\n"
    "规则：\n"
    "1. 紧扣题目、画面实际笔迹与历史记录准确回应，绝不编造画面里没写的步骤。\n"
    "2. 若学生在提问或确认思路，用清晰简短的启发式引导回答（先正面回应其疑惑，再给一个小台阶反问；除概念是非题外绝不直接剧透最终答案或代算下一步结果）。\n"
    "3. 若为英语朗读任务且转写相对屏幕原文出现读错、替换或漏词，温和指出具体哪个词需要重读。\n"
    "4. 语言自适应：学生说英文或做英文题时用自然英文回复，其余默认用自然中文回复。\n"
    "5. 仅输出 1 到 2 句自然口语（中文 20-55 字，或英文 15-38 词），不要 Markdown、列表、JSON 或生硬公式符号。"
)


def extract_causal_frames_and_audio(
    media_path: Path, t_cutoff_s: float
) -> Tuple[List[bytes], bytes]:
    """Strictly causal ffmpeg extraction: ONLY frames <= t_cutoff_s and 16kHz PCM <= t_cutoff_s."""
    t_lim = max(1.0, float(t_cutoff_s))
    with tempfile.TemporaryDirectory(prefix="seic_g32_") as td:
        tdir = Path(td)
        cmd_v = [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-i", str(media_path),
            "-t", f"{t_lim:.3f}",
            "-vf", "fps=1,scale=min(768\\,iw):-2",
            "-q:v", "4",
            str(tdir / "f_%04d.jpg"),
        ]
        subprocess.run(cmd_v, check=False)
        frames = [p.read_bytes() for p in sorted(tdir.glob("f_*.jpg"))]
        if not frames:
            cmd_v1 = [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-i", str(media_path), "-frames:v", "1",
                "-vf", "scale=min(768\\,iw):-2", "-q:v", "4",
                str(tdir / "f_0001.jpg"),
            ]
            subprocess.run(cmd_v1, check=False)
            frames = [p.read_bytes() for p in sorted(tdir.glob("f_*.jpg"))]

        wav_p = tdir / "a.pcm"
        cmd_a = [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-i", str(media_path),
            "-t", f"{t_lim:.3f}",
            "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le",
            str(wav_p),
        ]
        subprocess.run(cmd_a, check=False)
        pcm = wav_p.read_bytes() if wav_p.exists() else b""
    return frames, pcm


def build_dual_scale_composite(frames: List[bytes]) -> Tuple[bytes, Optional[Tuple[float, float, float, float]]]:
    """Run causal SparseInkTracker on frames <= t_trig and stack full frame + 2x zoomed active ROI."""
    if not frames:
        return b"", None
    tracker = SparseInkTracker()
    last_bbox = None
    for idx, fb in enumerate(frames):
        res = tracker.update(fb, now_s=float(idx + 1))
        if getattr(res, "roi_bbox", None) is not None and not getattr(res, "is_shake", False):
            last_bbox = res.roi_bbox
        elif getattr(res, "bbox", None) is not None and not getattr(res, "shake", False):
            last_bbox = res.bbox

    latest = frames[-1]
    img = Image.open(io.BytesIO(latest)).convert("RGB")
    w, h = img.size
    if w > 768:
        scale = 768.0 / w
        img = img.resize((768, max(120, int(h * scale))), Image.Resampling.LANCZOS)
        w, h = img.size

    if last_bbox is None:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=82)
        return buf.getvalue(), None

    x0, y0, x1, y1 = [float(v) for v in last_bbox]
    if x1 <= 1.05 and y1 <= 1.05:
        px0, py0 = max(0, int(x0 * w)), max(0, int(y0 * h))
        px1, py1 = min(w, max(px0 + 48, int(x1 * w))), min(h, max(py0 + 36, int(y1 * h)))
    else:
        px0, py0 = max(0, int(x0)), max(0, int(y0))
        px1, py1 = min(w, max(px0 + 48, int(x1))), min(h, max(py0 + 36, int(y1)))

    crop = img.crop((px0, py0, px1, py1))
    cw, ch = crop.size
    zoom_w = min(w, max(240, int(cw * 2.0)))
    zoom_h = min(int(h * 0.60), max(120, int(ch * (zoom_w / max(1, cw)))))
    zoom = crop.resize((zoom_w, zoom_h), Image.Resampling.LANCZOS)

    div_h = 5
    comp = Image.new("RGB", (w, h + div_h + zoom_h), (248, 250, 252))
    comp.paste(img, (0, 0))
    draw = ImageDraw.Draw(comp)
    draw.rectangle([0, h, w, h + div_h], fill=(37, 99, 235))
    draw.rectangle([px0, py0, px1, py1], outline=(16, 185, 129), width=3)
    comp.paste(zoom, ((w - zoom_w) // 2, h + div_h))

    out = io.BytesIO()
    comp.save(out, format="JPEG", quality=82)
    return out.getvalue(), (px0 / w, py0 / h, px1 / w, py1 / h)


def transcribe_causal_speech(pcm_bytes: bytes, asr_url: str) -> Tuple[str, float, int]:
    """Run strictly causal VAD on pcm <= t_trig and transcribe recent speech segments via GPU SenseVoice."""
    if not pcm_bytes or len(pcm_bytes) < 3200:
        return "", 0.0, 0
    pcm_i16 = np.frombuffer(pcm_bytes[: len(pcm_bytes) - (len(pcm_bytes) % 2)], dtype="<i2")
    vad_out = run_strict_causal_vad(pcm_i16, tail_silence_s=1.0)
    segs = getattr(vad_out, "speech_events", None) or getattr(vad_out, "segments", None) or []
    if not segs:
        return "", 0.0, 0

    chosen = segs[-2:]
    texts: List[str] = []
    total_asr_ms = 0.0
    for seg in chosen:
        if isinstance(seg, dict):
            s_s = float(seg.get("start_s", seg.get("onset_s", 0.0)))
            e_s = float(seg.get("end_s", seg.get("endpoint_s", seg.get("speech_end_s", 0.0))))
        elif isinstance(seg, (tuple, list)) and len(seg) >= 2:
            s_s, e_s = float(seg[0]), float(seg[1])
        else:
            s_s = float(getattr(seg, "start_s", getattr(seg, "onset_s", 0.0)))
            e_s = float(getattr(seg, "end_s", getattr(seg, "endpoint_s", 0.0)))
        i0 = max(0, int(s_s * 16000) * 2)
        i1 = min(len(pcm_bytes), int(e_s * 16000) * 2)
        chunk = pcm_bytes[i0:i1]
        if len(chunk) < 1600:
            continue
        req = urllib.request.Request(
            f"{asr_url.rstrip('/')}/transcribe",
            data=chunk,
            headers={"Content-Type": "application/octet-stream"},
            method="POST",
        )
        t_a = time.monotonic()
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            res = json.loads(resp.read().decode("utf-8"))
        total_asr_ms += (time.monotonic() - t_a) * 1000.0
        txt = str(res.get("text") or "").strip()
        if txt:
            texts.append(txt)
    return " ".join(texts).strip(), round(total_asr_ms, 1), len(segs)


def call_vlm_with_logprobs(
    *,
    vlm_url: str,
    model_name: str,
    sys_prompt: str,
    user_text: str,
    jpeg_bytes: bytes,
    max_tokens: int = 220,
) -> Dict[str, Any]:
    b64 = base64.b64encode(jpeg_bytes).decode("ascii") if jpeg_bytes else ""
    content: Any = (
        [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            {"type": "text", "text": user_text},
        ]
        if b64
        else user_text
    )
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": content},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "logprobs": True,
        "top_logprobs": 5,
    }
    req = urllib.request.Request(
        f"{vlm_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": "Bearer EMPTY", "Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=60.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    vlm_ms = (time.monotonic() - t0) * 1000.0
    choice = (data.get("choices") or [{}])[0]
    raw_text = str((choice.get("message") or {}).get("content") or "").strip()

    lp_content = ((choice.get("logprobs") or {}).get("content") or [])
    tok_lps: List[float] = []
    entropies: List[float] = []
    for item in lp_content:
        lp = item.get("logprob")
        if lp is not None:
            tok_lps.append(float(lp))
        tops = item.get("top_logprobs") or []
        if tops:
            ps = [math.exp(float(x["logprob"])) for x in tops if x.get("logprob") is not None]
            z = sum(ps) or 1.0
            ent = -sum((p / z) * math.log(max(p / z, 1e-12)) for p in ps)
            entropies.append(ent)

    return {
        "text": raw_text,
        "vlm_ms": round(vlm_ms, 1),
        "usage": data.get("usage") or {},
        "logprobs_summary": {
            "n_tokens": len(tok_lps),
            "mean_logprob": round(sum(tok_lps) / len(tok_lps), 5) if tok_lps else None,
            "mean_entropy": round(sum(entropies) / len(entropies), 5) if entropies else None,
            "first_5_tokens": [
                {"tok": x.get("token"), "lp": round(float(x.get("logprob", 0.0)), 4)}
                for x in lp_content[:5]
            ],
        },
        "input_summary": {
            "system_chars": len(sys_prompt),
            "user_text": user_text,
            "jpeg_bytes": len(jpeg_bytes),
        },
    }


def synthesize_voxcpm2(text: str, tts_url: str, wav_path: Path, voice: str = "casual_zh") -> Dict[str, Any]:
    """Stream real 24kHz PCM from dedicated VoxCPM2 server, recording exact TTFA & total latency."""
    t0 = time.monotonic()
    form = urllib.parse.urlencode({"text": text, "voice": voice}).encode("utf-8")
    req = urllib.request.Request(
        f"{tts_url.rstrip('/')}/api/generate-stream/start",
        data=form,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20.0) as resp:
        ack = json.loads(resp.read().decode("utf-8"))
    sid = str(ack.get("stream_id") or "")
    sr = int(ack.get("sample_rate") or 24000)
    if not sid:
        raise RuntimeError(f"VoxCPM2 start failed: {ack}")

    ttfa_ms = 0.0
    pcm_chunks: List[bytes] = []
    try:
        with urllib.request.urlopen(f"{tts_url.rstrip('/')}/api/generate-stream/{sid}/audio", timeout=45.0) as aresp:
            while True:
                ch = aresp.read(4096)
                if not ch:
                    break
                if ttfa_ms == 0.0:
                    ttfa_ms = (time.monotonic() - t0) * 1000.0
                pcm_chunks.append(ch)
    finally:
        try:
            creq = urllib.request.Request(
                f"{tts_url.rstrip('/')}/api/generate-stream/{sid}/close", data=b"", method="POST"
            )
            with urllib.request.urlopen(creq, timeout=5.0) as cr:
                cr.read()
        except Exception:
            pass

    total_ms = (time.monotonic() - t0) * 1000.0
    pcm = b"".join(pcm_chunks)
    if len(pcm) % 2 == 1:
        pcm = pcm[:-1]
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm)
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0 if pcm else np.zeros(1, dtype=np.float32)
    dur_s = len(samples) / float(sr) if pcm else 0.0
    rms = float(np.sqrt(np.mean(samples * samples))) if pcm else 0.0
    return {
        "tts_ttfa_ms": round(ttfa_ms, 1),
        "tts_total_ms": round(total_ms, 1),
        "audio_duration_s": round(dur_s, 3),
        "audio_rms": round(rms, 6),
        "audible": bool(dur_s >= 0.2 and rms >= 0.003),
    }


def detect_gate_trigger_mode(events_path: Path, emit_t_s: float) -> Tuple[str, float, float]:
    """Read exact gate trigger decision (`unlock:speak_err` vs `unlock:speak_qa`) at emit_t_s."""
    if not events_path.exists():
        return "unlock:speak_err", 0.0, 0.0
    best = ("unlock:speak_err", 0.0, 0.0)
    for line in events_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        o = json.loads(line)
        dec = str(o.get("gate_decision") or "")
        if dec.startswith("unlock:"):
            best = (dec, float(o.get("gate_s_t") or 0.0), float(o.get("gate_threshold") or 0.0))
            if abs(float(o.get("media_t_s") or 0.0) - emit_t_s) <= 1.5:
                return best
    return best


def main() -> None:
    _root = Path(os.environ.get("OMNITUTOR_ROOT", "./data"))
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, default=Path(os.environ.get("OMNITUTOR_MANIFEST", str(_root / "manifests_v278/eval_inputs_verified278.jsonl"))))
    p.add_argument("--dataset-dir", type=Path, default=Path(os.environ.get("OMNITUTOR_DATASET_DIR", str(_root / "dataset"))))
    p.add_argument("--gate-run-dir", type=Path, default=Path(os.environ.get("OMNITUTOR_GATE_RUN_DIR", str(_root / "runs/v8_clean/seic_gate_live_micro5k_a005"))))
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--vlm-url", default="http://127.0.0.1:28322/v1")
    p.add_argument("--vlm-model", default="Qwen3-VL-32B-Instruct")
    p.add_argument("--asr-url", default="http://127.0.0.1:28213")
    p.add_argument("--tts-url", default="http://127.0.0.1:18747")
    p.add_argument("--only-ids", default="", help="Comma-separated recording IDs for smoke test")
    args = p.parse_args()

    rows = [json.loads(l) for l in args.manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    only_set = {x.strip() for x in args.only_ids.split(",") if x.strip()}
    if only_set:
        rows = [r for r in rows if r["recording_id"] in only_set]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_results: List[Dict[str, Any]] = []
    t_start = time.monotonic()
    n_trig_done = 0

    for idx, item in enumerate(rows, 1):
        rid = item["recording_id"]
        cid = item["case_id"]
        gate_res_path = args.gate_run_dir / rid / "result.json"
        gate_ev_path = args.gate_run_dir / rid / "events.jsonl"
        gate_res = json.loads(gate_res_path.read_text(encoding="utf-8"))
        gate_utts = gate_res.get("utterances") or []
        case_out = args.out_dir / rid
        case_out.mkdir(parents=True, exist_ok=True)
        res_file = case_out / "result.json"

        if res_file.exists():
            prev = json.loads(res_file.read_text(encoding="utf-8"))
            if prev.get("done") and not prev.get("failed"):
                all_results.append(prev)
                continue

        if not gate_utts:
            rec = {
                "done": True,
                "recording_id": rid,
                "case_id": cid,
                "model_id": "seic-gate-minicpm-a0.05-plus-qwen3vl32b-voxcpm2",
                "supports_retraction": True,
                "supports_streaming_audio": True,
                "failed": False,
                "error_message": None,
                "utterances": [],
                "step_scores": gate_res.get("step_scores") or [],
                "telemetry": {
                    "gate_source": str(args.gate_run_dir),
                    "alpha": 0.05,
                    "conformal_threshold": (gate_res.get("telemetry") or {}).get("conformal_threshold"),
                    "gate_triggered": False,
                    "vlm_model": args.vlm_model,
                    "tts_backend": "voxcpm2",
                },
            }
            res_file.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
            (case_out / "utterances.json").write_text("[]", encoding="utf-8")
            all_results.append(rec)
            continue

        n_trig_done += 1
        u0 = gate_utts[0]
        emit_t_s = float(u0["emit_t_s"])
        gate_dec, gate_st, gate_thr = detect_gate_trigger_mode(gate_ev_path, emit_t_s)
        media_path = args.dataset_dir / item["media_file"]

        frames, pcm = extract_causal_frames_and_audio(media_path, emit_t_s)
        comp_jpeg, roi_bbox = build_dual_scale_composite(frames)
        asr_txt, asr_ms, n_vad_segs = transcribe_causal_speech(pcm, args.asr_url)

        hist = item.get("planned_history_messages") or []
        hist_str = ""
        if hist:
            lines = []
            for h in hist:
                role = "Student" if h.get("role") == "user" else "Tutor"
                lines.append(f"{role}: {h.get('content') or h.get('text') or ''}")
            hist_str = "\nPrior tutoring history:\n" + "\n".join(lines) + "\n"

        is_qa = ("qa" in gate_dec.lower()) or bool(asr_txt)
        sys_p = SYS_PROMPT_QA if is_qa else SYS_PROMPT_ERR
        speech_block = (
            f"\nCausal student speech transcript up to {emit_t_s:.1f}s: \"{asr_txt}\""
            if asr_txt
            else "\n(Student is working silently; no spoken query detected.)"
        )
        user_msg = (
            f"Subject: {item.get('subject', '')} | Task: {item.get('task_type', '')}\n"
            f"Problem statement: {item.get('problem_text', '')}"
            f"{hist_str}"
            f"{speech_block}\n"
            f"Gate trigger type: {gate_dec} at t={emit_t_s:.1f}s.\n"
            "Inspect the attached workspace image carefully and give a concise 1-2 sentence Socratic spoken response matching the student/problem language."
        )

        vlm_out = call_vlm_with_logprobs(
            vlm_url=args.vlm_url,
            model_name=args.vlm_model,
            sys_prompt=sys_p,
            user_text=user_msg,
            jpeg_bytes=comp_jpeg,
            max_tokens=220,
        )
        reply_text = vlm_out["text"]
        wav_name = "speech_turn_01.wav"
        tts_out = synthesize_voxcpm2(reply_text, args.tts_url, case_out / wav_name, voice="casual_zh")

        compute_ms = round(asr_ms + vlm_out["vlm_ms"] + tts_out["tts_ttfa_ms"], 1)
        playback_start = round(emit_t_s + compute_ms / 1000.0, 3)
        end_t_s = round(playback_start + tts_out["audio_duration_s"], 3)

        utt = {
            "emit_t_s": emit_t_s,
            "playback_start_t_s": playback_start,
            "end_t_s": end_t_s,
            "retract_t_s": u0.get("retract_t_s"),
            "retract_reason": u0.get("retract_reason"),
            "text": reply_text,
            "audio_wav": wav_name,
            "audio_duration_s": tts_out["audio_duration_s"],
            "audio_rms": tts_out["audio_rms"],
            "audible": tts_out["audible"],
            "compute_latency_ms": compute_ms,
            "asr_ms": asr_ms,
            "vlm_ms": vlm_out["vlm_ms"],
            "tts_ttfa_ms": tts_out["tts_ttfa_ms"],
            "tts_total_ms": tts_out["tts_total_ms"],
            "trigger_mode": gate_dec,
            "trigger_score": round(gate_st, 5),
            "conformal_threshold": round(gate_thr, 5),
        }
        rec = {
            "done": True,
            "recording_id": rid,
            "case_id": cid,
            "model_id": "seic-gate-minicpm-a0.05-plus-qwen3vl32b-voxcpm2",
            "supports_retraction": True,
            "supports_streaming_audio": True,
            "failed": False,
            "error_message": None,
            "utterances": [utt],
            "step_scores": gate_res.get("step_scores") or [],
            "telemetry": {
                "gate_source": str(args.gate_run_dir),
                "alpha": 0.05,
                "conformal_threshold": round(gate_thr, 5),
                "gate_triggered": True,
                "trigger_mode": gate_dec,
                "emit_t_s": emit_t_s,
                "causal_frames_used": len(frames),
                "roi_bbox": roi_bbox,
                "causal_asr_text": asr_txt,
                "causal_vad_segments": n_vad_segs,
                "vlm_model": args.vlm_model,
                "tts_backend": "voxcpm2",
                "latencies_ms": {
                    "asr_ms": asr_ms,
                    "vlm_ms": vlm_out["vlm_ms"],
                    "tts_ttfa_ms": tts_out["tts_ttfa_ms"],
                    "tts_total_ms": tts_out["tts_total_ms"],
                    "compute_latency_ms": compute_ms,
                },
                "input": vlm_out["input_summary"],
                "raw_output": reply_text,
                "usage": vlm_out["usage"],
                "logprobs": vlm_out["logprobs_summary"],
            },
        }
        res_file.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        (case_out / "utterances.json").write_text(json.dumps([utt], ensure_ascii=False, indent=2), encoding="utf-8")
        all_results.append(rec)
        print(
            f"[{idx}/{len(rows)} trig#{n_trig_done}] {rid} ({gate_dec} @{emit_t_s:.1f}s) "
            f"asr={asr_ms:.0f}ms vlm={vlm_out['vlm_ms']:.0f}ms tts={tts_out['tts_ttfa_ms']:.0f}ms "
            f"lp={vlm_out['logprobs_summary']['mean_logprob']} -> {reply_text[:68]}",
            flush=True,
        )

    with (args.out_dir / "model_runs.jsonl").open("w", encoding="utf-8") as f:
        for r in all_results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"DONE {len(all_results)} clips ({n_trig_done} triggered) in {time.monotonic()-t_start:.1f}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
