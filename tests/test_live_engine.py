#!/usr/bin/env python3
"""Deterministic unit & async integration tests for OmniTutor-SEIC Live Demo."""
from __future__ import annotations

import asyncio
import io
import json
import ast
import struct
import sys
import unittest
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1] / "live_demo"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from clients import LLMStreamStats, TTSStreamStats, load_keys, parse_json_obj  # noqa: E402
from seic_engine import (  # noqa: E402
    SEICLiveSession,
    _extract_partial_json_hint,
    _is_similar_error_sig,
    _split_ready_clause,
    analyze_ink_motion,
)
from server import decode_client_audio, pack_server_audio_frame  # noqa: E402


class FakeASR:
    def __init__(self, transcript: str = "老师第一步怎么做") -> None:
        self.transcript = transcript
        self.last_gpu_decode_ms = 24.5
        self.calls: List[bytes] = []

    async def transcribe_pcm16(self, pcm16: bytes, sample_rate: int = 16000) -> Tuple[str, float]:
        self.calls.append(pcm16)
        return self.transcript, 28.0


class FakeTTS:
    def __init__(self, chunk_delay_s: float = 0.01, num_chunks: int = 3) -> None:
        self.chunk_delay_s = chunk_delay_s
        self.num_chunks = num_chunks
        self.closed_sids: List[str] = []
        self._seq = 0

    async def stream_pcm24k(
        self,
        text: str,
        *,
        voice: str = "casual_zh",
        cancel_event: Optional[asyncio.Event] = None,
    ) -> Tuple[AsyncIterator[bytes], TTSStreamStats, str]:
        self._seq += 1
        sid = f"sid_{self._seq}"
        stats = TTSStreamStats(sample_rate=24000, first_audio_ms=42.0, total_ms=90.0)

        async def _gen() -> AsyncIterator[bytes]:
            for _ in range(self.num_chunks):
                if cancel_event is not None and cancel_event.is_set():
                    break
                await asyncio.sleep(self.chunk_delay_s)
                if cancel_event is not None and cancel_event.is_set():
                    break
                yield b"\x10\x00" * 2400  # 100ms at 24kHz Int16

        return _gen(), stats, sid

    async def synthesize_full_pcm24k(
        self,
        text: str,
        *,
        voice: str = "casual_zh",
        cancel_event: Optional[asyncio.Event] = None,
    ) -> Tuple[bytes, TTSStreamStats]:
        stats = TTSStreamStats(sample_rate=24000, first_audio_ms=35.0, total_ms=70.0, total_bytes=9600)
        await asyncio.sleep(self.chunk_delay_s)
        if cancel_event is not None and cancel_event.is_set():
            return b"", stats
        return b"\x10\x00" * 4800, stats

    async def close_stream(self, stream_id: str) -> None:
        self.closed_sids.append(stream_id)


class FakeVLM:
    def __init__(self) -> None:
        self.addressee_label = "TO_TUTOR"
        self.stream_tokens: List[str] = ["你可以先看看括号外面的3，", "应该乘给括号里的哪几项呢？"]
        self.token_delay_s: float = 0.005
        self.json_obs: Dict[str, Any] = {}

    async def classify_addressee(
        self,
        *,
        utterance: str,
        problem_text: str = "",
        last_tutor_text: str = "",
        since_tutor_s: float = 999.0,
    ) -> Tuple[str, float]:
        return self.addressee_label, 48.0

    async def infer_json(
        self,
        *,
        preset_id: str,
        system_prompt: str,
        user_text: str,
        jpegs: Optional[List[bytes]] = None,
        max_tokens: int = 520,
        temperature: float = 0.1,
    ) -> Tuple[Dict[str, Any], float, str]:
        await asyncio.sleep(self.token_delay_s)
        return dict(self.json_obs), 120.0, json.dumps(self.json_obs, ensure_ascii=False)

    async def stream_text(
        self,
        *,
        preset_id: str,
        system_prompt: str,
        user_text: str,
        jpegs: Optional[List[bytes]] = None,
        max_tokens: int = 420,
        temperature: float = 0.2,
        cancel_event: Optional[asyncio.Event] = None,
        stats: Optional[LLMStreamStats] = None,
    ) -> AsyncIterator[str]:
        if stats is not None:
            stats.used_model_id = preset_id
            stats.ttft_ms = 65.0
        for tok in list(self.stream_tokens):
            if cancel_event is not None and cancel_event.is_set():
                break
            await asyncio.sleep(self.token_delay_s)
            if cancel_event is not None and cancel_event.is_set():
                break
            yield tok
        if stats is not None:
            stats.total_ms = 140.0


def _make_board_jpeg(draw_text: str = "") -> bytes:
    img = Image.new("RGB", (640, 420), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([10, 10, 630, 58], fill=(242, 246, 252))
    if draw_text:
        # Draw dark strokes in the handwriting region
        draw.line([(120, 150), (360, 150)], fill=(20, 20, 20), width=6)
        draw.line([(160, 130), (160, 190)], fill=(20, 20, 20), width=6)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=82)
    return buf.getvalue()


class TestLiveDemoInvariants(unittest.IsolatedAsyncioTestCase):
    def test_01_syntax_compile(self) -> None:
        for rel in ("clients.py", "server.py", "seic_engine.py"):
            ast.parse((ROOT / rel).read_text(encoding="utf-8"), filename=str(ROOT / rel))

    def test_02_audio_protocol_framing(self) -> None:
        # Server APCM framing carries exact uint32LE reply_id
        pcm = b"\x01\x02" * 160
        framed = pack_server_audio_frame(42, pcm)
        self.assertEqual(framed[:4], b"APCM")
        rid = struct.unpack("<I", framed[4:8])[0]
        self.assertEqual(rid, 42)
        self.assertEqual(framed[8:], pcm)

        # Client ULAW decoding produces 2x Int16 PCM bytes
        ulaw = b"ULAW" + bytes([0xFF, 0x7F, 0x80, 0x00] * 40)
        dec = decode_client_audio(ulaw)
        self.assertEqual(len(dec), 160 * 2)

    def test_03_streaming_verify_first_json_extractor(self) -> None:
        # 1. Valid step -> immediate silence (False)
        clean_json = (
            '{"visibility":"clear","writing_state":"completed_step","crossed_out_lines":"",'
            '"crossed_out_or_erased":false,"student_work":"3x+15=12","latest_step_valid":true,'
            '"verification":"展开正确","has_confirmed_error":false,"confidence":95,"error_signature":"","hint_text":""'
        )
        sp, hint, closed = _extract_partial_json_hint(clean_json)
        self.assertIs(sp, False)
        self.assertEqual(hint, "")
        self.assertTrue(closed)

        # 2. Strikethrough self-repair -> silence even if malformed model set has_confirmed_error
        crossed_json = (
            '{"visibility":"clear","writing_state":"self_correcting","crossed_out_lines":"3x+5=12",'
            '"crossed_out_or_erased":true,"student_work":"","latest_step_valid":false,'
            '"verification":"已划掉","has_confirmed_error":true,"confidence":90,"hint_text":"别说"'
        )
        sp2, _, _ = _extract_partial_json_hint(crossed_json)
        self.assertIs(sp2, False)

        # 3. Genuine confirmed error -> must NOT abort when "95" arrives split across tokens ("9" then "5,")!
        half_conf = (
            '{"visibility":"clear","writing_state":"completed_step","crossed_out_lines":"",'
            '"crossed_out_or_erased":false,"student_work":"3x+5=12","latest_step_valid":false,'
            '"verification":"3未乘5","has_confirmed_error":true,"confidence":9'
        )
        sp_half, _, _ = _extract_partial_json_hint(half_conf)
        self.assertIsNone(sp_half, "Incomplete confidence digit '9' without delimiter must wait (None), NOT abort!")

        # Also verify [0, 1] scale confidence (e.g. confidence: 1 or 0.96) works seamlessly
        partial_err = (
            '{"visibility":"clear","writing_state":"completed_step","crossed_out_lines":"",'
            '"crossed_out_or_erased":false,"student_work":"3x+5=12","latest_step_valid":false,'
            '"verification":"3未乘5","has_confirmed_error":true,"confidence":0.96,'
            '"error_signature":"去括号漏乘常数项5","hint_text":"你去括号的时候，括号外的3要不要也乘给5呢？'
        )
        sp3, h3, cl3 = _extract_partial_json_hint(partial_err)
        self.assertIs(sp3, True)
        self.assertFalse(cl3)
        c1, rest = _split_ready_clause(h3, is_first=True)
        self.assertEqual(c1, "你去括号的时候，括号外的3要不要也乘给5呢？")
        self.assertEqual(rest, "")

    def test_04_causal_timeline_propagation(self) -> None:
        sent_json: List[Dict[str, Any]] = []
        sess = SEICLiveSession(
            vlm=FakeVLM(),  # type: ignore[arg-type]
            asr=FakeASR(),  # type: ignore[arg-type]
            tts=FakeTTS(),  # type: ignore[arg-type]
            send_json=lambda m: self._collect_json(sent_json, m),
            send_audio_pcm=lambda rid, b: self._noop_audio(rid, b),
        )
        try:
            # Step 1 wrong, Step 2 derived -> Step 1 is error, Step 2 becomes doubt
            sess._reconcile_timeline(
                [
                    {"step": "3x + 5 = 12", "status": "error", "note": "去括号漏乘5"},
                    {"step": "3x = 7", "status": "ok", "note": ""},
                ],
                student_work="3x = 7",
                writing_state="completed_step",
                has_confirmed_error=True,
                error_signature="去括号漏乘5",
            )
            self.assertEqual([s.status for s in sess.problem_state.steps], ["error", "doubt"])
            self.assertFalse(sess.problem_state.solved)

            # Student crosses out 3x+5=12 and writes 3x+15=12 -> marked fixed!
            root_fixed, has_err = sess._reconcile_timeline(
                [{"step": "3x + 15 = 12", "status": "ok", "note": ""}],
                student_work="3x + 15 = 12",
                writing_state="completed_step",
                has_confirmed_error=False,
                crossed_lines_raw="3x + 5 = 12",
                latest_step_valid=True,
            )
            self.assertTrue(root_fixed)
            self.assertFalse(has_err)
            self.assertEqual(sess.problem_state.steps[0].status, "fixed")

            # Student finishes x = -1 -> solved!
            sess._reconcile_timeline(
                [
                    {"step": "3x + 15 = 12", "status": "ok", "note": ""},
                    {"step": "x = -1", "status": "ok", "note": ""},
                ],
                student_work="x = -1",
                writing_state="completed_step",
                has_confirmed_error=False,
                problem_solved=True,
                latest_step_valid=True,
            )
            self.assertTrue(sess.problem_state.solved)
            self.assertEqual(sess.problem_state.status_summary(), "solved")
        finally:
            sess.close()

    async def _collect_json(self, target: List[Dict[str, Any]], msg: Dict[str, Any]) -> None:
        target.append(msg)

    async def _noop_audio(self, rid: int, pcm: bytes) -> None:
        pass

    async def test_05_fail_closed_addressee_gate(self) -> None:
        sent_json: List[Dict[str, Any]] = []
        sent_audio: List[Tuple[int, bytes]] = []
        vlm = FakeVLM()
        vlm.addressee_label = "UNKNOWN"  # Simulate router timeout / outage
        sess = SEICLiveSession(
            vlm=vlm,  # type: ignore[arg-type]
            asr=FakeASR(),  # type: ignore[arg-type]
            tts=FakeTTS(),  # type: ignore[arg-type]
            send_json=lambda m: self._collect_json(sent_json, m),
            send_audio_pcm=lambda rid, b: self._collect_audio(sent_audio, rid, b),
        )
        try:
            await sess.handle_user_transcript("妈今晚吃啥呀", is_simulated=True)
            self.assertEqual(len(sent_audio), 0, "Fail-closed addressee gate must NEVER speak on UNKNOWN!")
            self.assertTrue(any(m.get("type") == "event" and m.get("kind") == "silent" for m in sent_json))
        finally:
            sess.close()

    async def _collect_audio(self, target: List[Tuple[int, bytes]], rid: int, pcm: bytes) -> None:
        target.append((rid, pcm))

    async def test_06_streaming_visual_discovery_speaks_and_updates_timeline(self) -> None:
        sent_json: List[Dict[str, Any]] = []
        sent_audio: List[Tuple[int, bytes]] = []
        vlm = FakeVLM()
        full_err_json = (
            '{"visibility":"clear","writing_state":"completed_step","crossed_out_lines":"",'
            '"crossed_out_or_erased":false,"student_work":"3x+5=12","latest_step_valid":false,'
            '"verification":"去括号3未乘5","has_confirmed_error":true,"confidence":96,'
            '"error_signature":"去括号漏乘常数项5",'
            '"hint_text":"你去括号的时候，括号外的3是不是也要乘给5呀？",'
            '"problem_solved":false,"detected_problem":"","switched_to_new_problem":false,'
            '"step_timeline":[{"step":"3x+5=12","status":"error","note":"去括号漏乘5"}]}'
        )
        # Stream in 25-char chunks
        vlm.stream_tokens = [full_err_json[i : i + 25] for i in range(0, len(full_err_json), 25)]
        sess = SEICLiveSession(
            vlm=vlm,  # type: ignore[arg-type]
            asr=FakeASR(),  # type: ignore[arg-type]
            tts=FakeTTS(chunk_delay_s=0.005, num_chunks=2),  # type: ignore[arg-type]
            send_json=lambda m: self._collect_json(sent_json, m),
            send_audio_pcm=lambda rid, b: self._collect_audio(sent_audio, rid, b),
        )
        try:
            blank = _make_board_jpeg("")
            ink = _make_board_jpeg("3x+5=12")
            await sess.on_video_frame(blank, "board")
            await sess.on_video_frame(ink, "board")
            sess.last_motion_at = sess.last_motion_at - 0.6  # simulate pen settled
            await sess._maybe_trigger_visual()
            if sess._active_visual_task:
                await sess._active_visual_task
            self.assertGreater(len(sent_audio), 0, "Streaming Verify-First should emit audio chunks!")
            self.assertEqual(len(sess.problem_state.steps), 1)
            self.assertEqual(sess.problem_state.steps[0].status, "error")
        finally:
            sess.close()

    async def test_07_epoch_isolation_on_reset_and_pause(self) -> None:
        sent_json: List[Dict[str, Any]] = []
        sent_audio: List[Tuple[int, bytes]] = []
        vlm = FakeVLM()
        vlm.token_delay_s = 0.04
        sess = SEICLiveSession(
            vlm=vlm,  # type: ignore[arg-type]
            asr=FakeASR(),  # type: ignore[arg-type]
            tts=FakeTTS(chunk_delay_s=0.04, num_chunks=5),  # type: ignore[arg-type]
            send_json=lambda m: self._collect_json(sent_json, m),
            send_audio_pcm=lambda rid, b: self._collect_audio(sent_audio, rid, b),
        )
        try:
            speak_task = asyncio.create_task(
                sess.handle_user_transcript("老师第一步怎么做？", is_simulated=True)
            )
            await asyncio.sleep(0.06)
            await sess.reset_problem_async("解方程：2x - 6 = 4")
            await speak_task
            self.assertFalse(sess.is_speaking)
            self.assertEqual(sess.problem_state.active_problem, "解方程：2x - 6 = 4")
            self.assertEqual(len(sess.history), 0, "Old cancelled reply must NOT leak into new problem history!")

            await sess.pause_session()
            count_before = len(sent_audio)
            await sess.handle_user_transcript("暂停后说话不应出声", is_simulated=True)
            self.assertEqual(len(sent_audio), count_before, "Paused session must strictly reject speech/audio!")
        finally:
            sess.close()

    async def test_08_barge_in_no_duplicate_fifth_chunk(self) -> None:
        sent_json: List[Dict[str, Any]] = []
        asr = FakeASR("老师我懂了")
        sess = SEICLiveSession(
            vlm=FakeVLM(),  # type: ignore[arg-type]
            asr=asr,  # type: ignore[arg-type]
            tts=FakeTTS(),  # type: ignore[arg-type]
            send_json=lambda m: self._collect_json(sent_json, m),
            send_audio_pcm=lambda rid, b: self._noop_audio(rid, b),
        )
        try:
            sess.is_speaking = True
            sess.speak_started_at = 0.0  # well past 0.42s guard
            # Create 5 distinct loud 40ms packets (640 samples = 1280 bytes each)
            packets = []
            for k in range(1, 6):
                arr = np.full(640, 6000 + k * 100, dtype="<i2")
                packets.append(arr.tobytes())
            for pkt in packets:
                await sess.on_audio_pcm16(pkt)
            self.assertTrue(sess.vad_active)
            # vad_buf must equal exact concatenation of packets[0..4] (5 * 1280 = 6400 bytes), NOT 6 * 1280!
            self.assertEqual(len(sess.vad_buf), 5 * 1280)
            self.assertEqual(bytes(sess.vad_buf), b"".join(packets))
        finally:
            sess.close()

    async def test_09_serialized_playback_owner_safety(self) -> None:
        sent_json: List[Dict[str, Any]] = []
        sent_audio: List[Tuple[int, bytes]] = []
        sess = SEICLiveSession(
            vlm=FakeVLM(),  # type: ignore[arg-type]
            asr=FakeASR(),  # type: ignore[arg-type]
            tts=FakeTTS(chunk_delay_s=0.03, num_chunks=4),  # type: ignore[arg-type]
            send_json=lambda m: self._collect_json(sent_json, m),
            send_audio_pcm=lambda rid, b: self._collect_audio(sent_audio, rid, b),
        )
        try:
            t1 = asyncio.create_task(sess._speak_text(text="第一句讲解比较长。", source="test1"))
            await asyncio.sleep(0.04)
            t2 = asyncio.create_task(sess._speak_text(text="第二句接管播报。", source="test2"))
            await asyncio.gather(t1, t2)
            rids = [rid for rid, _ in sent_audio]
            # Audio chunks from rid=2 must never interleave before rid=1 ends
            self.assertEqual(rids, sorted(rids), "Audio chunks across reply_ids must be strictly serialized!")
            self.assertFalse(sess.is_speaking)
            self.assertEqual(sess.active_owner_rid, 0)
        finally:
            sess.close()


    def test_10_keys_example_config_loader(self) -> None:
        cfg = load_keys(ROOT / "keys.example.json")
        self.assertIn("volcengine_ark_api_key", cfg)
        self.assertIn("neorouter_api_key", cfg)
        self.assertIn("sensevoice_urls", cfg)
        self.assertIn("voxcpm2_urls", cfg)


if __name__ == "__main__":
    unittest.main()
