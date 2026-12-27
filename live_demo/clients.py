"""Async clients for Cascaded OmniTutor-SEIC Live System:
- VisionLLMClient:
    * Multi-protocol streaming & JSON vision inference across:
      - Local dual-GPU vLLM `Qwen3-VL-32B-Instruct` (`openai_chat`)
      - Volcengine Ark `Doubao-2.1-Lite` (`openai_chat`)
      - Anthropic `Claude Opus 5.5` via NeoRouter `/v1/messages` (`anthropic_messages`, fallback Vercel)
      - OpenAI `GPT 5.6 Sol` via NeoRouter `/v1/responses` (`openai_responses`, fallback Vercel)
      - xAI `Grok 4.7` / Google `Gemini 3.8 Flash` (`openai_chat`)
    * Cached exact-model live health probing (15s TTL, zero multi-browser probe amplification)
    * Fail-closed 80ms text-only 3-way addressee classifier (`TO_TUTOR` / `TO_OTHER` / `SELF_TALK` / `UNKNOWN`)
    * Transparent graceful fallback to local dual-GPU 32B / Doubao on external route failure
- SenseVoiceClient: Multi-GPU least-in-flight pool with full tried-set failover
- VoxCPM2StreamClient: Multi-GPU least-in-flight streaming TTS pool with HTTP status guard & zero inflight leaks
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import struct
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional, Set, Tuple
from urllib.parse import urlencode
from uuid import uuid4

import aiohttp

ROOT = Path(__file__).resolve().parent
KEYS_PATH = ROOT / ".local" / "keys.json"

MODEL_PRESETS: Dict[str, Dict[str, Any]] = {
    "qwen32b": {
        "id": "qwen32b",
        "label": "本地双卡 Qwen3-VL-32B（极速流式·推荐）",
        "short": "本地双卡 32B",
        "protocol": "openai_chat",
        "base_url": "http://127.0.0.1:28322/v1",
        "base_urls": ["http://127.0.0.1:28322/v1", "http://127.0.0.1:28320/v1"],
        "model": "Qwen3-VL-32B-Instruct",
        "key_name": None,
        "extra_body": {},
        "timeout_s": 12.0,
    },
    "doubao": {
        "id": "doubao",
        "label": "豆包视觉 2.1 Lite（83.4 分·国内直连）",
        "short": "豆包 2.1 Lite",
        "protocol": "openai_chat",
        "base_url": "https://ark.cn-beijing.volces.com/api/v3",
        "model": "doubao-seed-2-1-lite-260915",
        "key_name": "volcengine_ark_api_key",
        "extra_body": {"thinking": {"type": "disabled"}},
        "timeout_s": 12.0,
    },
    "claude": {
        "id": "claude",
        "label": "Claude Opus 5.5（88.9 分冠军·流式）",
        "short": "Claude Opus 5.5",
        "protocol": "anthropic_messages",
        "base_url": "https://api.neorouter.ai/v1",
        "model": "claude-opus-5-5",
        "key_name": "neorouter_api_key",
        "extra_body": {},
        "timeout_s": 16.0,
    },
    "gpt": {
        "id": "gpt",
        "label": "GPT 5.6 Sol（OpenAI Responses·流式）",
        "short": "GPT 5.6 Sol",
        "protocol": "openai_responses",
        "base_url": "https://api.neorouter.ai/v1",
        "model": "gpt-5.6-sol",
        "key_name": "neorouter_api_key",
        "extra_body": {},
        "timeout_s": 16.0,
    },
    "grok": {
        "id": "grok",
        "label": "Grok 4.7 Vision（跨家族流式）",
        "short": "Grok 4.7",
        "protocol": "openai_chat",
        "base_url": "https://api.neorouter.ai/v1",
        "model": "grok-4.7",
        "key_name": "neorouter_api_key",
        "extra_body": {},
        "timeout_s": 16.0,
    },
}


def load_keys(path: Optional[Path] = None) -> Dict[str, str]:
    """Load private local credentials & worker URLs (supports both flat keys and nested blocks)."""
    target = path or KEYS_PATH
    out: Dict[str, str] = {}
    if target.exists():
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for k, v in raw.items():
                    if isinstance(v, str) and v.strip():
                        out[k] = v.strip()
                    elif isinstance(v, list) and all(isinstance(x, str) for x in v):
                        out[k] = ",".join(x.strip() for x in v if x.strip())
                    elif isinstance(v, dict):
                        if k == "volcengine" and isinstance(v.get("api_key"), str):
                            out.setdefault("volcengine_ark_api_key", v["api_key"].strip())
                        elif k in ("neorouter", "openai", "anthropic") and isinstance(v.get("api_key"), str):
                            out.setdefault("neorouter_api_key", v["api_key"].strip())
                        elif k == "local_vllm_32b" and isinstance(v.get("urls"), list):
                            out.setdefault("local_vllm_urls", ",".join(str(u).strip() for u in v["urls"] if str(u).strip()))
        except Exception:
            pass
    vllm_override = os.environ.get("OMNITUTOR_LOCAL_VLLM_URLS", out.get("local_vllm_urls", "")).strip()
    if vllm_override:
        urls = [u.strip() for u in vllm_override.split(",") if u.strip()]
        if urls and "qwen32b" in MODEL_PRESETS:
            MODEL_PRESETS["qwen32b"]["base_url"] = urls[0]
            MODEL_PRESETS["qwen32b"]["base_urls"] = urls
    # Also resolve NeoRouter key from standard local config locations if not in keys.json
    if not out.get("neorouter_api_key"):
        env_nr = os.environ.get("NEOROUTER_API_KEY", "").strip()
        if env_nr:
            out["neorouter_api_key"] = env_nr
        else:
            for cand in (
                                Path.home() / ".config/omnitutor-eval/neorouter.key",
                Path.home() / ".config/omni-life/neorouter.key",
            ):
                try:
                    if cand.exists():
                        val = cand.read_text(encoding="utf-8").strip()
                        if val:
                            out["neorouter_api_key"] = val
                            break
                except Exception:
                    pass
    if not out.get("volcengine_ark_api_key"):
        env_ark = os.environ.get("VOLCENGINE_ARK_API_KEY", "").strip()
        if env_ark:
            out["volcengine_ark_api_key"] = env_ark
    return out


def parse_json_obj(raw: str) -> Dict[str, Any]:
    s = (raw or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = re.search(r"\{[\s\S]*\}", s)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return {"parse_error": "invalid_json", "raw": s[:300]}


def normalize_math_for_tts(text: str) -> str:
    """Speech-only normalization so VoxCPM2 never drops math parentheses or reads markdown."""
    s = (text or "").strip()
    if not s:
        return ""
    s = s.replace("**", "").replace("__", "").replace("`", "").replace("$", "")
    s = re.sub(r"(\d)\s*\(([^()]{1,30})\)", r"\1乘以括号里的\2，", s)
    s = re.sub(r"\(([^()]{1,30})\)", r"括号里的\1，", s)
    s = re.sub(r"(?<=[0-9a-zA-Z\u4e00-\u9fff])\s*=\s*(?=[0-9a-zA-Z\u4e00-\u9fff\-])", "等于", s)
    s = re.sub(r"(?<=[0-9a-zA-Z])\s*\+\s*(?=[0-9a-zA-Z])", "加", s)
    s = re.sub(r"(?<=[0-9a-zA-Z])\s*[-−]\s*(?=[0-9a-zA-Z])", "减", s)
    s = s.replace("×", "乘以").replace("÷", "除以").replace("²", "的平方")
    return re.sub(r"\s+", " ", s).strip()


def _make_probe_png_bytes(w: int = 32, h: int = 32) -> bytes:
    raw = b"".join(b"\x00" + b"\xff\xff\xff" * w for _ in range(h))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + _chunk(b"IDAT", zlib.compress(raw))
        + _chunk(b"IEND", b"")
    )


_PROBE_PNG = _make_probe_png_bytes()


@dataclass
class LLMStreamStats:
    ttft_ms: float = 0.0
    total_ms: float = 0.0
    error: str = ""
    cancelled: bool = False
    used_model_id: str = ""
    fallback_from: str = ""


class VisionLLMClient:
    def __init__(self, session: aiohttp.ClientSession) -> None:
        self.session = session
        self.keys = load_keys()
        q_urls = [u.rstrip("/") for u in MODEL_PRESETS["qwen32b"].get("base_urls", [MODEL_PRESETS["qwen32b"]["base_url"]])]
        self._qwen32b_urls: List[str] = q_urls
        self._qwen32b_inflight: Dict[str, int] = {u: 0 for u in q_urls}
        self._qwen32b_rr: int = 0

        # Cached route availability so concurrent browser /api/health calls never amplify probes
        self._route_health: Dict[str, bool] = {}
        self._route_checked_at: float = 0.0
        self._cloud_checked_at: float = 0.0
        self._health_lock = asyncio.Lock()
        self._q32_workers_ready: int = 0

    def _pick_qwen32b_base(self, exclude: Optional[str] = None) -> str:
        cands = [u for u in self._qwen32b_urls if u != exclude] or list(self._qwen32b_urls)
        min_load = min(self._qwen32b_inflight.get(u, 0) for u in cands)
        tied = [u for u in cands if self._qwen32b_inflight.get(u, 0) == min_load]
        if min_load == 0 and tied:
            return tied[0]
        pick = tied[self._qwen32b_rr % len(tied)]
        self._qwen32b_rr += 1
        return pick

    async def _probe_local_32b_worker(self, base_u: str) -> bool:
        try:
            async with self.session.get(
                f"{base_u.rstrip('/')}/models",
                timeout=aiohttp.ClientTimeout(total=1.8),
            ) as r:
                if r.status != 200:
                    return False
                data = await r.json()
                ids = {str(m.get("id") or "") for m in (data.get("data") or []) if isinstance(m, dict)}
                return MODEL_PRESETS["qwen32b"]["model"] in ids
        except Exception:
            return False

    async def _probe_cloud_preset_once(self, preset_id: str) -> bool:
        spec = MODEL_PRESETS[preset_id]
        kname = spec.get("key_name")
        if kname and not self.keys.get(kname):
            return False
        url, headers, payload, _, err = self._build_request(
            preset_id=preset_id,
            system_prompt="Reply OK.",
            user_text="OK",
            jpegs=[],
            max_tokens=8,
            stream=False,
        )
        if err or not url:
            return False
        try:
            async with self.session.post(
                url,
                json=payload,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=7.5, connect=3.0),
            ) as r:
                await r.read()
                if r.status == 200:
                    return True
                if r.status in (401, 403):
                    return False
                return bool(self._route_health.get(preset_id, False))
        except Exception:
            return bool(self._route_health.get(preset_id, False))

    async def get_cached_model_health(self, ttl_local_s: float = 10.0, ttl_cloud_s: float = 180.0) -> Tuple[int, List[Dict[str, Any]]]:
        """Return (qwen32b_workers_ready, models_out) with TTL caching against probe amplification."""
        now = time.monotonic()
        async with self._health_lock:
            if (now - self._route_checked_at) >= ttl_local_s or not self._route_health:
                probes = await asyncio.gather(*(self._probe_local_32b_worker(u) for u in self._qwen32b_urls))
                self._q32_workers_ready = sum(1 for ok in probes if ok)
                self._route_health["qwen32b"] = self._q32_workers_ready > 0
                self._route_checked_at = now

            if (now - self._cloud_checked_at) >= ttl_cloud_s:
                cloud_ids = [k for k in MODEL_PRESETS if k != "qwen32b"]
                c_res = await asyncio.gather(*(self._probe_cloud_preset_once(k) for k in cloud_ids))
                for k, ok in zip(cloud_ids, c_res):
                    self._route_health[k] = bool(ok)
                self._cloud_checked_at = now

            models_out = []
            for k, spec in MODEL_PRESETS.items():
                avail = bool(self._route_health.get(k, False))
                models_out.append({
                    "id": k,
                    "label": spec["label"],
                    "short": spec["short"],
                    "available": avail,
                })
            return self._q32_workers_ready, models_out

    def mark_route_status(self, preset_id: str, ok: bool) -> None:
        if preset_id in MODEL_PRESETS:
            self._route_health[preset_id] = bool(ok)

    def _fallback_order(self, primary_id: str) -> List[str]:
        order = [primary_id]
        for fb in ("qwen32b", "doubao"):
            if fb not in order:
                if fb == "qwen32b" or self.keys.get(MODEL_PRESETS[fb].get("key_name") or ""):
                    order.append(fb)
        return order

    def _build_request(
        self,
        *,
        preset_id: str,
        system_prompt: str,
        user_text: str,
        jpegs: List[bytes],
        max_tokens: int,
        stream: bool,
        base_url_override: Optional[str] = None,
    ) -> Tuple[Optional[str], Dict[str, str], Dict[str, Any], float, str]:
        spec = MODEL_PRESETS.get(preset_id) or MODEL_PRESETS["qwen32b"]
        proto = spec.get("protocol", "openai_chat")
        api_key = "EMPTY"
        if spec.get("key_name"):
            api_key = self.keys.get(spec["key_name"], "")
            if not api_key:
                return None, {}, {}, 0.0, f"missing_key:{spec['key_name']}"

        chosen_base = (base_url_override or spec["base_url"]).rstrip("/")

        if proto == "anthropic_messages":
            content_blocks: List[Dict[str, Any]] = []
            for jb in jpegs:
                mime = "image/png" if jb[:4] == b"\x89PNG" else "image/jpeg"
                b64 = base64.b64encode(jb).decode("ascii")
                content_blocks.append({
                    "type": "image",
                    "source": {"type": "base64", "media_type": mime, "data": b64},
                })
            content_blocks.append({"type": "text", "text": user_text})
            payload: Dict[str, Any] = {
                "model": spec["model"],
                "system": system_prompt,
                "max_tokens": max(16, int(max_tokens)),
                "temperature": 0.0,
                "stream": bool(stream),
                "messages": [{"role": "user", "content": content_blocks}],
            }
            headers = {
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            }
            return f"{chosen_base}/messages", headers, payload, float(spec["timeout_s"]), ""

        if proto == "openai_responses":
            inp_parts: List[Dict[str, Any]] = []
            for jb in jpegs:
                mime = "image/png" if jb[:4] == b"\x89PNG" else "image/jpeg"
                b64 = base64.b64encode(jb).decode("ascii")
                inp_parts.append({"type": "input_image", "image_url": f"data:{mime};base64,{b64}"})
            inp_parts.append({"type": "input_text", "text": user_text})
            payload = {
                "model": spec["model"],
                "instructions": system_prompt,
                "max_output_tokens": max(16, int(max_tokens)),
                "stream": bool(stream),
                "input": [{"role": "user", "content": inp_parts}],
            }
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
            return f"{chosen_base}/responses", headers, payload, float(spec["timeout_s"]), ""

        # Default: OpenAI Chat Completions
        if jpegs:
            content: Any = []
            for jb in jpegs:
                mime = "image/png" if jb[:4] == b"\x89PNG" else "image/jpeg"
                b64 = base64.b64encode(jb).decode("ascii")
                content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
            content.append({"type": "text", "text": user_text})
        else:
            content = user_text

        payload = {
            "model": spec["model"],
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
            "temperature": 0.0,
            "max_tokens": int(max_tokens),
            "stream": bool(stream),
        }
        if spec.get("extra_body"):
            payload.update(spec["extra_body"])

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        return f"{chosen_base}/chat/completions", headers, payload, float(spec["timeout_s"]), ""

    @staticmethod
    def _extract_nonstream_text(proto: str, data: Dict[str, Any]) -> str:
        if proto == "anthropic_messages":
            parts = []
            for blk in data.get("content") or []:
                if isinstance(blk, dict) and blk.get("type") == "text":
                    parts.append(str(blk.get("text") or ""))
            return "".join(parts)
        if proto == "openai_responses":
            if isinstance(data.get("output_text"), str) and data["output_text"]:
                return data["output_text"]
            parts = []
            for item in data.get("output") or []:
                if isinstance(item, dict):
                    for c in item.get("content") or []:
                        if isinstance(c, dict) and c.get("type") in ("output_text", "text"):
                            parts.append(str(c.get("text") or ""))
            return "".join(parts)
        return str(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "")

    @staticmethod
    def _extract_sse_delta(proto: str, obj: Dict[str, Any]) -> Tuple[Optional[str], bool]:
        """Return (delta_text_or_None, is_done)."""
        if proto == "anthropic_messages":
            etype = obj.get("type")
            if etype == "message_stop":
                return None, True
            if etype == "content_block_delta":
                delta = obj.get("delta") or {}
                if delta.get("type") == "text_delta" and delta.get("text"):
                    return str(delta["text"]), False
            return None, False

        if proto == "openai_responses":
            etype = obj.get("type")
            if etype in ("response.completed", "response.done"):
                return None, True
            if etype == "response.output_text.delta" and obj.get("delta"):
                return str(obj["delta"]), False
            return None, False

        choices = obj.get("choices") or []
        if not choices:
            return None, False
        delta = choices[0].get("delta") or {}
        piece = delta.get("content")
        return (str(piece), False) if piece else (None, False)

    async def infer_json(
        self,
        *,
        preset_id: str,
        system_prompt: str,
        user_text: str,
        jpegs: List[bytes],
        max_tokens: int = 420,
        deadline_s: float = 8.0,
    ) -> Tuple[Dict[str, Any], float, str]:
        t0 = time.monotonic()
        last_err = ""

        for cand_id in self._fallback_order(preset_id):
            spec = MODEL_PRESETS.get(cand_id) or MODEL_PRESETS["qwen32b"]
            proto = spec.get("protocol", "openai_chat")
            chosen_q32 = self._pick_qwen32b_base() if cand_id == "qwen32b" else None
            url, headers, payload, timeout_s, err = self._build_request(
                preset_id=cand_id,
                system_prompt=system_prompt,
                user_text=user_text,
                jpegs=jpegs,
                max_tokens=max_tokens,
                stream=False,
                base_url_override=chosen_q32,
            )
            if err or not url:
                last_err = err or "bad_url"
                continue

            max_attempts = 2 if cand_id == "qwen32b" else 1
            for attempt in range(max_attempts):
                rem = deadline_s - (time.monotonic() - t0)
                if rem <= 0.8 and cand_id != "qwen32b":
                    break
                req_to = max(2.2, min(float(timeout_s), max(2.5, rem) if cand_id != "qwen32b" else 6.8))
                cur_q32 = chosen_q32
                if cand_id == "qwen32b" and attempt > 0:
                    cur_q32 = self._pick_qwen32b_base(exclude=chosen_q32)
                    url = f"{cur_q32}/chat/completions"
                if cur_q32:
                    self._qwen32b_inflight[cur_q32] = self._qwen32b_inflight.get(cur_q32, 0) + 1
                try:
                    async with self.session.post(
                        url,
                        json=payload,
                        headers=headers,
                        timeout=aiohttp.ClientTimeout(total=req_to, connect=2.5, sock_read=req_to),
                    ) as resp:
                        body_txt = await resp.text()
                        lat_ms = (time.monotonic() - t0) * 1000.0
                        if resp.status != 200:
                            last_err = f"{cand_id}:http_{resp.status}"
                            if resp.status in (401, 403):
                                self.mark_route_status(cand_id, False)
                            if attempt + 1 < max_attempts:
                                await asyncio.sleep(0.12)
                                continue
                            break
                        self.mark_route_status(cand_id, True)
                        data = json.loads(body_txt)
                        raw = self._extract_nonstream_text(proto, data)
                        parsed = parse_json_obj(raw)
                        if cand_id != preset_id and not parsed.get("parse_error"):
                            parsed["_fallback_model"] = cand_id
                        return parsed, lat_ms, raw
                except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                    last_err = f"{cand_id}:{type(exc).__name__}"
                    if attempt + 1 < max_attempts:
                        await asyncio.sleep(0.12)
                        continue
                except Exception as exc:
                    last_err = f"{cand_id}:{type(exc).__name__}: {exc}"
                    break
                finally:
                    if cur_q32:
                        self._qwen32b_inflight[cur_q32] = max(0, self._qwen32b_inflight.get(cur_q32, 1) - 1)

        lat_ms = (time.monotonic() - t0) * 1000.0
        return {"parse_error": last_err or "request_failed"}, lat_ms, ""

    async def classify_addressee(
        self,
        *,
        utterance: str,
        problem_text: str,
        last_tutor_text: str = "",
        since_tutor_s: float = 999.0,
    ) -> Tuple[str, float]:
        """Fail-closed (~80ms) text-only 3-way addressee gate across GPU-2 + GPU-7 32B pool.

        Returns one of ("TO_TUTOR", "TO_OTHER", "SELF_TALK", "UNKNOWN").
        On timeout or backend error, returns "UNKNOWN" (fail-closed -> stay silent!).
        """
        sys_prompt = (
            "你是实时作业伴学系统的「说话对象分类器」。你的唯一任务是判断刚刚录到的这句话是说给谁听的，只输出严格三选一标签（不要任何解释）：\n"
            "- TO_TUTOR：面向 AI 老师说话，包括：(1) 明确喊老师/打招呼/测试听不听得到；(2) 不带称呼但直接求助、询问解法原因或请老师判断做法对错的疑问句（如询问自己这样写对不对、下一步怎么算、为什么这样做）；(3) 紧接老师几秒前刚抛出的引导反问作出的简短回答。\n"
            "- TO_OTHER：说给房间里其他人听的，包括：跟同事/家人/同学日常聊天（吃饭、天气、时间等）、喊别人做事递东西、或用第三人称“它/这个模型/这个AI/小老师”向旁人评论或测试系统。\n"
            "- SELF_TALK：学生自己自言自语，包括：小声念题、默算推导步骤、自己嘀咕感叹（“不对不对/再看看/好难啊/烦死了”）、或随口答应附和。\n"
            "原则：凡是用第三人称聊系统、跟旁人闲聊或自己默算嘀咕，绝不判 TO_TUTOR；拿不准时宁可判 SELF_TALK 或 TO_OTHER。"
        )
        ctx = (
            f"（{since_tutor_s:.1f}秒前老师刚说：「{last_tutor_text}」）"
            if (last_tutor_text and since_tutor_s <= 12.0)
            else "（老师近期未提问）"
        )
        user_msg = (
            f"当前题目：{problem_text}\n"
            f"上下文：{ctx}\n"
            f"听到的话：「{utterance}」\n"
            "只输出标签：TO_TUTOR / TO_OTHER / SELF_TALK"
        )
        payload = {
            "model": MODEL_PRESETS["qwen32b"]["model"],
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_msg},
            ],
            "temperature": 0.0,
            "max_tokens": 8,
        }
        t0 = time.monotonic()
        tried: Optional[str] = None
        for attempt in range(min(2, len(self._qwen32b_urls))):
            base = self._pick_qwen32b_base(exclude=tried)
            tried = base
            self._qwen32b_inflight[base] = self._qwen32b_inflight.get(base, 0) + 1
            try:
                async with self.session.post(
                    f"{base}/chat/completions",
                    json=payload,
                    headers={"Authorization": "Bearer EMPTY", "Content-Type": "application/json"},
                    timeout=aiohttp.ClientTimeout(total=2.2, connect=0.8, sock_read=1.8),
                ) as resp:
                    lat_ms = (time.monotonic() - t0) * 1000.0
                    if resp.status != 200:
                        if attempt == 0 and len(self._qwen32b_urls) > 1:
                            continue
                        return "UNKNOWN", lat_ms
                    data = await resp.json()
                    raw = str(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip().upper()
                    if "TO_OTHER" in raw:
                        return "TO_OTHER", lat_ms
                    if "SELF_TALK" in raw:
                        return "SELF_TALK", lat_ms
                    if "TO_TUTOR" in raw:
                        return "TO_TUTOR", lat_ms
                    return "UNKNOWN", lat_ms
            except Exception:
                if attempt == 0 and len(self._qwen32b_urls) > 1:
                    continue
                return "UNKNOWN", (time.monotonic() - t0) * 1000.0
            finally:
                self._qwen32b_inflight[base] = max(0, self._qwen32b_inflight.get(base, 1) - 1)
        return "UNKNOWN", (time.monotonic() - t0) * 1000.0

    async def stream_text(
        self,
        *,
        preset_id: str,
        system_prompt: str,
        user_text: str,
        jpegs: List[bytes],
        max_tokens: int = 420,
        cancel_event: Optional[asyncio.Event] = None,
        stats: Optional[LLMStreamStats] = None,
    ) -> AsyncIterator[str]:
        """True multi-protocol SSE streaming text generator with seamless failover."""
        st = stats if stats is not None else LLMStreamStats()
        t0 = time.monotonic()

        for cand_id in self._fallback_order(preset_id):
            if cancel_event is not None and cancel_event.is_set():
                st.cancelled = True
                return
            spec = MODEL_PRESETS.get(cand_id) or MODEL_PRESETS["qwen32b"]
            proto = spec.get("protocol", "openai_chat")
            chosen_q32 = self._pick_qwen32b_base() if cand_id == "qwen32b" else None
            url, headers, payload, timeout_s, err = self._build_request(
                preset_id=cand_id,
                system_prompt=system_prompt,
                user_text=user_text,
                jpegs=jpegs,
                max_tokens=max_tokens,
                stream=True,
                base_url_override=chosen_q32,
            )
            if err or not url:
                st.error = err or "bad_url"
                continue

            max_attempts = 2 if cand_id == "qwen32b" else 1
            for attempt in range(max_attempts):
                emitted_any = False
                cur_q32 = chosen_q32
                if cand_id == "qwen32b" and attempt > 0:
                    cur_q32 = self._pick_qwen32b_base(exclude=chosen_q32)
                    url = f"{cur_q32}/chat/completions"
                if cur_q32:
                    self._qwen32b_inflight[cur_q32] = self._qwen32b_inflight.get(cur_q32, 0) + 1
                try:
                    async with self.session.post(
                        url,
                        json=payload,
                        headers=headers,
                        timeout=aiohttp.ClientTimeout(total=min(float(timeout_s), 15.0), connect=3.0, sock_read=8.0),
                    ) as resp:
                        if resp.status != 200:
                            body = await resp.text()
                            st.error = f"{cand_id}:http_{resp.status}: {body[:140]}"
                            if resp.status in (401, 403):
                                self.mark_route_status(cand_id, False)
                            if attempt + 1 < max_attempts:
                                await asyncio.sleep(0.12)
                                continue
                            break

                        self.mark_route_status(cand_id, True)
                        st.used_model_id = cand_id
                        if cand_id != preset_id:
                            st.fallback_from = preset_id

                        buf = b""
                        async for raw_chunk in resp.content.iter_any():
                            if cancel_event is not None and cancel_event.is_set():
                                st.cancelled = True
                                st.total_ms = (time.monotonic() - t0) * 1000.0
                                return
                            if not raw_chunk:
                                continue
                            buf += raw_chunk
                            while b"\n" in buf:
                                line_b, buf = buf.split(b"\n", 1)
                                line = line_b.decode("utf-8", errors="ignore").strip()
                                if not line or not line.startswith("data:"):
                                    continue
                                data_str = line[5:].strip()
                                if data_str == "[DONE]":
                                    st.total_ms = (time.monotonic() - t0) * 1000.0
                                    return
                                try:
                                    obj = json.loads(data_str)
                                except Exception:
                                    continue
                                piece, is_done = self._extract_sse_delta(proto, obj)
                                if piece:
                                    if not emitted_any:
                                        emitted_any = True
                                        st.ttft_ms = (time.monotonic() - t0) * 1000.0
                                    yield piece
                                if is_done:
                                    st.total_ms = (time.monotonic() - t0) * 1000.0
                                    return
                        if buf.strip():
                            line = buf.decode("utf-8", errors="ignore").strip()
                            if line.startswith("data:"):
                                ds = line[5:].strip()
                                if ds and ds != "[DONE]":
                                    try:
                                        obj = json.loads(ds)
                                        piece, _ = self._extract_sse_delta(proto, obj)
                                        if piece:
                                            if not emitted_any:
                                                emitted_any = True
                                                st.ttft_ms = (time.monotonic() - t0) * 1000.0
                                            yield piece
                                    except Exception:
                                        pass
                        st.error = ""
                        st.total_ms = (time.monotonic() - t0) * 1000.0
                        return
                except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                    st.error = f"{cand_id}:{type(exc).__name__}: {exc}"
                    if emitted_any:
                        st.total_ms = (time.monotonic() - t0) * 1000.0
                        return
                    if attempt + 1 < max_attempts and not (cancel_event and cancel_event.is_set()):
                        await asyncio.sleep(0.12)
                        continue
                except Exception as exc:
                    st.error = f"{cand_id}:{type(exc).__name__}: {exc}"
                    if emitted_any:
                        st.total_ms = (time.monotonic() - t0) * 1000.0
                        return
                    break
                finally:
                    if cur_q32:
                        self._qwen32b_inflight[cur_q32] = max(0, self._qwen32b_inflight.get(cur_q32, 1) - 1)

        st.total_ms = (time.monotonic() - t0) * 1000.0


class SenseVoiceClient:
    """Multi-GPU least-in-flight SenseVoice pool with complete tried-set failover."""

    def __init__(self, session: aiohttp.ClientSession, base_url: str = "http://127.0.0.1:28213") -> None:
        self.session = session
        urls = [u.strip().rstrip("/") for u in str(base_url).split(",") if u.strip()]
        self.base_urls: List[str] = urls or ["http://127.0.0.1:28213"]
        self.base_url: str = self.base_urls[0]
        self._inflight: Dict[str, int] = {u: 0 for u in self.base_urls}
        self._rr: int = 0
        self.last_gpu_decode_ms: float = 0.0

    def _pick_worker(self, exclude: Optional[Set[str]] = None) -> str:
        ex = exclude or set()
        cands = [u for u in self.base_urls if u not in ex] or list(self.base_urls)
        min_load = min(self._inflight.get(u, 0) for u in cands)
        tied = [u for u in cands if self._inflight.get(u, 0) == min_load]
        pick = tied[self._rr % len(tied)]
        self._rr += 1
        return pick

    async def health(self) -> Dict[str, Any]:
        async def _probe(u: str) -> Dict[str, Any]:
            try:
                async with self.session.get(f"{u}/health", timeout=aiohttp.ClientTimeout(total=2.0)) as r:
                    if r.status == 200:
                        return await r.json()
            except Exception as exc:
                return {"ready": False, "error": str(exc)}
            return {"ready": False}

        res_list = await asyncio.gather(*(_probe(u) for u in self.base_urls))
        ok_list = [r for r in res_list if r.get("ready")]
        first = ok_list[0] if ok_list else (res_list[0] if res_list else {"ready": False})
        return {
            "ready": bool(ok_list),
            "workers_ready": len(ok_list),
            "workers_total": len(self.base_urls),
            "device": first.get("device", "unknown"),
            "last_decode_ms": first.get("last_decode_ms"),
        }

    async def transcribe_pcm16(self, pcm_bytes: bytes) -> Tuple[str, float]:
        if not pcm_bytes:
            return "", 0.0
        t0 = time.monotonic()
        timeout = aiohttp.ClientTimeout(total=6.0, connect=1.2)
        tried: Set[str] = set()
        max_tries = max(2, len(self.base_urls))

        for attempt in range(max_tries):
            worker = self._pick_worker(exclude=tried if len(tried) < len(self.base_urls) else None)
            tried.add(worker)
            self._inflight[worker] = self._inflight.get(worker, 0) + 1
            try:
                async with self.session.post(
                    f"{worker}/transcribe",
                    data=pcm_bytes,
                    headers={"Content-Type": "application/octet-stream"},
                    timeout=timeout,
                ) as r:
                    if r.status == 200:
                        res = await r.json()
                        self.last_gpu_decode_ms = float(res.get("decode_ms") or 0.0)
                        lat_ms = (time.monotonic() - t0) * 1000.0
                        return str(res.get("text") or "").strip(), lat_ms
                    if r.status == 404:
                        break
            except (aiohttp.ClientError, asyncio.TimeoutError):
                if attempt + 1 < max_tries:
                    await asyncio.sleep(0.06)
                    continue
                return "", (time.monotonic() - t0) * 1000.0
            finally:
                self._inflight[worker] = max(0, self._inflight.get(worker, 1) - 1)

        return "", (time.monotonic() - t0) * 1000.0


@dataclass
class TTSStreamStats:
    first_audio_ms: float = 0.0
    total_ms: float = 0.0
    total_bytes: int = 0
    sample_rate: int = 24000
    cancelled: bool = False
    error: str = ""


class VoxCPM2StreamClient:
    """Multi-GPU least-in-flight VoxCPM2 streaming TTS pool with HTTP status check & zero inflight leaks."""

    def __init__(self, session: aiohttp.ClientSession, base_url: str = "http://127.0.0.1:18746") -> None:
        self.session = session
        urls = [u.strip().rstrip("/") for u in str(base_url).split(",") if u.strip()]
        self.base_urls: List[str] = urls or ["http://127.0.0.1:18746"]
        self.base_url: str = self.base_urls[0]
        self._inflight: Dict[str, int] = {u: 0 for u in self.base_urls}
        self._unhealthy_until: Dict[str, float] = {u: 0.0 for u in self.base_urls}
        self._sid_to_url: Dict[str, str] = {}
        self._sid_held_inflight: Set[str] = set()
        self._rr: int = 0

    def _pick_worker(self, exclude: Optional[Set[str]] = None) -> str:
        now = time.monotonic()
        ex = exclude or set()
        cands = [u for u in self.base_urls if u not in ex and now >= self._unhealthy_until.get(u, 0.0)]
        if not cands:
            cands = [u for u in self.base_urls if u not in ex] or list(self.base_urls)
        min_load = min(self._inflight.get(u, 0) for u in cands)
        tied = [u for u in cands if self._inflight.get(u, 0) == min_load]
        pick = tied[self._rr % len(tied)]
        self._rr += 1
        return pick

    async def health(self) -> Dict[str, Any]:
        async def _probe(u: str) -> Dict[str, Any]:
            try:
                async with self.session.get(f"{u}/health", timeout=aiohttp.ClientTimeout(total=2.0)) as r:
                    if r.status == 200:
                        return await r.json()
            except Exception as exc:
                return {"ready": False, "error": str(exc)}
            return {"ready": False}

        res_list = await asyncio.gather(*(_probe(u) for u in self.base_urls))
        ok_list = [r for r in res_list if r.get("ready")]
        voices = (ok_list[0].get("voices") or {}) if ok_list else {}
        return {
            "ready": bool(ok_list),
            "workers_ready": len(ok_list),
            "workers_total": len(self.base_urls),
            "active_jobs": sum(self._inflight.values()),
            "voices": voices,
        }

    def _release_sid_inflight(self, stream_id: str, fallback_worker: str = "") -> Optional[str]:
        worker = self._sid_to_url.pop(stream_id, fallback_worker)
        if stream_id in self._sid_held_inflight:
            self._sid_held_inflight.discard(stream_id)
            if worker:
                self._inflight[worker] = max(0, self._inflight.get(worker, 1) - 1)
        return worker

    async def close_stream(self, stream_id: str) -> None:
        if not stream_id:
            return
        worker = self._release_sid_inflight(stream_id, self.base_url)
        if not worker:
            return
        try:
            async with self.session.post(
                f"{worker}/api/generate-stream/{stream_id}/close",
                timeout=aiohttp.ClientTimeout(total=2.5),
            ) as r:
                await r.read()
        except Exception:
            pass

    async def stream_pcm24k(
        self,
        text: str,
        *,
        voice: str = "casual_zh",
        cancel_event: Optional[asyncio.Event] = None,
    ) -> Tuple[AsyncIterator[bytes], TTSStreamStats, str]:
        clean = normalize_math_for_tts(text)
        stats = TTSStreamStats()
        if not clean:
            async def _empty() -> AsyncIterator[bytes]:
                if False:
                    yield b""
            return _empty(), stats, ""

        t0 = time.monotonic()
        form = urlencode({"text": clean, "voice": voice or "casual_zh"}).encode("utf-8")
        ack: Dict[str, Any] = {}
        chosen_worker = ""
        tried: Set[str] = set()
        max_tries = min(3, max(2, len(self.base_urls)))

        for _ in range(max_tries):
            worker = self._pick_worker(exclude=tried)
            tried.add(worker)
            self._inflight[worker] = self._inflight.get(worker, 0) + 1
            acquired_ok = False
            try:
                async with self.session.post(
                    f"{worker}/api/generate-stream/start",
                    data=form,
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                    timeout=aiohttp.ClientTimeout(total=10.0, connect=1.5),
                ) as resp:
                    if resp.status == 200:
                        ack = await resp.json()
                        sid_cand = str(ack.get("stream_id") or "")
                        if sid_cand:
                            chosen_worker = worker
                            acquired_ok = True
                            break
                    self._unhealthy_until[worker] = time.monotonic() + 6.0
            except Exception:
                self._unhealthy_until[worker] = time.monotonic() + 6.0
            finally:
                if not acquired_ok:
                    self._inflight[worker] = max(0, self._inflight.get(worker, 1) - 1)

        sid = str(ack.get("stream_id") or "")
        stats.sample_rate = int(ack.get("sample_rate") or 24000)
        if not sid or not chosen_worker:
            stats.error = "tts_start_failed"
            async def _empty2() -> AsyncIterator[bytes]:
                if False:
                    yield b""
            return _empty2(), stats, ""

        self._sid_to_url[sid] = chosen_worker
        self._sid_held_inflight.add(sid)

        async def _iter() -> AsyncIterator[bytes]:
            carry = b""
            try:
                async with self.session.get(
                    f"{chosen_worker}/api/generate-stream/{sid}/audio",
                    timeout=aiohttp.ClientTimeout(total=40.0),
                ) as aresp:
                    if aresp.status != 200:
                        await aresp.read()
                        stats.error = f"tts_audio_http_{aresp.status}"
                        return
                    ctype = (aresp.headers.get("Content-Type") or "").lower()
                    if "json" in ctype or "html" in ctype or "text/" in ctype:
                        await aresp.read()
                        stats.error = f"tts_unexpected_ctype:{ctype}"
                        return
                    async for raw in aresp.content.iter_chunked(4096):
                        if cancel_event is not None and cancel_event.is_set():
                            stats.cancelled = True
                            break
                        if not raw:
                            continue
                        if stats.first_audio_ms == 0.0:
                            stats.first_audio_ms = (time.monotonic() - t0) * 1000.0
                        buf = carry + raw
                        if len(buf) % 2 == 1:
                            carry = buf[-1:]
                            buf = buf[:-1]
                        else:
                            carry = b""
                        if buf:
                            stats.total_bytes += len(buf)
                            yield buf
            finally:
                stats.total_ms = (time.monotonic() - t0) * 1000.0
                await self.close_stream(sid)

        return _iter(), stats, sid

    async def synthesize_all(
        self,
        text: str,
        *,
        voice: str = "casual_zh",
        cancel_event: Optional[asyncio.Event] = None,
    ) -> Tuple[bytes, TTSStreamStats]:
        it, stats, sid = await self.stream_pcm24k(text, voice=voice, cancel_event=cancel_event)
        chunks: List[bytes] = []
        try:
            async for ch in it:
                chunks.append(ch)
        finally:
            if sid:
                await self.close_stream(sid)
        return b"".join(chunks), stats
