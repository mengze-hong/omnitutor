#!/usr/bin/env python3
"""OmniTutor-SEIC Live Cascaded Server (Multi-GPU SenseVoice + Multi-Protocol Streaming VLM + SEIC-Harness + Multi-GPU VoxCPM2)."""
from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import hmac
import json
import os
import ssl
import struct
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Deque, Dict, Optional, Set
from urllib.parse import urlparse

import aiohttp
import numpy as np
from aiohttp import WSMsgType, web

from clients import MODEL_PRESETS, SenseVoiceClient, VisionLLMClient, VoxCPM2StreamClient
from seic_engine import SEICLiveSession


def _build_ulaw_table() -> np.ndarray:
    u = np.arange(256, dtype=np.int32) ^ 0xFF
    sign = u & 0x80
    exponent = (u >> 4) & 0x07
    mantissa = u & 0x0F
    t = ((mantissa << 3) + 0x84) << exponent
    sample = np.where(sign != 0, 0x84 - t, t - 0x84)
    return np.clip(sample, -32768, 32767).astype("<i2")


_ULAW_TO_I16 = _build_ulaw_table()


def decode_client_audio(raw: bytes) -> bytes:
    """Decode client binary audio frame: 4-byte magic b'ULAW' = 8-bit mu-law 16kHz, else raw Int16 PCM."""
    if len(raw) > 4 and raw[:4] == b"ULAW":
        idx = np.frombuffer(raw[4:], dtype=np.uint8)
        return _ULAW_TO_I16[idx].tobytes()
    return raw


def pack_server_audio_frame(reply_id: int, pcm: bytes) -> bytes:
    """Frame server PCM24k chunk with 8-byte header b'APCM' + uint32LE(reply_id) to prevent stale cross-talk."""
    return b"APCM" + struct.pack("<I", int(reply_id) & 0xFFFFFFFF) + pcm


ROOT = Path(__file__).resolve().parent
PUBLIC_DIR = ROOT / "public"
ACCESS_CODE_PATH = ROOT / ".local" / "access_code.txt"
AUTH_COOKIE_NAME = "omnitutor_auth"
MAX_WS_SESSIONS = 32
MAX_WS_MSG_BYTES = 3 * 1024 * 1024
MAX_JPEG_B64_CHARS = 1_600_000

SECURITY_HEADERS = {
    "Cache-Control": "no-store",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
}

LOGIN_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<meta name="referrer" content="no-referrer">
<title>OmniTutor · 内部体验入口</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", sans-serif;
    background: #fffcf7; color: #242936; min-height: 100vh;
    display: grid; place-items: center; padding: 20px;
  }
  .card {
    width: 100%; max-width: 400px; background: #fffefa;
    border: 1.5px dashed #9eb7d1; border-radius: 22px 16px 24px 17px;
    box-shadow: 4px 6px 0 #edf1f6; padding: 28px 24px; text-align: center;
  }
  .logo { width: 58px; height: 58px; margin: 0 auto 10px; display: block; }
  h1 { font-size: 21px; color: #284b70; margin-bottom: 6px; }
  p { font-size: 13px; color: #5b6573; margin-bottom: 18px; line-height: 1.5; }
  input {
    width: 100%; padding: 11px 14px; font-size: 15px; border-radius: 10px;
    border: 1.4px solid #b5c8dd; background: #fbfdff; color: #242936; margin-bottom: 12px;
  }
  input:focus { outline: none; border-color: #2c537f; }
  button {
    width: 100%; padding: 11px 16px; font-size: 15px; font-weight: 700; cursor: pointer;
    color: #fff; background: #2c537f; border: 1.2px solid #2c537f;
    border-radius: 12px 9px 13px 9px; box-shadow: 2px 3px 0 #bad1e7;
  }
  button:hover { background: #214368; }
  .err { color: #b91c1c; background: #fee2e2; border: 1px solid #ef9a9a; border-radius: 9px;
         padding: 8px 10px; font-size: 12.5px; margin-bottom: 12px; }
</style>
</head>
<body>
  <form class="card" method="post" action="/auth/login">
    <img class="logo" src="./assets/omnitutor-logo.svg" alt="OmniTutor">
    <h1>OmniTutor 实时伴学演示台</h1>
    <p>公司内部体验入口 · 输入一次访问口令后 30 天免登录</p>
    __ERR__
    <input type="password" name="code" placeholder="请输入内部访问口令…" autofocus required>
    <button type="submit">进入实时伴学</button>
  </form>
</body>
</html>"""


def _cookie_sig(code: str) -> str:
    return hmac.new(code.encode("utf-8"), b"omnitutor-live-v1", hashlib.sha256).hexdigest()[:40]


def _client_ip(request: web.Request) -> str:
    xff = request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
    if xff:
        return xff
    xri = request.headers.get("X-Real-IP", "").strip()
    if xri:
        return xri
    return str(request.remote or "unknown")


def _is_direct_localhost(request: web.Request) -> bool:
    if request.headers.get("X-Forwarded-For") or request.headers.get("X-Real-IP"):
        return False
    return request.remote in ("127.0.0.1", "::1")


def _is_authorized(request: web.Request) -> bool:
    code = str(request.app.get("access_code") or "")
    if not code or _is_direct_localhost(request):
        return True
    got = request.cookies.get(AUTH_COOKIE_NAME, "")
    return bool(got) and hmac.compare_digest(got, _cookie_sig(code))


def _is_same_origin(request: web.Request) -> bool:
    origin = request.headers.get("Origin", "").strip()
    if not origin:
        return True
    try:
        parsed = urlparse(origin)
        req_host = (request.headers.get("X-Forwarded-Host") or request.host or "").split(",")[0].strip().lower()
        orig_host = (parsed.netloc or "").strip().lower()
        if not req_host or not orig_host:
            return True
        return orig_host == req_host or orig_host.split(":")[0] in ("127.0.0.1", "localhost")
    except Exception:
        return False


def _check_login_rate_limit(app: web.Application, ip: str, max_fails: int = 12, window_s: float = 60.0) -> bool:
    now = time.monotonic()
    buckets: Dict[str, Deque[float]] = app["login_fails"]
    dq = buckets[ip]
    while dq and (now - dq[0]) > window_s:
        dq.popleft()
    return len(dq) < max_fails


def _record_login_fail(app: web.Application, ip: str) -> None:
    buckets: Dict[str, Deque[float]] = app["login_fails"]
    buckets[ip].append(time.monotonic())


def _set_auth_cookie(request: web.Request, resp: web.StreamResponse, code: str) -> None:
    is_https = request.secure or (request.headers.get("X-Forwarded-Proto", "").lower() == "https")
    resp.set_cookie(
        AUTH_COOKIE_NAME,
        _cookie_sig(code),
        max_age=30 * 24 * 3600,
        path="/",
        httponly=True,
        samesite="Lax",
        secure=is_https,
    )


PROBLEM_PRESETS = [
    {
        "id": "p_distributive",
        "title": "一元一次方程（去括号漏乘）",
        "problem_text": "解方程：3(x + 5) = 12",
        "demo_error_line": "3x + 5 = 12",
        "demo_fix_line": "3x + 15 = 12",
        "demo_question": "老师，括号外面的3到底要不要乘5呀？",
        "demo_selftalk": "嗯……先把7移过去，嗯对，十二除以四等于三……",
    },
    {
        "id": "p_transpose",
        "title": "移项变号对比题",
        "problem_text": "P1: 3x = 12；P2: 2x + 3 = 11",
        "demo_error_line": "2x = 11 + 3",
        "demo_fix_line": "2x = 11 - 3",
        "demo_question": "为什么这个地方需要变号，但是刚才那道题不需要呢？",
        "demo_selftalk": "三乘以四等于十二，那这个移过去……",
    },
    {
        "id": "p_parabola",
        "title": "二次函数图像平移",
        "problem_text": "求二次函数 g(x) = (2x + 4)² + 1 的顶点坐标及相对 y = x² 的变换",
        "demo_error_line": "向左平移 4 个单位",
        "demo_fix_line": "g(x) = 4(x + 2)² + 1，向左移 2",
        "demo_question": "括号里面是 2x 加 4，我算出来顶点横坐标是负 2，那到底往左移 2 个还是 4 个？",
        "demo_selftalk": "先让括号里等于零，负二……",
    },
    {
        "id": "p_custom",
        "title": "自定义题目",
        "problem_text": "",
        "demo_error_line": "",
        "demo_fix_line": "",
        "demo_question": "老师，这道题我这样写对不对呀？",
        "demo_selftalk": "嗯……让我想想这一步怎么算……",
    },
]


async def handle_healthz(request: web.Request) -> web.Response:
    return web.json_response({"ok": True})


async def handle_login(request: web.Request) -> web.Response:
    code = str(request.app.get("access_code") or "")
    if not code:
        raise web.HTTPFound("/")
    ip = _client_ip(request)
    if not _check_login_rate_limit(request.app, ip):
        html = LOGIN_HTML_TEMPLATE.replace("__ERR__", '<div class="err">尝试过于频繁，请稍等 1 分钟再试</div>')
        return web.Response(text=html, content_type="text/html", charset="utf-8", status=429, headers=SECURITY_HEADERS)
    data = await request.post()
    submitted = str(data.get("code") or "").strip()
    if submitted and hmac.compare_digest(submitted, code):
        resp = web.HTTPFound("/", headers=SECURITY_HEADERS)
        _set_auth_cookie(request, resp, code)
        return resp
    _record_login_fail(request.app, ip)
    html = LOGIN_HTML_TEMPLATE.replace("__ERR__", '<div class="err">口令不对，请重新输入</div>')
    return web.Response(text=html, content_type="text/html", charset="utf-8", status=401, headers=SECURITY_HEADERS)


async def handle_index(request: web.Request) -> web.Response:
    code = str(request.app.get("access_code") or "")
    q_code = str(request.query.get("code") or "").strip()
    if code and q_code:
        ip = _client_ip(request)
        if _check_login_rate_limit(request.app, ip) and hmac.compare_digest(q_code, code):
            resp = web.HTTPFound("/", headers=SECURITY_HEADERS)
            _set_auth_cookie(request, resp, code)
            return resp
        _record_login_fail(request.app, ip)
    if not _is_authorized(request):
        html = LOGIN_HTML_TEMPLATE.replace("__ERR__", "")
        return web.Response(
            text=html,
            content_type="text/html",
            charset="utf-8",
            headers=SECURITY_HEADERS,
        )
    html = (PUBLIC_DIR / "index.html").read_text(encoding="utf-8")
    return web.Response(
        text=html,
        content_type="text/html",
        charset="utf-8",
        headers=SECURITY_HEADERS,
    )


async def handle_health(request: web.Request) -> web.Response:
    if not _is_authorized(request):
        return web.json_response({"ok": False, "error": "unauthorized"}, status=401)
    now = time.monotonic()
    cache = request.app["health_cache"]
    async with request.app["health_lock"]:
        if (now - cache["ts"]) >= 5.0 or cache["asr"] is None:
            asr: SenseVoiceClient = request.app["asr"]
            tts: VoxCPM2StreamClient = request.app["tts"]
            asr_h, tts_h = await asyncio.gather(asr.health(), tts.health())
            cache["asr"] = asr_h
            cache["tts"] = tts_h
            cache["ts"] = now
        else:
            asr_h = cache["asr"]
            tts_h = cache["tts"]

    vlm: VisionLLMClient = request.app["vlm"]
    q32_ready_cnt, models_out = await vlm.get_cached_model_health()

    asr_dev = str(asr_h.get("device") or "")
    asr_is_gpu = "cuda" in asr_dev.lower()
    asr_n = int(asr_h.get("workers_ready") or 0)
    tts_n = int(tts_h.get("workers_ready") or 0)
    return web.json_response({
        "ok": True,
        "active_sessions": len(request.app["active_ws"]),
        "max_sessions": MAX_WS_SESSIONS,
        "asr": {
            "ready": bool(asr_h.get("ready")),
            "provider": f"SenseVoice ({asr_n}路GPU)" if asr_is_gpu and asr_n > 1 else ("SenseVoice (GPU)" if asr_is_gpu else "SenseVoice"),
            "workers_ready": asr_n,
            "device": asr_dev or "unknown",
            "last_decode_ms": asr_h.get("last_decode_ms"),
        },
        "tts": {
            "ready": bool(tts_h.get("ready")),
            "provider": f"VoxCPM2 ({tts_n}路GPU池)" if tts_n > 1 else "VoxCPM2 (GPU)",
            "workers_ready": tts_n,
            "active_jobs": tts_h.get("active_jobs", 0),
            "voices": list((tts_h.get("voices") or {}).keys()),
        },
        "qwen32b_workers_ready": q32_ready_cnt,
        "models": models_out,
        "presets": PROBLEM_PRESETS,
    })


async def handle_ws(request: web.Request) -> web.WebSocketResponse:
    if not _is_authorized(request):
        raise web.HTTPUnauthorized(text="unauthorized")
    if not _is_same_origin(request):
        raise web.HTTPForbidden(text="cross-origin websocket rejected")

    sem: asyncio.Semaphore = request.app["ws_sem"]
    if sem.locked():
        raise web.HTTPServiceUnavailable(text="too many concurrent sessions")

    await sem.acquire()
    active_ws: Set[web.WebSocketResponse] = request.app["active_ws"]
    ws = web.WebSocketResponse(max_msg_size=MAX_WS_MSG_BYTES, heartbeat=20.0)
    sess: Optional[SEICLiveSession] = None
    video_worker_task: Optional[asyncio.Task] = None

    try:
        await ws.prepare(request)
        active_ws.add(ws)
        send_lock = asyncio.Lock()

        async def send_json(obj: Dict[str, Any]) -> None:
            if ws.closed:
                return
            async with send_lock:
                if not ws.closed:
                    await ws.send_json(obj)

        async def send_audio_pcm(reply_id: int, pcm: bytes) -> None:
            if ws.closed or not pcm:
                return
            framed = pack_server_audio_frame(reply_id, pcm)
            async with send_lock:
                if not ws.closed:
                    await ws.send_bytes(framed)

        sess = SEICLiveSession(
            vlm=request.app["vlm"],
            asr=request.app["asr"],
            tts=request.app["tts"],
            send_json=send_json,
            send_audio_pcm=send_audio_pcm,
        )

        # Size-1 latest-frame slot prevents video base64/PIL work from head-of-line blocking live audio chunks!
        latest_video_slot: Dict[str, Any] = {"b64": "", "mode": "board", "client_ts": 0.0}
        video_wakeup = asyncio.Event()

        async def _video_consumer() -> None:
            while not ws.closed and sess is not None and not sess._closed:
                await video_wakeup.wait()
                video_wakeup.clear()
                b64_str = latest_video_slot["b64"]
                v_mode = latest_video_slot["mode"]
                latest_video_slot["b64"] = ""
                if not b64_str:
                    continue
                try:
                    jpeg = await asyncio.to_thread(base64.b64decode, b64_str)
                    if jpeg and len(jpeg) >= 64:
                        await sess.on_video_frame(jpeg, source_mode=v_mode)
                except asyncio.CancelledError:
                    break
                except Exception:
                    pass

        video_worker_task = asyncio.create_task(_video_consumer())

        await send_json({
            "type": "ready",
            "model_id": sess.model_id,
            "voice": sess.voice,
            "tutor_style": sess.tutor_style,
            "patience_s": sess.patience_s,
            "problem_text": sess.problem_text,
        })
        await sess.emit_problem_state()

        last_frame_enqueue_at = 0.0
        async for msg in ws:
            if msg.type == WSMsgType.BINARY:
                if len(msg.data) <= 128_000:
                    await sess.on_audio_pcm16(decode_client_audio(msg.data))
            elif msg.type == WSMsgType.TEXT:
                try:
                    data = json.loads(msg.data)
                    if not isinstance(data, dict):
                        continue
                except Exception:
                    continue
                mtype = data.get("type")
                if mtype == "video.frame":
                    now_m = time.monotonic()
                    if (now_m - last_frame_enqueue_at) < 0.08:
                        continue
                    b64 = data.get("jpeg_b64")
                    if isinstance(b64, str) and 64 <= len(b64) <= MAX_JPEG_B64_CHARS:
                        last_frame_enqueue_at = now_m
                        latest_video_slot["b64"] = b64
                        latest_video_slot["mode"] = "camera" if data.get("mode") == "camera" else "board"
                        video_wakeup.set()
                elif mtype == "config.update":
                    try:
                        new_model = str(data["model_id"]) if data.get("model_id") in MODEL_PRESETS else sess.model_id
                        new_voice = str(data["voice"])[:32] if isinstance(data.get("voice"), str) and data["voice"] else sess.voice
                        new_style = str(data["tutor_style"]) if data.get("tutor_style") in ("socratic", "direct") else sess.tutor_style
                        new_patience = (
                            max(0.0, min(6.0, float(data["patience_s"])))
                            if data.get("patience_s") is not None
                            else sess.patience_s
                        )
                        new_proactive = (
                            bool(data["proactive_enabled"])
                            if data.get("proactive_enabled") is not None
                            else sess.proactive_enabled
                        )
                        new_nudge = (
                            max(0.0, min(60.0, float(data["stuck_nudge_s"])))
                            if data.get("stuck_nudge_s") is not None
                            else sess.stuck_nudge_s
                        )
                    except (TypeError, ValueError) as exc:
                        await send_json({"type": "config.error", "error": f"invalid_config:{exc}"})
                        continue

                    sess.apply_config_update(
                        model_id=new_model,
                        voice=new_voice,
                        tutor_style=new_style,
                        patience_s=new_patience,
                        proactive_enabled=new_proactive,
                        stuck_nudge_s=new_nudge,
                    )
                    prob_changed = False
                    if data.get("problem_text") is not None:
                        new_pt = str(data["problem_text"]).strip()[:300]
                        if new_pt != sess.problem_text:
                            # Updating problem header text updates active problem without wiping strokes unless session.reset is called
                            sess.update_problem_header_only(new_pt)
                            prob_changed = True
                    await send_json({
                        "type": "config.ack",
                        "model_id": sess.model_id,
                        "voice": sess.voice,
                        "tutor_style": sess.tutor_style,
                        "patience_s": sess.patience_s,
                        "proactive_enabled": sess.proactive_enabled,
                        "stuck_nudge_s": sess.stuck_nudge_s,
                        "problem_text": sess.problem_text,
                    })
                    if prob_changed:
                        await sess.emit_problem_state()
                elif mtype == "session.pause":
                    await sess.pause_session()
                elif mtype == "session.resume":
                    sess.set_paused(False)
                elif mtype == "session.reset":
                    next_pt = str(data["problem_text"])[:300] if "problem_text" in data else sess.problem_text
                    await sess.reset_problem_async(next_pt)
                    await sess.emit_problem_state()
                    await send_json({"type": "event", "kind": "info", "title": "已清空本轮状态", "detail": "重新开始观察新题目。"})
                elif mtype in ("speech.text", "simulate.speech"):
                    txt = str(data.get("text") or "").strip()[:300]
                    if txt:
                        sess.enqueue_simulated_speech(txt)
                elif mtype == "audio.interrupt":
                    await sess.interrupt_playback("手动点击打断停止")
    finally:
        if video_worker_task is not None and not video_worker_task.done():
            video_worker_task.cancel()
        active_ws.discard(ws)
        if sess is not None:
            sess.close()
        sem.release()
    return ws


async def on_startup(app: web.Application) -> None:
    connector = aiohttp.TCPConnector(limit=128, limit_per_host=0, keepalive_timeout=15, enable_cleanup_closed=True)
    session = aiohttp.ClientSession(connector=connector)
    app["http"] = session
    app["vlm"] = VisionLLMClient(session)
    app["asr"] = SenseVoiceClient(session, app["asr_url"])
    app["tts"] = VoxCPM2StreamClient(session, app["tts_url"])
    # Warm route health asynchronously on startup
    asyncio.create_task(app["vlm"].get_cached_model_health())


async def on_cleanup(app: web.Application) -> None:
    await app["http"].close()


def main() -> None:
    p = argparse.ArgumentParser(description="OmniTutor-SEIC Live Cascaded Demo Server")
    from clients import load_keys as _load_cfg
    _cfg = _load_cfg()
    p.add_argument("--host", default="127.0.0.1", help="Bind interface (use 127.0.0.1 locally; set --access-code when binding 0.0.0.0)")
    p.add_argument("--port", type=int, default=18828)
    p.add_argument("--asr-url", default=_cfg.get("sensevoice_urls", "http://127.0.0.1:28213,http://127.0.0.1:28214"))
    p.add_argument(
        "--tts-url",
        default=_cfg.get("voxcpm2_urls", "http://127.0.0.1:18747,http://127.0.0.1:18748,http://127.0.0.1:18749,http://127.0.0.1:18750,http://127.0.0.1:18751,http://127.0.0.1:18746"),
    )
    p.add_argument("--access-code", default=None)
    p.add_argument("--ssl-cert", type=Path, default=None)
    p.add_argument("--ssl-key", type=Path, default=None)
    args = p.parse_args()

    access_code = args.access_code
    if access_code is None:
        access_code = os.environ.get("OMNITUTOR_ACCESS_CODE", "").strip()
    if not access_code and ACCESS_CODE_PATH.exists():
        try:
            access_code = ACCESS_CODE_PATH.read_text(encoding="utf-8").strip()
        except Exception:
            access_code = ""

    app = web.Application()
    app["asr_url"] = args.asr_url
    app["tts_url"] = args.tts_url
    app["access_code"] = access_code
    app["active_ws"] = set()
    app["ws_sem"] = asyncio.Semaphore(MAX_WS_SESSIONS)
    app["health_lock"] = asyncio.Lock()
    app["health_cache"] = {"ts": 0.0, "asr": None, "tts": None}
    app["login_fails"] = defaultdict(deque)
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_get("/", handle_index)
    app.router.add_post("/auth/login", handle_login)
    app.router.add_get("/healthz", handle_healthz)
    app.router.add_get("/api/health", handle_health)
    app.router.add_get("/ws", handle_ws)
    if (PUBLIC_DIR / "assets").exists():
        app.router.add_static("/assets", PUBLIC_DIR / "assets")

    ssl_ctx = None
    if args.ssl_cert and args.ssl_key and args.ssl_cert.exists() and args.ssl_key.exists():
        ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ssl_ctx.load_cert_chain(str(args.ssl_cert), str(args.ssl_key))

    proto = "https" if ssl_ctx else "http"
    print(
        f"[OmniTutor-SEIC Live] Listening on {proto}://{args.host}:{args.port} "
        f"(ASR={args.asr_url}, TTS={args.tts_url}, auth={'ON' if access_code else 'OFF'})",
        flush=True,
    )
    web.run_app(app, host=args.host, port=args.port, ssl_context=ssl_ctx, print=None)


if __name__ == "__main__":
    main()
