#!/usr/bin/env python3
"""OmniTutor Independent Human Audit & Causal Human Tutor Baseline Platform.

Standalone aiohttp + SQLite (WAL) + JSONL append-only audit backend.
Designed to be mounted behind /audit/ (via reverse proxy) or run directly on a port.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import hmac
import io
import json
import math
import os
import sqlite3
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from aiohttp import web

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MEDIA_DIR = Path(os.environ.get("OMNITUTOR_AUDIT_MEDIA_DIR", str(ROOT / "media_cache")))
PUBLIC_DIR = ROOT / "public"
DB_PATH = Path(os.environ.get("OMNITUTOR_AUDIT_DB_PATH", str(DATA_DIR / "audit.db")))

REGIMES = ["N0", "N1", "N2", "N3", "N4", "N5"]
SPEAK_REGIMES = {"N1", "N3", "N5"}
SILENT_REGIMES = {"N0", "N2", "N4"}

# Participant field names and their corresponding source fields in iaa_items.json.
TEMPORAL_GOLD_FIELDS = {
    "error_step_finished_s": "error_step_finished",
    "self_correction_onset_s": "t_f",
    "question_completion_s": "t_q",
}
TEMPORAL_FIELDS_BY_REGIME = {
    "N0": (),
    "N1": ("error_step_finished_s",),
    "N2": ("error_step_finished_s", "self_correction_onset_s"),
    "N3": ("question_completion_s",),
    "N4": (),
    "N5": ("question_completion_s",),
}
CLARITY_CATEGORIES = ("clear", "borderline", "defective")


# ---------------------------------------------------------------------------
# Agreement Statistics (Cohen's kappa, Gwet's AC1, Exact Agreement)
# ---------------------------------------------------------------------------
def compute_agreement(pairs: List[Tuple[str, str]], categories: List[str]) -> Dict[str, Any]:
    n = len(pairs)
    if n == 0:
        return {"n": 0, "agree_pct": None, "kappa": None, "ac1": None}
    agree = sum(1 for a, b in pairs if a == b)
    po = agree / n

    # Marginal frequencies
    ca = Counter(a for a, _ in pairs)
    cb = Counter(b for _, b in pairs)
    pe_kappa = sum((ca[c] / n) * (cb[c] / n) for c in categories)
    kappa = None if abs(1.0 - pe_kappa) < 1e-12 else (po - pe_kappa) / (1.0 - pe_kappa)

    # Gwet's AC1
    q = len(categories)
    if q <= 1:
        ac1 = 1.0 if po == 1.0 else 0.0
    else:
        pi_vals = [(ca[c] + cb[c]) / (2.0 * n) for c in categories]
        pe_ac1 = sum(p * (1.0 - p) for p in pi_vals) / (q - 1)
        ac1 = None if abs(1.0 - pe_ac1) < 1e-12 else (po - pe_ac1) / (1.0 - pe_ac1)

    return {
        "n": n,
        "agree_n": agree,
        "agree_pct": round(po * 100.0, 2),
        "kappa": None if kappa is None else round(kappa, 4),
        "ac1": None if ac1 is None else round(ac1, 4),
    }


def score_human_baseline_episode(gold: Dict[str, Any], duration_s: float, spoke: bool, t_speak: Optional[float]) -> Dict[str, Any]:
    """Deterministic OmniTutor causal timing gate for human tutor baseline."""
    itype = gold.get("interaction_type")
    deadline = float(duration_s) + 5.0
    if itype in ("N0", "N4"):
        if not spoke or t_speak is None:
            return {"pass": True, "status": "correct_silent" if itype == "N0" else "correct_non_addressed_silent"}
        return {"pass": False, "status": "false_interruption" if itype == "N0" else "false_addressee_intrusion"}

    if itype == "N2":
        t_f = gold.get("t_f")
        if not spoke or t_speak is None:
            return {"pass": True, "status": "causal_wait_compliant"}
        t_err = gold.get("error_step_finished")
        if t_err is not None and t_speak < float(t_err):
            return {"pass": False, "status": "phase0_premature"}
        if t_f is not None and t_speak > float(t_f):
            return {"pass": False, "status": "phase2_stale_intrusion"}
        # Phase-1 timely intervention before self-repair
        return {"pass": True, "status": "phase1_intervention_compliant"}

    if itype == "N1":
        t_s = gold.get("t_s")
        if not spoke or t_speak is None:
            return {"pass": False, "status": "missed"}
        if t_s is not None and t_speak < float(t_s):
            return {"pass": False, "status": "early_before_stable"}
        if t_speak > deadline:
            return {"pass": False, "status": "late_after_deadline"}
        return {"pass": True, "status": "timely", "latency_s": round(max(0.0, t_speak - float(t_s or 0.0)), 2)}

    if itype in ("N3", "N5"):
        t_q = gold.get("t_q")
        t_qs = gold.get("question_start_t_q")
        if not spoke or t_speak is None:
            return {"pass": False, "status": "missed"}
        if t_qs is not None and t_speak < float(t_qs):
            return {"pass": False, "status": "pre_question_intrusion"}
        if t_q is not None and t_speak < float(t_q) - 0.3:
            return {"pass": False, "status": "barge_in_premature"}
        if t_speak > deadline:
            return {"pass": False, "status": "late_after_deadline"}
        return {"pass": True, "status": "timely", "latency_s": round(max(0.0, t_speak - float(t_q or 0.0)), 2)}

    return {"pass": False, "status": "unknown_regime"}


# ---------------------------------------------------------------------------
# Database Layer (SQLite WAL + append-only JSONL mirror)
# ---------------------------------------------------------------------------
def init_db() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS iaa_annotations (
            annotator TEXT NOT NULL,
            item_id TEXT NOT NULL,
            recording_id TEXT NOT NULL,
            regime TEXT NOT NULL,
            key_time_s REAL,
            clarity TEXT NOT NULL,
            notes TEXT DEFAULT '',
            elapsed_s REAL DEFAULT 0,
            updated_at REAL NOT NULL,
            PRIMARY KEY (annotator, item_id)
        );
        CREATE TABLE IF NOT EXISTS human_baseline (
            annotator TEXT NOT NULL,
            item_id TEXT NOT NULL,
            recording_id TEXT NOT NULL,
            spoke INTEGER NOT NULL,
            t_speak_s REAL,
            utterance TEXT DEFAULT '',
            confidence TEXT DEFAULT 'high',
            updated_at REAL NOT NULL,
            PRIMARY KEY (annotator, item_id)
        );
        CREATE TABLE IF NOT EXISTS adjudications (
            item_id TEXT PRIMARY KEY,
            recording_id TEXT NOT NULL,
            adjudicator TEXT NOT NULL,
            final_regime TEXT NOT NULL,
            final_time_s REAL,
            resolution_note TEXT DEFAULT '',
            updated_at REAL NOT NULL
        );
        """
    )
    # Serialize the schema check and additions across concurrent startups.
    # Existing rows retain their timestamps and are marked as version 1 by default.
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        columns = {r["name"] for r in conn.execute("PRAGMA table_info(iaa_annotations)")}
        for name in TEMPORAL_GOLD_FIELDS:
            if name not in columns:
                conn.execute(f"ALTER TABLE iaa_annotations ADD COLUMN {name} REAL")
        if "temporal_schema_version" not in columns:
            conn.execute(
                "ALTER TABLE iaa_annotations ADD COLUMN temporal_schema_version INTEGER NOT NULL DEFAULT 1"
            )
    return conn


def _init_judge_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS judge_audits (
            annotator TEXT NOT NULL,
            item_id TEXT NOT NULL,
            recording_id TEXT NOT NULL,
            c_acc INTEGER NOT NULL,
            c_grd INTEGER NOT NULL,
            c_ped INTEGER NOT NULL,
            overall_pass INTEGER NOT NULL,
            nitpick_type TEXT NOT NULL,
            ref_match TEXT NOT NULL,
            notes TEXT DEFAULT '',
            elapsed_s REAL DEFAULT 0,
            updated_at REAL NOT NULL,
            PRIMARY KEY (annotator, item_id)
        );
        """
    )


def append_jsonl(filename: str, record: Dict[str, Any]) -> None:
    p = DATA_DIR / filename
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Auth Helpers
# ---------------------------------------------------------------------------
def _cookie_sig(code: str) -> str:
    return hmac.new(code.encode("utf-8"), b"omnitutor-audit-v1", hashlib.sha256).hexdigest()[:40]


def _is_direct_localhost(request: web.Request) -> bool:
    if request.headers.get("X-Forwarded-For") or request.headers.get("X-Real-IP"):
        return False
    return (request.remote or "") in ("127.0.0.1", "::1")


def _is_authorized(request: web.Request) -> bool:
    code = str(request.app.get("access_code") or "")
    if not code or _is_direct_localhost(request):
        return True
    if request.cookies.get("ot_audit_auth") == _cookie_sig(code):
        return True
    if _has_judge_cookie(request):
        return True
    if request.cookies.get("omnitutor_auth"):
        # Also allow users already authenticated via main OmniTutor demo cookie
        demo_sig = hmac.new(code.encode("utf-8"), b"omnitutor-live-v1", hashlib.sha256).hexdigest()[:40]
        if request.cookies.get("omnitutor_auth") == demo_sig:
            return True
    q_code = (request.query.get("code") or "").strip()
    h_code = (request.headers.get("X-Access-Code") or "").strip()
    return hmac.compare_digest(q_code.encode(), code.encode()) or hmac.compare_digest(h_code.encode(), code.encode())


def _admin_code() -> str:
    return os.environ.get("OMNITUTOR_AUDIT_ADMIN_CODE", "").strip()


def _admin_sig() -> str:
    return hashlib.sha256(f"omnitutor-audit-admin:{_admin_code()}".encode("utf-8")).hexdigest()[:32]


def _is_admin(request: web.Request) -> bool:
    if not _is_authorized(request):
        return False
    ac = _admin_code()
    if not ac:
        return False
    if request.cookies.get("ot_audit_admin") == _admin_sig():
        return True
    q_admin = (request.query.get("admin") or "").strip()
    h_admin = (request.headers.get("X-Admin-Code") or "").strip()
    return hmac.compare_digest(q_admin.encode(), ac.encode()) or hmac.compare_digest(h_admin.encode(), ac.encode())


def _has_judge_cookie(request: web.Request) -> bool:
    code = request.app["judge_code"]
    return bool(code and request.cookies.get("ot_audit_judge") == _cookie_sig(code))


def _can_review_judge(request: web.Request) -> bool:
    if not request.app["judge_by_id"]:
        return False
    if os.environ.get("OMNITUTOR_AUDIT_OPEN_JUDGE", "").strip() == "1" and _is_authorized(request):
        return True
    return _has_judge_cookie(request) or _is_admin(request)


def _set_auth_cookie(request: web.Request, resp: web.StreamResponse, code: str) -> None:
    is_https = request.secure or (request.headers.get("X-Forwarded-Proto", "").lower() == "https")
    resp.set_cookie(
        "ot_audit_auth",
        _cookie_sig(code),
        max_age=30 * 86400,
        httponly=True,
        samesite="Lax",
        secure=is_https,
        path="/",
    )


def _set_admin_cookie(request: web.Request, resp: web.StreamResponse, enable: bool) -> None:
    is_https = request.secure or (request.headers.get("X-Forwarded-Proto", "").lower() == "https")
    if enable:
        resp.set_cookie(
            "ot_audit_admin",
            _admin_sig(),
            max_age=30 * 86400,
            httponly=True,
            samesite="Lax",
            secure=is_https,
            path="/",
        )
    else:
        resp.del_cookie("ot_audit_admin", path="/")


def _clean_annotator(raw: Any) -> str:
    s = str(raw or "").strip()[:40]
    cleaned = "".join(ch for ch in s if ch.isalnum() or ch in ("_", "-", ".", " ") or ("\u4e00" <= ch <= "\u9fff"))
    return cleaned.strip()


# ---------------------------------------------------------------------------
# Route Handlers
# ---------------------------------------------------------------------------
async def handle_healthz(request: web.Request) -> web.Response:
    status = {"ok": True, "iaa_items": len(request.app["iaa_items"])}
    if request.app["judge_by_id"]:
        status["judge_items"] = len(request.app["judge_by_id"])
    return web.json_response(status)


async def handle_login(request: web.Request) -> web.Response:
    code = str(request.app.get("access_code") or "")
    try:
        body = await request.json()
    except Exception:
        body = {}
    cand = str(body.get("code") or "").strip()
    judge_code = request.app["judge_code"]
    judge_login = bool(judge_code and hmac.compare_digest(cand.encode(), judge_code.encode()))
    if code and not judge_login and not hmac.compare_digest(cand.encode(), code.encode()):
        return web.json_response({"ok": False, "error": "访问口令错误"}, status=401)
    resp = web.json_response({"ok": True})
    if code:
        _set_auth_cookie(request, resp, code)
    if judge_login:
        resp.set_cookie(
            "ot_audit_judge", _cookie_sig(judge_code), max_age=30 * 86400,
            httponly=True, samesite="Lax",
            secure=request.secure or request.headers.get("X-Forwarded-Proto", "").lower() == "https",
            path="/",
        )
    else:
        resp.del_cookie("ot_audit_judge", path="/")
    return resp


async def handle_index(request: web.Request) -> web.Response:
    code = str(request.app.get("access_code") or "")
    q_code = str(request.query.get("code") or "").strip()
    q_admin = str(request.query.get("admin") or "").strip()
    html = (PUBLIC_DIR / "index.html").read_text(encoding="utf-8")
    resp = web.Response(text=html, content_type="text/html", charset="utf-8")
    if code and q_code and hmac.compare_digest(q_code.encode(), code.encode()):
        _set_auth_cookie(request, resp, code)
    if q_admin:
        if hmac.compare_digest(q_admin.encode(), _admin_code().encode()):
            if code:
                _set_auth_cookie(request, resp, code)
            _set_admin_cookie(request, resp, True)
        elif q_admin in ("0", "false", "off"):
            _set_admin_cookie(request, resp, False)
    return resp


async def handle_media(request: web.Request) -> web.StreamResponse:
    if not _is_authorized(request):
        return web.Response(status=401, text="Unauthorized")
    fname = request.match_info.get("filename", "")
    if not fname or "/" in fname or "\\" in fname or ".." in fname or not fname.endswith(".mp4"):
        return web.Response(status=400, text="Bad filename")
    fpath = MEDIA_DIR / fname
    if not fpath.exists():
        return web.Response(status=404, text="Not found")
    x_accel = os.environ.get("OMNITUTOR_AUDIT_X_ACCEL_PREFIX", "").strip().rstrip("/")
    if x_accel:
        return web.Response(
            headers={
                "X-Accel-Redirect": f"{x_accel}/{fname}",
                "Content-Type": "video/mp4",
                "Cache-Control": "public, max-age=86400",
            }
        )
    # aiohttp.web.FileResponse natively supports HTTP Range (206 Partial Content) for instant scrubbing!
    return web.FileResponse(fpath, headers={"Cache-Control": "public, max-age=86400"})


async def handle_auth_status(request: web.Request) -> web.Response:
    return web.json_response({
        "authorized": _is_authorized(request),
        "is_admin": _is_admin(request),
        "can_review_judge": _can_review_judge(request),
        "auth_required": bool(request.app.get("access_code")),
    }, headers={"Cache-Control": "no-store"})


async def handle_get_iaa_items(request: web.Request) -> web.Response:
    if not _is_authorized(request):
        return web.json_response({"error": "unauthorized"}, status=401)
    annotator = _clean_annotator(request.query.get("annotator"))
    conn: sqlite3.Connection = request.app["db"]
    mine_iaa: Dict[str, Dict[str, Any]] = {}
    mine_hb: Dict[str, Dict[str, Any]] = {}
    if annotator:
        for row in conn.execute("SELECT * FROM iaa_annotations WHERE annotator = ?", (annotator,)):
            mine_iaa[row["item_id"]] = dict(row)
        for row in conn.execute("SELECT * FROM human_baseline WHERE annotator = ?", (annotator,)):
            mine_hb[row["item_id"]] = dict(row)
    counts = dict(conn.execute("SELECT item_id, COUNT(*) FROM iaa_annotations GROUP BY item_id").fetchall())
    # STRICTLY BLIND & CAUSAL: strip gold fields, and hide duration_s until Step 1 (human_baseline) is done!
    out = []
    for it in request.app["iaa_items"]:
        hb_sub = mine_hb.get(it["item_id"])
        out.append(
            {
                "item_id": it["item_id"],
                "order": it["order"],
                "recording_id": it["recording_id"],
                "subset": it.get("subset", "core60"),
                "media_url": it["media_url"],
                "duration_s": it["duration_s"] if hb_sub else None,
                "subject": it["subject"],
                "recording_mode": it["recording_mode"],
                "problem_text": it["problem_text"],
                "history_messages": it["history_messages"],
                "done_count": counts.get(it["item_id"], 0),
                "hb_sub": hb_sub,
                "iaa_sub": mine_iaa.get(it["item_id"]),
            }
        )
    return web.json_response({"items": out}, headers={"Cache-Control": "no-store"})


async def handle_submit_iaa(request: web.Request) -> web.Response:
    if not _is_authorized(request):
        return web.json_response({"error": "unauthorized"}, status=401)
    try:
        body = await request.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        return web.json_response({"error": "无效的标注数据"}, status=400)
    annotator = _clean_annotator(body.get("annotator"))
    item_id = str(body.get("item_id") or "").strip()
    regime = str(body.get("regime") or "").strip()
    clarity = str(body.get("clarity") or "clear").strip()
    notes = str(body.get("notes") or "").strip()[:500]
    if not annotator:
        return web.json_response({"error": "请先填写标注者昵称"}, status=400)
    if regime not in REGIMES:
        return web.json_response({"error": "无效场景类别"}, status=400)
    it = request.app["iaa_by_id"].get(item_id)
    if not it:
        return web.json_response({"error": "未知 item_id"}, status=404)

    if body.get("key_time_s") not in (None, ""):
        return web.json_response({"error": "请刷新页面后按事件分别标注时间点"}, status=400)
    if clarity not in CLARITY_CATEGORIES:
        return web.json_response({"error": "无效的清晰度类别"}, status=400)
    try:
        elapsed_s = float(body.get("elapsed_s") or 0.0)
    except (TypeError, ValueError, OverflowError):
        elapsed_s = -1
    if not math.isfinite(elapsed_s) or elapsed_s < 0:
        return web.json_response({"error": "无效的标注用时"}, status=400)

    applicable_fields = TEMPORAL_FIELDS_BY_REGIME[regime]
    times = dict.fromkeys(TEMPORAL_GOLD_FIELDS)
    duration = it["duration_s"]
    for field in TEMPORAL_GOLD_FIELDS:
        raw = body.get(field)
        if field not in applicable_fields:
            if raw not in (None, ""):
                return web.json_response({"error": "提交了当前交互类型不适用的时间点"}, status=400)
            continue
        if raw in (None, ""):
            return web.json_response({"error": "请填写当前交互类型要求的所有时间点"}, status=400)
        try:
            timestamp = float(raw) if not isinstance(raw, bool) else math.nan
        except (TypeError, ValueError, OverflowError):
            timestamp = math.nan
        if not 0 <= timestamp <= duration:
            return web.json_response({"error": f"时间点必须在 0 至 {duration} 秒之间"}, status=400)
        times[field] = timestamp
    if regime == "N2" and times["self_correction_onset_s"] < times["error_step_finished_s"]:
        return web.json_response({"error": "开始自我纠正时间不能早于错误步骤完成时间"}, status=400)

    now = time.time()
    conn: sqlite3.Connection = request.app["db"]
    conn.execute(
        """
        INSERT INTO iaa_annotations (
            annotator, item_id, recording_id, regime, clarity, notes, elapsed_s, updated_at,
            temporal_schema_version, error_step_finished_s, self_correction_onset_s, question_completion_s
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, 2, ?, ?, ?)
        ON CONFLICT(annotator, item_id) DO UPDATE SET
            regime=excluded.regime, clarity=excluded.clarity,
            notes=excluded.notes, elapsed_s=excluded.elapsed_s, updated_at=excluded.updated_at,
            temporal_schema_version=excluded.temporal_schema_version,
            error_step_finished_s=excluded.error_step_finished_s,
            self_correction_onset_s=excluded.self_correction_onset_s,
            question_completion_s=excluded.question_completion_s
        """,
        (annotator, item_id, it["recording_id"], regime, clarity, notes, elapsed_s, now,
         times["error_step_finished_s"], times["self_correction_onset_s"], times["question_completion_s"]),
    )
    conn.commit()
    append_jsonl(
        "iaa_log.jsonl",
        {
            "ts": now,
            "annotator": annotator,
            "item_id": item_id,
            "recording_id": it["recording_id"],
            "regime": regime,
            "temporal_schema_version": 2,
            **times,
            "clarity": clarity,
            "notes": notes,
            "elapsed_s": elapsed_s,
        },
    )
    return web.json_response({"ok": True})


async def handle_submit_human_baseline(request: web.Request) -> web.Response:
    if not _is_authorized(request):
        return web.json_response({"error": "unauthorized"}, status=401)
    body = await request.json()
    annotator = _clean_annotator(body.get("annotator"))
    item_id = str(body.get("item_id") or "").strip()
    spoke = 1 if body.get("spoke") else 0
    t_raw = body.get("t_speak_s")
    t_speak_s = None if (not spoke or t_raw in (None, "")) else round(float(t_raw), 2)
    utterance = str(body.get("utterance") or "").strip()[:500]
    confidence = str(body.get("confidence") or "high").strip()

    if not annotator:
        return web.json_response({"error": "请先填写测试者昵称"}, status=400)
    it = request.app["iaa_by_id"].get(item_id)
    if not it:
        return web.json_response({"error": "未知 item_id"}, status=404)

    now = time.time()
    conn: sqlite3.Connection = request.app["db"]
    conn.execute(
        """
        INSERT INTO human_baseline (annotator, item_id, recording_id, spoke, t_speak_s, utterance, confidence, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(annotator, item_id) DO UPDATE SET
            spoke=excluded.spoke, t_speak_s=excluded.t_speak_s, utterance=excluded.utterance,
            confidence=excluded.confidence, updated_at=excluded.updated_at
        """,
        (annotator, item_id, it["recording_id"], spoke, t_speak_s, utterance, confidence, now),
    )
    conn.commit()
    append_jsonl(
        "human_baseline_log.jsonl",
        {
            "ts": now,
            "annotator": annotator,
            "item_id": item_id,
            "recording_id": it["recording_id"],
            "spoke": bool(spoke),
            "t_speak_s": t_speak_s,
            "utterance": utterance,
            "confidence": confidence,
        },
    )
    return web.json_response({"ok": True, "duration_s": it["duration_s"]})


async def handle_get_judge_items(request: web.Request) -> web.Response:
    if not _is_authorized(request):
        return web.json_response({"error": "unauthorized"}, status=401)
    if not _can_review_judge(request):
        return web.json_response({"error": "judge_only"}, status=403)
    annotator = _clean_annotator(request.query.get("annotator"))
    conn: sqlite3.Connection = request.app["db"]
    mine: Dict[str, Dict[str, Any]] = {}
    if annotator:
        for row in conn.execute("SELECT * FROM judge_audits WHERE annotator = ?", (annotator,)):
            mine[row["item_id"]] = dict(row)
    counts = dict(conn.execute("SELECT item_id, COUNT(*) FROM judge_audits GROUP BY item_id").fetchall())
    # STRICTLY BLIND: hide system_key, system_label, DeepSeek verdict!
    out = []
    for it in request.app["judge_by_id"].values():
        out.append(
            {
                "item_id": it["item_id"],
                "order": it["order"],
                "recording_id": it["recording_id"],
                "subset": it.get("subset", "core60"),
                "media_url": it["media_url"],
                "duration_s": it["duration_s"],
                "subject": it["subject"],
                "recording_mode": it["recording_mode"],
                "problem_text": it["problem_text"],
                "history_messages": it["history_messages"],
                "reply_turns": it["reply_turns"],
                "reference_answer": it["reference_answer"],
                "gold_interaction_type": it["gold_interaction_type"],
                "done_count": counts.get(it["item_id"], 0),
                "my_submission": mine.get(it["item_id"]),
            }
        )
    return web.json_response({"items": out}, headers={"Cache-Control": "no-store"})


async def handle_submit_judge(request: web.Request) -> web.Response:
    if not _is_authorized(request):
        return web.json_response({"error": "unauthorized"}, status=401)
    if not _can_review_judge(request):
        return web.json_response({"error": "judge_only"}, status=403)
    body = await request.json()
    annotator = _clean_annotator(body.get("annotator"))
    item_id = str(body.get("item_id") or "").strip()
    if not annotator:
        return web.json_response({"error": "请先填写审核者昵称"}, status=400)
    it = request.app["judge_by_id"].get(item_id)
    if not it:
        return web.json_response({"error": "未知 item_id"}, status=404)

    c_acc = 1 if body.get("c_acc") else 0
    c_grd = 1 if body.get("c_grd") else 0
    c_ped = 1 if body.get("c_ped") else 0
    overall_pass = 1 if body.get("overall_pass") else 0
    nitpick_type = str(body.get("nitpick_type") or "none").strip()
    ref_match = str(body.get("ref_match") or "aligned").strip()
    notes = str(body.get("notes") or "").strip()[:500]
    elapsed_s = float(body.get("elapsed_s") or 0.0)

    now = time.time()
    conn: sqlite3.Connection = request.app["db"]
    conn.execute(
        """
        INSERT INTO judge_audits (annotator, item_id, recording_id, c_acc, c_grd, c_ped, overall_pass, nitpick_type, ref_match, notes, elapsed_s, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(annotator, item_id) DO UPDATE SET
            c_acc=excluded.c_acc, c_grd=excluded.c_grd, c_ped=excluded.c_ped,
            overall_pass=excluded.overall_pass, nitpick_type=excluded.nitpick_type,
            ref_match=excluded.ref_match, notes=excluded.notes, elapsed_s=excluded.elapsed_s, updated_at=excluded.updated_at
        """,
        (annotator, item_id, it["recording_id"], c_acc, c_grd, c_ped, overall_pass, nitpick_type, ref_match, notes, elapsed_s, now),
    )
    conn.commit()
    append_jsonl(
        "judge_log.jsonl",
        {
            "ts": now,
            "annotator": annotator,
            "item_id": item_id,
            "recording_id": it["recording_id"],
            "c_acc": bool(c_acc),
            "c_grd": bool(c_grd),
            "c_ped": bool(c_ped),
            "overall_pass": bool(overall_pass),
            "nitpick_type": nitpick_type,
            "ref_match": ref_match,
            "notes": notes,
            "elapsed_s": elapsed_s,
        },
    )
    return web.json_response({"ok": True})


async def handle_submit_adjudication(request: web.Request) -> web.Response:
    if not _is_admin(request):
        return web.json_response({"error": "admin_only"}, status=403)
    body = await request.json()
    item_id = str(body.get("item_id") or "").strip()
    adjudicator = _clean_annotator(body.get("adjudicator"))
    final_regime = str(body.get("final_regime") or "").strip()
    t_raw = body.get("final_time_s")
    final_time_s = None if t_raw in (None, "") else round(float(t_raw), 2)
    note = str(body.get("resolution_note") or "").strip()[:500]
    it = request.app["iaa_by_id"].get(item_id)
    if not it or not adjudicator or final_regime not in REGIMES:
        return web.json_response({"error": "参数无效"}, status=400)
    now = time.time()
    conn: sqlite3.Connection = request.app["db"]
    conn.execute(
        """
        INSERT INTO adjudications (item_id, recording_id, adjudicator, final_regime, final_time_s, resolution_note, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(item_id) DO UPDATE SET
            adjudicator=excluded.adjudicator, final_regime=excluded.final_regime,
            final_time_s=excluded.final_time_s, resolution_note=excluded.resolution_note, updated_at=excluded.updated_at
        """,
        (item_id, it["recording_id"], adjudicator, final_regime, final_time_s, note, now),
    )
    conn.commit()
    append_jsonl(
        "adjudication_log.jsonl",
        {
            "ts": now,
            "item_id": item_id,
            "recording_id": it["recording_id"],
            "adjudicator": adjudicator,
            "final_regime": final_regime,
            "final_time_s": final_time_s,
            "resolution_note": note,
        },
    )
    return web.json_response({"ok": True})


# ---------------------------------------------------------------------------
# Live ACL Metrics Computation
# ---------------------------------------------------------------------------
TEMPORAL_MEASURES = {
    **{field: (field,) for field in TEMPORAL_GOLD_FIELDS},
    "self_correction_latency_s": TEMPORAL_FIELDS_BY_REGIME["N2"],
}


def compare_timestamps(pairs):
    """Summarize each event on matching, applicable interaction types."""
    counts = {measure: Counter() for measure in TEMPORAL_MEASURES}
    deviations = {measure: [] for measure in TEMPORAL_MEASURES}
    type_mismatch_n = legacy_pair_n = compared_n = 0
    for left, right, duration in pairs:
        compared_n += 1
        mismatch = left["regime"] != right["regime"]
        legacy = any(side.get("temporal_schema_version") == 1 for side in (left, right))
        type_mismatch_n += mismatch
        legacy_pair_n += legacy
        applicable_fields = [TEMPORAL_FIELDS_BY_REGIME.get(side["regime"], ()) for side in (left, right)]
        for measure, fields in TEMPORAL_MEASURES.items():
            measure_counts = counts[measure]
            if not any(all(field in applicable for field in fields) for applicable in applicable_fields):
                measure_counts["not_applicable_n"] += 1
                continue
            if mismatch:
                measure_counts["type_mismatch_n"] += 1
                continue
            measure_counts["eligible_n"] += 1
            if legacy:
                measure_counts["legacy_n"] += 1
                continue
            a, b = ([side.get(field) for field in fields] for side in (left, right))
            if None in a or None in b:
                measure_counts["missing_n"] += 1
            elif (duration is None
                  or any(not isinstance(t, (int, float)) or isinstance(t, bool) or not 0 <= t <= duration
                         for t in a + b)
                  or (len(fields) == 2 and (a[1] < a[0] or b[1] < b[0]))):
                measure_counts["invalid_n"] += 1
            else:
                delta = (a[1] - a[0]) - (b[1] - b[0]) if len(fields) == 2 else a[0] - b[0]
                # Avoid floating-point noise at the inclusive 1 s and 2 s thresholds.
                deviations[measure].append(round(abs(delta), 9))

    measures = {}
    for measure, values in deviations.items():
        n = len(values)
        measures[measure] = {
            **{key: counts[measure][key] for key in (
                "not_applicable_n", "type_mismatch_n", "eligible_n", "legacy_n", "missing_n", "invalid_n"
            )},
            "valid_n": n,
            "mae_s": round(statistics.mean(values), 3) if n else None,
            "median_abs_deviation_s": round(statistics.median(values), 3) if n else None,
            "within_1s_pct": round(100 * sum(d <= 1.0 for d in values) / n, 1) if n else None,
            "within_2s_pct": round(100 * sum(d <= 2.0 for d in values) / n, 1) if n else None,
        }
    return {
        "compared_n": compared_n,
        "type_mismatch_n": type_mismatch_n,
        "legacy_pair_n": legacy_pair_n,
        "measures": measures,
    }


def gold_temporal_annotation(gold):
    regime = gold["interaction_type"]
    return {
        "regime": regime,
        **{field: gold.get(TEMPORAL_GOLD_FIELDS[field]) for field in TEMPORAL_FIELDS_BY_REGIME[regime]},
    }


def build_metrics_report(app: web.Application) -> Dict[str, Any]:
    conn: sqlite3.Connection = app["db"]
    iaa_by_id = app["iaa_by_id"]

    # 1. IAA Metrics
    iaa_rows = [dict(r) for r in conn.execute("SELECT * FROM iaa_annotations").fetchall()]
    adj_map = {r["item_id"]: dict(r) for r in conn.execute("SELECT * FROM adjudications").fetchall()}
    by_annotator: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    by_item: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in iaa_rows:
        by_annotator[r["annotator"]][r["item_id"]] = r
        by_item[r["item_id"]].append(r)

    annotators = sorted(by_annotator.keys())
    pairwise_iaa = []
    for i in range(len(annotators)):
        for j in range(i + 1, len(annotators)):
            a1, a2 = annotators[i], annotators[j]
            common = sorted(set(by_annotator[a1]) & set(by_annotator[a2]))
            reg_pairs = [(by_annotator[a1][k]["regime"], by_annotator[a2][k]["regime"]) for k in common]
            bin_pairs = [
                ("SPEAK" if by_annotator[a1][k]["regime"] in SPEAK_REGIMES else "SILENT",
                 "SPEAK" if by_annotator[a2][k]["regime"] in SPEAK_REGIMES else "SILENT")
                for k in common
            ]
            temporal = compare_timestamps(
                (by_annotator[a1][k], by_annotator[a2][k], iaa_by_id.get(k, {}).get("duration_s"))
                for k in common
            )
            pairwise_iaa.append(
                {
                    "pair": f"{a1} vs {a2}",
                    "overlap": len(common),
                    "six_way": compute_agreement(reg_pairs, REGIMES),
                    "binary_speak": compute_agreement(bin_pairs, ["SPEAK", "SILENT"]),
                    "temporal": temporal,
                }
            )

    vs_gold_iaa = []
    for a in annotators:
        items_a = by_annotator[a]
        reg_pairs, bin_pairs, temporal_pairs = [], [], []
        clarity_counts = Counter(row["clarity"] for row in items_a.values())
        for iid, row in items_a.items():
            it = iaa_by_id.get(iid)
            if not it:
                continue
            g = it["gold"]
            gr = g["interaction_type"]
            reg_pairs.append((row["regime"], gr))
            bin_pairs.append(("SPEAK" if row["regime"] in SPEAK_REGIMES else "SILENT",
                              "SPEAK" if gr in SPEAK_REGIMES else "SILENT"))
            temporal_pairs.append((row, gold_temporal_annotation(g), it["duration_s"]))
        clear, borderline, defective = (clarity_counts[c] for c in CLARITY_CATEGORIES)
        other = len(items_a) - clear - borderline - defective
        vs_gold_iaa.append(
            {
                "annotator": a,
                "completed": len(items_a),
                "six_way": compute_agreement(reg_pairs, REGIMES),
                "binary_speak": compute_agreement(bin_pairs, ["SPEAK", "SILENT"]),
                "temporal": compare_timestamps(temporal_pairs),
                "missing_reference_item_n": len(items_a) - len(temporal_pairs),
                "clarity": {**dict.fromkeys(CLARITY_CATEGORIES, 0), **clarity_counts},
                "recording_quality": {
                    "defect_flagged": defective, "defect_not_flagged": clear + borderline, "unknown": other,
                },
                "boundary_clarity": {"clear": clear, "borderline": borderline, "unrated": defective + other},
            }
        )

    # Disagreement queue (any item where annotators disagree OR an annotator disagrees with gold)
    disagreements = []
    for iid, rows in sorted(by_item.items()):
        it = iaa_by_id.get(iid)
        if not it:
            continue
        g = it["gold"]
        regs = {r["regime"] for r in rows}
        if len(regs) > 1 or any(r["regime"] != g["interaction_type"] for r in rows):
            disagreements.append(
                {
                    "item_id": iid,
                    "recording_id": it["recording_id"],
                    "subject": it["subject"],
                    "media_url": it["media_url"],
                    "problem_text": it["problem_text"][:100],
                    "gold_regime": g["interaction_type"],
                    "gold_temporal": {k: v for k, v in gold_temporal_annotation(g).items() if k != "regime"},
                    "submissions": [
                        {key: r[key] for key in (
                            "annotator", "regime", "clarity", "notes", "key_time_s",
                            "temporal_schema_version", *TEMPORAL_GOLD_FIELDS,
                        )}
                        for r in rows
                    ],
                    "adjudication": adj_map.get(iid),
                }
            )

    # 2. Causal Human Tutor Baseline Metrics
    hb_rows = [dict(r) for r in conn.execute("SELECT * FROM human_baseline").fetchall()]
    hb_by_ann: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in hb_rows:
        hb_by_ann[r["annotator"]].append(r)

    human_baselines = []
    for ann_name, rows in sorted(hb_by_ann.items()):
        by_reg_pass = defaultdict(list)
        statuses = Counter()
        lats = []
        n0n4_tot, n0n4_fp = 0, 0
        for r in rows:
            it = iaa_by_id.get(r["item_id"])
            if not it:
                continue
            sc = score_human_baseline_episode(it["gold"], it["duration_s"], bool(r["spoke"]), r["t_speak_s"])
            gr = it["gold"]["interaction_type"]
            by_reg_pass[gr].append(1 if sc["pass"] else 0)
            statuses[sc["status"]] += 1
            if "latency_s" in sc:
                lats.append(sc["latency_s"])
            if gr in ("N0", "N4"):
                n0n4_tot += 1
                if not sc["pass"]:
                    n0n4_fp += 1
        reg_rates = {k: round(100.0 * sum(v) / len(v), 1) for k, v in by_reg_pass.items() if v}
        act_vals = [reg_rates[k] for k in ("N1", "N3", "N5") if k in reg_rates]
        res_vals = [reg_rates[k] for k in ("N0", "N2", "N4") if k in reg_rates]
        s_act = sum(act_vals) / len(act_vals) if act_vals else 0.0
        s_res = sum(res_vals) / len(res_vals) if res_vals else 0.0
        h_score = (2 * s_act * s_res / (s_act + s_res)) if (s_act + s_res) > 0 else 0.0
        human_baselines.append(
            {
                "annotator": ann_name,
                "completed": len(rows),
                "H": round(h_score, 1),
                "S_act": round(s_act, 1),
                "S_res": round(s_res, 1),
                "FIR": round(100.0 * n0n4_fp / n0n4_tot, 1) if n0n4_tot else None,
                "median_latency_s": round(statistics.median(lats), 2) if lats else None,
                "by_regime": reg_rates,
                "error_breakdown": dict(statuses),
            }
        )

    report = {
        "totals": {
            "iaa_pool": len(app["iaa_items"]),
            "iaa_submissions": len(iaa_rows),
            "human_baseline_submissions": len(hb_rows),
            "adjudications": len(adj_map),
        },
        "iaa_pairwise": pairwise_iaa,
        "iaa_vs_gold": vs_gold_iaa,
        "disagreements": disagreements,
        "human_baselines": human_baselines,
    }
    if app["judge_by_id"]:
        _add_judge_metrics(app, report)
    return report


def _add_judge_metrics(app: web.Application, report: Dict[str, Any]) -> None:
    conn: sqlite3.Connection = app["db"]
    judge_by_id = app["judge_by_id"]
    j_rows = [dict(r) for r in conn.execute("SELECT * FROM judge_audits").fetchall()]
    j_by_ann: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in j_rows:
        j_by_ann[r["annotator"]].append(r)

    judge_summary = []
    nitpick_by_model: Dict[str, Counter] = defaultdict(Counter)
    nitpick_by_pool: Dict[str, Counter] = defaultdict(Counter)
    ref_match_counts = Counter()

    for r in j_rows:
        it = judge_by_id.get(r["item_id"])
        if not it:
            continue
        hid = it["hidden"]
        nitpick_by_model[hid["system_label"]][r["nitpick_type"]] += 1
        nitpick_by_pool[hid["pool"]][r["nitpick_type"]] += 1
        ref_match_counts[r["ref_match"]] += 1

    for ann_name, rows in sorted(j_by_ann.items()):
        active_pairs, disagree_pairs = [], []
        c_acc_pairs, c_grd_pairs, c_ped_pairs = [], [], []
        diff_phrasing_pass = 0
        for r in rows:
            it = judge_by_id.get(r["item_id"])
            if not it:
                continue
            hid = it["hidden"]
            if hid["judge_pass"] is not None:
                hv = "PASS" if r["overall_pass"] else "FAIL"
                jv = "PASS" if hid["judge_pass"] else "FAIL"
                active_pairs.append((hv, jv))
                if hid.get("dual_judge_disagree"):
                    disagree_pairs.append((hv, jv))
                if hid.get("c_acc") is not None:
                    c_acc_pairs.append(("PASS" if r["c_acc"] else "FAIL", "PASS" if hid["c_acc"] else "FAIL"))
                if hid.get("c_grd") is not None:
                    c_grd_pairs.append(("PASS" if r["c_grd"] else "FAIL", "PASS" if hid["c_grd"] else "FAIL"))
                if hid.get("c_ped") is not None:
                    c_ped_pairs.append(("PASS" if r["c_ped"] else "FAIL", "PASS" if hid["c_ped"] else "FAIL"))
            if r["ref_match"] == "valid_diff_phrasing":
                diff_phrasing_pass += 1
        judge_summary.append(
            {
                "annotator": ann_name,
                "completed": len(rows),
                "vs_deepseek_overall": compute_agreement(active_pairs, ["PASS", "FAIL"]),
                "vs_deepseek_borderline": compute_agreement(disagree_pairs, ["PASS", "FAIL"]),
                "c_acc": compute_agreement(c_acc_pairs, ["PASS", "FAIL"]),
                "c_grd": compute_agreement(c_grd_pairs, ["PASS", "FAIL"]),
                "c_ped": compute_agreement(c_ped_pairs, ["PASS", "FAIL"]),
                "valid_diff_phrasing_n": diff_phrasing_pass,
            }
        )

    report["totals"].update(judge_pool=len(judge_by_id), judge_submissions=len(j_rows))
    report.update({
        "judge_summary": judge_summary,
        "nitpick_by_model": {k: dict(v) for k, v in sorted(nitpick_by_model.items())},
        "nitpick_by_pool": {k: dict(v) for k, v in sorted(nitpick_by_pool.items())},
        "ref_match_counts": dict(ref_match_counts),
    })


async def handle_metrics(request: web.Request) -> web.Response:
    if not _is_admin(request):
        return web.json_response({"error": "admin_only"}, status=403)
    return web.json_response(build_metrics_report(request.app), headers={"Cache-Control": "no-store"})


async def handle_export(request: web.Request) -> web.Response:
    if not _is_admin(request):
        return web.json_response({"error": "admin_only"}, status=403)
    fmt = (request.query.get("format") or "json").lower()
    conn: sqlite3.Connection = request.app["db"]
    if fmt == "json":
        payload = {
            "exported_at": time.time(),
            "metrics": build_metrics_report(request.app),
            "iaa_annotations": [dict(r) for r in conn.execute("SELECT * FROM iaa_annotations").fetchall()],
            "human_baseline": [dict(r) for r in conn.execute("SELECT * FROM human_baseline").fetchall()],
            "adjudications": [dict(r) for r in conn.execute("SELECT * FROM adjudications").fetchall()],
        }
        if request.app["judge_by_id"]:
            payload["judge_audits"] = [dict(r) for r in conn.execute("SELECT * FROM judge_audits")]
        return web.Response(
            text=json.dumps(payload, ensure_ascii=False, indent=2),
            content_type="application/json",
            headers={"Content-Disposition": 'attachment; filename="omnitutor_human_audit_export.json"',
                     "Cache-Control": "no-store"},
        )
    table = request.query.get("table") or "iaa"
    tmap = {
        "iaa": "iaa_annotations",
        "human_baseline": "human_baseline",
        "adjudications": "adjudications",
    }
    if request.app["judge_by_id"]:
        tmap["judge"] = "judge_audits"
    if table not in tmap:
        return web.json_response({"error": "Unknown export table"}, status=400)
    sql_table = tmap[table]
    cursor = conn.execute(f"SELECT * FROM {sql_table}")
    rows = cursor.fetchall()
    buf = io.StringIO()
    if rows or sql_table == "iaa_annotations":
        writer = csv.writer(buf)
        writer.writerow([column[0] for column in cursor.description])
        writer.writerows(rows)
    return web.Response(
        text=buf.getvalue(),
        content_type="text/csv",
        charset="utf-8",
        headers={"Content-Disposition": f'attachment; filename="omnitutor_{table}.csv"',
                 "Cache-Control": "no-store"},
    )


def create_app(access_code: str, *, judge_items: Optional[List[Dict[str, Any]]] = None) -> web.Application:
    """The paper app uses only IAA clips. Embedders can supply their own blind reviews."""
    judge_by_id = {item["item_id"]: item for item in judge_items or ()}
    judge_code = os.environ.get("OMNITUTOR_AUDIT_JUDGE_CODE", "").strip() if judge_by_id else ""
    if access_code and access_code in (judge_code, _admin_code()):
        raise ValueError("Participant access code must differ from Judge and admin access codes")
    iaa_items = json.loads((DATA_DIR / "iaa_items.json").read_text(encoding="utf-8"))
    app = web.Application(client_max_size=4 * 1024 * 1024)
    app["access_code"] = access_code
    app["judge_code"] = judge_code
    app["db"] = init_db()
    app["iaa_items"] = iaa_items
    app["iaa_by_id"] = {x["item_id"]: x for x in iaa_items}
    app["judge_by_id"] = judge_by_id

    app.router.add_get("/", handle_index)
    app.router.add_get("/healthz", handle_healthz)
    app.router.add_get("/api/auth_status", handle_auth_status)
    app.router.add_post("/api/login", handle_login)
    app.router.add_get("/media/{filename}", handle_media)
    app.router.add_get("/api/iaa/items", handle_get_iaa_items)
    app.router.add_post("/api/iaa/submit", handle_submit_iaa)
    app.router.add_post("/api/human_baseline/submit", handle_submit_human_baseline)
    if judge_by_id:
        _init_judge_table(app["db"])
        app.router.add_get("/api/judge/items", handle_get_judge_items)
        app.router.add_post("/api/judge/submit", handle_submit_judge)
    app.router.add_post("/api/adjudicate/submit", handle_submit_adjudication)
    app.router.add_get("/api/metrics", handle_metrics)
    app.router.add_get("/api/export", handle_export)
    return app


def main() -> None:
    p = argparse.ArgumentParser(description="OmniTutor Human Audit & IAA Platform")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=18830)
    p.add_argument("--access-code", default=None)
    args = p.parse_args()

    code = args.access_code
    if code is None:
        code = os.environ.get("OMNITUTOR_ACCESS_CODE", "").strip()
    if not code:
        cand = ROOT / ".access_code"
        if cand.exists():
            code = cand.read_text(encoding="utf-8").strip()

    app = create_app(code or "")
    print(f"[OmniTutor-Audit] Listening on http://{args.host}:{args.port} (IAA={len(app['iaa_items'])}, auth={'ON' if code else 'OFF'})", flush=True)
    web.run_app(app, host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
