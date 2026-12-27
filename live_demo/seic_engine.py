"""Algorithm-1 OmniTutor-SEIC Live Engine (Production Hardened Ultra-Low-Latency Streaming Edition).

Modules & Safety Invariants:
1. Sparse-Ink Foveation (8x12 patch motion, camera-shake rejection, 640px + 2x ink ROI composite)
2. Streaming Verify-First Visual Discovery (~1.5s first-clause proactive error alert!) + Anchored Same-Error Recheck
3. Multi-Protocol True SSE Streaming Dialogue + Prefetched Next-Clause GPU VoxCPM2 Pipelining (0ms inter-clause gap)
4. Ordered Speech Queue + Fail-Closed 80ms Zero-Image 3-Way Addressee Gate + Clean Barge-In Pre-Roll
5. Strict Epoch Isolation (`session_epoch`), Serialized Playback Ownership (`_playback_lock`), & `APCM` Reply-ID Audio Framing
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import re
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Awaitable, Callable, Deque, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

from clients import (
    LLMStreamStats,
    SenseVoiceClient,
    TTSStreamStats,
    VisionLLMClient,
    VoxCPM2StreamClient,
)

SPOKEN_CONCISE_SUFFIX = (
    "\n【语音播报要求】你输出给学生听的 hint_text 或口语回复会直接转成语音朗读："
    "必须控制在 1-2 句简短自然的口语（一般 18-50 字），不要用 Markdown、列表符号或生硬公式括号，"
    "遇到数学式子请按真人老师口语自然念出（例如把 3(x+5)=12 念成“3 乘以括号里的 x 加 5 等于 12”）。"
)

SOCRATIC_NO_SPOILER_RULES = (
    "\n【启发引导红线（绝对禁止剧透！）】\n"
    "- 你是启发式老师，**严禁在给学生听的文字里说出任何学生尚未写出的正确结果**——包括正确展开式、正确化简式、正确中间数值、正确拼写、正确选项或最终答案！\n"
    "- 即使你已经算出正确答案，也只能放在内部验算里，**绝不能说出口**。\n"
    "- 必须采用「点出位置/方法 + 简短反问」两步法：只指出哪一步或哪条通用规则出了问题，再把动手计算、变形或改正的动作留给学生自己完成。\n"
    "- 若学生追问直接要答案，也只给再小一点的思考台阶，绝不直接报出结果。"
)

# Verify-First + Stream-First JSON contract:
# 100% preserves Verify-First (crossed_out_lines -> student_work -> latest_step_valid -> verification BEFORE has_confirmed_error & hint_text),
# while placing hint_text BEFORE step_timeline so instant streaming TTS begins speaking at ~1.4s while step_timeline finishes in parallel!
WATCH_DISCOVER_SOCRATIC = (
    "你是一个严谨、克制的实时多模态作业视觉观察器（教学风格：纯启发式苏格拉底引导，绝对不剧透任何中间或最终答案）。"
    "你只看传入的题目文本与学生作答画面，先检查划掉/重写行并逐行验算，再输出严格单行 JSON（不要输出 Markdown 代码块或任何额外文字）。\n"
    "重要规则：\n"
    "1. 先查划掉与重写（非常关键）：先检查画面中是否有被任意颜色（黑笔、红笔、蓝笔等）横线、斜线或涂抹划掉的旧行填入 crossed_out_lines；即使没有明显划掉线，只要学生在下方重新写出了与原题等价正确的新步骤替代了前面那行错步，也视作前面旧错已作废修正！\n"
    "2. 先验算最新有效一步（latest_step_valid）：将学生最新写下的、未被划掉的那一行直接对照原题验算：\n"
    "   - 若最新有效步对照原题等价正确，设 latest_step_valid=true 且 has_confirmed_error=false（此时 hint_text 必须留空 \"\"！绝不输出多余提示语！）；\n"
    "   - 只有当最新有效步骤本身对照原题确实错误（包括自己写错，或顺着未划掉的前序错步继续往下推导致结果错误）且已写完整时，才设 latest_step_valid=false、writing_state=\"completed_step\" 且 has_confirmed_error=true！\n"
    "3. 若最新一行还没写完（如等号右边空着、刚写半个字），设 writing_state=\"in_progress\"、has_confirmed_error=false 且 hint_text=\"\"；若刚把错处划掉或擦除还没写新步，设 crossed_out_or_erased=true、has_confirmed_error=false 且 hint_text=\"\"。\n"
    "4. 题目追踪：若当前题目为空（自定义/镜头拍题），从画面读出题干填入 detected_problem；若画面明显切换到了另一道新题，设 switched_to_new_problem=true 并填入新题干；否则 detected_problem=\"\" 且 switched_to_new_problem=false。\n"
    "5. 步骤时间轴（step_timeline）：严格只列出当前仍有效（未被划掉、未被下方正确步骤替代）的步骤（最多 6 步）：正确有效步标 \"ok\"；仍未改正的真实错步标 \"error\"（note 写 4-10 字错因）；位于未改正错步之后的派生步骤标 \"doubt\"；未写完的最后一步标 \"in_progress\"。\n"
    "6. 严格按以下字段顺序输出紧凑单行 JSON（当 has_confirmed_error=false 时 hint_text 必须为 \"\"）：\n"
    '{"visibility":"clear|blurry|occluded","writing_state":"empty|in_progress|completed_step|self_correcting","crossed_out_lines":"","crossed_out_or_erased":false,"student_work":"最新未被划掉的有效步骤","latest_step_valid":false,"verification":"15字内简短验算","has_confirmed_error":false,"confidence":95,"error_signature":"","hint_text":"","problem_solved":false,"detected_problem":"","switched_to_new_problem":false,"step_timeline":[{"step":"学生写的有效步骤（不含原题题干）","status":"ok|error|doubt|in_progress","note":""}]}\n'
    "（其中 confidence 为 0 到 100 的整数把握度；step_timeline 只列学生自己写下的步骤，不要把顶部题干本身算作第一步；仅当整道题已完整算出并写下正确的最终结果时设 problem_solved=true。）"
    "仅当 latest_step_valid=false 且 has_confirmed_error=true 时填写 5-15 字 error_signature，以及 1-2 句温和启发式中文 hint_text（只点出问题并反问引导，绝对禁止剧透正确结果）。"
    + SOCRATIC_NO_SPOILER_RULES
    + SPOKEN_CONCISE_SUFFIX
)

WATCH_DISCOVER_DIRECT = (
    "你是一个严谨、克制的实时多模态作业视觉观察器（家长指令：直接讲透错因并给出正确步骤与最终答案）。"
    "你只看传入的题目文本与学生作答画面，先检查划掉/重写行并验算最新有效一步，再输出严格单行 JSON（不要输出 Markdown 代码块或任何额外解释）。\n"
    "重要规则：\n"
    "1. 凡被黑笔/红笔横线、斜线或涂抹划掉的旧行，或已被下方等价正确新行替代的旧行，一律视为已作废，绝不可再标 \"error\"。\n"
    "2. 若最新有效步对照原题等价正确、空白、还没写完（writing_state=\"in_progress\"）或刚划掉（crossed_out_or_erased=true），一律设 has_confirmed_error=false 且 hint_text=\"\"！\n"
    "3. 仅当最新有效步（或顺着未改旧错继续往下写的后续步）对照原题确实错误且已写完整时，才设 latest_step_valid=false、writing_state=\"completed_step\" 且 has_confirmed_error=true。\n"
    "4. 若当前题目为空则从画面读出填入 detected_problem；若明显切换到新题设 switched_to_new_problem=true。\n"
    "5. 严格按以下字段顺序输出紧凑单行 JSON：\n"
    '{"visibility":"clear|blurry|occluded","writing_state":"empty|in_progress|completed_step|self_correcting","crossed_out_lines":"","crossed_out_or_erased":false,"student_work":"最新未被划掉的有效步骤","latest_step_valid":false,"verification":"15字内简短验算","has_confirmed_error":false,"confidence":95,"error_signature":"","hint_text":"","problem_solved":false,"detected_problem":"","switched_to_new_problem":false,"step_timeline":[{"step":"学生写的有效步骤（不含原题题干）","status":"ok|error|doubt|in_progress","note":""}]}\n'
    "（其中 confidence 为 0 到 100 的整数把握度；step_timeline 只列学生自己写下的步骤，不要把顶部题干本身算作第一步；仅当整道题已完整算出并写下正确的最终结果时设 problem_solved=true。）"
    "仅当 has_confirmed_error=true 时，hint_text 用 1-2 句简洁准确的中文直接指出错在哪一步，并明确给出正确步骤与最终答案。"
    + SPOKEN_CONCISE_SUFFIX
)

WATCH_RECHECK_SOCRATIC = (
    "你是一个严谨、客观的作业错步复核观察器（教学风格：启发式引导，不剧透最终答案）。\n"
    "你会收到学生几秒前的画面（图 1）与最新整页画面（图 2，下方附带原疑错位置的 2 倍放大特写）。\n"
    "请客观通读图 2 的整页最新作答并从头重新验算（严禁盲目附和前一次怀疑）：\n"
    "1. 若图 2 中该处被手/笔遮挡、画面模糊、或学生正在涂改写到一半，设 persistence_status=\"uncertain\"。\n"
    "2. 若学生已经把原位置错处划掉、擦除、在原处或下一行重写改对了，或者你重新验算图 2 发现其实没错，必须设 changed_or_erased=true 且 persistence_status=\"corrected\"。\n"
    "3. 只有当你通读图 2 整页并重新验算后，确认仍存在未划掉且未被纠正的真实错步时，才设 persistence_status=\"persists\"，并在 error_signature 标出图 2 当前实际存在的错步名称。\n"
    "严格输出单行 JSON：\n"
    '{"visibility":"clear|blurry|occluded","changed_or_erased":false,"problem_solved":false,"student_work":"客观抄录图2最新有效作答","verification":"重新验算图2","persistence_status":"persists|corrected|uncertain","error_signature":"","confidence":95,"hint_text":"","step_timeline":[{"step":"学生写的有效步骤","status":"ok|error|doubt|in_progress","note":""}]}\n'
    "仅当 persistence_status=\"persists\" 时填写 1-2 句温和启发式中文 hint_text（只点出问题并用反问引导，绝对不要说出正确中间式或最终答案）。"
    + SOCRATIC_NO_SPOILER_RULES
    + SPOKEN_CONCISE_SUFFIX
)

WATCH_RECHECK_DIRECT = WATCH_RECHECK_SOCRATIC.replace(
    "（教学风格：启发式引导，不剧透最终答案）",
    "（家长指令：直接讲透错因并给出正确步骤与最终答案）",
).replace(
    "1-2 句温和启发式中文 hint_text（只点出问题并用反问引导，绝对不要说出正确中间式或最终答案）",
    "1-2 句简洁准确的中文 hint_text，直接点明错因并给出正确步骤与最终答案",
).replace(SOCRATIC_NO_SPOILER_RULES, "")

DIALOGUE_STREAM_SOCRATIC = (
    "你是实时陪伴学生做题的 AI 作业辅导老师（纯启发式苏格拉底引导，绝对禁止替学生算出或说出任何中间结果与最终答案）。\n"
    "【核心铁律：严格抗闲聊，默认保持静默】\n"
    "1. 只有当学生**明确面向你（AI 老师）**且**与当前学习/做题直接相关**（例如向你提问、求助解法、确认步骤思路、或明确喊老师/测试你能不能听到），或者题目要求朗读且读错漏词时，才允许开口回复。\n"
    "2. 凡是以下情况，一律只输出精确标记：[SILENCE]（绝不搭话、绝不劝学、绝不说“我查不到/咱们先专心做题吧”）：\n"
    "   - 闲聊或与当前题目无关的日常话题（聊吃饭、天气、时间、娱乐、工作、八卦、开玩笑等）；\n"
    "   - 旁边人聊天、学生跟家人/同学/同事说话、喊人递东西；\n"
    "   - 自言自语（小声念题、默算、嘀咕、吐槽抱怨如“好难啊/烦死了”）、简短附和（“嗯/好的/知道了/对”）、听不清的残缺半句或环境杂音；\n"
    "   - 只要你拿不准对方是不是在向你问这道题，一律宁可闭嘴输出 [SILENCE]！\n"
    "3. 需要回复时，直接输出 1-2 句简短自然、温和的中文口语（18-50 字），不要 JSON、不要 Markdown、不要前缀；严禁编造学生没写的步骤，绝不替学生算出任何新一步的数字、展开式、化简式或最终答案。"
    + SOCRATIC_NO_SPOILER_RULES
    + SPOKEN_CONCISE_SUFFIX
)

DIALOGUE_STREAM_DIRECT = (
    "你是实时陪伴学生做题的 AI 作业辅导老师（家长指令：直接讲透并给出清晰步骤与最终答案）。\n"
    "【核心铁律：严格抗闲聊，默认保持静默】\n"
    "1. 只有当学生明确面向你且与当前做题直接相关（提问、求助、核对步骤、测试麦克风或朗读读错）时才回复。\n"
    "2. 凡是无关日常闲聊（吃饭/天气/八卦等）、旁人聊天、抱怨叹气、自言自语、简短附和、或拿不准是否在问你——一律只输出精确标记：[SILENCE]（绝不接闲聊、绝不顺嘴劝学）。\n"
    "3. 需要回复时，直接输出 1-2 句简短自然的中文口语（20-55 字），清晰讲明步骤与结果，不要 JSON 或 Markdown。"
    + SPOKEN_CONCISE_SUFFIX
)

_CLAUSE_HARD_ENDS = ("。", "！", "？", "；", "\n", "!", "?")
_CLAUSE_SOFT_ENDS = ("，", "、", "：", ",", ":")


def _is_similar_error_sig(sig_a: str, sig_b: str) -> bool:
    """Fuzzy character-overlap dedup so minor wording changes never nag twice, while distinct errors stay separate."""
    a = re.sub(r"[\s，。！？,.!?、：:（）()\"'“”‘’]+", "", (sig_a or "").strip().lower())
    b = re.sub(r"[\s，。！？,.!?、：:（）()\"'“”‘’]+", "", (sig_b or "").strip().lower())
    if not a or not b:
        return False
    if a == b or (len(a) >= 3 and a in b) or (len(b) >= 3 and b in a):
        return True
    sa, sb = set(a), set(b)
    overlap = len(sa & sb) / float(max(1, min(len(sa), len(sb))))
    return overlap >= 0.6


def _is_silent_backchannel_or_noise(text: str) -> bool:
    s = re.sub(r"[\s，。！？,.!?、~～…·\"'“”‘’]+", "", (text or "").strip().lower())
    if not s or len(s) <= 1:
        return True
    if not re.search(r"[\u4e00-\u9fff a-z0-9]", s):
        return True
    silent_exact = {
        "yeah", "yes", "yep", "yup", "ok", "okay", "oh", "ah", "um", "uh", "hmm", "hm", "no", "well", "so", "right",
        "haha", "hehe", "wow", "wait", "hey",
        "嗯", "嗯嗯", "啊", "哦", "噢", "好", "好的", "好嘞", "好吧", "好呀", "好啊", "对", "对对", "对好嘞", "对好的",
        "行", "行吧", "可以", "知道了", "明白", "明白了", "懂了", "收到", "没问题", "谢谢", "嗯好", "嗯好的", "嗯对",
        "哈哈", "哈哈哈", "呵呵", "唉", "哎", "哎呀", "哇", "我去", "算了", "没事", "没什么", "拜拜", "再见",
    }
    return s in silent_exact


def _jpeg_to_gray_small(jpeg_bytes: bytes, size: Tuple[int, int] = (240, 160)) -> np.ndarray:
    img = Image.open(io.BytesIO(jpeg_bytes)).convert("L").resize(size, Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.float32)


def _canvas_has_student_ink(gray: Optional[np.ndarray]) -> bool:
    if gray is None or gray.shape[0] < 32:
        return False
    return int((gray[26:, :] < 185.0).sum()) >= 20


def _shrink_jpeg_fast(jpeg_bytes: bytes, max_w: int = 640, quality: int = 75) -> bytes:
    img = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
    w, h = img.size
    if w > max_w:
        scale = max_w / float(w)
        img = img.resize((max_w, max(120, int(h * scale))), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def analyze_ink_motion(
    prev_gray: Optional[np.ndarray],
    curr_gray: np.ndarray,
    rows: int = 8,
    cols: int = 12,
    diff_thr: float = 15.0,
) -> Dict[str, Any]:
    if prev_gray is None or prev_gray.shape != curr_gray.shape:
        return {"mean_diff": 0.0, "changed_px": 0, "active_cells": 0, "shake": False, "bbox": None, "ink_ratio": 0.0}
    diff = np.abs(curr_gray - prev_gray)
    mean_diff = float(diff.mean())
    changed_mask = diff >= diff_thr
    changed_px = int(changed_mask.sum())
    h, w = diff.shape
    ch, cw = max(1, h // rows), max(1, w // cols)
    active_coords: List[Tuple[int, int]] = []
    for r in range(rows):
        for c in range(cols):
            patch_mask = changed_mask[r * ch : (r + 1) * ch, c * cw : (c + 1) * cw]
            if int(patch_mask.sum()) >= 2:
                active_coords.append((r, c))
    n_active = len(active_coords)
    total_cells = rows * cols
    shake = (n_active >= int(total_cells * 0.60)) and (mean_diff >= 5.0)
    bbox = None
    if active_coords and not shake:
        r0 = max(0, min(r for r, _ in active_coords) - 1)
        r1 = min(rows, max(r for r, _ in active_coords) + 2)
        c0 = max(0, min(c for _, c in active_coords) - 1)
        c1 = min(cols, max(c for _, c in active_coords) + 2)
        bbox = (c0 / cols, r0 / rows, c1 / cols, r1 / rows)
    return {
        "mean_diff": round(mean_diff, 3),
        "changed_px": changed_px,
        "active_cells": n_active,
        "shake": shake,
        "bbox": bbox,
        "ink_ratio": round(n_active / float(total_cells), 4),
    }


def _ink_bbox_from_gray(gray: np.ndarray, source_mode: str = "board") -> Optional[Tuple[float, float, float, float]]:
    h, w = gray.shape
    y_start = int(h * 0.16) if source_mode == "board" else 0
    mask = gray[y_start:, :] < 185.0
    ys, xs = np.where(mask)
    if len(xs) < 16:
        return None
    x0 = max(0.0, (float(xs.min()) / w) - 0.06)
    x1 = min(1.0, (float(xs.max()) / w) + 0.06)
    y0 = max(0.145 if source_mode == "board" else 0.0, (float(ys.min() + y_start) / h) - 0.06)
    y1 = min(1.0, (float(ys.max() + y_start) / h) + 0.08)
    return (x0, y0, x1, y1)


def _clamp_roi_pixels(
    w: int,
    h: int,
    bbox: Tuple[float, float, float, float],
    source_mode: str = "board",
) -> Tuple[int, int, int, int]:
    x0, y0, x1, y1 = bbox
    if source_mode == "board" and y1 > 0.16:
        y0 = max(y0, 0.145)
    px0 = max(0, int(x0 * w))
    py0 = max(0, int(y0 * h))
    px1 = min(w, max(px0 + 48, int(x1 * w)))
    py1 = min(h, max(py0 + 36, int(y1 * h)))
    return px0, py0, px1, py1


def make_roi_preview_only(
    jpeg_bytes: bytes,
    bbox: Optional[Tuple[float, float, float, float]],
    source_mode: str = "board",
) -> Optional[str]:
    if bbox is None:
        return None
    img = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
    w, h = img.size
    if w > 640:
        scale = 640.0 / w
        img = img.resize((640, max(120, int(h * scale))), Image.Resampling.BILINEAR)
        w, h = img.size
    px0, py0, px1, py1 = _clamp_roi_pixels(w, h, bbox, source_mode=source_mode)
    crop = img.crop((px0, py0, px1, py1))
    cw, ch = crop.size
    zoom_w = min(w, max(220, int(cw * 2.0)))
    zoom_h = min(int(h * 0.62), max(110, int(ch * (zoom_w / max(1, cw)))))
    zoom = crop.resize((zoom_w, zoom_h), Image.Resampling.BILINEAR)
    pbuf = io.BytesIO()
    zoom.save(pbuf, format="JPEG", quality=76)
    return base64.b64encode(pbuf.getvalue()).decode("ascii")


def make_roi_composite(
    jpeg_bytes: bytes,
    bbox: Optional[Tuple[float, float, float, float]],
    source_mode: str = "board",
) -> Tuple[bytes, Optional[str]]:
    img = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
    w, h = img.size
    if w > 640:
        scale = 640.0 / w
        img = img.resize((640, max(120, int(h * scale))), Image.Resampling.LANCZOS)
        w, h = img.size
    if bbox is None:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=80)
        return buf.getvalue(), None

    px0, py0, px1, py1 = _clamp_roi_pixels(w, h, bbox, source_mode=source_mode)
    crop = img.crop((px0, py0, px1, py1))
    cw, ch = crop.size
    zoom_w = min(w, max(220, int(cw * 2.0)))
    zoom_h = min(int(h * 0.62), max(110, int(ch * (zoom_w / max(1, cw)))))
    zoom = crop.resize((zoom_w, zoom_h), Image.Resampling.LANCZOS)

    pbuf = io.BytesIO()
    zoom.save(pbuf, format="JPEG", quality=78)
    roi_preview_b64 = base64.b64encode(pbuf.getvalue()).decode("ascii")

    div_h = 5
    comp = Image.new("RGB", (w, h + div_h + zoom_h), (248, 250, 252))
    comp.paste(img, (0, 0))
    draw = ImageDraw.Draw(comp)
    draw.rectangle([0, h, w, h + div_h], fill=(37, 99, 235))
    draw.rectangle([px0, py0, px1, py1], outline=(16, 185, 129), width=3)
    comp.paste(zoom, ((w - zoom_w) // 2, h + div_h))

    out = io.BytesIO()
    comp.save(out, format="JPEG", quality=80)
    return out.getvalue(), roi_preview_b64


def _strip_xml_tags(s: str) -> str:
    return re.sub(r"</?[a-zA-Z_][a-zA-Z0-9_-]{0,24}>", "", s or "")


def _split_ready_clause(buf: str, *, is_first: bool) -> Tuple[Optional[str], str]:
    s = _strip_xml_tags(buf).lstrip()
    if not s or ("<" in s and ">" not in s):
        return None, buf.lstrip()
    for idx, ch in enumerate(s):
        if ch in _CLAUSE_HARD_ENDS and idx + 1 >= 5:
            return s[: idx + 1].strip(), s[idx + 1 :]
    if is_first and len(s) >= 10:
        for idx in range(9, len(s)):
            if s[idx] in _CLAUSE_SOFT_ENDS:
                return s[: idx + 1].strip(), s[idx + 1 :]
    if len(s) >= 34:
        return s.strip(), ""
    return None, s


def _parse_confidence_pct(val: Any) -> int:
    """Normalize model confidence whether emitted on [0, 1] (e.g. 0.95 or 1) or [0, 100] (e.g. 95)."""
    try:
        v = float(val)
    except (TypeError, ValueError):
        return 0
    if v <= 0.0:
        return 0
    if v <= 1.0:
        return int(round(v * 100.0))
    return min(100, int(round(v)))


def _extract_partial_json_hint(raw_buf: str) -> Tuple[Optional[bool], str, bool]:
    """Incrementally inspect streaming Verify-First JSON buffer.

    Returns (should_speak_alert_or_None_if_undecided, decoded_hint_so_far, hint_field_closed).
    Only returns should_speak_alert=True if:
      - writing_state is NOT 'in_progress' / 'self_correcting' / 'empty' (or confidence >= 80)
      - crossed_out_or_erased is false
      - latest_step_valid is false
      - has_confirmed_error is true
      - confidence >= 70
    """
    m_err = re.search(r'"has_confirmed_error"\s*:\s*(true|false)', raw_buf)
    if not m_err:
        return None, "", False
    if m_err.group(1) == "false":
        return False, "", True

    m_lv = re.search(r'"latest_step_valid"\s*:\s*(true|false)', raw_buf)
    if m_lv and m_lv.group(1) == "true":
        return False, "", True

    m_cr = re.search(r'"crossed_out_or_erased"\s*:\s*(true|false)', raw_buf)
    if m_cr and m_cr.group(1) == "true":
        return False, "", True

    m_conf = re.search(r'"confidence"\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*[,\}]', raw_buf)
    if not m_conf:
        return None, "", False
    conf = _parse_confidence_pct(m_conf.group(1))
    if conf < 70:
        return False, "", True

    m_ws = re.search(r'"writing_state"\s*:\s*"([^"]*)"', raw_buf)
    ws = (m_ws.group(1) if m_ws else "").strip()
    if ws in ("empty", "in_progress", "self_correcting") and not (ws != "self_correcting" and conf >= 85 and ws == "completed_step"):
        if ws != "completed_step":
            return False, "", True

    # Locate `"hint_text": "` string value and decode JSON escapes incrementally
    m_h = re.search(r'"hint_text"\s*:\s*"', raw_buf)
    if not m_h:
        return None, "", False
    pos = m_h.end()
    chars: List[str] = []
    closed = False
    i = pos
    n = len(raw_buf)
    while i < n:
        ch = raw_buf[i]
        if ch == "\\":
            if i + 1 >= n:
                break
            nxt = raw_buf[i + 1]
            if nxt == "n":
                chars.append(" ")
            elif nxt in ('"', "\\", "/"):
                chars.append(nxt)
            elif nxt == "u" and i + 6 <= n:
                try:
                    chars.append(chr(int(raw_buf[i + 2 : i + 6], 16)))
                    i += 6
                    continue
                except Exception:
                    pass
            i += 2
            continue
        if ch == '"':
            closed = True
            break
        chars.append(ch)
        i += 1

    hint_so_far = "".join(chars)
    if closed and not hint_so_far.strip():
        return False, "", True
    return True, hint_so_far, closed


def _norm_math_text(s: str) -> str:
    return re.sub(r"[\s，。！？,.!?；;\"'“”‘’]+", "", (s or "").strip().lower())


def _is_same_problem_text(a: str, b: str) -> bool:
    na, nb = _norm_math_text(a), _norm_math_text(b)
    if not na or not nb:
        return False
    if na == nb or na in nb or nb in na:
        return True
    sa, sb = set(na), set(nb)
    overlap = len(sa & sb) / float(max(1, min(len(sa), len(sb))))
    return overlap >= 0.72


@dataclass
class TimelineStep:
    idx: int
    text: str
    status: str  # "ok" | "fixed" | "error" | "doubt" | "in_progress"
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {"idx": self.idx, "text": self.text, "status": self.status, "note": self.note}


@dataclass
class ProblemState:
    active_problem: str = ""
    source: str = "manual"
    steps: List[TimelineStep] = field(default_factory=list)
    had_error_indices: set = field(default_factory=set)
    had_any_error: bool = False
    solved: bool = False
    completed_problems: List[Dict[str, Any]] = field(default_factory=list)
    updated_at: float = 0.0

    def status_summary(self) -> str:
        if self.solved:
            return "solved"
        if any(s.status == "error" for s in self.steps):
            return "has_error"
        if any(s.status == "doubt" for s in self.steps):
            return "has_doubt"
        if self.steps:
            return "in_progress"
        return "waiting"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "active_problem": self.active_problem,
            "source": self.source,
            "status": self.status_summary(),
            "solved": self.solved,
            "steps": [s.to_dict() for s in self.steps],
            "completed_count": len(self.completed_problems),
            "completed_recent": [c.get("problem", "") for c in self.completed_problems[-3:]],
        }


@dataclass
class PendingHypothesis:
    hyp_id: str
    epoch: int
    voice: str
    tutor_style: str
    error_signature: str
    student_work: str
    hint_text: str
    confidence: int
    discovered_at: float
    pen_settled_at: float
    before_jpeg: bytes
    bbox: Optional[Tuple[float, float, float, float]]
    spec_task: Optional[asyncio.Task] = None
    spec_pcm: bytes = b""
    spec_stats: Optional[TTSStreamStats] = None
    spec_cancel: asyncio.Event = field(default_factory=asyncio.Event)
    recheck_retries: int = 0


class SEICLiveSession:
    """One full-duplex live tutoring session bound to a single WebSocket client."""

    def __init__(
        self,
        *,
        vlm: VisionLLMClient,
        asr: SenseVoiceClient,
        tts: VoxCPM2StreamClient,
        send_json: Callable[[Dict[str, Any]], Awaitable[None]],
        send_audio_pcm: Callable[[int, bytes], Awaitable[None]],
    ) -> None:
        self.vlm = vlm
        self.asr = asr
        self.tts = tts
        self.send_json = send_json
        self.send_audio_pcm = send_audio_pcm

        # Epoch counter isolates problem resets, pauses, and config changes cleanly
        self.session_epoch: int = 1

        # Live configurable knobs
        self.model_id: str = "qwen32b"
        self.voice: str = "casual_zh"
        self.tutor_style: str = "socratic"
        self.patience_s: float = 0.0
        self.problem_text: str = "解方程：3(x + 5) = 12"
        self.proactive_enabled: bool = True
        self.source_mode: str = "board"

        # Visual state
        self.latest_jpeg: Optional[bytes] = None
        self.prev_gray: Optional[np.ndarray] = None
        self.last_watched_gray: Optional[np.ndarray] = None
        self.last_motion_at: float = 0.0
        self.pen_moving: bool = False
        self.has_unseen_ink: bool = False
        self._discover_retries: int = 0
        self.last_roi_bbox: Optional[Tuple[float, float, float, float]] = None
        self.last_roi_emit_at: float = 0.0
        self.last_watch_at: float = 0.0
        self.last_spoken_sig: str = ""
        self.spoken_error_sigs: List[str] = []
        self.last_visual_spoken_work: str = ""
        self.last_error_jpeg: Optional[bytes] = None
        self.awaiting_edit_after_visual: bool = False
        self.last_visual_spoken_at: float = 0.0
        self.last_spoken_at: float = 0.0
        self.hyp: Optional[PendingHypothesis] = None
        self.hyp_seq: int = 0
        self._followup_task: Optional[asyncio.Task] = None
        self._active_visual_task: Optional[asyncio.Task] = None
        self.paused: bool = False
        self.problem_completed: bool = False
        self.praised_solved: bool = False
        self.stuck_nudge_s: float = 15.0
        self.stuck_nudge_count: int = 0
        self._stuck_nudge_task: Optional[asyncio.Task] = None

        # Audio / VAD state (16kHz Int16 mono)
        self.vad_rms_thr: float = 0.032
        self.vad_silence_end_ms: float = 420.0
        self.vad_min_speech_ms: float = 300.0
        self.vad_preroll: Deque[bytes] = deque(maxlen=6)
        self.vad_active: bool = False
        self.vad_buf: bytearray = bytearray()
        self.vad_speech_ms: float = 0.0
        self.vad_silence_ms: float = 0.0
        self._vad_flush_task: Optional[asyncio.Task] = None
        self._barge_in_hits: int = 0

        # Serialized playback ownership
        self._playback_lock = asyncio.Lock()
        self.is_speaking: bool = False
        self.active_owner_rid: int = 0
        self.speak_started_at: float = 0.0
        self.speak_ended_at: float = 0.0
        self.playback_finish_est_at: float = 0.0
        self.active_cancel: Optional[asyncio.Event] = None
        self.active_producer_task: Optional[asyncio.Task] = None
        self.active_stream_ids: set = set()
        self.reply_seq: int = 0

        self.history: List[Dict[str, str]] = []
        self._visual_lock = asyncio.Lock()
        self._dialogue_lock = asyncio.Lock()
        self._closed = False

        # Ordered speech queue so consecutive VAD segments never race out of order
        self._speech_q: asyncio.Queue[Optional[Tuple[int, str, Optional[bytes], bool]]] = asyncio.Queue()
        self._speech_worker_task: Optional[asyncio.Task] = None
        self._ensure_speech_worker()

        self.problem_state: ProblemState = ProblemState(
            active_problem=self.problem_text,
            source="manual" if self.problem_text else "auto",
        )

    def apply_config_update(
        self,
        *,
        model_id: str,
        voice: str,
        tutor_style: str,
        patience_s: float,
        proactive_enabled: bool,
        stuck_nudge_s: float,
    ) -> None:
        voice_or_style_changed = (voice != self.voice) or (tutor_style != self.tutor_style)
        self.model_id = model_id
        self.voice = voice
        self.tutor_style = tutor_style
        self.patience_s = patience_s
        self.proactive_enabled = proactive_enabled
        self.stuck_nudge_s = stuck_nudge_s
        if not proactive_enabled:
            self._cancel_stuck_nudge()
            self._cancel_followup()
            self._cancel_hyp()
        elif voice_or_style_changed and self.hyp is not None:
            # Invalidate stale pre-synthesized audio generated under old voice or old style!
            self.hyp.spec_cancel.set()
            if self.hyp.spec_task and not self.hyp.spec_task.done():
                self.hyp.spec_task.cancel()
            self.hyp.spec_pcm = b""
            self.hyp.spec_stats = None
            self.hyp.voice = voice
            self.hyp.tutor_style = tutor_style

    def update_problem_header_only(self, problem_text: str) -> None:
        """Update active problem title without wiping student strokes when user edits header text."""
        cleaned = (problem_text or "").strip()
        self.problem_text = cleaned
        self.problem_state.active_problem = cleaned
        self.problem_state.source = "manual" if cleaned else "auto"
        self.problem_state.updated_at = time.monotonic()

    def effective_problem_text(self) -> str:
        if self.problem_state.active_problem:
            return self.problem_state.active_problem
        if self.problem_text:
            return self.problem_text
        return "（尚未指定题干，请直接从画面中识别学生正在做的题目）"

    def _format_problem_ledger(self) -> str:
        prob = self.problem_state.active_problem or self.problem_text
        lines: List[str] = []
        if prob:
            src_tag = "自动识别" if self.problem_state.source == "detected" else "当前锁定"
            lines.append(f"正在做的题（{src_tag}）：{prob}")
        if self.problem_state.steps:
            icon_map = {
                "ok": "✓ 正确",
                "fixed": "✓ 已改对",
                "error": "✗ 有错",
                "doubt": "? 存疑",
                "in_progress": "✎ 书写中",
            }
            step_lines = []
            for s in self.problem_state.steps:
                tag = icon_map.get(s.status, s.status)
                note_part = f"（{s.note}）" if s.note else ""
                step_lines.append(f"  {s.idx}. [{tag}] {s.text}{note_part}")
            lines.append("当前做题时间轴记录：\n" + "\n".join(step_lines))
        if self.problem_state.solved:
            lines.append("题目状态：已完整解完且最终答案正确。")
        if not lines:
            return ""
        return "\n【当前做题时间轴】\n" + "\n".join(lines)

    async def emit_problem_state(self) -> None:
        await self.send_json({
            "type": "problem.state",
            "state": self.problem_state.to_dict(),
        })

    def _reconcile_timeline(
        self,
        raw_timeline: Any,
        *,
        student_work: str = "",
        writing_state: str = "",
        has_confirmed_error: bool = False,
        error_signature: str = "",
        verification: str = "",
        problem_solved: bool = False,
        crossed_out: bool = False,
        recheck_corrected: bool = False,
        crossed_lines_raw: str = "",
        latest_step_valid: Optional[bool] = None,
    ) -> Tuple[bool, bool]:
        prev_had_err = any(s.status == "error" for s in self.problem_state.steps)
        prev_err_indices = {s.idx - 1 for s in self.problem_state.steps if s.status == "error"}
        prev_fixed_indices = {s.idx - 1 for s in self.problem_state.steps if s.status == "fixed"}

        parsed: List[TimelineStep] = []
        norm_crossed = _norm_math_text(crossed_lines_raw)
        if isinstance(raw_timeline, list):
            for item in raw_timeline[:6]:
                if not isinstance(item, dict):
                    continue
                txt = str(item.get("step") or item.get("text") or "").strip()
                if not txt:
                    continue
                if norm_crossed and _norm_math_text(txt) and _norm_math_text(txt) in norm_crossed:
                    continue
                if self.problem_state.active_problem and _norm_math_text(txt):
                    ap_norm = _norm_math_text(re.sub(r"^[^：:]+[：:]", "", self.problem_state.active_problem))
                    if ap_norm and _norm_math_text(txt) == ap_norm:
                        continue
                st = str(item.get("status") or "ok").strip().lower()
                if st not in ("ok", "error", "doubt", "in_progress"):
                    st = "ok"
                note = str(item.get("note") or "").strip()[:32]
                parsed.append(TimelineStep(idx=len(parsed) + 1, text=txt[:48], status=st, note=note))

        if latest_step_valid is True and not has_confirmed_error:
            non_err = [s for s in parsed if s.status != "error"]
            if non_err:
                for s in non_err:
                    if s.status == "doubt":
                        s.status = "ok"
                        s.note = ""
                parsed = non_err
                if prev_had_err:
                    self.problem_state.had_error_indices.add(0)

        if not parsed:
            if writing_state == "empty" or (not student_work and not _canvas_has_student_ink(self.prev_gray)):
                self.problem_state.steps = []
                self.problem_state.solved = False
                self.problem_state.updated_at = time.monotonic()
                return False, False
            if student_work:
                if has_confirmed_error:
                    st = "error"
                    note = (error_signature or verification)[:24]
                elif writing_state == "in_progress":
                    st = "in_progress"
                    note = "书写中"
                else:
                    st = "ok"
                    note = ""
                parsed = [TimelineStep(idx=1, text=student_work[:48], status=st, note=note)]
            else:
                return False, prev_had_err

        if has_confirmed_error and not any(s.status == "error" for s in parsed):
            target_i = next((i for i, s in enumerate(parsed) if s.status == "doubt"), len(parsed) - 1)
            parsed[target_i].status = "error"
            if not parsed[target_i].note:
                parsed[target_i].note = (error_signature or verification or "步骤有误")[:24]

        if recheck_corrected:
            for s in parsed:
                if s.status in ("error", "doubt"):
                    s.status = "ok"
                    s.note = ""

        if not has_confirmed_error and any(s.status == "error" for s in parsed):
            first_e = next((i for i, s in enumerate(parsed) if s.status == "error"), -1)
            has_later_ok = first_e >= 0 and any(s.status == "ok" for s in parsed[first_e + 1 :])
            if crossed_out or has_later_ok:
                remaining = [s for s in parsed if s.status != "error"]
                if remaining:
                    parsed = remaining
                    self.problem_state.had_error_indices.add(0)
                elif crossed_out and first_e >= 0:
                    parsed[first_e].status = "in_progress"
                    parsed[first_e].note = "已划掉·待重写"

        first_err_pos: Optional[int] = next((i for i, s in enumerate(parsed) if s.status == "error"), None)
        if first_err_pos is not None:
            for i in range(first_err_pos):
                if parsed[i].status == "ok" and (
                    i in prev_err_indices
                    or i in prev_fixed_indices
                    or i in self.problem_state.had_error_indices
                ):
                    parsed[i].status = "fixed"
                    parsed[i].note = "已改对"
            self.problem_state.had_any_error = True
            self.problem_state.had_error_indices.add(first_err_pos)
            if not parsed[first_err_pos].note and error_signature:
                parsed[first_err_pos].note = error_signature[:24]
            for j in range(first_err_pos + 1, len(parsed)):
                if parsed[j].status == "in_progress":
                    continue
                extra_local = parsed[j].note if parsed[j].status == "error" and parsed[j].note else ""
                parsed[j].status = "doubt"
                parsed[j].note = (
                    f"受第{first_err_pos + 1}步错影响·{extra_local}"
                    if extra_local
                    else f"受第{first_err_pos + 1}步影响·存疑"
                )
            self.problem_state.solved = False
        else:
            for i, s in enumerate(parsed):
                if s.status == "doubt":
                    s.status = "ok"
                    s.note = ""
                if s.status == "ok" and (
                    i in prev_err_indices
                    or i in prev_fixed_indices
                    or i in self.problem_state.had_error_indices
                    or (recheck_corrected and i == len(parsed) - 1)
                ):
                    s.status = "fixed"
                    s.note = "已改对"
            self.problem_state.solved = bool(problem_solved) and (not crossed_out) and all(
                s.status in ("ok", "fixed") for s in parsed
            )

        for k, s in enumerate(parsed, start=1):
            s.idx = k
        self.problem_state.steps = parsed
        self.problem_state.updated_at = time.monotonic()

        has_active_err = first_err_pos is not None
        has_valid_step = any(s.status in ("ok", "fixed") for s in parsed)
        root_just_fixed = (prev_had_err or recheck_corrected) and (not has_active_err) and has_valid_step
        return root_just_fixed, has_active_err

    async def _maybe_handle_problem_update(self, obs: Dict[str, Any]) -> bool:
        detected = str(obs.get("detected_problem") or "").strip()
        switched = bool(obs.get("switched_to_new_problem"))
        cur = self.problem_state.active_problem.strip()

        if not cur and detected:
            self.problem_state.active_problem = detected
            self.problem_state.source = "detected"
            self.problem_state.updated_at = time.monotonic()
            await self.send_json({
                "type": "event",
                "kind": "info",
                "title": "📌 自动识别并锁定当前题目",
                "detail": f"当前正在做：{detected}",
            })
            return False

        if switched and detected and cur and not _is_same_problem_text(cur, detected):
            if self.source_mode == "board" and self.problem_state.source == "manual" and self.problem_text.strip():
                return False
            self.problem_state.completed_problems.append({
                "problem": cur,
                "solved": self.problem_state.solved,
                "steps": len(self.problem_state.steps),
            })
            if len(self.problem_state.completed_problems) > 20:
                self.problem_state.completed_problems = self.problem_state.completed_problems[-20:]
            self.problem_state.active_problem = detected
            self.problem_state.source = "detected"
            self.problem_state.steps = []
            self.problem_state.had_error_indices.clear()
            self.problem_state.had_any_error = False
            self.problem_state.solved = False
            self.problem_state.updated_at = time.monotonic()
            self.spoken_error_sigs.clear()
            self.last_spoken_sig = ""
            self.last_visual_spoken_work = ""
            self.last_error_jpeg = None
            self.awaiting_edit_after_visual = False
            self.problem_completed = False
            self.praised_solved = False
            self.stuck_nudge_count = 0
            self._cancel_stuck_nudge()
            await self.send_json({
                "type": "event",
                "kind": "info",
                "title": "📝 自动识别切换到新题（已重置错题记录）",
                "detail": f"上一题「{cur}」已归档 → 当前新题：{detected}",
            })
            return True
        return False

    def _abort_all_inflight_tasks(self) -> None:
        self._cancel_hyp()
        self._cancel_followup()
        self._cancel_vad_flush()
        self._cancel_stuck_nudge()
        if self._active_visual_task and not self._active_visual_task.done():
            self._active_visual_task.cancel()
        self._active_visual_task = None
        self.vad_active = False
        self.vad_buf.clear()
        self.vad_preroll.clear()
        self.vad_speech_ms = 0.0
        self.vad_silence_ms = 0.0

    def reset_problem(self, problem_text: str) -> None:
        self.session_epoch += 1
        cleaned = (problem_text or "").strip()
        self.problem_text = cleaned
        self.prev_gray = None
        self.last_watched_gray = None
        self.has_unseen_ink = False
        self._discover_retries = 0
        self.last_roi_bbox = None
        self.last_roi_emit_at = 0.0
        self.last_spoken_sig = ""
        self.spoken_error_sigs.clear()
        self.last_visual_spoken_work = ""
        self.last_error_jpeg = None
        self.awaiting_edit_after_visual = False
        self.last_visual_spoken_at = 0.0
        self.problem_completed = False
        self.praised_solved = False
        self.stuck_nudge_count = 0
        self.history.clear()
        self.problem_state = ProblemState(
            active_problem=cleaned,
            source="manual" if cleaned else "auto",
            completed_problems=self.problem_state.completed_problems,
            updated_at=time.monotonic(),
        )
        self._abort_all_inflight_tasks()

    async def reset_problem_async(self, problem_text: str) -> None:
        self.reset_problem(problem_text)
        await self.interrupt_playback("已切换新题，清空上一题语音")

    async def pause_session(self) -> None:
        self.set_paused(True)
        await self.interrupt_playback("已挂断暂停")

    def _cancel_stuck_nudge(self) -> None:
        if self._stuck_nudge_task and not self._stuck_nudge_task.done():
            self._stuck_nudge_task.cancel()
        self._stuck_nudge_task = None

    def set_paused(self, paused: bool) -> None:
        self.paused = bool(paused)
        if self.paused:
            self.session_epoch += 1
            self._abort_all_inflight_tasks()

    def _schedule_stuck_nudge(self, reason: str, delay_s: Optional[float] = None) -> None:
        """Gentle one-shot stuck check-in ONLY when an error is unresolved or a step is incomplete."""
        self._cancel_stuck_nudge()
        if (
            self._closed
            or self.paused
            or not self.proactive_enabled
            or self.problem_completed
            or self.stuck_nudge_s <= 0.0
            or self.stuck_nudge_count >= 1
        ):
            return
        st_sum = self.problem_state.status_summary()
        has_incomplete_step = any(s.status == "in_progress" for s in self.problem_state.steps)
        if reason != "after_error" and st_sum not in ("has_error", "has_doubt") and not has_incomplete_step:
            # Never nag on clean completed steps (preserves N0 wait-time restraint!)
            return

        ep = self.session_epoch
        wait_s = max(0.5, float(delay_s) if delay_s is not None else float(self.stuck_nudge_s))

        async def _nudge() -> None:
            try:
                await asyncio.sleep(wait_s)
                if (
                    self._closed
                    or self.paused
                    or self.session_epoch != ep
                    or not self.proactive_enabled
                    or self.problem_completed
                    or self.stuck_nudge_count >= 1
                ):
                    return
                now = time.monotonic()
                if (
                    self.is_speaking
                    or (now < self.playback_finish_est_at)
                    or self.vad_active
                    or self._dialogue_lock.locked()
                    or self._visual_lock.locked()
                    or self.pen_moving
                    or self.has_unseen_ink
                    or self.hyp is not None
                ):
                    return
                min_idle = max(0.5, self.stuck_nudge_s - 0.5)
                if self.last_motion_at > 0 and (now - self.last_motion_at) < min_idle:
                    return
                if self.last_spoken_at > 0 and (now - self.last_spoken_at) < min_idle:
                    return

                self.stuck_nudge_count += 1
                if reason == "after_error":
                    nudge_text = "我看你刚才没再动笔，是不是这一步有点卡壳呀？哪里不太确定可以直接问我哦。"
                    detail = "提醒后未动笔，温和关心一次；若继续保持安静则不再打扰。"
                else:
                    nudge_text = "我看这一步写了一半停住了，是不是下一步有点拿不准？需要一点小提示吗？"
                    detail = "半步停滞未完，温和询问一次；若继续保持安静则不再打扰。"

                await self.send_json({
                    "type": "event",
                    "kind": "hypothesis",
                    "title": f"💡 停滞 {int(round(self.stuck_nudge_s))} 秒 → 温和补问一次（仅此一次）",
                    "detail": detail,
                })
                await self._speak_text(
                    text=nudge_text,
                    source="stuck_nudge",
                    epoch=ep,
                    micro_note="停滞卡壳补问（最多 1 次）",
                )
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                print(f"[SEIC stuck_nudge error] {type(exc).__name__}: {exc}", flush=True)

        self._stuck_nudge_task = asyncio.create_task(_nudge())

    def _cancel_followup(self) -> None:
        if self._followup_task and not self._followup_task.done():
            self._followup_task.cancel()
        self._followup_task = None

    def _schedule_visual_followup(self, delay_s: float) -> None:
        if self._closed or self.paused or not self.proactive_enabled:
            return
        self._cancel_followup()
        ep = self.session_epoch
        wait_s = max(0.08, float(delay_s))

        async def _runner() -> None:
            try:
                await asyncio.sleep(wait_s)
                if not self._closed and not self.paused and self.session_epoch == ep:
                    await self._maybe_trigger_visual()
            except asyncio.CancelledError:
                pass

        self._followup_task = asyncio.create_task(_runner())

    def _cancel_hyp(self) -> None:
        if self.hyp is not None:
            self.hyp.spec_cancel.set()
            if self.hyp.spec_task and not self.hyp.spec_task.done():
                self.hyp.spec_task.cancel()
            self.hyp = None

    async def interrupt_playback(self, reason: str) -> None:
        """Instant mid-playback / mid-stream retraction with clean stream cleanup."""
        now = time.monotonic()
        had_active = (
            self.is_speaking
            or (now < self.playback_finish_est_at)
            or (self.active_cancel is not None and not self.active_cancel.is_set())
        )
        self.playback_finish_est_at = 0.0
        self._barge_in_hits = 0
        if self.active_cancel is not None:
            self.active_cancel.set()
        if self.active_producer_task is not None and not self.active_producer_task.done():
            self.active_producer_task.cancel()
        sids = list(self.active_stream_ids)
        self.active_stream_ids.clear()
        for sid in sids:
            if sid:
                asyncio.create_task(self.tts.close_stream(sid))
        self.is_speaking = False
        await self.send_json({"type": "audio.stop", "reason": reason})
        if had_active:
            await self.send_json({
                "type": "event",
                "kind": "retract",
                "title": "立刻收声撤回",
                "detail": reason,
            })

    def _cancel_vad_flush(self) -> None:
        if self._vad_flush_task and not self._vad_flush_task.done():
            self._vad_flush_task.cancel()
        self._vad_flush_task = None

    def _schedule_vad_flush(self, delay_s: float = 0.55) -> None:
        self._cancel_vad_flush()
        ep = self.session_epoch

        async def _flush() -> None:
            try:
                await asyncio.sleep(delay_s)
                if self._closed or self.paused or self.session_epoch != ep or not self.vad_active:
                    return
                seg = bytes(self.vad_buf)
                sp_ms = self.vad_speech_ms
                self.vad_active = False
                self.vad_buf.clear()
                self.vad_speech_ms = 0.0
                self.vad_silence_ms = 0.0
                if sp_ms >= self.vad_min_speech_ms and len(seg) >= 3200:
                    self._ensure_speech_worker()
                    self._speech_q.put_nowait((ep, "", seg, False))
                else:
                    await self._emit_state("IDLE", "过滤短暂环境杂音")
            except asyncio.CancelledError:
                pass

        self._vad_flush_task = asyncio.create_task(_flush())

    def _ensure_speech_worker(self) -> None:
        if self._closed:
            return
        if self._speech_worker_task is None or self._speech_worker_task.done():
            try:
                loop = asyncio.get_running_loop()
                self._speech_worker_task = loop.create_task(self._speech_worker_loop())
            except RuntimeError:
                pass

    def enqueue_simulated_speech(self, text: str) -> None:
        if self._closed or self.paused or not text.strip():
            return
        self._ensure_speech_worker()
        self._speech_q.put_nowait((self.session_epoch, text.strip(), None, True))

    async def _speech_worker_loop(self) -> None:
        """Strictly sequential speech processing loop so segments never overtake one another."""
        while not self._closed:
            try:
                item = await self._speech_q.get()
                if item is None or self._closed:
                    break
                ep, sim_txt, pcm_seg, is_sim = item
                if self.paused or ep != self.session_epoch:
                    continue
                if is_sim:
                    await self.handle_user_transcript(sim_txt, asr_ms=0.0, is_simulated=True, epoch=ep)
                elif pcm_seg:
                    await self._handle_speech_segment(pcm_seg, epoch=ep)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                print(f"[SEIC speech_worker error] {type(exc).__name__}: {exc}", flush=True)

    async def _emit_state(self, state: str, label: str, extra: Optional[Dict[str, Any]] = None) -> None:
        msg: Dict[str, Any] = {"type": "state", "state": state, "label": label}
        if extra:
            msg.update(extra)
        await self.send_json(msg)

    async def _speak_text(
        self,
        *,
        text: str,
        source: str,
        epoch: Optional[int] = None,
        asr_ms: float = 0.0,
        vlm_ms: float = 0.0,
        e2e_base_ms: float = 0.0,
        micro_note: str = "",
        cached_pcm: Optional[bytes] = None,
        cached_stats: Optional[TTSStreamStats] = None,
    ) -> None:
        clean = (text or "").strip()
        ep = self.session_epoch if epoch is None else epoch
        if not clean or self._closed or self.paused or ep != self.session_epoch:
            return
        if self.is_speaking:
            await self.interrupt_playback("新回复替换旧播报")

        async with self._playback_lock:
            if self._closed or self.paused or ep != self.session_epoch:
                return
            self.reply_seq += 1
            rid = self.reply_seq
            cancel_ev = asyncio.Event()
            self.active_cancel = cancel_ev
            self.active_owner_rid = rid
            self.is_speaking = True
            self.speak_started_at = time.monotonic()

            spec_hit = cached_pcm is not None and len(cached_pcm) >= 1600
            sr = int(cached_stats.sample_rate if (spec_hit and cached_stats) else 24000) or 24000
            bytes_per_sec = float(max(1, sr * 2))
            ttfa_ms = 0.0
            tts_total_ms = 0.0
            total_bytes = 0
            sid = ""

            await self._emit_state("SPEAKING", "正在语音讲解")
            await self.send_json({"type": "audio.start", "reply_id": rid, "sample_rate": sr, "channels": 1})

            try:
                if spec_hit and cached_pcm is not None:
                    tts_total_ms = round(cached_stats.total_ms, 1) if cached_stats else 0.0
                    tot_ms = round(e2e_base_ms if e2e_base_ms > 0 else (asr_ms + vlm_ms), 1)
                    await self.send_json({
                        "type": "tutor.reply",
                        "reply_id": rid,
                        "source": source,
                        "text": clean,
                        "micro_note": micro_note,
                        "latencies": {
                            "asr_ms": round(asr_ms, 1),
                            "vlm_ms": round(vlm_ms, 1),
                            "tts_ttfa_ms": 0.0,
                            "tts_total_ms": tts_total_ms,
                            "total_ms": tot_ms,
                            "speculative_hit": True,
                        },
                    })
                    step = 9600
                    for off in range(0, len(cached_pcm), step):
                        if cancel_ev.is_set() or self._closed or self.paused or ep != self.session_epoch:
                            break
                        chunk = cached_pcm[off : off + step]
                        total_bytes += len(chunk)
                        await self.send_audio_pcm(rid, chunk)
                        await asyncio.sleep(0.018)
                else:
                    it, stats, sid = await self.tts.stream_pcm24k(clean, voice=self.voice, cancel_event=cancel_ev)
                    if sid:
                        self.active_stream_ids.add(sid)
                    if stats.sample_rate and stats.sample_rate != sr:
                        sr = int(stats.sample_rate)
                        bytes_per_sec = float(max(1, sr * 2))
                        await self.send_json({"type": "audio.start", "reply_id": rid, "sample_rate": sr, "channels": 1})
                    sent_meta = False
                    async for chunk in it:
                        if cancel_ev.is_set() or self._closed or self.paused or ep != self.session_epoch:
                            break
                        if not sent_meta:
                            sent_meta = True
                            ttfa_ms = round(stats.first_audio_ms, 1)
                            tot_ms = round((e2e_base_ms if e2e_base_ms > 0 else (asr_ms + vlm_ms)) + ttfa_ms, 1)
                            await self.send_json({
                                "type": "tutor.reply",
                                "reply_id": rid,
                                "source": source,
                                "text": clean,
                                "micro_note": micro_note,
                                "latencies": {
                                    "asr_ms": round(asr_ms, 1),
                                    "vlm_ms": round(vlm_ms, 1),
                                    "tts_ttfa_ms": ttfa_ms,
                                    "tts_total_ms": None,
                                    "total_ms": tot_ms,
                                    "speculative_hit": False,
                                },
                            })
                        total_bytes += len(chunk)
                        await self.send_audio_pcm(rid, chunk)
                    tts_total_ms = round(stats.total_ms, 1)
                    if sent_meta and not cancel_ev.is_set():
                        await self.send_json({
                            "type": "tutor.tts_done",
                            "reply_id": rid,
                            "tts_total_ms": tts_total_ms,
                            "audio_duration_s": round(total_bytes / bytes_per_sec, 2),
                        })
            finally:
                if sid:
                    self.active_stream_ids.discard(sid)
                was_cancelled = cancel_ev.is_set() or self.paused or (ep != self.session_epoch)
                if not was_cancelled and total_bytes > 0:
                    await self.send_json({"type": "audio.end", "reply_id": rid, "audio_duration_s": round(total_bytes / bytes_per_sec, 2)})
                # Only commit to conversation history if speech actually played without instant cancellation!
                if total_bytes > 0 and not was_cancelled and ep == self.session_epoch:
                    self.history.append({"role": "tutor", "text": clean})
                    if len(self.history) > 10:
                        self.history = self.history[-10:]
                if self.active_owner_rid == rid:
                    self.last_spoken_at = time.monotonic()
                    self.speak_ended_at = self.last_spoken_at
                    if was_cancelled:
                        self.playback_finish_est_at = 0.0
                    else:
                        audio_dur_s = total_bytes / bytes_per_sec
                        self.playback_finish_est_at = max(self.speak_ended_at, self.speak_started_at + audio_dur_s)
                    self.is_speaking = False
                    self.active_owner_rid = 0
                if not self.paused and ep == self.session_epoch:
                    if not self.vad_active and not self._dialogue_lock.locked():
                        await self._emit_state("IDLE", "安静观察中")
                    if self.has_unseen_ink or self.hyp is not None:
                        rem_play = max(0.15, self.playback_finish_est_at - time.monotonic() + 0.15)
                        self._schedule_visual_followup(rem_play)
                    elif (
                        not was_cancelled
                        and source == "visual_error"
                        and not self.problem_completed
                        and self.stuck_nudge_count == 0
                    ):
                        rem_play = max(0.0, self.playback_finish_est_at - time.monotonic())
                        self._schedule_stuck_nudge("after_error", delay_s=rem_play + self.stuck_nudge_s)

    async def _play_clause_queue_pipelined(
        self,
        *,
        sentence_q: "asyncio.Queue[Optional[Tuple[str, float]]]",
        first_item: Tuple[str, float],
        cancel_ev: asyncio.Event,
        producer_task: asyncio.Task,
        epoch: int,
        source: str,
        asr_ms: float,
        e2e_offset_ms: float,
        ttft_ms_getter: Callable[[], float],
        micro_prefix: str,
    ) -> None:
        """Stream clauses through VoxCPM2 with next-clause prefetching (0ms inter-clause gap) & owner safety."""
        if self._closed or self.paused or epoch != self.session_epoch:
            return
        if self.is_speaking:
            await self.interrupt_playback("切换最新语音讲解")

        async with self._playback_lock:
            if self._closed or self.paused or epoch != self.session_epoch or cancel_ev.is_set():
                return
            self.reply_seq += 1
            rid = self.reply_seq
            self.active_cancel = cancel_ev
            self.active_producer_task = producer_task
            self.active_owner_rid = rid
            self.is_speaking = True
            self.speak_started_at = time.monotonic()

            sr = 24000
            bytes_per_sec = 48000.0
            await self._emit_state("SPEAKING", "正在流式语音讲解")
            await self.send_json({"type": "audio.start", "reply_id": rid, "sample_rate": sr, "channels": 1})

            total_bytes = 0
            sent_first_reply = False
            first_tts_ttfa_ms = 0.0
            played_clauses: List[str] = []
            tts_wall_start = time.monotonic()
            prefetched_task: Optional[asyncio.Task] = None

            async def _start_clause_tts(c_txt: str) -> Tuple[str, AsyncIterator[bytes], TTSStreamStats, str]:
                it, st, sid = await self.tts.stream_pcm24k(c_txt, voice=self.voice, cancel_event=cancel_ev)
                if sid:
                    self.active_stream_ids.add(sid)
                return c_txt, it, st, sid

            try:
                curr_item: Optional[Tuple[str, float]] = first_item
                curr_tts_tuple: Optional[Tuple[str, AsyncIterator[bytes], TTSStreamStats, str]] = None

                while curr_item is not None:
                    if cancel_ev.is_set() or self._closed or self.paused or epoch != self.session_epoch:
                        break
                    clause_text, clause_ready_ms = curr_item
                    if curr_tts_tuple is not None:
                        _, it, stats, sid = curr_tts_tuple
                        curr_tts_tuple = None
                    else:
                        _, it, stats, sid = await _start_clause_tts(clause_text)

                    if stats.sample_rate and stats.sample_rate != sr:
                        sr = int(stats.sample_rate)
                        bytes_per_sec = float(max(1, sr * 2))
                        await self.send_json({"type": "audio.start", "reply_id": rid, "sample_rate": sr, "channels": 1})

                    played_clauses.append(clause_text)
                    accumulated_text = "".join(played_clauses).strip()

                    if sent_first_reply:
                        await self.send_json({
                            "type": "tutor.reply_append",
                            "reply_id": rid,
                            "text": accumulated_text,
                        })

                    # Check if next clause is already ready in sentence_q and prefetch its TTS immediately!
                    next_item: Optional[Tuple[str, float]] = None
                    next_known = False
                    if not sentence_q.empty():
                        next_item = sentence_q.get_nowait()
                        next_known = True
                        if next_item is not None and not cancel_ev.is_set():
                            prefetched_task = asyncio.create_task(_start_clause_tts(next_item[0]))

                    async for chunk in it:
                        if cancel_ev.is_set() or self._closed or self.paused or epoch != self.session_epoch:
                            break
                        if not next_known and not sentence_q.empty():
                            next_item = sentence_q.get_nowait()
                            next_known = True
                            if next_item is not None and not cancel_ev.is_set():
                                prefetched_task = asyncio.create_task(_start_clause_tts(next_item[0]))
                        if not sent_first_reply:
                            sent_first_reply = True
                            first_tts_ttfa_ms = round(stats.first_audio_ms, 1)
                            tot_ms = round(e2e_offset_ms + asr_ms + clause_ready_ms + first_tts_ttfa_ms, 1)
                            await self.send_json({
                                "type": "tutor.reply",
                                "reply_id": rid,
                                "source": source,
                                "text": accumulated_text,
                                "micro_note": f"{micro_prefix}（首字 {int(ttft_ms_getter())}ms · 首句 {int(clause_ready_ms)}ms）",
                                "latencies": {
                                    "asr_ms": round(asr_ms, 1),
                                    "vlm_ms": round(clause_ready_ms, 1),
                                    "tts_ttfa_ms": first_tts_ttfa_ms,
                                    "tts_total_ms": None,
                                    "total_ms": tot_ms,
                                    "speculative_hit": False,
                                },
                            })
                        total_bytes += len(chunk)
                        await self.send_audio_pcm(rid, chunk)

                    if sid:
                        self.active_stream_ids.discard(sid)
                    if cancel_ev.is_set() or self._closed or self.paused or epoch != self.session_epoch:
                        break

                    if next_known:
                        curr_item = next_item
                        if prefetched_task is not None:
                            curr_tts_tuple = await prefetched_task
                            prefetched_task = None
                    else:
                        curr_item = await sentence_q.get()

                if not cancel_ev.is_set():
                    await producer_task
                if sent_first_reply and not cancel_ev.is_set():
                    await self.send_json({
                        "type": "tutor.tts_done",
                        "reply_id": rid,
                        "tts_total_ms": round((time.monotonic() - tts_wall_start) * 1000.0, 1),
                        "audio_duration_s": round(total_bytes / bytes_per_sec, 2),
                    })
            finally:
                if prefetched_task is not None:
                    if not prefetched_task.done():
                        prefetched_task.cancel()
                    try:
                        _, _, _, pf_sid = await prefetched_task
                        if pf_sid:
                            await self.tts.close_stream(pf_sid)
                    except Exception:
                        pass
                was_cancelled = cancel_ev.is_set() or self.paused or (epoch != self.session_epoch)
                if not producer_task.done():
                    cancel_ev.set()
                    producer_task.cancel()
                    try:
                        await asyncio.wait_for(producer_task, timeout=0.4)
                    except Exception:
                        pass
                if self.active_producer_task is producer_task:
                    self.active_producer_task = None
                if not was_cancelled and total_bytes > 0:
                    await self.send_json({"type": "audio.end", "reply_id": rid, "audio_duration_s": round(total_bytes / bytes_per_sec, 2)})

                # Record ONLY clauses that were actually spoken before any cancellation!
                spoken_text = "".join(played_clauses).strip()
                if spoken_text and total_bytes > 0 and epoch == self.session_epoch:
                    self.history.append({"role": "tutor", "text": spoken_text})
                    if len(self.history) > 10:
                        self.history = self.history[-10:]

                if self.active_owner_rid == rid:
                    self.last_spoken_at = time.monotonic()
                    self.speak_ended_at = self.last_spoken_at
                    if was_cancelled:
                        self.playback_finish_est_at = 0.0
                    else:
                        audio_dur_s = total_bytes / bytes_per_sec
                        self.playback_finish_est_at = max(self.speak_ended_at, self.speak_started_at + audio_dur_s)
                    self.is_speaking = False
                    self.active_owner_rid = 0

                if not self.paused and epoch == self.session_epoch:
                    if not self.vad_active:
                        await self._emit_state("IDLE", "安静观察中")
                    if self.has_unseen_ink or self.hyp is not None:
                        rem_play = max(0.15, self.playback_finish_est_at - time.monotonic() + 0.15)
                        self._schedule_visual_followup(rem_play)
                    elif (
                        not was_cancelled
                        and source == "visual_error"
                        and not self.problem_completed
                        and self.stuck_nudge_count == 0
                    ):
                        rem_play = max(0.0, self.playback_finish_est_at - time.monotonic())
                        self._schedule_stuck_nudge("after_error", delay_s=rem_play + self.stuck_nudge_s)

    async def on_video_frame(self, jpeg_bytes: bytes, source_mode: str = "board") -> None:
        if self._closed or self.paused:
            return
        now = time.monotonic()
        self.source_mode = source_mode or self.source_mode
        self.latest_jpeg = jpeg_bytes
        curr_gray = await asyncio.to_thread(_jpeg_to_gray_small, jpeg_bytes)
        if self._closed or self.paused:
            return
        first_frame = self.prev_gray is None
        diff_thr = 13.0 if self.source_mode == "board" else 18.0
        motion = analyze_ink_motion(self.prev_gray, curr_gray, diff_thr=diff_thr)
        self.prev_gray = curr_gray

        if self.last_watched_gray is None:
            self.last_watched_gray = curr_gray
            if first_frame:
                if _canvas_has_student_ink(curr_gray):
                    self.has_unseen_ink = True
                    self.last_motion_at = now - 1.0
                    self.last_roi_bbox = _ink_bbox_from_gray(curr_gray, source_mode=self.source_mode)
                    if self.last_roi_bbox is not None:
                        roi_live = await asyncio.to_thread(
                            make_roi_preview_only, jpeg_bytes, self.last_roi_bbox, self.source_mode
                        )
                        if roi_live:
                            self.last_roi_emit_at = now
                            await self.send_json({"type": "roi.update", "roi_preview_b64": roi_live})
                    self._schedule_visual_followup(0.20)
                return

        if motion["shake"]:
            await self._emit_state("IDLE", "过滤镜头晃动", {"motion": motion})
            return

        moved = (motion["changed_px"] >= 6) or (motion["active_cells"] >= 1)
        if moved:
            self.last_motion_at = now
            self.pen_moving = True
            self.has_unseen_ink = True
            self._discover_retries = 0
            self.problem_completed = False
            self.stuck_nudge_count = 0
            self._cancel_stuck_nudge()
            if self.awaiting_edit_after_visual:
                if self.source_mode == "board" or ((now - self.last_visual_spoken_at) >= 0.45 and motion["changed_px"] >= 12):
                    self.awaiting_edit_after_visual = False
            if self.hyp is not None:
                self.hyp.discovered_at = max(self.hyp.discovered_at, now - self.patience_s + 0.9)
            cum = analyze_ink_motion(self.last_watched_gray, curr_gray, diff_thr=diff_thr)
            if cum["bbox"] is not None:
                self.last_roi_bbox = cum["bbox"]
            elif motion["bbox"] is not None:
                self.last_roi_bbox = motion["bbox"]

            roi_live: Optional[str] = None
            if self.last_roi_bbox is not None and (now - self.last_roi_emit_at) >= 0.20:
                roi_live = await asyncio.to_thread(
                    make_roi_preview_only, jpeg_bytes, self.last_roi_bbox, self.source_mode
                )
                if roi_live:
                    self.last_roi_emit_at = now

            speaker_playing = self.is_speaking or (now < self.playback_finish_est_at)
            if speaker_playing:
                if roi_live:
                    await self.send_json({"type": "roi.update", "roi_preview_b64": roi_live})
                rem_play = max(0.35, (self.playback_finish_est_at - now) + 0.15)
                self._schedule_visual_followup(rem_play)
            else:
                extra: Dict[str, Any] = {"motion": motion}
                if roi_live:
                    extra["roi_preview_b64"] = roi_live
                await self._emit_state("WRITING", "学生落笔书写中（保持静默）", extra)
                self._schedule_visual_followup(0.48)
            return

        if not self.has_unseen_ink and self.last_watched_gray is not None:
            cum = analyze_ink_motion(self.last_watched_gray, curr_gray, diff_thr=diff_thr)
            if not cum["shake"] and cum["changed_px"] >= 14:
                self.has_unseen_ink = True
                self.last_motion_at = now - 0.7
                if cum["bbox"] is not None:
                    self.last_roi_bbox = cum["bbox"]

        if self.has_unseen_ink and self.last_roi_bbox is not None and (now - self.last_roi_emit_at) >= 0.22:
            roi_live = await asyncio.to_thread(
                make_roi_preview_only, jpeg_bytes, self.last_roi_bbox, self.source_mode
            )
            if roi_live:
                self.last_roi_emit_at = now
                await self.send_json({"type": "roi.update", "roi_preview_b64": roi_live})

        self.pen_moving = False
        await self._maybe_trigger_visual()

    async def _maybe_trigger_visual(self) -> None:
        if self._closed or self.paused or self.latest_jpeg is None or self.prev_gray is None:
            return
        now = time.monotonic()
        jpeg_bytes = self.latest_jpeg
        curr_gray = self.prev_gray
        ep = self.session_epoch

        settled_s = (now - self.last_motion_at) if self.last_motion_at > 0 else 9.9
        speaker_playing = self.is_speaking or (now < self.playback_finish_est_at)

        if not self.proactive_enabled:
            return

        if self.vad_active or speaker_playing or self._dialogue_lock.locked():
            if self.has_unseen_ink or self.hyp is not None:
                wait_s = max(0.30, (self.playback_finish_est_at - now) + 0.15) if speaker_playing else 0.45
                self._schedule_visual_followup(wait_s)
            return

        if self.awaiting_edit_after_visual:
            if (now - self.last_visual_spoken_at) < 15.0:
                return
            self.awaiting_edit_after_visual = False

        if self.hyp is not None:
            if self.hyp.epoch != ep:
                self._cancel_hyp()
                return
            waited = now - self.hyp.discovered_at
            rem = max(0.0, self.patience_s - waited)
            if waited < self.patience_s:
                await self._emit_state(
                    "WAIT_SETTLE",
                    f"盯上「{self.hyp.error_signature}」，后台已预合语音，等自改 {rem:.1f}s",
                    {"hyp_sig": self.hyp.error_signature, "wait_remaining_s": round(rem, 1)},
                )
                self._schedule_visual_followup(min(0.45, rem + 0.06))
                return
            if not self._visual_lock.locked():
                self._active_visual_task = asyncio.create_task(self._run_recheck(jpeg_bytes, curr_gray, ep))
            else:
                self._schedule_visual_followup(0.30)
            return

        if self.has_unseen_ink:
            if settled_s < 0.42:
                self._schedule_visual_followup(0.45 - settled_s)
                return
            since_watch = now - self.last_watch_at
            if since_watch < 0.70:
                self._schedule_visual_followup(0.73 - since_watch)
                return
            if self._visual_lock.locked():
                self._schedule_visual_followup(0.30)
                return
            self._active_visual_task = asyncio.create_task(self._run_discover(jpeg_bytes, curr_gray, ep))

    async def _run_discover(self, jpeg_bytes: bytes, snapshot_gray: np.ndarray, epoch: int) -> None:
        async with self._visual_lock:
            if self._closed or self.paused or epoch != self.session_epoch:
                return
            try:
                await self._run_discover_inner(jpeg_bytes, snapshot_gray, epoch)
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                print(f"[SEIC _run_discover error] {type(exc).__name__}: {exc}", flush=True)
                if self._discover_retries < 1 and not self.paused and epoch == self.session_epoch:
                    self._discover_retries += 1
                    self._schedule_visual_followup(0.6)
                await self._emit_state("IDLE", "安静观察中")

    async def _run_discover_inner(self, jpeg_bytes: bytes, snapshot_gray: np.ndarray, epoch: int) -> None:
        started_at = time.monotonic()
        settle_origin = self.last_motion_at if self.last_motion_at > 0 else started_at
        self.last_watch_at = started_at

        comp_jpeg, roi_b64 = await asyncio.to_thread(
            make_roi_composite, jpeg_bytes, self.last_roi_bbox, self.source_mode
        )
        if self._closed or self.paused or epoch != self.session_epoch:
            return
        if roi_b64:
            self.last_roi_emit_at = started_at
        await self._emit_state("WATCHING", "停笔落定 · 核验笔迹", {"roi_preview_b64": roi_b64})

        sys_p = WATCH_DISCOVER_DIRECT if self.tutor_style == "direct" else WATCH_DISCOVER_SOCRATIC
        socratic_tail = (
            "（记住：启发引导模式，hint_text 绝不能说出正确展开式、正确中间数值或最终答案，只点出问题并用反问引导；若无错则 hint_text 留空 \"\"！）"
            if self.tutor_style != "direct"
            else "（若无错则 hint_text 留空 \"\"！）"
        )
        if self.last_error_jpeg is not None:
            before_small = await asyncio.to_thread(_shrink_jpeg_fast, self.last_error_jpeg, 640, 75)
            vlm_jpegs = [before_small, comp_jpeg]
            user_q = (
                f"当前题目：{self.effective_problem_text()}\n"
                "图 1 是几秒前的草稿画面，图 2 是现在的最新画面（下方若有蓝线隔开的局部 2 倍放大区，请重点细看该区域）。\n"
                "请对比图 1 和图 2，完全从头客观重新验算图 2：\n"
                "- 若原来的某一行已被划掉（黑笔/红笔横线、斜线或涂抹）、擦除，或下方重写了正确的替代步骤，则旧行已作废，绝不可再标 error，只保留最新有效步骤标 ok，并设 has_confirmed_error=false、hint_text=\"\"！\n"
                "- 若旧错未被划掉且顺着错误前提继续推导出了后续错步，则未改错步标 error、后续派生步标 doubt，并设 has_confirmed_error=true。\n"
                f"请严格按字段顺序输出单行 JSON。{socratic_tail}"
            )
        else:
            vlm_jpegs = [comp_jpeg]
            user_q = (
                f"当前题目：{self.effective_problem_text()}\n"
                f"请客观读出学生最新书写画面中的所有有效步骤（已被黑笔或红笔划掉的旧行直接忽略不计入），对照原题从头验算并严格按字段顺序输出单行 JSON。{socratic_tail}"
            )

        # FAST STREAMING PATH when patience_s <= 0.1 (default instant mode):
        # Verify-First fields arrive first -> as soon as has_confirmed_error=true & hint_text first clause arrives,
        # stream voice immediately (~1.5s!) while step_timeline finishes in parallel!
        if self.patience_s <= 0.1:
            await self._run_discover_streaming_instant(
                jpeg_bytes=jpeg_bytes,
                snapshot_gray=snapshot_gray,
                vlm_jpegs=vlm_jpegs,
                sys_p=sys_p,
                user_q=user_q,
                started_at=started_at,
                settle_origin=settle_origin,
                epoch=epoch,
            )
            return

        # PATIENCE > 0 PATH: Non-streaming JSON discovery + background speculative TTS pre-synthesis
        obs, vlm_ms, _ = await self.vlm.infer_json(
            preset_id=self.model_id,
            system_prompt=sys_p,
            user_text=user_q,
            jpegs=vlm_jpegs,
            max_tokens=560,
        )
        if self._closed or self.paused or epoch != self.session_epoch:
            return
        if obs.get("parse_error"):
            if self._discover_retries < 1:
                self._discover_retries += 1
                self._schedule_visual_followup(0.5)
            else:
                self.has_unseen_ink = False
                self._discover_retries = 0
            await self.send_json({
                "type": "event",
                "kind": "info",
                "title": f"视觉初筛重试（{int(vlm_ms)}ms）",
                "detail": str(obs.get("parse_error")),
            })
            await self._emit_state("IDLE", "安静观察中")
            return

        await self._finalize_discover_obs(
            obs=obs,
            vlm_ms=vlm_ms,
            jpeg_bytes=jpeg_bytes,
            snapshot_gray=snapshot_gray,
            started_at=started_at,
            settle_origin=settle_origin,
            epoch=epoch,
            already_streamed_hint=False,
        )

    async def _run_discover_streaming_instant(
        self,
        *,
        jpeg_bytes: bytes,
        snapshot_gray: np.ndarray,
        vlm_jpegs: List[bytes],
        sys_p: str,
        user_q: str,
        started_at: float,
        settle_origin: float,
        epoch: int,
    ) -> None:
        from clients import parse_json_obj

        cancel_ev = asyncio.Event()
        llm_stats = LLMStreamStats()
        sentence_q: asyncio.Queue[Optional[Tuple[str, float]]] = asyncio.Queue()
        raw_parts: List[str] = []
        hint_consumed_len = 0
        emitted_clauses = 0
        decided_speak: Optional[bool] = None
        early_sig = ""

        def _norm_work(s: str) -> str:
            return re.sub(r"[\s，。！？,.!?；;：:（）()\"'“”‘’]+", "", (s or "").strip().lower())

        async def _producer() -> None:
            nonlocal hint_consumed_len, emitted_clauses, decided_speak, early_sig
            try:
                async for tok in self.vlm.stream_text(
                    preset_id=self.model_id,
                    system_prompt=sys_p,
                    user_text=user_q,
                    jpegs=vlm_jpegs,
                    max_tokens=560,
                    cancel_event=cancel_ev,
                    stats=llm_stats,
                ):
                    if cancel_ev.is_set() or self._closed or self.paused or epoch != self.session_epoch:
                        break
                    raw_parts.append(tok)
                    # Yield immediately if student resumed writing or speaking during VLM check!
                    if self.last_motion_at > started_at or self.vad_active or self._dialogue_lock.locked():
                        decided_speak = False
                        cancel_ev.set()
                        break

                    cur_raw = "".join(raw_parts)
                    if decided_speak is not False:
                        should_sp, hint_so_far, hint_closed = _extract_partial_json_hint(cur_raw)
                        if should_sp is False:
                            decided_speak = False
                        elif should_sp is True:
                            if decided_speak is None:
                                m_sig = re.search(r'"error_signature"\s*:\s*"([^"]*)"', cur_raw)
                                early_sig = (m_sig.group(1) if m_sig else "").strip()
                                m_sw = re.search(r'"student_work"\s*:\s*"([^"]*)"', cur_raw)
                                early_sw = (m_sw.group(1) if m_sw else "").strip()
                                same_work = bool(
                                    self.last_visual_spoken_work
                                    and early_sw
                                    and _norm_work(early_sw) == _norm_work(self.last_visual_spoken_work)
                                )
                                too_soon = (time.monotonic() - self.last_visual_spoken_at) < 3.5
                                sig_seen = bool(early_sig) and any(
                                    _is_similar_error_sig(early_sig, p) for p in self.spoken_error_sigs
                                )
                                if sig_seen and (same_work or too_soon):
                                    decided_speak = False
                                else:
                                    decided_speak = True

                            if decided_speak is True:
                                pending_sub = hint_so_far[hint_consumed_len:]
                                while pending_sub:
                                    ready, rest = _split_ready_clause(pending_sub, is_first=(emitted_clauses == 0))
                                    if not ready:
                                        break
                                    consumed_delta = len(pending_sub) - len(rest)
                                    hint_consumed_len += consumed_delta
                                    pending_sub = rest
                                    emitted_clauses += 1
                                    c_ms = (time.monotonic() - started_at) * 1000.0
                                    await sentence_q.put((ready, c_ms))
                                if hint_closed:
                                    tail_h = hint_so_far[hint_consumed_len:].strip()
                                    if tail_h:
                                        hint_consumed_len = len(hint_so_far)
                                        emitted_clauses += 1
                                        c_ms = (time.monotonic() - started_at) * 1000.0
                                        await sentence_q.put((tail_h, c_ms))
                                    # Close audio sentence queue NOW while VLM finishes trailing step_timeline!
                                    await sentence_q.put(None)
                                    decided_speak = False  # mark queue closed
            finally:
                await sentence_q.put(None)

        producer_task = asyncio.create_task(_producer())
        first_clause = await sentence_q.get()
        streamed_spoken = False

        if first_clause is not None and not cancel_ev.is_set() and not self.paused and epoch == self.session_epoch:
            streamed_spoken = True
            sig_label = early_sig or "步骤有误"
            self.last_spoken_sig = sig_label
            self.spoken_error_sigs.append(sig_label)
            if self.last_error_jpeg is None:
                self.last_error_jpeg = jpeg_bytes
            self.awaiting_edit_after_visual = True
            self.last_visual_spoken_at = time.monotonic()
            await self.send_json({
                "type": "event",
                "kind": "speak_visual",
                "title": f"发现错步「{sig_label}」→ 流式极速提醒（首句 {int(first_clause[1])}ms）",
                "detail": "先完成验算确认有错，首小句直出语音，同时后台同步更新步骤时间轴。",
            })
            settle_wait_ms = max(0.0, (started_at - settle_origin) * 1000.0) if settle_origin <= started_at else 0.0
            await self._play_clause_queue_pipelined(
                sentence_q=sentence_q,
                first_item=first_clause,
                cancel_ev=cancel_ev,
                producer_task=producer_task,
                epoch=epoch,
                source="visual_error",
                asr_ms=0.0,
                e2e_offset_ms=min(800.0, settle_wait_ms),
                ttft_ms_getter=lambda: llm_stats.ttft_ms,
                micro_prefix=f"错步定位：{sig_label}",
            )
        else:
            if not cancel_ev.is_set():
                await producer_task

        if self._closed or self.paused or epoch != self.session_epoch:
            return

        raw_full = "".join(raw_parts)
        vlm_ms = llm_stats.total_ms or ((time.monotonic() - started_at) * 1000.0)
        if cancel_ev.is_set() and (self.last_motion_at > started_at or self.vad_active or self._dialogue_lock.locked()):
            await self.send_json({
                "type": "event",
                "kind": "silent",
                "title": f"核验期间学生动笔或开口 → 先闭嘴让路（{int(vlm_ms)}ms）",
                "detail": "等你写完或说完再看。",
            })
            if not self._dialogue_lock.locked():
                await self._emit_state("IDLE", "安静观察中")
            if self.has_unseen_ink:
                self._schedule_visual_followup(0.40)
            return

        obs = parse_json_obj(raw_full)
        if obs.get("parse_error"):
            if not streamed_spoken and self._discover_retries < 1:
                self._discover_retries += 1
                self._schedule_visual_followup(0.5)
            else:
                self.has_unseen_ink = False
                self._discover_retries = 0
            if not streamed_spoken:
                await self._emit_state("IDLE", "安静观察中")
            return

        await self._finalize_discover_obs(
            obs=obs,
            vlm_ms=vlm_ms,
            jpeg_bytes=jpeg_bytes,
            snapshot_gray=snapshot_gray,
            started_at=started_at,
            settle_origin=settle_origin,
            epoch=epoch,
            already_streamed_hint=streamed_spoken,
        )

    async def _finalize_discover_obs(
        self,
        *,
        obs: Dict[str, Any],
        vlm_ms: float,
        jpeg_bytes: bytes,
        snapshot_gray: np.ndarray,
        started_at: float,
        settle_origin: float,
        epoch: int,
        already_streamed_hint: bool,
    ) -> None:
        if self._closed or self.paused or epoch != self.session_epoch:
            return
        if not already_streamed_hint and (self.last_motion_at > started_at or self.vad_active or self._dialogue_lock.locked()):
            await self.send_json({
                "type": "event",
                "kind": "silent",
                "title": f"核验期间学生动笔或开口 → 先闭嘴让路（{int(vlm_ms)}ms）",
                "detail": "等你写完或说完再看。",
            })
            if not self._dialogue_lock.locked():
                await self._emit_state("IDLE", "安静观察中")
            if self.has_unseen_ink:
                self._schedule_visual_followup(0.40)
            return

        # Commit frame consumption ONLY now that discovery succeeded cleanly!
        if self.last_motion_at <= started_at:
            self.has_unseen_ink = False
        self._discover_retries = 0
        self.last_watched_gray = snapshot_gray

        if obs.get("_fallback_model"):
            await self.send_json({
                "type": "event",
                "kind": "info",
                "title": f"外部模型临时繁忙 → 已自动无感切换至 {obs['_fallback_model']}",
                "detail": "保证辅导不断线。",
            })

        has_err = bool(obs.get("has_confirmed_error"))
        conf = _parse_confidence_pct(obs.get("confidence"))
        wstate = str(obs.get("writing_state") or "")
        sig = str(obs.get("error_signature") or "").strip()
        hint = str(obs.get("hint_text") or "").strip()
        ver = str(obs.get("verification") or "").strip()
        swork = str(obs.get("student_work") or "").strip()
        solved_obs = bool(obs.get("problem_solved"))
        crossed_obs = bool(obs.get("crossed_out_or_erased"))
        crossed_lines_obs = str(obs.get("crossed_out_lines") or "").strip()
        latest_valid_obs = obs.get("latest_step_valid") if isinstance(obs.get("latest_step_valid"), bool) else None
        if latest_valid_obs is True:
            has_err = False

        await self._maybe_handle_problem_update(obs)
        root_just_fixed, _has_timeline_err = self._reconcile_timeline(
            obs.get("step_timeline"),
            student_work=swork,
            writing_state=wstate,
            has_confirmed_error=has_err and conf >= 70 and not crossed_obs,
            error_signature=sig,
            verification=ver,
            problem_solved=solved_obs,
            crossed_out=crossed_obs,
            crossed_lines_raw=crossed_lines_obs,
            latest_step_valid=latest_valid_obs,
        )
        await self.emit_problem_state()

        if already_streamed_hint:
            if swork:
                self.last_visual_spoken_work = swork
            return

        if root_just_fixed:
            self.spoken_error_sigs.clear()
            self.last_visual_spoken_work = ""
            self.last_error_jpeg = None

        def _norm_work(s: str) -> str:
            return re.sub(r"[\s，。！？,.!?；;：:（）()\"'“”‘’]+", "", (s or "").strip().lower())

        same_work_as_last = bool(
            self.last_visual_spoken_work
            and swork
            and _norm_work(swork) == _norm_work(self.last_visual_spoken_work)
        )
        too_soon_repeat = (time.monotonic() - self.last_visual_spoken_at) < 3.5
        sig_seen = any(_is_similar_error_sig(sig, prev) for prev in self.spoken_error_sigs)
        step_ok = (wstate == "completed_step") or (has_err and conf >= 80 and wstate != "self_correcting")
        already_reminded = sig_seen and (same_work_as_last or too_soon_repeat)

        if (
            has_err
            and step_ok
            and not crossed_obs
            and conf >= 70
            and hint
            and not already_reminded
        ):
            if self.patience_s <= 0.1:
                self.last_spoken_sig = sig or "步骤有误"
                self.spoken_error_sigs.append(self.last_spoken_sig)
                if swork:
                    self.last_visual_spoken_work = swork
                if self.last_error_jpeg is None:
                    self.last_error_jpeg = jpeg_bytes
                self.awaiting_edit_after_visual = True
                self.last_visual_spoken_at = time.monotonic()
                await self.send_json({
                    "type": "event",
                    "kind": "speak_visual",
                    "title": f"发现错步「{self.last_spoken_sig}」→ 立刻提醒（{int(vlm_ms)}ms）",
                    "detail": ver,
                })
                await self._speak_text(
                    text=hint,
                    source="visual_error",
                    epoch=epoch,
                    vlm_ms=vlm_ms,
                    e2e_base_ms=max(vlm_ms, (time.monotonic() - settle_origin) * 1000.0),
                    micro_note=f"错步定位：{self.last_spoken_sig}",
                )
                return

            self.hyp_seq += 1
            hyp = PendingHypothesis(
                hyp_id=f"H{self.hyp_seq}",
                epoch=epoch,
                voice=self.voice,
                tutor_style=self.tutor_style,
                error_signature=sig or "步骤有误",
                student_work=swork,
                hint_text=hint,
                confidence=conf,
                discovered_at=time.monotonic(),
                pen_settled_at=settle_origin,
                before_jpeg=jpeg_bytes,
                bbox=self.last_roi_bbox,
            )

            async def _pre_synth(h: PendingHypothesis) -> None:
                pcm, stats = await self.tts.synthesize_all(h.hint_text, voice=h.voice, cancel_event=h.spec_cancel)
                if not h.spec_cancel.is_set() and h.epoch == self.session_epoch:
                    h.spec_pcm = pcm
                    h.spec_stats = stats

            hyp.spec_task = asyncio.create_task(_pre_synth(hyp))
            self.hyp = hyp
            await self.send_json({
                "type": "event",
                "kind": "hypothesis",
                "title": f"盯上疑似错步「{hyp.error_signature}」（把握 {conf}% · {int(vlm_ms)}ms）",
                "detail": f"验算：{ver}｜后台已开始预合语音，等待 {self.patience_s:.1f}s 看学生是否自改。",
            })
            self._schedule_visual_followup(min(0.5, self.patience_s + 0.08))
        else:
            solved = solved_obs and (not _has_timeline_err) and len(self.problem_state.steps) > 0
            if solved:
                just_finished_first_time = not self.praised_solved
                self.problem_completed = True
                self.praised_solved = True
                self._cancel_stuck_nudge()
                self.spoken_error_sigs.clear()
                self.last_visual_spoken_work = ""
                self.last_error_jpeg = None
                if just_finished_first_time and self.problem_state.had_any_error:
                    # Brief warm closure praise when student finishes solving a problem after fixing an error
                    await self.send_json({
                        "type": "event",
                        "kind": "corrected",
                        "title": f"🎉 整道题已改对并顺利解完！（{int(vlm_ms)}ms）",
                        "detail": ver or "最终结果完全正确。",
                    })
                    await self._speak_text(
                        text="漂亮，改过来之后最后一步也算对啦！",
                        source="problem_solved",
                        epoch=epoch,
                        vlm_ms=vlm_ms,
                        micro_note="整题圆满解完",
                    )
                    return
            elif (
                not has_err
                and wstate == "completed_step"
                and not crossed_obs
                and self.spoken_error_sigs
                and not any(k in ver for k in ("未改", "未修", "旧错", "依然错", "仍错"))
                and (root_just_fixed or any(k in ver for k in ("正确", "改对", "已修正", "没错", "无误")))
            ):
                self.spoken_error_sigs.clear()
                self.last_visual_spoken_work = ""
                self.last_error_jpeg = None

            if root_just_fixed:
                await self.send_json({
                    "type": "event",
                    "kind": "corrected",
                    "title": f"✅ 刚才的错步已改对 → 时间轴标绿勾（{int(vlm_ms)}ms）",
                    "detail": ver or "学生已成功修正前面出错的步骤，安静陪伴继续往下做。",
                })
            else:
                await self.send_json({
                    "type": "event",
                    "kind": "silent",
                    "title": f"初筛保持静默（{int(vlm_ms)}ms）",
                    "detail": f"状态={wstate or '正常'}｜{ver or '未发现确定错步，不打扰学生'}",
                })
            await self._emit_state("IDLE", "安静观察中")
            if (
                not solved
                and not self.problem_completed
                and self.stuck_nudge_count == 0
                and _canvas_has_student_ink(self.prev_gray)
            ):
                self._schedule_stuck_nudge("paused_midway", delay_s=self.stuck_nudge_s)

    async def _run_recheck(self, now_jpeg: bytes, snapshot_gray: np.ndarray, epoch: int) -> None:
        async with self._visual_lock:
            if self._closed or self.paused or epoch != self.session_epoch:
                return
            try:
                await self._run_recheck_inner(now_jpeg, snapshot_gray, epoch)
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                print(f"[SEIC _run_recheck error] {type(exc).__name__}: {exc}", flush=True)
                self._cancel_hyp()
                await self._emit_state("IDLE", "安静观察中")

    async def _run_recheck_inner(self, now_jpeg: bytes, snapshot_gray: np.ndarray, epoch: int) -> None:
        hyp = self.hyp
        if hyp is None or hyp.epoch != epoch:
            return
        # Anchor strictly to hyp.bbox FIRST so recheck zooms on the exact suspect spot!
        anchored_bbox = hyp.bbox or self.last_roi_bbox
        comp_now, roi_b64 = await asyncio.to_thread(
            make_roi_composite, now_jpeg, anchored_bbox, self.source_mode
        )
        if self._closed or self.paused or epoch != self.session_epoch or self.hyp is not hyp:
            return
        if roi_b64:
            self.last_roi_emit_at = time.monotonic()
        await self._emit_state("WATCHING", f"二次复查「{hyp.error_signature}」是否已自改", {"roi_preview_b64": roi_b64})

        sys_p = WATCH_RECHECK_DIRECT if self.tutor_style == "direct" else WATCH_RECHECK_SOCRATIC
        socratic_tail = (
            "（当前是启发引导模式：hint_text 严禁说出正确中间式、正确数值或最终答案，只温和点出问题并反问引导！）"
            if self.tutor_style != "direct"
            else ""
        )
        user_q = (
            f"当前题目：{self.effective_problem_text()}\n"
            "图 1 是几秒前的整页画面，图 2 是现在的最新整页画面（下方带原位置 2 倍放大特写）。"
            f"请完全从头独立验算图 2，判断图 2 是否仍存在未划掉、未改正的错步(persists)，还是已被黑笔/红笔划掉、擦除、下方重写改对或本就没错(corrected)，还是遮挡不确定(uncertain)，并更新有效步骤 step_timeline 输出单行 JSON。{socratic_tail}"
        )
        obs, vlm_ms, _ = await self.vlm.infer_json(
            preset_id=self.model_id,
            system_prompt=sys_p,
            user_text=user_q,
            jpegs=[hyp.before_jpeg, comp_now],
            max_tokens=520,
        )
        if self._closed or self.paused or epoch != self.session_epoch or self.hyp is not hyp:
            return

        # Do NOT destroy hypothesis on transient parse error — allow 1 bounded retry!
        if obs.get("parse_error"):
            if hyp.recheck_retries < 1:
                hyp.recheck_retries += 1
                self._schedule_visual_followup(0.5)
                return
            self._cancel_hyp()
            await self._emit_state("IDLE", "安静观察中")
            return

        self.last_watched_gray = snapshot_gray
        status = str(obs.get("persistence_status") or "uncertain").strip().lower()
        ver = str(obs.get("verification") or "").strip()
        recheck_work = str(obs.get("student_work") or "").strip()
        recheck_sig = str(obs.get("error_signature") or "").strip()
        is_corrected = (status == "corrected") or bool(obs.get("changed_or_erased"))

        # Verify same-error identity: if student fixed old error A and wrote distinct new error B, open fresh hypothesis B!
        same_error = (not recheck_sig) or _is_similar_error_sig(hyp.error_signature, recheck_sig) or (
            bool(hyp.student_work) and bool(recheck_work) and _norm_math_text(hyp.student_work) in _norm_math_text(recheck_work)
        )

        self._reconcile_timeline(
            obs.get("step_timeline"),
            student_work=recheck_work,
            writing_state="completed_step",
            has_confirmed_error=(status == "persists" and not is_corrected),
            error_signature=recheck_sig or hyp.error_signature,
            verification=ver,
            problem_solved=bool(obs.get("problem_solved")),
            crossed_out=False,
            recheck_corrected=is_corrected,
        )
        await self.emit_problem_state()

        if status == "persists" and not is_corrected:
            new_hint = str(obs.get("hint_text") or "").strip()
            if not same_error and new_hint:
                # Distinct new error -> discard stale pre-synth for old error A and open fresh hypothesis B!
                self._cancel_hyp()
                self.hyp_seq += 1
                hyp_b = PendingHypothesis(
                    hyp_id=f"H{self.hyp_seq}",
                    epoch=epoch,
                    voice=self.voice,
                    tutor_style=self.tutor_style,
                    error_signature=recheck_sig,
                    student_work=recheck_work,
                    hint_text=new_hint,
                    confidence=_parse_confidence_pct(obs.get("confidence")) or 85,
                    discovered_at=time.monotonic(),
                    pen_settled_at=time.monotonic(),
                    before_jpeg=now_jpeg,
                    bbox=self.last_roi_bbox,
                )

                async def _pre_b(h: PendingHypothesis) -> None:
                    pcm, stats = await self.tts.synthesize_all(h.hint_text, voice=h.voice, cancel_event=h.spec_cancel)
                    if not h.spec_cancel.is_set() and h.epoch == self.session_epoch:
                        h.spec_pcm = pcm
                        h.spec_stats = stats

                hyp_b.spec_task = asyncio.create_task(_pre_b(hyp_b))
                self.hyp = hyp_b
                self._schedule_visual_followup(min(0.5, self.patience_s + 0.1))
                return

            final_hint = new_hint or hyp.hint_text
            cached_pcm: Optional[bytes] = None
            cached_stats: Optional[TTSStreamStats] = None

            # Use pre-synthesized audio ONLY if voice, style, and epoch still match AND hint wasn't replaced by a different fix
            cache_valid = (
                hyp.epoch == epoch
                and hyp.voice == self.voice
                and hyp.tutor_style == self.tutor_style
                and same_error
            )
            if cache_valid and hyp.spec_task is not None:
                try:
                    await asyncio.wait_for(asyncio.shield(hyp.spec_task), timeout=1.2)
                except Exception:
                    pass
            if cache_valid and hyp.spec_pcm:
                final_hint = hyp.hint_text
                cached_pcm = hyp.spec_pcm
                cached_stats = hyp.spec_stats

            eff_sig = hyp.error_signature
            self.last_spoken_sig = eff_sig
            self.spoken_error_sigs.append(eff_sig)
            if recheck_work:
                self.last_visual_spoken_work = recheck_work
            if self.last_error_jpeg is None:
                self.last_error_jpeg = hyp.before_jpeg
            self.awaiting_edit_after_visual = True
            self.last_visual_spoken_at = time.monotonic()
            e2e_ms = (time.monotonic() - hyp.pen_settled_at) * 1000.0
            self.hyp = None
            await self.send_json({
                "type": "event",
                "kind": "speak_visual",
                "title": f"复查确认未改 → 主动提醒（复查 {int(vlm_ms)}ms{' · 命中预合成 0ms出声!' if cached_pcm else ''}）",
                "detail": ver,
            })
            await self._speak_text(
                text=final_hint,
                source="visual_error",
                epoch=epoch,
                vlm_ms=vlm_ms,
                e2e_base_ms=e2e_ms,
                micro_note=f"错步定位：{eff_sig}",
                cached_pcm=cached_pcm,
                cached_stats=cached_stats,
            )
        elif is_corrected:
            self._cancel_hyp()
            self.spoken_error_sigs.clear()
            self.last_visual_spoken_work = ""
            self.last_error_jpeg = None
            await self.send_json({
                "type": "event",
                "kind": "corrected",
                "title": f"学生已自己改对 → 悄悄作废预合语音、保持沉默（{int(vlm_ms)}ms）",
                "detail": ver or "确认已修正，不打扰学生。",
            })
            await self._emit_state("IDLE", "学生已自纠 · 继续安静观察")
        else:
            self._cancel_hyp()
            await self.send_json({
                "type": "event",
                "kind": "silent",
                "title": f"复查画面不确定 → 宁可不打扰（{int(vlm_ms)}ms）",
                "detail": ver or "遮挡或正在修改，先保持沉默。",
            })
            await self._emit_state("IDLE", "安静观察中")

    async def on_audio_pcm16(self, pcm_bytes: bytes) -> None:
        if self._closed or self.paused or not pcm_bytes:
            return
        n = len(pcm_bytes) - (len(pcm_bytes) % 2)
        if n <= 0:
            return
        chunk = pcm_bytes[:n]
        now = time.monotonic()

        samples = np.frombuffer(chunk, dtype="<i2").astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(samples * samples))) if len(samples) else 0.0
        chunk_ms = (len(samples) / 16000.0) * 1000.0

        speaker_playing = self.is_speaking or (now < self.playback_finish_est_at)
        if (
            not speaker_playing
            and not self.vad_active
            and self.playback_finish_est_at > 0.0
            and (now - self.playback_finish_est_at) < 0.25
            and rms < 0.052
        ):
            self.vad_preroll.append(chunk)
            return

        if speaker_playing:
            barge_thr = max(0.066, self.vad_rms_thr * 1.9)
            if rms >= barge_thr and (now - self.speak_started_at) >= 0.42:
                self._barge_in_hits += 1
                if self._barge_in_hits >= 5:
                    self._barge_in_hits = 0
                    self.playback_finish_est_at = 0.0
                    await self.interrupt_playback("听到学生近场开口打断，立刻收声倾听")
                    # Fall through to normal VAD onset WITHOUT having pushed `chunk` to preroll (zero duplicate audio!)
                else:
                    self.vad_preroll.append(chunk)
                    return
            else:
                self._barge_in_hits = 0
                self.vad_preroll.append(chunk)
                return

        if rms >= self.vad_rms_thr:
            self._cancel_stuck_nudge()
            if not self.vad_active:
                self.vad_active = True
                self.vad_buf.clear()
                preroll_bytes = 0
                for prev_chunk in self.vad_preroll:
                    self.vad_buf.extend(prev_chunk)
                    preroll_bytes += len(prev_chunk)
                self.vad_preroll.clear()
                # Credit only real above-threshold onset frames (e.g. barge-in hits), not silent pre-roll
                self.vad_speech_ms = min(160.0, (preroll_bytes / 32000.0) * 1000.0 * 0.4)
                self.vad_silence_ms = 0.0
                await self._emit_state("LISTENING", "听到人声，正在收音…", {"rms": round(rms, 4)})
            self.vad_buf.extend(chunk)
            self.vad_speech_ms += chunk_ms
            self.vad_silence_ms = 0.0
            self._schedule_vad_flush(0.56)
        elif self.vad_active:
            self.vad_buf.extend(chunk)
            self.vad_silence_ms += chunk_ms
            if self.vad_silence_ms >= self.vad_silence_end_ms or len(self.vad_buf) >= 16000 * 2 * 18:
                self._cancel_vad_flush()
                seg = bytes(self.vad_buf)
                sp_ms = self.vad_speech_ms
                self.vad_active = False
                self.vad_buf.clear()
                self.vad_speech_ms = 0.0
                self.vad_silence_ms = 0.0
                if sp_ms >= self.vad_min_speech_ms:
                    self._ensure_speech_worker()
                    self._speech_q.put_nowait((self.session_epoch, "", seg, False))
                else:
                    await self._emit_state("IDLE", "过滤短暂环境杂音")
            else:
                self._schedule_vad_flush(0.54)
        else:
            self.vad_preroll.append(chunk)

    async def _handle_speech_segment(self, pcm_bytes: bytes, *, epoch: Optional[int] = None) -> None:
        ep = self.session_epoch if epoch is None else epoch
        if self._closed or self.paused or ep != self.session_epoch:
            return
        try:
            if not self.is_speaking:
                await self._emit_state("THINKING", "GPU 语音识别中…")
            asr_txt, asr_ms = await self.asr.transcribe_pcm16(pcm_bytes)
            if self._closed or self.paused or ep != self.session_epoch:
                return
            clean_asr = (asr_txt or "").strip()
            if not clean_asr:
                if not self.is_speaking:
                    await self._emit_state("IDLE", "未识别到有效语音")
                return
            if _is_silent_backchannel_or_noise(clean_asr):
                await self.send_json({
                    "type": "event",
                    "kind": "silent",
                    "title": f"简短附和/环境音 → 保持沉默（听 {int(asr_ms)}ms）",
                    "detail": f"听到：「{clean_asr}」｜不打扰、不打断。",
                })
                if not self.is_speaking:
                    await self._emit_state("IDLE", "安静观察中")
                return
            ok_gate, gate_ms = await self._passes_addressee_gate(clean_asr, asr_ms=asr_ms)
            if not ok_gate or self._closed or self.paused or ep != self.session_epoch:
                return
        except Exception as exc:
            print(f"[SEIC ASR/Gate error] {type(exc).__name__}: {exc}", flush=True)
            if not self.is_speaking:
                await self._emit_state("IDLE", "安静观察中")
            return

        async with self._dialogue_lock:
            if self._closed or self.paused or ep != self.session_epoch:
                return
            try:
                await self._process_user_transcript(
                    clean_asr, asr_ms=asr_ms, gate_ms=gate_ms, is_simulated=False, epoch=ep
                )
            except Exception as exc:
                print(f"[SEIC _handle_speech_segment error] {type(exc).__name__}: {exc}", flush=True)
                await self._emit_state("IDLE", "安静观察中")

    async def _passes_addressee_gate(self, text: str, *, asr_ms: float = 0.0) -> Tuple[bool, float]:
        last_tutor = ""
        for h in reversed(self.history):
            if h.get("role") == "tutor":
                last_tutor = str(h.get("text") or "")
                break
        since_s = (time.monotonic() - self.last_spoken_at) if self.last_spoken_at > 0 else 999.0
        label, gate_ms = await self.vlm.classify_addressee(
            utterance=text,
            problem_text=self.effective_problem_text(),
            last_tutor_text=last_tutor,
            since_tutor_s=since_s,
        )
        if label == "TO_OTHER":
            await self.send_json({
                "type": "event",
                "kind": "silent",
                "title": f"👥 识别为「跟旁人说话」→ 保持沉默（听 {int(asr_ms)}ms + 判 {int(gate_ms)}ms）",
                "detail": f"听到：「{text}」｜未面向 AI 老师，不接茬、不打断。",
            })
            if not self.is_speaking and not self.vad_active:
                await self._emit_state("IDLE", "安静观察中")
            return False, gate_ms
        if label == "SELF_TALK":
            await self.send_json({
                "type": "event",
                "kind": "silent",
                "title": f"🤫 识别为「自言自语」→ 保持沉默（听 {int(asr_ms)}ms + 判 {int(gate_ms)}ms）",
                "detail": f"听到：「{text}」｜学生自主思考，安静陪伴不插嘴。",
            })
            if not self.is_speaking and not self.vad_active:
                await self._emit_state("IDLE", "安静观察中")
            return False, gate_ms
        if label != "TO_TUTOR":
            # Fail-closed on UNKNOWN / timeout!
            await self.send_json({
                "type": "event",
                "kind": "silent",
                "title": f"说话对象分类器暂不可用 → 安全保持静默（{int(gate_ms)}ms）",
                "detail": f"听到：「{text}」｜拿不准时绝不盲目插嘴。",
            })
            if not self.is_speaking and not self.vad_active:
                await self._emit_state("IDLE", "安静观察中")
            return False, gate_ms
        return True, gate_ms

    async def handle_user_transcript(
        self, text: str, *, asr_ms: float = 0.0, is_simulated: bool = False, epoch: Optional[int] = None
    ) -> None:
        ep = self.session_epoch if epoch is None else epoch
        clean_in = (text or "").strip()
        if not clean_in or self._closed or self.paused or ep != self.session_epoch:
            return
        if _is_silent_backchannel_or_noise(clean_in):
            await self.send_json({
                "type": "event",
                "kind": "silent",
                "title": "简短附和/环境音 → 保持沉默",
                "detail": f"听到：「{clean_in}」｜不打扰、不打断。",
            })
            return
        ok_gate, gate_ms = await self._passes_addressee_gate(clean_in, asr_ms=asr_ms)
        if not ok_gate or self._closed or self.paused or ep != self.session_epoch:
            return
        async with self._dialogue_lock:
            if not self._closed and not self.paused and ep == self.session_epoch:
                await self._process_user_transcript(
                    clean_in, asr_ms=asr_ms, gate_ms=gate_ms, is_simulated=is_simulated, epoch=ep
                )

    async def _process_user_transcript(
        self, text: str, *, asr_ms: float = 0.0, gate_ms: float = 0.0, is_simulated: bool = False, epoch: int
    ) -> None:
        clean_in = (text or "").strip()
        if not clean_in or self._closed or self.paused or epoch != self.session_epoch:
            return
        self._cancel_stuck_nudge()
        self.stuck_nudge_count = 0

        if not self.is_speaking:
            await self._emit_state("THINKING", "流式思考并准备开口…")

        hist_lines = [
            f"{'学生' if h['role'] == 'student' else '老师'}：{h['text']}"
            for h in self.history[-6:]
        ]
        hist_str = ("\n近期对话：\n" + "\n".join(hist_lines)) if hist_lines else ""

        include_image = False
        imgs: List[bytes] = []
        if self.latest_jpeg is not None:
            if self.source_mode == "camera" or _canvas_has_student_ink(self.prev_gray):
                include_image = True
                imgs = [await asyncio.to_thread(_shrink_jpeg_fast, self.latest_jpeg, 640, 74)]

        board_note = "（已附上学生当前最新作业画面）" if include_image else "（学生草稿纸目前还是空白，尚未落笔）"
        socratic_tail = (
            "（记住：旁人闲聊/无关日常/自言自语一律只输出 [SILENCE]，绝不接茬或劝学；若确实在问这道题，则只启发反问，严禁剧透中间数值或最终答案！）"
            if self.tutor_style != "direct"
            else "（记住：旁人闲聊/无关日常/自言自语一律只输出 [SILENCE]，绝不接茬或劝学。）"
        )
        ledger_str = self._format_problem_ledger()
        user_q = (
            f"当前题目：{self.effective_problem_text()}{ledger_str}{hist_str}\n"
            f"画面状态：{board_note}\n"
            f"刚刚听到学生说：「{clean_in}」\n"
            f"若属于无关闲聊或自言自语，只输出 [SILENCE]；否则结合当前做题时间轴与画面，直接输出 1-2 句温和自然的中文口语回复（严禁复述判断过程）。{socratic_tail}"
        )
        sys_p = DIALOGUE_STREAM_DIRECT if self.tutor_style == "direct" else DIALOGUE_STREAM_SOCRATIC

        await self._speak_streaming_dialogue(
            clean_in=clean_in,
            sys_p=sys_p,
            user_q=user_q,
            imgs=imgs,
            asr_ms=asr_ms,
            gate_ms=gate_ms,
            is_simulated=is_simulated,
            epoch=epoch,
        )

    async def _speak_streaming_dialogue(
        self,
        *,
        clean_in: str,
        sys_p: str,
        user_q: str,
        imgs: List[bytes],
        asr_ms: float,
        gate_ms: float,
        is_simulated: bool,
        epoch: int,
    ) -> None:
        t_llm0 = time.monotonic()
        cancel_ev = asyncio.Event()
        llm_stats = LLMStreamStats()
        sentence_q: asyncio.Queue[Optional[Tuple[str, float]]] = asyncio.Queue()
        decided_silent = False

        async def _producer() -> None:
            nonlocal decided_silent
            prefix_buf = ""
            prefix_decided = False
            clause_buf = ""
            emitted_clauses = 0

            try:
                async for tok in self.vlm.stream_text(
                    preset_id=self.model_id,
                    system_prompt=sys_p,
                    user_text=user_q,
                    jpegs=imgs,
                    max_tokens=420,
                    cancel_event=cancel_ev,
                    stats=llm_stats,
                ):
                    if cancel_ev.is_set() or self._closed or self.paused or epoch != self.session_epoch:
                        break
                    if not prefix_decided:
                        prefix_buf += tok
                        stripped = prefix_buf.lstrip()
                        if not stripped:
                            continue
                        if "[SILENCE]" in stripped.upper():
                            decided_silent = True
                            break
                        up = stripped.upper()
                        if not "[SILENCE]".startswith(up[:9]):
                            prefix_decided = True
                            clause_buf = stripped
                        elif len(stripped) >= 10:
                            prefix_decided = True
                            clause_buf = stripped
                        else:
                            continue
                    else:
                        clause_buf += tok

                    while prefix_decided:
                        ready, rest = _split_ready_clause(clause_buf, is_first=(emitted_clauses == 0))
                        if not ready:
                            break
                        clause_buf = rest
                        emitted_clauses += 1
                        clause_ms = (time.monotonic() - t_llm0) * 1000.0
                        await sentence_q.put((ready, clause_ms))

                if not decided_silent and not cancel_ev.is_set() and not self._closed and not self.paused:
                    tail = _strip_xml_tags(clause_buf if prefix_decided else prefix_buf).strip()
                    if tail and "[SILENCE]" not in tail.upper():
                        clause_ms = (time.monotonic() - t_llm0) * 1000.0
                        await sentence_q.put((tail, clause_ms))
                    elif emitted_clauses == 0:
                        decided_silent = True
            finally:
                await sentence_q.put(None)

        producer_task = asyncio.create_task(_producer())
        first_item = await sentence_q.get()

        if first_item is None or cancel_ev.is_set() or self._closed or self.paused or epoch != self.session_epoch:
            if not producer_task.done():
                producer_task.cancel()
            try:
                await asyncio.wait_for(producer_task, timeout=0.4)
            except Exception:
                pass
            vlm_ms = llm_stats.total_ms or ((time.monotonic() - t_llm0) * 1000.0)
            if llm_stats.error and not self.paused and epoch == self.session_epoch:
                await self.send_json({
                    "type": "event",
                    "kind": "retract",
                    "title": f"对话模型请求异常（{int(vlm_ms)}ms）",
                    "detail": llm_stats.error,
                })
            elif not cancel_ev.is_set() and not self.paused and epoch == self.session_epoch:
                await self.send_json({
                    "type": "event",
                    "kind": "silent",
                    "title": f"判定为「闲聊/自言自语/无需打扰」→ 保持沉默（听 {int(asr_ms)}ms + 判 {int(gate_ms + vlm_ms)}ms）",
                    "detail": f"听到：「{clean_in}」｜系统选择安静不接茬。",
                })
            if not self.vad_active and not self.is_speaking and not self.paused:
                await self._emit_state("IDLE", "安静观察中")
            return

        if llm_stats.fallback_from:
            await self.send_json({
                "type": "event",
                "kind": "info",
                "title": f"外部模型临时繁忙 → 已自动切换至 {llm_stats.used_model_id}",
                "detail": "无缝保持实时语音回答。",
            })

        self._cancel_hyp()
        await self.send_json({
            "type": "student.transcript",
            "text": clean_in,
            "asr_ms": round(asr_ms, 1),
            "gpu_asr_ms": round(self.asr.last_gpu_decode_ms, 1) if not is_simulated else 0.0,
            "gate_ms": round(gate_ms, 1),
            "simulated": is_simulated,
        })
        self.history.append({"role": "student", "text": clean_in})
        if len(self.history) > 10:
            self.history = self.history[-10:]

        await self._play_clause_queue_pipelined(
            sentence_q=sentence_q,
            first_item=first_item,
            cancel_ev=cancel_ev,
            producer_task=producer_task,
            epoch=epoch,
            source="dialogue:streaming",
            asr_ms=asr_ms,
            e2e_offset_ms=gate_ms,
            ttft_ms_getter=lambda: llm_stats.ttft_ms,
            micro_prefix="流式首句直出",
        )

    def close(self) -> None:
        self._closed = True
        self.session_epoch += 1
        self._abort_all_inflight_tasks()
        if self._speech_worker_task and not self._speech_worker_task.done():
            self._speech_q.put_nowait(None)
            self._speech_worker_task.cancel()
        if self.active_cancel:
            self.active_cancel.set()
        if self.active_producer_task and not self.active_producer_task.done():
            self.active_producer_task.cancel()
