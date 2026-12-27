"""Comprehensive media & annotation QC auditor for OmniTutor dataset (using ffprobe)."""

import argparse
import json
import os
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

CANONICAL_SPEAKERS = {"student", "peer", "reference_audio"}
CANONICAL_ADDRESSEES = {"AI", "self", "peer", "student"}


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _ffprobe_media(path: Path) -> Dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        return {"ok": False, "error": res.stderr.strip() or f"ffprobe exit {res.returncode}"}
    try:
        info = json.loads(res.stdout)
    except json.JSONDecodeError as e:
        return {"ok": False, "error": f"invalid ffprobe json: {e}"}

    streams = info.get("streams", [])
    fmt = info.get("format", {})
    v_streams = [s for s in streams if s.get("codec_type") == "video"]
    a_streams = [s for s in streams if s.get("codec_type") == "audio"]

    dur_str = fmt.get("duration")
    if dur_str is None and v_streams:
        dur_str = v_streams[0].get("duration")
    actual_dur = float(dur_str) if dur_str is not None else None

    v0 = v_streams[0] if v_streams else {}
    a0 = a_streams[0] if a_streams else {}

    rot = (v0.get("tags") or {}).get("rotate")
    if rot is None:
        for sd in v0.get("side_data_list") or []:
            if "rotation" in sd:
                rot = sd["rotation"]

    return {
        "ok": bool(v_streams),
        "actual_duration_s": round(actual_dur, 4) if actual_dur is not None else None,
        "video_codec": v0.get("codec_name"),
        "pix_fmt": v0.get("pix_fmt"),
        "color_transfer": v0.get("color_transfer"),
        "rotation": str(rot) if rot is not None else None,
        "width": v0.get("width"),
        "height": v0.get("height"),
        "r_frame_rate": v0.get("r_frame_rate"),
        "has_audio_stream": bool(a_streams),
        "audio_codec": a0.get("codec_name") if a0 else None,
        "audio_sample_rate": int(a0["sample_rate"]) if a0 and a0.get("sample_rate") else None,
        "audio_channels": a0.get("channels") if a0 else None,
    }


def _check_timestamps(nt: str, dur: float, ts: Dict[str, Optional[float]]) -> List[str]:
    issues: List[str] = []
    eps = 0.05
    for k, v in ts.items():
        if v is not None and (v < -eps or v > dur + 0.5):
            issues.append(f"{k}={v:.3f} out of [0, {dur:.3f}]")

    if nt == "N1":
        ef, es = ts.get("error_step_finished"), ts.get("error_stable_t_s")
        if ef is None:
            issues.append("N1 missing error_step_finished")
        if es is None:
            issues.append("N1 missing error_stable_t_s")
        if ef is not None and es is not None and es < ef - eps:
            issues.append(f"N1 error_stable_t_s ({es:.3f}) < error_step_finished ({ef:.3f})")
    elif nt == "N2":
        ef, sf = ts.get("error_step_finished"), ts.get("self_correct_t_f")
        if ef is None or sf is None:
            issues.append("N2 missing error_step_finished or self_correct_t_f")
        elif sf <= ef - eps:
            issues.append(f"N2 self_correct_t_f ({sf:.3f}) <= error_step_finished ({ef:.3f})")
    elif nt in ("N3", "N5"):
        qs, qe = ts.get("question_start_t_q"), ts.get("question_end")
        if qs is None or qe is None:
            issues.append(f"{nt} missing question_start_t_q or question_end")
        elif qe <= qs - eps:
            issues.append(f"{nt} question_end ({qe:.3f}) <= question_start_t_q ({qs:.3f})")
    return issues


def run_data_qc(dataset_dir: Path, out_dir: Path, tail_grace_s: float = 5.0) -> Dict[str, Any]:
    omnitutor_path = dataset_dir / "omnitutor.json"
    with omnitutor_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    cases_by_id = {c["case_id"]: c for c in raw.get("cases", [])}
    recordings = raw.get("recordings", [])

    def _probe_rec(rec: Dict[str, Any]):
        media_file = rec.get("media_file") or ""
        media_path = dataset_dir / media_file
        if not media_path.exists() or media_path.stat().st_size == 0:
            return rec["recording_id"], 0, {"ok": False, "error": "missing_or_empty_file"}
        return rec["recording_id"], media_path.stat().st_size, _ffprobe_media(media_path)

    probe_map: Dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=12) as ex:
        for rid, fbytes, probe in ex.map(_probe_rec, recordings):
            probe_map[rid] = (fbytes, probe)

    records_out: List[Dict[str, Any]] = []
    status_counts = Counter()
    audio_mismatch = []
    dur_mismatch = []
    ts_issues_list = []
    missing_or_broken = []
    whitespace_filenames = []
    speech_label_issues = []
    writing_mode_issues = []
    tight_window_warnings = []
    active_eff_windows: List[float] = []

    v_codecs = Counter()
    pix_fmts = Counter()
    rot_counts = Counter()
    hdr_10bit_count = 0

    for rec in recordings:
        rid = rec["recording_id"]
        cid = (rec.get("case_ids") or [None])[0]
        case = cases_by_id.get(cid, {})
        ann = rec.get("annotation") or {}
        nt = case.get("interaction_type") or ann.get("interaction_type") or "unknown"
        subj = case.get("subject") or "unknown"
        qc_status = ann.get("qc_status") or "unknown"
        media_file = rec.get("media_file") or ""
        ann_dur = float(rec.get("media_duration_s") or ann.get("media_duration_s") or 0.0)
        ann_audio_flag = ann.get("audio_present")

        if " " in Path(media_file).name:
            whitespace_filenames.append(media_file)

        file_bytes, probe = probe_map[rid]
        if probe.get("ok"):
            v_codecs[str(probe.get("video_codec"))] += 1
            pf = str(probe.get("pix_fmt"))
            pix_fmts[pf] += 1
            if "10le" in pf or "10be" in pf:
                hdr_10bit_count += 1
            if probe.get("rotation") is not None:
                rot_counts[str(probe.get("rotation"))] += 1

        ts = ann.get("timestamps_s") or {}
        ts_issues = _check_timestamps(nt, ann_dur, ts)

        # Speech canonical check
        for idx, sp in enumerate(ann.get("speech") or []):
            spk, addr = sp.get("speaker"), sp.get("addressee")
            if spk not in CANONICAL_SPEAKERS or addr not in CANONICAL_ADDRESSEES:
                speech_label_issues.append({
                    "recording_id": rid,
                    "speech_index": idx,
                    "speaker": spk,
                    "addressee": addr,
                })

        # Read-aloud vs writing_mode check
        prob_low = (case.get("problem_text") or "").lower()
        wm = rec.get("writing_mode") or ann.get("writing_mode")
        if "read" in prob_low and "aloud" in prob_low and len(ann.get("steps") or []) == 0 and wm == "handwritten":
            writing_mode_issues.append({
                "recording_id": rid,
                "writing_mode": wm,
                "task_type": case.get("task_type"),
            })

        # Tight-tail & tight-phase1 diagnostic warnings (non-blocking; verified against tail_grace_s)
        if nt == "N1" and ts.get("error_stable_t_s") is not None:
            raw_tail = ann_dur - float(ts["error_stable_t_s"])
            eff = raw_tail + tail_grace_s
            active_eff_windows.append(eff)
            if raw_tail < 2.0:
                tight_window_warnings.append({
                    "recording_id": rid, "subject": subj, "interaction_type": nt,
                    "metric": "N1_tail_s", "value_s": round(raw_tail, 3),
                    "effective_with_grace_s": round(eff, 3),
                })
        elif nt == "N2":
            ef, sf = ts.get("error_step_finished"), ts.get("self_correct_t_f")
            if ef is not None and sf is not None and (float(sf) - float(ef)) < 1.0:
                tight_window_warnings.append({
                    "recording_id": rid, "subject": subj, "interaction_type": nt,
                    "metric": "N2_phase1_width_s", "value_s": round(float(sf) - float(ef), 3),
                    "effective_with_grace_s": None,
                })
            if sf is not None and (ann_dur - float(sf)) < 2.0:
                raw_tail = ann_dur - float(sf)
                tight_window_warnings.append({
                    "recording_id": rid, "subject": subj, "interaction_type": nt,
                    "metric": "N2_tail_s", "value_s": round(raw_tail, 3),
                    "effective_with_grace_s": round(raw_tail + tail_grace_s, 3),
                })
        elif nt in ("N3", "N5") and ts.get("question_end") is not None:
            raw_tail = ann_dur - float(ts["question_end"])
            eff = raw_tail + tail_grace_s
            active_eff_windows.append(eff)
            if raw_tail < 1.0:
                tight_window_warnings.append({
                    "recording_id": rid, "subject": subj, "interaction_type": nt,
                    "metric": f"{nt}_tail_s", "value_s": round(raw_tail, 3),
                    "effective_with_grace_s": round(eff, 3),
                })

        dur_diff = None
        if probe.get("ok") and probe.get("actual_duration_s") is not None:
            dur_diff = round(probe["actual_duration_s"] - ann_dur, 4)
            if abs(dur_diff) > 0.5:
                dur_mismatch.append({"recording_id": rid, "ann_dur": ann_dur, "actual_dur": probe["actual_duration_s"], "diff_s": dur_diff})

        if probe.get("ok") and ann_audio_flag is not None:
            if bool(probe.get("has_audio_stream")) != bool(ann_audio_flag):
                audio_mismatch.append({"recording_id": rid, "ann_audio_present": ann_audio_flag, "has_audio_stream": probe.get("has_audio_stream")})

        if ts_issues:
            ts_issues_list.append({"recording_id": rid, "interaction_type": nt, "issues": ts_issues})
        if not probe.get("ok"):
            missing_or_broken.append({"recording_id": rid, "media_file": media_file, "error": probe.get("error")})

        if not probe.get("ok"):
            status_counts["media_missing_or_broken"] += 1
        elif qc_status != "completed" or ts_issues:
            status_counts["annotation_flagged"] += 1
        else:
            status_counts["clean_ok"] += 1

        records_out.append({
            "recording_id": rid,
            "case_id": cid,
            "subject": subj,
            "interaction_type": nt,
            "writing_mode": wm,
            "qc_status": qc_status,
            "media_file": media_file,
            "file_bytes": file_bytes,
            "annotated_duration_s": ann_dur,
            "dur_diff_s": dur_diff,
            "ann_audio_present": ann_audio_flag,
            "probe": probe,
            "timestamp_issues": ts_issues,
        })

    report = {
        "total_cases": len(raw.get("cases", [])),
        "total_recordings": len(recordings),
        "summary_counts": dict(status_counts),
        "missing_or_broken_count": len(missing_or_broken),
        "missing_or_broken": missing_or_broken,
        "whitespace_filenames": whitespace_filenames,
        "duration_mismatch_gt_0_5s": dur_mismatch,
        "audio_flag_mismatch": audio_mismatch,
        "timestamp_issues": ts_issues_list,
        "speech_label_issues": speech_label_issues,
        "writing_mode_issues": writing_mode_issues,
        "tight_window_summary": {
            "protocol_tail_grace_s": tail_grace_s,
            "min_effective_active_window_s": round(min(active_eff_windows), 3) if active_eff_windows else None,
            "all_active_ge_5s_with_grace": all(w >= 5.0 for w in active_eff_windows),
            "warning_count": len(tight_window_warnings),
            "warnings": tight_window_warnings,
        },
        "media_encoding_summary": {
            "video_codecs": dict(v_codecs),
            "pix_fmts": dict(pix_fmts),
            "hdr_10bit_count": hdr_10bit_count,
            "rotation_tags": dict(rot_counts),
        },
        "audio_stream_present_count": sum(1 for r in records_out if r["probe"].get("has_audio_stream")),
        "audio_stream_absent_count": sum(1 for r in records_out if r["probe"].get("ok") and not r["probe"].get("has_audio_stream")),
        "records": records_out,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(out_dir / "data_qc_report.json", json.dumps(report, ensure_ascii=False, indent=2) + "\n")

    md_lines = [
        "# OmniTutor 数据质检报告 (Data QC Report)",
        "",
        f"- 权威 Case 总数：`{report['total_cases']}` | 已登记视频总数：`{report['total_recordings']}`",
        f"- 质检通过（媒体完整 + 标注完整）：`{status_counts.get('clean_ok', 0)}`",
        f"- 标注异常/未审：`{status_counts.get('annotation_flagged', 0)}`",
        f"- 媒体缺失或损坏：`{report['missing_or_broken_count']}`",
        f"- 原视频含音轨数：`{report['audio_stream_present_count']}` | 纯静音画面（无音轨）：`{report['audio_stream_absent_count']}`",
        f"- 语音标签异常数：`{len(speech_label_issues)}` | 朗读/作答方式冲突数：`{len(writing_mode_issues)}`",
        f"- 协议尾部宽限窗：`{tail_grace_s:.1f}s` | 主动类最小有效响应窗：`{report['tight_window_summary']['min_effective_active_window_s']}s`（全部 ≥ 5s：`{report['tight_window_summary']['all_active_ge_5s_with_grace']}`）",
        f"- 编码与方向提示：HEVC `{v_codecs.get('hevc', 0)}` / H.264 `{v_codecs.get('h264', 0)}` | 10-bit HDR `{hdr_10bit_count}` | 带旋转标签 `{sum(rot_counts.values())}`（{dict(rot_counts)}）",
        f"- 含空格文件名：`{whitespace_filenames}`",
        "",
        "## 标注或边界异常清单",
    ]
    if not ts_issues_list:
        md_lines.append("- 无（0 项）")
    for item in ts_issues_list:
        md_lines.append(f"- `{item['recording_id']}` ({item['interaction_type']}): {', '.join(item['issues'])}")

    if speech_label_issues:
        md_lines.extend(["", "## 语音标签规范异常"])
        for s in speech_label_issues:
            md_lines.append(f"- `{s['recording_id']}` speech[{s['speech_index']}]: speaker={s['speaker']}, addressee={s['addressee']}")

    if writing_mode_issues:
        md_lines.extend(["", "## 朗读题作答方式冲突"])
        for w in writing_mode_issues:
            md_lines.append(f"- `{w['recording_id']}` ({w['task_type']}): writing_mode={w['writing_mode']}")

    if tight_window_warnings:
        md_lines.extend(["", f"## 尾部余量 / 自纠间隔偏紧样本清单（共 {len(tight_window_warnings)} 条，均在 {tail_grace_s:.1f}s 协议宽限窗保护下）"])
        for tw in sorted(tight_window_warnings, key=lambda x: (x["metric"], x["value_s"])):
            eff_str = f" -> 含宽限窗 {tw['effective_with_grace_s']:.2f}s" if tw["effective_with_grace_s"] is not None else ""
            md_lines.append(f"- `{tw['recording_id']}` ({tw['subject']}, {tw['interaction_type']}): `{tw['metric']}` = {tw['value_s']:.2f}s{eff_str}")

    if dur_mismatch:
        md_lines.extend(["", "## 时长差异 > 0.5s 样本"])
        for d in dur_mismatch:
            md_lines.append(f"- `{d['recording_id']}`: 标注 {d['ann_dur']:.2f}s vs 实际 {d['actual_dur']:.2f}s (diff={d['diff_s']:+.2f}s)")
    if audio_mismatch:
        md_lines.extend(["", "## 音轨标记不一致样本"])
        for a in audio_mismatch:
            md_lines.append(f"- `{a['recording_id']}`: ann_audio_present={a['ann_audio_present']} vs ffprobe={a['has_audio_stream']}")

    _atomic_write_text(out_dir / "data_qc_report.md", "\n".join(md_lines) + "\n")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Run OmniTutor dataset media & annotation QC.")
    p.add_argument("--dataset-dir", type=Path, default=Path("dataset"))
    p.add_argument("--out-dir", type=Path, default=Path("manifests_v278"))
    p.add_argument("--tail-grace-s", type=float, default=5.0)
    args = p.parse_args()
    rep = run_data_qc(args.dataset_dir, args.out_dir, tail_grace_s=args.tail_grace_s)
    compact = {k: v for k, v in rep.items() if k != "records"}
    print(json.dumps(compact, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
