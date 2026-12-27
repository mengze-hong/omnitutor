import os
#!/usr/bin/env python3
from __future__ import annotations
import json, math, os, shutil, subprocess, sys, time
from collections import Counter
from pathlib import Path
import numpy as np

NAS_ROOT = Path(os.environ.get("OMNITUTOR_ROOT", "."))
V352 = NAS_ROOT / "runs_v352"
AROOT = V352 / "_audit_root_v352"
OUT_DIR = V352 / "canonical_v352"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(NAS_ROOT / "eval_v8"))
sys.path.insert(0, str(NAS_ROOT / "eval_v8/eval"))

import eval.run_v6_complete_audit as v6
import eval.run_v7_complete_audit as v7
import eval.compute_continuous_harness_crc_and_prop1 as crc_mod
from eval.instruction_following_metrics import evaluate_style_run
from eval.timing_scorer import score_timing
from eval.schema import EvalConfig, GoldSpec, ModelRunRecord

# 1. Build clean symlink root _audit_root_v352
if AROOT.exists():
    shutil.rmtree(AROOT)
(AROOT / "manifests_v278").mkdir(parents=True)
(AROOT / "runs/v8_clean").mkdir(parents=True)

os.symlink(NAS_ROOT / "manifests_v352/eval_inputs_verified352.jsonl", AROOT / "manifests_v278/eval_inputs_verified278.jsonl")
os.symlink(NAS_ROOT / "manifests_v352/gold_private.jsonl", AROOT / "manifests_v278/gold_private.jsonl")
os.symlink(NAS_ROOT / "eval_v8/eval", AROOT / "eval")
os.symlink(V352 / "seic_gate_feats_minicpm", AROOT / "runs/seic_gate_feats_minicpm")
os.symlink(V352 / "gate_v352/seic_gate_cv5_minicpm", AROOT / "runs/v8_clean/seic_gate_cv5_minicpm")
os.symlink(V352 / "gate_v352/seic_gate_loso_minicpm", AROOT / "runs/v8_clean/seic_gate_loso_minicpm")
os.symlink(V352 / "gate_v352/seic_gate_ablations_v352", AROOT / "runs/v8_clean/seic_gate_ablations_v278")
os.symlink(V352 / "gate_v352/gate_scaling_summary_v352.json", AROOT / "runs/v8_clean/gate_scaling_summary_v8.json")

for key, (label, rdir) in v7.EXTENDED_RUN_MAP.items():
    base = os.path.basename(rdir)
    if base == "seic_gate_minicpm_8b_v8":
        src = V352 / "seic_gate_minicpm_8b"
    else:
        src = V352 / base
    assert (src / "scored_final_v352/case_results.jsonl").exists(), f"Missing {src}"
    dst = AROOT / "runs" / rdir
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        target_name = "scored_final_verified278" if item.name == "scored_final_v352" else item.name
        link_p = dst / target_name
        if not link_p.exists():
            os.symlink(item, link_p)
    # Also keep scored_final_v352 symlink if needed
    if not (dst / "scored_final_v352").exists():
        os.symlink(src / "scored_final_v352", dst / "scored_final_v352")

print("[1/6] Symlink root ready for all 45 systems.", flush=True)

# Point modules to AROOT
v6.ROOT = AROOT
v7.ROOT = AROOT
crc_mod.ROOT = AROOT

gold_path = AROOT / "manifests_v278/gold_private.jsonl"
eval_inputs_path = AROOT / "manifests_v278/eval_inputs_verified278.jsonl"
gold_list = [json.loads(l) for l in gold_path.read_text(encoding="utf-8").splitlines() if l.strip()]
gold_map = {g["recording_id"]: g for g in gold_list}
group_map = {g["recording_id"]: v6.norm_problem_group(g.get("problem_text", "")) for g in gold_list}
assert len(gold_list) == 352

# 2. Compute exact 352-clip dataset statistics
durs = sorted(float(g.get("media_duration_s") or 0.0) for g in gold_list)
n_d = len(durs)
by_reg = dict(Counter(g["interaction_type"] for g in gold_list))
by_subj = dict(Counter(g["subject"] for g in gold_list))
by_vp = dict(Counter(g["recording_mode"] for g in gold_list))
by_wm = dict(Counter(g["writing_mode"] for g in gold_list))
n_audio = sum(1 for g in gold_list if g.get("source_audio_present"))
n_hist = sum(1 for g in gold_list if g.get("dialogue_history") or g.get("interaction_type") == "N5")
n_clusters = len(set(group_map.values()))
dataset_block = {
    "n_clips": len(gold_list),
    "unique_problem_clusters": n_clusters,
    "duration_total_s": round(sum(durs), 2),
    "duration_total_min": round(sum(durs) / 60.0, 2),
    "duration_mean_s": round(sum(durs) / n_d, 2),
    "duration_median_s": round((durs[n_d // 2] + durs[(n_d - 1) // 2]) / 2.0, 2),
    "duration_min_s": round(durs[0], 2),
    "duration_max_s": round(durs[-1], 2),
    "duration_p10_s": round(float(np.percentile(durs, 10)), 2),
    "duration_p90_s": round(float(np.percentile(durs, 90)), 2),
    "regime_counts": {k: by_reg.get(k, 0) for k in ("N0", "N1", "N2", "N3", "N4", "N5")},
    "active_count": sum(by_reg.get(k, 0) for k in ("N1", "N3", "N5")),
    "restraint_count": sum(by_reg.get(k, 0) for k in ("N0", "N2", "N4")),
    "by_subject": by_subj,
    "by_viewpoint": by_vp,
    "by_writing_mode": by_wm,
    "source_audio_present_count": n_audio,
    "eval_inputs_sha256": v7.sha256_file(eval_inputs_path),
    "gold_manifest_sha256": v7.sha256_file(gold_path),
}
print(f"[2/6] Dataset v352: n=352, clusters={n_clusters}, dur_mean={dataset_block['duration_mean_s']}s, total={dataset_block['duration_total_min']}min", flush=True)

# 3. Analyze all 45 systems + call budgets
sys_metrics = {}
all_case_maps = {}
for key, (label, rdir) in v7.EXTENDED_RUN_MAP.items():
    info, cmap = v6.analyze_one_system(key, label, rdir, gold_map, group_map)
    assert len(cmap) == 352, f"{key} has {len(cmap)}"
    sys_metrics[key] = info
    all_case_maps[key] = cmap

ref_32b_cb = v7.load_call_budget(AROOT / "runs" / v7.EXTENDED_RUN_MAP["seic_32b"][1])
ref_claude_cb = v7.load_call_budget(AROOT / "runs" / v7.EXTENDED_RUN_MAP["seic_claude"][1])
ref_32b = int(ref_32b_cb.get("total_vlm_calls") or 0)
ref_claude = int(ref_claude_cb.get("total_vlm_calls") or 0)
print(f"[3/6] Analyzed 45 systems. ref_32b_calls={ref_32b}, ref_claude_calls={ref_claude}", flush=True)

for key, (label, rdir) in v7.EXTENDED_RUN_MAP.items():
    ref_calls = 0
    if key in ("sentinel_4b_to_32b", "sentinel_qwen4_to_32b", "seic_gate_32b", "gate_phys0b_to_32b", "gate_micro5k_to_32b", "gate_4b_to_32b", "gate_qwen4_to_32b"):
        ref_calls = ref_32b
    elif key in ("sentinel_4b_to_claude", "sentinel_qwen4_to_claude"):
        ref_calls = ref_claude
    cb = v7.load_call_budget(AROOT / "runs" / rdir, full_heavy_ref=ref_calls)
    if cb:
        sys_metrics[key]["call_budget"] = cb

# 4. Run 32 paired permutation tests (original 30 + 2 key 8B gate tests) with Holm-Bonferroni
pairs_to_test = [
    ("SEIC-Doubao-2.1 vs. Seed-Realtime (1.3)", "seic_doubao", "seed_rt"),
    ("SEIC-Harness (32B) vs. Vanilla Polling (32B)", "seic_32b", "32b_vanilla_polling"),
    ("SEIC-Harness (32B) vs. Qwen2.5-Omni-7B", "seic_32b", "qwen25_omni_7b"),
    ("SEIC-Harness (32B) vs. Qwen3-Omni-30B-A3B", "seic_32b", "qwen3_omni_30ba3b"),
    ("SEIC-Harness (32B) vs. Acoustic Wait-Time (32B)", "seic_32b", "32b_acoustic_waittime"),
    ("SEIC-Harness (32B) vs. Selective Speak-Prob (32B)", "seic_32b", "32b_selective_speakprob"),
    ("SEIC-Harness (32B) vs. Sliding-Memory (32B)", "seic_32b", "32b_sliding_memory"),
    ("SEIC-Harness (32B) vs. Heuristic Seq.-Ratio (32B)", "seic_32b", "32b_wald_sprt"),
    ("SEIC-Harness (32B) vs. MiniCPM-o 4.5 (Bare)", "seic_32b", "minicpm_bare"),
    ("SEIC-Harness (32B) vs. Qwen3.8-Realtime (Bare)", "seic_32b", "qwen38_bare"),
    ("SEIC-Harness (32B) vs. Gemini-3.8-Live", "seic_32b", "gemini_live"),
    ("SEIC-Harness (32B) vs. w/o Pen-Settling (32B)", "seic_32b", "32b_no_settling"),
    ("SEIC-Harness (32B) vs. Generic Frame-Diff (32B)", "seic_32b", "32b_generic_k1"),
    ("SEIC-Harness (32B) vs. Multimodal Router (32B, G3)", "seic_32b", "32b_multimodal_router"),
    ("SEIC-Harness (32B) vs. Correlated Fixed-K2 (32B)", "seic_32b", "32b_fixed_k2_corr"),
    ("SEIC-Claude-5.5 vs. Gemini-3.8-Live", "seic_claude", "gemini_live"),
    ("SEIC-GPT-6.2-Sol vs. Gemini-3.8-Live", "seic_gpt", "gemini_live"),
    ("SEIC-Gemini-3.8-F vs. Gemini-3.8-Live", "seic_gemini", "gemini_live"),
    ("SEIC-Qwen3.8 vs. Qwen3.8-Realtime (Bare)", "seic_qwen38", "qwen38_bare"),
    ("SEIC-Claude-5.5 vs. SEIC-Harness (32B)", "seic_claude", "seic_32b"),
    ("SEIC-Gate (8B MiniCPM) vs. MiniCPM-o 4.5 (Bare)", "seic_gate_8b", "minicpm_bare"),
    ("SEIC-Gate (5.9K Micro-GRU->32B) vs. MiniCPM-4.5 (Bare)", "gate_micro5k_to_32b", "minicpm_bare"),
    ("SEIC-Gate (5.9K Micro-GRU->32B) vs. SEIC-Gate (126K->32B)", "gate_micro5k_to_32b", "seic_gate_32b"),
    ("SEIC-Gate (5.9K Micro-GRU->32B) vs. SEIC-Gate-Phys (0B->32B)", "gate_micro5k_to_32b", "gate_phys0b_to_32b"),
    ("SEIC-Gate (126K->32B) vs. Gemini-3.8-Live", "seic_gate_32b", "gemini_live"),
    ("SEIC-Gate (3B-MoE-Traj->32B) vs. Gemini-3.8-Live", "gate_qwen4_to_32b", "gemini_live"),
    ("SEIC-Sentinel (3B-MoE->32B) vs. Gemini-3.8-Live", "sentinel_qwen4_to_32b", "gemini_live"),
    ("SEIC-Harness (32B) vs. SEIC-Sentinel (3B-MoE->32B)", "seic_32b", "sentinel_qwen4_to_32b"),
    ("SEIC-Sentinel (3B-MoE->Claude-5.5) vs. Gemini-3.8-Live", "sentinel_qwen4_to_claude", "gemini_live"),
    ("SEIC-Claude-5.5 vs. SEIC-Sentinel (3B-MoE->Claude-5.5)", "seic_claude", "sentinel_qwen4_to_claude"),
    ("SEIC-Sentinel (4B->32B) vs. SEIC-Harness (4B v7)", "sentinel_4b_to_32b", "seic_v7_4b"),
    ("SEIC-Sentinel (4B->Claude-5.5) vs. SEIC-Harness (4B v7)", "sentinel_4b_to_claude", "seic_v7_4b"),
]
perm_results = []
for title, ka, kb in pairs_to_test:
    res = v6.paired_permutation_test(all_case_maps[ka], all_case_maps[kb], n_perm=10000, seed=42)
    res["comparison"] = title
    res["system_a"] = ka
    res["system_b"] = kb
    perm_results.append(res)
v6.holm_bonferroni(perm_results)
print(f"[4/6] Completed {len(perm_results)} paired permutation tests (10,000 resamples).", flush=True)

# 5. Continuous Harness CRC + Prop 1 + Gate LOSO Ablations + Style IF + Dual Clock on 352 clips
print("[5/6] Running Continuous Harness CRC, Prop 1, Gate LOSO ablations, Style IF, Dual Clock...", flush=True)
harness_crc = crc_mod.eval_continuous_harness_crc()
prop1 = crc_mod.eval_prop1_on_polling()
gate_loso_abl = crc_mod.eval_gate_loso_ablations()

# Style controllability (32B Socratic vs Direct on 352 clips)
key_cands = [
    Path(os.environ.get("DEEPSEEK_API_KEY_FILE", str(Path.home() / ".config/omnitutor/deepseek.key"))),
    Path(os.environ.get("OMNITUTOR_API_KEY_FILE", str(Path.home() / ".config/omnitutor/api.key"))),
    Path("/root/.config/omnitutor/api.key"),
]
ds_key = next((k.read_text().strip() for k in key_cands if k.exists() and k.read_text().strip()), "")
# Seed v352 style cache from old v278 style cache so only delta79 spoken turns need judging!
for old_name, new_name in [("seic_v6_32b_full_socratic", "seic_v6_32b_full_socratic"), ("seic_v6_32b_full_direct", "seic_v6_32b_full_direct")]:
    old_c = NAS_ROOT / "runs" / old_name / "style_judge_cache_v278.jsonl"
    new_c = V352 / new_name / "style_judge_cache_v352.jsonl"
    if old_c.exists() and not new_c.exists():
        lines = [l for l in old_c.read_text().splitlines() if l.strip() and '"R176"' not in l]
        new_c.write_text("\n".join(lines) + "\n")
if ds_key:
    style_32b_soc = evaluate_style_run(
        gold_path=gold_path,
        runs_path=V352 / "seic_v6_32b_full_socratic/model_runs.jsonl",
        scored_dir=V352 / "seic_v6_32b_full_socratic/scored_final_v352",
        expected_style="socratic",
        cache_jsonl=V352 / "seic_v6_32b_full_socratic/style_judge_cache_v352.jsonl",
        api_key=ds_key,
    )
    style_32b_dir = evaluate_style_run(
        gold_path=gold_path,
        runs_path=V352 / "seic_v6_32b_full_direct/model_runs.jsonl",
        scored_dir=V352 / "seic_v6_32b_full_direct/scored_final_v352",
        expected_style="direct",
        cache_jsonl=V352 / "seic_v6_32b_full_direct/style_judge_cache_v352.jsonl",
        api_key=ds_key,
    )
else:
    style_32b_soc, style_32b_dir = None, None
style_claude_soc = None

# Dual-clock playback_start_t_s audit across key audio systems on 352 clips
gold_specs = {g["recording_id"]: GoldSpec.from_dict(g) for g in gold_list}
dual_clock_summary = {}
for sk in ["seic_claude", "seic_gpt", "seic_gemini", "seic_doubao", "seic_32b", "seic_qwen4_3ba3b", "seic_qwen38", "sentinel_qwen4_to_claude", "sentinel_qwen4_to_32b", "seic_gate_32b", "gate_micro5k_to_32b", "seic_gate_8b", "gemini_live", "qwen38_bare", "minicpm_bare"]:
    rdir = AROOT / "runs" / v7.EXTENDED_RUN_MAP[sk][1]
    cmap = all_case_maps[sk]
    emit_reg = {k: [] for k in ("N0","N1","N2","N3","N4","N5")}
    play_reg = {k: [] for k in ("N0","N1","N2","N3","N4","N5")}
    play_tau = {k: [] for k in ("N0","N1","N2","N3","N4","N5")}
    play_fir = []
    n_with_pb = 0
    deltas_s = []
    for rid, gspec in gold_specs.items():
        c = cmap[rid]
        nt = gspec.interaction_type
        emit_reg[nt].append(1.0 if c.get("joint_success") else 0.0)
        rf = rdir / "cases" / rid / "result.json"
        if not rf.exists():
            rf = rdir / rid / "result.json"
        rec = json.loads(rf.read_text(encoding="utf-8"))
        # Build playback-clock record by setting emit_t_s = playback_start_t_s when available
        pb_utts = []
        for u in rec.get("utterances") or []:
            u2 = dict(u)
            if u.get("playback_start_t_s") is not None:
                n_with_pb += 1
                if u.get("emit_t_s") is not None:
                    deltas_s.append(float(u["playback_start_t_s"]) - float(u["emit_t_s"]))
                u2["emit_t_s"] = float(u["playback_start_t_s"])
            pb_utts.append(u2)
        rec_pb = dict(rec)
        rec_pb["utterances"] = pb_utts
        mrec = ModelRunRecord.from_dict(rec_pb)
        tv = score_timing(gspec, mrec, EvalConfig())
        t_ok = bool(tv.timing_valid)
        if nt in ("N0", "N4"):
            play_fir.append(0.0 if t_ok else 1.0)
        if nt in ("N0", "N2", "N4"):
            j_ok = t_ok and (True if len(pb_utts) == 0 else (True if c.get("content") is None else bool(v7.content_dict_passed(c.get("content"), interaction_type=nt))))
            tu = 1.0 if j_ok else 0.0
        else:
            cp = v7.content_dict_passed(c.get("content"), interaction_type=nt)
            if cp is None:
                cp = bool(c.get("joint_success"))
            j_ok = t_ok and bool(cp)
            tu = math.exp(-max(0.0, float(tv.latency_s or 0.0) - 2.0) / 4.0) if j_ok else 0.0
        play_reg[nt].append(1.0 if j_ok else 0.0)
        play_tau[nt].append(tu)
    def hm(d_map):
        sa = sum(100.0 * sum(d_map[k]) / len(d_map[k]) for k in ("N1","N3","N5")) / 3.0
        sr = sum(100.0 * sum(d_map[k]) / len(d_map[k]) for k in ("N0","N2","N4")) / 3.0
        return (2*sa*sr/(sa+sr) if (sa+sr)>0 else 0.0), sa, sr
    h_em, _, _ = hm(emit_reg)
    h_pb, sa_pb, sr_pb = hm(play_reg)
    ht_pb, _, _ = hm(play_tau)
    dual_clock_summary[sk] = {
        "label": sys_metrics[sk]["label"],
        "H_emit": round(h_em, 2),
        "H_playback": round(h_pb, 2),
        "delta_H": round(h_pb - h_em, 2),
        "H_tau_playback": round(ht_pb, 2),
        "S_act_playback": round(sa_pb, 2),
        "S_res_playback": round(sr_pb, 2),
        "FIR_playback": round(100.0 * sum(play_fir) / len(play_fir), 2),
        "utterances_with_playback_ts": n_with_pb,
        "median_pb_minus_emit_s": round(float(np.median(deltas_s)), 3) if deltas_s else None,
    }

# Load gate_v352 artifacts
gate_cv5 = json.loads((V352 / "gate_v352/seic_gate_cv5_minicpm/training_summary.json").read_text())
gate_loso = json.loads((V352 / "gate_v352/seic_gate_loso_minicpm/training_summary.json").read_text())
gate_abl_cv = json.loads((V352 / "gate_v352/seic_gate_ablations_v352/ablation_summary.json").read_text())
gate_scaling = json.loads((V352 / "gate_v352/gate_scaling_summary_v352.json").read_text())

# Carry static subset-only metadata (clearly tagged with their exact sample sizes!)
base_can = json.loads((NAS_ROOT / "runs/canonical_acl2027_v278_v8/canonical_verified278_results.json").read_text())

# Export per-episode outcomes JSONL (45 * 352 = 15,840 rows)
ep_out = OUT_DIR / "per_episode_outcomes_v352.jsonl"
n_ep_rows = 0
with ep_out.open("w", encoding="utf-8") as f:
    for sys_key in sorted(all_case_maps.keys()):
        cmap = all_case_maps[sys_key]
        for rid in sorted(cmap.keys()):
            c = cmap[rid]
            tim = c.get("timing") or {}
            cj = c.get("content")
            c_acc = (1 if int(cj["diagnostic_or_factual_accuracy"]) == 1 else 0) if cj is not None else None
            c_grd = (1 if int(cj["contextual_grounding"]) == 1 else 0) if cj is not None else None
            c_ped = (1 if int(cj["pedagogical_utility"]) == 1 else 0) if cj is not None else None
            c_pass = v7.content_dict_passed(cj, interaction_type=c["interaction_type"])
            f.write(json.dumps({
                "system_key": sys_key,
                "system_label": sys_metrics[sys_key]["label"],
                "recording_id": rid,
                "interaction_type": c["interaction_type"],
                "timing_valid": bool(tim.get("timing_valid")),
                "timing_status": tim.get("status"),
                "latency_s": tim.get("response_latency_s", tim.get("latency_s")),
                "joint_success": bool(c.get("joint_success")),
                "timed_utility": round(float(c.get("timed_utility", 1.0 if c.get("joint_success") else 0.0)), 6),
                "content_pass": c_pass,
                "c_acc": c_acc,
                "c_grd": c_grd,
                "c_ped": c_ped,
            }, ensure_ascii=False) + "\n")
            n_ep_rows += 1
assert n_ep_rows == 45 * 352

master = {
    "schema_version": "omnitutor.canonical.v352",
    "snapshot_id": "verified352-acl2027-canonical",
    "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "n_systems": len(sys_metrics),
    "dataset": dataset_block,
    "systems": sys_metrics,
    "style_controllability_v352": {
        "seic_32b_socratic": style_32b_soc,
        "seic_32b_direct": style_32b_dir,
        "seic_claude_socratic": style_claude_soc,
    },
    "seic_gate": {"cv5": gate_cv5, "loso": gate_loso},
    "seic_gate_ablations": {
        "nested_cv_7variants": gate_abl_cv,
        "loso_4variants": gate_loso_abl,
    },
    "gate_scaling": gate_scaling,
    "seic_harness_32b_continuous_conformal": harness_crc,
    "proposition1_correlated_frame_verification": prop1,
    "dual_clock_v352": dual_clock_summary,
    "permutation_tests_v352": perm_results,
    # Explicitly cohort-scoped sub-audits preserved with exact sample sizes:
    "mechanistic_logit_probes": base_can["mechanistic_logit_probes"],
    "dual_judge_audit_cohort278": base_can["dual_judge_audit"],
    "live_deployment_benchmark": base_can["live_deployment_benchmark"],
}

can_out = OUT_DIR / "canonical_verified352_results.json"
can_out.write_text(json.dumps(master, ensure_ascii=False, indent=2), encoding="utf-8")

# 6. Run online conformal replay on 352 clips
print("[6/6] Running 5-fold online conformal replay on 352 clips...", flush=True)
replay_out = OUT_DIR / "online_conformal_replay_v352.json"
env = dict(os.environ)
env["OMNITUTOR_ROOT"] = str(AROOT)
env["PYTHONPATH"] = f"{NAS_ROOT / 'eval_v8'}:{NAS_ROOT / 'eval_v8/eval'}:{AROOT}"
cmd = [
    sys.executable, str(V352 / "run_online_conformal_replay.py"),
    "--root", str(AROOT),
    "--out", str(replay_out),
]
r = subprocess.run(cmd, env=env, capture_output=True, text=True)
print("REPLAY EXIT:", r.returncode, r.stdout.strip(), r.stderr.strip()[-400:], flush=True)
print(f"ALL DONE! Saved {can_out} ({n_ep_rows} episode rows) & {replay_out}", flush=True)
