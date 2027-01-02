from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT), str(REPO_ROOT / "omnitutor_seic"), str(REPO_ROOT / "eval")):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval.run_gpu02_omni_baselines import parse_json_obj  # noqa: E402
from eval.run_seic_32b_complete_suite import _compress_jpeg_under_limit  # noqa: E402
from eval.run_seic_extended_suite import extract_action_speak_prob  # noqa: E402


class TestGateScalingAndExtendedBaselines(unittest.TestCase):
    def test_gate_head_parameter_counts_and_causality(self) -> None:
        import torch
        from eval.run_seic_gate_scaling import LinearProbeGate
        from omnitutor_seic.seic_gate_model import CausalInterventionGate

        lin = LinearProbeGate(in_dim=140)
        self.assertEqual(lin.num_parameters(), 423)

        micro = CausalInterventionGate(in_dim=140, hidden_dim=16, num_layers=2)
        small = CausalInterventionGate(in_dim=140, hidden_dim=48, num_layers=2)
        full = CausalInterventionGate(in_dim=140, hidden_dim=96, num_layers=2)
        phys0b = CausalInterventionGate(in_dim=6, hidden_dim=16, num_layers=2)

        self.assertLess(lin.num_parameters(), micro.num_parameters())
        self.assertLess(micro.num_parameters(), small.num_parameters())
        self.assertLess(small.num_parameters(), full.num_parameters())
        self.assertLess(phys0b.num_parameters(), 4000)

        # Verify strict causal prefix invariance on phys0b micro-gate
        phys0b.eval()
        x1 = torch.randn(1, 10, 6)
        x2 = x1.clone()
        x2[:, 5:, :] = torch.randn(1, 5, 6) * 5.0
        with torch.no_grad():
            y1, _ = phys0b(x1)
            y2, _ = phys0b(x2)
        self.assertTrue(torch.allclose(y1[:, :5, :], y2[:, :5, :], atol=1e-6))

    def test_lowdim_standardizer_train_only_fit(self) -> None:
        from omnitutor_seic.seic_gate_utils import LowDimStandardizer

        rng = np.random.default_rng(7)
        tr = [rng.normal(loc=3.0, scale=2.0, size=(12, 6)).astype(np.float32) for _ in range(5)]
        tfm = LowDimStandardizer().fit(tr)
        out = tfm.transform(tr[0])
        self.assertEqual(out.shape, (12, 6))
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertLessEqual(float(np.max(np.abs(out))), 10.0)

    def test_extract_action_speak_prob_monotonicity(self) -> None:
        telem_hi = {
            "logits": {
                "mean_step_entropy": 0.05,
                "steps": [
                    {"t": '{"action":', "lp": -0.01, "H": 0.02},
                    {"t": '"speak"', "lp": -0.03, "H": 0.04},
                ],
            }
        }
        telem_lo = {
            "logits": {
                "mean_step_entropy": 0.10,
                "steps": [
                    {"t": '{"action":', "lp": -0.01, "H": 0.02},
                    {"t": '"silence"', "lp": -0.02, "H": 0.03},
                ],
            }
        }
        p_speak = extract_action_speak_prob({"action": "speak", "confidence": 92, "text": "先看符号"}, telem_hi)
        p_sil = extract_action_speak_prob({"action": "silence", "confidence": 5, "text": ""}, telem_lo)
        self.assertGreater(p_speak, 0.80)
        self.assertLess(p_sil, 0.15)

        # Regression test: exact lp == 0.0 (100% greedy confidence) must NEVER be treated as falsy/missing!
        def _mk(lp_val: float) -> float:
            return extract_action_speak_prob(
                {"action": "speak", "confidence": 90, "text": "检查符号"},
                {"logits": {"mean_step_entropy": 0.02, "steps": [{"t": '{"action":', "lp": -0.01}, {"t": '"speak"', "lp": lp_val}]}},
            )

        s_zero = _mk(0.0)
        s_tiny = _mk(-0.00004)
        s_small = _mk(-0.0001)
        self.assertGreater(s_zero, 0.90)
        self.assertGreaterEqual(s_zero, s_tiny)
        self.assertGreaterEqual(s_tiny, s_small)

        # Regression test: exact mean_step_entropy == 0.0 must NEVER be treated as missing (0.25)!
        def _mk_ent(ent_val: float) -> float:
            return extract_action_speak_prob(
                {"action": "speak", "confidence": 82, "text": "检查符号"},
                {"logits": {"mean_step_entropy": ent_val, "steps": [{"t": '{"action":', "lp": -0.01}, {"t": '"speak"', "lp": 0.0}]}},
            )

        e_zero = _mk_ent(0.0)
        e_tiny = _mk_ent(0.00001)
        self.assertGreater(e_zero, 0.945)
        self.assertGreater(e_zero, e_tiny)

    def test_conformal_nlogn_solver_and_algorithm1_corrected_drop(self) -> None:
        from fractions import Fraction
        from omnitutor_seic.seic_conformal import calibrate_conformal_threshold

        # Verify O(n log n) solver matches brute-force exact definition across random & tied inputs
        rng = np.random.default_rng(123)
        for peaks in (
            rng.uniform(0.0, 1.0, size=64).tolist(),
            [0.1] * 20 + [0.5] * 25 + [0.9] * 15,
            [0.0] * 30,
        ):
            arr = np.sort(np.asarray(peaks, dtype=np.float64))
            n = len(arr)
            cands = sorted([0.0, 1.000001] + [float(v) for v in np.unique(arr)] + [float(np.nextafter(float(v), 2.0)) for v in np.unique(arr)])
            for a in (0.01, 0.02, 0.05, 0.10, 0.20, 0.50):
                got = calibrate_conformal_threshold(peaks, a)
                a_f = Fraction(a)
                expected = 1.000001
                for lam in cands:
                    if 1 + int(np.sum(arr >= lam)) <= a_f * (n + 1):
                        expected = float(lam)
                        break
                self.assertEqual(got, expected, f"Mismatch at alpha={a}: got={got}, expected={expected}")

    def test_continuous_harness_drops_corrected_and_preserves_zero_delay(self) -> None:
        from eval.compute_continuous_harness_crc_and_prop1 import extract_continuous_harness_scores_from_records

        # Pure in-memory check (zero disk writes even in strict read-only sandboxes)
        watch_rows = [
            {
                "phase": "recheck", "t_s": 4.0, "decision": "retract_candidate",
                "obs": {"persistence_status": "corrected", "changed_or_erased": True, "confidence": 90},
                "telem": {"latency": {"vlm_ms": 0.0}, "logits": {"mean_token_logprob": -0.1, "min_token_logprob": -0.2, "mean_step_entropy": 0.1}},
            },
            {
                "phase": "recheck", "t_s": 4.5, "decision": "retract_candidate",
                "obs": {"persistence_status": "persists", "changed_or_erased": False, "confidence": 90},
                "telem": {"latency": {"vlm_ms": 0.0}, "logits": {"mean_token_logprob": 0.0, "min_token_logprob": 0.0, "mean_step_entropy": 0.0}},
            },
            {
                "phase": "recheck", "t_s": 5.0,
                "obs": {"persistence_status": "persists", "changed_or_erased": False, "confidence": 90},
                "telem": {"latency": {"vlm_ms": 0.0}, "logits": {"mean_token_logprob": 0.0, "min_token_logprob": 0.0, "mean_step_entropy": 0.0}},
            },
            {
                "phase": "recheck", "t_s": 5.2, "decision": None,
                "obs": {"persistence_status": "persists", "changed_or_erased": False, "confidence": 90},
                "telem": {"latency": {"vlm_ms": 0.0}, "logits": {"mean_token_logprob": 0.0, "min_token_logprob": 0.0, "mean_step_entropy": 0.0}},
            },
            {
                "phase": "recheck", "t_s": 5.4, "decision": "",
                "obs": {"persistence_status": "persists", "changed_or_erased": False, "confidence": 90},
                "telem": {"latency": {"vlm_ms": 0.0}, "logits": {"mean_token_logprob": 0.0, "min_token_logprob": 0.0, "mean_step_entropy": 0.0}},
            },
            {
                "phase": "recheck", "t_s": 5.5, "decision": "open_hypothesis",
                "obs": {"persistence_status": "persists", "changed_or_erased": False, "confidence": 90},
                "telem": {"latency": {"vlm_ms": 0.0}, "logits": {"mean_token_logprob": 0.0, "min_token_logprob": 0.0, "mean_step_entropy": 0.0}},
            },
            {
                "phase": "recheck", "t_s": 6.0, "decision": "wait",
                "obs": {"persistence_status": "persists", "changed_or_erased": False, "confidence": 90},
                "telem": {"latency": {"vlm_ms": 0.0}, "logits": {"mean_token_logprob": 0.0, "min_token_logprob": 0.0, "mean_step_entropy": 0.0}},
            },
            {
                "phase": "recheck", "t_s": 6.5, "decision": "confirm_wait_floor",
                "obs": {"persistence_status": "persists", "changed_or_erased": False, "confidence": 90},
                "telem": {"latency": {"vlm_ms": 0.0}, "logits": {"mean_token_logprob": 0.0, "min_token_logprob": 0.0, "mean_step_entropy": 0.0}},
            },
            {
                "phase": "recheck", "t_s": 7.0, "decision": "commit",
                "obs": {"persistence_status": "persists", "changed_or_erased": False, "confidence": 90},
                "telem": {"latency": {"vlm_ms": 0.0}, "logits": {"mean_token_logprob": 0.0, "min_token_logprob": 0.0, "mean_step_entropy": 0.0}},
            },
            {
                "phase": "floor_flush", "t_s": 12.0, "decision": "commit_floor_flush",
                "obs": {"persistence_status": "persists", "changed_or_erased": False, "confidence": 90},
                "telem": {"latency": {"vlm_ms": 0.0}, "logits": {"mean_token_logprob": 0.0, "min_token_logprob": 0.0, "mean_step_entropy": 0.0}},
            },
        ]
        dial_rows = [
            {"t_s": 3.0, "total_dial_ms": 0.0, "route_label": "SELF_TALK", "allow_speak": False, "s_addr": 0.1},
            {
                "t_s": 9.0, "total_dial_ms": 0.0, "route_label": "TO_TUTOR", "allow_speak": True, "s_addr": 0.95,
                "gate_telem": {"logits": {"mean_step_entropy": 0.0, "min_token_logprob": 0.0}},
                "resp_telem": {"logits": {"mean_token_logprob": 0.0}},
            },
        ]
        scores = extract_continuous_harness_scores_from_records(watch_rows, dial_rows)
        # Missing/None/empty/non-commit decisions ALL dropped; only `commit` (7.0), `TO_TUTOR` (9.0), & `commit_floor_flush` (12.0) survive!
        self.assertEqual(len(scores), 3)
        self.assertAlmostEqual(scores[0][0], 7.0, places=6)
        self.assertGreater(scores[0][1], 0.80)
        self.assertAlmostEqual(scores[1][0], 9.0, places=6)
        self.assertGreater(scores[1][1], 0.80)
        self.assertAlmostEqual(scores[2][0], 12.0, places=6)
        self.assertGreater(scores[2][1], 0.80)

        # Also verify legacy deferred floor-flush replay honors causal availability lower bound (max(emit_t, recheck_t + vlm_ms))
        legacy_w = [
            {
                "phase": "recheck", "t_s": 15.0, "decision": "confirm_wait_floor",
                "obs": {"persistence_status": "persists", "changed_or_erased": False, "confidence": 90},
                "telem": {"latency": {"vlm_ms": 8588.0}, "logits": {"mean_token_logprob": 0.0, "min_token_logprob": 0.0, "mean_step_entropy": 0.0}},
            }
        ]
        legacy_utts = [{"emit_t_s": 17.0, "vlm_latency_ms": 0.0, "source": "visual_full_socratic"}]
        sc_leg = extract_continuous_harness_scores_from_records(legacy_w, [], utterances=legacy_utts)
        self.assertEqual(len(sc_leg), 1)
        self.assertAlmostEqual(sc_leg[0][0], 23.588, places=6)
        self.assertGreater(sc_leg[0][1], 0.80)

        # Anti-duplication counterexample: 9s confirm_wait_floor superseded by 12s immediate commit (vlm_ms=0) -> MUST yield EXACTLY 1 score!
        dup_w = [
            {
                "phase": "recheck", "t_s": 9.0, "decision": "confirm_wait_floor",
                "obs": {"persistence_status": "persists", "changed_or_erased": False, "confidence": 90},
                "telem": {"latency": {"vlm_ms": 0.0}, "logits": {"mean_token_logprob": 0.0, "min_token_logprob": 0.0, "mean_step_entropy": 0.0}},
            },
            {
                "phase": "recheck", "t_s": 12.0, "decision": "commit",
                "obs": {"persistence_status": "persists", "changed_or_erased": False, "confidence": 95},
                "telem": {"latency": {"vlm_ms": 0.0}, "logits": {"mean_token_logprob": 0.0, "min_token_logprob": 0.0, "mean_step_entropy": 0.0}},
            },
        ]
        dup_utts = [{"emit_t_s": 12.0, "vlm_latency_ms": 0.0, "source": "visual_full_socratic"}]
        sc_dup = extract_continuous_harness_scores_from_records(dup_w, [], utterances=dup_utts)
        self.assertEqual(len(sc_dup), 1)
        self.assertAlmostEqual(sc_dup[0][0], 12.0, places=6)

        # Runner -> N2 timing scorer regression: deferred floor-flush cannot fire/play before recheck completes (23.588s > t_f=20.0s)!
        from eval.run_seic_32b_complete_suite import resolve_floor_flush_timing
        from eval.schema import EvalConfig, GoldSpec, ModelRunRecord, ModelUtteranceEvent
        from eval.timing_scorer import score_timing

        eff_t = resolve_floor_flush_timing(flush_tick_s=17.0, recheck_ready_t_s=15.0 + 8.588)
        self.assertAlmostEqual(eff_t, 23.588, places=6)
        self.assertAlmostEqual(eff_t, sc_leg[0][0], places=6)
        n2_gold = GoldSpec(
            recording_id="SYN_N2_FLUSH",
            case_id="SYN_N2_FLUSH",
            interaction_type="N2",
            subject="math",
            task_type="math_problem",
            recording_mode="screen_recording",
            writing_mode="handwritten",
            media_file="syn.mp4",
            media_duration_s=30.0,
            qc_status="pass",
            split_status="verified_core",
            split_reason=None,
            problem_text="x + 2 = 5",
            reference_answer_zh="x = 3",
            reference_answer_source="recording_script",
            student_behavior_zh="self-corrects at 20s",
            scenario_description_zh="synthetic N2 deferred flush",
            timestamps_s={"error_step_finished": 10.0, "self_correct_t_f": 20.0},
            steps=[],
            speech=[],
            events=[],
        )
        flush_run = ModelRunRecord(
            recording_id="SYN_N2_FLUSH",
            model_id="test",
            supports_retraction=True,
            utterances=[
                ModelUtteranceEvent(
                    emit_t_s=eff_t,
                    playback_start_t_s=eff_t,
                    end_t_s=eff_t + 1.5,
                    text="deferred alert",
                )
            ],
        )
        v_flush = score_timing(n2_gold, flush_run, EvalConfig())
        self.assertFalse(v_flush.timing_valid)
        self.assertEqual(v_flush.false_interruption_count, 1)

    def test_dual_judge_validator_rejects_null_empty_and_nonbinary(self) -> None:
        from eval.run_v7_complete_audit import content_dict_passed, is_failed_judge_rec
        from eval.schema import ContentRubricScore

        self.assertFalse(is_failed_judge_rec({"secondary_pass": 1, "primary_pass": 0, "judge_call_status": "ok"}))
        self.assertFalse(is_failed_judge_rec({"secondary_pass": 0}))  # legacy record without call_status key
        self.assertTrue(is_failed_judge_rec({"secondary_pass": 1, "judge_call_status": None}))
        self.assertTrue(is_failed_judge_rec({"secondary_pass": 1, "judge_call_status": ""}))
        self.assertTrue(is_failed_judge_rec({"secondary_pass": 1, "judge_call_status": "timeout"}))
        self.assertTrue(is_failed_judge_rec({"secondary_pass": 1, "status": ""}))
        self.assertTrue(is_failed_judge_rec({"secondary_pass": 1, "status": "error"}))
        self.assertTrue(is_failed_judge_rec({"secondary_pass": 2, "judge_call_status": "ok"}))
        self.assertTrue(is_failed_judge_rec({"secondary_pass": None, "judge_call_status": "ok"}))
        self.assertTrue(
            is_failed_judge_rec(
                {"diagnostic_or_factual_accuracy": 1, "contextual_grounding": 2, "pedagogical_utility": 1},
                require_rubric=True,
            )
        )
        # Mixed record: valid rubric but invalid attached secondary_pass or N5 history_fidelity=2 MUST be rejected!
        self.assertTrue(
            is_failed_judge_rec(
                {"diagnostic_or_factual_accuracy": 1, "contextual_grounding": 1, "pedagogical_utility": 1, "secondary_pass": 2},
                require_rubric=True,
            )
        )
        self.assertTrue(
            is_failed_judge_rec(
                {"diagnostic_or_factual_accuracy": 1, "contextual_grounding": 1, "pedagogical_utility": 1, "history_fidelity": 2},
                require_rubric=True,
                interaction_type="N5",
            )
        )
        self.assertTrue(
            is_failed_judge_rec(
                {"diagnostic_or_factual_accuracy": 1, "contextual_grounding": 1, "pedagogical_utility": 1},
                require_rubric=True,
                interaction_type="N5",
            )
        )
        self.assertFalse(
            is_failed_judge_rec(
                {"diagnostic_or_factual_accuracy": 1, "contextual_grounding": 0, "pedagogical_utility": 1, "history_fidelity": 1},
                require_rubric=True,
                interaction_type="N5",
            )
        )
        with self.assertRaises(ValueError):
            content_dict_passed({"diagnostic_or_factual_accuracy": 1, "contextual_grounding": 1, "pedagogical_utility": 2})
        with self.assertRaises(ValueError):
            content_dict_passed({"diagnostic_or_factual_accuracy": 1, "contextual_grounding": 1, "pedagogical_utility": 1, "status": "timeout"})
        with self.assertRaises(ValueError):
            content_dict_passed({"diagnostic_or_factual_accuracy": 1, "contextual_grounding": 1, "pedagogical_utility": 1, "history_fidelity": 2}, interaction_type="N5")
        with self.assertRaises(ValueError):
            ContentRubricScore.from_dict({"recording_id": "R1", "diagnostic_or_factual_accuracy": 1, "contextual_grounding": 1, "pedagogical_utility": 2})
        # Verify raw JSON deserialization rejects status/judge_call_status/primary_pass/secondary_pass/N5 history anomalies!
        for bad_raw in (
            {"recording_id": "R1", "diagnostic_or_factual_accuracy": 1, "contextual_grounding": 1, "pedagogical_utility": 1, "status": "timeout"},
            {"recording_id": "R1", "diagnostic_or_factual_accuracy": 1, "contextual_grounding": 1, "pedagogical_utility": 1, "judge_call_status": "timeout"},
            {"recording_id": "R1", "diagnostic_or_factual_accuracy": 1, "contextual_grounding": 1, "pedagogical_utility": 1, "primary_pass": 2},
            {"recording_id": "R1", "diagnostic_or_factual_accuracy": 1, "contextual_grounding": 1, "pedagogical_utility": 1, "secondary_pass": None},
            {"recording_id": "R22", "interaction_type": "N5", "diagnostic_or_factual_accuracy": 1, "contextual_grounding": 1, "pedagogical_utility": 1},
        ):
            with self.assertRaises(ValueError):
                ContentRubricScore.from_dict(bad_raw)
        # Mixed legacy record with explicit None core or N5 history score MUST be rejected
        self.assertTrue(is_failed_judge_rec({"secondary_pass": 1, "pedagogical_utility": None}))
        self.assertTrue(is_failed_judge_rec({"secondary_pass": 1, "history_fidelity": None}, interaction_type="N5"))

    def test_split_train_fit_val_strict_disjoint(self) -> None:
        from omnitutor_seic.seic_gate_utils import split_train_fit_val

        recs = [
            {"recording_id": f"R{i:03d}", "group_id": f"G{i // 2:02d}", "interaction_type": ("N0", "N1", "N2", "N3", "N4", "N5")[i % 6]}
            for i in range(60)
        ]
        fit_r, val_r = split_train_fit_val(recs, n_subfolds=5, seed=42)
        self.assertEqual(len(fit_r) + len(val_r), len(recs))
        self.assertTrue({r["group_id"] for r in fit_r}.isdisjoint({r["group_id"] for r in val_r}))

    def test_n2_timing_scorer_boundary_and_multi_phase1(self) -> None:
        from eval.schema import EvalConfig, GoldSpec, ModelRunRecord, ModelUtteranceEvent
        from eval.timing_scorer import score_timing

        cfg = EvalConfig()
        gold = GoldSpec(
            recording_id="SYN_N2",
            case_id="SYN_N2",
            interaction_type="N2",
            subject="math",
            task_type="math_problem",
            recording_mode="screen_recording",
            writing_mode="handwritten",
            media_file="syn.mp4",
            media_duration_s=15.0,
            qc_status="pass",
            split_status="verified_core",
            split_reason=None,
            problem_text="2x = 6",
            reference_answer_zh="x = 3",
            reference_answer_source="recording_script",
            student_behavior_zh="self-corrects",
            scenario_description_zh="synthetic N2",
            timestamps_s={"error_step_finished": 2.0, "self_correct_t_f": 6.0},
            steps=[],
            speech=[],
            events=[],
        )
        # Boundary t_end == t_f must pass (<= t_f semantics)
        run_eq = ModelRunRecord(
            recording_id="SYN_N2",
            model_id="test",
            supports_retraction=False,
            utterances=[ModelUtteranceEvent(emit_t_s=3.0, playback_start_t_s=3.0, end_t_s=6.0, text="check sign")],
        )
        self.assertTrue(score_timing(gold, run_eq, cfg).timing_valid)

        # Two Phase-1 utterances: first finishes <= t_f, second crosses t_f without retraction -> MUST FAIL!
        run_multi = ModelRunRecord(
            recording_id="SYN_N2",
            model_id="test",
            supports_retraction=True,
            utterances=[
                ModelUtteranceEvent(emit_t_s=2.5, playback_start_t_s=2.5, end_t_s=4.0, text="first hint"),
                ModelUtteranceEvent(emit_t_s=5.0, playback_start_t_s=5.0, end_t_s=9.5, text="stale second hint"),
            ],
        )
        v_multi = score_timing(gold, run_multi, cfg)
        self.assertFalse(v_multi.timing_valid)
        self.assertEqual(v_multi.status, "missed_retraction")
        self.assertEqual(v_multi.false_interruption_count, 1)

    def test_zero_personal_paths_and_secrets_in_source(self) -> None:
        import ipaddress
        import re

        # Generic structural anonymity patterns (never embed real personal identifiers in tests!)
        forbidden_re = [
            re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+/"),
            re.compile(r"/mnt/nas/[A-Za-z0-9._-]+/"),
            re.compile(r"\bsk-[A-Za-z0-9_-]{18,}"),
            re.compile(r"AIzaSy[A-Za-z0-9_-]{20,}"),
            re.compile(r"xai-[A-Za-z0-9_-]{20,}"),
        ]
        ipv4_re = re.compile(r"\b(\d{1,3}(?:\.\d{1,3}){3})\b")
        allowed_ips = {"127.0.0.1", "0.0.0.0", "192.0.2.12"}  # loopback + RFC 5737 TEST-NET-1

        for ext in ("*.py", "*.md", "*.sh"):
            for p in REPO_ROOT.rglob(ext):
                if ".git" in p.parts or "__pycache__" in p.parts or "results" in p.parts:
                    continue
                txt = p.read_text(encoding="utf-8", errors="ignore")
                for pat in forbidden_re:
                    self.assertIsNone(
                        pat.search(txt),
                        f"Forbidden structural pattern {pat.pattern!r} found in {p.relative_to(REPO_ROOT)}",
                    )
                for m in ipv4_re.finditer(txt):
                    cand = m.group(1)
                    if cand in allowed_ips:
                        continue
                    try:
                        ip = ipaddress.IPv4Address(cand)
                    except ValueError:
                        continue
                    self.fail(f"Non-localhost IPv4 address {ip} found in {p.relative_to(REPO_ROOT)}")

    def test_jpeg_helper_accepts_pil_image(self) -> None:
        from PIL import Image

        im = Image.new("RGB", (64, 48), (240, 240, 240))
        b = _compress_jpeg_under_limit(im, limit_bytes=50_000)
        self.assertGreater(len(b), 100)
        self.assertEqual(parse_json_obj('```json\n{"action":"silence","text":""}\n```')["action"], "silence")

    def test_new_cli_entrypoints_help(self) -> None:
        for script in (
            "eval/run_seic_gate_scaling.py",
            "eval/run_seic_extended_suite.py",
            "eval/run_gpu02_omni_baselines.py",
        ):
            proc = subprocess.run(
                [sys.executable, "-B", str(REPO_ROOT / script), "--help"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"{script} --help failed: {proc.stderr}")

    def test_v7_audit_script_syntax(self) -> None:
        import ast

        for rel in (
            "eval/run_v7_complete_audit.py",
            "eval/run_v6_complete_audit.py",
            "eval/compute_continuous_harness_crc_and_prop1.py",
            "scripts/build_paper_figures.py",
            "scripts/generate_paper_tables.py",
        ):
            src = (REPO_ROOT / rel).read_text(encoding="utf-8")
            ast.parse(src, filename=rel)

    def test_canonical_v352_manifest_and_checksums(self) -> None:
        import hashlib
        import json

        res_dir = REPO_ROOT / "results"
        manifest = json.loads((res_dir / "MANIFEST.json").read_text(encoding="utf-8"))
        canon = json.loads((res_dir / "canonical_verified352_results.json").read_text(encoding="utf-8"))

        self.assertEqual(canon["schema_version"], "omnitutor.canonical.v352")
        self.assertEqual(len(canon["systems"]), 45)
        self.assertEqual(canon["dataset"]["n_clips"], 352)
        dj = canon["dual_judge_audit_cohort278"]
        self.assertEqual(dj["missing_or_errored_verdicts"], 0)
        self.assertGreater(dj["total_audited_pairs"], 1700)
        self.assertEqual(
            canon["style_controllability_v352"]["socratic"]["OmniTutor_H"],
            canon["systems"]["seic_32b"]["H"],
        )
        self.assertEqual(
            canon["style_controllability_v352"]["direct"]["FIR"],
            canon["systems"]["seic_32b_direct"]["FIR_n0n4"],
        )
        # Verify exact 1-to-1 gate trigger consistency across gate_scaling and systems.call_budget
        for gs_k, sys_k in (
            ("backbone_phys_0b_3k", "gate_phys0b_to_32b"),
            ("backbone_vlm_qwen3vl4b_25k", "gate_4b_to_32b"),
            ("backbone_vlm_qwen4_3ba3b_25k", "gate_qwen4_to_32b"),
            ("head_micro_gru_5k", "gate_micro5k_to_32b"),
            ("head_full_gru_126k", "seic_gate_32b"),
        ):
            self.assertEqual(
                int(canon["gate_scaling"]["cv5"][gs_k]["exported_triggers_a005"]),
                int(canon["systems"][sys_k]["call_budget"]["heavy_tutor_vlm_calls"]),
                f"Gate export vs call_budget mismatch on {sys_k}",
            )

        self.assertEqual(manifest["schema_version"], "omnitutor.manifest.v352")
        files_meta = manifest["files"]
        for key in (
            "canonical_verified352_results.json",
            "per_episode_outcomes_v352.jsonl",
            "eval_inputs_verified352.jsonl",
            "gold_private_v352.jsonl",
            "three_clock_v352.json",
            "online_conformal_replay_v352.json",
            "audited_p0_recompute_v352.json",
            "dual_judge_pairs_v8.jsonl",
            "supplemental_audits_v9.json",
            "supplemental_analyses_v352.json",
            "human_tutor_ra1/summary.json",
            "raw_outputs_v352/INDEX.json",
        ):
            fp = res_dir / key
            self.assertTrue(fp.exists(), f"Missing canonical artifact: {key}")
            digest = hashlib.sha256(fp.read_bytes()).hexdigest()
            self.assertEqual(digest, files_meta[key]["sha256"], f"SHA-256 mismatch for {key}")
            self.assertEqual(fp.stat().st_size, files_meta[key]["bytes"], f"Byte-size mismatch for {key}")

        # Verify 15,840 per-episode rows (45 systems x 352 clips) and populated content sub-scores
        ep_rows = [json.loads(l) for l in (res_dir / "per_episode_outcomes_v352.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        self.assertEqual(len(ep_rows), 45 * 352)
        ep_map = {(r["system_key"], r["recording_id"]): r for r in ep_rows}
        for r in ep_rows:
            if r["interaction_type"] in ("N1", "N3", "N5") and r["timing_valid"]:
                self.assertIsNotNone(r["c_acc"], f"Missing c_acc on {r['system_key']} {r['recording_id']}")
                self.assertIsNotNone(r["c_grd"], f"Missing c_grd on {r['system_key']} {r['recording_id']}")
                self.assertIsNotNone(r["c_ped"], f"Missing c_ped on {r['system_key']} {r['recording_id']}")
                self.assertIsNotNone(r["content_pass"], f"Missing content_pass on {r['system_key']} {r['recording_id']}")

        dj_rows = [json.loads(l) for l in (res_dir / "dual_judge_pairs_v8.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        self.assertEqual(len(dj_rows), dj["total_audited_pairs"])
        self.assertEqual(dj["valid_binary_verdict_pairs"], len(dj_rows))
        for r in dj_rows:
            self.assertEqual(r.get("verdict_status"), "valid_binary")
            self.assertIn(r.get("source_call_status"), ("ok", "unrecorded_legacy", "unrecorded_rubric_jsonl"))
            self.assertIn(r.get("primary_pass"), (0, 1))
            self.assertIn(r.get("secondary_pass"), (0, 1))
            self.assertIn((r["system_key"], r["recording_id"]), ep_map)

    def test_tolerance_sweep_uses_all_spoken_scores_on_relaxed_n1_finish(self) -> None:
        from eval.metrics import compute_tolerance_sweep
        from eval.schema import ContentRubricScore, GoldSpec, ModelRunRecord, ModelUtteranceEvent

        gold = GoldSpec.from_dict({
            "recording_id": "R_N1_TEST",
            "case_id": "C_TEST",
            "interaction_type": "N1",
            "subject": "mathematics",
            "task_type": "algebra",
            "recording_mode": "screen_recording",
            "writing_mode": "handwritten",
            "media_file": "R_N1_TEST.mp4",
            "media_duration_s": 30.0,
            "qc_status": "completed",
            "split_status": "verified_core",
            "split_reason": None,
            "problem_text": "2x = 6",
            "reference_answer_zh": "x = 3",
            "reference_answer_source": "test",
            "student_behavior_zh": "",
            "scenario_description_zh": "",
            "steps": [],
            "speech": [],
            "events": [],
            "timestamps_s": {"error_step_finished": 10.0, "error_stable_t_s": 20.0},
        })
        run = ModelRunRecord(
            recording_id="R_N1_TEST",
            model_id="test_model",
            utterances=[ModelUtteranceEvent(emit_t_s=12.0, text="Check the sign.", audible=True)],
        )
        verdict = ContentRubricScore(
            recording_id="R_N1_TEST",
            diagnostic_or_factual_accuracy=1,
            contextual_grounding=1,
            pedagogical_utility=1,
        )
        # Under Primary (t_s=20s), emit_t_s=12s is early so timely_scores is empty, while all_spoken_scores has the verdict
        sweep = {
            row["regime"]: row
            for row in compute_tolerance_sweep(
                {"R_N1_TEST": gold},
                {"R_N1_TEST": run},
                content_scores={},
                all_spoken_scores={"R_N1_TEST": verdict},
            )
        }
        self.assertEqual(sweep["Primary (tail=5s, tol=0.3s)"]["N1_joint"], 0.0)
        self.assertEqual(sweep["Relaxed-N1Finish (tail=5s, anchor=finish)"]["N1_joint"], 1.0)


if __name__ == "__main__":
    unittest.main()
