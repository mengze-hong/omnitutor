"""Pure-Python unit tests verifying supplemental theoretical, horizon, serial control,
dual-clock, and mechanistic probe audits bundled in results/supplemental_audits_v9.json.
"""

import hashlib
import json
import math
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"


def _first_crossing_timely(scores: list[float], prefix_len: int, cutoff: float) -> bool:
    """First strict crossing s_t > cutoff occurs strictly after forbidden prefix."""
    for idx, val in enumerate(scores):
        if val > cutoff:
            return idx >= prefix_len
    return False


def _two_peak_feasible(scores: list[float], prefix_len: int, cutoff: float) -> bool:
    """Exact two-peak condition E <= cutoff < A for strict first crossing."""
    e_peak = max(scores[:prefix_len], default=0.0)
    a_peak = max(scores[prefix_len:], default=0.0)
    return e_peak <= cutoff < a_peak


def _admissible_ranks(calib_peaks: list[float], e_peak: float, a_peak: float) -> list[int]:
    """Calibration ranks k (1-indexed largest peak) satisfying E <= c_k < A."""
    ordered = sorted(calib_peaks, reverse=True)
    m_a = sum(1 for x in ordered if x >= a_peak)
    m_e = sum(1 for x in ordered if x >= e_peak)
    return list(range(m_a + 1, m_e + 1))


class TestSupplementalAuditsV9(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = json.loads((RESULTS_DIR / "MANIFEST.json").read_text(encoding="utf-8"))
        cls.audit_path = RESULTS_DIR / "supplemental_audits_v9.json"
        cls.data = json.loads(cls.audit_path.read_text(encoding="utf-8"))

    def test_01_manifest_sha256_and_schema(self) -> None:
        self.assertEqual(self.data["schema_version"], "omnitutor.supplemental_audits.v9")
        meta = self.manifest["files"]["supplemental_audits_v9.json"]
        raw = self.audit_path.read_bytes()
        self.assertEqual(len(raw), meta["bytes"])
        self.assertEqual(hashlib.sha256(raw).hexdigest(), meta["sha256"])

    def test_02_two_peak_equivalence_and_rank_identity(self) -> None:
        # Exact equivalence across regular, tied, reversed, and empty boundary cases
        cases = [
            ([0.1, 0.3, 0.2, 0.8, 0.6], 3),
            ([0.5, 0.5, 0.5, 0.5], 2),      # tie E == A -> never feasible
            ([0.7, 0.2, 0.4, 0.6], 2),      # reversed A < E -> never feasible
            ([], 0),                        # empty
            ([0.1, 0.2], 2),                # empty legal suffix
            ([0.4, 0.9], 0),                # empty forbidden prefix
        ]
        cutoffs = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        for scores, p in cases:
            for c in cutoffs:
                self.assertEqual(
                    _first_crossing_timely(scores, p, c),
                    _two_peak_feasible(scores, p, c),
                    f"Mismatch for scores={scores}, p={p}, c={c}",
                )

        # Verify equivalence between strict crossing s_t > c (E <= c < A)
        # and inclusive IEEE-754 grid crossing s_t >= nextafter(c, +inf) (E < lam <= A)
        for scores, p in cases:
            e_peak = max(scores[:p], default=0.0)
            a_peak = max(scores[p:], default=0.0)
            for c in cutoffs:
                lam = math.nextafter(float(c), math.inf)
                inc_timely = False
                for idx, val in enumerate(scores):
                    if val >= lam:
                        inc_timely = idx >= p
                        break
                self.assertEqual(inc_timely, _first_crossing_timely(scores, p, c))
                self.assertEqual(inc_timely, (e_peak < lam <= a_peak))

        # Rank interval identity M(A) < k <= M(E) with ties
        calib = [0.95, 0.85, 0.85, 0.50, 0.30, 0.10]
        ordered = sorted(calib, reverse=True)
        for e_peak, a_peak in [(0.30, 0.85), (0.20, 0.90), (0.85, 0.85), (0.60, 0.40)]:
            expected = [k for k in range(1, len(ordered) + 1) if e_peak <= ordered[k - 1] < a_peak]
            self.assertEqual(_admissible_ranks(calib, e_peak, a_peak), expected)

    def test_03_illustrative_traces_and_fold_obstruction(self) -> None:
        tp = self.data["two_peak_diagnosis"]
        lin_n1 = tp["counts_seed42_cv5"]["linear_423"]["N1"]
        self.assertEqual(lin_n1["hit"] + lin_n1["tight"] + lin_n1["order"] + lin_n1["grid"] + lin_n1["loose"], 70)
        self.assertEqual(lin_n1["tight"], 53)
        self.assertEqual(lin_n1["order"], 1)

        ill = tp["illustrative_fold"]
        cut = ill["cutoff_alpha05"]
        r217 = ill["traces"]["R217"]
        r104 = ill["traces"]["R104"]
        # R217: A > E but cut >= A (high-cutoff miss)
        self.assertGreater(r217["A"], r217["E"])
        self.assertGreaterEqual(cut, r217["A"])
        # R104: E > A (order inversion, unfixable by any threshold)
        self.assertGreater(r104["E"], r104["A"])

        # Shared-cutoff obstruction across 5 folds of linear N1 high misses
        folds = tp["shared_cutoff_folds_linear_n1_high"]
        self.assertEqual(sum(folds[f"fold{i}"]["size"] for i in range(5)), 53)
        impossible_cont = sum(1 for i in range(5) if folds[f"fold{i}"]["continuous_max"] < folds[f"fold{i}"]["size"])
        impossible_rank = sum(1 for i in range(5) if folds[f"fold{i}"]["rank_max"] < folds[f"fold{i}"]["size"])
        self.assertEqual(impossible_cont, 3)
        self.assertEqual(impossible_rank, 4)

        # Within-recording burst permutation baseline
        bursts = tp["burst_permutation_baseline"]
        self.assertEqual(bursts["episodes"], 65)
        self.assertEqual(bursts["windows"]["2"]["prefixes"][1], 35)
        self.assertAlmostEqual(bursts["windows"]["2"]["uniform_count"], 5.1952, places=3)
        self.assertEqual(bursts["windows"]["3"]["prefixes"][2], 15)
        self.assertAlmostEqual(bursts["windows"]["3"]["uniform_count"], 0.7866, places=3)

    def test_04_horizon_monotonicity_and_3seed_loss(self) -> None:
        # Horizon monotonicity: extending restraint window weakly raises order statistic c_T <= c_D
        hz = self.data["horizon_calibration"]
        ill = hz["illustrative_fold"]
        self.assertLessEqual(ill["cutoff_T"], ill["cutoff_D"])
        self.assertEqual(len(ill["n1_intervals"]), 13)
        for row in ill["n1_intervals"]:
            e, a = row["E"], row["A_T"]
            dd = e <= ill["cutoff_D"] < a
            dt = e <= ill["cutoff_T"] < a
            expected = "Empty" if a <= e else "Kept" if (dd and dt) else "Lost" if dd else "Gained" if dt else "Miss"
            self.assertEqual(row["status"], expected, f"Interval status mismatch on {row['rid']}")

        # Counterexample proving short-to-long risk transfer fails
        restraint_T = [0.0] * 19
        restraint_D = [1.0] * 19
        c_T = sorted(restraint_T, reverse=True)[0]
        self.assertEqual(c_T, 0.0)
        self.assertTrue(all(x > c_T for x in restraint_D))

        # 3-seed horizon gains & Holm significance
        paired_hz = {(p["head"], p["x"], p["z"]): p for p in hz["paired_holm_tests"]}
        self.assertAlmostEqual(paired_hz[("linear", "DT", "DD")]["diff"], 7.9165, places=3)
        self.assertLess(paired_hz[("linear", "DT", "DD")]["holm"], 0.001)
        self.assertAlmostEqual(paired_hz[("full", "DT", "DD")]["diff"], 12.2963, places=3)
        self.assertLess(paired_hz[("full", "DT", "DD")]["holm"], 0.001)

        # 3-seed peak-loss ablation (120 fits) & seed-42 gate head CV5/LOSO provenance
        ls = self.data["loss_ablation_3seed"]
        self.assertEqual(ls["counts"]["models"], 120)
        paired_ls = {(p["head"], p["alternative"]): p for p in ls["paired_holm_tests"]}
        self.assertAlmostEqual(paired_ls[("full", "active")]["delta"], 6.0034, places=2)
        self.assertLess(paired_ls[("full", "active")]["holm"], 0.001)
        self.assertAlmostEqual(ls["arm_counts_3seed"]["linear/both"]["n1_mean"], 16.0, places=2)
        self.assertAlmostEqual(ls["arm_counts_3seed"]["full/both"]["early_mean"], 7.33, places=2)
        self.assertAlmostEqual(ls["gate_heads_seed42_cv5"]["linear"]["H_a005"], 81.7558, places=2)
        self.assertAlmostEqual(ls["gate_heads_seed42_loso"]["linear"]["H_a005"], 80.5583, places=2)
        self.assertAlmostEqual(ls["gate_heads_seed42_loso"]["full"]["H_a005"], 74.2924, places=2)
        lin_full_pair = next(p for p in ls["gate_heads_seed42_cv5_pairs"] if p["a"] == "linear" and p["b"] == "full")
        self.assertAlmostEqual(lin_full_pair["holm"], 0.8719, places=3)

    def test_05_matched_serial_controls_and_judge_swap(self) -> None:
        ctrl = self.data["matched_serial_controls"]
        self.assertTrue(ctrl["complete"])
        self.assertEqual(ctrl["workers"], 1)
        self.assertEqual(ctrl["serial_audit"]["episodes"], 4448)
        self.assertEqual(ctrl["serial_audit"]["overlaps"], 0)
        self.assertEqual(ctrl["serial_audit"]["maximum_in_flight"], 1)
        self.assertAlmostEqual(ctrl["utterance_delay_quantiles_s"]["median"], 1.7785, places=2)
        self.assertAlmostEqual(ctrl["utterance_delay_quantiles_s"]["p90"], 2.6927, places=2)
        self.assertEqual(ctrl["dev_fold_n0n4_intrusions"]["acoustic_waittime"]["4"]["min"], 39)
        self.assertEqual(ctrl["dev_fold_n0n4_intrusions"]["wald_sprt"]["4"]["min"], 12)
        self.assertEqual(ctrl["dev_fold_n0n4_intrusions"]["sliding_memory"]["3"]["min"], 12)
        self.assertEqual(ctrl["policy_summary_unconstrained"]["wald_sprt"]["calls"], 1649)
        self.assertEqual(ctrl["policy_summary_unconstrained"]["sliding_memory"]["calls"], 2384)
        self.assertAlmostEqual(ctrl["policy_summary_unconstrained"]["wald_sprt"]["judge_holm_mc"], 0.6407, places=3)

        swap = ctrl["judge_swap"]
        # Under <=5% dev N0/N4 cap, all four policies select analytical silence (0.0% H)
        for pol, metrics in swap["frozen_primary_capped"].items():
            self.assertEqual(metrics["H"], 0.0, f"Expected 0.0 H under 5% cap for {pol}")
            self.assertEqual(metrics["R"], 100.0)

        # Unconstrained: Sequential (53.6) > Sliding (44.8), preserved under full Gemini swap
        self.assertEqual(swap["agreement_all"]["unique"]["n"], 560)
        self.assertEqual(swap["agreement_all"]["unique"]["agree"], 508)
        self.assertAlmostEqual(swap["agreement_all"]["unique"]["kappa"], 0.734, places=2)
        for pol in ("acoustic_waittime", "selective_speakprob", "wald_sprt", "sliding_memory"):
            self.assertEqual(
                swap["frozen_unconstrained_gemini"][pol]["H"],
                swap["reselected_unconstrained_gemini"][pol]["H"],
                f"Fold selection drifted under Gemini swap on {pol}",
            )

    def test_06_dual_clock_rechecks_and_mechanistic_probes(self) -> None:
        dc = self.data["dual_clock_and_serial_recheck"]
        self.assertEqual(dc["backfilled_primary_review_count"], 26)
        pb = dc["playback_clock_summary"]
        # Under strict playback-onset clock, Claude (88.8), Fixed+32B (80.1), and 32B (74.2) all beat Gemini-Live (65.2)
        self.assertGreater(pb["seic_claude"]["H"], pb["gemini_live"]["H"] + 20.0)
        self.assertGreater(pb["seic_gate_32b"]["H"], pb["gemini_live"]["H"] + 14.0)
        self.assertGreater(pb["seic_32b"]["H"], pb["gemini_live"]["H"] + 8.0)

        # Serial two-check lower bound affects only 1/278 credited episode (R100)
        rc = dc["serial_recheck_bound"]
        self.assertEqual(rc["paired_first_rechecks"], 100)
        self.assertEqual(rc["commit_total"], 57)
        self.assertEqual(rc["credited_exceeding_D_under_B"], 1)
        self.assertAlmostEqual(rc["r100_example"]["serial_bound_B_s"], 38.4992, places=2)
        self.assertAlmostEqual(rc["r100_example"]["deadline_D_s"], 34.392, places=2)
        self.assertTrue(rc["r100_example"]["exceeds_deadline_under_B"])

        # Addressee cue counterfactual probe (86 questions, 76/86 AI->Deskmate reversals, 0/86 Teacher->Classmate)
        mech = self.data["mechanistic_cues_and_traces"]
        cue = mech["addressee_cue_probe"]
        self.assertEqual(len(cue["pairs"]), 86)
        ai_desk_rev = sum(1 for p in cue["pairs"] if p["ai"] > 0 and p["desk"] < 0)
        tea_stu_rev = sum(1 for p in cue["pairs"] if p["teacher"] > 0 and p["student"] < 0)
        self.assertEqual(ai_desk_rev, 76)
        self.assertEqual(tea_stu_rev, 0)

        # Boundary-aligned frozen duplex probe: all 60 quiet N1 post-boundary means stay < 0
        dup = mech["boundary_aligned_duplex"]
        self.assertEqual(dup["n_ticks"], 9533)
        self.assertTrue(all(x < 0 for x in dup["traces"]["N1_quiet"]["mean"]))


if __name__ == "__main__":
    unittest.main()
