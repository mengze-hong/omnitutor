import csv
import io
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile
import unittest
import warnings
from contextlib import ExitStack
from unittest.mock import patch

from aiohttp.test_utils import TestClient, TestServer
from aiohttp.web import NotAppKeyWarning

import audit_server as audit


CLIPS = {x["gold"]["interaction_type"]: x for x in json.loads(
    (audit.DATA_DIR / "iaa_items.json").read_text()
)}
TIMES = {
    "N0": {},
    "N1": {"error_step_finished_s": 0},
    "N2": {"error_step_finished_s": 4, "self_correction_onset_s": 7},
    "N3": {"question_completion_s": 8},
    "N4": {},
    "N5": {"question_completion_s": CLIPS["N5"]["duration_s"]},
}
ADMIN = {"X-Admin-Code": "test-admin"}


class AnnotationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        resources = ExitStack()
        self.addCleanup(resources.close)
        directory = Path(resources.enter_context(tempfile.TemporaryDirectory()))
        shutil.copyfile(audit.DATA_DIR / "iaa_items.json", directory / "iaa_items.json")
        resources.enter_context(patch.multiple(audit, DATA_DIR=directory, DB_PATH=directory / "audit.db"))
        resources.enter_context(patch.dict(os.environ, {
            "OMNITUTOR_AUDIT_ADMIN_CODE": "test-admin",
            "OMNITUTOR_AUDIT_JUDGE_CODE": "test-judge",
            "OMNITUTOR_AUDIT_OPEN_JUDGE": "0",
        }))
        with sqlite3.connect(audit.DB_PATH) as db:
            db.execute("""
                CREATE TABLE iaa_annotations (
                    annotator TEXT NOT NULL, item_id TEXT NOT NULL, recording_id TEXT NOT NULL,
                    regime TEXT NOT NULL, key_time_s REAL, clarity TEXT NOT NULL,
                    notes TEXT DEFAULT '', elapsed_s REAL DEFAULT 0, updated_at REAL NOT NULL,
                    PRIMARY KEY (annotator, item_id)
                )
            """)
            clip = CLIPS["N2"]
            db.execute("INSERT INTO iaa_annotations VALUES (?,?,?,?,?,?,?,?,?)", (
                "legacy", clip["item_id"], clip["recording_id"], "N2", 7.5, "defective", "old", 5, 1,
            ))
        self.client = await self.start_client()

    async def start_client(self, **options):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", NotAppKeyWarning)
            app = audit.create_app("test-participant", **options)
        self.addCleanup(app["db"].close)
        client = TestClient(TestServer(app))
        await client.start_server()
        self.addAsyncCleanup(client.close)
        return client

    async def submit(self, regime, *, clip=None, name="tester", expected=200, **fields):
        clip = clip or CLIPS[regime]
        response = await self.client.post("/api/iaa/submit", json={
            "annotator": name, "item_id": clip["item_id"], "regime": regime, **fields,
        })
        result = await response.json()
        self.assertEqual(response.status, expected, result)
        return result

    async def item(self, clip, name="tester"):
        response = await self.client.get("/api/iaa/items", params={"annotator": name})
        self.assertEqual(response.status, 200)
        return next(x for x in (await response.json())["items"] if x["item_id"] == clip["item_id"])

    async def test_all_types_save_reload_switch_and_progress(self):
        for regime, times in TIMES.items():
            clip = CLIPS[regime]
            with self.subTest(regime=regime):
                before = await self.item(clip)
                self.assertIsNone(before["duration_s"])
                result = await self.client.post("/api/human_baseline/submit", json={
                    "annotator": "tester", "item_id": clip["item_id"], "spoke": regime == "N1",
                    "t_speak_s": 2.5, "utterance": "确认一下" if regime == "N1" else "",
                })
                self.assertEqual(result.status, 200)
                await self.submit(regime, **times)
                after = await self.item(clip)
                sub = after["iaa_sub"]
                self.assertEqual(sub["temporal_schema_version"], 2)
                self.assertIsNone(sub["key_time_s"])
                self.assertEqual(sub["regime"], regime)
                self.assertEqual(after["duration_s"], clip["duration_s"])
                for field in audit.TEMPORAL_GOLD_FIELDS:
                    self.assertEqual(sub[field], times.get(field))
                self.assertEqual(after["done_count"], before["done_count"] + 1)
                self.assertEqual(after["hb_sub"]["t_speak_s"], 2.5 if regime == "N1" else None)

        result = await self.client.get("/api/export?format=csv&table=human_baseline", headers=ADMIN)
        self.assertEqual(len(list(csv.DictReader(io.StringIO(await result.text())))), len(TIMES))
        clip = CLIPS["N2"]
        before = await self.item(clip)
        await self.submit("N3", clip=clip, question_completion_s=0)
        switched = await self.item(clip)
        self.assertEqual(switched["done_count"], before["done_count"])
        self.assertEqual(switched["hb_sub"], before["hb_sub"])
        self.assertEqual(switched["iaa_sub"]["question_completion_s"], 0)
        self.assertIsNone(switched["iaa_sub"]["error_step_finished_s"])
        self.assertIsNone(switched["iaa_sub"]["self_correction_onset_s"])
        await self.submit("N4", clip=clip)
        self.assertIsNone((await self.item(clip))["iaa_sub"]["question_completion_s"])

    async def test_invalid_and_incompatible_values_do_not_change_saved_row(self):
        await self.submit("N2", **TIMES["N2"])
        before = await self.item(CLIPS["N2"])
        for value in (-0.001, "invalid", True, [], "NaN", "inf", CLIPS["N2"]["duration_s"] + 0.001, 8):
            with self.subTest(value=value):
                await self.submit("N2", error_step_finished_s=value, self_correction_onset_s=7, expected=400)
        await self.submit("N2", error_step_finished_s=4, expected=400)
        await self.submit("N2", **TIMES["N2"], question_completion_s=4, expected=400)
        await self.submit("N1", key_time_s=1, expected=400)
        await self.submit("N0", question_completion_s=2, expected=400)
        self.assertEqual(await self.item(CLIPS["N2"]), before)
        await self.submit("N2", error_step_finished_s=0, self_correction_onset_s=0)

    async def test_legacy_migration_is_idempotent_and_preserves_history(self):
        clip = CLIPS["N2"]
        before = await self.item(clip, "legacy")
        old = before["iaa_sub"]
        self.assertEqual(old["temporal_schema_version"], 1)
        self.assertEqual((old["key_time_s"], old["notes"], old["updated_at"]), (7.5, "old", 1))
        self.assertTrue(all(old[field] is None for field in audit.TEMPORAL_GOLD_FIELDS))
        reopened = audit.init_db()
        reopened.close()
        self.assertEqual(await self.item(clip, "legacy"), before)
        await self.submit("N2", name="legacy", **TIMES["N2"])
        after = await self.item(clip, "legacy")
        self.assertEqual(after["done_count"], before["done_count"])
        self.assertEqual(after["iaa_sub"]["temporal_schema_version"], 2)
        self.assertEqual(after["iaa_sub"]["key_time_s"], 7.5)
        self.assertEqual(after["iaa_sub"]["self_correction_onset_s"], 7)
        log = json.loads((audit.DATA_DIR / "iaa_log.jsonl").read_text())
        self.assertEqual(log["temporal_schema_version"], 2)
        self.assertEqual(log["error_step_finished_s"], 4)

    async def test_statistical_json_and_raw_csv_exports(self):
        for regime, times in TIMES.items():
            await self.submit(regime, **times, clarity="borderline")
            other_times = times if regime != "N2" else {
                "error_step_finished_s": 5, "self_correction_onset_s": 6,
            }
            if regime == "N3":
                await self.submit("N5", clip=CLIPS["N3"], name="second", **other_times)
            else:
                await self.submit(regime, name="second", **other_times)
        response = await self.client.get("/api/export", headers=ADMIN)
        self.assertEqual(response.status, 200)
        result = await response.json()
        rows = result["metrics"]["iaa_pairwise"]
        pair = next(r for r in rows if r["pair"] == "second vs tester")
        self.assertEqual(pair["six_way"]["agree_n"], 5)
        self.assertEqual(pair["temporal"]["type_mismatch_n"], 1)
        measures = pair["temporal"]["measures"]
        self.assertEqual(measures["error_step_finished_s"]["valid_n"], 2)
        self.assertEqual(measures["error_step_finished_s"]["mae_s"], 0.5)
        self.assertEqual(measures["self_correction_onset_s"]["mae_s"], 1)
        self.assertEqual(measures["self_correction_latency_s"]["mae_s"], 2)
        self.assertEqual(measures["question_completion_s"]["type_mismatch_n"], 1)
        self.assertEqual(measures["question_completion_s"]["valid_n"], 1)
        by_name = {r["annotator"]: r for r in result["metrics"]["iaa_vs_gold"]}
        legacy = by_name["legacy"]
        self.assertEqual(legacy["six_way"]["agree_n"], 1)
        self.assertEqual(legacy["temporal"]["measures"]["self_correction_latency_s"]["legacy_n"], 1)
        self.assertIsNone(legacy["temporal"]["measures"]["self_correction_latency_s"]["mae_s"])
        self.assertEqual(legacy["recording_quality"]["defect_flagged"], 1)
        self.assertEqual(legacy["boundary_clarity"]["unrated"], 1)
        tester = by_name["tester"]
        self.assertEqual(tester["boundary_clarity"]["borderline"], 6)
        gold = CLIPS["N2"]["gold"]
        latency_deviation = abs(3 - (gold["t_f"] - gold["error_step_finished"]))
        self.assertEqual(tester["temporal"]["measures"]["self_correction_latency_s"]["mae_s"],
                         round(latency_deviation, 3))
        response = await self.client.get("/api/export?format=csv&table=iaa", headers=ADMIN)
        self.assertEqual(response.status, 200)
        rows = list(csv.DictReader(io.StringIO(await response.text())))
        self.assertEqual(len(rows), 13)
        self.assertEqual(next(r for r in rows if r["annotator"] == "legacy")["key_time_s"], "7.5")
        self.assertIn("question_completion_s", rows[0])

    async def test_blind_participant_without_review_pool(self):
        proxy = {"X-Forwarded-For": "192.0.2.12"}
        unauthenticated = await self.client.get("/api/iaa/items", headers=proxy)
        self.assertEqual(unauthenticated.status, 401)
        participant = proxy | {"X-Access-Code": "test-participant"}
        response = await self.client.get("/api/iaa/items?annotator=legacy", headers=participant)
        self.assertEqual(response.status, 200)
        data = await response.text()
        for forbidden in ('"gold"', '"interaction_type"', '"t_s"', '"t_f"', '"t_q"',
                          '"error_step_finished"', '"question_start_t_q"', '"reference_answer"'):
            self.assertNotIn(forbidden, data)
        for path in ("/api/metrics", "/api/export", "/api/metrics?admin=wrong-admin"):
            response = await self.client.get(path, headers=participant)
            self.assertEqual(response.status, 403, path)
        self.assertEqual((await self.client.get("/data/iaa_items.json", headers=participant)).status, 404)
        health = await self.client.get("/healthz")
        self.assertEqual(await health.json(), {"ok": True, "iaa_items": 352})
        with patch.dict(os.environ, {"OMNITUTOR_AUDIT_OPEN_JUDGE": "1"}):
            status = await self.client.get("/api/auth_status", headers=ADMIN)
        self.assertFalse((await status.json())["can_review_judge"])
        paths = {route.resource.canonical for route in self.client.app.router.routes()}
        self.assertFalse(any(path.startswith("/api/judge/") for path in paths))
        login = await self.client.post("/api/login", headers=proxy, json={"code": "test-judge"})
        self.assertEqual(login.status, 401)
        export = await self.client.get("/api/export", headers=ADMIN)
        payload = await export.json()
        self.assertNotIn("judge_audits", payload)
        self.assertNotIn("judge_summary", payload["metrics"])
        self.assertNotIn("judge_pool", payload["metrics"]["totals"])
        self.assertNotIn("judge_submissions", payload["metrics"]["totals"])
        csv_export = await self.client.get("/api/export?format=csv&table=judge", headers=ADMIN)
        self.assertEqual(csv_export.status, 400)

    async def test_blind_review_with_supplied_item(self):
        client = await self.start_client(judge_items=[{
            "item_id": "test-review", "order": 1, "recording_id": "test-recording",
            "media_url": "media/test.mp4", "duration_s": 10, "subject": "mathematics",
            "recording_mode": "screen_recording", "problem_text": "1 + 1?",
            "history_messages": [], "reply_turns": [{"emit_t_s": 5, "text": "2"}],
            "reference_answer": "2", "gold_interaction_type": "N3",
            "hidden": {"system_label": "test", "pool": "test", "judge_pass": True},
        }])
        proxy = {"X-Forwarded-For": "192.0.2.12"}
        participant = proxy | {"X-Access-Code": "test-participant"}
        self.assertEqual((await client.get("/api/judge/items", headers=participant)).status, 403)
        self.assertEqual((await client.post("/api/judge/submit", headers=participant, json={})).status, 403)

        login = await client.post("/api/login", headers=proxy, json={"code": "test-judge"})
        self.assertEqual(login.status, 200)
        self.assertIn("ot_audit_judge", login.cookies)
        self.assertEqual((await client.get("/api/metrics", headers=proxy)).status, 403)
        response = await client.get("/api/judge/items?annotator=reviewer", headers=proxy)
        self.assertEqual(response.status, 200)
        items = (await response.json())["items"]
        self.assertEqual(len(items), 1)
        item = items[0]
        self.assertIn("reference_answer", item)
        self.assertIn("gold_interaction_type", item)
        self.assertNotIn("hidden", item)
        response = await client.post("/api/judge/submit", headers=proxy, json={
            "annotator": "reviewer", "item_id": item["item_id"], "c_acc": True,
            "c_grd": True, "c_ped": False, "overall_pass": False,
        })
        self.assertEqual(response.status, 200)
        reloaded = await client.get("/api/judge/items?annotator=reviewer", headers=proxy)
        self.assertEqual((await reloaded.json())["items"][0]["my_submission"]["c_ped"], 0)
        report = await client.get("/api/metrics", headers=proxy | ADMIN)
        self.assertEqual((await report.json())["totals"]["judge_submissions"], 1)
        export = await client.get("/api/export?format=csv&table=judge", headers=proxy | ADMIN)
        self.assertEqual(list(csv.DictReader(io.StringIO(await export.text())))[0]["item_id"], "test-review")
        # The default app must ignore reviews even when sharing a database.
        public = await self.client.get("/api/export", headers=ADMIN)
        self.assertNotIn("judge_audits", await public.json())

    def test_missing_invalid_and_not_applicable_temporal_denominators(self):
        first = {"regime": "N2", "error_step_finished_s": 0, "self_correction_onset_s": 4}
        missing = {"regime": "N2", "error_step_finished_s": 0}
        invalid = {"regime": "N2", "error_step_finished_s": 1, "self_correction_onset_s": 0}
        report = audit.compare_timestamps([
            (first, missing, 10), (first, invalid, 10), ({"regime": "N4"}, {"regime": "N0"}, 10),
        ])
        self.assertEqual(report["type_mismatch_n"], 1)
        onset = report["measures"]["self_correction_onset_s"]
        self.assertEqual((onset["missing_n"], onset["valid_n"]), (1, 1))
        latency = report["measures"]["self_correction_latency_s"]
        self.assertEqual((latency["eligible_n"], latency["valid_n"], latency["invalid_n"],
                          latency["missing_n"], latency["not_applicable_n"]), (2, 0, 1, 1, 1))
        self.assertIsNone(latency["median_abs_deviation_s"])
