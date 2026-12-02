"""Synthetic-only tests; no private sessions, identities or audio fixtures."""

import copy
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v2_private_eval_ingest import (KINDS, connected_groups, identities, incident_counts,
                                    prepare, stratified_split, write_frozen)


def row(i, contributor=None, duration=60, kind="warning", answer="no", **metadata):
    report = {"sessionId": f"session-{i}", "contributor": contributor or f"person-{i}", **metadata,
              "incidents": [{"kind": kind, "claim": {"answer": answer}}]}
    return {"id": f"report-{i:03}", "sessionId": report["sessionId"], "durationS": duration,
            "identities": identities(report), "incidentCounts": incident_counts(report),
            "trainingConsented": True}


class SplitTests(unittest.TestCase):
    def assert_isolated(self, rows, split):
        sides = [set(split[k]) for k in ("field-dev-v2", "field-eval-v2")]
        self.assertFalse(sides[0] & sides[1])
        self.assertEqual(sides[0] | sides[1], {r["id"] for r in rows})
        tokens = [{t for r in rows if r["id"] in side for t in r["identities"]} for side in sides]
        self.assertFalse(tokens[0] & tokens[1])

    def test_exact_half_and_order_independent_reproducibility(self):
        rows = [row(i, duration=30 + i * 5, kind=KINDS[i % len(KINDS)]) for i in range(16)]
        split = stratified_split(rows, attempts=8)
        self.assertEqual(split, stratified_split(list(reversed(rows)), attempts=8))
        self.assertEqual(len(split["field-dev-v2"]), 8)
        self.assert_isolated(rows, split)

    def test_transitive_contributor_ip_device_links(self):
        rows = [row(0, "a", ipHash="network-a"), row(1, "b", ipHash="network-a", deviceId="device-a"),
                row(2, "c", deviceId="device-a"), row(3, "c"), *[row(i) for i in range(4, 8)]]
        split = stratified_split(rows, attempts=8)
        side = set(split["field-dev-v2"])
        self.assertTrue(all(r["id"] in side for r in rows[:4]) or all(r["id"] not in side for r in rows[:4]))
        self.assertEqual(len(side), 4)
        self.assert_isolated(rows, split)

    def test_same_session_and_duplicate_audio_cannot_leak(self):
        rows = [row(0, sessionId="same-session"), row(1, sessionId="same-session"), row(2), row(3),
                *[row(i) for i in range(4, 8)]]
        rows[2]["identities"].append("audio:duplicate-hash")
        rows[3]["identities"].append("audio:duplicate-hash")
        split = stratified_split(rows, attempts=8)
        self.assert_isolated(rows, split)
        groups = connected_groups(rows)
        self.assertEqual(sorted(map(len, groups)), [1, 1, 1, 1, 2, 2])

    def test_nearest_feasible_half_preserves_large_contributor(self):
        rows = [row(i, "large") for i in range(7)] + [row(i, "small") for i in range(7, 10)]
        split = stratified_split(rows, attempts=4)
        self.assertEqual(len(split["field-dev-v2"]), 3)
        self.assert_isolated(rows, split)

    def test_balances_minutes_incident_types_and_warning_claims(self):
        # Paired independent contributors permit an exactly balanced partition.
        rows = [row(i, duration=30 * (1 + i // 2), kind=KINDS[(i // 2) % len(KINDS)],
                    answer=("yes", "no", "unsure", "skipped")[(i // 2) % 4]) for i in range(16)]
        split = stratified_split(rows, attempts=16)
        self.assertEqual(split["stats"]["field-dev-v2"], split["stats"]["field-eval-v2"])
        self.assert_isolated(rows, split)

    def test_missing_identity_or_unsplittable_component_fail_closed(self):
        missing = row(0)
        missing["identities"] = identities({"sessionId": "only-session"})
        for rows in ([missing, row(1)], [row(0, "only-person"), row(1, "only-person")], [], [row(0), row(0)]):
            with self.assertRaises(ValueError):
                stratified_split(rows, attempts=4)
        with self.assertRaises(ValueError):
            stratified_split([row(0), row(1)], attempts=0)

    def test_coverage_does_not_invent_ip_device_or_speaker_verification(self):
        split = stratified_split([row(0), row(1)], attempts=4)
        self.assertEqual(split["identityCoverageReports"], {"contributor": 2, "session": 2, "ip": 0, "device": 0})
        self.assertIn("unverified", split["isolation"])

    def test_training_eligibility_requires_dev_and_training_consent(self):
        rows = [row(i) for i in range(6)]
        rows[0]["trainingConsented"] = False
        rows[1]["trainingConsented"] = False
        split = stratified_split(rows, attempts=4)
        eligible = set(split["trainingEligibleSessionIds"])
        self.assertTrue(eligible <= set(split["field-dev-v2"]))
        self.assertFalse(eligible & {rows[0]["id"], rows[1]["id"]})
        self.assertFalse(eligible & set(split["field-eval-v2"]))

    def test_claim_counts_do_not_treat_controls_as_denied_warnings(self):
        counts = incident_counts({"incidents": [
            {"kind": "warning", "claim": {"answer": "no"}},
            {"kind": "warning", "claim": {"answer": "yes"}},
            {"kind": "unflagged_sample", "claim": {"answer": "no"}},
            {"kind": "false_warning", "claim": {"answer": "no"}},
        ]})
        self.assertEqual((counts["warning"], counts["user_denied"], counts["confirmed"]), (2, 1, 1))

    def test_device_model_user_agent_and_app_source_do_not_merge_people(self):
        self.assertEqual(identities({"deviceModel": "common-model", "userAgent": "common-agent", "source": "web"}), [])

    def test_frozen_artifacts_are_idempotent_but_cannot_be_replaced(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "split.json"
            value = {"field-eval-v2": ["synthetic-id"]}
            write_frozen(path, value)
            write_frozen(path, copy.deepcopy(value))
            with self.assertRaises(ValueError):
                write_frozen(path, {"field-eval-v2": ["different-id"]})
            self.assertEqual(json.loads(path.read_text()), value)


class IngestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.help = self.root / "help"
        self.help.mkdir()
        self.juz = self.root / "juz"
        self.juz.mkdir()
        for i in range(1, 14):
            (self.juz / f"juzu-{i}.m4a").write_bytes(b"synthetic-source")
        (self.juz / "juzu-12b.m4a").write_bytes(b"synthetic-source")
        self.id = "00000000-0000-4000-8000-000000000001"
        self.deleted = "00000000-0000-4000-8000-000000000002"
        buf = io.BytesIO()
        with wave.open(buf, "wb") as audio:
            audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            audio.writeframes(b"\x00\x00" * 160)
        wav = buf.getvalue()
        date = "2026-01-01T00:00:00Z"
        report = {
            "schema": "tilawa.report/1", "reportId": self.id, "sessionId": self.id, "createdAt": date,
            "source": "synthetic-test", "contributor": "synthetic-person",
            "engine": {"sdkVersion": "test", "modelId": "test", "modelVersion": "test",
                       "modelSha256": None, "referenceVersion": "test", "eventSchema": 1},
            "session": {"mode": "free", "passage": None, "policy": {}, "startedAt": date, "vad": False},
            "audio": {"format": "pcm_s16le", "sampleRate": 16000, "channels": 1, "startMs": 0,
                      "durationMs": 10, "sha256": hashlib.sha256(wav).hexdigest(),
                      "requested": {"startMs": 0, "endMs": 10}, "truncatedStart": False, "truncatedEnd": False},
            "incidents": [], "observations": {"events": []},
            "consent": {"policy": "test", "version": "1", "send": True, "training": False, "publicDataset": False},
        }
        for report_id in (self.id, self.deleted):
            folder = self.help / "reports" / report_id
            folder.mkdir(parents=True)
            (folder / "report.json").write_text(json.dumps(report))
            (folder / "audio.wav").write_bytes(wav)
        events = [{"event": "received", "reportId": self.id, "ipHash": "synthetic-network"},
                  {"event": "received", "reportId": self.deleted}, {"event": "deleted", "reportId": self.deleted}]
        (self.help / "index.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))

    @patch("v2_private_eval_ingest.probe", return_value=60)
    def test_live_snapshot_excludes_deleted_and_preserves_consent_and_index_identity(self, _probe):
        payload, uploads = prepare(self.help, self.juz)
        self.assertEqual(len(payload["sessions"]), 1)
        session = payload["sessions"][0]
        self.assertFalse(session["trainingConsented"])
        self.assertTrue(any(t.startswith("ip:") for t in session["identities"]))
        self.assertFalse(any(self.deleted in remote for _, remote in uploads))
        self.assertEqual(len(payload["recordings"]), 14)
        self.assertEqual(len(payload["sourceFingerprint"]), 64)

    @patch("v2_private_eval_ingest.probe", return_value=60)
    def test_partial_live_pull_fails_instead_of_reducing_inventory(self, _probe):
        (self.help / "reports" / self.id / "audio.wav").unlink()
        with self.assertRaises(FileNotFoundError):
            prepare(self.help, self.juz)

    @patch("v2_private_eval_ingest.probe", return_value=60)
    def test_corrupted_audio_or_receipt_fails_integrity_validation(self, _probe):
        folder = self.help / "reports" / self.id
        (folder / "receipt.json").write_text(json.dumps({"jsonSha256": "wrong", "audioSha256": "wrong"}))
        with self.assertRaisesRegex(ValueError, "Receipt integrity"):
            prepare(self.help, self.juz)
        (folder / "receipt.json").unlink()
        with (folder / "audio.wav").open("ab") as f:
            f.write(b"corruption")
        with self.assertRaisesRegex(ValueError, "Invalid private report"):
            prepare(self.help, self.juz)


if __name__ == "__main__":
    unittest.main()
