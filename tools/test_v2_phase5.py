"""Phase 5 harness tests. No network, no Modal, no holdout data: synthetic records + the tiny-v2 fixture only.

    python3 -m unittest tools/test_v2_phase5.py
"""
import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "modal")]
import v2_phase5_eval as ev  # noqa: E402
import v2_phase5_scorecard as sc  # noqa: E402

TINY = ROOT / "packages/sdk/test/fixtures/tiny-v2"
REF = json.loads((ROOT / "packages/core/assets/ref-v3.json").read_text())
TOKENS = json.loads((TINY / "manifest.json").read_text())["tokens"]
HAS_REPLAY = subprocess.run(["git", "cat-file", "-e", f"HEAD:{ev.REPLAY}"], cwd=ROOT, capture_output=True).returncode == 0


class Guard(unittest.TestCase):
    def test_workers_need_both_flags_locally(self):
        self.assertFalse(ev.workers_enabled(["modal", "run", "x.py"], local=True))
        self.assertFalse(ev.workers_enabled(["--execute"], local=True))
        self.assertFalse(ev.workers_enabled(["--confirm-frozen-pass"], local=True))
        self.assertTrue(ev.workers_enabled(["--execute", "--confirm-frozen-pass"], local=True))
        self.assertTrue(ev.workers_enabled([], local=False))  # inside the container

    def test_guard_fails_closed(self):
        self.assertFalse(ev.guard(False, False))
        self.assertTrue(ev.guard(True, True))
        for half in ((True, False), (False, True)):
            with self.assertRaises(SystemExit):
                ev.guard(*half)

    def test_entrypoint_refuses_before_any_planning_or_compute(self):
        # A bogus SHA would raise ValueError in plan(); SystemExit proves the guard ran first.
        with self.assertRaisesRegex(SystemExit, "BOTH --execute and --confirm-frozen-pass"):
            ev._modal_main(frozen_sha="bogus", models="x", execute=True)

    def test_no_workers_registered_on_import(self):
        self.assertTrue(ev.modal is None or not ev.EXECUTE)

    def test_ledger_one_shot(self):
        ev.check_ledger([])
        prior = [{"runId": "p5-a", "status": "started"}]
        with self.assertRaisesRegex(SystemExit, "already attempted"):
            ev.check_ledger(prior)
        with self.assertRaises(SystemExit):
            ev.check_ledger(prior, "  ")
        ev.check_ledger(prior, "user approved rerun after OOM")

    def test_frozen_commit_validation(self):
        with self.assertRaises(ValueError):
            ev.frozen_commit("abc123")
        parent = "22f9e4cb49a9bb9f0eff5137686083db61bf4679"  # Phase 4 merge, predates the replay script
        with self.assertRaisesRegex(ValueError, "lacks"):
            ev.frozen_commit(parent)

    @unittest.skipUnless(HAS_REPLAY, "HEAD predates tools/v2_phase5_replay.mjs")
    def test_dry_run_plan_hashes_everything_and_starts_nothing(self):
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        p = ev.plan(head, "full-c16=/v2-runs/full/onnx-c16-int8,lite-c16=/v2-runs/lite/onnx-c16-int8", run_id="p5-test")
        self.assertTrue(p["dryRun"])
        self.assertFalse(p["asrRequested"])
        self.assertFalse(p["workersRegistered"])
        self.assertFalse(p["computeStarted"])
        p_asr = ev.plan(head, "full-c16=/v2-runs/full/onnx-c16-int8", run_id="p5-test-asr", asr=True)
        self.assertTrue(p_asr["asrRequested"])
        self.assertFalse(p_asr["workersRegistered"])
        self.assertFalse(p_asr["computeStarted"])
        for k in ("engineArchiveSha256", "refV3Sha256", "tree"):
            self.assertRegex(p["frozen"][k], r"^[0-9a-f]{40,64}$")
        self.assertEqual(p["frozen"]["engineArchiveSha256"], ev.frozen_commit(head)["engineArchiveSha256"])  # deterministic
        self.assertEqual(set(p["suites"]), set(ev.SUITES))
        self.assertEqual(p["output"], "/phase5-frozen/p5-test/")
        with self.assertRaises(ValueError):
            ev.plan(head, "full-c16=/x", run_id="../escape")
        with self.assertRaises(ValueError):
            ev.plan(head, "full-c16=/x", suites="juz-1-13,field-dev-v2")


def job(ident, split, seconds=60.0):
    return {"id": ident, "split": split, "durationS": seconds, "suite": "help-v2"}


class FieldEvalSplit(unittest.TestCase):
    split = {"field-dev-v2": ["d1", "d2"], "field-eval-v2": ["e1", "e2"]}

    def test_only_field_eval_v2_and_none_of_dev(self):
        jobs = ev.field_eval_jobs([job("d1", "field-dev-v2"), job("e1", "field-eval-v2"),
                                   job("d2", "field-dev-v2"), job("e2", "field-eval-v2")], self.split)
        self.assertEqual([j["id"] for j in jobs], ["e1", "e2"])
        self.assertTrue(all(j["suite"] == "field-eval-v2" and j["split"] == "field-eval-v2" for j in jobs))
        self.assertFalse({j["id"] for j in jobs} & set(self.split["field-dev-v2"]))

    def test_contamination_is_an_error(self):
        cases = [
            [job("d1", "field-eval-v2"), job("e1", "field-eval-v2"), job("e2", "field-eval-v2")],  # dev labelled eval
            [job("e1", "field-dev-v2"), job("e2", "field-eval-v2")],  # eval labelled dev
            [job("e1", None), job("e2", "field-eval-v2")],  # unlabelled
            [job("e1", "field-eval-v2")],  # a frozen eval session went missing
            [job("e1", "field-eval-v2"), job("e2", "field-eval-v2"), job("x9", "field-eval-v2")],  # unknown session
        ]
        for jobs in cases:
            with self.assertRaises(ValueError, msg=jobs):
                ev.field_eval_jobs(jobs, self.split)
        with self.assertRaisesRegex(ValueError, "overlaps"):
            ev.field_eval_jobs([], {"field-dev-v2": ["a"], "field-eval-v2": ["a"]})

    def test_expected_counts_and_minutes(self):
        jobs = [job(f"e{i}", "field-eval-v2", 174.2 * 60 / 84) for i in range(84)]
        self.assertEqual(ev.check_expected("field-eval-v2", jobs)["items"], 84)
        with self.assertRaisesRegex(ValueError, "changed since the freeze"):
            ev.check_expected("field-eval-v2", jobs[:-1])
        with self.assertRaises(ValueError):
            ev.check_expected("field-eval-v2", [j | {"durationS": 1} for j in jobs])


class Models(unittest.TestCase):
    def test_runtime_contract_rejects_manifest_and_graph_disagreement(self):
        for mutate in (
            lambda m: m.update(frameMs=20),
            lambda m: m.update(shift=16),
            lambda m: m["heads"]["inter1_log_probs"].update(frameMs=20),
            lambda m: m["heads"]["gem"].update(kind="log_probs"),
            lambda m: m["fbank"].update(highFreq=0),
            lambda m: m["heads"].pop("conf"),
            lambda m: m["states"][0].update(dtype="int64"),
            lambda m: m["states"][0].update(name="wrong_cache"),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp) / "m"
                shutil.copytree(TINY, d)
                manifest = json.loads((d / "manifest.json").read_text())
                mutate(manifest)
                (d / "manifest.json").write_text(json.dumps(manifest))
                with self.assertRaises(ValueError):
                    ev.validate_model(d, "full-c16", require_int8=False)

    def test_parse(self):
        self.assertEqual(ev.parse_models("full-c16=/a, lite-c24=/b"), {"full-c16": "/a", "lite-c24": "/b"})
        for bad in ("", "full=/a", "full-c32=/a", "full-c16=", "full-c16=/a,full-c16=/b"):
            with self.assertRaises(ValueError, msg=bad):
                ev.parse_models(bad)

    def test_validate_tiny_v2(self):
        m = ev.validate_model(TINY, "full-c16", require_int8=False)
        self.assertEqual((m["tier"], m["variant"], m["hopMs"], m["lookaheadMs"], m["bytes"]), ("full", "c16", 320, 130, 39642))
        self.assertEqual(m["onnxSha256"], json.loads((TINY / "manifest.json").read_text())["sha256"])
        with self.assertRaisesRegex(ValueError, "not int8"):
            ev.validate_model(TINY, "full-c16")
        with self.assertRaisesRegex(ValueError, "chunk 16 != 24"):
            ev.validate_model(TINY, "lite-c24", require_int8=False)

    def test_tampered_onnx(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "m"
            shutil.copytree(TINY, d)
            data = bytearray((d / "model.onnx").read_bytes())
            data[-1] ^= 1
            (d / "model.onnx").write_bytes(bytes(data))
            with self.assertRaisesRegex(ValueError, "differ from the manifest"):
                ev.validate_model(d, "full-c16", require_int8=False)


def replay(decoded="", warnings=0, lock=None, at=1000):
    return {"decoded": decoded, "firstLockS": lock, "runtimeMs": 1.0, "durationS": 60,
            "warnings": [{"id": f"w{i}", "timeMs": at, "errorClass": "wrong_word",
                          "location": {"surah": 1, "ayah": 2, "word": 2}} for i in range(warnings)]}


class Metrics(unittest.TestCase):
    keep = ev.atomic(TOKENS)

    def test_atomic_excludes_boundary_and_foreign(self):
        self.assertEqual(len(self.keep), 35)
        self.assertNotIn("|", self.keep)
        self.assertNotIn("~", self.keep)

    def test_prepared_sequence_preserves_repeats_and_learner_truth_is_not_prompt(self):
        jobs = [{"id": "q", "durationS": 1, "refV3": {"canonical": "بa|بa"},
                 "refSpan": {"surah": 1, "fromAyah": 1, "toAyah": 1}},
                {"id": "learner", "durationS": 1, "clean": False,
                 "refSpan": {"surah": 1, "fromAyah": 1, "toAyah": 1}}]
        metrics = ev.replay_metrics(jobs, {"q": replay("بaبa"), "learner": replay("")}, REF, self.keep, True)
        self.assertEqual(metrics["per"]["all"], {"edits": 0, "refTokens": 4, "per": 0})

    def test_per(self):
        ref = ev.ref_phonemes(REF, {"surah": 1, "fromAyah": 1, "toAyah": 2})
        self.assertIn("|", ref)
        e, n = ev.per_counts(ref, ref.replace("|", ""), self.keep)
        self.assertEqual(e, 0)
        sub = ref.replace("ح", "ه", 1)
        self.assertEqual(ev.per_counts(ref, sub, self.keep), (1, n))
        with self.assertRaises(ValueError):
            ev.ref_phonemes(REF, {"surah": 1, "fromAyah": 7, "toAyah": 8})

    def test_replay_metrics(self):
        span = {"surah": 112, "fromAyah": 1, "toAyah": 4}
        truth = ev.ref_phonemes(REF, span)
        jobs = [{"id": "a", "durationS": 60, "refSpan": span, "device": "studio"},
                {"id": "b", "durationS": 60, "refSpan": span, "device": "phone"},
                {"id": "c", "durationS": 180, "clean": False}]
        reps = {"a": replay(truth, 1, 2.0), "b": replay(truth.replace("ق", "ك", 1), 0, 4.0), "c": replay("", 5)}
        m = ev.replay_metrics(jobs, reps, REF, self.keep, clean=True)
        self.assertEqual(m["warnings"], 6)
        self.assertAlmostEqual(m["warningsPer5min"], 6 * 300 / 300)
        self.assertAlmostEqual(m["cleanFw5"], 1 * 300 / 120)
        self.assertEqual(m["per"]["studio"]["per"], 0)
        self.assertEqual(m["per"]["phone"]["edits"], 1)
        self.assertEqual(m["per"]["all"]["refTokens"], 2 * m["per"]["studio"]["refTokens"])
        self.assertEqual(m["firstLockMedianS"], 4.0)

    def test_field_metrics(self):
        report = {"observations": {"events": [{"type": "checker", "id": "orig", "errorClass": "wrong_word",
                                               "location": {"surah": 1, "ayah": 2, "word": 2}}]},
                  "incidents": [{"kind": "warning", "claim": {"answer": "no"}, "eventIds": ["orig"], "startMs": 900, "endMs": 1200},
                                {"kind": "warning", "claim": {"answer": "yes"}, "startMs": 20000, "endMs": 21000},
                                {"kind": "missed_mistake", "startMs": 900, "endMs": 1100}]}
        j = {"id": "e1", "durationS": 60, "clockOffsetMs": 0, "originalReport": report}
        m = ev.field_metrics([j], {"e1": replay("", 1, at=1000)})
        self.assertEqual(m["survivingDenied"], 1)
        self.assertEqual(m["confirmedRecall"], {"hit": 0, "of": 1, "value": 0.0})
        self.assertEqual(m["missedRecall"], {"hit": 1, "of": 1, "value": 1.0})

    def test_scoreboard_mapping(self):
        row = {"metrics": [{"id": "e2e.leadin.precision", "value": 0.95}, {"id": "tracker.clean.within5s", "value": 0.97},
                           {"id": "e2e.stitched.falseWords", "value": None},
                           {"id": "e2e.leadin.wrong_word.recall", "value": 0.9, "display": "90.0% (27/30)"},
                           {"id": "e2e.leadin.wrong_word.falseReds", "value": 1}]}
        self.assertEqual(ev.scoreboard_metrics(row), {"mem.precision": 0.95, "tracker.within5s": 0.97,
                                                      "subs.caught": 27, "subs.total": 30, "subs.falseReds": 1})
        direct = {"metrics": [{"id": "subs.falseReds", "value": 2}]}
        self.assertEqual(ev.scoreboard_metrics(direct), {"subs.falseReds": 2})

    def test_bench_blockers_unblocked_for_ref_v3(self):
        read = lambda f: (ROOT / f).read_text()  # noqa: E731
        self.assertEqual(ev.bench_blockers(read), {})
        self.assertEqual(set(ev.bench_blockers(lambda f: "ref-v2.json")), {"scoreboard", "lab-exam"})
        self.assertEqual(ev.bench_blockers(lambda f: "ref-v3.json"), {})

    def test_juz_asr_triage_is_label_blind_and_calibrates(self):
        import wave
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            triage = root / "phase5-frozen/run1/triage/full-c16/juz-1-13"
            wav_path = root / "juz-1-13/juzu-1.wav"
            wav_path.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(wav_path), "wb") as w:
                w.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                w.writeframes(b"\x00\x00" * 32000)
            clip_rel = "clips/juz-1-13.juzu-1.full-c16.0000.wav"
            clip_dst = triage / clip_rel
            ev.p0.clip_audio(wav_path, clip_dst, 0.0, 1.0)
            clip_sha = ev.p0.digest(clip_dst)
            warn = {"id": "w0", "timeMs": 500, "errorClass": "wrong_word", "location": {"surah": 1, "ayah": 2, "word": 2}}
            qitem = {"id": "juz-1-13.juzu-1.full-c16.0000", "suite": "juz-1-13", "session": "juzu-1",
                     "tier": "full-c16", "warning": warn, "audioSha256": clip_sha, "clip": clip_rel,
                     "context": {"positions": [], "expectedText": "الحمد لله رب العالمين", "reliable": True}}
            ev.p0.write_json(triage / "queue.json", {"items": [qitem], "denied": [], "replayKeys": [["juz-1-13", "juzu-1", "full-c16"]]})
            cal = []
            for kind in ("clean", "omission", "substitution"):
                for i in range(5):
                    cal.append({"id": f"{kind}{i}", "path": "juz-1-13/juzu-1.wav", "startS": 0.0, "endS": 1.0,
                                "kind": kind, "verdict": "match" if kind == "clean" else "mismatch",
                                "text": "الحمد لله رب العالمين", "humanReview": "verified"})
            clips = ev.build_juz_asr_clips(triage, root, cal, calibration_only=False)
            self.assertEqual(len(clips), 16)
            # Label-blindness: only opaque id + relative path leave the planner
            self.assertTrue(all(set(c.keys()) == {"id", "path"} for c in clips))
            asr_results = {}
            for c in clips:
                sha = ev.p0.digest(root / c["path"])
                cid = c["id"]
                tx = ("الحمد لله رب العالمين" if cid.startswith("calibration.clean") or cid == qitem["id"]
                      else "الحمد رب العالمين" if cid.startswith("calibration.omission")
                      else "الحمد كتاب رب العالمين")
                asr_results[cid] = {"audioSha256": sha, "transcript": tx}
            for name in ("qwen3", "whisper"):
                ev.p0.write_json(triage / "asr" / f"{name}.json", {"model": {"id": name}, "results": asr_results})
            rep = {"id": "juzu-1", "suite": "juz-1-13", "tier": "full-c16", "durationS": 2.0, "warnings": [warn]}
            res = ev.triage_juz_asr(triage, [rep], cal)
            self.assertEqual(res["triageClips"], 1)
            self.assertEqual(res["calibratedModels"], ["qwen3", "whisper"])
            self.assertEqual(res["automated"], {"suspected-false-warning": 1})
            self.assertTrue((triage / "triage.json").exists())
            self.assertTrue((triage / "calibration.json").exists())
            self.assertTrue((triage / "summary.md").exists())
            self.assertTrue((triage / "pareto.svg").exists())

    def test_suite_jobs_handles_symlinked_volume_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            real_root = Path(tmp) / "real-vol"
            sym_root = Path(tmp) / "private"
            suite_dir = real_root / ev.INPUTS / "gold-per-v1"
            suite_dir.mkdir(parents=True, exist_ok=True)
            wav = suite_dir / "clip.wav"
            wav.write_bytes(b"RIFFtest")
            sha = ev.p0.digest(wav)
            ev.p0.write_json(suite_dir / "manifest.json", {
                "schema": ev.p0.SCHEMA, "suite": "gold-per-v1",
                "items": [{"id": "c1", "audio": "clip.wav", "durationS": 1.0, "sha256": sha}],
            })
            sym_root.symlink_to(real_root)
            jobs = ev._suite_jobs("gold-per-v1", data_root=sym_root)
            self.assertEqual(len(jobs), 1)
            self.assertEqual(jobs[0]["audio"], f"{ev.INPUTS}/gold-per-v1/clip.wav")
            self.assertEqual(jobs[0]["audioSha256"], sha)

    def test_license_audit(self):
        bl = json.loads((ROOT / "tools/bench_v2_blocklist.json").read_text())
        ok = {"key": "full-c16", "trainingSources": [
            {"id": "tarteel-ai/tlog", "license": "MIT", "manifestSha256": "a" * 64},
            {"id": "obadx/muaalem-annotated-v3", "license": "CC-BY-4.0", "manifestSha256": "b" * 64},
        ]}
        self.assertTrue(ev.license_audit(REF, "MIT License\n...", [ok], bl)["cleanRoom"])
        for source, license in (("fawazahmed0/quran-audio", "cc0-1.0"),
                                ("zaibihassan/Quranic-Recitation-Data", "apache-2.0"),
                                ("help/v1", "consented"), ("field-dev-v2", "consented")):
            approved = {"key": "approved", "trainingSources": [dict(ok["trainingSources"][0], id=source, license=license)]}
            self.assertTrue(ev.license_audit(REF, "MIT License", [approved], bl)["cleanRoom"])
        for bad in ({"key": "x", "trainingSources": ["Quran-Lab/zipformer_p-arabic-v3"]},
                    {"key": "x", "trainingSources": [{"id": "IqraEval/QuranMB.v2"}]},
                    {"key": "x", "trainingSources": None},
                    {"key": "x", "trainingSources": ["tarteel-ai/tlog"]},
                    {"key": "x", "trainingSources": [{"id": "other", "license": "CC-BY-NC-4.0", "manifestSha256": "a" * 64}]},
                    {"key": "x", "trainingSources": [{"id": "other", "license": "consented", "manifestSha256": "a" * 64}]},
                    {"key": "x", "trainingSources": [{"id": "other", "license": "MIT", "manifestSha256": "invalid"}]}):
            self.assertFalse(ev.license_audit(REF, "MIT License", [ok, bad], bl)["cleanRoom"], bad)
        self.assertFalse(ev.license_audit({"license": "NPL-1.3"}, "MIT License", [ok], bl)["cleanRoom"])

    def test_canonical_pools_suites_and_keeps_absent_absent(self):
        cell = lambda e, n: {"edits": e, "refTokens": n, "per": e / n}  # noqa: E731
        suites = {"zaibihassan": {"metrics": {"per": {"studio": cell(1, 100)}}},
                  "gold-per-v1": {"metrics": {"per": {"phone": cell(3, 100), "tlog": cell(1, 100)}}},
                  "juz-1-13": {"metrics": {"cleanFw5": 0.1, "computeMsPerHop": 40}},
                  "scoreboard": {"metrics": {"mem.precision": 0.95}}}
        m = ev.canonical({"mb": 60.0, "hopMs": 320}, suites, True)
        self.assertEqual((m["per.studio"], m["per.phone"], m["per.goldPhone"]), (0.01, 0.02, 0.03))
        self.assertEqual((m["fw5.juz"], m["latency.hopMs"], m["mem.precision"]), (0.1, 360, 0.95))
        self.assertNotIn("tracker.within5s", m)
        self.assertNotIn("per.asSaid", m)


PASSING = {"per.studio": 0.005, "per.phone": 0.015, "per.goldPhone": 0.02, "fw5.juz": 0.1, "fw5.stitched": 0.2,
           "fw5.leadout": 0.3, "mem.precision": 0.95, "mem.recall": 0.92, "subs.caught": 27, "subs.total": 30,
           "subs.falseReds": 1, "e1b.canonRate": 0.2, "tracker.within5s": 0.96, "tracker.falseJumps": 0.0,
           "model.mb": 20.0, "latency.hopMs": 400, "license.cleanRoom": True}
# One failing value per family, valid for both tiers' bars.
BREAK = {"Studio PER": {"per.studio": 0.03}, "Real phone PER": {"per.goldPhone": 0.04},
         "Juz 1-13 FW": {"fw5.juz": 0.5}, "Stitched / lead-out FW": {"fw5.leadout": 0.9},
         "Memorization": {"mem.recall": 0.85}, "Substitutions": {"subs.falseReds": 3},
         "Tracker": {"tracker.falseJumps": 0.01}, "Size & latency": {"model.mb": 70.0},
         "License": {"license.cleanRoom": False}}


def results(metrics=None, keys=("full-c16", "lite-c16", "full-c24", "lite-c24"), dry=False):
    return {"schema": ev.RESULTS_SCHEMA, "runId": "p5-test", "dryRun": dry, "provenance": {"frozenSha": "f" * 40},
            "metrics": {k: dict(metrics or PASSING) for k in keys}}


class Scorecard(unittest.TestCase):
    def test_all_pass(self):
        card = sc.score(results())
        self.assertEqual(card["verdict"], "PASS", card["missing"])
        self.assertEqual(set(card["families"]), set(BREAK))
        self.assertEqual(len(card["families"]), 9)

    def test_each_family_fails_alone(self):
        for family, change in BREAK.items():
            r = results()
            r["metrics"]["lite-c16"].update(change)
            card = sc.score(r)
            self.assertEqual(card["verdict"], "FAIL", family)
            self.assertEqual({f for f, v in card["families"].items() if v == "FAIL"}, {family}, family)

    def test_tier_specific_bars(self):
        r = results({**PASSING, "fw5.juz": 0.25, "model.mb": 30.0})  # passes lite bars, fails full / lite size
        rows = {(x["id"], x["variant"]): x for x in sc.score(r)["rows"]}
        self.assertEqual(rows[("fw5.juz", "c16")]["status"], {"full": "FAIL", "lite": "PASS"})
        self.assertEqual(rows[("model.mb", "c16")]["status"], {"full": "PASS", "lite": "FAIL"})

    def test_variant_bars(self):
        r = results({**PASSING, "per.studio": 0.010, "latency.hopMs": 550})
        rows = {(x["id"], x["variant"]): x for x in sc.score(r)["rows"]}
        self.assertEqual(rows[("per.studio", "c24")]["status"]["full"], "FAIL")  # > 0.8%
        self.assertEqual(rows[("per.studio", "c16")]["status"]["full"], "PASS")  # <= 1.1%
        self.assertEqual(rows[("latency.hopMs", "c24")]["verdict"], "PASS")  # <= 600
        self.assertEqual(rows[("latency.hopMs", "c16")]["verdict"], "FAIL")  # > 480

    def test_missing_fails_closed(self):
        m = dict(PASSING)
        del m["tracker.within5s"]
        card = sc.score(results(m))
        self.assertEqual(card["families"]["Tracker"], "FAIL")
        self.assertIn("full: Tracker correct ayah ≤ 5 s", card["missing"])
        card = sc.score(results(keys=("full-c16",)))  # lite never evaluated
        self.assertEqual(card["verdict"], "FAIL")
        self.assertTrue(all(r["status"].get("lite") == "MISSING" for r in card["rows"] if r["status"]))
        m = dict(PASSING)
        del m["subs.falseReds"]  # caught 27/30 but false reds unmeasured
        self.assertEqual(sc.score(results(m))["families"]["Substitutions"], "FAIL")

    def test_unevaluated_variant_is_not_a_failure(self):
        card = sc.score(results(keys=("full-c16", "lite-c16")))
        self.assertEqual(card["verdict"], "PASS")
        self.assertEqual([r["verdict"] for r in card["rows"] if r["variant"] == "c24"], ["NOT EVALUATED"] * 2)
        self.assertEqual(sc.score(results(keys=("full-c16", "lite-c16")), ship="c24")["verdict"], "FAIL")

    def test_dry_run_never_passes(self):
        self.assertEqual(sc.score(results(dry=True))["verdict"], "DRY RUN")

    def test_device_override_takes_worst(self):
        card = sc.score(results(), devices={"full-c16": [{"hopLatencyMs": 420}, {"hopLatencyMs": 510}]})
        row = next(r for r in card["rows"] if r["id"] == "latency.hopMs" and r["variant"] == "c16")
        self.assertEqual((row["actual"]["full"], row["status"]["full"]), (510, "FAIL"))

    def test_baseline_and_render(self):
        base = {"summary": {"metrics": [{"suite": "juz-1-13", "tier": "full", "warningsPer5min": 1.234, "fwComplete": False},
                                        {"suite": "juz-1-13", "tier": "lite", "reviewedFalseWarningsPer5min": 0.9, "fwComplete": True}]}}
        card = sc.score(results(), baseline=base)
        juz = next(r for r in card["rows"] if r["id"] == "fw5.juz")
        self.assertEqual(juz["refs"][2], "full ≤ 1.23 (unreviewed) / lite 0.90")
        md = sc.markdown(card)
        self.assertIn("| Metric | Quran-Lab 3.1 | TajweedFormer V4 | Tilawa v1 rc.1 | Target full | Target lite |", md)
        self.assertIn("# Tilawa v2 Phase 5 scorecard: PASS", md)
        self.assertEqual(md.count("**PASS**"), len(card["rows"]))

    def test_cli_writes_both_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.json"
            r = results()
            r["metrics"]["full-c16"]["mem.precision"] = 0.5
            path.write_text(json.dumps(r))
            subprocess.run([sys.executable, str(ROOT / "tools/v2_phase5_scorecard.py"), str(path)], check=True, capture_output=True)
            card = json.loads((Path(tmp) / "scorecard.json").read_text())
            self.assertEqual(card["verdict"], "FAIL")
            self.assertIn("**FAIL**", (Path(tmp) / "scorecard.md").read_text())


if __name__ == "__main__":
    unittest.main()
