"""No network, no Modal, no GPU. Synthetic audio and records only."""
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest import mock
import wave

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_phase0_pareto as p


def warning(ident="new", at=3000, state="confirmed", word=2):
    return {"type": "checker", "id": ident, "timeMs": at, "state": state,
            "errorClass": "wrong_word", "location": {"surah": 1, "ayah": 2, "word": word}}


def audio(path, seconds=1):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), 'wb') as f:
        f.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
        f.writeframes(b'\x00\x00' * int(seconds * 16000))


def fixture(root):
    for suite, field in (("juz-1-13", "recordings"), ("help-v2", "sessions")):
        path = root / suite
        audio(path / "one.wav")
        entry = {"id": "one", "audio": "one.wav", "durationS": 1, "mode": "free", "sha256": p.digest(path / "one.wav")}
        if suite == "help-v2":
            report = {"schema": "tilawa.report/1", "session": {"mode": "free", "passage": None, "policy": {}},
                      "audio": {"sha256": p.digest(path / 'one.wav'), "startMs": 20000, "truncatedStart": True},
                      "consent": {"send": True}}
            p.write_json(path / "report.json", report)
            entry.update(report="report.json", passage=None, policy={}, split="field-dev-v2",
                         jsonSha256=p.digest(path / "report.json"))
        p.write_json(path / "manifest.json", {"schema": p.SCHEMA, "suite": suite, field: [entry]})


def item():
    return {"id": "juz.test.full.0001", "suite": "juz-1-13", "tier": "full", "audioSha256": "abc",
            "warning": warning(), "context": {"positions": [], "expectedText": "الحمد لله رب العالمين", "reliable": True}}


class InventoryTests(unittest.TestCase):
    def test_counts_fail_closed_until_ingestion_complete(self):
        with tempfile.TemporaryDirectory() as d:
            fixture(Path(d))
            with self.assertRaisesRegex(ValueError, "expected 14"):
                p.inventory(Path(d))
            jobs = p.inventory(Path(d), False)
            self.assertEqual(len(jobs), 2)
            self.assertEqual(jobs[1]["clockOffsetMs"], 20000)
            self.assertTrue(jobs[1]["partialSession"])

    def test_hash_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fixture(root)
            f = root / 'juz-1-13/manifest.json'
            m = json.loads(f.read_text())
            m['recordings'][0]['sha256'] = 'bad'
            p.write_json(f, m)
            with self.assertRaisesRegex(ValueError, 'hash differs'):
                p.inventory(root, False)

    def test_help_count_is_a_floor_juz_is_exact(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(p.EXPECTED, {"juz-1-13": ("recordings", 1, True), "help-v2": ("sessions", 1, False)}):
            root = Path(d)
            fixture(root)
            f = root / 'help-v2/manifest.json'
            m = json.loads(f.read_text())
            m['sessions'].append(m['sessions'][0] | {'id': 'two'})
            p.write_json(f, m)
            self.assertEqual(len(p.inventory(root)), 3)
            p.EXPECTED['help-v2'] = ('sessions', 3, False)
            with self.assertRaisesRegex(ValueError, 'expected >= 3'):
                p.inventory(root)
            p.EXPECTED['help-v2'] = ('sessions', 1, False)
            p.EXPECTED['juz-1-13'] = ('recordings', 2, True)
            with self.assertRaisesRegex(ValueError, 'expected 2'):
                p.inventory(root)

    def test_missing_audio_hash_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fixture(root)
            f = root / 'juz-1-13/manifest.json'
            m = json.loads(f.read_text())
            del m['recordings'][0]['sha256']
            p.write_json(f, m)
            with self.assertRaisesRegex(ValueError, 'hash differs'):
                p.inventory(root, False)

    def test_corrupt_report_and_split_drift_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fixture(root)
            p.write_json(root / 'splits/help-v2-split.json', {'field-dev-v2': [], 'field-eval-v2': ['one']})
            with self.assertRaisesRegex(ValueError, 'frozen split'):
                p.inventory(root, False)
            p.write_json(root / 'splits/help-v2-split.json', {'field-dev-v2': ['one'], 'field-eval-v2': []})
            self.assertEqual(p.inventory(root, False)[1]['split'], 'field-dev-v2')
            (root / 'help-v2/report.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'report hash'):
                p.inventory(root, False)

    def test_paths_cannot_escape(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ('../secret.wav', '/etc/passwd'):
                with self.assertRaises(ValueError):
                    p.within(Path(d), name)

    def test_unconsented_report_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fixture(root)
            f = root / 'help-v2/report.json'
            r = json.loads(f.read_text())
            r['consent']['send'] = False
            p.write_json(f, r)
            mf = root / 'help-v2/manifest.json'
            m = json.loads(mf.read_text())
            m['sessions'][0]['jsonSha256'] = p.digest(f)
            p.write_json(mf, m)
            with self.assertRaisesRegex(ValueError, 'unconsented'):
                p.inventory(root, False)


class TriageTests(unittest.TestCase):

    def test_sample_exact_clip_and_queue_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            fixture(root)
            jobs = p.inventory(root, False)
            warn = warning(at=300)
            positions = [{"type": "position", "timeMs": n*100, "state": "locked", "observed": [{"word": {"surah": 1, "ayah": 2, "word": n+1}}]} for n in range(3)]
            replay = {"id": "one", "suite": "juz-1-13", "tier": "full", "durationS": 1,
                      "warnings": [warn], "events": [{"event": e} for e in positions+[warn]]}
            reference = {"ayahs": [{"s": 1, "a": 2, "w": ["الحمد", "لله", "رب", "العالمين"]}]}
            output = root / 'baseline-rc1'
            queue = p.prepare_queue(jobs, [replay], reference, root, output)
            self.assertEqual(len(queue['items']), 1)
            self.assertTrue(queue['items'][0]['context']['reliable'])
            with wave.open(str(output / queue['items'][0]['clip'])) as f:
                self.assertEqual(f.getnframes(), 16000)
            p.write_json(output / 'queue.json', queue)
            p.write_json(output / 'replays/full/juz-1-13.one.json', replay)
            summary = p.analyze_directory(output)
            self.assertEqual(summary['metrics'][0]['warningsPer5min'], 300)
            self.assertEqual(len(summary['humanQueue']), 1)
            self.assertTrue((output / 'summary.md').exists())
            self.assertTrue((output / 'pareto.svg').exists())
            self.assertIn('audioSha256', json.loads((output / 'triage.json').read_text())['items'][0])

    def test_clip_bounds_do_not_add_or_drop_samples(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            audio(root/'in.wav', 2)
            p.clip_audio(root/'in.wav', root/'clip.wav', .25, 1.75)
            with wave.open(str(root/'clip.wav')) as f:
                self.assertEqual(f.getnframes(), 24000)

    def test_confirmed_ids_are_unique_and_resolutions_retained(self):
        self.assertEqual(len(p.confirmed([warning(state='suspected'), warning(), warning(), warning(state='resolved')])), 1)

    def test_denied_matches_by_location_and_original_clock(self):
        incident = {"id": "it", "kind": "warning", "startMs": 12000, "endMs": 15000,
                    "eventIds": ['old'], "claim": {"answer": 'no'}}
        job = {"clockOffsetMs": 10000, "originalReport": {"incidents": [incident], "observations": {"events": [warning('old', 13000)]}}}
        matched, records = p.match_denied(job, [warning()])
        self.assertIn('new', matched)
        self.assertEqual(records[0]['status'], 'surviving')
        matched, records = p.match_denied(job, [warning(word=3)])
        self.assertFalse(matched)
        self.assertEqual(records[0]['status'], 'ambiguous')
        matched, records = p.match_denied(job, [])
        self.assertEqual(records[0]['status'], 'not-reproduced')

    def test_asr_never_becomes_truth_and_uncalibrated_stays_queued(self):
        it = item()
        asr = {k: {'results': {it['id']: {'audioSha256': 'abc', 'transcript': it['context']['expectedText']}}} for k in ('a', 'b')}
        out = p.analyze_item(it, asr, {}, {})
        self.assertEqual(out['automatedStatus'], 'unresolved')
        self.assertIsNone(out['truth'])
        self.assertTrue(out['humanQueue'])
        out = p.analyze_item(it, asr, {k: {'passed': True} for k in asr}, {})
        self.assertEqual(out['automatedStatus'], 'suspected-false-warning')
        self.assertIsNone(out['truth'])

    def test_stale_asr_and_human_reviews_rejected(self):
        it = item()
        with self.assertRaisesRegex(ValueError, 'stale ASR'):
            p.analyze_item(it, {'a': {'results': {it['id']: {'audioSha256': 'bad'}}}}, {}, {})
        with self.assertRaisesRegex(ValueError, 'human review'):
            p.analyze_item(it, {}, {}, {it['id']: {'audioSha256': 'bad', 'verbatim': 'heard clean', 'verdict': 'false-warning'}})

    def test_calibration_from_another_model_is_not_usable(self):
        it = item()
        asr = {k: {'model': {'revision': 'new'}, 'results': {it['id']: {'audioSha256': 'abc', 'transcript': it['context']['expectedText']}}} for k in ('a', 'b')}
        cal = {k: {'passed': True, 'model': {'revision': 'old'}} for k in asr}
        self.assertEqual(p.analyze_item(it, asr, cal, {})['automatedStatus'], 'unresolved')

    def test_human_review_verbatim_preserved(self):
        it = item()
        review = {'audioSha256': 'abc', 'verbatim': 'I heard the correct word.', 'verdict': 'false-warning', 'category': 'waqf/stop'}
        out = p.analyze_item(it, {}, {}, {it['id']: review})
        self.assertEqual(out['humanReview'], review)
        self.assertEqual(out['truth'], 'false-warning')
        self.assertFalse(out['humanQueue'])

    def test_human_unresolved_remains_in_listening_queue(self):
        it = item()
        review = {'audioSha256': 'abc', 'verbatim': 'Need another listen.', 'verdict': 'unresolved'}
        self.assertTrue(p.analyze_item(it, {}, {}, {it['id']: review})['humanQueue'])

    def test_false_warning_incident_is_denied_without_answer(self):
        incident = {"id": "it", "kind": "false_warning", "startMs": 0, "endMs": 5000,
                    "eventIds": ['old'], "claim": {"answer": None}}
        job = {"clockOffsetMs": 0, "originalReport": {"incidents": [incident], "observations": {"events": [warning('old')]}}}
        matched, records = p.match_denied(job, [warning()])
        self.assertIn('new', matched)
        self.assertEqual(records[0]['status'], 'surviving')

    def test_empty_calibration_cannot_pass(self):
        self.assertFalse(p.calibrate([], {})['passed'])

    def test_calibration_requires_clean_omission_substitution(self):
        items, results = [], {}
        for kind in ('clean', 'omission', 'substitution'):
            for i in range(5):
                ident = f'{kind}{i}'
                items.append({'id': ident, 'kind': kind, 'verdict': 'match' if kind == 'clean' else 'mismatch',
                              'text': 'الحمد لله رب العالمين', 'humanReview': 'verbatim reviewed'})
                transcript = 'الحمد لله رب العالمين' if kind == 'clean' else 'الحمد رب العالمين' if kind == 'omission' else 'الحمد كتاب رب العالمين'
                results[ident] = {'transcript': transcript, 'audioSha256': ident}
        self.assertTrue(p.calibrate(items, results)['passed'])
        results['omission0']['transcript'] = 'الحمد لله رب العالمين'
        self.assertFalse(p.calibrate(items, results)['passed'])

    def test_warning_rate_not_mislabeled_as_false_warning_rate(self):
        it = p.analyze_item(item(), {}, {}, {})
        s = p.summarize([{'id': 'one', 'suite': 'juz-1-13', 'tier': 'full', 'durationS': 600, 'warnings': [warning()]}], [it], [])
        self.assertEqual(s['metrics'][0]['warningsPer5min'], .5)
        self.assertEqual(s['metrics'][0]['reviewedFalseWarningsPer5min'], 0)
        self.assertFalse(s['metrics'][0]['fwComplete'])
        self.assertIn('provisional', p.pareto_svg(s['pareto']))

    def test_help_metrics_split_and_count_surviving_denied(self):
        replays = [{'id': s, 'suite': 'help-v2', 'tier': 'lite', 'split': split, 'durationS': 300, 'warnings': [warning(s)]}
                   for s, split in (('a', 'field-dev-v2'), ('b', 'field-eval-v2'))]
        denied = [{'suite': 'help-v2', 'tier': 'lite', 'split': 'field-dev-v2', 'status': 'surviving', 'replayWarningIds': ['a']},
                  {'suite': 'help-v2', 'tier': 'lite', 'split': 'field-eval-v2', 'status': 'not-reproduced', 'replayWarningIds': []}]
        rows = {r['split']: r for r in p.summarize(replays, [], denied)['metrics']}
        self.assertEqual(rows[None]['warnings'], 2)
        self.assertEqual(rows[None]['deniedIncidents'], 2)
        self.assertEqual(rows['field-dev-v2']['survivingDeniedWarnings'], 1)
        self.assertEqual(rows['field-eval-v2']['deniedMatching'], {'not-reproduced': 1})

    def test_uncalibrated_opinion_reported_but_still_queued(self):
        it = item()
        asr = {k: {'results': {it['id']: {'audioSha256': 'abc', 'transcript': 'كتاب'}}} for k in ('a', 'b')}
        out = p.analyze_item(it, asr, {}, {})
        self.assertEqual(out['uncalibratedStatus'], 'suspected-real-slip')
        self.assertEqual(out['automatedStatus'], 'unresolved')
        self.assertTrue(out['humanQueue'])

    def test_juz_listening_queue_prioritizes_slips_and_excludes_help(self):
        slip = p.analyze_item(item() | {'id': 'juz.1', 'session': 'juzu-1'},
                              {k: {'results': {'juz.1': {'audioSha256': 'abc', 'transcript': 'كتاب'}}} for k in ('a', 'b')}, {}, {})
        fw = p.analyze_item(item() | {'id': 'juz.2', 'session': 'juzu-2'},
                            {k: {'results': {'juz.2': {'audioSha256': 'abc', 'transcript': item()['context']['expectedText']}}} for k in ('a', 'b')}, {}, {})
        hlp = p.analyze_item(item() | {'id': 'help.1', 'suite': 'help-v2', 'session': 'h1'}, {}, {}, {})
        q = p.juz_listening_queue([fw, hlp, slip])
        self.assertEqual([x['id'] for x in q['items']], ['juz.1', 'juz.2'])
        self.assertEqual(q['byUncalibratedStatus'], {'suspected-real-slip': 1, 'suspected-false-warning': 1})

    def test_pack_batches_keeps_long_recordings_standalone_and_groups_short(self):
        items = [{'id': 'j1', 'durationS': 1800}, {'id': 'j2', 'durationS': 1200},
                 {'id': 'h1', 'durationS': 250}, {'id': 'h2', 'durationS': 250},
                 {'id': 'h3', 'durationS': 250}, {'id': 'h4', 'durationS': 100}]
        batches = p.pack_batches(items, target_audio_s=600, max_items=6)
        self.assertEqual([[x['id'] for x in b] for b in batches], [['j1'], ['j2'], ['h1', 'h2'], ['h3', 'h4']])

    def test_tracker_drift_empties_expected_text(self):
        ref = {'ayahs': [{'s': 1, 'a': 2, 'w': ['الحمد', 'لله', 'رب', 'العالمين']}]}
        pos = [{'timeMs': n*1000, 'state': 'locked', 'observed': [{'word': {'surah': 1, 'ayah': 2, 'word': w}}]} for n, w in enumerate((4, 1))]
        self.assertFalse(p.context_for(warning(), pos, ref, 0, 4000)['reliable'])


class FrozenTests(unittest.TestCase):
    def test_archive_uses_frozen_rc1_not_checkout(self):
        data = p.frozen_archive()
        with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as t:
            self.assertEqual(json.load(t.extractfile('packages/tilawa-core/package.json'))['version'], '1.0.0-rc.1')
            self.assertIn(p.ENGINE, t.extractfile('packages/tilawa-core/scripts/pin.mjs').read().decode())
        self.assertEqual(data, p.frozen_archive())

    def test_replay_source_syntax(self):
        subprocess.run(['node', '--check', str(p.ROOT / 'tools/v2_phase0_replay.mjs')], check=True, capture_output=True)


if __name__ == '__main__':
    unittest.main()
