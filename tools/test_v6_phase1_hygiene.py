"""Unit tests for Tilawa v6 Phase 1 firewall hygiene and exact-site/category pronunciation scoring."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR))

from v6_pron_agg import aggregate_pron_cases, normalize_site_key  # noqa: E402


class TestPronScorerContract(unittest.TestCase):
    def test_normalize_site_handles_nested_and_flat(self):
        self.assertEqual(normalize_site_key({"surah": 26, "ayah": 197, "word": 7}), "26:197:7")
        self.assertEqual(normalize_site_key({"word": {"surah": 37, "ayah": 150, "word": 2}}), "37:150:2")
        self.assertIsNone(normalize_site_key(7))
        self.assertIsNone(normalize_site_key({"word": 7}))

    def test_exact_category_no_cross_class_credit_and_distinct_fw(self):
        cases = [
            # Studio clean clip with duplicate events on same word -> 1 distinct FW word, 2 events
            {
                "id": "st-1",
                "kind": "studio",
                "durationS": 60.0,
                "words": 100,
                "pronConfirmed": [
                    {"at": "1:1:2", "errorClass": "ghunna"},
                    {"at": "1:1:2", "errorClass": "ghunna"},
                    {"at": "1:1:2", "errorClass": "qalqalah"},
                ],
                "pronUncertain": [{"at": "1:1:3", "errorClass": "short_vowel"}],
            },
            # Madd error caught with EXACT site + EXACT class
            {
                "id": "m-hit",
                "kind": "error",
                "subtype": "shortened:muttasil",
                "site": {"surah": 26, "ayah": 197, "word": 7},
                "pronConfirmed": [{"at": "26:197:7", "errorClass": "madd_natural"}],
            },
            # Madd error flagged on target site with WRONG class (ghunna) + clean word FW -> MISS + wrong-class FW + other-word FW!
            {
                "id": "m-wrongcls",
                "kind": "error",
                "subtype": "shortened:muttasil",
                "site": {"surah": 26, "ayah": 197, "word": 8},
                "pronConfirmed": [
                    {"at": "26:197:8", "errorClass": "ghunna"},
                    {"at": "26:197:2", "errorClass": "qalqalah"},
                ],
            },
            # Uncertain only -> counts as MISS
            {
                "id": "m-unc",
                "kind": "error",
                "subtype": "shortened:tabii",
                "site": {"surah": 60, "ayah": 10, "word": 54},
                "pronConfirmed": [],
                "pronUncertain": [{"at": "60:10:54", "errorClass": "madd_natural"}],
            },
        ]
        agg = aggregate_pron_cases(cases, "madd-recall")
        self.assertEqual(agg["studio_fw_distinct_words"], 1)
        self.assertEqual(agg["studio_fw_events"], 3)
        self.assertEqual(agg["studio_fw_by_class"], {"ghunna": 1, "qalqalah": 1})
        self.assertEqual(agg["error_cases"], 3)
        self.assertEqual(agg["error_hits_exact_site_and_class"], 1)
        self.assertEqual(agg["error_hits_site_any_class"], 2)
        self.assertEqual(agg["error_wrong_class_on_site_fw"], 1)
        self.assertEqual(agg["error_other_word_fw_distinct"], 1)

    def test_js_pron_eval_utils_parity(self):
        script = f"""
        import assert from 'node:assert/strict';
        import {{ normalizeSite, wordKey, buildJudgeIndex, lookupJudge, expectedErrorClasses, classMatchesExpected }} from '{(TOOLS_DIR / 'v6_pron_eval_utils.mjs').as_posix()}';

        assert.deepEqual(normalizeSite({{ site: {{ surah: 26, ayah: 197, word: 7, maddClass: 'muttasil' }} }}), {{ surah: 26, ayah: 197, word: 7 }});
        assert.deepEqual(normalizeSite({{ site: {{ word: {{ surah: 37, ayah: 150, word: 2 }} }} }}), {{ surah: 37, ayah: 150, word: 2 }});
        assert.equal(wordKey(normalizeSite({{ site: {{ surah: 5, ayah: 109, word: 11 }} }})), '5:109:11');

        const ji = buildJudgeIndex({{
          model: 'test',
          pairs: [
            {{ pairId: 'fh-1', controlHearsWritten: true, hearsSwap: true }},
            {{ pairId: 'fh-2', controlHearsWritten: false, hearsSwap: true }},
          ],
        }});
        assert.deepEqual(lookupJudge(ji, {{ id: 'fh-1.e', pairId: 'fh-1' }}), {{ audible: true, hearsSwap: true }});
        assert.deepEqual(lookupJudge(ji, {{ id: 'fh-2.e' }}), {{ audible: false, hearsSwap: true }});

        assert.equal(classMatchesExpected('madd_natural', expectedErrorClasses('madd-recall', {{}})), true);
        assert.equal(classMatchesExpected('ghunna', expectedErrorClasses('madd-recall', {{}})), false);
        assert.equal(classMatchesExpected('consonant_sad_sin', expectedErrorClasses('parallel', {{ subtype: 'letter_swap' }})), true);
        console.log('JS_UTILS_OK');
        """
        p = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, check=True)
        self.assertIn("JS_UTILS_OK", p.stdout)


class TestFirewallNegativeCases(unittest.TestCase):
    def test_blocklist_json_has_all_forbidden_sources(self):
        bl = json.loads((TOOLS_DIR / "bench_v2_blocklist.json").read_text("utf-8"))
        patterns = {x["pattern"] for x in bl["licenseFirewall"]["forbiddenSources"]}
        for required in (
            "Quran-Lab/",
            "quranlab/",
            "IqraEval/QuranMB.v2",
            "IqraEval/IqraEval_Test_GT",
            "IqraEval/Iqra_Extra_IS26",
            "Elbakrin/quran-recitation-contributions",
            "FaisaI/tadabur",
            "RetaSy/quranic_audio_dataset",
            "TheGreatQuran/Listen2Quran",
            "marwanakwa/mushaf-hasad-audio",
        ):
            self.assertIn(required, patterns)

    def test_firewall_blocks_ikhlas_and_private_contributors(self):
        try:
            from v6_firewall import FirewallError, V6Firewall
        except ModuleNotFoundError:
            self.skipTest("rapidfuzz not installed in local python")

        with tempfile.TemporaryDirectory() as td:
            split_p = Path(td) / "help-v2-split.json"
            split_p.write_text(json.dumps({
                "frozen": True,
                "field-eval-v2": ["rep-eval-1"],
                "sessionIds": {"field-eval-v2": ["sess-eval-1"]},
                "contributors": {"field-eval-v2": ["contrib-hash-eval-1"]},
            }))
            fw = V6Firewall(private_split_path=split_p)
            base_entry = {
                "source": "tarteel-ai/tlog",
                "license": "cc-by-4.0",
                "revision": "rev1",
                "audio_sha256": "a" * 64,
                "speaker_id": "spk-ok",
                "tlog_shard": "train-00001",
                "tlog_row": 42,
            }
            fw.check_manifest_entry(base_entry, deduplicate_audio=False)

            # 0. Missing both tlog position and original_audio_sha256, or None speaker_id, must fail closed!
            with self.assertRaises(FirewallError):
                fw.check_manifest_entry({k: v for k, v in base_entry.items() if k not in ("tlog_shard", "original_audio_sha256")})
            # Valid tlog row identified by 64-hex original_audio_sha256 (tar-backed shards) must pass:
            fw.check_manifest_entry({**{k: v for k, v in base_entry.items() if k not in ("tlog_shard", "tlog_row")}, "original_audio_sha256": "b" * 64}, deduplicate_audio=False)
            with self.assertRaises(FirewallError):
                fw.check_manifest_entry({**base_entry, "speaker_id": None})
            with self.assertRaises(FirewallError):
                fw.check_manifest_entry({**base_entry, "speaker_id": "None"})

            # 1. Al-Ikhlas must be rejected (held out of v6 training)
            with self.assertRaises(FirewallError):
                fw.check_manifest_entry({**base_entry, "source": "azizbekphd/ikhlas_recitations", "license": "mit"})

            # 2. Eval session blocked
            with self.assertRaises(FirewallError):
                fw.check_manifest_entry({**base_entry, "session_id": "sess-eval-1"})

            # 3. Eval contributor hash blocked (even when speaker_id differs!)
            with self.assertRaises(FirewallError):
                fw.check_manifest_entry({**base_entry, "contributor_hash": "contrib-hash-eval-1"})

            # 4. Forbidden source blocked
            with self.assertRaises(FirewallError):
                fw.check_source("IqraEval/IqraEval_Test_GT", "cc-by-4.0", "rev1")


class TestZeroWsolaAndUnconfoundedKd(unittest.TestCase):
    def test_v6_datasets_disable_tempo_and_vtlp_and_no_kd_confound(self):
        src = (TOOLS_DIR / "v6_datasets.py").read_text(encoding="utf-8")
        self.assertNotIn("kd_time_preserving", src)
        self.assertIn('V6_ZERO_WSOLA_AUG: dict[str, Any] = {**V3, "p_tempo": 0.0, "p_vtlp": 0.0}', src)
        self.assertEqual(src.count("**V6_ZERO_WSOLA_AUG"), 3)

    def test_phone_aug_zero_wsola_runtime_never_calls_tempo_speed_or_vtlp(self):
        import numpy as np
        import v2_phone_aug as pa

        wav = (0.15 * np.sin(np.linspace(0.0, 200.0, 16000))).astype(np.float32)
        orig_tempo, orig_vtlp, orig_speed = pa.tempo, pa.vtlp_warp, pa.speed
        def _forbid(*_a, **_kw):
            raise AssertionError("Forbidden WSOLA/time-stretch path invoked!")
        pa.tempo = _forbid
        pa.vtlp_warp = _forbid
        pa.speed = _forbid
        try:
            aug = pa.PhoneAug(
                noises=[], rirs=[], **{**pa.V3, "p_tempo": 0.0, "p_vtlp": 0.0, "p_codec": 0.0}
            )
            for seed in range(20):  # explicitly includes seeds 0 and 2!
                res = aug(wav, np.random.default_rng(seed), source="clean_mushaf")
                self.assertEqual(len(res.wav), len(wav))
                for k in ("tempo", "speed", "vtlp"):
                    self.assertNotIn(k, res.params)
        finally:
            pa.tempo, pa.vtlp_warp, pa.speed = orig_tempo, orig_vtlp, orig_speed

    def test_rescue_reachability_detects_unreachable_stream_llr_zero_gate(self):
        from v6_calibrate_gate import compute_rescue_reachability
        dead_om = {
            "bias": -2.89092,
            "wVerifierLlr": 0.01435,
            "wStreamLlr": 0.87,
            "wHoldDurationDeficit": 0.0,
            "wHoldAbsence": 0.0,
            "wVadRecitation": -0.01,
            "wVadNonSpeech": 0.0,
            "wSignalQuality": 0.0,
            "wVerifierEditRatio": 0.0,
            "wDeclaredBonus": 0.0,
            "confirmThreshold": 0.94049,
        }
        r = compute_rescue_reachability(dead_om, "omitted_word")
        self.assertFalse(r["rescue_reachable"])
        self.assertLess(r["max_rescue_prob"], 0.10)

    def test_negative_only_low_sample_floor_preserves_base_threshold(self):
        from v6_calibrate_gate import calibrate_negative_only_class
        base = {
            "bias": -4.1,
            "wVerifierLlr": 0.55,
            "wStreamLlr": 0.08,
            "wHoldDurationDeficit": 0.0,
            "wHoldAbsence": 0.0,
            "wVadRecitation": 0.4,
            "wVadNonSpeech": -2.0,
            "wSignalQuality": 0.5,
            "wVerifierEditRatio": -0.5,
            "wDeclaredBonus": 0.0,
            "confirmThreshold": 0.78,
            "uncertainThreshold": 0.43,
            "minSignalQuality": 0.30,
        }
        # Tiny clean sample (n=2 low-scoring rows, like tafkheem) must NOT collapse 0.78 -> 0.043!
        low_rows = [
            {"speaker": "s1", "label": 0, "features": {"verifierLlr": 0.1, "streamLlr": 0.0, "signalQuality": 0.9}},
            {"speaker": "s2", "label": 0, "features": {"verifierLlr": 0.2, "streamLlr": 0.0, "signalQuality": 0.9}},
        ]
        out_low, _ = calibrate_negative_only_class(low_rows, base, max_fw_count=0)
        self.assertAlmostEqual(out_low["confirmThreshold"], 0.78, places=4)

        # Tiny clean sample with a HIGH-scoring false positive must still RAISE threshold above 0.78!
        high_rows = [
            {"speaker": "s1", "label": 0, "features": {"verifierLlr": 12.0, "streamLlr": 0.0, "signalQuality": 0.9}},
            {"speaker": "s2", "label": 0, "features": {"verifierLlr": 0.2, "streamLlr": 0.0, "signalQuality": 0.9}},
        ]
        out_high, _ = calibrate_negative_only_class(high_rows, base, max_fw_count=0)
        self.assertGreater(out_high["confirmThreshold"], 0.85)

    def test_trim_edge_silence_and_linear_resample_speed_perturb(self):
        import random
        import numpy as np
        try:
            from v6_datasets import linear_resample_speed_perturb, trim_edge_silence
        except ModuleNotFoundError:
            self.skipTest("torch/soundfile not installed in local python")

        wav = np.zeros(16000 * 6, dtype=np.float32)
        cuts = [[0, 1500.0, 2500.0], [1, 2600.0, 4000.0]]
        trimmed, scuts = trim_edge_silence(wav, cuts, random.Random(7))
        self.assertLess(len(trimmed), len(wav))
        self.assertGreaterEqual(scuts[0][1], 55.0)
        self.assertLessEqual(scuts[0][1], 155.0)
        self.assertAlmostEqual(scuts[1][2] - scuts[0][1], 2500.0, places=2)

        t_ids = [1, 2, 3, 4, 5] * 6  # 30 tokens
        out, rcuts, rlead, sp = linear_resample_speed_perturb(
            trimmed, t_ids, random.Random(11), word_cuts=scuts, lead_ms=200.0
        )
        self.assertNotEqual(sp, 1.0)
        self.assertGreaterEqual(sp, 0.91)
        self.assertLessEqual(sp, 1.12)
        self.assertAlmostEqual(len(out) / len(trimmed), 1.0 / sp, delta=0.01)
        self.assertAlmostEqual(rlead, 200.0 / sp, places=3)
        self.assertAlmostEqual(rcuts[0][1], scuts[0][1] / sp, places=2)

        # CTC min-frame safety guard: huge token count relative to tiny wav must refuse speedup
        short_wav = np.zeros(16000, dtype=np.float32)  # 1s -> ~24 frames @ 40ms
        out2, _, _, sp2 = linear_resample_speed_perturb(short_wav, [1, 2] * 12, random.Random(11))
        self.assertEqual(sp2, 1.0)
        self.assertEqual(len(out2), len(short_wav))

    def test_pcm_sha256_matches_v2_corpus_manifest_x32768_exact(self):
        import numpy as np
        from v6_raw_helpers import pcm_sha256
        from v2_corpus_manifest import pcm_sha256 as v2_pcm_sha256

        rng = np.random.default_rng(20261221)
        wav = rng.uniform(-1.0, 1.0, size=16000).astype(np.float32)
        self.assertEqual(pcm_sha256(wav), v2_pcm_sha256(wav))

    def test_realphone_and_integrated_sdk_parity_guards(self):
        rp_src = (TOOLS_DIR / "v6_eval_realphone_dev.mjs").read_text(encoding="utf-8")
        self.assertIn("streamShift10ms: 0", rp_src)
        self.assertNotIn("streamShift10ms: 6", rp_src)
        integ_src = (TOOLS_DIR / "v6_eval_dev_integrated.mjs").read_text(encoding="utf-8")
        self.assertIn("sdk.vetV6MemorizationEvents(", integ_src)
        self.assertIn("checker.end(teEnd)", integ_src)
        self.assertIn("locked: rawTimeline.length > 0", integ_src)
        sess_src = (TOOLS_DIR.parent / "packages/sdk/src/v6-session.ts").read_text(encoding="utf-8")
        self.assertIn("const shift10ms = opts.shift10ms ?? 6;", sess_src)
        corpus_src = (TOOLS_DIR.parent / "modal/v6_clean_corpus.py").read_text(encoding="utf-8")
        self.assertIn("qdat_original_ids_sha256", corpus_src)


if __name__ == "__main__":
    unittest.main()
