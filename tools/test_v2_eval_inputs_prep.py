"""Unit tests for modal/v2_eval_inputs_prep.py. No network, no Modal, no private data.

    python3 -m unittest tools/test_v2_eval_inputs_prep.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "modal")]

import v2_eval_inputs_prep as prep  # noqa: E402
import v2_phase5_eval as p5  # noqa: E402

REF_DOC = json.loads((ROOT / "packages/core/assets/ref-v3.json").read_text(encoding="utf-8"))
BLOCKLIST = json.loads((ROOT / "tools/bench_v2_blocklist.json").read_text(encoding="utf-8"))
GOLD_DOC = json.loads((ROOT / "docs/benchmarks/gold-per-v1.json").read_text(encoding="utf-8"))
LEADIN_DOC = json.loads((ROOT / "docs/benchmarks/leadin-v2-manifest.json").read_text(encoding="utf-8"))


def make_wav(path: Path, seconds: float = 0.5, sr: int = 16_000) -> bytes:
    n = int(round(seconds * sr))
    pcm = struct.pack(f"<{n}h", *((i % 2000 - 1000) for i in range(n)))
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, sr, 0, "NONE", "not compressed"))
        w.writeframes(pcm)
    return pcm


class RefV3TargetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.helper = prep.RefV3Helper(REF_DOC)

    def test_all_233_gold_items_slice_to_valid_ref_v3_and_waqf(self) -> None:
        rows = GOLD_DOC["slices"]["gold"]
        self.assertEqual(len(rows), 233)
        full_count = 0
        partial_count = 0
        for r in rows:
            rv3, ref_span, ref_word_span = prep.gold_item_ref_v3(r, self.helper)
            self.assertEqual(rv3["version"], "ref-v3")
            self.assertEqual(rv3["inventory"], "tilawa-atomic-v3")
            ids = rv3["canonicalIds"]
            self.assertTrue(ids)
            self.assertTrue(all(1 <= t <= 36 for t in ids))
            self.assertFalse(any(a == b for a, b in zip(ids, ids[1:])))
            self.assertTrue(rv3["waqfIds"])
            for w_ids in rv3["waqfIds"]:
                self.assertTrue(w_ids)
                self.assertTrue(all(1 <= t <= 36 for t in w_ids))
                self.assertFalse(any(a == b for a, b in zip(w_ids, w_ids[1:])))
            if ref_span is not None:
                full_count += 1
                self.assertEqual(p5.ref_phonemes(REF_DOC, ref_span), rv3["canonical"])
            else:
                partial_count += 1
                self.assertIsNotNone(ref_word_span)
        self.assertGreater(full_count, 100)
        self.assertGreater(partial_count, 50)
        self.assertEqual(full_count + partial_count, 233)

    def test_qdat_bench_as_said_matches_5_109_fragment(self) -> None:
        frag = self.helper.slice_word_span(
            {"surah": 5, "ayah": 109, "word": 8},
            {"surah": 5, "ayah": 109, "word": 15},
            include_ids=True,
        )
        raw = "قَاالُۥۥ لَاا عِلمَ لَنَااا ءِننننَكَ ءَںںںتَ عَللَاامُ لغُيُۥۥبڇ"
        conv = self.helper.convert_legacy_as_said(raw)
        self.assertEqual(conv["asSaid"], frag["canonical"])
        self.assertEqual(conv["asSaidIds"], frag["canonicalIds"])
        self.assertEqual(conv["wordCount"], 8)

        # Learner substitution (e.g. missing ikhfa: ن instead of ں) is preserved as-said
        raw_err = "قَاالُۥۥ لَاا عِلمَ لَنَاا ءِننننَكَ ءَننتَ عَللَاامُ لغُيُۥۥب"
        conv_err = self.helper.convert_legacy_as_said(raw_err)
        self.assertNotEqual(conv_err["asSaid"], frag["canonical"])
        self.assertIn("ءaنتa", conv_err["asSaid"])

    def test_all_374_leadin_tlog_entries_resolve_to_ref_v3(self) -> None:
        seen = {}
        for c in LEADIN_DOC["clips"]:
            for role in ("lead", "follow"):
                s = c.get(role)
                if s and str(s.get("kind", "")).startswith("tlog"):
                    seen[s["id"]] = s["ayahs"]
        self.assertEqual(len(seen), 374)
        for src_id, ayahs in seen.items():
            pairs = [(int(x.split(":")[0]), int(x.split(":")[1])) for x in ayahs]
            rv3 = self.helper.ayah_span(pairs[0][0], pairs[0][1], pairs[-1][1])
            self.assertGreater(rv3["tokenCount"], 0, src_id)
            self.assertTrue(rv3["waqfIds"], src_id)

    def test_zaibihassan_surah_spans_and_reciter_count(self) -> None:
        reciters = BLOCKLIST["namedReciters"]["zaibihassanV1"]["reciters"]
        self.assertEqual(len(reciters), 15)
        pairs = [
            f"zaib-{prep.slugify_reciter(r['nameEn'])}-{s:03d}"
            for r in reciters
            for s in r["surahs"]
            if f"zaib-{prep.slugify_reciter(r['nameEn'])}-{s:03d}" not in prep.ZAIB_EXCLUDED_IDS
        ]
        self.assertEqual(len(pairs), 99)
        for surah in BLOCKLIST["namedReciters"]["zaibihassanV1"]["evalSurahs"]:
            rv3 = self.helper.surah_span(surah)
            self.assertGreater(rv3["wordCount"], 10)
            self.assertTrue(rv3["waqfEndWordIds"])

    def test_words_sequence_with_repeats_and_multi_surah(self) -> None:
        seq = [(1, 1, 1), (1, 1, 2), (1, 1, 1), (112, 1, 1), (112, 1, 4)]
        rv3 = self.helper.words_sequence(seq)
        self.assertEqual(rv3["wordCount"], 5)
        self.assertEqual(rv3["canonical"].count("|"), 4)
        self.assertTrue(rv3["waqfEndWordIds"])


class LicenseAndAudioTests(unittest.TestCase):
    def test_license_firewall_blocks_all_forbidden_sources(self) -> None:
        for bad in (
            "IqraEval/QuranMB.v2",
            "QCRI/QASR",
            "MohamedRashad/SADA22",
            "QUD-Technologies/quranic-universal-ayahs",
            "Quran-Lab/tajweedformer-v4",
            "Muno459/some-model",
        ):
            with self.assertRaisesRegex(ValueError, "license firewall"):
                prep.enforce_license_firewall(bad, BLOCKLIST)
        for ok in (
            prep.TLOG_REPO,
            prep.ZAIB_REPO,
            prep.QDAT_BENCH_REPO,
            prep.QUD_REPO,
        ):
            prep.enforce_license_firewall(ok, BLOCKLIST)

    def test_sanitize_id(self) -> None:
        self.assertEqual(prep.sanitize_id("clean-00001-of-00411:42"), "clean-00001-of-00411_42")
        with self.assertRaises(ValueError):
            prep.sanitize_id("bad id with spaces")

    def test_wav_normalization_and_verification(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src.wav"
            dst = Path(tmp) / "dst.wav"
            pcm = make_wav(src, seconds=0.5)
            meta = prep.normalize_wav_file(src, dst)
            self.assertAlmostEqual(meta["audioDurationS"], 0.5, places=4)
            self.assertEqual(meta["pcmSha256"], hashlib.sha256(pcm).hexdigest())
            self.assertEqual(meta["sha256"], prep.sha256_file(dst))
            # Corrupt WAV rejected
            bad = Path(tmp) / "bad.wav"
            bad.write_bytes(b"not a wav")
            with self.assertRaises(Exception):
                prep.inspect_wav(bad)

    def test_clean_seconds_helpers(self) -> None:
        zaib_json = {
            "verses": [
                {"key": "112:1", "words": [
                    {"wordIndex": 1, "startTime": 1000, "endTime": 1500},
                    {"wordIndex": 2, "startTime": 1400, "endTime": 2000},  # overlaps by 100ms
                ]}
            ]
        }
        # First word clipped to [1.0, 1.4] = 0.4, second [1.4, 2.0] = 0.6 -> 1.0s
        self.assertAlmostEqual(prep.compute_zaib_clean_seconds(zaib_json, 5.0), 1.0, places=5)

        qud_truth = {
            "words": [
                {"word": "basmala", "start_s": 0.0, "end_s": 0.4},
                {"word": "112:1:1", "start_s": 0.5, "end_s": 1.5},
                {"word": "112:1:2", "start_s": 2.0, "end_s": 3.0},
            ],
            "non_quran": [{"start_s": 1.0, "end_s": 1.5}],
        }
        # basmala excluded; [0.5, 1.0] (0.5s) + [2.0, 3.0] (1.0s) = 1.5s
        self.assertAlmostEqual(prep.compute_qud_clean_seconds(qud_truth, [], 5.0), 1.5, places=5)
        self.assertEqual(prep.parse_qud_truth_words(qud_truth), [(112, 1, 1), (112, 1, 2)])


class Phase5LoaderCompatibilityTests(unittest.TestCase):
    def test_synthetic_manifest_accepted_by_v2_phase5_eval_loader(self) -> None:
        helper = prep.RefV3Helper(REF_DOC)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sdir = root / p5.INPUTS / "qdat-bench"
            items = []
            for i in range(159):
                cid = f"clip{i:04d}"
                wav = sdir / "audio" / f"{cid}.wav"
                make_wav(wav, seconds=0.1)
                am = prep.inspect_wav(wav)
                conv = helper.convert_legacy_as_said("قَاالُۥۥ لَاا")
                items.append({
                    "id": cid,
                    "device": "learner",
                    "audio": f"audio/{cid}.wav",
                    "durationS": am["audioDurationS"],
                    "audioDurationS": am["audioDurationS"],
                    "sha256": am["sha256"],
                    "pcmSha256": am["pcmSha256"],
                    "mode": "free",
                    "clean": False,
                    "asSaid": conv["asSaid"],
                    "refV3": {
                        "version": "ref-v3",
                        "inventory": "tilawa-atomic-v3",
                        "canonical": conv["asSaid"],
                        "canonicalIds": conv["asSaidIds"],
                        "waqfIds": [conv["asSaidIds"]],
                    },
                })
            prep.write_json_atomic(sdir / "manifest.json", {
                "schema": prep.SCHEMA,
                "suite": "qdat-bench",
                "items": items,
            })
            had_data = hasattr(p5, "DATA")
            orig_data = getattr(p5, "DATA", None)
            try:
                p5.DATA = root
                jobs = p5._suite_jobs("qdat-bench")
                checked = p5.check_expected("qdat-bench", jobs)
                self.assertEqual(checked["items"], 159)
            finally:
                if had_data:
                    p5.DATA = orig_data
                else:
                    delattr(p5, "DATA")


if __name__ == "__main__":
    unittest.main()
