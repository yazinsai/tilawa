# /// script
# requires-python = ">=3.12"
# dependencies = ["rapidfuzz==3.14.1", "pytest"]
# ///
"""Deterministic tests for the frozen `bench-v2` blocklist & license firewall.

    uv run --python cpython-3.12-macos-aarch64-none --with rapidfuzz==3.14.1 --with pytest pytest tools/test_bench_v2_blocklist.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_v2_blocklist import (  # noqa: E402
    OUT,
    is_blocked_help_clip,
    is_blocked_help_speaker,
    is_blocked_qdat,
    is_blocked_reciter,
    is_blocked_tlog,
    is_forbidden_source,
    load_blocklist,
)


@pytest.fixture(scope="module")
def bl() -> dict:
    assert OUT.exists(), f"Missing frozen blocklist {OUT}"
    return load_blocklist(OUT)


def test_blocklist_frozen_counts(bl: dict) -> None:
    c = bl["counts"]
    assert c["labRecitersTotal"] == 32
    assert c["labRecitersPractice"] == 16
    assert c["labRecitersExam"] == 16
    assert c["zaibihassanReciters"] == 15
    assert c["quranLabReciters"] == 3
    assert c["totalNamedProfessionalReciters"] == 50
    assert c["qdatBenchClipIds"] == 159
    assert c["qdatBenchUniquePcmSha256"] == 158
    assert c["qdatBenchSpeakerPrefixes"] == 159
    assert c["goldPerTlogClips"] == 191
    assert c["goldPerHelpClips"] == 42
    assert c["helpV1EvalSpeakersAll"] == 30
    assert c["helpV1EvalSpeakersScored"] == 29
    assert c["helpV1EvalClipsScored"] == 388
    assert c["helpV1EvalClipsAll"] == 413
    assert c["juz1To13PrivateFiles"] == 14
    assert c["juz1To13PrivateSpeakers"] == 1
    assert c["fieldEvalV2Sessions"] == 84
    assert c["fieldEvalV2Contributors"] == 67
    assert c["fieldEvalV2Minutes"] == 174.22
    assert c["fieldEvalV2SessionsTarget"] == 84
    assert c["forbiddenSources"] == 6

    # Verify list lengths match declared counts
    assert len(bl["namedReciters"]["labV1"]) == 32
    assert len(bl["namedReciters"]["zaibihassanV1"]["reciters"]) == 15
    assert len(bl["namedReciters"]["quranLabV1"]["reciters"]) == 3
    assert len(bl["qdatBench"]["clipIds"]) == 159
    assert len(bl["goldPerV1"]["tlogKeys"]) == 191
    assert len(bl["goldPerV1"]["helpClipIds"]) == 42
    assert len(bl["helpV1Eval"]["speakersAll"]) == 30
    assert len(bl["helpV1Eval"]["speakersScored"]) == 29
    assert len(bl["helpV1Eval"]["clipIdsScored"]) == 388
    fe = bl["fieldEvalV2"]
    assert fe["status"] == "frozen_private_split"
    assert fe["splitPath"] == "splits/help-v2-split.json"
    assert fe["sessionCount"] == 84
    assert fe["contributorCount"] == 67
    assert fe["durationMinutes"] == 174.22
    assert fe["contributorHashes"] == []
    assert fe["sessionIds"] == []


@pytest.mark.parametrize(
    "name_en,name_ar",
    [
        ("Ibrahim Al-Asiri", ""),
        ("", "إبراهيم العسيري"),
        ("Khalid Abdulkafi", ""),
        ("AbdulBari ath-Thubaity (Murattal)", ""),
        ("Abdelbari Al-Toubayti", ""),
        ("Idris Abkar", ""),
        ("Fatih Seferagic", ""),
        ("Peshawa Qadir al-Kurdi", ""),
        ("Salman Obaid Al Mutairi", ""),
        ("Hasan Saleh", ""),
    ],
)
def test_blocked_named_reciters_match_across_spellings(bl: dict, name_en: str, name_ar: str) -> None:
    hit = is_blocked_reciter(bl, name_en=name_en, name_ar=name_ar)
    assert hit is not None, f"Expected reciter ({name_en!r}, {name_ar!r}) to be blocked"


@pytest.mark.parametrize(
    "name_en,name_ar",
    [
        ("Mahmoud Khalil Al-Husary", "محمود خليل الحصري"),
        ("Mohamed Siddiq El-Minshawi", "محمد صديق المنشاوي"),
        ("Abdul Basit Abdul Samad", "عبد الباسط عبد الصمد"),
        ("Mishary Rashid Alafasy", "مشاري راشد العفاسي"),
    ],
)
def test_allowed_training_reciters_not_falsely_blocked(bl: dict, name_en: str, name_ar: str) -> None:
    assert is_blocked_reciter(bl, name_en=name_en, name_ar=name_ar) is None


def test_tlog_help_and_qdat_clip_speaker_blocking(bl: dict) -> None:
    # gold-per-v1-exclude.txt samples
    assert is_blocked_tlog(bl, "clean-00011-of-00411", 321)
    assert is_blocked_tlog(bl, "unclean-00330-of-00332", 820)
    assert not is_blocked_tlog(bl, "clean-00001-of-00411", 0)

    # help v1 eval speaker & clip blocking (including the 30th unscored-only eval speaker)
    assert is_blocked_help_speaker(bl, "07e6fcff65504cb58e7e")
    assert is_blocked_help_speaker(bl, "716d474d66194dd994ae")
    assert not is_blocked_help_speaker(bl, "nonexistent-train-speaker")
    assert is_blocked_help_clip(bl, bl["helpV1Eval"]["clipIdsScored"][0])
    assert is_blocked_help_clip(bl, bl["goldPerV1"]["helpClipIds"][0])

    # qdat_bench clip, hash, and speaker-disjoint blocking
    assert is_blocked_qdat(bl, clip_id="95dae92b")
    assert is_blocked_qdat(bl, pcm_sha256="df51e1dc47d6b9c1e2cda28e6a4d8ff68bec99b6e46c9a0ef8bea535af097608")
    # Different take from held-out speaker s0 is blocked under speaker_disjoint=True
    assert is_blocked_qdat(bl, original_id="s0_9", speaker_disjoint=True)
    assert not is_blocked_qdat(bl, original_id="s0_9", speaker_disjoint=False)


@pytest.mark.parametrize(
    "repo",
    [
        "Quran-Lab/zipformer_p-arabic-v3",
        "Quran-Lab/tajweedformer-v4",
        "Quran-Lab/quran-g2p",
        "Quran-Lab/quran-tajweed-phonetics",
        "Muno459/something",
        "QUD-Technologies/quranic-universal-ayahs",
        "IqraEval/QuranMB.v2",
        "QCRI/QASR",
        "MohamedRashad/SADA22",
    ],
)
def test_license_firewall_blocks_forbidden_sources(bl: dict, repo: str) -> None:
    assert is_forbidden_source(bl, repo) is not None


@pytest.mark.parametrize(
    "repo",
    [
        "tarteel-ai/tlog",
        "obadx/muaalem-annotated-v3",
        "zaibihassan/Quranic-Recitation-Data",
        "facebook/w2v-bert-2.0",
        "rabah2026/Quran-Ayah-Corpus",
    ],
)
def test_license_firewall_allows_permissive_sources(bl: dict, repo: str) -> None:
    assert is_forbidden_source(bl, repo) is None


@pytest.mark.parametrize(
    "name_en,name_ar,reciter_id",
    [
        ("Sahl Yassin", "", ""),
        ("", "سهل ياسين", ""),
        ("Sahl Yasin (Murattal)", "", ""),
        ("", "", "shl.ysn"),
        ("Akram AlAlaqimy", "", ""),
        ("Akram Al-Alaqmy", "", ""),
        ("", "أكرم العلاقمي", ""),
        ("", "", "akrm.alkm"),
        ("", "", "akrm.akm"),
        ("Abdul Muhsin Al-Qasim", "", ""),
        ("Abdulmohsen Al-Qasim", "", ""),
        ("", "عبدالمحسن القاسم", ""),
        ("", "", "abtmhsn.ksm"),
    ],
)
def test_quran_lab_held_out_reciters_blocked(bl: dict, name_en: str, name_ar: str, reciter_id: str) -> None:
    hit = is_blocked_reciter(bl, name_en=name_en, name_ar=name_ar, reciter_id=reciter_id)
    assert hit is not None, f"Expected Quran Lab reciter ({name_en!r}, {name_ar!r}, {reciter_id!r}) to be blocked"


def test_training_data_blocklist_filters_quran_lab_corpus_ids() -> None:
    from v2_training_data import is_blocked_entry, load_blocklist_sets

    sets = load_blocklist_sets(OUT)
    for source in ("fawazahmed0/quran-audio", "Salama1429/everyayah", "rabah2026/Quran-Ayah-Corpus", "zaibihassan/Quranic-Recitation-Data"):
        for rid in ("shl.ysn", "akrm.alkm", "akrm.akm", "abtmhsn.ksm", "Sahl Yassin", "Akram AlAlaqimy", "Abdul Muhsin Al-Qasim"):
            assert is_blocked_entry({"source": source, "reciter_id": rid, "uid": "u1"}, sets), (source, rid)

    # Neighboring non-held-out reciters must NOT be falsely blocked.
    for rid in ("ysn.jzr", "rn.mhsn", "mhm.hsr"):
        assert not is_blocked_entry({"source": "fawazahmed0/quran-audio", "reciter_id": rid, "uid": "u2"}, sets), rid


def test_apply_ref_v3_patch_refreshes_only_six_patched_ayahs() -> None:
    from v2_training_data import REF_V3_PATCHED_AYAHS, apply_ref_v3_patch, load_ref_v3_patch

    ref_path = OUT.parent.parent / "packages/core/assets/ref-v3.json"
    patch = load_ref_v3_patch(ref_path)
    assert set(patch) == set(REF_V3_PATCHED_AYAHS)

    # Canonical single-ayah clean_mushaf entry for 4:171 gets fixed ref_v3_ids & aux.
    stale = {
        "uid": "u4171",
        "bucket": "clean_mushaf",
        "surah": 4,
        "ayah": 171,
        "ayah_end": 171,
        "complete_ayah": True,
        "waqf_final": True,
        "ref_v3_ids": [1, 2, 3],
        "target_ids": [1, 2, 3],
        "aux": {"gem": "000", "madd": "000", "tafkheem": "000", "ghunna": "000", "qalqalah": "000"},
    }
    fixed = apply_ref_v3_patch(stale, patch)
    exp_ids, exp_aux = patch[(4, 171)]
    assert fixed["ref_v3_ids"] == exp_ids
    assert fixed["target_ids"] == exp_ids
    assert fixed["aux"] == exp_aux

    # Reclaimed as-said entries and non-patched ayahs stay untouched.
    reclaimed = {**stale, "target_kind": "ensemble_as_said_reclaimed", "bucket": "phone_crowd"}
    assert apply_ref_v3_patch(reclaimed, patch)["ref_v3_ids"] == [1, 2, 3]
    other = {**stale, "surah": 1, "ayah": 1, "ayah_end": 1}
    assert apply_ref_v3_patch(other, patch)["ref_v3_ids"] == [1, 2, 3]
