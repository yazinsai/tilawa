"""Unit tests for 100% clean-room raw corpus builder (`tools/v6_raw_helpers.py`, `modal/v6_clean_corpus.py`)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

from v6_raw_helpers import (  # noqa: E402
    RefV6CleanIndex,
    ctc_min_frames,
    group_words_under_limit,
    is_non_hafs_name,
    normalize_arabic,
    parse_tlog_audio_path,
    parse_zaibihassan_rel,
    pause_split_long_wave,
)


def test_clean_corpus_has_zero_legacy_dependencies():
    src = (ROOT / "modal/v6_clean_corpus.py").read_text("utf-8")
    body = src.split('"""', 2)[-1]
    code = "\n".join(l for l in body.splitlines() if not l.strip().startswith("#"))
    for forbidden in (
        "affcf1ab3c9c",
        "/data/generations",
        "manifest-s1.jsonl",
        "tilawa-student",
        "obadx/muaalem-model",
        "ref-v2.json",
        "ref-v3.json",
        "v2_corpus_ingest",
    ):
        assert forbidden not in code, f"Clean-room script must never reference {forbidden!r}"
    assert "V6Firewall" in code
    assert "bootstrap-aligner.pt" in code


def test_non_hafs_riwaya_filter():
    assert is_non_hafs_name("AbdulBaset AbdulSamad (Warsh)")
    assert is_non_hafs_name("Mahmoud Khalil Al-Husari (Qaloon)")
    assert is_non_hafs_name("Al-Douri an Abi Amr")
    assert is_non_hafs_name("رواية ورش عن نافع")
    assert is_non_hafs_name("رواية شعبة عن عاصم")
    assert not is_non_hafs_name("Saud Al Shuraim (Murattal)")
    assert not is_non_hafs_name("Muhammad Siddiq Al Minshawi (Mujawwad)")
    assert not is_non_hafs_name("المصحف المرتل بقصر المنفصل")


def test_tlog_and_zaibi_path_parsers():
    assert parse_tlog_audio_path("100_10_1086409507.flac") == (100, 10, "1086409507")
    assert parse_tlog_audio_path("/tmp/2_255_abc123.wav") == (2, 255, "abc123")
    assert parse_tlog_audio_path("0_1_bad.flac") is None
    assert parse_tlog_audio_path("115_1_bad.flac") is None
    assert parse_zaibihassan_rel("Verses/001/001007.opus") == (1, 7)
    assert parse_zaibihassan_rel("Verses/002/001007.opus") is None


def test_word_grouping_and_pause_split():
    # 5 words, each 10s -> must split into groups of 2 words (<=29.5s)
    spans = [(i * 160000, (i + 1) * 160000) for i in range(5)]
    groups = group_words_under_limit(spans)
    assert groups == [(0, 1), (2, 3), (4, 4)]

    # Single word > 29.5s -> returns None
    assert group_words_under_limit([(0, 31 * 16000)]) is None

    # Pause split picks quiet middle region rather than loud speech
    wav = np.full(40 * 16000, 0.2, dtype=np.float32)
    wav[19 * 16000 : 21 * 16000] = 0.0
    parts = pause_split_long_wave(wav, max_chunk_s=28.0, min_chunk_s=6.0)
    assert len(parts) == 2
    assert 19 * 16000 <= parts[0][1] <= 21 * 16000


def test_ref_v6_clean_index_subspan_and_ctc_min_frames():
    ref = RefV6CleanIndex(ROOT / "packages/core/assets/ref-v6-45.json", load_imlaey=False)
    cw = ref.resolve_ayah(1, 1)
    assert cw is not None and len(cw) == 4
    sub = ref.resolve_subspan(1, 1, 1, "بِسْمِ ٱللَّهِ")
    assert sub == [[1, 1, 0], [1, 1, 1]]
    enc = ref.encode_words(cw, waqf_final=True)
    assert enc is not None and len(enc["ids"]) > 0
    assert ctc_min_frames([1, 2, 2, 3]) == 5
    assert normalize_arabic("بِسْمِ ٱللَّهِ") == "بسم الله"
