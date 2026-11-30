# /// script
# requires-python = ">=3.12"
# dependencies = ["pytest"]
# ///
"""Deterministic tests for the clean-room broad-Arabic G2P (`tools/v2_arabic_g2p.py`).

    uv run --with pytest pytest tools/test_v2_arabic_g2p.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v2_arabic_g2p import CHAR_ID, COMPACT, g2p  # noqa: E402

REF = Path(__file__).resolve().parent.parent / "packages/core/assets/ref-v3.json"

CASES = [
    # (diacritized MSA, expected ref-v3 compact)
    ("ذَهَبَ الْوَلَدُ إِلَى الْمَدْرَسَةِ", "ذaهaبa|لوaلaدu|ءiلa|لمaدرaسaه"),     # moon ال, iltiqa', pausal ة
    ("الشَّمْسُ مُشْرِقَةٌ", "ءaشaمسu|مuشرiقaه"),                                # sun ال (iso), tanween ة at pause
    ("قَرَأْتُ كِتَابًا", "قaرaءتu|كiتAبA"),                                     # hamza seat, tanween fath -> A
    ("هَذَا بَيْتٌ كَبِيرٌ، وَالْحَدِيقَةُ جَمِيلَةٌ.", "هAذA|بaيتuن|كaبIر|وaلحaدIقaتu|جaمIلaه"),  # hidden alef, pause at ،
    ("اسْتَخْدَمَ الطُّلَّابُ الْحَاسُوبَ فِي الْمَكْتَبَةِ", "ءiستaخدaمa|طuلAبu|لحAسUبa|فi|لمaكتaبaه"),
    ("مِنْ الْمَدْرَسَةِ", "مiنa|لمaدرaسaه"),                                    # helper fatha after من
    ("عَلَيْهِمْ الْكِتَابُ", "عaلaيهiمu|لكiتAب"),                               # helper damma on plural م
    ("لِلشَّمْسِ وَلِلْقَمَرِ", "لiشaمسi|وaلiلقaمaر"),                             # li + al, sun and moon
    ("سَأَلَ عَنْ آبَائِهِمْ", "سaءaلa|عaن|ءAبAءiهiم"),                            # آ -> ءA, ئ -> ء
    ("ذَهَبَ زَيْدٌ إِلَى السُّوقِ يَوْمَ الْجُمُعَةِ", "ذaهaبa|زaيدuن|ءiلa|سUقi|يaومa|لجuمuعaه"),  # diphthong glide
    ("سُئِلَ الْمُؤَذِّنُ", "سuءiلa|لمuءaذiن"),                                   # ؤ ئ -> ء, shadda
    ("كَتَبُوا الدَّرْسَ", "كaتaبu|دaرس"),                                       # silent alef after waw al-jama'a
    ("أَنْتَ فِي الْبَيْتِ", "ءaنتa|فi|لبaيت"),
]


@pytest.mark.parametrize("text,want", CASES)
def test_msa_sentences(text, want):
    r = g2p(text)
    assert r.text == want
    assert r.ids == [COMPACT.index(c) + 1 for c in r.text]
    assert len(r.gem) == len(r.ids) and len(r.words) == r.text.count("|") + 1


@pytest.mark.parametrize("text,_", CASES)
def test_invariants(text, _):
    r = g2p(text)
    assert all(r.text[i] != r.text[i - 1] for i in range(1, len(r.text)))  # zero repeated tokens
    assert all(1 <= i <= 37 for i in r.ids) and set(r.text) <= set(COMPACT)
    for w in r.text.split("|"):
        assert w and w[0] not in "aiuAIU"  # never vowel-initial
    assert all(g == 0 for g, c in zip(r.gem, r.text) if c in "|aiuAIU~")


def test_shadda_is_gem_not_a_repeat():
    r = g2p("رَبِّ", pausal_end=False)
    assert r.text == "رaبi" and r.gem == [0, 0, 1, 0]
    r = g2p("الشَّمْسُ")
    assert r.text[2] == "ش" and r.gem[2] == 1
    r = g2p("الْقَمَرُ")  # moon letter: ل stays, no gemination
    assert r.text == "ءaلقaمaر" and sum(r.gem) == 0
    r = g2p("مَمْلُوكٌ مَمَّا")
    assert "مم" not in r.text


def test_taa_marbuta_and_pausal_switches():
    assert g2p("مَدْرَسَةٌ كَبِيرَةٌ").text == "مaدرaسaتuن|كaبIرaه"
    assert g2p("مَدْرَسَةٌ كَبِيرَةٌ", pausal_end=False).text == "مaدرaسaتuن|كaبIرaتuن"
    assert g2p("كَتَبَ، ثُمَّ نَامَ").text == "كaتaب|ثuمa|نAم"
    assert g2p("كَتَبَ، ثُمَّ نَامَ", pause_at_punct=False).text == "كaتaبa|ثuمa|نAم"


def test_hamzat_wasl_onset_depends_on_pause():
    assert g2p("الْبَيْتُ").text == "ءaلبaيت"                     # utterance-initial: iso onset
    assert g2p("فِي الْبَيْتِ").text == "فi|لبaيت"                # connected: wasl dropped, long vowel shortened
    assert g2p("قَالَ، الْبَيْتُ").text == "قAل|ءaلبaيت"          # after a pause: onset returns
    assert g2p("انْطَلَقَ").text == "ءiنطaلaق"  # MSA: plain ن, no Quranic ikhfaa
    assert g2p("اُكْتُبْ").text == "ءuكتuب"


def test_foreign_fallback():
    r = g2p("رَأَيْتُ Google فِي 2020")
    assert r.text == "رaءaيتu|~|فI|~" and r.words == ["رَأَيْتُ", "Google", "فِي", "2020"]
    assert g2p("ڤِيدْيُو").text == "~"


def test_matches_ref_v3_on_shared_phrases():
    """Quranic phrases written in plain MSA diacritics map to the same ref-v3 forms (independent rule paths)."""
    ayahs = {(a["s"], a["a"]): a for a in json.loads(REF.read_text("utf-8"))["ayahs"]}
    assert g2p("بِسْمِ اللَّهِ الرَّحْمَنِ الرَّحِيمِ").text == ayahs[(1, 1)]["p"]
    assert g2p("الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ").text == ayahs[(1, 2)]["p"]
    assert g2p("مَالِكِ يَوْمِ الدِّينِ").text == ayahs[(1, 4)]["p"]
    assert g2p("قُلْ هُوَ اللَّهُ أَحَدٌ").text == ayahs[(112, 1)]["p"]


def test_empty_and_whitespace():
    r = g2p("  ،  ")
    assert r.text == "" and r.ids == [] and r.words == []
    assert set(CHAR_ID) == set(COMPACT)
