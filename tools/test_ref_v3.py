# /// script
# requires-python = ">=3.12"
# dependencies = ["quran-transcript==0.6.4", "pytest"]
# ///
"""Deterministic tests for clean-room `ref-v3` atomic inventory, factorized aux, and MIT waqf rules.

    uv run --python cpython-3.12-macos-aarch64-none --with quran-transcript==0.6.4 --with pytest pytest tools/test_ref_v3.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_ref_v3 import (  # noqa: E402
    CHAR_TO_ID,
    CONSONANTS,
    GHUNNA_CLASSES,
    ID_TO_SYMBOL,
    INDEX_VERSION,
    INVENTORY_ID,
    LONG_VOWELS,
    MADD_CLASSES,
    QALQALAH_CLASSES,
    SHORT_VOWELS,
    SYMBOL_TO_ID,
    TAFKHEEM_CLASSES,
    VOCAB,
    VOCAB_SIZE,
    compact_to_symbols,
    decode_compact,
    decode_ids,
    encode_compact,
    encode_symbols,
    generate_word_waqf,
)

ROOT = Path(__file__).resolve().parent.parent
REF_V3_PATH = ROOT / "packages/core/assets/ref-v3.json"
REF_V2_PATH = ROOT / "packages/core/assets/ref-v2.json"


@pytest.fixture(scope="module")
def ref_v3() -> dict:
    assert REF_V3_PATH.exists(), f"Missing frozen artifact {REF_V3_PATH}"
    return json.loads(REF_V3_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def ref_v2() -> dict:
    return json.loads(REF_V2_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def ayah_map(ref_v3: dict) -> dict[tuple[int, int], dict]:
    return {(a["s"], a["a"]): a for a in ref_v3["ayahs"]}


def _word_span(ayah: dict, word_idx_0: int) -> str:
    o = ayah["o"]
    if word_idx_0 < 0:
        word_idx_0 += len(o)
    lo = o[word_idx_0]
    hi = o[word_idx_0 + 1] - 1 if word_idx_0 + 1 < len(o) else len(ayah["p"])
    return ayah["p"][lo:hi]


def _word_aux(ayah: dict, word_idx_0: int, field: str) -> str:
    o = ayah["o"]
    if word_idx_0 < 0:
        word_idx_0 += len(o)
    lo = o[word_idx_0]
    hi = o[word_idx_0 + 1] - 1 if word_idx_0 + 1 < len(o) else len(ayah["p"])
    return ayah["aux"][field][lo:hi]


# ---------------------------------------------------------------------------
# 1. Strict Token-Count & ID-Stability Contract
# ---------------------------------------------------------------------------

def test_vocab_contract_frozen_ids_and_count(ref_v3: dict) -> None:
    expected_symbols = [
        "blank",
        "|",
        "ء", "ب", "ت", "ث", "ج", "ح", "خ", "د", "ذ", "ر", "ز", "س", "ش", "ص",
        "ض", "ط", "ظ", "ع", "غ", "ف", "ق", "ك", "ل", "م", "ن", "ه", "و", "ي",
        "ں",
        "a", "i", "u",
        "aa", "ii", "uu",
        "foreign",
    ]
    assert VOCAB_SIZE == 38
    assert len(expected_symbols) == 38
    assert list(ID_TO_SYMBOL) == expected_symbols
    assert [e["id"] for e in VOCAB] == list(range(38))
    assert [e["symbol"] for e in VOCAB] == expected_symbols

    inv = ref_v3["inventory"]
    assert ref_v3["version"] == INDEX_VERSION == "ref-v3"
    assert ref_v3["license"] == "MIT"
    assert inv["id"] == INVENTORY_ID == "tilawa-atomic-v3"
    assert inv["size"] == 38
    assert [e["symbol"] for e in inv["vocab"]] == expected_symbols
    assert [e["id"] for e in inv["vocab"]] == list(range(38))

    # Exact ID anchor checks
    assert SYMBOL_TO_ID["blank"] == 0
    assert SYMBOL_TO_ID["|"] == 1
    assert SYMBOL_TO_ID["ء"] == 2
    assert SYMBOL_TO_ID["ي"] == 29
    assert SYMBOL_TO_ID["ں"] == 30
    assert SYMBOL_TO_ID["a"] == 31
    assert SYMBOL_TO_ID["i"] == 32
    assert SYMBOL_TO_ID["u"] == 33
    assert SYMBOL_TO_ID["aa"] == 34
    assert SYMBOL_TO_ID["ii"] == 35
    assert SYMBOL_TO_ID["uu"] == 36
    assert SYMBOL_TO_ID["foreign"] == 37


def test_encode_decode_roundtrip() -> None:
    sample = "بiسمi|لAهi|رaحمAنi|رaحIم"
    ids = encode_compact(sample)
    assert decode_compact(ids) == sample
    syms = decode_ids(ids)
    assert encode_symbols(syms) == ids
    assert compact_to_symbols(sample) == syms
    assert "|" in syms and "aa" in syms and "ii" in syms


# ---------------------------------------------------------------------------
# 2. Full 6,236-Ayah Quran Coverage & Round-Trip Alignment with ref-v2
# ---------------------------------------------------------------------------

def test_full_quran_coverage_no_unknowns_no_repeats_and_ref_v2_alignment(ref_v3: dict, ref_v2: dict) -> None:
    ayahs_v3 = ref_v3["ayahs"]
    ayahs_v2 = ref_v2["ayahs"]
    assert len(ayahs_v3) == 6236
    assert len(ayahs_v3) == len(ayahs_v2)

    valid_chars = set(CHAR_TO_ID)
    valid_gem = {"0", "1"}
    valid_madd = {str(k) for k in MADD_CLASSES}
    valid_tafk = {str(k) for k in TAFKHEEM_CLASSES}
    valid_ghunna = {str(k) for k in GHUNNA_CLASSES}
    valid_qalq = {str(k) for k in QALQALAH_CLASSES}

    total_words = 0
    for a3, a2 in zip(ayahs_v3, ayahs_v2, strict=True):
        # Exact round-trip alignment with ref-v2 surah, ayah, and word list
        assert (a3["s"], a3["a"]) == (a2["s"], a2["a"])
        assert a3["w"] == a2["w"]

        n_words = len(a3["w"])
        total_words += n_words
        p = a3["p"]
        o = a3["o"]
        aux = a3["aux"]

        assert len(o) == n_words
        assert len(a3["waqf"]) == n_words
        assert len(a3["wm"]) == n_words
        assert len(a3["iso"]) == n_words
        assert p.count("|") == n_words - 1

        # Zero unknown chars & zero consecutive identical symbols in primary CTC stream
        assert set(p) <= valid_chars
        for k in range(len(p) - 1):
            assert p[k] != p[k + 1], f"{a3['s']}:{a3['a']} repeated token {p[k]!r} at {k} in {p!r}"

        # Exact aux alignment & domain checks
        for field, allowed in (
            ("gem", valid_gem),
            ("madd", valid_madd),
            ("tafkheem", valid_tafk),
            ("ghunna", valid_ghunna),
            ("qalqalah", valid_qalq),
        ):
            s = aux[field]
            assert len(s) == len(p), f"{a3['s']}:{a3['a']} aux.{field} length mismatch"
            assert set(s) <= allowed

        # Every word span is non-empty, starts with a consonant/nasal (never a vowel),
        # is separated by `|`, and all waqf/iso/we forms are valid & run-free.
        for wi in range(n_words):
            span = _word_span(a3, wi)
            assert len(span) > 0, f"Empty span at {a3['s']}:{a3['a']}:{wi+1}"
            assert span[0] not in (SHORT_VOWELS | LONG_VOWELS), (
                f"Word starts with vowel at {a3['s']}:{a3['a']}:{wi+1} ({a3['w'][wi]}): {span!r}"
            )
            assert "|" not in span
            if wi + 1 < n_words:
                assert p[o[wi + 1] - 1] == "|"
            assert len(a3["waqf"][wi]) >= 1
            assert len(a3["iso"][wi]) >= 1
            for form in a3["waqf"][wi] + a3["iso"][wi]:
                assert len(form) > 0
                assert set(form) <= valid_chars
                assert "|" not in form
                for k in range(len(form) - 1):
                    assert form[k] != form[k + 1]
                # No waqf form may end in a short vowel
                assert form[-1] not in SHORT_VOWELS, f"{a3['s']}:{a3['a']}:{wi+1} waqf ends in short vowel: {form!r}"

        we = a3["we"]
        assert len(we) > 0 and set(we) <= valid_chars and "|" not in we
        for k in range(len(we) - 1):
            assert we[k] != we[k + 1]

    assert total_words == 77433


# ---------------------------------------------------------------------------
# 3. Comprehensive Legal Waqf & Hafs Phonology Tests
# ---------------------------------------------------------------------------

def test_al_fatiha_basmala_shamsiyya_qamariyya_and_waqf(ayah_map: dict) -> None:
    # 1:1 Basmala: بِسْمِ ٱللَّهِ ٱلرَّحْمَـٰنِ ٱلرَّحِيمِ
    a11 = ayah_map[(1, 1)]
    assert a11["p"] == "بiسمi|لAهi|رaحمAنi|رaحIم"
    assert a11["waqf"][0] == ["بiسم"]           # final short kasra -> sukun
    assert a11["waqf"][1] == ["لAه"]            # connected onset (no ءa), final kasra -> sukun
    assert a11["iso"][1] == ["ءaلAه"]           # isolated ibtida restores ءa
    assert a11["waqf"][2] == ["رaحمAن"]         # shamsiyya connected onset + waqf sukun
    assert a11["iso"][2] == ["ءaرaحمAن"]        # shamsiyya ibtida + waqf sukun
    assert a11["waqf"][3] == ["رaحIم"]          # ayah-end waqf
    assert a11["wm"][3] == 5                    # madd 'arid lis-sukun
    assert a11["we"] == "رaحIمi"                # ayah-end wasl keeps kasra
    # Lam of Allah after kasra (بِسْمِ ٱللَّهِ) is moraqaq (0) and geminated (1)
    assert _word_aux(a11, 1, "gem")[0] == "1"
    assert _word_aux(a11, 1, "tafkheem")[0] == "0"

    # 1:2 Al-Hamdu lillahi rabbi l-'alamin (qamariyya vs shamsiyya)
    a12 = ayah_map[(1, 2)]
    assert a12["p"] == "ءaلحaمدu|لiلAهi|رaبi|لعAلaمIن"
    assert a12["waqf"][0] == ["ءaلحaمد"]        # damma -> sukun
    assert a12["waqf"][2] == ["رaب"]            # shadda at waqf: gem preserved in aux
    assert a12["waqf"][3] == ["لعAلaمIن"]       # qamariyya retains ل
    assert a12["iso"][3] == ["ءaلعAلaمIن"]      # isolated restores ءa
    assert a12["wm"][3] == 5                    # aarid

    # 1:4 Maliki yawmi d-din (madd leen on يَوْمِ at waqf)
    a14 = ayah_map[(1, 4)]
    assert a14["waqf"][0] == ["مAلiك"]
    assert a14["waqf"][1] == ["يaوم"]
    assert a14["wm"][1] == 6                    # leen at waqf on يَوْمِ

    # 1:7 Wa la d-dallin (6-count madd lazim inside ٱلضَّآلِّينَ)
    a17 = ayah_map[(1, 7)]
    assert "4" in _word_aux(a17, 8, "madd")     # LazemMaddRule on ضَآ
    assert "5" in _word_aux(a17, 8, "madd")     # AaredMaddRule on لِّينَ


def test_al_baqarah_muqattaah_tanween_and_iltiqa(ayah_map: dict) -> None:
    # 2:1 الٓمٓ: single Uthmani word, 0 internal `|`, two 6-count lazim madds + geminated meem with held ghunna
    a21 = ayah_map[(2, 1)]
    assert len(a21["w"]) == 1
    assert "|" not in a21["p"]
    assert a21["p"] == "ءaلiفلAمIم"
    assert a21["aux"]["madd"].count("4") == 2   # both A and I are lazim (6-count)
    # Interior meem (idx 7: 0=ء,1=a,2=ل,3=i,4=ف,5=ل,6=A,7=م,8=I,9=م) is geminated with held ghunna
    assert a21["p"][7] == "م"
    assert a21["aux"]["gem"][7] == "1"
    assert a21["aux"]["ghunna"][7] == "2"

    # 2:2 هُدًۭى لِّلْمُتَّقِينَ: tanween fath on alif maqsurah -> `aa` at waqf
    a22 = ayah_map[(2, 2)]
    assert _word_span(a22, 5) == "هuدa"         # in wasl before لّ, tanween assimilates into لّ
    assert a22["waqf"][5] == ["هuدA"]           # at waqf, madd iwad -> `aa`

    # 2:5 مِّن رَّبِّهِمْ: assimilated noon restored at waqf
    a25 = ayah_map[(2, 5)]
    assert _word_span(a25, 3) == "مi"           # in wasl, noon assimilated into رَّبِّهِمْ
    assert a25["waqf"][3] == ["مiن"]            # at waqf, noon restored!

    # 2:11 فِى ٱلْأَرْضِ: iltiqa-shortened `فi` in wasl restores long `فI` at waqf
    a211 = ayah_map[(2, 11)]
    fi_idx = a211["w"].index("فِى")
    assert _word_span(a211, fi_idx) == "فi"     # shortened before hamzat al-wasl
    assert a211["waqf"][fi_idx] == ["فI"]       # long vowel restored at waqf!

    # 2:22 مَآءًۭ: hamza + tanween fath -> `aa` (madd iwad)
    a222 = ayah_map[(2, 22)]
    maa_idx = a222["w"].index("مَآءًۭ")
    assert a222["waqf"][maa_idx] == ["مAءA"]


def test_al_ikhlas_waqf_qalqalah_silah_and_tanween(ayah_map: dict) -> None:
    # 112:1 قُلْ هُوَ ٱللَّهُ أَحَدٌ
    a1 = ayah_map[(112, 1)]
    assert a1["p"] == "قuل|هuوa|لAهu|ءaحaد"
    assert a1["aux"]["tafkheem"][a1["o"][2]] == "2"  # Lam of Allah after fatha (هُوَ ٱللَّهُ) is mofakham!
    assert a1["aux"]["qalqalah"][-1] == "2"          # د at waqf = qalqalah kubra
    assert a1["we"] == "ءaحaدuن"                     # in wasl, tanween damm -> u + ن

    # 112:4 وَلَمْ يَكُن لَّهُۥ كُفُوًا أَحَدٌۢ
    a4 = ayah_map[(112, 4)]
    assert a4["waqf"][2] == ["لaه"]             # silah `ۥ` drops at waqf
    assert _word_span(a4, 2) == "لaهU"          # silah preserved in wasl
    assert a4["waqf"][3] == ["كuفuوA"]          # tanween fath -> `aa` (iwad)
    assert a4["waqf"][4] == ["ءaحaد"]           # tanween damm + iqlab -> sukun


def test_taa_marbuta_vs_open_taa_including_iqlab_bugfix(ayah_map: dict) -> None:
    # All 10 Quranic `ةًۢ` words (taa marbuta + tanween fath + meem iqlab) MUST end in `ه`, NEVER `تA`!
    for s, a_idx, w1 in (
        (2, 249, 23),   # غُرْفَةًۢ
        (2, 249, 55),   # كَثِيرَةًۢ
        (3, 34, 1),     # ذُرِّيَّةًۢ
        (9, 66, 13),    # طَآئِفَةًۢ
        (18, 74, 10),   # زَكِيَّةًۢ
        (27, 52, 3),    # خَاوِيَةًۢ
        (29, 35, 4),    # ءَايَةًۢ
        (43, 28, 2),    # كَلِمَةًۢ
        (46, 28, 9),    # ءَالِهَةًۢ
        (59, 7, 20),    # دُولَةًۢ
    ):
        ayah = ayah_map[(s, a_idx)]
        wi = w1 - 1
        assert ayah["waqf"][wi][0].endswith("ه"), f"{s}:{a_idx}:{w1} ({ayah['w'][wi]}) -> {ayah['waqf'][wi]}"
        assert ayah["iso"][wi][0].endswith("ه"), f"{s}:{a_idx}:{w1} iso -> {ayah['iso'][wi]}"

    # Regular taa marbuta with fatha, damma, kasra, tanween fath/damm/kasr -> `ه` at waqf
    assert generate_word_waqf("رَحْمَةًۭ")["waqf"] == ["رaحمaه"]
    assert generate_word_waqf("رَحْمَةُ")["waqf"] == ["رaحمaه"]
    assert generate_word_waqf("بِٱلْحِكْمَةِ")["waqf"] == ["بiلحiكمaه"]
    assert generate_word_waqf("جَنَّةٍ")["waqf"] == ["جaنaه"]

    # Uthmani open taa (taa maftuha) MUST stay `ت` at waqf (2:218 رَحْمَتَ)
    a218 = ayah_map[(2, 218)]
    rahmat_idx = a218["w"].index("رَحْمَتَ")
    assert a218["waqf"][rahmat_idx] == ["رaحمaت"]


def test_hafs_seven_alifs_and_special_stops(ayah_map: dict) -> None:
    # 1. أَنَا۠ (2:258:21): wasl = `ءaنa`, waqf = `ءaنA`
    a258 = ayah_map[(2, 258)]
    assert _word_span(a258, 20) == "ءaنa"
    assert a258["waqf"][20] == ["ءaنA"]

    # 2. لَّـٰكِنَّا۠ (18:38:1): wasl = `لAكiنa`, waqf = `لAكiنA`
    a1838 = ayah_map[(18, 38)]
    assert _word_span(a1838, 0) == "لAكiنa"
    assert a1838["waqf"][0] == ["لAكiنA"]

    # 3. ٱلظُّنُونَا۠ (33:10:16): waqf = `ظuنUنA`, wasl_end = `ظuنUنa`
    a3310 = ayah_map[(33, 10)]
    assert a3310["waqf"][-1] == ["ظuنUنA"]
    assert a3310["iso"][-1] == ["ءaظuنUنA"]
    assert a3310["we"] == "ظuنUنa"

    # 4. ٱلرَّسُولَا۠ (33:66:11)
    a3366 = ayah_map[(33, 66)]
    assert a3366["waqf"][-1] == ["رaسUلA"]
    assert a3366["we"] == "رaسUلa"

    # 5. ٱلسَّبِيلَا۠ (33:67:8)
    a3367 = ayah_map[(33, 67)]
    assert a3367["waqf"][-1] == ["سaبIلA"]
    assert a3367["we"] == "سaبIلa"

    # 6. قَوَارِيرَا۠ (76:15:8) HAS alif at waqf vs قَوَارِيرَا۟ (76:16:1) NO alif at waqf
    a7615 = ayah_map[(76, 15)]
    assert a7615["waqf"][-1] == ["قaوAرIرA"]
    assert a7615["we"] == "قaوAرIرa"
    a7616 = ayah_map[(76, 16)]
    assert a7616["waqf"][0] == ["قaوAرIر"]
    assert _word_span(a7616, 0) == "قaوAرIرa"

    # 7. سَلَـٰسِلَا۟ (76:4:4): TWO legal Hafs waqf forms (hadhf + ithbat)
    a764 = ayah_map[(76, 4)]
    assert a764["waqf"][3] == ["سaلAسiل", "سaلAسiلA"]
    assert a764["iso"][3] == ["سaلAسiل", "سaلAسiلA"]

    # Additional special Hafs words:
    # 27:36 ءَاتَىٰنِۦَ -> both ithbat and hadhf
    a2736 = ayah_map[(27, 36)]
    atani_idx = a2736["w"].index("ءَاتَىٰنِۦَ")
    assert set(a2736["waqf"][atani_idx]) == {"ءAتAنI", "ءAتAن"}

    # 49:11 ٱلِٱسْمُ -> both ibtida forms in iso
    a4911 = ayah_map[(49, 11)]
    ism_idx = a4911["w"].index("ٱلِٱسْمُ")
    assert set(a4911["iso"][ism_idx]) == {"ءaلiسم", "لiسم"}

    # 24:31 أَيُّهَ (written without alif) -> ends in `ه`
    a2431 = ayah_map[(24, 31)]
    ayyuha_idx = a2431["w"].index("أَيُّهَ")
    assert a2431["waqf"][ayyuha_idx] == ["ءaيuه"]

    # Silent alifs (`۟` skoon mustadeer): ثَمُودَا۟ (11:68) -> no alif
    a1168 = ayah_map[(11, 68)]
    thamud_idx = next(i for i, w in enumerate(a1168["w"]) if "ثَمُودَا۟" in w)
    assert a1168["waqf"][thamud_idx] == ["ثaمUد"]

    # 11:41 imalah (مَجْر۪ىٰهَا), 41:44 tasheel (ءَا۬عْجَمِىٌّۭ), 75:27 & 83:14 sakt
    a1141 = ayah_map[(11, 41)]
    assert _word_span(a1141, 5) == "مaجرAهA"
    a4144 = ayah_map[(41, 44)]
    tasheel_idx = a4144["w"].index("ءَا۬عْجَمِىٌّۭ")
    assert _word_span(a4144, tasheel_idx) == "ءaءaعجaمiيu"
    assert a4144["waqf"][tasheel_idx] == ["ءaءaعجaمiي"]
    assert a4144["iso"][tasheel_idx] == ["ءaءaعجaمiي"]
    a7527 = ayah_map[(75, 27)]
    assert a7527["p"] == "وaقIلa|مaن|رAق"      # sakt prevents idgham of ن into ر
    a8314 = ayah_map[(83, 14)]
    assert _word_span(a8314, 1) == "بaل" and _word_span(a8314, 2) == "رAنa"


def test_quran_lab_ref_v3_regressions(ayah_map: dict) -> None:
    """Regressions for the 6 ayahs reported by Quran Lab (5 tanween+wasl kasra + 41:44 tasheel fatha)."""
    # 5 ayahs: tanween before hamzat al-wasl + bare ikhfaa noon (`ٱن`) MUST carry connecting kasra `i`.
    tanween_wasl_cases = [
        (4, 171, 30, "ثaلAثaتuنi", "ںتaهU"),
        (6, 65, 20, "بaعضiنi", "ںظuر"),
        (6, 99, 31, "مuتaشAبiهiنi", "ںظuرU"),
        (22, 11, 14, "فiتنaتuنi", "ںقaلaبa"),
        (62, 11, 4, "لaهوaنi", "ںفaضU"),
    ]
    for s, a, wi, exp_w0, exp_w1 in tanween_wasl_cases:
        ay = ayah_map[(s, a)]
        assert _word_span(ay, wi) == exp_w0, f"{s}:{a} word[{wi}] mismatch"
        assert _word_span(ay, wi + 1) == exp_w1, f"{s}:{a} word[{wi+1}] mismatch"
        for field in ("gem", "madd", "tafkheem", "ghunna", "qalqalah"):
            assert len(ay["aux"][field]) == len(ay["p"])
            assert _word_aux(ay, wi, field)[-1] == "0"

    # 41:44 tasheel hamza (`ءَا۬عْجَمِىٌّۭ`) + the 6 `ءَآل` tasheel alternates carry fatha `a`.
    a4144 = ayah_map[(41, 44)]
    ti = a4144["w"].index("ءَا۬عْجَمِىٌّۭ")
    assert _word_span(a4144, ti) == "ءaءaعجaمiيu"
    assert a4144["waqf"][ti] == ["ءaءaعجaمiي"]
    assert a4144["iso"][ti] == ["ءaءaعجaمiي"]
    for s, a, needle, exp_alt in (
        (6, 143, "ءَآلذَّكَرَيْنِ", "ءaءaذaكaرaين"),
        (6, 144, "ءَآلذَّكَرَيْنِ", "ءaءaذaكaرaين"),
        (10, 51, "ءَآلْـَٔـٰنَ", "ءaءaلءAن"),
        (10, 59, "ءَآللَّهُ", "ءaءaلAه"),
        (10, 91, "ءَآلْـَٔـٰنَ", "ءaءaلءAن"),
        (27, 59, "ءَآللَّهُ", "ءaءaلAه"),
    ):
        ay = ayah_map[(s, a)]
        wi = ay["w"].index(needle)
        assert exp_alt in ay["waqf"][wi]
        assert exp_alt in ay["iso"][wi]


def test_shadda_at_waqf_and_madd_leen(ayah_map: dict) -> None:
    # 111:1 وَتَبَّ: final `ب` is gem=1 and qalqalah=2 (kubra)
    a1111 = ayah_map[(111, 1)]
    assert _word_span(a1111, 4) == "وaتaب"
    assert _word_aux(a1111, 4, "gem")[-1] == "1"
    assert _word_aux(a1111, 4, "qalqalah")[-1] == "2"

    # 55:39 جَآنٌّۭ: lazim madd (4) + final geminated noon (gem=1, ghunna=2)
    a5539 = ayah_map[(55, 39)]
    assert _word_span(a5539, -1) == "جAن"
    assert _word_aux(a5539, -1, "madd") == "040"
    assert _word_aux(a5539, -1, "gem") == "001"
    assert _word_aux(a5539, -1, "ghunna") == "002"

    # 106:1 قُرَيْشٍ & 106:4 خَوْفٍۭ: madd leen (6) on glide ي/و, NOT geminated
    a1061 = ayah_map[(106, 1)]
    assert _word_span(a1061, 1) == "قuرaيش"
    assert _word_aux(a1061, 1, "madd") == "000060"
    assert _word_aux(a1061, 1, "gem") == "000000"
    assert a1061["wm"][1] == 6

    a1064 = ayah_map[(106, 4)]
    assert _word_span(a1064, -1) == "خaوف"
    assert _word_aux(a1064, -1, "madd") == "0060"
    assert a1064["wm"][-1] == 6
