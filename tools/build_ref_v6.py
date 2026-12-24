# /// script
# requires-python = ">=3.12"
# dependencies = ["quran-transcript==0.6.4"]
# ///
"""Build clean-room Tilawa v6 Hafs 'an 'Asim phonetic references (`ref-v6-45.json` & `ref-v6-40.json`).

    uv run --python cpython-3.12-macos-aarch64-none tools/build_ref_v6.py --variant 45
    uv run --python cpython-3.12-macos-aarch64-none tools/build_ref_v6.py --variant 40

Provenance:
  - Text: Verbatim Tanzil Uthmani Quran text (https://tanzil.net, CC-BY-3.0; preserved verbatim in `w`).
  - Phonetizer: `quran-transcript==0.6.4` (MIT, obadx).
  - Phonetic inventory: `tilawa-hafs-v6-{40,45}` (`tools/v6_inventory.py`), derived from Ibn al-Jazari's
    *Al-Muqaddimah al-Jazariyyah* (17 *makharij* and *sifat*).
  - Zero `|` word-boundary tokens in `p`; explicit `capabilities` object decouples engine features.
  - Overlapping multi-label `holds` (`gem`, `nasal`, `madd`) allow simultaneous gemination + held ghunna
    on mushaddad نّ/مّ.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from quran_transcript import Aya, MoshafAttributes, quran_phonetizer
from quran_transcript.alphabet import uthmani as _uthmani_alph
from quran_transcript.phonetics.operations import DisassembleHrofMoqatta, SpecialCases
from quran_transcript.phonetics.tajweed_rulses import (
    AaredMaddRule,
    LazemMaddRule,
    LeenMaddRule,
    MonfaselMaddRule,
    MottaselMaddPauseRule,
    MottaselMaddRule,
    NormalMaddRule,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v6_inventory import (  # noqa: E402
    LONG_VOWEL_CODES,
    MADD_CLASSES,
    PLAIN_CONSONANT_CODES,
    PLAIN_TO_QALQALAH,
    V6Inventory,
)

_MADD_RULE_PRECEDENCE: dict[type, tuple[int, int]] = {
    LazemMaddRule: (7, 4),
    MottaselMaddPauseRule: (6, 7),
    MottaselMaddRule: (5, 3),
    MonfaselMaddRule: (4, 2),
    AaredMaddRule: (3, 5),
    LeenMaddRule: (2, 6),
    NormalMaddRule: (1, 1),
}

PROFILE = dict(
    rewaya="hafs",
    madd_monfasel_len=4,
    madd_mottasel_len=4,
    madd_mottasel_waqf=4,
    madd_aared_len=2,
)

_TAA_MARBUTA_TANWEEN_FATH_IQLAB = re.compile(r"\u0629\u064b\u06e2$")
_END_HAA_SAKIN = re.compile(r"\u062d\u0652$")
_END_TANWEEN_DETERMINER = re.compile(r"([\u064b\u064c\u064d])[\u06e2\u06ed]([\u0627\u0649]?)$")
_TANWEEN_END = re.compile(r"[\u064b\u064c\u064d][\u06e2\u06ed]?[\u0627\u0649]?$")
_END_CROSS_AYAH_MADD = re.compile(r"\u0653(?=\u0627\u06df$|$)")
_MUQATTAAT_WORDS = frozenset(_uthmani_alph.hrof_moqtaa_disassemble.keys())

# Hafs 'an 'Asim vocative يَـٰٓ exceptions where quran-transcript 0.6.4 tags muttasil instead of munfasil.
_VOCATIVE_MUNFASIL_SITES: frozenset[tuple[int, int, int]] = frozenset({
    (2, 179, 4),
    (12, 43, 15),
    (27, 18, 8),
    (37, 104, 2),
})

_HAFS_ALT_PROFILES: tuple[tuple[str, dict[str, Any], int], ...] = (
    ("سَلَـٰسِلَا۟", {"alif_salasila": "ithbat"}, 76),
    ("ءَاتَىٰنِۦَ", {"yaa_ataan": "hadhf"}, 27),
    ("ٱلِٱسْمُ", {"start_with_ism": "lism"}, 49),
    ("ٱلْمُصَۣيْطِرُونَ", {"almusaytirun": "seen"}, 52),
    ("ضَعْف", {"harakat_daaf": "dam"}, 30),
    ("ءَآل", {"tasheel_or_madd": "tasheel"}, 0),
)


@dataclass(frozen=True)
class V6Unit:
    code: str
    word_idx: int
    gem: int = 0          # 0/1 overlapping gemination hold
    nasal: int = 0        # 0/1 overlapping 2-count held ghunna
    madd: int = 0         # 0..7 Hafs madd rule class
    qalqalah: int = 0     # 0=none, 1=sughra, 2=kubra
    tafkheem: int = 0     # 0=moraqaq, 1=low_mofakham, 2=mofakham


def preprocess_waqf_uthmani(uthmani_text: str) -> str:
    """Handle utterance-final taa marbuta with tanween fath iqlab (`ةًۢ` -> `ة`) before waqf phonetization."""
    return _TAA_MARBUTA_TANWEEN_FATH_IQLAB.sub("\u0629", uthmani_text)


def _extract_char_word_map(uthmani: str, words: list[str], mappings: list[Any], ph_len: int) -> list[int]:
    char_word = [-1] * ph_len
    pos = 0
    for wi, w in enumerate(words):
        ws = uthmani.index(w, pos)
        we = ws + len(w)
        pos = we
        lo = ph_len
        hi = 0
        for k in range(ws, we):
            mp = mappings[k]
            if mp is not None and not mp.deleted and mp.pos[0] < mp.pos[1]:
                lo = min(lo, mp.pos[0])
                hi = max(hi, mp.pos[1])
        for p in range(lo, hi):
            char_word[p] = wi
    for i in range(ph_len):
        if char_word[i] == -1:
            char_word[i] = char_word[i - 1] if i > 0 else 0
    return char_word


def _extract_char_madd_map(mappings: list[Any], ph_len: int) -> list[int]:
    char_madd = [0] * ph_len
    char_prio = [0] * ph_len
    for mp in mappings:
        if mp is None or mp.deleted or not mp.tajweed_rules:
            continue
        for rule in mp.tajweed_rules:
            info = _MADD_RULE_PRECEDENCE.get(type(rule))
            if info is None:
                continue
            prio, cls = info
            for p in range(max(0, mp.pos[0]), min(ph_len, mp.pos[1])):
                if prio > char_prio[p]:
                    char_prio[p] = prio
                    char_madd[p] = cls
    return char_madd


def _sifa_tafkheem(val: str) -> int:
    if val == "mofakham":
        return 2
    if val == "low_mofakham":
        return 1
    return 0


def phonetize_to_v6_units(
    uthmani_text: str,
    words: list[str],
    moshaf: MoshafAttributes,
    inv: V6Inventory,
    *,
    sura_idx: int = 0,
    aya_idx: int = 0,
    is_pausal_end: bool = True,
) -> list[V6Unit]:
    """Convert Uthmani text into `tilawa-hafs-v6` units with overlapping prosodic hold tags."""
    prepared = preprocess_waqf_uthmani(uthmani_text) if is_pausal_end else uthmani_text
    out = quran_phonetizer(prepared, moshaf, remove_spaces=True, sura_idx=sura_idx)
    ph = out.phonemes
    ph_len = len(ph)

    map_text = prepared
    if len(out.mappings) != len(map_text):
        t, _ = DisassembleHrofMoqatta().apply(map_text, moshaf, None, sura_idx=sura_idx)
        t, _ = SpecialCases().apply(t, moshaf, None, sura_idx=sura_idx)
        if len(t) == len(out.mappings):
            map_text = t
    prep_words = map_text.split()
    if len(prep_words) != len(words):
        raise ValueError(f"Word count changed during waqf prep: {len(words)} -> {len(prep_words)} ({map_text!r})")

    char_word = _extract_char_word_map(map_text, prep_words, out.mappings, ph_len)
    char_madd = _extract_char_madd_map(out.mappings, ph_len)
    use_qalqalah_tokens = inv.variant == "45"

    units: list[V6Unit] = []
    char_pos = 0
    n_sifat = len(out.sifat)

    for s_idx, sf in enumerate(out.sifat):
        chunk = sf.phonemes
        chunk_start = char_pos
        chunk_end = char_pos + len(chunk)
        char_pos = chunk_end
        if ph[chunk_start:chunk_end] != chunk:
            raise ValueError(f"Sifa alignment mismatch at {chunk_start}:{chunk_end}")

        first = chunk[0]
        wi = char_word[chunk_start]
        tafk = _sifa_tafkheem(sf.tafkheem_or_taqeeq)

        # Case 1: Long vowel chunk (atomic long vowel, never repeated).
        if first in ("ا", "ۦ", "ۥ", "ـ"):
            long_code = {"ا": "ā", "ـ": "ā", "ۦ": "ī", "ۥ": "ū"}[first]
            expected_short = {"ā": "a", "ī": "i", "ū": "u"}[long_code]

            madd_cls = 0
            best_prio = 0
            for p in range(chunk_start, chunk_end):
                mc = char_madd[p]
                if mc:
                    prio = {4: 7, 7: 6, 3: 5, 2: 4, 5: 3, 6: 2, 1: 1}[mc]
                    if prio > best_prio:
                        best_prio = prio
                        madd_cls = mc
            if madd_cls == 0:
                run_len = len(chunk)
                if run_len >= 6:
                    madd_cls = 4
                elif run_len >= 4:
                    next_is_hamza = (s_idx + 1 < n_sifat and out.sifat[s_idx + 1].phonemes.startswith("ء"))
                    madd_cls = 3 if next_is_hamza else 2
                else:
                    madd_cls = 1
            if (sura_idx, aya_idx, wi) in _VOCATIVE_MUNFASIL_SITES and madd_cls == 3:
                madd_cls = 2

            new_unit = V6Unit(code=long_code, word_idx=wi, madd=madd_cls, tafkheem=tafk)
            if units and units[-1].code == expected_short and units[-1].word_idx == wi:
                units[-1] = new_unit
            else:
                units.append(new_unit)
            continue

        # Case 2: Consonant / concealed nasal / tasheel.
        run_len = 0
        while run_len < len(chunk) and chunk[run_len] == first:
            run_len += 1
        resid = chunk[run_len:]

        # Qalqalah classification (kubra on pausal final stop, sughra interior).
        is_qalq = (sf.qalqla == "moqalqal" or "ڇ" in resid)
        qalq = (2 if (is_pausal_end and s_idx == n_sifat - 1) else 1) if is_qalq else 0

        if first == "ل" and tafk == 2:
            atom_code = "ɫ"
        elif first == "ر" and tafk == 2:
            atom_code = "ʀ"
        elif first == "ں":
            atom_code = "ŋ"
        elif first == "۾":
            atom_code = "ɱ"
        elif first == "ٲ":
            atom_code = "ء"
        elif first in PLAIN_CONSONANT_CODES:
            atom_code = PLAIN_TO_QALQALAH[first] if (use_qalqalah_tokens and qalq > 0 and first in PLAIN_TO_QALQALAH) else first
        else:
            raise ValueError(f"Unsupported quran-transcript core char {hex(ord(first))} ({first!r}) in {chunk!r}")

        madd_cls = 6 if (first in ("و", "ي") and any(char_madd[p] == 6 for p in range(chunk_start, chunk_end))) else 0
        gem = 1 if (first in PLAIN_CONSONANT_CODES and run_len >= 2 and madd_cls != 6) else 0
        # Overlapping 2-count held ghunna: active simultaneously with `gem=1` on mushaddad نّ/مّ!
        nasal = 1 if (first in ("ں", "۾") or (first in ("ن", "م", "و", "ي") and run_len >= 3 and madd_cls != 6)) else 0

        # Cross-word idgham bi-ghunna belongs to the onset of the following word (`wi + 1`).
        if first in ("و", "ي") and nasal == 1 and wi + 1 < len(words):
            wi = wi + 1

        units.append(
            V6Unit(
                code=atom_code,
                word_idx=wi,
                gem=gem,
                nasal=nasal,
                madd=madd_cls,
                qalqalah=qalq,
                tafkheem=tafk,
            )
        )

        has_short_vowel = False
        for rc in resid:
            if rc in ("َ", "۪"):
                units.append(V6Unit(code="a", word_idx=wi))
                has_short_vowel = True
            elif rc == "ِ":
                units.append(V6Unit(code="i", word_idx=wi))
                has_short_vowel = True
            elif rc in ("ُ", "ؙ"):
                units.append(V6Unit(code="u", word_idx=wi))
                has_short_vowel = True
            elif rc in ("ڇ", "ۜ"):
                pass
            else:
                raise ValueError(f"Unsupported residual char {hex(ord(rc))} ({rc!r}) in {chunk!r}")

        if first == "ٲ" and not has_short_vowel:
            units.append(V6Unit(code="a", word_idx=wi))

    # Restore iltiqa' al-sakinayn kasra after tanween before hamzat al-wasl + bare noon (e.g. 4:171).
    for wi in range(len(words) - 1):
        if _TANWEEN_END.search(words[wi]) and words[wi + 1].startswith("\u0671"):
            last_idx = next((idx for idx in range(len(units) - 1, -1, -1) if units[idx].word_idx == wi), -1)
            if last_idx >= 0 and units[last_idx].code == "ن":
                units.insert(last_idx + 1, V6Unit(code="i", word_idx=wi))

    return units


def assemble_continuous(units: list[V6Unit], n_words: int) -> tuple[str, list[int], dict[str, str]]:
    """Assemble continuous phoneme string `p` (NO `|` token) with exact token-index word offsets."""
    by_word: list[list[V6Unit]] = [[] for _ in range(n_words)]
    for u in units:
        by_word[u.word_idx].append(u)

    codes: list[str] = []
    gems: list[str] = []
    nasals: list[str] = []
    madds: list[str] = []
    qalqs: list[str] = []
    tafks: list[str] = []
    offsets: list[int] = []

    for wi, w_units in enumerate(by_word):
        offsets.append(len(codes))
        if not w_units:
            raise ValueError(f"Empty word span at word_idx={wi}")
        for u in w_units:
            codes.append(u.code)
            gems.append(str(u.gem))
            nasals.append(str(u.nasal))
            madds.append(str(u.madd))
            qalqs.append(str(u.qalqalah))
            tafks.append(str(u.tafkheem))

    holds = {
        "gem": "".join(gems),
        "nasal": "".join(nasals),
        "madd": "".join(madds),
        "qalqalah_ctx": "".join(qalqs),
        "tafkheem_ctx": "".join(tafks),
    }
    return "".join(codes), offsets, holds


def _waqf_madd_of(units: list[V6Unit]) -> int:
    for u in reversed(units):
        if u.madd in (5, 6, 7, 4):
            return u.madd
    if units and units[-1].code in LONG_VOWEL_CODES:
        return units[-1].madd
    return 0


def _alt_moshaf_list(word: str, sura_idx: int) -> list[MoshafAttributes]:
    return [
        MoshafAttributes(**(PROFILE | overrides))
        for needle, overrides, s_filter in _HAFS_ALT_PROFILES
        if (s_filter == 0 or s_filter == sura_idx) and needle in word
    ]


def _units_code(units: list[V6Unit]) -> str:
    return "".join(u.code for u in units)


def generate_word_waqf(
    word: str,
    inv: V6Inventory,
    prev_word: str | None = None,
    sura_idx: int = 0,
    aya_idx: int = 0,
    moshaf: MoshafAttributes | None = None,
) -> dict[str, Any]:
    m = moshaf or MoshafAttributes(**PROFILE)
    alts = _alt_moshaf_list(word, sura_idx)

    iso_units = phonetize_to_v6_units(word, [word], m, inv, sura_idx=sura_idx, aya_idx=aya_idx, is_pausal_end=True)
    iso_forms = [_units_code(iso_units)]
    for alt_m in alts:
        alt_iso = _units_code(phonetize_to_v6_units(word, [word], alt_m, inv, sura_idx=sura_idx, aya_idx=aya_idx, is_pausal_end=True))
        if alt_iso not in iso_forms:
            iso_forms.append(alt_iso)

    if prev_word is None:
        waqf_units = iso_units
        waqf_forms = list(iso_forms)
    else:
        pair_text = f"{prev_word} {word}"
        pair_units = phonetize_to_v6_units(pair_text, [prev_word, word], m, inv, sura_idx=sura_idx, aya_idx=aya_idx, is_pausal_end=True)
        waqf_units = [u for u in pair_units if u.word_idx == 1]
        waqf_forms = [_units_code(waqf_units)]
        for alt_m in alts:
            alt_pair = phonetize_to_v6_units(pair_text, [prev_word, word], alt_m, inv, sura_idx=sura_idx, aya_idx=aya_idx, is_pausal_end=True)
            alt_w = _units_code([u for u in alt_pair if u.word_idx == 1])
            if alt_w not in waqf_forms:
                waqf_forms.append(alt_w)

    return {"waqf": waqf_forms, "iso": iso_forms, "waqf_madd": _waqf_madd_of(waqf_units)}


def generate_ayah_end_wasl(words: list[str], sura_idx: int, aya_idx: int, moshaf: MoshafAttributes, inv: V6Inventory) -> str:
    raw_last = words[-1]
    if raw_last in _MUQATTAAT_WORDS:
        if sura_idx == 3 and raw_last == "الٓمٓ":
            ctx = phonetize_to_v6_units("الٓمٓ ٱللَّهُ", ["الٓمٓ", "ٱللَّهُ"], moshaf, inv, sura_idx=sura_idx, aya_idx=aya_idx, is_pausal_end=False)
            return _units_code([u for u in ctx if u.word_idx == 0])
        return _units_code(phonetize_to_v6_units(raw_last, [raw_last], moshaf, inv, sura_idx=sura_idx, aya_idx=aya_idx, is_pausal_end=True))

    last = _END_CROSS_AYAH_MADD.sub("", _END_TANWEEN_DETERMINER.sub(r"\1\2", raw_last))
    neutral = "عَ" if _END_HAA_SAKIN.search(last) else "حَ"
    ctx_words = [words[-2], last, neutral] if len(words) >= 2 else [last, neutral]
    target_wi = 1 if len(words) >= 2 else 0
    ctx = phonetize_to_v6_units(" ".join(ctx_words), ctx_words, moshaf, inv, sura_idx=sura_idx, aya_idx=aya_idx, is_pausal_end=False)
    return _units_code([u for u in ctx if u.word_idx == target_wi])


def _check_word_invariants(label: str, form: str, inv: V6Inventory) -> None:
    for idx, ch in enumerate(form):
        if ch not in inv.code_to_id:
            raise ValueError(f"{label}: unknown v6 code {ch!r}")
        if idx > 0 and form[idx - 1] == ch:
            raise ValueError(f"{label}: adjacent duplicate {ch!r} inside word {form!r}")


def build_ayah_entry(sura_idx: int, aya_idx: int, uthmani: str, words: list[str], moshaf: MoshafAttributes, inv: V6Inventory) -> dict[str, Any]:
    units = phonetize_to_v6_units(uthmani, words, moshaf, inv, sura_idx=sura_idx, aya_idx=aya_idx, is_pausal_end=True)
    p, offsets, holds = assemble_continuous(units, len(words))

    for wi in range(len(words)):
        ws = offsets[wi]
        we = offsets[wi + 1] if wi + 1 < len(offsets) else len(p)
        _check_word_invariants(f"{sura_idx}:{aya_idx}:{wi+1}", p[ws:we], inv)

    waqf_list: list[list[str]] = []
    iso_list: list[list[str]] = []
    waqf_madd_list: list[int] = []

    for wi, w in enumerate(words):
        prev_w = words[wi - 1] if wi > 0 else None
        info = generate_word_waqf(w, inv, prev_word=prev_w, sura_idx=sura_idx, aya_idx=aya_idx, moshaf=moshaf)
        if wi == len(words) - 1:
            end_span = p[offsets[wi]:]
            w_forms = [end_span] + [f for f in info["waqf"] if f != end_span]
            w_madd = _waqf_madd_of([u for u in units if u.word_idx == wi])
        else:
            w_forms = info["waqf"]
            w_madd = info["waqf_madd"]

        for form in w_forms + info["iso"]:
            _check_word_invariants(f"{sura_idx}:{aya_idx}:{wi+1} waqf/iso", form, inv)

        waqf_list.append(w_forms)
        iso_list.append(info["iso"])
        waqf_madd_list.append(w_madd)

    wasl_end = generate_ayah_end_wasl(words, sura_idx, aya_idx, moshaf, inv)
    _check_word_invariants(f"{sura_idx}:{aya_idx} wasl_end", wasl_end, inv)

    return {
        "s": sura_idx,
        "a": aya_idx,
        "w": words,   # Verbatim Tanzil Uthmani words (preserved unaltered per Tanzil license)
        "p": p,
        "o": offsets,
        "holds": holds,
        "waqf": waqf_list,
        "wm": waqf_madd_list,
        "iso": iso_list,
        "we": wasl_end,
    }


def build_ref_v6(variant: str = "45") -> dict[str, Any]:
    inv = V6Inventory(variant)
    moshaf = MoshafAttributes(**PROFILE)
    ayahs: list[dict[str, Any]] = []
    aya = Aya(1, 1)
    while True:
        a = aya.get()
        ayahs.append(build_ayah_entry(a.sura_idx, a.aya_idx, a.uthmani, a.uthmani_words, moshaf, inv))
        if (a.sura_idx, a.aya_idx) == (114, 6):
            break
        aya = aya.step(1)

    tanzil_notice = (
        "Tanzil Quran Text\n"
        "Copyright (C) 2007-2021 Tanzil Project\n"
        "License: Creative Commons Attribution 3.0\n"
        "TERMS OF USE:\n"
        "- Permission is granted to copy and distribute verbatim copies of this text, but CHANGING IT IS NOT ALLOWED.\n"
        "- This Quran text can be used in any website or application, provided that its source (Tanzil Project) is clearly indicated, and a link is made to tanzil.net to enable users to keep track of changes.\n"
        "- This copyright notice shall be included in all verbatim copies of the text, and shall be reproduced appropriately in all files derived from or containing substantial portion of this text.\n"
        "Please check updates at: https://tanzil.net/updates/"
    )

    return {
        "version": f"ref-v6-{variant}",
        "license": "MIT (derived phonetic and tajweed annotations); Tanzil Quran Text CC-BY-3.0 verbatim (https://tanzil.net)",
        "source": f"Tanzil Project (https://tanzil.net) Uthmani Quran text (verbatim in `w`), phonetized with quran-transcript {importlib.metadata.version('quran-transcript')} (MIT)",
        "copyright": tanzil_notice,
        "profile": PROFILE,
        "capabilities": {
            "legalVariants": True,
            "occurrences": True,
            "competingHypotheses": True,
            "declaredFlankAnchor": True,
            "prosodyHolds": True,
            "boundaryToken": False,
        },
        "inventory": inv.to_manifest_dict(),
        "holds_schema": {
            "gem": {"0": "single", "1": "geminated"},
            "nasal": {"0": "short_or_none", "1": "held_2count_ghunna"},
            "madd": {str(k): v for k, v in MADD_CLASSES.items()},
            "qalqalah_ctx": {"0": "none", "1": "sughra", "2": "kubra"},
            "tafkheem_ctx": {"0": "moraqaq", "1": "low_mofakham", "2": "mofakham"},
        },
        "ayahs": ayahs,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build clean-room Tilawa v6 phonetic reference.")
    ap.add_argument("--variant", choices=["40", "45"], default="45")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    out = args.out or (Path(__file__).resolve().parent.parent / "packages/core/assets" / f"ref-v6-{args.variant}.json")
    doc = build_ref_v6(args.variant)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    n_ayahs = len(doc["ayahs"])
    n_words = sum(len(a["w"]) for a in doc["ayahs"])
    n_tokens = sum(len(a["p"]) for a in doc["ayahs"])
    n_overlap = sum(
        1
        for a in doc["ayahs"]
        for g, n in zip(a["holds"]["gem"], a["holds"]["nasal"])
        if g == "1" and n == "1"
    )
    size_mb = out.stat().st_size / (1024 * 1024)
    print(
        f"ref-v6-{args.variant} ({doc['inventory']['id']}): {n_ayahs} ayahs, {n_words} words, "
        f"{n_tokens} tokens, {n_overlap} simultaneous gem+nasal sites -> {out} ({size_mb:.2f} MB)"
    )


if __name__ == "__main__":
    main()
