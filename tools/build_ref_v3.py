# /// script
# requires-python = ">=3.12"
# dependencies = ["quran-transcript==0.6.4"]
# ///
"""Build the clean-room `ref-v3` atomic phoneme reference + MIT legal waqf table.

    uv run --python cpython-3.12-macos-aarch64-none tools/build_ref_v3.py

License firewall: built strictly from Tanzil (Uthmani) + `quran-transcript` (MIT).
Zero dependency on any NPL-1.2 / NPL-1.3 code or tables.

Output: `packages/core/assets/ref-v3.json`.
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

INDEX_VERSION = "ref-v3"
INVENTORY_ID = "tilawa-atomic-v3"

# Frozen 38-token atomic CTC inventory (IDs 0..37).
# Design rationale for staying cleanly at 38 (no extra slots for 1-occurrence Hafs specials):
# - 0: blank (CTC blank)
# - 1: | (explicit word boundary; also absorbs 2x sakt pauses at 75:27 & 83:14)
# - 2..29: 28 single Arabic consonants (shadda factored into 20ms `gem` head;
#          41:44 single-occurrence tasheel `ٲ` -> `ء`; 1,058x meem mukhfah `۾` -> `م` with `ghunna=2`)
# - 30: ں (ikhfaa nasal / noon mukhfah, 5,305 Quran occurrences across 15 places of articulation)
# - 31..33: 3 short vowels (a, i, u)
# - 34..36: 3 atomic long vowels (aa, ii, uu — NO repeated vowel runs;
#           11:41 single-occurrence imalah `۪ــ` -> `aa`)
# - 37: foreign (non-Quranic / breath / filler)
# Qalqalah (`ڇ`, 3,837 occurrences) is factored out into the 20ms `qalqalah` head.
VOCAB: tuple[dict[str, Any], ...] = (
    {"id": 0, "symbol": "blank", "char": "", "category": "special", "meaning": "CTC blank"},
    {"id": 1, "symbol": "|", "char": "|", "category": "boundary", "meaning": "Explicit word boundary"},
    {"id": 2, "symbol": "ء", "char": "ء", "category": "consonant", "meaning": "Hamza (glottal stop; includes 41:44 tasheel)"},
    {"id": 3, "symbol": "ب", "char": "ب", "category": "consonant", "meaning": "Baa"},
    {"id": 4, "symbol": "ت", "char": "ت", "category": "consonant", "meaning": "Taa"},
    {"id": 5, "symbol": "ث", "char": "ث", "category": "consonant", "meaning": "Thaa"},
    {"id": 6, "symbol": "ج", "char": "ج", "category": "consonant", "meaning": "Jeem"},
    {"id": 7, "symbol": "ح", "char": "ح", "category": "consonant", "meaning": "Haa (pharyngeal)"},
    {"id": 8, "symbol": "خ", "char": "خ", "category": "consonant", "meaning": "Khaa"},
    {"id": 9, "symbol": "د", "char": "د", "category": "consonant", "meaning": "Daal"},
    {"id": 10, "symbol": "ذ", "char": "ذ", "category": "consonant", "meaning": "Dhaal"},
    {"id": 11, "symbol": "ر", "char": "ر", "category": "consonant", "meaning": "Raa"},
    {"id": 12, "symbol": "ز", "char": "ز", "category": "consonant", "meaning": "Zay"},
    {"id": 13, "symbol": "س", "char": "س", "category": "consonant", "meaning": "Seen"},
    {"id": 14, "symbol": "ش", "char": "ش", "category": "consonant", "meaning": "Sheen"},
    {"id": 15, "symbol": "ص", "char": "ص", "category": "consonant", "meaning": "Saad (emphatic)"},
    {"id": 16, "symbol": "ض", "char": "ض", "category": "consonant", "meaning": "Daad (emphatic)"},
    {"id": 17, "symbol": "ط", "char": "ط", "category": "consonant", "meaning": "Taa (emphatic)"},
    {"id": 18, "symbol": "ظ", "char": "ظ", "category": "consonant", "meaning": "Zaa (emphatic)"},
    {"id": 19, "symbol": "ع", "char": "ع", "category": "consonant", "meaning": "Ayn"},
    {"id": 20, "symbol": "غ", "char": "غ", "category": "consonant", "meaning": "Ghayn"},
    {"id": 21, "symbol": "ف", "char": "ف", "category": "consonant", "meaning": "Faa"},
    {"id": 22, "symbol": "ق", "char": "ق", "category": "consonant", "meaning": "Qaf"},
    {"id": 23, "symbol": "ك", "char": "ك", "category": "consonant", "meaning": "Kaf"},
    {"id": 24, "symbol": "ل", "char": "ل", "category": "consonant", "meaning": "Lam"},
    {"id": 25, "symbol": "م", "char": "م", "category": "consonant", "meaning": "Meem (includes ikhfaa shafawi/iqlab with ghunna=2)"},
    {"id": 26, "symbol": "ن", "char": "ن", "category": "consonant", "meaning": "Noon"},
    {"id": 27, "symbol": "ه", "char": "ه", "category": "consonant", "meaning": "Haa (glottal)"},
    {"id": 28, "symbol": "و", "char": "و", "category": "consonant", "meaning": "Waw (consonant/glide)"},
    {"id": 29, "symbol": "ي", "char": "ي", "category": "consonant", "meaning": "Yaa (consonant/glide)"},
    {"id": 30, "symbol": "ں", "char": "ں", "category": "nasal", "meaning": "Ikhfaa nasal (noon mukhfah)"},
    {"id": 31, "symbol": "a", "char": "a", "category": "short_vowel", "meaning": "Short fatha"},
    {"id": 32, "symbol": "i", "char": "i", "category": "short_vowel", "meaning": "Short kasra"},
    {"id": 33, "symbol": "u", "char": "u", "category": "short_vowel", "meaning": "Short damma"},
    {"id": 34, "symbol": "aa", "char": "A", "category": "long_vowel", "meaning": "Atomic long alif madd (includes 11:41 imalah)"},
    {"id": 35, "symbol": "ii", "char": "I", "category": "long_vowel", "meaning": "Atomic long yaa madd"},
    {"id": 36, "symbol": "uu", "char": "U", "category": "long_vowel", "meaning": "Atomic long waw madd"},
    {"id": 37, "symbol": "foreign", "char": "~", "category": "special", "meaning": "Non-Quranic / breath / filler"},
)

VOCAB_SIZE = len(VOCAB)
assert VOCAB_SIZE == 38

SYMBOL_TO_ID: dict[str, int] = {e["symbol"]: e["id"] for e in VOCAB}
ID_TO_SYMBOL: tuple[str, ...] = tuple(e["symbol"] for e in VOCAB)
CHAR_TO_ID: dict[str, int] = {e["char"]: e["id"] for e in VOCAB if e["char"]}
ID_TO_CHAR: dict[int, str] = {e["id"]: e["char"] for e in VOCAB if e["char"]}
CONSONANTS: frozenset[str] = frozenset(e["char"] for e in VOCAB if e["category"] == "consonant")
SHORT_VOWELS: frozenset[str] = frozenset(("a", "i", "u"))
LONG_VOWELS: frozenset[str] = frozenset(("A", "I", "U"))

MADD_CLASSES: dict[int, str] = {
    0: "none",
    1: "tabii",         # 2-count natural madd / badal / iwad / silah sughra
    2: "munfasil",      # 4/5-count separated madd / silah kubra
    3: "muttasil",      # 4/5-count connected madd
    4: "lazim",         # 6-count obligatory madd
    5: "aarid",         # 2/4/6-count pausal madd 'arid lis-sukun
    6: "leen",          # 2/4/6-count pausal madd leen (or harfi 'ayn)
    7: "muttasil_waqf", # 4/5/6-count connected madd at waqf
}
TAFKHEEM_CLASSES: dict[int, str] = {0: "moraqaq", 1: "low_mofakham", 2: "mofakham"}
GHUNNA_CLASSES: dict[int, str] = {0: "none", 1: "nasal", 2: "held"}
QALQALAH_CLASSES: dict[int, str] = {0: "none", 1: "sughra", 2: "kubra"}

# Precedence when multiple TajweedRule annotations touch the same character span.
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

# Uthmani characters for clean-room waqf preprocessing.
_TAA_MARBUTA_TANWEEN_FATH_IQLAB = re.compile(r"\u0629\u064b\u06e2$")
_END_HAA_SAKIN = re.compile(r"\u062d\u0652$")
_END_TANWEEN_DETERMINER = re.compile(r"([\u064b\u064c\u064d])[\u06e2\u06ed]([\u0627\u0649]?)$")
_TANWEEN_END = re.compile(r"[\u064b\u064c\u064d][\u06e2\u06ed]?[\u0627\u0649]?$")
_END_CROSS_AYAH_MADD = re.compile(r"\u0653(?=\u0627\u06df$|$)")
_MUQATTAAT_WORDS = frozenset(_uthmani_alph.hrof_moqtaa_disassemble.keys())

OUT = Path(__file__).resolve().parent.parent / "packages/core/assets" / f"{INDEX_VERSION}.json"


@dataclass(frozen=True)
class AtomicUnit:
    char: str
    word_idx: int
    gem: int = 0
    madd: int = 0
    tafkheem: int = 0
    ghunna: int = 0
    qalqalah: int = 0


def encode_symbols(symbols: list[str]) -> list[int]:
    return [SYMBOL_TO_ID[s] for s in symbols]


def decode_ids(ids: list[int]) -> list[str]:
    return [ID_TO_SYMBOL[i] for i in ids]


def encode_compact(compact: str) -> list[int]:
    return [CHAR_TO_ID[c] for c in compact]


def decode_compact(ids: list[int]) -> str:
    return "".join(ID_TO_CHAR[i] for i in ids if i != 0)


def compact_to_symbols(compact: str) -> list[str]:
    return [ID_TO_SYMBOL[CHAR_TO_ID[c]] for c in compact]


def preprocess_waqf_uthmani(uthmani_text: str) -> str:
    """Fix clean-room Hafs waqf edge cases before invoking `quran_phonetizer`.

    In `quran-transcript==0.6.4`, `RemoveTanweenFatahAtEndFromTaaMarboota` handles
    `tanween_fath_mothhar` (`ً`) and `tanween_fath_modgham` (`ًۭ`) but omits
    `tanween_fath_iqlab` (`ًۢ`, 10 words in the Quran such as 2:249 `غُرْفَةًۢ`),
    which would erroneously emit `-taa` instead of `-h` at waqf. Stripping `ًۢ`
    from utterance-final `ة` lets `NormalizeTaa` convert `ة$` -> `ه` cleanly.
    """
    return _TAA_MARBUTA_TANWEEN_FATH_IQLAB.sub("\u0629", uthmani_text)


def _extract_char_word_map(uthmani: str, words: list[str], mappings: list[Any], ph_len: int) -> list[int]:
    """Map every character index in `out.phonemes` to its Uthmani word index `0..len(words)-1`."""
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
                if mp.pos[0] < lo:
                    lo = mp.pos[0]
                if mp.pos[1] > hi:
                    hi = mp.pos[1]
        for p in range(lo, hi):
            char_word[p] = wi
    # Fill any unassigned indices defensively from nearest neighbour.
    for i in range(ph_len):
        if char_word[i] == -1:
            char_word[i] = char_word[i - 1] if i > 0 else 0
    return char_word


def _extract_char_madd_map(mappings: list[Any], ph_len: int) -> list[int]:
    """Map every character index in `out.phonemes` to its highest-precedence madd_class (0..7)."""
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
            lo = max(0, mp.pos[0])
            hi = min(ph_len, mp.pos[1])
            for p in range(lo, hi):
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


def phonetize_to_units(
    uthmani_text: str,
    words: list[str],
    moshaf: MoshafAttributes,
    sura_idx: int = 0,
    is_pausal_end: bool = True,
) -> list[AtomicUnit]:
    """Convert Uthmani text into atomic `ref-v3` units with factorized aux metadata.

    Does NOT insert `|` boundaries yet; each unit carries `word_idx` so callers can
    either splice word boundaries `|` or slice a single word cleanly.
    """
    prepared = preprocess_waqf_uthmani(uthmani_text) if is_pausal_end else uthmani_text
    out = quran_phonetizer(prepared, moshaf, remove_spaces=True, sura_idx=sura_idx)
    ph = out.phonemes
    ph_len = len(ph)

    # Note: if preprocess_waqf_uthmani shortened the last word, match words against `prepared`.
    map_text = prepared
    if len(out.mappings) != len(map_text):
        # In quran-transcript 0.6.4, BeginWithHamzatWasl resets `mappings` to the post-SpecialCases text length
        # when the utterance starts with hamzat al-wasl and an earlier op (SpecialCases / DisassembleHrofMoqatta)
        # changed string length (e.g. 7:69 `ٱلْخَلْقِ بَصْۜطَةًۭ`). Re-derive the aligned word spans on that text.
        t, _ = DisassembleHrofMoqatta().apply(map_text, moshaf, None, sura_idx=sura_idx)
        t, _ = SpecialCases().apply(t, moshaf, None, sura_idx=sura_idx)
        if len(t) == len(out.mappings):
            map_text = t
    prep_words = map_text.split()
    if len(prep_words) != len(words):
        raise ValueError(f"Word count changed during waqf prep: {len(words)} -> {len(prep_words)} ({map_text!r})")
    char_word = _extract_char_word_map(map_text, prep_words, out.mappings, ph_len)
    char_madd = _extract_char_madd_map(out.mappings, ph_len)

    units: list[AtomicUnit] = []
    char_pos = 0
    n_sifat = len(out.sifat)

    for s_idx, sf in enumerate(out.sifat):
        chunk = sf.phonemes
        chunk_start = char_pos
        chunk_end = char_pos + len(chunk)
        char_pos = chunk_end

        if ph[chunk_start:chunk_end] != chunk:
            raise ValueError(f"Sifa alignment mismatch at {chunk_start}:{chunk_end}: {ph[chunk_start:chunk_end]!r} != {chunk!r}")

        first = chunk[0]
        wi = char_word[chunk_start]
        tafk = _sifa_tafkheem(sf.tafkheem_or_taqeeq)

        # Case 1: Long vowel chunk (`ا`, `ۦ`, `ۥ`, or 11:41 imalah `ـ`).
        if first in ("ا", "ۦ", "ۥ", "ـ"):
            long_char = {"ا": "A", "ـ": "A", "ۦ": "I", "ۥ": "U"}[first]
            expected_short = {"A": "a", "I": "i", "U": "u"}[long_char]

            # Resolve madd class from TajweedRule annotations, falling back to run length.
            madd_cls = 0
            best_prio = 0
            for p in range(chunk_start, chunk_end):
                mc = char_madd[p]
                if mc:
                    # Prefer higher-value pausal/obligatory classes if mixed.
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

            # Absorb preceding matching short vowel inside the same word into this atomic long vowel.
            if units and units[-1].char == expected_short and units[-1].word_idx == wi:
                owner_wi = units[-1].word_idx
                units[-1] = AtomicUnit(
                    char=long_char,
                    word_idx=owner_wi,
                    gem=0,
                    madd=madd_cls,
                    tafkheem=tafk,
                    ghunna=0,
                    qalqalah=0,
                )
            else:
                units.append(
                    AtomicUnit(
                        char=long_char,
                        word_idx=wi,
                        gem=0,
                        madd=madd_cls,
                        tafkheem=tafk,
                        ghunna=0,
                        qalqalah=0,
                    )
                )
            continue

        # Case 2: Consonant / nasal / tasheel chunk.
        run_len = 0
        while run_len < len(chunk) and chunk[run_len] == first:
            run_len += 1
        resid = chunk[run_len:]

        if first in CONSONANTS:
            atom_char = first
        elif first == "ں":
            atom_char = "ں"
        elif first == "۾":
            atom_char = "م"
        elif first == "ٲ":
            atom_char = "ء"
        else:
            raise ValueError(f"Unsupported quran-transcript core char {hex(ord(first))} ({first!r}) in {chunk!r}")

        # Check madd leen on glide `و`/`ي` (e.g., `قُرَيْشٍ`, `خَوْفٍ`, `عٓسٓقٓ`).
        madd_cls = 0
        if first in ("و", "ي"):
            if any(char_madd[p] == 6 for p in range(chunk_start, chunk_end)):
                madd_cls = 6

        # Gemination (shadda / idgham): consonant run >= 2, excluding leen glide runs (e.g. `عَييييين`).
        gem = 1 if (first in CONSONANTS and run_len >= 2 and madd_cls != 6) else 0

        # Ghunna: 2 = held 2-count tajweed ghunna, 1 = plain short nasal, 0 = none.
        if first in ("ں", "۾") or (first in ("ن", "م", "و", "ي") and run_len >= 3 and madd_cls != 6):
            ghunna = 2
        elif first in ("ن", "م"):
            ghunna = 1
        else:
            ghunna = 0

        # Cross-word idgham bi-ghunna (`ن/tanween + و/ي` -> `ووو`/`ييي`): in quran-transcript's Ghonna op,
        # the regex match starts at the previous word's `ن`, pulling `و`/`ي` (the next word's onset) into `wi`.
        # In Hafs, `ن + و/ي` inside one word is always izhar mutlaq (`دنيا`, `صنوان`, `قنوان`, `بنيان`),
        # so `و`/`ي` with `ghunna == 2` is ALWAYS the onset of the following word (`wi + 1`).
        if first in ("و", "ي") and ghunna == 2 and wi + 1 < len(words):
            wi = wi + 1

        # Qalqalah: 2 = kubra (utterance-final waqf), 1 = sughra (interior), 0 = none.
        if sf.qalqla == "moqalqal" or "ڇ" in resid:
            is_final_chunk = (s_idx == n_sifat - 1)
            qalq = 2 if (is_pausal_end and is_final_chunk) else 1
        else:
            qalq = 0

        units.append(
            AtomicUnit(
                char=atom_char,
                word_idx=wi,
                gem=gem,
                madd=madd_cls,
                tafkheem=tafk,
                ghunna=ghunna,
                qalqalah=qalq,
            )
        )

        # Emit short vowel if present in residual (`َ`, `ِ`, `ُ`, `۪` imalah-fatha, `ؙ` rawm-damma).
        has_short_vowel = False
        for rc in resid:
            if rc in ("َ", "۪"):
                units.append(AtomicUnit(char="a", word_idx=wi))
                has_short_vowel = True
            elif rc == "ِ":
                units.append(AtomicUnit(char="i", word_idx=wi))
                has_short_vowel = True
            elif rc in ("ُ", "ؙ"):
                units.append(AtomicUnit(char="u", word_idx=wi))
                has_short_vowel = True
            elif rc in ("ڇ", "ۜ"):
                pass  # qalqalah already encoded in aux; sakt sits at word boundary `|`
            else:
                raise ValueError(f"Unsupported residual char {hex(ord(rc))} ({rc!r}) in {chunk!r}")

        # In `quran-transcript==0.6.4`, tasheel hamza (`ٲ`, e.g. 41:44 `ءَا۬عْجَمِىٌّۭ` and the 6
        # `ءَآل` tasheel alternates) omits the trailing fatha `َ` from `resid`, even though every
        # Hafs tasheel hamza is a softened fatha'd hamza (*hamza musahhalah maftuhah* -> `ءa`).
        if first == "ٲ" and not has_short_vowel:
            units.append(AtomicUnit(char="a", word_idx=wi))

    # Fix `quran-transcript==0.6.4` iltiqa' al-sakinayn omission: when a word ends in tanween
    # before a word starting with hamzat al-wasl + bare ikhfaa noon (`ٱن` without explicit sukun,
    # e.g. 4:171 `ثَلَـٰثَةٌ ٱنتَهُوا۟`, 6:65, 6:99, 22:11, 62:11), quran-transcript emits bare `ن`
    # without its connecting kasra `i`. Restore `i` (aux all-zero) on that final `ن`.
    for wi in range(len(words) - 1):
        if _TANWEEN_END.search(words[wi]) and words[wi + 1].startswith("\u0671"):
            last_idx = -1
            for idx in range(len(units) - 1, -1, -1):
                if units[idx].word_idx == wi:
                    last_idx = idx
                    break
            if last_idx >= 0 and units[last_idx].char == "ن":
                units.insert(last_idx + 1, AtomicUnit(char="i", word_idx=wi))

    return units


def assemble_continuous_with_boundaries(units: list[AtomicUnit], n_words: int) -> tuple[str, list[int], dict[str, str]]:
    """Insert explicit `|` between every adjacent word `0..n_words-1` and pack parallel aux strings."""
    by_word: list[list[AtomicUnit]] = [[] for _ in range(n_words)]
    for u in units:
        by_word[u.word_idx].append(u)

    chars: list[str] = []
    gems: list[str] = []
    madds: list[str] = []
    tafks: list[str] = []
    ghunnas: list[str] = []
    qalqs: list[str] = []
    offsets: list[int] = []

    for wi, w_units in enumerate(by_word):
        if wi > 0:
            chars.append("|")
            gems.append("0")
            madds.append("0")
            tafks.append("0")
            ghunnas.append("0")
            qalqs.append("0")
        offsets.append(len(chars))
        if not w_units:
            raise ValueError(f"Empty word span at word_idx={wi}")
        for u in w_units:
            chars.append(u.char)
            gems.append(str(u.gem))
            madds.append(str(u.madd))
            tafks.append(str(u.tafkheem))
            ghunnas.append(str(u.ghunna))
            qalqs.append(str(u.qalqalah))

    p = "".join(chars)
    aux = {
        "gem": "".join(gems),
        "madd": "".join(madds),
        "tafkheem": "".join(tafks),
        "ghunna": "".join(ghunnas),
        "qalqalah": "".join(qalqs),
    }
    return p, offsets, aux


def _units_to_compact(units: list[AtomicUnit]) -> str:
    return "".join(u.char for u in units)


def _waqf_madd_of(units: list[AtomicUnit]) -> int:
    """Return the dominant pausal/final madd class of a waqf word's units (0..7)."""
    # Check from the end of the word for aarid (5), leen (6), muttasil_waqf (7), lazim (4), or final-vowel tabii (1).
    for u in reversed(units):
        if u.madd in (5, 6, 7, 4):
            return u.madd
    if units and units[-1].char in LONG_VOWELS:
        return units[-1].madd
    return 0


# Clean-room Hafs multi-wajh alternate MoshafAttributes configurations for specific words.
_HAFS_ALT_PROFILES: tuple[tuple[str, dict[str, Any], int], ...] = (
    # (substring trigger in Uthmani word, MoshafAttributes overrides, sura_idx filter or 0 for any)
    ("سَلَـٰسِلَا۟", {"alif_salasila": "ithbat"}, 76),      # 76:4 salasila: waqf hadhf + ithbat
    ("ءَاتَىٰنِۦَ", {"yaa_ataan": "hadhf"}, 27),             # 27:36 atani: waqf ithbat + hadhf
    ("ٱلِٱسْمُ", {"start_with_ism": "lism"}, 49),            # 49:11 al-ismu: ibtida alism + lism
    ("ٱلْمُصَۣيْطِرُونَ", {"almusaytirun": "seen"}, 52),     # 52:37 al-musaytirun: saad + seen
    ("ضَعْف", {"harakat_daaf": "dam"}, 30),                 # 30:54 da'f / du'f
    ("ءَآل", {"tasheel_or_madd": "tasheel"}, 0),            # 6:143-144, 10:51,59,91, 27:59 ibdal + tasheel
)


def _alt_moshaf_list(word: str, sura_idx: int, base_profile: dict[str, Any]) -> list[MoshafAttributes]:
    alts: list[MoshafAttributes] = []
    for needle, overrides, s_filter in _HAFS_ALT_PROFILES:
        if (s_filter == 0 or s_filter == sura_idx) and needle in word:
            alts.append(MoshafAttributes(**(base_profile | overrides)))
    return alts


def generate_word_waqf(
    word: str,
    prev_word: str | None = None,
    sura_idx: int = 0,
    moshaf: MoshafAttributes | None = None,
) -> dict[str, Any]:
    """Generate clean-room MIT legal pausal (waqf) forms for a single Uthmani word.

    Returns:
      - `waqf`: list of legal pausal compact atomic strings when stopping after `word`
        (reached in connected speech after `prev_word` if provided, else isolated).
      - `iso`: list of legal isolated (ibtida + waqf) compact atomic strings when
        starting fresh at `word` and stopping after `word`.
      - `waqf_madd`: dominant pausal madd_class int (0..7) on the primary waqf form.
      - `waqf_aux`: factorized aux strings for the primary waqf form.
    """
    m = moshaf or MoshafAttributes(**PROFILE)
    alts = _alt_moshaf_list(word, sura_idx, PROFILE)

    # 1. Isolated (ibtida + waqf)
    iso_units = phonetize_to_units(word, [word], m, sura_idx=sura_idx, is_pausal_end=True)
    iso_forms = [_units_to_compact(iso_units)]
    for alt_m in alts:
        alt_iso = _units_to_compact(phonetize_to_units(word, [word], alt_m, sura_idx=sura_idx, is_pausal_end=True))
        if alt_iso not in iso_forms:
            iso_forms.append(alt_iso)

    # 2. Connected-onset + pausal-ending (mid-ayah / ayah-end waqf after `prev_word`)
    if prev_word is None:
        waqf_units = iso_units
        waqf_forms = list(iso_forms)
    else:
        pair_text = f"{prev_word} {word}"
        pair_units = phonetize_to_units(pair_text, [prev_word, word], m, sura_idx=sura_idx, is_pausal_end=True)
        waqf_units = [u for u in pair_units if u.word_idx == 1]
        waqf_forms = [_units_to_compact(waqf_units)]
        for alt_m in alts:
            alt_pair = phonetize_to_units(pair_text, [prev_word, word], alt_m, sura_idx=sura_idx, is_pausal_end=True)
            alt_w = _units_to_compact([u for u in alt_pair if u.word_idx == 1])
            if alt_w not in waqf_forms:
                waqf_forms.append(alt_w)

    return {
        "waqf": waqf_forms,
        "iso": iso_forms,
        "waqf_madd": _waqf_madd_of(waqf_units),
        "waqf_aux": {
            "gem": "".join(str(u.gem) for u in waqf_units),
            "madd": "".join(str(u.madd) for u in waqf_units),
            "tafkheem": "".join(str(u.tafkheem) for u in waqf_units),
            "ghunna": "".join(str(u.ghunna) for u in waqf_units),
            "qalqalah": "".join(str(u.qalqalah) for u in waqf_units),
        },
    }


def generate_ayah_end_wasl(words: list[str], sura_idx: int, moshaf: MoshafAttributes) -> str:
    """Compute the non-pausal (*wasl*) atomic form of an ayah's final word (e.g. continuing to next ayah)."""
    raw_last = words[-1]
    # Huroof muqatta'at end in sukun even in wasl, except 3:1 `الٓمٓ` connected to 3:2 `ٱللَّهُ` (opens final م with fatha).
    if raw_last in _MUQATTAAT_WORDS:
        if sura_idx == 3 and raw_last == "الٓمٓ":
            ctx_units = phonetize_to_units("الٓمٓ ٱللَّهُ", ["الٓمٓ", "ٱللَّهُ"], moshaf, sura_idx=sura_idx, is_pausal_end=False)
            return _units_to_compact([u for u in ctx_units if u.word_idx == 0])
        ctx_units = phonetize_to_units(raw_last, [raw_last], moshaf, sura_idx=sura_idx, is_pausal_end=True)
        return _units_to_compact(ctx_units)

    # Strip next-ayah contextual tanween determiners (`ۢ` iqlab / `ۭ` idgham-ikhfaa) and cross-ayah
    # munfasil madd sign (`ٓ` before next-ayah hamza, e.g. `إِنَّآ` or `ضَلُّوٓا۟`) so the neutral
    # throat follower (`حَ`/`عَ`) cleanly yields the unassimilated izhar wasl ending.
    last = _END_CROSS_AYAH_MADD.sub("", _END_TANWEEN_DETERMINER.sub(r"\1\2", raw_last))
    # Throat letter `حَ` triggers izhar for all noon/tanween, avoids madd munfasil and iltiqa;
    # fall back to `عَ` only if `last` ends in sakin `حْ` to avoid mutamathilayn idgham.
    neutral = "عَ" if _END_HAA_SAKIN.search(last) else "حَ"
    if len(words) >= 2:
        ctx_words = [words[-2], last, neutral]
        target_wi = 1
    else:
        ctx_words = [last, neutral]
        target_wi = 0
    ctx_units = phonetize_to_units(" ".join(ctx_words), ctx_words, moshaf, sura_idx=sura_idx, is_pausal_end=False)
    return _units_to_compact([u for u in ctx_units if u.word_idx == target_wi])


def build_ayah_entry(sura_idx: int, aya_idx: int, uthmani: str, words: list[str], moshaf: MoshafAttributes) -> dict[str, Any]:
    """Build one complete `ref-v3` ayah record with continuous atomic sequence, aux, and legal waqf forms."""
    units = phonetize_to_units(uthmani, words, moshaf, sura_idx=sura_idx, is_pausal_end=True)
    p, offsets, aux = assemble_continuous_with_boundaries(units, len(words))

    # Sanity invariants: no unknown chars, no adjacent duplicate symbols in primary CTC stream.
    for idx, ch in enumerate(p):
        if ch not in CHAR_TO_ID:
            raise ValueError(f"{sura_idx}:{aya_idx} unknown atomic char {ch!r}")
        if idx > 0 and p[idx - 1] == ch:
            raise ValueError(f"{sura_idx}:{aya_idx} adjacent duplicate {ch!r} at {idx} in {p!r}")

    waqf_list: list[list[str]] = []
    iso_list: list[list[str]] = []
    waqf_madd_list: list[int] = []

    for wi, w in enumerate(words):
        prev_w = words[wi - 1] if wi > 0 else None
        info = generate_word_waqf(w, prev_word=prev_w, sura_idx=sura_idx, moshaf=moshaf)
        # For the final word of the ayah, ensure the full-ayah connected-pausal span is primary.
        if wi == len(words) - 1:
            end_span = p[offsets[wi]:]
            w_forms = [end_span] + [f for f in info["waqf"] if f != end_span]
            w_madd = _waqf_madd_of([u for u in units if u.word_idx == wi])
        else:
            w_forms = info["waqf"]
            w_madd = info["waqf_madd"]

        for form in w_forms + info["iso"]:
            for idx, ch in enumerate(form):
                if ch not in CHAR_TO_ID:
                    raise ValueError(f"{sura_idx}:{aya_idx}:{wi+1} unknown waqf/iso char {ch!r}")
                if idx > 0 and form[idx - 1] == ch:
                    raise ValueError(f"{sura_idx}:{aya_idx}:{wi+1} adjacent duplicate {ch!r} in waqf/iso {form!r}")

        waqf_list.append(w_forms)
        iso_list.append(info["iso"])
        waqf_madd_list.append(w_madd)

    wasl_end = generate_ayah_end_wasl(words, sura_idx=sura_idx, moshaf=moshaf)
    for idx, ch in enumerate(wasl_end):
        if ch not in CHAR_TO_ID:
            raise ValueError(f"{sura_idx}:{aya_idx} unknown wasl_end char {ch!r}")
        if idx > 0 and wasl_end[idx - 1] == ch:
            raise ValueError(f"{sura_idx}:{aya_idx} adjacent duplicate {ch!r} in wasl_end {wasl_end!r}")

    return {
        "s": sura_idx,
        "a": aya_idx,
        "w": words,
        "p": p,
        "o": offsets,
        "aux": aux,
        "waqf": waqf_list,
        "wm": waqf_madd_list,
        "iso": iso_list,
        "we": wasl_end,
    }


def build_ref_v3() -> dict[str, Any]:
    moshaf = MoshafAttributes(**PROFILE)
    ayahs: list[dict[str, Any]] = []
    aya = Aya(1, 1)
    while True:
        a = aya.get()
        ayahs.append(build_ayah_entry(a.sura_idx, a.aya_idx, a.uthmani, a.uthmani_words, moshaf))
        if (a.sura_idx, a.aya_idx) == (114, 6):
            break
        aya = aya.step(1)

    return {
        "version": INDEX_VERSION,
        "license": "MIT",
        "source": f"Tanzil Uthmani via quran-transcript {importlib.metadata.version('quran-transcript')} (MIT)",
        "profile": PROFILE,
        "inventory": {
            "id": INVENTORY_ID,
            "size": VOCAB_SIZE,
            "vocab": list(VOCAB),
            "compact_tokens": "".join(e["char"] for e in VOCAB if e["char"]),
        },
        "aux_schema": {
            "gem": {"0": "single", "1": "geminated"},
            "madd": {str(k): v for k, v in MADD_CLASSES.items()},
            "tafkheem": {str(k): v for k, v in TAFKHEEM_CLASSES.items()},
            "ghunna": {str(k): v for k, v in GHUNNA_CLASSES.items()},
            "qalqalah": {str(k): v for k, v in QALQALAH_CLASSES.items()},
        },
        "ayahs": ayahs,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build frozen clean-room ref-v3 artifact.")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    doc = build_ref_v3()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    n_ayahs = len(doc["ayahs"])
    n_words = sum(len(a["w"]) for a in doc["ayahs"])
    n_tokens = sum(len(a["p"]) for a in doc["ayahs"])
    n_boundaries = sum(a["p"].count("|") for a in doc["ayahs"])
    n_waqf_diff = sum(
        1
        for a in doc["ayahs"]
        for i in range(len(a["w"]))
        if a["waqf"][i][0] != a["p"][a["o"][i] : (a["o"][i + 1] - 1 if i + 1 < len(a["o"]) else len(a["p"]))]
    )
    size_mb = args.out.stat().st_size / (1024 * 1024)
    print(
        f"{INDEX_VERSION}: {n_ayahs} ayahs, {n_words} words, {n_tokens} tokens "
        f"({n_boundaries} '|' boundaries), {n_waqf_diff} words with distinct waqf form -> {args.out} ({size_mb:.2f} MB)"
    )


if __name__ == "__main__":
    main()
