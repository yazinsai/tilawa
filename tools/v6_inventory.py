"""Authoritative clean-room phonetic inventory for Tilawa v6 (`tilawa-hafs-v6`).

Derived from first principles of Classical Arabic phonology (Ibn al-Jazari, *Al-Muqaddimah
al-Jazariyyah*: 17 *makharij* and *sifat* of Hafs 'an 'Asim; Sibawayh, *Al-Kitab*) and
standard CTC speech recognition (Graves et al. 2006, blank = 0).

Design invariants:
  1. Ordered anatomically by *Makhraj* (Throat -> Back/Mid Tongue -> Sonorants -> Coronal
     Stops/Sibilants -> Interdentals -> Labials -> Concealed Nasals -> Vowels -> Non-speech
     -> [45-token variant: Qalqalah released stops]).
  2. Every non-blank token has an exact 1-code-unit UTF-16 BMP internal `code` (`len(code) == 1`
     in Python AND `code.length === 1` in JavaScript, never surrogate or combining) alongside its
     numeric `id` and human-readable IPA/Arabic `symbol`.
  3. Zero `|` word-boundary token in the CTC alphabet; engine features use explicit
     `ReferenceCapabilities` rather than probing for a boundary token.
  4. Both Pilot 1A variants (`tilawa-hafs-v6-40` and `tilawa-hafs-v6-45`) share identical IDs
     `0..39`; `tilawa-hafs-v6-45` appends the 5 *qalqalah* released stops at `40..44`.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TokenSpec:
    id: int
    code: str       # Exact 1-code-unit UTF-16 BMP internal symbol ("" for blank id 0)
    symbol: str     # Human-readable IPA / Arabic display symbol
    category: str   # special | consonant | nasal | qalqalah | short_vowel | long_vowel
    makhraj: str    # Classical articulatory place
    base_code: str  # Plain consonant code for whole-Quran tracking equivalence
    meaning: str


# Base 40 tokens (IDs 0..39), shared identically by tilawa-hafs-v6-40 and tilawa-hafs-v6-45.
BASE_40_TOKENS: tuple[TokenSpec, ...] = (
    TokenSpec(0, "", "<eps>", "special", "special", "", "CTC epsilon blank"),
    # Al-Halq (Throat: glottal -> pharyngeal -> uvular/velar)
    TokenSpec(1, "ء", "ء", "consonant", "halq_aqsa", "ء", "Hamza (glottal stop; includes 41:44 tasheel)"),
    TokenSpec(2, "ه", "ه", "consonant", "halq_aqsa", "ه", "Haa (glottal fricative)"),
    TokenSpec(3, "ع", "ع", "consonant", "halq_wasat", "ع", "Ayn (voiced pharyngeal)"),
    TokenSpec(4, "ح", "ح", "consonant", "halq_wasat", "ح", "Haa (voiceless pharyngeal)"),
    TokenSpec(5, "غ", "غ", "consonant", "halq_adna", "غ", "Ghayn (voiced uvular fricative)"),
    TokenSpec(6, "خ", "خ", "consonant", "halq_adna", "خ", "Khaa (voiceless uvular fricative)"),
    # Al-Lisan: back, palatal, lateral emphatic
    TokenSpec(7, "ق", "ق", "consonant", "lisan_aqsa", "ق", "Qaf (uvular stop)"),
    TokenSpec(8, "ك", "ك", "consonant", "lisan_aqsa", "ك", "Kaf (velar stop)"),
    TokenSpec(9, "ج", "ج", "consonant", "lisan_wasat", "ج", "Jeem (palatal affricate)"),
    TokenSpec(10, "ش", "ش", "consonant", "lisan_wasat", "ش", "Sheen (postalveolar fricative)"),
    TokenSpec(11, "ي", "ي", "consonant", "lisan_wasat", "ي", "Yaa (palatal glide consonant)"),
    TokenSpec(12, "ض", "ض", "consonant", "lisan_hafa", "ض", "Daad (emphatic lateral/denti-alveolar stop)"),
    # Sonorants with explicit heavy/light tafkheem contrast on lam and raa
    TokenSpec(13, "ل", "ل", "consonant", "lisan_taraf", "ل", "Light lam (muraqqaq)"),
    TokenSpec(14, "ɫ", "ɫ", "consonant", "lisan_taraf", "ل", "Heavy lam (mufakhkham, lam al-jalalah)"),
    TokenSpec(15, "ر", "ر", "consonant", "lisan_taraf", "ر", "Light raa (muraqqaq)"),
    TokenSpec(16, "ʀ", "rˤ", "consonant", "lisan_taraf", "ر", "Heavy raa (mufakhkham)"),
    TokenSpec(17, "ن", "ن", "consonant", "lisan_taraf", "ن", "Plain noon (alveolar nasal)"),
    TokenSpec(18, "م", "م", "consonant", "shafatan", "م", "Plain meem (bilabial nasal)"),
    # Coronal stops & sibilants
    TokenSpec(19, "ت", "ت", "consonant", "lisan_nit", "ت", "Taa (plain denti-alveolar stop)"),
    TokenSpec(20, "د", "د", "consonant", "lisan_nit", "د", "Daal (voiced denti-alveolar stop)"),
    TokenSpec(21, "ط", "ط", "consonant", "lisan_nit", "ط", "Taa (emphatic denti-alveolar stop)"),
    TokenSpec(22, "س", "س", "consonant", "lisan_asal", "س", "Seen (voiceless sibilant)"),
    TokenSpec(23, "ز", "ز", "consonant", "lisan_asal", "ز", "Zay (voiced sibilant)"),
    TokenSpec(24, "ص", "ص", "consonant", "lisan_asal", "ص", "Saad (emphatic sibilant)"),
    # Interdentals
    TokenSpec(25, "ث", "ث", "consonant", "lisan_litha", "ث", "Thaa (voiceless interdental)"),
    TokenSpec(26, "ذ", "ذ", "consonant", "lisan_litha", "ذ", "Dhaal (voiced interdental)"),
    TokenSpec(27, "ظ", "ظ", "consonant", "lisan_litha", "ظ", "Zaa (emphatic interdental)"),
    # Non-nasal labials (Al-Shafatan)
    TokenSpec(28, "ف", "ف", "consonant", "shafatan", "ف", "Faa (labiodental fricative)"),
    TokenSpec(29, "ب", "ب", "consonant", "shafatan", "ب", "Baa (bilabial stop)"),
    TokenSpec(30, "و", "و", "consonant", "shafatan", "و", "Waw (labiovelar glide consonant)"),
    # Concealed nasals (Al-Khayshum)
    TokenSpec(31, "ŋ", "ñ", "nasal", "khayshum", "ن", "Concealed noon (ikhfaa haqiqi)"),
    TokenSpec(32, "ɱ", "m̃", "nasal", "khayshum", "م", "Concealed meem (ikhfaa shafawi / iqlab)"),
    # Atomic short vowels (Al-Jawf)
    TokenSpec(33, "a", "a", "short_vowel", "jawf", "a", "Short fatha"),
    TokenSpec(34, "i", "i", "short_vowel", "jawf", "i", "Short kasra"),
    TokenSpec(35, "u", "u", "short_vowel", "jawf", "u", "Short damma"),
    # Atomic long vowels (Al-Jawf, no repeated runs)
    TokenSpec(36, "ā", "aː", "long_vowel", "jawf", "ā", "Long alif madd (includes 11:41 imalah)"),
    TokenSpec(37, "ī", "iː", "long_vowel", "jawf", "ī", "Long yaa madd"),
    TokenSpec(38, "ū", "uː", "long_vowel", "jawf", "ū", "Long waw madd"),
    # Non-speech acoustic sink
    TokenSpec(39, "§", "<ns>", "special", "special", "§", "Non-speech (breath, cough, chatter)"),
)

# 5 explicit Qalqalah released stops (IDs 40..44) for tilawa-hafs-v6-45.
QALQALAH_TOKENS: tuple[TokenSpec, ...] = (
    TokenSpec(40, "Q", "qʼ", "qalqalah", "lisan_aqsa", "ق", "Qalqalah qaf (released stop)"),
    TokenSpec(41, "T", "tˤʼ", "qalqalah", "lisan_nit", "ط", "Qalqalah taa emphatic (released stop)"),
    TokenSpec(42, "B", "bʼ", "qalqalah", "shafatan", "ب", "Qalqalah baa (released stop)"),
    TokenSpec(43, "J", "dʒʼ", "qalqalah", "lisan_wasat", "ج", "Qalqalah jeem (released stop)"),
    TokenSpec(44, "D", "dʼ", "qalqalah", "lisan_nit", "د", "Qalqalah daal (released stop)"),
)

PLAIN_TO_QALQALAH: dict[str, str] = {"ق": "Q", "ط": "T", "ب": "B", "ج": "J", "د": "D"}
QALQALAH_TO_PLAIN: dict[str, str] = {v: k for k, v in PLAIN_TO_QALQALAH.items()}

MADD_CLASSES: dict[int, str] = {
    0: "none",
    1: "tabii",          # 2-count natural madd / badal / iwad / silah sughra
    2: "munfasil",       # 2/4/5-count separated madd / silah kubra
    3: "muttasil",       # 4/5-count connected madd
    4: "lazim",          # 6-count obligatory madd
    5: "aarid",          # 2/4/6-count pausal madd 'arid lis-sukun
    6: "leen",           # 2/4/6-count pausal madd leen (or harfi 'ayn)
    7: "muttasil_waqf",  # 4/5/6-count connected madd at waqf
}


class V6Inventory:
    """Authoritative lookup and validation helper for `tilawa-hafs-v6-40` or `tilawa-hafs-v6-45`."""

    def __init__(self, variant: str = "45") -> None:
        if variant not in ("40", "45"):
            raise ValueError(f"Unsupported v6 inventory variant {variant!r}; expected '40' or '45'")
        self.variant = variant
        self.id = f"tilawa-hafs-v6-{variant}"
        self.tokens: tuple[TokenSpec, ...] = BASE_40_TOKENS if variant == "40" else (*BASE_40_TOKENS, *QALQALAH_TOKENS)
        self.size = len(self.tokens)
        self.code_to_id: dict[str, int] = {}
        self.id_to_code: tuple[str, ...] = tuple(t.code for t in self.tokens)
        self.id_to_symbol: tuple[str, ...] = tuple(t.symbol for t in self.tokens)
        self.base_fold: dict[str, str] = {}
        self._validate()

    def _validate(self) -> None:
        seen_codes: set[str] = set()
        seen_symbols: set[str] = set()
        for expected_id, t in enumerate(self.tokens):
            if t.id != expected_id:
                raise AssertionError(f"Non-contiguous token id {t.id} != {expected_id}")
            if t.symbol in seen_symbols:
                raise AssertionError(f"Duplicate display symbol {t.symbol!r}")
            seen_symbols.add(t.symbol)
            if t.id == 0:
                assert t.code == ""
                continue
            # Guarantee single UTF-16 BMP code unit (Python len == 1, ord <= 0xFFFF, non-combining, non-surrogate).
            if len(t.code) != 1 or ord(t.code) > 0xFFFF or 0xD800 <= ord(t.code) <= 0xDFFF:
                raise AssertionError(f"Token {t.id} code {t.code!r} is not a single UTF-16 BMP code unit")
            if unicodedata.combining(t.code) != 0 or t.code.isspace() or t.code == "|":
                raise AssertionError(f"Token {t.id} code {t.code!r} is combining, whitespace, or '|'")
            if t.code in seen_codes:
                raise AssertionError(f"Duplicate internal code {t.code!r}")
            seen_codes.add(t.code)
            self.code_to_id[t.code] = t.id
            if t.base_code and t.base_code != t.code:
                self.base_fold[t.code] = t.base_code

    @property
    def compact_tokens(self) -> str:
        """Exact `size - 1` single-code-unit string mapping `tokens[id - 1]` <-> `id` (1..size-1)."""
        return "".join(t.code for t in self.tokens if t.id > 0)

    def encode(self, compact: str) -> list[int]:
        return [self.code_to_id[c] for c in compact]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.id_to_code[i] for i in ids if i != 0)

    def fold_for_tracking(self, compact: str) -> str:
        """Fold allophones (heavy r/l, concealed nasals, qalqalah) to plain base codes for whole-Quran tracking."""
        return "".join(self.base_fold.get(c, c) for c in compact)

    def to_manifest_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "variant": self.variant,
            "size": self.size,
            "compact_tokens": self.compact_tokens,
            "base_fold": dict(self.base_fold),
            "vocab": [
                {
                    "id": t.id,
                    "code": t.code,
                    "symbol": t.symbol,
                    "category": t.category,
                    "makhraj": t.makhraj,
                    "base_code": t.base_code,
                    "meaning": t.meaning,
                }
                for t in self.tokens
            ],
        }


INVENTORY_40 = V6Inventory("40")
INVENTORY_45 = V6Inventory("45")
SHORT_VOWEL_CODES: frozenset[str] = frozenset({"a", "i", "u"})
LONG_VOWEL_CODES: frozenset[str] = frozenset({"ā", "ī", "ū"})
ALL_VOWEL_CODES: frozenset[str] = SHORT_VOWEL_CODES | LONG_VOWEL_CODES
PLAIN_CONSONANT_CODES: frozenset[str] = frozenset(
    t.code for t in BASE_40_TOKENS if t.category == "consonant" and t.code not in ("ɫ", "ʀ")
)
