"""Clean-room MSA G2P directly into `tilawa-hafs-v6` (`ClArTTS` + `ArVoice` broad Arabic tier).

Produces:
  - Continuous 1-code-unit `tilawa-hafs-v6` codes and integer IDs (zero `|` boundary token).
  - Exact word boundaries (`word_spans`) in token indices.
  - Overlapping `gem` hold flags (0/1).
  - Explicit supervision masks (`supervise_nasal=False`, `supervise_madd=False`,
    `supervise_qalqalah=False`) because non-Quranic MSA does not enforce Quranic tajweed holds!
"""

from __future__ import annotations

import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v6_inventory import INVENTORY_40, INVENTORY_45, V6Inventory  # noqa: E402

FATHA, DAMMA, KASRA, SUKUN, SHADDA = "َ", "ُ", "ِ", "ْ", "ّ"
FATHATAN, DAMMATAN, KASRATAN, DAGGER = "ً", "ٌ", "ٍ", "ٰ"
VOWEL_OF = {FATHA: "a", DAMMA: "u", KASRA: "i"}
TANWEEN = {FATHATAN: "a", DAMMATAN: "u", KASRATAN: "i"}
LONG_OF = {"a": "ā", "i": "ī", "u": "ū"}
SHORT_OF = {v: k for k, v in LONG_OF.items()}
HAMZAS = set("ءأإؤئ")
ALEFS = set("اٱ")
SUN = set("تثدذرزسشصضطظلن")
LETTERS = set("ءبتثجحخدذرزسشصضطظعغفقكلمنهوي")
NON_SPEECH = "§"

HIDDEN_ALEF = {
    "هذا": 0, "هذه": 0, "هذان": 0, "هذين": 0, "هؤلاء": 0, "ذلك": 0, "ذلكم": 0,
    "لكن": 0, "لكنه": 0, "لكنها": 0, "لكنهم": 0, "الله": 2, "لله": 1, "إله": 1, "الرحمن": 4, "طه": 0,
}
SILENT = {"مائة": 2, "مائتان": 2, "مائتين": 2, "أولئك": 1, "أولو": 1, "أولي": 1, "عمرو": 3}
_PUNCT = ".،,؛;:!?؟…\"'()[]«»“”-"
_TOKEN = re.compile("[^\\s" + re.escape(_PUNCT) + "]+|[" + re.escape(_PUNCT) + "]")


@dataclass
class V6G2P:
    compact: str                      # Continuous tilawa-hafs-v6 codes (no '|')
    ids: list[int]                    # Numeric token IDs (1..39; qalqalah never emitted in MSA)
    gem: list[int]                    # Per-token gemination flag (0/1)
    word_spans: list[tuple[int, int]] # Half-open token spans per word
    words: list[str]
    # Explicit masks: MSA supervises phonemes + gem only; tajweed-specific rules are masked!
    supervise_gem: bool = True
    supervise_nasal: bool = False
    supervise_madd: bool = False
    supervise_qalqalah: bool = False


@dataclass
class _U:
    ch: str
    marks: set[str]


def _units(word: str) -> list[_U]:
    out: list[_U] = []
    for c in word:
        if unicodedata.combining(c) or c == DAGGER:
            if out:
                out[-1].marks.add(c)
        elif c != "ـ":
            out.append(_U(c, set()))
    return out


def _skeleton(units: list[_U]) -> str:
    return "".join(u.ch for u in units).replace("ٱ", "ا")


def _spelling_fixes(units: list[_U]) -> list[_U]:
    sk = _skeleton(units)
    for pre in ("", "و", "ف", "ب", "ك", "ل"):
        rest = sk[len(pre):] if sk.startswith(pre) else None
        if rest is None:
            continue
        if rest in SILENT:
            idx = len(pre) + SILENT[rest]
            return units[:idx] + units[idx + 1:]
        if rest in HIDDEN_ALEF:
            idx = len(pre) + HIDDEN_ALEF[rest]
            if DAGGER not in units[idx].marks and (idx + 1 >= len(units) or units[idx + 1].ch not in "اى"):
                units[idx].marks.add(DAGGER)
            return units
    return units


def _article(units: list[_U]) -> int:
    sk = _skeleton(units)
    for pre in ("", "و", "ف", "ب", "ك", "وب", "فب", "وك", "فك"):
        if sk.startswith(pre + "ال") and len(sk) > len(pre) + 3:
            return len(pre) + 1
    for pre in ("", "و", "ف"):
        if sk.startswith(pre + "لل") and len(sk) > len(pre) + 2 and SHADDA not in units[len(pre) + 1].marks:
            return len(pre) + 1
    return -1


def _word(units: list[_U], fresh: bool, pausal: bool, prev_vowel: str | None) -> tuple[list[str], list[int], bool]:
    units = _spelling_fixes(units)
    sk = _skeleton(units)
    is_jalalah_heavy = sk in ("الله", "والله", "فالله", "تالله") and (prev_vowel is None or prev_vowel in ("a", "u", "ā", "ū"))

    toks: list[str] = []
    gem: list[int] = []
    wasl = False
    art = _article(units)
    n = len(units)
    tanween_end = bool(units[-1].marks & set(TANWEEN)) or (
        units[-1].ch in "اى" and n > 1 and FATHATAN in units[-2].marks
    )

    def vowel(v: str) -> None:
        if toks and toks[-1] in ("a", "i", "u", "ā", "ī", "ū"):
            toks.pop(), gem.pop()
        toks.append(v), gem.append(0)

    def lengthen(v: str) -> None:
        if toks and toks[-1] == v:
            toks[-1] = LONG_OF[v]
        elif toks and toks[-1] == LONG_OF[v]:
            pass
        else:
            vowel(LONG_OF[v])

    for i, u in enumerate(units):
        ch, m = u.ch, u.marks
        last = i == n - 1
        prev_v = toks[-1] if toks else None
        if i == 0 and ch in ALEFS and (ch == "ٱ" or art == 1 or (n > 1 and SUKUN in units[1].marks)):
            if fresh:
                own = next((v for mk, v in VOWEL_OF.items() if mk in m), None)
                toks += ["ء", "a" if art == 1 else own or ("u" if n > 2 and DAMMA in units[2].marks else "i")]
                gem += [0, 0]
            wasl = not fresh
            continue
        if i == art - 1 and i > 0 and ch in ALEFS:
            continue
        if i == art and ch == "ل":
            nxt = units[i + 1].ch if i + 1 < n else ""
            if nxt in SUN:
                continue
            toks.append("ل"), gem.append(0)
            continue
        if ch == "آ":
            toks += ["ء", "ā"]
            gem += [0, 0]
            continue
        if ch in ALEFS or ch == "ى":
            if i == 0:
                toks.append("ء"), gem.append(0)
                for mk, v in VOWEL_OF.items():
                    if mk in m:
                        vowel(v)
                continue
            if i > 0 and units[i - 1].marks & {FATHATAN}:
                continue
            if last and ch == "ا" and i > 0 and units[i - 1].ch == "و" and not (units[i - 1].marks & set(VOWEL_OF)):
                continue
            lengthen("i" if ch == "ى" and prev_v == "i" else "a")
            continue
        if ch == "ة":
            if last and pausal:
                toks.append("ه"), gem.append(0)
                return toks, gem, wasl
            ch = "ت"
        if ch in HAMZAS:
            ch = "ء"
        if ch not in LETTERS:
            return [NON_SPEECH], [0], False

        has_v = bool(m & (set(VOWEL_OF) | set(TANWEEN)))
        if ch in "وي" and not has_v and SHADDA not in m:
            short = "u" if ch == "و" else "i"
            if prev_v == short or (prev_v in LETTERS and SUKUN not in m):
                lengthen(short)
                continue

        # Standard Arabic heavy/light raa and lam al-jalalah mapping.
        out_ch = ch
        if ch == "ل" and is_jalalah_heavy and i >= n - 2:
            out_ch = "ɫ"
        elif ch == "ر":
            # Heavy raa with fatha/damma, or sakin after fatha/damma; light with kasra.
            if (FATHA in m or DAMMA in m or FATHATAN in m or DAMMATAN in m or DAGGER in m):
                out_ch = "ʀ"
            elif KASRA in m or KASRATAN in m:
                out_ch = "ر"
            elif prev_v in ("a", "u", "ā", "ū"):
                out_ch = "ʀ"
            else:
                out_ch = "ر"

        repeat = bool(toks) and toks[-1] == out_ch
        geminate = SHADDA in m or repeat
        if repeat:
            toks.pop(), gem.pop()
        elif i > 0 and units[i - 1].ch == "ل" and i - 1 == art and ch in SUN:
            geminate = True

        toks.append(out_ch), gem.append(1 if geminate else 0)
        for mk, v in VOWEL_OF.items():
            if mk in m:
                vowel(v)
        if DAGGER in m:
            lengthen("a")
        for mk, v in TANWEEN.items():
            if mk in m:
                vowel(v)
                toks.append("ن"), gem.append(0)

    if pausal:
        if tanween_end and len(toks) >= 3 and toks[-1] == "ن" and toks[-2] in ("a", "i", "u"):
            toks.pop(), gem.pop()
            if toks[-1] == "a":
                toks[-1] = "ā"
            else:
                toks.pop(), gem.pop()
        elif toks and toks[-1] in ("a", "i", "u") and len(toks) > 1:
            toks.pop(), gem.pop()
    return toks, gem, wasl


def _clean_word_tokens(wt: list[str], wg: list[int]) -> tuple[list[str], list[int]]:
    out: list[str] = []
    g: list[int] = []
    for t, x in zip(wt, wg):
        if out and out[-1] == t:
            g[-1] = g[-1] or (1 if t not in ("a", "i", "u", "ā", "ī", "ū", NON_SPEECH) else 0)
            continue
        if out and t in SHORT_OF and out[-1] == SHORT_OF[t]:
            out[-1], g[-1] = t, 0
            continue
        if out and t in LONG_OF and out[-1] == LONG_OF[t]:
            continue
        if t in ("a", "i", "u", "ā", "ī", "ū") and not out:
            out.append("ء"), g.append(0)
        out.append(t), g.append(x)
    return out, g


def g2p_v6(
    text: str,
    *,
    variant: str = "45",
    pausal_end: bool = True,
    pause_at_punct: bool = True,
) -> V6G2P:
    """Convert diacritized MSA text into clean-room `tilawa-hafs-v6` codes and numeric IDs."""
    inv: V6Inventory = INVENTORY_45 if variant == "45" else INVENTORY_40
    text = unicodedata.normalize("NFC", text)
    items = _TOKEN.findall(text)
    words: list[tuple[str, bool]] = []
    for it in items:
        if it in _PUNCT:
            if words and pause_at_punct:
                words[-1] = (words[-1][0], True)
            continue
        words.append((it, False))
    if words:
        words[-1] = (words[-1][0], words[-1][1] or pausal_end)

    toks: list[str] = []
    gem: list[int] = []
    spans: list[tuple[int, int]] = []
    src: list[str] = []
    fresh = True

    for w, pause in words:
        units = _units(w)
        if not units:
            continue
        prev_v = toks[-1] if toks and toks[-1] in ("a", "i", "u", "ā", "ī", "ū") else None
        if any(not ("\u0600" <= u.ch <= "\u06ff") for u in units):
            wt, wg, wasl = [NON_SPEECH], [0], False
        else:
            wt, wg, wasl = _word(units, fresh, pause, prev_v)
        wt, wg = _clean_word_tokens(wt, wg)
        if toks and wasl:
            # Iltiqa' as-sakinayn on previous word's end.
            if toks[-1] in SHORT_OF:
                toks[-1] = SHORT_OF[toks[-1]]
            elif toks[-1] not in ("a", "i", "u", NON_SPEECH):
                prev_start = spans[-1][0] if spans else 0
                prev_word = toks[prev_start:]
                helper = (
                    "a" if prev_word == ["م", "i", "ن"]
                    else "u" if toks[-1] == "م" and len(prev_word) >= 3 and prev_word[-3] in "هكت"
                    else "i"
                )
                toks.append(helper), gem.append(0)
                if spans:
                    spans[-1] = (spans[-1][0], len(toks))

        start = len(toks)
        toks.extend(wt)
        gem.extend(wg)
        spans.append((start, len(toks)))
        src.append(w)
        fresh = pause

    compact = "".join(toks)
    return V6G2P(
        compact=compact,
        ids=inv.encode(compact),
        gem=gem,
        word_spans=spans,
        words=src,
    )
