"""Clean-room G2P: diacritized non-Quranic (MSA) Arabic text -> `ref-v3` 38-token atomic sequence.

PLAN-v2 Phase 1.3, broad-Arabic tier (Common Voice ar CC0, FLEURS-ar CC-BY, ClArTTS, ArVoice). Rules written from
standard Arabic orthography only.

    r = g2p("ذَهَبَ الْوَلَدُ إِلَى الْمَدْرَسَةِ")
    r.text   -> "ذaهaبa|لوaلaدu|ءilaل..."     compact ref-v3 chars, `|` between words
    r.ids    -> ref-v3 ids (1..37)          r.gem -> 1 where shadda / assimilation geminates the consonant

Covers: hamza seats -> ء (آ -> ءA), long vowels (fatha+ا/ى, kasra+ي, damma+و, dagger alef), diphthong glides,
shadda -> `gem` (never a doubled token), tanween, sun/moon ال (also after و ف ب ك and لل), hamzat al-wasl (iso onset
after a pause, dropped in connected speech, with iltiqa' as-sakinayn), taa marbuta (ت in wasl, ه at a pause),
pausal endings (final short vowel dropped, tanween fath -> A), a few common hidden-alef / silent-letter spellings,
and `foreign` (~) for words with non-Arabic letters or digits. Only `gem` is produced: tajweed aux heads (madd,
tafkheem, ghunna, qalqalah) do not apply to MSA speech and should be masked for this tier.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

COMPACT = "|ءبتثجحخدذرزسشصضطظعغفقكلمنهويںaiuAIU~"
CHAR_ID = {c: i + 1 for i, c in enumerate(COMPACT)}
FOREIGN = "~"

FATHA, DAMMA, KASRA, SUKUN, SHADDA = "َ", "ُ", "ِ", "ْ", "ّ"
FATHATAN, DAMMATAN, KASRATAN, DAGGER = "ً", "ٌ", "ٍ", "ٰ"
VOWEL_OF = {FATHA: "a", DAMMA: "u", KASRA: "i"}
TANWEEN = {FATHATAN: "a", DAMMATAN: "u", KASRATAN: "i"}
LONG_OF = {"a": "A", "i": "I", "u": "U"}
SHORT_OF = {v: k for k, v in LONG_OF.items()}
HAMZAS = set("ءأإؤئ")
ALEFS = set("اٱ")
SUN = set("تثدذرزسشصضطظلن")
LETTERS = set("ءبتثجحخدذرزسشصضطظعغفقكلمنهوي")
# Common spellings with an unwritten long alef (inserted after letter index) or a silent letter (dropped).
HIDDEN_ALEF = {"هذا": 0, "هذه": 0, "هذان": 0, "هذين": 0, "هؤلاء": 0, "ذلك": 0, "ذلكم": 0, "لكن": 0, "لكنه": 0,
               "لكنها": 0, "لكنهم": 0, "الله": 2, "لله": 1, "إله": 1, "الرحمن": 4, "طه": 0}
SILENT = {"مائة": 2, "مائتان": 2, "مائتين": 2, "أولئك": 1, "أولو": 1, "أولي": 1, "عمرو": 3}
_PUNCT = ".،,؛;:!?؟…\"'()[]«»“”-"
_TOKEN = re.compile("[^\\s" + re.escape(_PUNCT) + "]+|[" + re.escape(_PUNCT) + "]")


@dataclass
class G2P:
    text: str        # compact ref-v3 chars, words joined by `|`
    ids: list[int]   # ref-v3 ids 1..37
    gem: list[int]   # per token
    words: list[str]  # source words, one per `|`-separated group


@dataclass
class _U:  # one written letter with its marks
    ch: str
    marks: set


def _units(word: str) -> list[_U]:
    out: list[_U] = []
    for c in word:
        if unicodedata.combining(c) or c == DAGGER:
            if out:
                out[-1].marks.add(c)
        elif c != "ـ":  # tatweel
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
            return units[: len(pre) + SILENT[rest]] + units[len(pre) + SILENT[rest] + 1 :]
        if rest in HIDDEN_ALEF:
            i = len(pre) + HIDDEN_ALEF[rest]
            if DAGGER not in units[i].marks and (i + 1 >= len(units) or units[i + 1].ch not in "اى"):
                units[i].marks.add(DAGGER)
            return units
    return units


def _article(units: list[_U]) -> int:
    """Index of the article's ل (`ال` after optional و ف ب ك, or `لل`), else -1."""
    sk = _skeleton(units)
    for pre in ("", "و", "ف", "ب", "ك", "وب", "فب", "وك", "فك"):
        if sk.startswith(pre + "ال") and len(sk) > len(pre) + 3:
            return len(pre) + 1
    for pre in ("", "و", "ف"):  # li + al: unless that ل carries the shadda (merged article + noun ل, as in لِلَّيْلِ)
        if sk.startswith(pre + "لل") and len(sk) > len(pre) + 2 and SHADDA not in units[len(pre) + 1].marks:
            return len(pre) + 1
    return -1


def _word(units: list[_U], fresh: bool, pausal: bool) -> tuple[list[str], list[int], bool]:
    """Phonemes + gem flags for one word, and whether its hamzat al-wasl dropped (connected onset).
    `fresh`: starts after a pause; `pausal`: a pause follows."""
    units = _spelling_fixes(units)
    toks: list[str] = []
    gem: list[int] = []
    wasl = False
    art = _article(units)
    n = len(units)
    tanween_end = bool(units[-1].marks & set(TANWEEN)) or (
        units[-1].ch in "اى" and n > 1 and FATHATAN in units[-2].marks)

    def vowel(v: str):
        if toks and toks[-1] in ("a", "i", "u", "A", "I", "U"):
            toks.pop(), gem.pop()
        toks.append(v), gem.append(0)

    def lengthen(v: str):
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
            # hamzat al-wasl: pronounced only after a pause (article -> a; else the alef's own vowel, or u before a
            # damma on the third letter, else i)
            if fresh:
                own = next((v for mk, v in VOWEL_OF.items() if mk in m), None)
                toks += ["ء", "a" if art == 1 else own or ("u" if n > 2 and DAMMA in units[2].marks else "i")]
                gem += [0, 0]
            wasl = not fresh
            continue
        if i == art - 1 and i > 0 and ch in ALEFS:
            continue  # article alef after a prefix (وال، بال، فال، كال) is always connected
        if i == art and ch == "ل":
            nxt = units[i + 1].ch if i + 1 < n else ""
            if nxt in SUN:
                continue  # assimilated: the next consonant geminates
            toks.append("ل"), gem.append(0)
            continue
        if ch == "آ":
            toks += ["ء", "A"]
            gem += [0, 0]
            continue
        if ch in ALEFS or ch == "ى":
            if i == 0:  # bare alef with its own vowel = hamzat al-qat' written without the seat
                toks.append("ء"), gem.append(0)
                for mk, v in VOWEL_OF.items():
                    if mk in m:
                        vowel(v)
                continue
            if i > 0 and units[i - 1].marks & {FATHATAN}:
                continue  # tanween fath seat
            if last and ch == "ا" and i > 0 and units[i - 1].ch == "و" and not (units[i - 1].marks & set(VOWEL_OF)):
                continue  # alef al-fasila after waw al-jama'a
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
            return [FOREIGN], [0], False
        has_v = bool(m & (set(VOWEL_OF) | set(TANWEEN)))
        if ch in "وي" and not has_v and SHADDA not in m:
            short = "u" if ch == "و" else "i"
            # damma + و / kasra + ي = long vowel; a bare consonant before it (undiacritized) reads the same way;
            # after fatha or with sukun it stays a glide consonant (diphthong)
            if prev_v == short or (prev_v in LETTERS and SUKUN not in m):
                lengthen(short)
                continue
        repeat = bool(toks) and toks[-1] == ch  # same letter twice without shadda (across morphemes)
        geminate = SHADDA in m or repeat
        if repeat:
            toks.pop(), gem.pop()
        elif i > 0 and units[i - 1].ch == "ل" and i - 1 == art and ch in SUN:
            geminate = True
        toks.append(ch), gem.append(1 if geminate else 0)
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
        if tanween_end and len(toks) >= 3 and toks[-1] == "ن" and toks[-2] in "aiu":
            toks.pop(), gem.pop()  # tanween drops at a pause; tanween fath leaves a long a
            if toks[-1] == "a":
                toks[-1] = "A"
            else:
                toks.pop(), gem.pop()
        elif toks and toks[-1] in ("a", "i", "u") and len(toks) > 1:
            toks.pop(), gem.pop()
    return toks, gem, wasl


def _merge(toks: list[str], gem: list[int]) -> tuple[list[str], list[int]]:
    """Enforce the ref-v3 invariants: no repeated token, short+long of one vowel = long, no vowel-initial word."""
    out, g = [], []
    for t, x in zip(toks, gem):
        if out and out[-1] == t and t != "|":
            g[-1] = g[-1] or (1 if t not in "aiuAIU~" else 0)
            continue
        if out and t in SHORT_OF and out[-1] == SHORT_OF[t]:
            out[-1], g[-1] = t, 0
            continue
        if out and t in LONG_OF and out[-1] == LONG_OF[t]:
            continue
        if t in "aiuAIU" and (not out or out[-1] == "|"):
            out.append("ء"), g.append(0)
        out.append(t), g.append(x)
    return out, g


def g2p(text: str, pausal_end: bool = True, pause_at_punct: bool = True) -> G2P:
    """Diacritized Arabic sentence -> ref-v3. The utterance starts fresh; it ends pausally if `pausal_end`; with
    `pause_at_punct`, punctuation inside the sentence is a pause too (pausal ending before, fresh onset after)."""
    text = unicodedata.normalize("NFC", text)
    items = _TOKEN.findall(text)
    words: list[tuple[str, bool]] = []  # (word, pause after)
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
    src: list[str] = []
    fresh = True
    for w, pause in words:
        units = _units(w)
        if not units:
            continue
        if any(not ("؀" <= u.ch <= "ۿ") for u in units):
            wt, wg, wasl = [FOREIGN], [0], False
        else:
            wt, wg, wasl = _word(units, fresh, pause)
        if toks and wasl:
            _connect(toks, gem)
        if toks:
            toks.append("|"), gem.append(0)
        toks += wt
        gem += wg
        src.append(w)
        fresh = pause
    toks, gem = _merge(toks, gem)
    s = "".join(toks)
    return G2P(s, [CHAR_ID[c] for c in s], gem, src)


def _connect(toks: list[str], gem: list[int]) -> None:
    """Iltiqa' as-sakinayn before a word whose hamzat al-wasl dropped (it starts with a sakin consonant): a final
    long vowel shortens; a final sakin consonant takes a helper vowel (u after a plural م, a after من, else i)."""
    last = toks[-1]
    if last in SHORT_OF:
        toks[-1] = SHORT_OF[last]
    elif last not in "aiu~":
        word = toks[len(toks) - 1 - toks[::-1].index("|") + 1 :] if "|" in toks else toks
        helper = "a" if word == ["م", "i", "ن"] else "u" if last == "م" and len(word) >= 3 and word[-3] in "هكت" else "i"
        toks.append(helper), gem.append(0)


if __name__ == "__main__":
    import sys

    for line in sys.stdin:
        if line.strip():
            print(g2p(line).text)
