"""E3+++ anti-LM, pronunciation-contrast and context generators on `ref-v3` (PLAN-v2 Phase 1.3, PLAN-v3 §3.B).

Works on 16 kHz float32 waveforms (numpy, or CPU torch tensors via `np.asarray`) with per-word `word_cuts_ms`, and
`packages/core/assets/ref-v3.json`. Deterministic for a given `np.random.Generator`; fast enough to run inside a
PyTorch DataLoader worker (build one `ReciterPool` per reciter per worker, then sample).

    pool = ReciterPool(clips)                      # all clips of ONE reciter
    ex = pool.random_stream(rng)                   # (a) random-order same-reciter word stream
    err, ctl = pool.minimal_pair(i, "consonant", rng)   # (b) edit + same-seam clean control (or None)
    err, ctl = pool.minimal_pair(i, "shadda_drop", rng) # (b) duration edit (shadda_drop/add, madd_short) + control
    err, ctl = pool.minimal_pair(i, "tafkheem_swap", rng)  # (b) tajweed edit (tafkheem_swap, ghunna_drop,
                                                          #     qalqalah_drop): one aux label flips, text kept
    ex = pool.non_speech(i, rng, events=breaths)   # breaths / coughs as `~` words, room-tone silences unlabelled
    ex = pool.concat(i, 3, rng)                    # (c) consecutive-ayah concatenation
    ex = pool.repeat(i, "restart", rng)            # (c) learner self-correction repeat
    ex = continuous_example(wav, keys, word_cuts)  # (c) real continuous multi-ayah audio, wasl/waqf from pauses

Label truth rule: a word's label always describes the audio that is actually there. Its onset is the isolated
(`iso`) onset when the source audio starts fresh (ayah-initial, or after a pause >= `pause_threshold_ms`); its
ending is the legal `waqf` form when the source audio stops there (ayah-final, or before such a pause). So a stream's
first word is drawn from fresh-onset words (or words whose iso onset equals the connected one) and its last word
from pausal-ending words (or words whose waqf form equals the connected one). A per-ayah clip always ends pausally,
so `concat` labels every junction `waqf`; the ayah-final wasl form `we` is only used on real continuous audio
(`continuous_example`), where the pause before the next ayah is observed rather than synthesized.

Clean-room: built only from `ref-v3` (Tanzil + quran-transcript, MIT) and the rules written below.
"""

from __future__ import annotations

import difflib
import json
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from splice import join, rms, snap

SR = 16_000
REF_PATH = str(Path(__file__).resolve().parent.parent / "packages/core/assets/ref-v3.json")
AUX = ("gem", "madd", "tafkheem", "ghunna", "qalqalah")
COMPACT = "|ءبتثجحخدذرزسشصضطظعغفقكلمنهويںaiuAIU~"  # ref-v3 ids 1..37 in order (0 = blank)
CHAR_ID = {c: i + 1 for i, c in enumerate(COMPACT)}
LONG = {"A": "a", "I": "i", "U": "u"}
VOWELS = frozenset("aiuAIU")
QALQALAH = frozenset("قطبجد")
# High-frequency learner makharij confusions (PLAN-v3 §3.B.1), each pair swapped both ways.
CONFUSIONS = ("قك", "صس", "ضد", "ضظ", "طت", "حه", "حخ", "عء", "ثس", "ثت", "ذز", "ذد", "ظز", "ظذ",
              "خغ", "غق", "غر", "جش", "جز", "فب", "نم")
CONSONANT_SWAPS = {c: "".join(b if a == c else a for a, b in CONFUSIONS if c in (a, b)) for c in "".join(CONFUSIONS)}
VOWEL_SWAPS = {"a": "Aiu", "A": "a", "i": "Iau", "I": "i", "u": "Uai", "U": "u"}
SWAPS = {"consonant": {k: tuple(v) for k, v in CONSONANT_SWAPS.items()}, "vowel": {k: tuple(v) for k, v in VOWEL_SWAPS.items()}}
# Duration edits: kind -> WSOLA scale range of the edited phone. Controls are rescaled by CONTROL_SCALE.
DURATION_EDITS = {"shadda_drop": (0.45, 0.60), "shadda_add": (1.8, 2.3), "madd_short": (0.30, 0.45)}
CONTROL_SCALE = (0.9, 1.1)
# Usable phone span (ms). Outside it the aligner probably absorbed a pause or squeezed the phone, so the edit would
# hit the wrong audio. A held 4-6 harakat madd legitimately runs longer.
SPAN_MS = (15.0, 400.0)
MADD_MAX_MS = 1200.0
# Tajweed edits (pronun-bench-v3 recipes, `v3_pronun_bench_render.py`): each flips one aux label and keeps the text,
# so the aux heads must hear the reciter instead of reading the canonical text.
AUX_EDITS = ("tafkheem_swap", "ghunna_drop", "qalqalah_drop")
GHUNNA_DROP_SCALE = (0.40, 0.55)  # WSOLA squeeze of a held nasal, then a nasal-band cut
TAFKHEEM_FLIP = {"0": "2", "2": "0"}  # moraqaq <-> mofakham
CONTINUANTS = frozenset("ثحخذزسشصظعغفهلمنوير")  # consonants that can be held longer (added-shadda hosts)
LONG_MADD = frozenset("23457")  # munfasil, muttasil, lazim, aarid, muttasil_waqf: 4-6 harakat
FOREIGN = ("~", ("0",) * 5)  # ref-v3 id 37: breath / cough / filler, as its own word
STATE_FRAME = 320  # speech_state frame (20 ms): 0 silence, 1 speech, 2 non_speech

Form = tuple[str, tuple[str, ...]]  # (compact chars, one aux digit string per AUX key, same length)


@dataclass(frozen=True)
class Config:
    pad_ms: float = 30.0                 # audio kept around each word cut (bounded by the mid-gap to its neighbours)
    fade_ms: float = 8.0                 # raised-cosine crossfade at every join
    pause_threshold_ms: float = 250.0    # source gap at/above this = reciter stopped (waqf) / restarted (iso onset)
    micro_pause_ms: tuple[float, float] = (20.0, 120.0)   # synthetic gap between connected words
    pause_ms: tuple[float, float] = (250.0, 600.0)        # synthetic gap after a pausal word / before a fresh onset
    ayah_gap_ms: tuple[float, float] = (300.0, 1200.0)    # synthetic gap between separately-recorded ayahs
    stream_words: tuple[int, int] = (4, 12)
    kd_margin_ms: float = 80.0           # KD masked over edited seams +- this
    mask_context_seams: bool = False     # also mask KD at stream / concat / repeat seams (edits are always masked)
    frame_ms: float = 40.0               # kd_mask frame (log_probs rate, 25 Hz)


CFG = Config()


class Clip:
    """One recorded ayah. `word_cuts_ms[i]` = (start, end) of word i of ayah (s, a) in `wav`.

    `phone_cuts_ms` (optional, from teacher forced alignment) = one (start, end) per non-`|` token of
    `ReciterPool.labels[i]`; it enables phone-level minimal pairs, otherwise they fall back to word-level donors."""

    __slots__ = ("_wav", "s", "a", "word_cuts_ms", "reciter", "phone_cuts_ms", "fresh_start", "pausal_end", "wav_fn")

    def __init__(
        self,
        wav: np.ndarray | None,
        s: int,
        a: int,
        word_cuts_ms: Sequence[tuple[float, float]],
        reciter: str = "",
        phone_cuts_ms: Sequence[tuple[float, float]] | None = None,
        fresh_start: bool = True,
        pausal_end: bool = True,
        wav_fn: Callable[[], np.ndarray] | None = None,
    ):
        self._wav = None if wav is None else np.asarray(wav, dtype=np.float32).reshape(-1)
        self.s = s
        self.a = a
        self.word_cuts_ms = word_cuts_ms
        self.reciter = reciter
        self.phone_cuts_ms = phone_cuts_ms
        self.fresh_start = fresh_start
        self.pausal_end = pausal_end
        self.wav_fn = wav_fn
        if self._wav is None and self.wav_fn is None:
            raise ValueError("Clip requires either wav or wav_fn")

    @property
    def wav(self) -> np.ndarray:
        if self._wav is None:
            assert self.wav_fn is not None
            self._wav = np.asarray(self.wav_fn(), dtype=np.float32).reshape(-1)
        return self._wav

    @wav.setter
    def wav(self, value: np.ndarray | None) -> None:
        self._wav = None if value is None else np.asarray(value, dtype=np.float32).reshape(-1)


@dataclass
class Example:
    wav: np.ndarray                 # float32, 16 kHz
    text: str                       # ref-v3 compact chars, words joined by `|`
    tokens: np.ndarray              # int64 ref-v3 ids (1..37), CTC target
    aux: dict[str, np.ndarray]      # int8 per token, same length as tokens (`|` = 0)
    word_ms: np.ndarray             # (n_words, 2) exact word (start, end) in `wav`
    word_src: list[tuple[int, int, int]]  # (surah, ayah, word index) of each output word
    kd_mask: np.ndarray             # float32 per `frame_ms` frame: 1 = apply KD, 0 = masked (edited seam +- margin)
    splices: list[tuple[int, int]]  # (left speech end, right speech start) output samples of every splice
    kind: str
    meta: dict = field(default_factory=dict)
    speech_state: np.ndarray | None = None  # int8 per 20 ms frame: 0 silence, 1 speech, 2 non_speech (`~` words)


# ---------------------------------------------------------------- ref-v3 forms


@lru_cache(maxsize=2)
def load_ref(path: str = REF_PATH) -> dict[tuple[int, int], dict]:
    doc = json.loads(Path(path).read_text("utf-8"))
    if doc["version"] != "ref-v3" or doc["inventory"]["compact_tokens"] != COMPACT:
        raise ValueError(f"{path} is not the frozen ref-v3 inventory")
    return {(a["s"], a["a"]): a for a in doc["ayahs"]}


def token_ids(chars: str) -> np.ndarray:
    return np.array([CHAR_ID[c] for c in chars], dtype=np.int64)


def _kind(c: str) -> str:
    return "v" if c in VOWELS else "|" if c == "|" else "c"


def _align(base: str, base_aux: Sequence[str], new: str) -> tuple[str, ...]:
    """Aux for `new`, copied from `base` through a char alignment; inserted chars get 0 (plain nasal ghunna for ن/م)."""
    out = [["0"] * len(new) for _ in AUX]
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, base, new, autojunk=False).get_opcodes():
        if tag in ("equal", "replace"):
            for d in range(min(i2 - i1, j2 - j1)):
                if _kind(base[i1 + d]) == _kind(new[j1 + d]):
                    for k in range(len(AUX)):
                        out[k][j1 + d] = base_aux[k][i1 + d]
    for j, c in enumerate(new):
        if c in "نم" and out[3][j] == "0":
            out[3][j] = "1"
    return tuple("".join(x) for x in out)


def _set(aux: tuple[str, ...], key: str, j: int, v: int) -> tuple[str, ...]:
    k = AUX.index(key)
    s = aux[k]
    return aux[:k] + (s[:j] + str(v) + s[j + 1 :],) + aux[k + 1 :]


def _pausal_fix(chars: str, aux: tuple[str, ...], wm: int) -> tuple[str, ...]:
    """Pausal madd class (`wm`) on the waqf form's last long vowel (or leen glide), qalqalah kubra on a final قطبجد."""
    if wm in (5, 7):
        j = max((i for i, c in enumerate(chars) if c in LONG), default=-1)
        if j >= 0:
            aux = _set(aux, "madd", j, wm)
    elif wm == 6:
        j = max((i for i, c in enumerate(chars) if c in "وي"), default=-1)
        if j >= 0:
            aux = _set(_set(aux, "madd", j, 6), "gem", j, 0)
    elif wm == 1 and chars[-1] in LONG and aux[1][-1] == "0":
        aux = _set(aux, "madd", len(chars) - 1, 1)
    if chars[-1] in QALQALAH:
        aux = _set(aux, "qalqalah", len(chars) - 1, 2)
    return aux


def _wasl_fix(chars: str, aux: tuple[str, ...]) -> tuple[str, ...]:
    """Undo pausal-only aux on a wasl form: aarid -> tabii, muttasil_waqf -> muttasil, leen -> none, no kubra."""
    madd = aux[1].translate(str.maketrans("576", "130"))
    q = "".join(("1" if i + 1 < len(chars) and chars[i + 1] not in VOWELS else "0") if v == "2" else v
                for i, v in enumerate(aux[4]))
    return (aux[0], madd, aux[2], aux[3], q)


def _check(chars: str) -> None:
    for i in range(1, len(chars)):
        if chars[i] == chars[i - 1]:
            raise ValueError(f"repeated token {chars[i]!r} at {i} in {chars!r}")
    if any(c not in CHAR_ID for c in chars):
        raise ValueError(f"unknown token in {chars!r}")


@lru_cache(maxsize=500_000)
def word_form(s: int, a: int, wi: int, fresh: bool, pausal: bool, ref: str = REF_PATH) -> Form:
    """ref-v3 form of word `wi` of (s, a) for the audio context: `fresh` onset (start/restart) and `pausal` ending."""
    ay = load_ref(ref)[(s, a)]
    n = len(ay["w"])
    o = ay["o"] + [len(ay["p"]) + 1]
    chars = ay["p"][o[wi] : o[wi + 1] - 1]  # connected form; ayah-initial onset is iso, ayah-final ending is waqf
    aux = tuple(ay["aux"][k][o[wi] : o[wi + 1] - 1] for k in AUX)
    if pausal and wi < n - 1:
        new = ay["waqf"][wi][0]
        chars, aux = new, _pausal_fix(new, _align(chars, aux, new), ay["wm"][wi])
    elif not pausal and wi == n - 1:
        new = ay["we"]
        chars, aux = new, _wasl_fix(new, _align(chars, aux, new))
    if fresh and wi > 0:
        iso, wq = ay["iso"][wi][0], ay["waqf"][wi][0]
        k = len(os.path.commonprefix([iso[::-1], wq[::-1]]))
        pre_iso, pre_conn = iso[: len(iso) - k], wq[: len(wq) - k]
        if chars.startswith(pre_conn):
            new = pre_iso + chars[len(pre_conn) :]
            chars, aux = new, _align(chars, aux, new)
            if not pre_iso:  # same onset letter: gemination / ghunna from the previous word's idgham is gone
                aux = _set(_set(aux, "gem", 0, 0), "ghunna", 0, 1 if chars[0] in "نم" else 0)
    elif not fresh and wi == 0 and ay["w"][0].startswith("ٱ") and chars[0] == "ء" and len(chars) > 2:
        chars, aux = chars[2:], tuple(x[2:] for x in aux)  # hamzat al-wasl drops in connected speech
    _check(chars)
    return chars, aux


def _wasl_join(prev: Form, nxt: Form, hamzat_wasl: bool) -> tuple[Form, Form]:
    """Cross-ayah wasl assimilation between `prev` (ending in its `we` form) and `nxt` (connected onset).

    Covers iltiqa' as-sakinayn before hamzat al-wasl, noon sakinah / tanween (izhar, iqlab, idgham, ikhfaa), meem
    sakinah (idgham shafawi, ikhfaa shafawi), mutamathilayn, and munfasil madd before hamza.
    ponytail: rules over the compact form only; rarer cross-ayah cases (e.g. lam-shamsiyyah after a sakin) stay izhar."""
    (pc, pa), (nc, na) = prev, nxt
    last, first = pc[-1], nc[0]
    if hamzat_wasl:
        if last in LONG:
            pc = pc[:-1] + LONG[last]
            pa = _set(pa, "madd", len(pc) - 1, 0)
        elif last not in VOWELS:
            pc += "u" if last == "م" else "i"
            pa = tuple(x + "0" for x in pa)
    elif last in "نم" and len(pc) > 1 and pc[-2] in VOWELS:
        drop, gem, ghunna = False, False, None
        if last == "ن":
            if first == "ب":
                pc = pc[:-1] + "م"
                pa = _set(pa, "ghunna", len(pc) - 1, 2)
            elif first in "ينمو":
                drop, gem, ghunna = True, True, 2
            elif first in "رل":
                drop, gem = True, True
            elif first not in "ءهعحغخ":
                pc = pc[:-1] + "ں"
                pa = _set(pa, "ghunna", len(pc) - 1, 2)
        elif first == "م":
            drop, gem, ghunna = True, True, 2
        elif first == "ب":
            pa = _set(pa, "ghunna", len(pc) - 1, 2)
        if drop:
            pc, pa = pc[:-1], tuple(x[:-1] for x in pa)
        if gem:
            na = _set(na, "gem", 0, 1)
        if ghunna is not None:
            na = _set(na, "ghunna", 0, ghunna)
    elif last == first and last not in VOWELS:
        pc, pa = pc[:-1], tuple(x[:-1] for x in pa)
        na = _set(na, "gem", 0, 1)
    if pc[-1] in LONG and nc[0] == "ء":
        pa = _set(pa, "madd", len(pc) - 1, 2)
    _check(pc)
    _check(nc)
    return (pc, pa), (nc, na)


# ---------------------------------------------------------------- audio assembly


class _Out:
    """Appends audio pieces with a raised-cosine crossfade and records word labels, timestamps and splices."""

    def __init__(self, fade: int):
        self.fade = fade
        self.wav = np.zeros(0, np.float32)
        self.forms: list[Form] = []
        self.word_ms: list[tuple[float, float]] = []
        self.src: list[tuple[int, int, int]] = []
        self.splices: list[tuple[int, int]] = []
        self._speech_end: int | None = None

    def add(self, x: np.ndarray, speech: bool = True) -> int:
        x = np.asarray(x, np.float32)
        n = min(self.fade, len(self.wav), len(x))
        start = len(self.wav) - n
        if speech and self._speech_end is not None:
            self.splices.append((self._speech_end, start))
        self.wav = join(self.wav, x, n) if n else np.concatenate([self.wav, x])
        if speech:
            self._speech_end = len(self.wav)
        return start

    def gap(self, n: int, floor: float, rng: np.random.Generator) -> None:
        if n > 0:
            self.add((rng.standard_normal(n) * floor).astype(np.float32), speech=False)

    def word(self, form: Form, start: float, end: float, src: tuple[int, int, int]) -> None:
        self.forms.append(form)
        self.word_ms.append((start * 1000 / SR, end * 1000 / SR))
        self.src.append(src)

    def finish(self, kind: str, cfg: Config, mask: Sequence[tuple[int, int]], meta: dict | None = None) -> Example:
        text = "|".join(f[0] for f in self.forms)
        _check(text)
        aux = {k: np.frombuffer("0".join(f[1][i] for f in self.forms).encode(), np.uint8).astype(np.int8) - 48
               for i, k in enumerate(AUX)}
        fs = int(round(cfg.frame_ms * SR / 1000))
        kd = np.ones(-(-len(self.wav) // fs), np.float32)
        m = int(cfg.kd_margin_ms * SR / 1000)
        for lo, hi in mask:
            kd[max(0, (lo - m) // fs) : max(0, -(-(hi + m) // fs))] = 0.0
        state = speech_state(len(self.wav), [w for f, w in zip(self.forms, self.word_ms) if f[0] != "~"],
                             [w for f, w in zip(self.forms, self.word_ms) if f[0] == "~"])
        return Example(self.wav, text, token_ids(text), aux, np.asarray(self.word_ms, float).reshape(-1, 2),
                       list(self.src), kd, list(self.splices), kind, meta or {}, state)


def speech_state(n_samples: int, speech_ms: Sequence[tuple[float, float]],
                 non_speech_ms: Sequence[tuple[float, float]] = ()) -> np.ndarray:
    """int8 per 20 ms frame of an `n_samples` clip: 1 if the frame centre is in a speech span, 2 in a non-speech
    span (wins over speech), else 0 (silence / room tone)."""
    centres = (np.arange(-(-n_samples // STATE_FRAME)) + 0.5) * STATE_FRAME * 1000 / SR
    out = np.zeros(len(centres), np.int8)
    for value, spans in ((1, speech_ms), (2, non_speech_ms)):
        for t0, t1 in spans:
            out[np.searchsorted(centres, t0) : np.searchsorted(centres, t1)] = value
    return out


def noise_burst(rng: np.random.Generator, ms: tuple[float, float] = (150.0, 600.0)) -> np.ndarray:
    """Synthetic breath / filler noise: a random band of noise under a smooth envelope, unit RMS.
    ponytail: a stand-in for real breaths and coughs; pass a recorded bank as `ReciterPool.non_speech(events=...)`."""
    n = _ms(rng, ms)
    f = np.fft.rfftfreq(n, 1 / SR)
    band = np.exp(-0.5 * ((f - rng.uniform(300, 3000)) / rng.uniform(300, 2500)) ** 2)
    x = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * band, n) * np.hanning(n) ** rng.uniform(0.5, 2.0)
    return (x / max(rms(x), 1e-9)).astype(np.float32)


def stretch(x: np.ndarray, scale: float) -> np.ndarray:
    """x made `scale` times as long, pitch kept (WSOLA with a 16 ms window)."""
    from v2_phone_aug import tempo  # scipy-backed module; only duration edits need it

    return tempo(x, 1 / scale, win=256, tol=64)[0]


def _floor(x: np.ndarray) -> float:
    """Room-tone level: 10th percentile of 20 ms frame RMS."""
    f = x[: len(x) // 320 * 320].reshape(-1, 320) if len(x) >= 320 else x.reshape(1, -1)
    return max(1e-5, float(np.percentile(np.sqrt(np.mean(np.square(f, dtype=np.float64), axis=1)), 10)))


def _ms(rng: np.random.Generator, lo_hi: tuple[float, float]) -> int:
    return int(rng.uniform(*lo_hi) * SR / 1000)


# ---------------------------------------------------------------- per-reciter pool


class _LazyClipTable:
    """Sequence view that computes per-clip waveform values (floor / word bounds) only for clips touched."""

    def __init__(self, n: int, compute: Callable[[int], object]):
        self._n = n
        self._compute = compute
        self._cache: dict[int, object] = {}

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, idx: int):
        if idx < 0:
            idx += self._n
        if idx not in self._cache:
            self._cache[idx] = self._compute(idx)
        return self._cache[idx]


class ReciterPool:
    """All clips of one reciter plus the indexes the generators sample from. Build once per reciter per worker."""

    def __init__(self, clips: Sequence[Clip], cfg: Config = CFG, ref: str = REF_PATH):
        if len({c.reciter for c in clips}) > 1:
            raise ValueError("ReciterPool takes clips of exactly one reciter")
        self.clips, self.cfg, self.ref = list(clips), cfg, ref
        ayahs = load_ref(ref)
        self.by_key = {(c.s, c.a): i for i, c in enumerate(self.clips)}
        self.ctx: list[list[tuple[bool, bool]]] = []
        self.labels: list[list[Form]] = []
        self._cuts: list[list[tuple[float, float]]] = []
        for c in self.clips:
            n = len(ayahs[(c.s, c.a)]["w"])
            cuts = [tuple(map(float, w)) for w in c.word_cuts_ms]
            if len(cuts) != n:
                raise ValueError(f"{c.s}:{c.a} has {n} words but {len(cuts)} word cuts")
            t = cfg.pause_threshold_ms
            ctx = [(c.fresh_start if i == 0 else cuts[i][0] - cuts[i - 1][1] >= t,
                    c.pausal_end if i == n - 1 else cuts[i + 1][0] - cuts[i][1] >= t) for i in range(n)]
            self.ctx.append(ctx)
            self.labels.append([word_form(c.s, c.a, i, f, p, ref) for i, (f, p) in enumerate(ctx)])
            self._cuts.append(cuts)
        self.floors = _LazyClipTable(len(self.clips), lambda i: _floor(self.clips[i].wav))
        self.bounds = _LazyClipTable(len(self.clips), lambda i: self._bounds(self.clips[i], self._cuts[i]))
        self._words: dict[str, list[tuple[int, int]]] | None = None
        self._phones: dict[str, list[tuple[int, int]]] | None = None
        self._aux_phones: dict[tuple[str, ...], dict[tuple[str, ...], list[tuple[int, int]]]] = {}

    def _bounds(self, c: Clip, cuts: list[tuple[float, float]]) -> list[tuple[int, int]]:
        """Padded, non-overlapping, zero-crossing-snapped sample extent of every word."""
        k, pad, n, out = SR / 1000, self.cfg.pad_ms * SR / 1000, len(cuts), []
        for i, (c0, c1) in enumerate(cuts):
            lo = c0 * k - pad if i == 0 else max(c0 * k - pad, (cuts[i - 1][1] + c0) * k / 2)
            hi = c1 * k + pad if i == n - 1 else min(c1 * k + pad, (c1 + cuts[i + 1][0]) * k / 2)
            a = snap(c.wav, int(max(0, lo)))
            b = snap(c.wav, int(min(len(c.wav), hi)))
            out.append((min(a, int(c0 * k)), max(b, min(len(c.wav), int(np.ceil(c1 * k))))))
        return out

    # -- helpers

    def _cut(self, ci: int, wi: int) -> tuple[float, float]:
        c0, c1 = self.clips[ci].word_cuts_ms[wi]
        return c0 * SR / 1000, c1 * SR / 1000

    def _span(self, out: _Out, ci: int, w0: int, w1: int, forms: Sequence[Form] | None = None) -> None:
        """Append words w0..w1 (inclusive) of clip ci as one contiguous speech piece with their labels."""
        c = self.clips[ci]
        a, b = self.bounds[ci][w0][0], self.bounds[ci][w1][1]
        start = out.add(c.wav[a:b])
        for wi in range(w0, w1 + 1):
            c0, c1 = self._cut(ci, wi)
            out.word(forms[wi - w0] if forms else self.labels[ci][wi], start + c0 - a, start + c1 - a, (c.s, c.a, wi))

    def _ctx_mask(self, out: _Out) -> list[tuple[int, int]]:
        return out.splices if self.cfg.mask_context_seams else []

    def _out(self) -> _Out:
        return _Out(int(self.cfg.fade_ms * SR / 1000))

    def _occ(self) -> list[tuple[int, int]]:
        return [(ci, wi) for ci, ctx in enumerate(self.ctx) for wi in range(len(ctx))]

    def word_index(self) -> dict[str, list[tuple[int, int]]]:
        if self._words is None:
            self._words = {}
            for ci, wi in self._occ():
                self._words.setdefault(self.labels[ci][wi][0], []).append((ci, wi))
        return self._words

    def phone_index(self) -> dict[str, list[tuple[int, int]]]:
        """char -> [(clip, position in the clip's `|`-joined label)] over clips with phone cuts."""
        if self._phones is None:
            self._phones = {}
            for ci, c in enumerate(self.clips):
                if c.phone_cuts_ms is None:
                    continue
                text = "|".join(f[0] for f in self.labels[ci])
                if len(c.phone_cuts_ms) != len(text) - text.count("|"):
                    raise ValueError(f"{c.s}:{c.a} phone_cuts_ms does not match its label {text!r}")
                for j, ch in enumerate(text):
                    if ch != "|":
                        self._phones.setdefault(ch, []).append((ci, j))
        return self._phones

    def _sites(self, ci: int, ok: Callable[[str, tuple[str, ...], int], bool],
               max_ms: float = SPAN_MS[1]) -> list[tuple[int, int, int, str]]:
        """(position in the `|`-joined label, word, char in word, char) of every phone of clip ci whose aligned span
        is SPAN_MS[0]..max_ms long and where `ok(chars, aux, k)` holds. Empty without phone cuts."""
        cuts = self.clips[ci].phone_cuts_ms
        if cuts is None:
            return []
        self.phone_index()  # validates the phone cuts against the labels
        out, j, p = [], 0, 0
        for wi, (chars, aux) in enumerate(self.labels[ci]):
            for k, ch in enumerate(chars):
                t0, t1 = cuts[p + k]
                if SPAN_MS[0] <= t1 - t0 <= max_ms and ok(chars, aux, k):
                    out.append((j + k, wi, k, ch))
            j += len(chars) + 1
            p += len(chars)
        return out

    def aux_phone_index(self, keys: tuple[str, ...]) -> dict[tuple[str, ...], list[tuple[int, int]]]:
        """(char, *aux digit per key) -> [(clip, label position)] over phones with a usable span."""
        if keys not in self._aux_phones:
            qs, idx = [AUX.index(k) for k in keys], {}
            for ci in range(len(self.clips)):
                for j, wi, k, ch in self._sites(ci, lambda chars, aux, k: True):
                    aux = self.labels[ci][wi][1]
                    idx.setdefault((ch, *(aux[q][k] for q in qs)), []).append((ci, j))
            self._aux_phones[keys] = idx
        return self._aux_phones[keys]

    def _phone_cut(self, ci: int, j: int) -> tuple[int, int]:
        text = "|".join(f[0] for f in self.labels[ci])
        t0, t1 = self.clips[ci].phone_cuts_ms[j - text[:j].count("|")]
        return int(t0 * SR / 1000), int(t1 * SR / 1000)

    # -- (a) random-order same-reciter word stream

    def onset_ok(self, ci: int, wi: int) -> bool:
        """Word can open an utterance: fresh-onset audio, or its iso onset equals the connected one."""
        c = self.clips[ci]
        fresh, pausal = self.ctx[ci][wi]
        return fresh or word_form(c.s, c.a, wi, True, pausal, self.ref) == self.labels[ci][wi]

    def end_ok(self, ci: int, wi: int) -> bool:
        """Word can close an utterance: pausal audio, or its waqf form equals the connected one."""
        c = self.clips[ci]
        fresh, pausal = self.ctx[ci][wi]
        return pausal or word_form(c.s, c.a, wi, fresh, True, self.ref)[0] == self.labels[ci][wi][0]

    def random_stream(self, rng: np.random.Generator, n_words: int | None = None) -> Example:
        """Words from different ayahs of this reciter in random order, crossfaded with natural pauses."""
        cfg, occ = self.cfg, self._occ()
        n = int(n_words or rng.integers(cfg.stream_words[0], cfg.stream_words[1] + 1))
        if n < 2:
            raise ValueError("a stream needs at least 2 words")
        starts = [o for o in occ if self.onset_ok(*o)]
        ends = [o for o in occ if self.end_ok(*o)]
        if not starts or not ends:
            raise ValueError("pool has no word that can open / close an utterance")
        multi = len(self.clips) > 1
        picks: list[tuple[int, int]] = []
        for pos in range(n):
            cands = starts if pos == 0 else ends if pos == n - 1 else occ
            for _ in range(32):
                o = cands[int(rng.integers(len(cands)))]
                if not (multi and picks and self.clips[o[0]].s == self.clips[picks[-1][0]].s
                        and self.clips[o[0]].a == self.clips[picks[-1][0]].a):
                    break
            picks.append(o)
        out, prev_pausal = self._out(), False
        for pos, (ci, wi) in enumerate(picks):
            c = self.clips[ci]
            fresh = self.ctx[ci][wi][0] or pos == 0
            pausal = self.ctx[ci][wi][1] or pos == n - 1
            form = word_form(c.s, c.a, wi, fresh, pausal, self.ref)
            if pos:
                out.gap(_ms(rng, cfg.pause_ms if prev_pausal or fresh else cfg.micro_pause_ms), self.floors[ci], rng)
            self._span(out, ci, wi, wi, [form])
            prev_pausal = pausal
        return out.finish("random_stream", cfg, self._ctx_mask(out), {"reciter": self.clips[0].reciter})

    # -- (b) minimal pairs with same-seam clean controls

    def minimal_pair(self, ci: int, kind: str, rng: np.random.Generator) -> tuple[Example, Example] | None:
        """(error, control) for clip `ci`; `kind` in consonant / vowel / omission / addition, or a `DURATION_EDITS` /
        `AUX_EDITS` kind (these need `phone_cuts_ms`). None if no candidate.

        Both share every seam decision (cut positions, crossfade, gap lengths); KD is masked over the edit's
        seams +- margin in both, so the student cannot tell an edit from its control by splice artifacts or mask."""
        if kind in ("consonant", "vowel"):
            if self.clips[ci].phone_cuts_ms is not None and self.phone_index():
                return self._phone_sub(ci, kind, rng)
            return self._word_sub(ci, kind, rng)
        if kind in DURATION_EDITS:
            return self._duration(ci, kind, rng)
        if kind == "tafkheem_swap":
            return self._tafkheem_swap(ci, rng)
        if kind in ("ghunna_drop", "qalqalah_drop"):
            return self._aux_drop(ci, kind, rng)
        if kind == "omission":
            return self._omission(ci, rng)
        if kind == "addition":
            return self._addition(ci, rng)
        raise ValueError(f"unknown minimal-pair kind {kind!r}")

    def _pair(self, outs: tuple[_Out, _Out], meta: dict) -> tuple[Example, Example]:
        exs = []
        for out, tag in zip(outs, ("error", "control")):
            sp = out.splices
            exs.append(out.finish(f"minimal_pair_{tag}", self.cfg, [(min(s[0] for s in sp), max(s[1] for s in sp))],
                                  meta | {"role": tag}))
        return exs[0], exs[1]

    def _host_span(self, ci: int, j: int) -> tuple[int, int]:
        """Zero-crossing-snapped sample span of phone j (position in the `|`-joined label) of clip ci."""
        host = self.clips[ci].wav
        a, b = (max(0, min(len(host), snap(host, x))) for x in self._phone_cut(ci, j))
        return a, max(a, b)

    def _replace(self, ci: int, a: int, b: int, h: int, piece: np.ndarray, forms: Sequence[Form]) -> _Out:
        """Clip ci with samples [a, b) replaced by `piece` (which carries h samples of crossfade margin on each
        side), every word re-timed through the edit (exactly `splice.replace`, 2h crossfades)."""
        host, c = self.clips[ci].wav, self.clips[ci]
        out = _Out(2 * h)
        out.add(host[: a + h])
        out.add(piece)
        s3 = out.add(host[b - h :])
        new = len(piece) - 2 * h
        for wi, form in enumerate(forms):
            tm = [x if x <= a else s3 + h + x - b if x >= b else a + (x - a) * new / max(1, b - a) for x in self._cut(ci, wi)]
            out.word(form, tm[0], tm[1], (c.s, c.a, wi))
        return out

    def _reshape(self, ci: int, a: int, b: int, cores: Sequence[np.ndarray], forms: Sequence[Sequence[Form]],
                 meta: dict) -> tuple[Example, Example]:
        """(error, control): clip ci with samples [a, b) replaced by each of the two `cores` (edits of that same span),
        through identical host-side crossfades."""
        host = self.clips[ci].wav
        h = max(0, min(int(self.cfg.fade_ms * SR / 1000) // 2, a, len(host) - b))
        outs = tuple(self._replace(ci, a, b, h, np.concatenate([host[a - h : a], core, host[b : b + h]]), f)
                     for core, f in zip(cores, forms))
        pair = self._pair(outs, meta)
        for ex, core in zip(pair, cores):  # the edited span in output ms
            ex.meta["edit_span_ms"] = (a * 1000 / SR, (a + len(core)) * 1000 / SR)
        return pair

    def _splice(self, ci: int, j: int, donors: Sequence[tuple[int, int]], forms: Sequence[Sequence[Form]],
                meta: dict) -> tuple[Example, Example]:
        """(error, control): phone j of clip ci replaced by each of the two donor phones (clip, label position),
        RMS-matched to the host phone, through crossfades of one shared width."""
        host = self.clips[ci].wav
        a, b = self._host_span(ci, j)
        cuts = []
        for di, dj in donors:
            dw = self.clips[di].wav
            d0, d1 = (max(0, min(len(dw), snap(dw, x))) for x in self._phone_cut(di, dj))
            cuts.append((dw, d0, max(d0, d1)))
        h = max(0, min([int(self.cfg.fade_ms * SR / 1000) // 2, a, len(host) - b] + [min(d0, len(dw) - d1) for dw, d0, d1 in cuts]))
        outs = []
        for (dw, d0, d1), f in zip(cuts, forms):
            src, dst = rms(dw[d0:d1]), rms(host[a:b])
            g = float(np.clip(dst / src, 0.5, 2.0)) if src > 0 and dst > 0 else 1.0
            outs.append(self._replace(ci, a, b, h, dw[d0 - h : d1 + h] * g, f))
        return self._pair(tuple(outs), meta)

    def _duration(self, ci: int, kind: str, rng: np.random.Generator):
        """Shadda / madd duration edit of one phone: WSOLA-rescale it by a `DURATION_EDITS[kind]` factor and relabel
        (shadda_drop: gem 1 -> 0, held ghunna -> nasal; shadda_add: gem 0 -> 1 on a continuant between vowels;
        madd_short: a 4-6 harakat madd -> tabii). The control rescales the same phone by `CONTROL_SCALE`, labels kept."""
        ok = {
            "shadda_drop": lambda chars, aux, k: aux[0][k] == "1",
            "shadda_add": lambda chars, aux, k: (aux[0][k] == "0" and chars[k] in CONTINUANTS and 0 < k < len(chars) - 1
                                                 and chars[k - 1] in VOWELS and chars[k + 1] in VOWELS),
            "madd_short": lambda chars, aux, k: chars[k] in LONG and aux[1][k] in LONG_MADD,
        }[kind]
        cands = self._sites(ci, ok, MADD_MAX_MS if kind == "madd_short" else SPAN_MS[1])
        if not cands:
            return None
        j, wi, k, ch = cands[int(rng.integers(len(cands)))]
        scale, ctl_scale = float(rng.uniform(*DURATION_EDITS[kind])), float(rng.uniform(*CONTROL_SCALE))
        labels = self.labels[ci]
        chars, aux = labels[wi]
        if kind == "madd_short":
            aux = _set(aux, "madd", k, 1)
        else:
            gem = int(kind == "shadda_add")
            aux = _set(aux, "gem", k, gem)
            if ch in "نم":
                aux = _set(aux, "ghunna", k, 2 if gem else 1)
        edited = labels[:wi] + [(chars, aux)] + labels[wi + 1 :]
        host = self.clips[ci].wav
        a, b = self._host_span(ci, j)
        if b - a < SR // 100:  # under 10 ms after snapping: nothing to rescale
            return None
        return self._reshape(ci, a, b, [stretch(host[a:b], sc) for sc in (scale, ctl_scale)], (edited, labels),
                             {"edit": kind, "word": wi, "char": ch, "scale": scale, "control_scale": ctl_scale,
                              "level": "phone"})

    def _tafkheem_swap(self, ci: int, rng: np.random.Generator):
        """Tafkheem flip of one phone (moraqaq <-> mofakham), text kept: splice a same-reciter token of the same
        letter, same gemination and the opposite tafkheem class; the control splices one of the same class.
        Letters with no opposite-class token (always-heavy emphatics) get no edit: a plain-letter splice would be a
        makharij error and an EQ would teach a filter artifact."""
        idx, q = self.aux_phone_index(("tafkheem", "gem")), AUX.index("tafkheem")
        labels, cands = self.labels[ci], []
        for j, wi, k, ch in self._sites(ci, lambda chars, aux, k: aux[q][k] in TAFKHEEM_FLIP):
            t, gem = labels[wi][1][q][k], labels[wi][1][0][k]
            err = idx.get((ch, TAFKHEEM_FLIP[t], gem), [])
            ctl = [d for d in idx.get((ch, t, gem), ()) if d != (ci, j)]
            if err and ctl:
                cands.append((j, wi, k, ch, t, err, ctl))
        if not cands:
            return None
        j, wi, k, ch, t, err, ctl = cands[int(rng.integers(len(cands)))]
        donors = (err[int(rng.integers(len(err)))], ctl[int(rng.integers(len(ctl)))])
        chars, aux = labels[wi]
        edited = labels[:wi] + [(chars, _set(aux, "tafkheem", k, int(TAFKHEEM_FLIP[t])))] + labels[wi + 1 :]
        return self._splice(ci, j, donors, (edited, labels), {"edit": "tafkheem_swap", "word": wi, "char": ch,
                                                              "from": t, "to": TAFKHEEM_FLIP[t], "level": "phone"})

    def _aux_drop(self, ci: int, kind: str, rng: np.random.Generator):
        """ghunna_drop: a held, ungeminated nasal (ikhfaa / iqlab; geminated ones belong to shadda_drop) squeezed
        by `GHUNNA_DROP_SCALE` with its nasal band cut, ghunna 2 -> 0. qalqalah_drop: the post-release tail of a
        qalqalah stop faded to room tone, qalqalah -> 0. The control WSOLA-rescales the same span by
        `CONTROL_SCALE`, labels kept."""
        if kind == "ghunna_drop":
            key, q = "ghunna", AUX.index("ghunna")
            ok = lambda chars, aux, k: aux[q][k] == "2" and aux[0][k] == "0"
        else:
            key, q = "qalqalah", AUX.index("qalqalah")
            ok = lambda chars, aux, k: chars[k] in QALQALAH and aux[q][k] in "12"
        cands = self._sites(ci, ok)
        if not cands:
            return None
        j, wi, k, ch = cands[int(rng.integers(len(cands)))]
        host = self.clips[ci].wav
        a, b = self._host_span(ci, j)
        meta = {"edit": kind, "word": wi, "char": ch, "level": "phone"}
        if kind == "ghunna_drop":
            meta["scale"] = float(rng.uniform(*GHUNNA_DROP_SCALE))
            err = _highpass(stretch(host[a:b], meta["scale"]))
        else:
            a = _release(host, a, b)
            n, ramp = b - a, min(b - a, int(0.015 * SR))
            env = np.zeros(n, np.float32)
            env[:ramp] = 0.5 + 0.5 * np.cos(np.pi * (np.arange(ramp) + 0.5) / ramp)
            err = host[a:b] * env + rng.standard_normal(n).astype(np.float32) * self.floors[ci] * (1 - env)
        if b - a < SR // 100:
            return None
        meta["control_scale"] = float(rng.uniform(*CONTROL_SCALE))
        labels = self.labels[ci]
        chars, aux = labels[wi]
        edited = labels[:wi] + [(chars, _set(aux, key, k, 0))] + labels[wi + 1 :]
        return self._reshape(ci, a, b, [err.astype(np.float32), stretch(host[a:b], meta["control_scale"])],
                             (edited, labels), meta)

    def _phone_sub(self, ci: int, kind: str, rng: np.random.Generator):
        idx, labels = self.phone_index(), self.labels[ci]
        text = "|".join(f[0] for f in labels)
        cands = []
        for j, ch in enumerate(text):
            for to in SWAPS[kind].get(ch, ()):
                if to in idx and (j == 0 or text[j - 1] != to) and (j + 1 == len(text) or text[j + 1] != to):
                    ctl = [d for d in idx[ch] if d != (ci, j)]
                    if ctl:
                        cands.append((j, ch, to, ctl))
        if not cands:
            return None
        j, ch, to, ctl = cands[int(rng.integers(len(cands)))]
        donors = (idx[to][int(rng.integers(len(idx[to])))], ctl[int(rng.integers(len(ctl)))])
        word_of, k = _locate(labels, j)
        form = labels[word_of]
        di, dj = donors[0]
        dw_i, dk = _locate(self.labels[di], dj)
        dform = self.labels[di][dw_i]
        edited = list(labels)
        edited[word_of] = (form[0][:k] + to + form[0][k + 1 :],
                           tuple(x[:k] + dform[1][q][dk] + x[k + 1 :] for q, x in enumerate(form[1])))
        return self._splice(ci, j, donors, (edited, labels),
                            {"edit": kind, "word": word_of, "from": ch, "to": to, "level": "phone"})

    def _word_sub(self, ci: int, kind: str, rng: np.random.Generator):
        idx, cands = self.word_index(), []
        for wi, (chars, _) in enumerate(self.labels[ci]):
            ctl = [d for d in idx.get(chars, ()) if d[0] != ci]
            if not ctl:
                continue
            for j, ch in enumerate(chars):
                for to in SWAPS[kind].get(ch, ()):
                    alt = chars[:j] + to + chars[j + 1 :]
                    err = [d for d in idx.get(alt, ()) if d[0] != ci]
                    if err:
                        cands.append((wi, ch, to, err, ctl))
        if not cands:
            return None
        wi, ch, to, err, ctl = cands[int(rng.integers(len(cands)))]
        donors = (err[int(rng.integers(len(err)))], ctl[int(rng.integers(len(ctl)))])
        n, outs = len(self.labels[ci]), []
        c = self.clips[ci]
        a, b = self.bounds[ci][wi]
        for di, dwi in donors:
            out = self._out()
            if wi:
                self._span(out, ci, 0, wi - 1)
                out.add(c.wav[self.bounds[ci][wi - 1][1] : a], speech=False)  # original gap before the word
            self._span(out, di, dwi, dwi)
            if wi < n - 1:
                out.add(c.wav[b : self.bounds[ci][wi + 1][0]], speech=False)
                self._span(out, ci, wi + 1, n - 1)
            outs.append(out)
        return self._pair(tuple(outs), {"edit": kind, "word": wi, "from": ch, "to": to, "level": "word"})

    def _omission(self, ci: int, rng: np.random.Generator):
        n = len(self.labels[ci])
        if n < 3:
            return None
        wi = int(rng.integers(1, n - 1))
        g, seed, outs = _ms(rng, self.cfg.micro_pause_ms), int(rng.integers(2**31)), []
        for nxt in (wi + 1, wi):  # error skips word wi; control re-seams at the same left cut
            out = self._out()
            self._span(out, ci, 0, wi - 1)
            out.gap(g, self.floors[ci], np.random.default_rng(seed))
            self._span(out, ci, nxt, n - 1)
            outs.append(out)
        return self._pair(tuple(outs), {"edit": "omission", "word": wi})

    def _addition(self, ci: int, rng: np.random.Generator):
        n = len(self.labels[ci])
        others = [o for o in self._occ() if o[0] != ci]
        if n < 3 or not others:
            return None
        wi = int(rng.integers(0, n - 2))
        di, dwi = others[int(rng.integers(len(others)))]
        g1, g2, seed, outs = _ms(rng, self.cfg.micro_pause_ms), _ms(rng, self.cfg.micro_pause_ms), int(rng.integers(2**31)), []
        for err in (True, False):  # error inserts a donor word after wi; control re-seams after wi and wi + 1
            out, gr = self._out(), np.random.default_rng(seed)
            self._span(out, ci, 0, wi)
            out.gap(g1, self.floors[ci], gr)
            if err:
                self._span(out, di, dwi, dwi)
                out.gap(g2, self.floors[ci], gr)
                self._span(out, ci, wi + 1, n - 1)
            else:
                self._span(out, ci, wi + 1, wi + 1)
                out.gap(g2, self.floors[ci], gr)
                self._span(out, ci, wi + 2, n - 1)
            outs.append(out)
        d = self.clips[di]
        return self._pair(tuple(outs), {"edit": "addition", "word": wi + 1, "donor": (d.s, d.a, dwi)})

    # -- non-speech hard negatives

    def non_speech(self, ci: int, rng: np.random.Generator, events: Sequence[np.ndarray] = (),
                   n_events: tuple[int, int] = (1, 2), p_silence: float = 0.25) -> Example:
        """Clip ci with 1-2 non-speech events inserted at its start, end or real pauses (>= `pause_threshold_ms`, so
        every word keeps its true label). An event is a breath / cough / filler from `events` (else `noise_burst`)
        at -20..0 dB re the clip, labelled as its own `~` (foreign) word with speech_state non_speech and KD masked;
        with `p_silence` it is a 0.5-2 s room-tone silence instead (no label, speech_state silence)."""
        cfg, n = self.cfg, len(self.labels[ci])
        slots = [0] + [w for w in range(1, n) if self.ctx[ci][w][0]] + [n]  # insert before word `slot`
        picks = sorted(rng.choice(len(slots), min(len(slots), int(rng.integers(n_events[0], n_events[1] + 1))), replace=False))
        a, b = self.bounds[ci][0][0], self.bounds[ci][-1][1]
        level, floor = rms(self.clips[ci].wav[a:b]), self.floors[ci]
        out, mask, prev, kinds = self._out(), [], 0, []
        for slot in (slots[i] for i in picks):
            if slot > prev:
                self._span(out, ci, prev, slot - 1)
            out.gap(_ms(rng, cfg.micro_pause_ms), floor, rng)
            if rng.random() < p_silence:
                out.gap(_ms(rng, (500.0, 2000.0)), floor, rng)
                kinds.append("silence")
            else:
                ev = events[int(rng.integers(len(events)))] if len(events) else noise_burst(rng)
                ev = np.asarray(ev, np.float32) * (level / max(rms(ev), 1e-9) * 10 ** (rng.uniform(-20, 0) / 20))
                start = out.add(ev, speech=False)
                out.word(FOREIGN, start, start + len(ev), (0, 0, -1))
                mask.append((start, start + len(ev)))
                kinds.append("event" if len(events) else "burst")
            out.gap(_ms(rng, cfg.micro_pause_ms), floor, rng)
            prev = slot
        if prev < n:
            self._span(out, ci, prev, n - 1)
        return out.finish("non_speech", cfg, mask, {"events": kinds})

    # -- (c) multi-ayah concatenation and learner repeats

    def concat(self, ci: int, n_ayahs: int, rng: np.random.Generator) -> Example | None:
        """Clip ci and the next n_ayahs - 1 ayahs of this reciter. Per-ayah audio ends with a stop, so every junction
        is labelled with the legal `waqf` ending and the next ayah's fresh (iso) onset. None if an ayah is missing."""
        c = self.clips[ci]
        chain = [ci]
        ayahs = load_ref(self.ref)
        for _ in range(n_ayahs - 1):
            nxt = (c.s, c.a + len(chain))
            if nxt not in ayahs or nxt not in self.by_key:
                return None
            chain.append(self.by_key[nxt])
        out = self._out()
        for k, cj in enumerate(chain):
            if k:
                out.gap(_ms(rng, self.cfg.ayah_gap_ms), self.floors[cj], rng)
            self._span(out, cj, 0, len(self.labels[cj]) - 1)
        return out.finish("multi_ayah", self.cfg, self._ctx_mask(out), {"ayahs": [(self.clips[j].s, self.clips[j].a) for j in chain]})

    def repeat(self, ci: int, kind: str, rng: np.random.Generator) -> Example | None:
        """Learner self-correction: `word` repeats one word; `restart` stops after word j and restarts from r <= j."""
        n = len(self.labels[ci])
        out = self._out()
        if kind == "word":
            wi = int(rng.integers(n))
            j, r = wi, wi
        elif kind == "restart":
            if n < 2:
                return None
            j = int(rng.integers(1, n))
            r = 0 if rng.random() < 0.5 else int(rng.integers(0, j + 1))
        else:
            raise ValueError(f"unknown repeat kind {kind!r}")
        self._span(out, ci, 0, j)
        out.gap(_ms(rng, self.cfg.pause_ms), self.floors[ci], rng)
        self._span(out, ci, r, n - 1)
        return out.finish(f"repeat_{kind}", self.cfg, self._ctx_mask(out), {"stop": j, "restart": r})


def _highpass(x: np.ndarray, hz: float = 350.0) -> np.ndarray:
    """Cut the low nasal murmur band (same stand-in for denasalization as `v3_pronun_bench_render._highpass`)."""
    from scipy.signal import butter, sosfiltfilt

    if len(x) < 64:
        return x
    return sosfiltfilt(butter(4, hz, "highpass", fs=SR, output="sos"), x).astype(np.float32)


def _release(x: np.ndarray, a: int, b: int) -> int:
    """Sample just after the loudest 5 ms frame of a stop span [a, b): its release burst."""
    f = int(0.005 * SR)
    n = (b - a) // f
    if n < 2:
        return b
    e = np.square(x[a : a + n * f].astype(np.float64)).reshape(n, f).sum(1)
    return a + (int(np.argmax(e)) + 1) * f


def _locate(labels: Sequence[Form], j: int) -> tuple[int, int]:
    """(word index, char index in that word) of position j in the `|`-joined label."""
    for wi, (chars, _) in enumerate(labels):
        if j < len(chars):
            return wi, j
        j -= len(chars) + 1
    raise IndexError(j)


def continuous_example(wav: np.ndarray, keys: Sequence[tuple[int, int]], word_cuts_ms: Sequence[tuple[float, float]],
                       cfg: Config = CFG, ref: str = REF_PATH) -> Example:
    """Label real continuous recitation of consecutive ayahs `keys` (word cuts flattened across ayahs).

    A junction whose gap is below `pause_threshold_ms` is wasl: the ayah-final word takes its `we` form plus
    cross-ayah assimilation into the next ayah's connected onset. Otherwise it is waqf + fresh (iso) onset.
    Mid-ayah pauses are handled the same way. Audio is unchanged; KD is not masked."""
    ayahs = load_ref(ref)
    words = [(s, a, wi) for s, a in keys for wi in range(len(ayahs[(s, a)]["w"]))]
    if len(words) != len(word_cuts_ms):
        raise ValueError(f"{len(words)} words in {keys} but {len(word_cuts_ms)} word cuts")
    cuts = [tuple(map(float, c)) for c in word_cuts_ms]
    t, n = cfg.pause_threshold_ms, len(words)
    forms: list[Form] = []
    for i, (s, a, wi) in enumerate(words):
        fresh = i == 0 or cuts[i][0] - cuts[i - 1][1] >= t
        pausal = i == n - 1 or cuts[i + 1][0] - cuts[i][1] >= t
        form = word_form(s, a, wi, fresh, pausal, ref)
        if wi == 0 and i and not fresh:
            forms[-1], form = _wasl_join(forms[-1], form, ayahs[(s, a)]["w"][0].startswith("ٱ"))
        forms.append(form)
    out = _Out(0)
    out.add(np.asarray(wav, np.float32).reshape(-1))
    for f, (c0, c1), src in zip(forms, cuts, words):
        out.word(f, c0 * SR / 1000, c1 * SR / 1000, src)
    return out.finish("continuous", cfg, [], {"keys": [tuple(k) for k in keys]})
