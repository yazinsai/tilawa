"""E3+++ audio renderer for `pronun-bench-v3`: `synthetic-plan.json` rows -> paired error + control WAVs.

    report = render_split(plan_rows, donors, "dev", suite_dir, blocklist, verify=teacher_greedy)

A donor is one phone-aligned excerpt of lab recitation (`Donor`): a pause-bounded run of consecutive words, labelled
with the forms actually recited (`run_forms`: iso onset after a pause, wasl inside, waqf before a pause) and aligned
as a whole. Each planned pair is rendered on a host word of one donor, inside a window of up to `WINDOW_WORDS` words
around it (the whole run when it is that short), so the clip keeps natural context and its `canonical` / `asSaid` are
the window's `|`-joined forms. Every splice donor comes from the same speaker and channel. The error and its control
replace the same phone span of the same host audio through the same crossfades, so seams and WSOLA artifacts cannot
tell them apart:

| category | error | control |
|---|---|---|
| makharij `x>y` | splice another `y` | splice another `x` |
| harakat `swap:x>y` / `drop:x` | splice another `y` / excise the vowel | splice another `x` |
| shadda, madd, ghunna `shortened` | WSOLA squeeze or stretch (`SCALES`) | WSOLA 0.92-1.08x |
| ghunna `missing` | splice a `ghunna=0` same letter, else squeeze + nasal-band cut | splice a same-ghunna letter, else WSOLA |
| tafkheem | splice a lighter (or plain counterpart) / heavier same letter | splice a same-tafkheem letter |
| qalqalah | fade out the post-release tail to room tone | WSOLA 0.92-1.08x of the same tail |

Host and donor phones must pass `phone_ok` (an aligned phone that swallowed a pause is never edited or spliced), and a
splice donor must stand `MIN_DONOR_SNR` above its recording's room tone. With a `verify` hook (the alignment teacher's
greedy decode), a pair is kept only when the teacher hears its control clip as `canonical` (`control_check`: PER at
most `MAX_CONTROL_PER` and no edit on the host word); otherwise the next host recording is tried. A pair with no
usable host is skipped and reported, never borrowed across speakers.
Spec: docs/benchmarks/pronun-bench-v3.md. Builder of the plan: modal/v3_pronun_bench_prep.py.
"""

from __future__ import annotations

import hashlib
import json
import wave
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from splice import join, rms, snap
from v2_e3pp import AUX, _floor, _wasl_join, load_ref, stretch, word_form
from v3_pronun_bench import MANIFEST_SCHEMA, parse_case, phones, validate

SR = 16_000
FADE = int(0.008 * SR)  # raised-cosine crossfade at both seams of every edit (error and control alike)
PAD = int(0.2 * SR)  # audio kept around the window, never more than half the gap to a neighbouring word
WINDOW_WORDS = 5  # words per rendered clip: the host word and up to two on each side, inside one donor run
EDGE = int(0.01 * SR)  # fade-in / fade-out at the clip edges
CONTROL_SCALE = (0.92, 1.08)
# Aligned phone duration bounds (ms). A phone outside them absorbed a pause or a neighbour, so it is never edited or
# spliced. Geminated and held-ghunna consonants run about twice a plain one.
MIN_PHONE_MS, MAX_PHONE_MS, MAX_HELD_MS, MAX_MADD_MS = 25.0, 350.0, 600.0, 1200.0
MIN_DONOR_MS, MIN_DONOR_SNR = 40.0, 2.0  # a splice donor phone is at least 40 ms and 6 dB over its room tone
MAX_CONTROL_PER = 0.08  # verified control clips: teacher greedy PER against the window canonical
SCALES = {  # (category, subtype head) -> WSOLA scale range of the edited phone
    ("shadda", "dropped"): (0.45, 0.58),
    ("shadda", "added"): (1.65, 2.0),
    ("madd", "shortened"): (0.35, 0.50),
    ("madd", "overheld"): (1.65, 2.1),
    ("ghunna", "shortened"): (0.40, 0.55),
    ("ghunna", "missing"): (0.40, 0.55),  # only the no-donor fallback (squeeze + nasal-band cut)
}
COUNTERPART = dict(zip("صضطظق", "سدتذك"))  # emphatic -> plain letter at the same place
LAB_SOURCE = {"dev": "lab-practice", "eval": "lab-exam"}
LAB_SPLIT = {"dev": "practice", "eval": "exam"}
SYN_DIR = "audio/syn"

Aux = dict[str, str]  # one aux digit per key (gem, madd, tafkheem, ghunna, qalqalah) at one char
Pick = Callable[[str, Aux], bool]
Verifier = Callable[[np.ndarray], str]  # 16 kHz clip -> greedy ref-v3 compact decode (word boundaries optional)


@dataclass(frozen=True)
class Word:
    key: tuple[int, int, int]  # (surah, ayah, word), 1-based as in the plan's `site`
    chars: str  # ref-v3 compact chars of the form recited here (`run_forms`)
    aux: dict[str, str]  # aux key -> digit string, one per char
    phone_cuts_ms: tuple[tuple[float, float], ...]  # one (start, end) per char, in the donor wav


@dataclass(frozen=True)
class Donor:
    """One phone-aligned excerpt: consecutive words of one recording. Splices only mix donors with the same speaker
    and channel."""
    clip_id: str  # namespaced upstream recording, e.g. "lab:<session>.studio"
    speaker: str  # "lab:<readId>"
    source: str  # lab-practice | lab-exam
    channel: str  # recording device; a studio phone must not be spliced into a phone-mic clip
    wav: np.ndarray  # float32 16 kHz mono
    words: tuple[Word, ...]


class NoDonor(Exception):
    """This host cannot render the pair (no same-speaker donor, span too short). Try another host or skip."""


class FirewallError(ValueError):
    """A donor would cross a split or speaker boundary, or a frozen manifest would be overwritten."""


@dataclass(frozen=True)
class Recipe:
    err: str  # splice | excise | wsola | qalqalah | attenuate
    ctl: str  # splice | wsola
    err_pick: Pick | None = None  # donor phones an error splice may use
    ctl_pick: Pick | None = None  # donor phones a control splice may use
    scale: tuple[float, float] | None = None  # error WSOLA range
    fallback: Recipe | None = None  # used when the error splice has no donor


def recipe(category: str, subtype: str, ch: str, aux: Aux) -> Recipe:
    """How to render one planned site whose host phone is `ch` with aux labels `aux`."""
    def letter(pred: Callable[[Aux], bool]) -> Pick:
        return lambda c, a: c == ch and pred(a)

    if category in ("makharij", "harakat"):
        op, _, xy = subtype.rpartition(":")
        x, _, y = xy.partition(">")
        if x != ch:
            raise ValueError(f"{category} {subtype}: host phone is {ch!r}")
        ctl = letter(lambda a: True)
        if op == "drop":
            return Recipe("excise", "splice", ctl_pick=ctl)
        return Recipe("splice", "splice", lambda c, a: c == y, ctl)
    if category == "tafkheem":
        t = aux["tafkheem"]
        same = letter(lambda a: a["tafkheem"] == t)
        if subtype == "lightened":
            return Recipe("splice", "splice", lambda c, a: c == ch and a["tafkheem"] < t or c == COUNTERPART.get(ch), same)
        if subtype == "heavied":
            return Recipe("splice", "splice", letter(lambda a: a["tafkheem"] == "2"), same)
    if category == "qalqalah" and subtype in ("missing:sughra", "missing:kubra"):
        return Recipe("qalqalah", "wsola")
    if category == "ghunna" and subtype == "missing":
        return Recipe("splice", "splice", letter(lambda a: a["ghunna"] == "0"),
                      letter(lambda a: a["ghunna"] == aux["ghunna"]),
                      fallback=Recipe("attenuate", "wsola", scale=SCALES[("ghunna", "missing")]))
    if (scale := SCALES.get((category, subtype.split(":")[0]))) is None:
        raise ValueError(f"no recipe for {category} {subtype}")
    return Recipe("wsola", "wsola", scale=scale)


def donor_picks(row: dict[str, Any], ch: str, aux: Aux) -> list[Pick]:
    """The donor phone filters a planned pair needs, so an aligner can fetch enough same-speaker donor words."""
    r = recipe(row["category"], row["subtype"], ch, aux)
    return [p for p in (r.err_pick, r.ctl_pick) if p is not None]


def run_forms(keys: Sequence[tuple[int, int, int]]) -> list[tuple[str, Aux]]:
    """ref-v3 forms of one pause-bounded run of consecutive words as recited: iso onset on the first word, waqf ending
    on the last, wasl inside (cross-ayah assimilation at an ayah junction), as `v2_e3pp.continuous_example` labels
    real recitation. Raises ValueError on a run the ref cannot spell (a repeated token)."""
    ayahs = load_ref()
    forms: list[tuple[str, tuple[str, ...]]] = []
    for i, (s, a, w) in enumerate(keys):
        f = word_form(s, a, w - 1, i == 0, i == len(keys) - 1)
        if i and w == 1:
            forms[-1], f = _wasl_join(forms[-1], f, ayahs[(s, a)]["w"][0].startswith("ٱ"))
        forms.append(f)
    return [(c, dict(zip(AUX, x))) for c, x in forms]


# ---------------------------------------------------------------------------------------------------------------------
# Firewall
# ---------------------------------------------------------------------------------------------------------------------

def check_pool(split: str, donors: list[Donor], bl: dict[str, Any]) -> None:
    """Dev donors must be lab-practice reciters and eval donors lab-exam reciters (bench-v2 blocklist roles)."""
    role = {f"lab:{r['readId']}": r["split"] for r in bl["namedReciters"]["labV1"]}
    for d in donors:
        if d.source != LAB_SOURCE[split] or role.get(d.speaker) != LAB_SPLIT[split]:
            raise FirewallError(f"{split} donor {d.clip_id} is {d.speaker} from {d.source} "
                                f"({role.get(d.speaker, 'not a lab reciter')}); {split} only takes "
                                f"{LAB_SOURCE[split]} reciters")


def guard_eval(split: str, suite: Path, allow_write_eval: bool) -> None:
    """The eval split is frozen: write it only when asked to, and only once."""
    if split != "eval":
        return
    if not allow_write_eval:
        raise FirewallError(f"{suite}: pronun-bench-v3-eval is frozen; pass --allow-write-eval to render it once")
    doc = json.loads((suite / "manifest.json").read_text(encoding="utf-8"))
    if any(c.get("origin") == "synthetic" for c in doc["cases"]) or (suite / "manifest-with-synthetic.json").exists():
        raise FirewallError(f"{suite}: eval already has rendered synthetic cases; refusing to overwrite a frozen split")


# ---------------------------------------------------------------------------------------------------------------------
# Audio edits
# ---------------------------------------------------------------------------------------------------------------------

def _span(d: Donor, wi: int, p: int) -> tuple[int, int]:
    """Zero-crossing-snapped sample span of phone p of word wi."""
    t0, t1 = d.words[wi].phone_cuts_ms[p]
    a, b = (max(0, min(len(d.wav), snap(d.wav, int(t * SR / 1000)))) for t in (t0, t1))
    return a, max(a, b)


def _at(ms: float) -> int:
    return int(round(ms * SR / 1000))


def _ms(n: int) -> float:
    return round(n * 1000 / SR, 1)


def phone_ok(w: Word, p: int) -> bool:
    """The aligned phone p of w has a plausible duration, so its span holds that phone and not a swallowed pause."""
    t0, t1 = w.phone_cuts_ms[p]
    held = w.aux["gem"][p] == "1" or w.aux["ghunna"][p] == "2"
    cap = MAX_MADD_MS if w.chars[p] in "AIU" or w.aux["madd"][p] != "0" else MAX_HELD_MS if held else MAX_PHONE_MS
    return MIN_PHONE_MS <= t1 - t0 <= cap


def window(d: Donor, wi: int) -> tuple[int, int]:
    """Word range [lo, hi) of the clip rendered around host word wi: the whole donor run when it has at most
    WINDOW_WORDS words, else WINDOW_WORDS words with wi as central as the run allows."""
    n = len(d.words)
    if n <= WINDOW_WORDS:
        return 0, n
    lo = min(max(0, wi - WINDOW_WORDS // 2), n - WINDOW_WORDS)
    return lo, lo + WINDOW_WORDS


def clip_bounds(d: Donor, lo: int, hi: int) -> tuple[int, int]:
    """Sample span of words [lo, hi) plus up to PAD on each side, never more than half the gap to a donor word left
    out of the window (the donor excerpt itself already stops halfway to its neighbouring words)."""
    w0, w1 = _at(d.words[lo].phone_cuts_ms[0][0]), _at(d.words[hi - 1].phone_cuts_ms[-1][1])
    left = w0 if lo == 0 else (w0 - _at(d.words[lo - 1].phone_cuts_ms[-1][1])) // 2
    right = len(d.wav) - w1 if hi == len(d.words) else (_at(d.words[hi].phone_cuts_ms[0][0]) - w1) // 2
    return max(0, w0 - min(PAD, max(0, left))), min(len(d.wav), w1 + min(PAD, max(0, right)))


def control_check(canonical: str, heard: str, host: tuple[int, int]) -> tuple[float, int]:
    """(PER of `heard` against `canonical`, edits on canonical phones [host[0], host[1])), word boundaries stripped.
    Edits come from one Levenshtein alignment; an insertion counts against the phone it precedes."""
    r, h = phones(canonical), phones(heard)
    n, m = len(r), len(h)
    dp = [[i + j if not i or not j else 0 for j in range(m + 1)] for i in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + (r[i - 1] != h[j - 1]))
    on = [0] * (n + 1)
    i, j = n, m
    while i or j:
        if i and j and dp[i][j] == dp[i - 1][j - 1] + (r[i - 1] != h[j - 1]):
            on[i - 1] += r[i - 1] != h[j - 1]
            i, j = i - 1, j - 1
        elif i and dp[i][j] == dp[i - 1][j] + 1:
            on[i - 1] += 1
            i -= 1
        else:
            on[min(i, n - 1) if n else 0] += 1
            j -= 1
    return dp[n][m] / max(1, n), sum(on[host[0]: host[1]])


def replace(host: np.ndarray, a: int, b: int, core: np.ndarray, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """host with [a, b) replaced by `core`. `left` / `right` are the h samples of context that precede / follow the
    core in its own source; each seam is a 2h raised-cosine crossfade at a and b. An empty core excises [a, b)."""
    h = len(left)
    if not len(core):
        return join(host[: a + h], host[b - h:], 2 * h)
    piece = np.concatenate([left, core, right]).astype(np.float32)
    return join(join(host[: a + h], piece, 2 * h), host[b - h:], 2 * h)


def _highpass(x: np.ndarray, hz: float = 350.0) -> np.ndarray:
    """Cut the low nasal murmur band. ponytail: a fixed 350 Hz high-pass stands in for real denasalization."""
    from scipy.signal import butter, sosfiltfilt

    if len(x) < 64:
        return x
    return sosfiltfilt(butter(4, hz, "highpass", fs=SR, output="sos"), x).astype(np.float32)


def _release(x: np.ndarray, a: int, b: int) -> int:
    """Sample just after the loudest 5 ms frame of a stop span: its release burst."""
    f = int(0.005 * SR)
    n = (b - a) // f
    if n < 2:
        return b
    e = np.square(x[a: a + n * f].astype(np.float64)).reshape(n, f).sum(1)
    return a + (int(np.argmax(e)) + 1) * f


def _occurrences(pool: list[Donor], pick: Pick, exclude: tuple[int, int, int]) -> list[tuple[int, int, int]]:
    """Donor phones `pick` accepts with a sane aligned duration (at least MIN_DONOR_MS) and level."""
    out, floors = [], {}
    for di, d in enumerate(pool):
        for wi, w in enumerate(d.words):
            for p, c in enumerate(w.chars):
                t0, t1 = w.phone_cuts_ms[p]
                if ((di, wi, p) == exclude or not pick(c, {k: v[p] for k, v in w.aux.items()}) or not phone_ok(w, p)
                        or t1 - t0 < MIN_DONOR_MS):
                    continue
                if di not in floors:
                    floors[di] = _floor(d.wav)
                if rms(d.wav[slice(*_span(d, wi, p))]) >= MIN_DONOR_SNR * floors[di]:
                    out.append((di, wi, p))
    return out


def render_pair(row: dict[str, Any], pool: list[Donor], host: tuple[int, int], rng: np.random.Generator
                ) -> tuple[dict[str, Any], dict[str, Any]]:
    """The error and the control case of plan `row` on word `host` = (donor, word) of a same-speaker, same-channel
    `pool`, each {"wav", "canonical", "asSaid", "renderMeta"} for the window around the host word. Raises NoDonor when
    this host cannot render it."""
    if len({(d.speaker, d.channel) for d in pool}) != 1:
        raise FirewallError("a donor pool must hold exactly one speaker and channel")
    di, wi = host
    d, w, p = pool[di], pool[di].words[wi], row["site"]["pos"]
    if w.chars != row["canonical"]:
        raise ValueError(f"{row['id']}: host word {w.chars!r} is not the planned {row['canonical']!r}")
    if not phone_ok(w, p):
        t0, t1 = w.phone_cuts_ms[p]
        raise NoDonor(f"host phone {w.chars[p]!r} aligned to {t1 - t0:.0f} ms, outside the sane phone range")
    ch, aux = w.chars[p], {k: v[p] for k, v in w.aux.items()}
    r = recipe(row["category"], row["subtype"], ch, aux)
    pick = lambda f: _occurrences(pool, f, (di, wi, p)) if f else []
    err_c = pick(r.err_pick)
    if r.err == "splice" and not err_c and r.fallback:
        r = r.fallback
    ctl_c = pick(r.ctl_pick)
    if r.err == "splice" and not err_c or r.ctl == "splice" and not ctl_c:
        raise NoDonor(f"no same-speaker {'error' if r.err == 'splice' and not err_c else 'control'} donor phone")

    x = d.wav
    a, b = _span(d, wi, p)
    if r.err == "qalqalah":
        a = _release(x, a, b)
    if b - a < SR // 100:
        raise NoDonor(f"edited span {b - a} samples is under 10 ms")
    h0 = min(FADE // 2, a, len(x) - b)
    lo, hi = window(d, wi)
    s0, s1 = clip_bounds(d, lo, hi)
    w0, w1 = _at(w.phone_cuts_ms[0][0]), _at(w.phone_cuts_ms[-1][1])
    canonical = "|".join(v.chars for v in d.words[lo:hi])
    said = "|".join(row["asSaid"] if k == wi else v.chars for k, v in enumerate(d.words[lo:hi], lo))
    shared = {"hostWord": list(w.key), "hostPhone": ch, "hostSpanMs": [_ms(a), _ms(b)],
              "windowWords": [list(v.key) for v in d.words[lo:hi]], "targetWordIndex": wi - lo}

    def core(method: str, cands: list[tuple[int, int, int]], scale: tuple[float, float] | None):
        meta: dict[str, Any] = {"method": method, "donorClipId": d.clip_id, "scale": None, "spliceDonor": None}
        h = h0
        if method == "splice":
            ddi, dwi, dp = cands[int(rng.integers(len(cands)))]
            src = pool[ddi]
            d0, d1 = _span(src, dwi, dp)
            if d1 - d0 < SR // 100:
                raise NoDonor("donor phone under 10 ms")
            h = min(h, d0, len(src.wav) - d1)
            seg = src.wav[d0:d1]
            g = float(np.clip(rms(x[a:b]) / rms(seg), 0.5, 2.0)) if rms(seg) > 0 and rms(x[a:b]) > 0 else 1.0
            meta["spliceDonor"] = {"clipId": src.clip_id, "speaker": src.speaker, "word": list(src.words[dwi].key),
                                   "pos": dp, "phone": src.words[dwi].chars[dp], "gain": round(g, 3)}
            return seg * g, src.wav[d0 - h: d0] * g, src.wav[d1: d1 + h] * g, h, meta
        ctx = x[a - h: a], x[b: b + h]
        if method == "excise":
            return np.zeros(0, np.float32), *ctx, h, meta
        if method == "qalqalah":
            n, ramp = b - a, min(b - a, int(0.015 * SR))
            env = np.zeros(n, np.float32)
            env[:ramp] = 0.5 + 0.5 * np.cos(np.pi * (np.arange(ramp) + 0.5) / ramp)
            tone = rng.standard_normal(n).astype(np.float32) * _floor(x)
            return x[a:b] * env + tone * (1 - env), *ctx, h, meta
        s = float(rng.uniform(*scale))
        meta["scale"] = round(s, 4)
        y = stretch(x[a:b], s)
        return (_highpass(y) if method == "attenuate" else y), *ctx, h, meta

    outs = []
    for method, cands, scale, as_said in ((r.err, err_c, r.scale, said), (r.ctl, ctl_c, CONTROL_SCALE, canonical)):
        c, left, right, h, meta = core(method, cands, scale)
        y = replace(x, a, b, c, left, right)
        delta = len(y) - len(x)  # every sample from b on moved by delta
        clip = np.array(y[s0: s1 + delta], np.float32)
        e = min(EDGE, len(clip) // 2)
        ramp = (0.5 - 0.5 * np.cos(np.pi * (np.arange(e) + 0.5) / max(1, e))).astype(np.float32)
        clip[:e] *= ramp
        clip[len(clip) - e:] *= ramp[::-1]
        meta |= {**shared, "seamH": h, "editSpanMs": [_ms(a - s0), _ms(a - s0 + len(c))],
                 "hostWordSpanMs": [_ms(w0 - s0), _ms(w1 + delta - s0)]}
        outs.append({"wav": clip, "canonical": canonical, "asSaid": as_said, "renderMeta": meta})
    return outs[0], outs[1]


# ---------------------------------------------------------------------------------------------------------------------
# Split rendering
# ---------------------------------------------------------------------------------------------------------------------

def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def write_wav(path: Path, x: np.ndarray) -> tuple[str, float]:
    """16 kHz mono PCM16; returns (sha256, duration seconds)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(np.nan_to_num(x), -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SR)
        f.writeframes(pcm.tobytes())
    return hashlib.sha256(path.read_bytes()).hexdigest(), round(len(pcm) / SR, 4)


def render_plan(plan: list[dict[str, Any]], donors: list[Donor], split: str, suite: Path, bl: dict[str, Any],
                verify: Verifier | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Render every planned pair of `split` into `suite/audio/syn/`, trying host recordings in stable hash order until
    one renders and, with `verify`, until the teacher hears its control clip cleanly. Returns (case rows, skipped
    pairs, hosts rejected by the control check)."""
    check_pool(split, donors, bl)
    pools: dict[tuple[str, str], list[Donor]] = {}
    for d in donors:
        pools.setdefault((d.speaker, d.channel), []).append(d)
    hosts: dict[tuple[int, int, int], list[tuple[tuple[str, str], int, int]]] = {}
    for key, pool in pools.items():
        for di, d in enumerate(pool):
            for wi, w in enumerate(d.words):
                hosts.setdefault(w.key, []).append((key, di, wi))
    pairs: dict[str, dict[str, dict[str, Any]]] = {}
    for row in plan:
        if row["split"] != split or row["origin"] != "synthetic":
            raise FirewallError(f"{row['id']}: not a {split} synthetic plan row")
        pairs.setdefault(row["pairId"], {})[row["kind"]] = row
    cases, skipped, rejected = [], [], 0
    for pid, pair in sorted(pairs.items()):
        err, ctl = pair["error"], pair["control"]
        s = err["site"]
        cands = sorted(hosts.get((s["surah"], s["ayah"], s["word"]), []),
                       key=lambda h: sha(f"{pid}:{pools[h[0]][h[1]].clip_id}:{h[1]}:{h[2]}"))
        reasons = []
        for key, di, wi in cands:
            pool = pools[key]
            if pool[di].words[wi].chars != err["canonical"]:
                reasons.append(f"{pool[di].clip_id}: recited form {pool[di].words[wi].chars!r} differs")
                continue
            rng = np.random.default_rng(int(sha(f"{pid}:{pool[di].clip_id}:{di}:{wi}")[:16], 16))
            try:
                rendered = render_pair(err, pool, (di, wi), rng)
            except NoDonor as e:
                reasons.append(f"{pool[di].clip_id}: {e}")
                continue
            per = None
            if verify is not None:
                c = rendered[1]
                t = c["renderMeta"]["targetWordIndex"]
                words = c["canonical"].split("|")
                h0 = sum(map(len, words[:t]))
                per, host_edits = control_check(c["canonical"], verify(c["wav"]), (h0, h0 + len(words[t])))
                if per > MAX_CONTROL_PER or host_edits:
                    rejected += 1
                    reasons.append(f"{pool[di].clip_id}: control PER {per:.3f}, {host_edits} edits on the host word")
                    continue
                per = round(per, 4)
            for row, r in zip((err, ctl), rendered):
                digest, dur = write_wav(suite / SYN_DIR / f"{row['id']}.wav", r["wav"])
                cases.append({**row, "speaker": pool[di].speaker, "clipId": pool[di].clip_id,
                              "audio": f"{SYN_DIR}/{row['id']}.wav", "sha256": digest, "durationS": dur,
                              "canonical": r["canonical"], "asSaid": r["asSaid"],
                              "renderMeta": {**r["renderMeta"], "controlPer": per}})
            break
        else:
            skipped.append({"pairId": pid, "category": err["category"], "subtype": err["subtype"],
                            "reasons": reasons or ["no host recording of the site word"]})
    return cases, skipped, rejected


def render_split(plan: list[dict[str, Any]], donors: list[Donor], split: str, suite: Path, bl: dict[str, Any],
                 allow_write_eval: bool = False, verify: Verifier | None = None) -> dict[str, Any]:
    """Guard, render, merge into the suite manifest, validate, write. Dev reruns replace earlier synthetic cases."""
    guard_eval(split, suite, allow_write_eval)
    doc = json.loads((suite / "manifest.json").read_text(encoding="utf-8"))
    if doc.get("schema") != MANIFEST_SCHEMA:
        raise ValueError(f"{suite}/manifest.json: schema {doc.get('schema')!r}")
    cases, skipped, rejected = render_plan(plan, donors, split, suite, bl, verify)
    merged = [c for c in doc["cases"] if c.get("origin") != "synthetic"] + cases
    if errs := validate([parse_case(c) for c in merged], bl):
        raise ValueError(f"{split}: {len(errs)} violations, e.g. {errs[:10]}")
    counts: dict[str, dict[str, int]] = {}
    for c in cases:
        counts.setdefault(c["category"], {}).setdefault(c["renderMeta"]["method"], 0)
        counts[c["category"]][c["renderMeta"]["method"]] += 1
    summary: dict[str, dict[str, int]] = {}
    for c in merged:
        k = summary.setdefault(f"{c['split']}/{c['category']}", {})
        k[f"{c['origin']}.{c['kind']}"] = k.get(f"{c['origin']}.{c['kind']}", 0) + 1
    pers = sorted(c["renderMeta"]["controlPer"] for c in cases if c["kind"] == "control" and verify is not None)
    report = {"split": split, "plannedPairs": len({r["pairId"] for r in plan}), "renderedPairs": len(cases) // 2,
              "skippedPairs": len(skipped), "methods": counts, "controlVerified": verify is not None,
              "rejectedControlPer": rejected, "controlPerMedian": float(np.median(pers)) if pers else None,
              "controlPerMax": pers[-1] if pers else None, "skipped": skipped}
    out = {**doc, "summary": dict(sorted(summary.items())), "synthetic": report, "cases": merged}
    text = json.dumps(out, ensure_ascii=False, indent=1) + "\n"
    (suite / "manifest-with-synthetic.json").write_text(text, encoding="utf-8")
    (suite / "manifest.json").write_text(text, encoding="utf-8")
    return report
