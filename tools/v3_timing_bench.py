"""`timing-bench-v3`: the word-timing gate for Tilawa v1, v2 and every v3 candidate (PLAN-v3.md §4.B, §6 Phase 2, §7).

    python3 tools/v3_timing_bench.py score --manifest manifest.json --predictions sdk-words.json [--baseline v1.json]
    python3 tools/v3_timing_bench.py compare v1=runs/v1.json v2-lite=runs/v2-lite.json [--baseline v1]

Builder and model runner: modal/v3_timing_bench.py. This module is the pure engine: QDC segment parsing, the wholesale
shift detector, reference tokens for ref-v3 (38 tokens) and legacy ref-v2 (43 tokens, v1), CTC Viterbi word timing,
metrics, the ship gate, and the lab phone adapter. numpy only at import; alignment imports tools/v2_teacher_model.py.

Studio slice: Quran.com QDC word segments for the Hafs murattal reciters in QDC_RECITERS x SURAHS. Each file is aligned
against the words in the order the reciter said them (QDC lists a repeated phrase again). QDC chapter audio starts at
verse 1 (no basmala before surahs other than 1). Scoring drops word 0 of every file (QDC times it from 0 ms) and every
word QDC does not time. A whole file is excluded when its timings fail FILE_RULES.

Phone slice: clean lab-v1.5 sessions (every said word is a scored reference word) on the phone channel, timed by
`said[].startS/endS`. lab-practice (dev) by default; lab-exam (eval) only on request.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from typing import Any, Iterable, NamedTuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "tilawa.v3.timing-bench/1"
REPORT_SCHEMA = "tilawa.v3.timing-report/1"
PREDICTIONS_SCHEMA = "tilawa.v3.timing-predictions/1"
POSTERIORS_SCHEMA = "tilawa.v3.timing-posteriors/1"
SUITE = "timing-bench-v3"

SURAHS = (1, 55, 67, 78, 93, 112)  # Al-Fatiha, Ar-Rahman, Al-Mulk, An-Naba, Ad-Duha, Al-Ikhlas
# Every Hafs murattal recitation on Quran.com QDC with word segments for all six surahs (checked 2026-12-03), one per
# reciter: 173 is a second al-Afasy recitation, and its segments include zero-length words. FILE_RULES decide which
# survive. A local probe of surahs 1, 93 and 112 found AbdulBaset's QDC times 450-1010 ms early on every file, which
# leaves 9 reciters, the count in Qira'ah's run (their exact list is not published). The build warns when the
# survivors are not TARGET_RECITERS.
QDC_RECITERS: dict[int, str] = {
    7: "Mishari Rashid al-Afasy",
    2: "AbdulBaset AbdulSamad",
    3: "Abdur-Rahman as-Sudais",
    4: "Abu Bakr al-Shatri",
    5: "Hani ar-Rifai",
    6: "Mahmoud Khalil Al-Husary",
    9: "Mohamed Siddiq al-Minshawi",
    10: "Sa'ud ash-Shuraim",
    161: "Khalifah Al-Tunaiji",
    97: "Yasser Ad-Dussary",
}
TARGET_RECITERS = 9
QDC_API = "https://api.qurancdn.com/api/qdc/audio/reciters/{rid}/audio_files?chapter={surah}&segments=true"

# Deterministic file exclusion rules, checked in this order; the first that fires is the recorded reason.
WHOLESALE_SHIFT_MS = 500.0  # |median offset| of the audio's speech onsets from QDC's verse starts
ONSET_SILENCE_MS = 150  # an onset is speech after at least this much silence
MAX_ONSET_MATCH_MS = 3000.0
MIN_ONSET_MATCHES = 3
OUTSIDE_AUDIO_FRAC = 0.30  # timed words starting before 0 or ending past the audio (+ OUTSIDE_SLACK_MS)
OUTSIDE_SLACK_MS = 100.0
NON_MONOTONIC_FRAC = 0.01  # consecutive timed words whose start goes backwards
FILE_RULES = {
    "no_timed_words": "no timed word after word 0",
    "missing_verses": "the file's verses do not cover the surah",
    "outside_audio": f"> {OUTSIDE_AUDIO_FRAC:.0%} of timed words start before 0 ms or end after the audio",
    "non_monotonic": f"> {NON_MONOTONIC_FRAC:.0%} of consecutive timed word starts go backwards",
    "wholesale_shift": f"audio speech onsets sit a median > {WHOLESALE_SHIFT_MS:.0f} ms from QDC verse starts",
    "reciter_shift": f"the reciter's median file offset is > {WHOLESALE_SHIFT_MS:.0f} ms, so every file of theirs goes",
}

VAD_HOP_MS = 10
FRAME_MS = {"log_probs": 40.0, "timing_log_probs": 20.0}  # head -> frame duration; reported separately
PRIMARY_HEAD = "log_probs"
LEGACY_BOUNDARY_BONUS = 1e-3  # nats per frame: legacy `|` beats blank only where nothing else tells them apart

# Ship gate (PLAN-v3.md §7): v1 on Qira'ah's studio QDC run, replaced by a measured v1 on the same files when given.
GATE_V1_STUDIO: dict[str, tuple[str, float]] = {
    "median_start_err_ms": ("<=", 100.0),
    "median_start_err_debiased_ms": ("<=", 53.0),
    "median_offset_ms": ("abs<=", 83.0),
    "pct_within_100ms": (">=", 0.52),
    "pct_within_250ms": (">=", 0.83),
    "median_end_err_ms": ("<=", 89.0),
}

LAB_SCORED_ROLES = frozenset({"ref", "repeat", "restart"})
LAB_SPLITS = {"lab-practice": "practice", "lab-exam": "exam"}


class Word(NamedTuple):
    """One recited word: ayah position (word is 1-based) and its reference time, None where untimed."""
    s: int
    a: int
    w: int
    start_ms: float | None
    end_ms: float | None

    @property
    def timed(self) -> bool:
        return self.start_ms is not None and self.end_ms is not None and self.end_ms > self.start_ms


def words_from_json(rows: Iterable[list]) -> list[Word]:
    return [Word(int(r[0]), int(r[1]), int(r[2]), r[3], r[4]) for r in rows]


def words_to_json(words: Iterable[Word]) -> list[list]:
    return [[w.s, w.a, w.w, w.start_ms, w.end_ms] for w in words]


# ---------------------------------------------------------------------------------------------------------------------
# Reference text (ref-v3 for 38-token models, ref-v2 for legacy 43-token v1 models)
# ---------------------------------------------------------------------------------------------------------------------

class RefText:
    """Word phoneme ids from `packages/core/assets/ref-v3.json` or `ref-v2.json`."""

    def __init__(self, doc: dict[str, Any]):
        if doc.get("version") == "ref-v3":
            self.vocab = "ref_v3"
            self.ids = {e["char"]: int(e["id"]) for e in doc["inventory"]["vocab"] if e["char"]}
            self.boundary: int | None = self.ids["|"]
        elif doc.get("version") == "ref-v2":
            self.vocab = "legacy_43"
            self.ids = {c: i + 1 for i, c in enumerate(doc["inventory"]["tokens"])}
            self.boundary = None
        else:
            raise ValueError(f"unknown reference version {doc.get('version')!r}")
        self.by_sa = {(int(a["s"]), int(a["a"])): a for a in doc["ayahs"]}

    @classmethod
    def load(cls, vocab: str, root: Path = ROOT) -> "RefText":
        name = {"ref_v3": "ref-v3.json", "legacy_43": "ref-v2.json"}[vocab]
        return cls(json.loads((root / "packages/core/assets" / name).read_text(encoding="utf-8")))

    def words_per_ayah(self) -> dict[tuple[int, int], int]:
        return {sa: len(rec["o"]) for sa, rec in self.by_sa.items()}

    def ayahs(self, surah: int) -> int:
        return sum(1 for s, _ in self.by_sa if s == surah)

    def word(self, s: int, a: int, w: int) -> list[int]:
        rec = self.by_sa[(s, a)]
        o, p = rec["o"], rec["p"]
        text = p[o[w - 1]: o[w] if w < len(o) else len(p)].rstrip("|")
        return [self.ids[c] for c in text]

    def tokens(self, words: list[Word]) -> tuple[list[int], list[int]]:
        """Target ids for `words` in order, and each token's word index (-1 for a `|` separator)."""
        ids: list[int] = []
        owner: list[int] = []
        for j, wd in enumerate(words):
            if j and self.boundary is not None:
                ids.append(self.boundary)
                owner.append(-1)
            ph = self.word(wd.s, wd.a, wd.w)
            ids += ph
            owner += [j] * len(ph)
        return ids, owner


# ---------------------------------------------------------------------------------------------------------------------
# QDC segments and file exclusion rules
# ---------------------------------------------------------------------------------------------------------------------

def parse_qdc_file(audio_file: dict[str, Any], words_per_ayah: dict[tuple[int, int], int]) -> tuple[list[Word], list[str]]:
    """QDC `audio_files[0]` -> the recited word sequence and the verses QDC times only in part.

    A verse whose timed segments name every word at least once keeps QDC's order, repeats included. A verse
    missing a word is aligned in mushaf order with no reference times. Segments without times are dropped."""
    words: list[Word] = []
    partial: list[str] = []
    for vt in audio_file.get("verse_timings") or []:
        s, a = (int(x) for x in vt["verse_key"].split(":"))
        n = words_per_ayah[(s, a)]
        timed = [(int(x[0]), float(x[1]), float(x[2])) for x in vt.get("segments") or [] if len(x) >= 3]
        if {w for w, _, _ in timed} == set(range(1, n + 1)):
            words += [Word(s, a, w, st, en) for w, st, en in timed]
        else:
            partial.append(f"{s}:{a}")
            words += [Word(s, a, w, None, None) for w in range(1, n + 1)]
    return words, partial


def file_problem(words: list[Word], duration_ms: float, n_ayahs: int | None = None) -> str | None:
    """The first FILE_RULES reason (wholesale_shift aside, which needs audio) this file fails, or None."""
    timed = [w for w in words if w.timed]
    if not any(w.timed for w in words[1:]):
        return "no_timed_words"
    if n_ayahs is not None and sorted({w.a for w in words}) != list(range(1, n_ayahs + 1)):
        return "missing_verses"
    outside = sum(1 for w in timed if w.start_ms < 0 or w.end_ms > duration_ms + OUTSIDE_SLACK_MS)
    if outside > OUTSIDE_AUDIO_FRAC * len(timed):
        return "outside_audio"
    back = sum(1 for x, y in zip(timed, timed[1:]) if y.start_ms < x.start_ms)
    if back > NON_MONOTONIC_FRAC * max(1, len(timed) - 1):
        return "non_monotonic"
    return None


def energy_vad(wave: np.ndarray, sr: int = 16_000) -> np.ndarray:
    """Boolean speech mask on a 10 ms grid: frame RMS above 35% of the way from the 10th to the 95th dB percentile."""
    hop = sr * VAD_HOP_MS // 1000
    n = len(wave) // hop
    if n == 0:
        return np.zeros(0, dtype=bool)
    frames = np.asarray(wave[: n * hop], dtype=np.float64).reshape(n, hop)
    db = 20.0 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-8)
    lo, hi = np.percentile(db, 10), np.percentile(db, 95)
    return db > lo + 0.35 * (hi - lo)


def speech_onsets_ms(vad: np.ndarray) -> np.ndarray:
    """Start (ms) of every speech run that follows at least ONSET_SILENCE_MS of silence (or the file start)."""
    quiet = ONSET_SILENCE_MS // VAD_HOP_MS
    padded = np.concatenate([np.zeros(quiet, dtype=bool), np.asarray(vad, dtype=bool)])
    run_starts = np.flatnonzero(padded[quiet:] & ~padded[quiet - 1: -1])
    silent_before = np.array([not padded[t: t + quiet].any() for t in run_starts], dtype=bool)
    return run_starts[silent_before].astype(np.float64) * VAD_HOP_MS


def onset_offset_ms(vad: np.ndarray, words: list[Word]) -> dict[str, Any]:
    """How far the audio's speech onsets sit from QDC's verse starts (positive = the audio is later than QDC).

    Each verse after the first contributes its first word's QDC start against the nearest audio onset within
    MAX_ONSET_MATCH_MS. Verse 1 is left out because QDC times its first word from 0 ms. Onsets, not spans, because
    reverb tails stretch speech spans but not their starts. `offset_ms` is None below MIN_ONSET_MATCHES matches."""
    first: dict[tuple[int, int], Word] = {}
    for w in words:
        first.setdefault((w.s, w.a), w)
    starts = [w.start_ms for w in list(first.values())[1:] if w.timed]
    on = speech_onsets_ms(vad)
    diffs = []
    for st in starts:
        if on.size:
            near = float(on[np.argmin(np.abs(on - st))])
            if abs(near - st) <= MAX_ONSET_MATCH_MS:
                diffs.append(near - st)
    off = round(float(np.median(diffs)), 1) if len(diffs) >= MIN_ONSET_MATCHES else None
    return {"offset_ms": off, "matched": len(diffs), "verses": len(starts)}


def wholesale_shifted(offset_ms: float | None) -> bool:
    return offset_ms is not None and abs(offset_ms) > WHOLESALE_SHIFT_MS


def shifted_reciters(file_offsets: dict[int, list[float | None]]) -> dict[int, float]:
    """Reciters whose median file offset passes WHOLESALE_SHIFT_MS: every file of theirs is excluded."""
    out = {}
    for rid, offs in file_offsets.items():
        known = [o for o in offs if o is not None]
        if known and wholesale_shifted(float(np.median(known))):
            out[rid] = round(float(np.median(known)), 1)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# CTC Viterbi word timing
# ---------------------------------------------------------------------------------------------------------------------

def align_word_times(log_probs: np.ndarray, frame_ms: float, target_ids: list[int], owner: list[int],
                     vocab: str) -> tuple[list[tuple[float, float]], bool]:
    """(start_ms, end_ms) per word from CTC Viterbi forced alignment of one file, and whether it fell back to uniform.

    `ctc_viterbi_align` works on a 40 ms grid; a 20 ms head goes through it frame for frame and its times are scaled.
    Words come from `extract_word_cuts_ms`, split at `|`. Legacy 43-token models have no `|`, so their posteriors gain
    one at id 1 (legacy ids move up one) scoring LEGACY_BOUNDARY_BONUS above blank, and `|` goes between their words:
    it claims the whole pause between two words, so each word spans its own phones' emissions. Without it the aligner
    splits a pause down the middle between the phones either side of it."""
    from v2_teacher_model import FRAME_MS_40, WORD_BOUNDARY_ID, ctc_viterbi_align, extract_word_cuts_ms

    lp = np.asarray(log_probs, dtype=np.float32)
    scale = frame_ms / FRAME_MS_40
    absorb = max(1, round(2 / scale))  # the aligner's 80 ms pause absorption, in this head's frames
    if vocab == "legacy_43":
        lp = np.insert(lp, WORD_BOUNDARY_ID, lp[:, 0] + LEGACY_BOUNDARY_BONUS, axis=1)
        ids: list[int] = []
        for i, (t, j) in enumerate(zip(target_ids, owner)):
            if i and j != owner[i - 1]:
                ids.append(WORD_BOUNDARY_ID)
            ids.append(t + 1)
        target_ids = ids
    elif vocab != "ref_v3":
        raise ValueError(f"unknown vocab {vocab!r}")
    al = ctc_viterbi_align(lp, target_ids, T_20=2 * int(lp.shape[0]), max_pause_absorb_40ms=absorb)
    cuts = extract_word_cuts_ms(target_ids, al)
    n_words = max(owner) + 1 if owner else 0
    if len(cuts) != n_words:
        raise ValueError(f"{len(cuts)} word cuts for {n_words} words")
    return [(c["start_ms"] * scale, c["end_ms"] * scale) for c in cuts], al.used_fallback


def phone_errors(log_probs: np.ndarray, target_ids: list[int], vocab: str) -> tuple[int, int]:
    """(edits, reference tokens) of the greedy CTC decode; `|` is not a phone (so v1 and v3 compare)."""
    from v2_teacher_model import ctc_greedy_decode, edit_distance

    hyp = ctc_greedy_decode(np.asarray(log_probs).argmax(axis=-1))
    ref = list(target_ids)
    if vocab == "ref_v3":
        hyp = [t for t in hyp if t != 1]
        ref = [t for t in ref if t != 1]
    return edit_distance(hyp, ref), len(ref)


def timing_rows(words: list[Word], pred: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """(pred_start - ref_start, pred_end - ref_end) for every scored word: timed, and never word 0 of the file."""
    if len(pred) != len(words):
        raise ValueError(f"{len(pred)} predictions for {len(words)} words")
    return [(ps - w.start_ms, pe - w.end_ms) for i, (w, (ps, pe)) in enumerate(zip(words, pred)) if i and w.timed]


def score_file(words: list[Word], posteriors: dict[str, np.ndarray], ref: RefText) -> dict[str, Any]:
    """Align one file under every available head and score it. `posteriors` maps head name -> [T, V] log-probs."""
    ids, owner = ref.tokens(words)
    out: dict[str, Any] = {}
    for head, frame_ms in FRAME_MS.items():
        lp = posteriors.get(head)
        if lp is None:
            continue
        pred, fell_back = align_word_times(lp, frame_ms, ids, owner, ref.vocab)
        out[head] = {"pred": [[round(a, 1), round(b, 1)] for a, b in pred], "rows": timing_rows(words, pred),
                     "fallback": bool(fell_back)}
    if PRIMARY_HEAD in posteriors:
        out["per"] = phone_errors(posteriors[PRIMARY_HEAD], ids, ref.vocab)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Metrics, report, gate
# ---------------------------------------------------------------------------------------------------------------------

def timing_metrics(rows: list[tuple[float, float]], offset_ms: float | None = None) -> dict[str, Any]:
    """Word-timing metrics over (start_err, end_err) rows. `offset_ms` de-biases starts (default: these rows' median)."""
    if not rows:
        return {"n_words": 0}
    d = np.array([r[0] for r in rows], dtype=np.float64)
    e = np.array([r[1] for r in rows], dtype=np.float64)
    off = float(np.median(d)) if offset_ms is None else float(offset_ms)
    raw, deb = np.abs(d), np.abs(d - off)
    return {
        "n_words": len(rows),
        "median_start_err_ms": round(float(np.median(raw)), 2),
        "median_start_err_debiased_ms": round(float(np.median(deb)), 2),
        "median_offset_ms": round(float(np.median(d)), 2),
        "debias_offset_ms": round(off, 2),
        "pct_within_100ms": round(float((raw <= 100).mean()), 4),
        "pct_within_100ms_debiased": round(float((deb <= 100).mean()), 4),
        "pct_within_250ms": round(float((raw <= 250).mean()), 4),
        "pct_within_250ms_debiased": round(float((deb <= 250).mean()), 4),
        "median_end_err_ms": round(float(np.median(np.abs(e))), 2),
    }


def summarize(results: list[dict[str, Any]], head: str = PRIMARY_HEAD) -> dict[str, Any]:
    """Overall, per-reciter and per-surah metrics for one head. Each result: {"reciter", "surah", "score": score_file}.

    The de-bias offset is the model's median signed start error over the whole slice, reused for every group."""
    scored = [r for r in results if head in r["score"]]
    every = [row for r in scored for row in r["score"][head]["rows"]]
    if not every:
        return {"overall": {"n_words": 0}, "per_reciter": {}, "per_surah": {}}
    offset = float(np.median([row[0] for row in every]))

    def block(rs: list[dict[str, Any]]) -> dict[str, Any]:
        m = timing_metrics([row for r in rs for row in r["score"][head]["rows"]], offset)
        pers = [r["score"]["per"] for r in rs if "per" in r["score"]]
        if pers:
            m["per_phone"] = round(sum(p[0] for p in pers) / max(1, sum(p[1] for p in pers)), 5)
        m["files"] = len(rs)
        m["alignment_fallbacks"] = sum(1 for r in rs if r["score"][head]["fallback"])
        return m

    groups: dict[str, dict[str, list]] = {"per_reciter": defaultdict(list), "per_surah": defaultdict(list)}
    for r in scored:
        groups["per_reciter"][str(r["reciter"])].append(r)
        groups["per_surah"][str(r["surah"])].append(r)
    return {"overall": block(scored), **{g: {k: block(v) for k, v in sorted(d.items())} for g, d in groups.items()}}


def check_timing_gate(candidate: dict[str, Any], baseline_v1: dict[str, Any] | None = None) -> dict[str, Any]:
    """Gate a studio `overall` metrics dict against v1: match or beat it. Each limit is Qira'ah's v1 number until v1 is
    measured on the same files, then the measured value replaces it (Qira'ah measured the SDK, this bench the Python
    aligner, so only a measured v1 compares like with like). The signed offset is gated on |offset|, since early is as
    wrong as late, and keeps 83 ms as its floor so a v1 offset near 0 does not make it a noise test."""
    checks = []
    for metric, (op, default) in GATE_V1_STUDIO.items():
        limit, source = default, "qiraah_v1"
        if baseline_v1 and baseline_v1.get(metric) is not None:
            measured = float(baseline_v1[metric])
            limit, source = (max(default, abs(measured)) if op == "abs<=" else measured), "measured_v1"
        value = candidate.get(metric)
        if value is None:
            ok = False
        elif op == ">=":
            ok = value >= limit
        elif op == "abs<=":
            ok = abs(value) <= limit
        else:
            ok = value <= limit
        checks.append({"metric": metric, "value": value, "op": op, "limit": limit, "source": source, "pass": ok})
    return {"pass": all(c["pass"] for c in checks), "checks": checks}


def build_report(*, model: str, vocab: str, studio: list[dict[str, Any]], phone: dict[str, list[dict[str, Any]]],
                 excluded: list[dict[str, Any]], baseline_v1: dict[str, Any] | None = None) -> dict[str, Any]:
    """The run report: each slice under each head, and the gate on the studio primary head."""
    slices: dict[str, list[dict[str, Any]]] = {"studio": studio, **phone}
    out: dict[str, Any] = {"schema": REPORT_SCHEMA, "suite": SUITE, "model": model, "vocab": vocab,
                           "excluded": excluded, "heads": {}}
    for head, frame_ms in FRAME_MS.items():
        by_slice = {name: summarize(rs, head) for name, rs in slices.items() if any(head in r["score"] for r in rs)}
        if by_slice:
            out["heads"][f"{head}@{frame_ms:.0f}ms"] = by_slice
    primary = out["heads"].get(f"{PRIMARY_HEAD}@{FRAME_MS[PRIMARY_HEAD]:.0f}ms", {}).get("studio", {}).get("overall", {})
    out["gate"] = check_timing_gate(primary, baseline_v1)
    return out


def studio_overall(report: dict[str, Any]) -> dict[str, Any]:
    return report["heads"][f"{PRIMARY_HEAD}@{FRAME_MS[PRIMARY_HEAD]:.0f}ms"]["studio"]["overall"]


TABLE_COLUMNS = (
    ("median_start_err_ms", "start ms", "{:.0f}"),
    ("median_start_err_debiased_ms", "de-biased ms", "{:.0f}"),
    ("median_offset_ms", "offset ms", "{:+.0f}"),
    ("pct_within_100ms", "<=100 ms", "{:.0%}"),
    ("pct_within_250ms", "<=250 ms", "{:.0%}"),
    ("median_end_err_ms", "end ms", "{:.0f}"),
    ("per_phone", "PER", "{:.2%}"),
    ("n_words", "words", "{}"),
)


def format_comparison(reports: dict[str, dict[str, Any]], baseline: str | None = "v1") -> str:
    """Markdown table of studio primary-head metrics per model, with each model's gate against `baseline`."""
    base = studio_overall(reports[baseline]) if baseline and baseline in reports else None
    lines = ["| model | " + " | ".join(c[1] for c in TABLE_COLUMNS) + " | gate |",
             "|---|" + "---:|" * len(TABLE_COLUMNS) + "---|"]
    for name, rep in reports.items():
        m = studio_overall(rep)
        cells = [fmt.format(m[k]) if m.get(k) is not None else "-" for k, _, fmt in TABLE_COLUMNS]
        gate = check_timing_gate(m, base if name != baseline else None)
        failed = [c["metric"] for c in gate["checks"] if not c["pass"]]
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {'PASS' if gate['pass'] else 'FAIL: ' + ', '.join(failed)} |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------------------------------
# Phone slice: lab-v1.5 sessions
# ---------------------------------------------------------------------------------------------------------------------

def lab_timed_words(session: dict[str, Any]) -> list[Word] | None:
    """A clean session's said words with their times, or None when any said word is a planted mistake (no text)."""
    said = sorted(session.get("said") or [], key=lambda t: t["startS"])
    if not said or any(t.get("role") not in LAB_SCORED_ROLES or not t.get("at") for t in said):
        return None
    return [Word(int(t["at"]["surah"]), int(t["at"]["ayah"]), int(t["at"]["word"]),
                 round(float(t["startS"]) * 1000.0, 1), round(float(t["endS"]) * 1000.0, 1)) for t in said]


# ---------------------------------------------------------------------------------------------------------------------
# External predictions (SDK `startMemorization` cross-check) and posterior export
# ---------------------------------------------------------------------------------------------------------------------

def posteriors_doc(file_id: str, words: list[Word], vocab: str, posteriors: dict[str, np.ndarray]) -> dict[str, Any]:
    """JSON a Node/SDK harness can replay: the words to time and each head's log-probs (2 decimals)."""
    return {"schema": POSTERIORS_SCHEMA, "id": file_id, "vocab": vocab, "words": words_to_json(words),
            "heads": {h: {"frameMs": FRAME_MS[h], "logProbs": np.round(np.asarray(lp, dtype=np.float32), 2).tolist()}
                      for h, lp in posteriors.items() if h in FRAME_MS}}


def score_predictions(manifest: dict[str, Any], predictions: dict[str, Any]) -> list[dict[str, Any]]:
    """Score externally produced word times (`{"schema", "files": {id: [[startMs, endMs], ...]}}`, one pair per word in
    the manifest's word list) with the same rows the Python aligner gets."""
    if predictions.get("schema") != PREDICTIONS_SCHEMA:
        raise ValueError(f"expected predictions schema {PREDICTIONS_SCHEMA}")
    out = []
    for f in manifest["files"]:
        if f.get("excluded") or f["id"] not in predictions["files"]:
            continue
        words = words_from_json(f["words"])
        pred = [(float(a), float(b)) for a, b in predictions["files"][f["id"]]]
        out.append({"id": f["id"], "reciter": f["reciter"], "surah": f["surah"],
                    "score": {PRIMARY_HEAD: {"pred": pred, "rows": timing_rows(words, pred), "fallback": False}}})
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sc = sub.add_parser("score", help="score external word times (e.g. the SDK tracker) on a suite manifest")
    sc.add_argument("--manifest", type=Path, required=True)
    sc.add_argument("--predictions", type=Path, required=True)
    sc.add_argument("--baseline", type=Path, help="a v1 report on the same files, to tighten the gate")
    sc.add_argument("--out", type=Path)
    cp = sub.add_parser("compare", help="markdown table of run reports")
    cp.add_argument("reports", nargs="+", help="name=path/to/report.json")
    cp.add_argument("--baseline", default="v1")
    a = ap.parse_args(argv)

    if a.cmd == "score":
        manifest = json.loads(a.manifest.read_text(encoding="utf-8"))
        results = score_predictions(manifest, json.loads(a.predictions.read_text(encoding="utf-8")))
        base = studio_overall(json.loads(a.baseline.read_text(encoding="utf-8"))) if a.baseline else None
        report = build_report(model=str(a.predictions), vocab="external", studio=results, phone={},
                              excluded=[{"id": f["id"], "reason": f["excluded"]} for f in manifest["files"]
                                        if f.get("excluded")], baseline_v1=base)
        text = json.dumps(report, ensure_ascii=False, indent=1)
        if a.out:
            a.out.write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0 if report["gate"]["pass"] else 1
    reports = {}
    for spec in a.reports:
        name, _, path = spec.partition("=")
        reports[name] = json.loads(Path(path).read_text(encoding="utf-8"))
    print(format_comparison(reports, a.baseline))
    return 0


if __name__ == "__main__":
    sys.exit(main())
