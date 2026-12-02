"""Prepare & verify standardized ref-v3 evaluation inputs under tilawa-private-eval:/phase5-inputs/.

Pure CPU data preparation only — NEVER runs any model inference or evaluation on frozen holdouts.
Enforces the clean-room license firewall (never touches QuranMB.v2, QASR, SADA22, qua-dataset-1.0,
Quran-Lab/*, or Muno459/*). `QUD-Technologies/quran-alignment-benchmark` (CC-BY-4.0) is eval-only.

Suites populated under `tilawa-private-eval:/phase5-inputs/`:
  Phase 5 frozen evaluation inputs (exact schema expected by `modal/v2_phase5_eval.py`):
    - gold-per-v1    (233 audited clips: 191 tlog + 42 help, studio/phone/laptop/tlog tags, ref-v3 + waqf)
    - zaibihassan    (99 clean full-surah studio recordings across the 15 holdout reciters, 336.9 clean min)
    - qdat-bench     (159 learner as-said clips of 5:109 fragment from obadx/qdat_bench rev 8003b22e)
    - qud-alignment  (11 non-hadr, non-witr scored QUD recordings rev 76c3d804, 197.5 clean min, eval-only)
    - leadin-audio   (374 tlog lead-in/lead-out WAVs for scoreboard + manifest.json with ref-v3 targets)
  Phase 2 dev evaluation inputs (strictly disjoint from all frozen holdouts):
    - gold-dev       (165 clean /help/v1 train clips from speakers disjoint from gold-per-v1 & /help/v1 eval)
    - lab-practice   (100 practice sessions x studio/phone = 200 WAVs, 16 practice reciters, zero exam leak)

Usage:
    modal run modal/v2_eval_inputs_prep.py                    # prepare all 7 suites + verify
    modal run modal/v2_eval_inputs_prep.py --suites gold-per-v1,zaibihassan
    modal run modal/v2_eval_inputs_prep.py --verify-only     # verify existing /phase5-inputs only
"""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import wave
from typing import Any

try:
    import modal
    if not hasattr(modal, "App"):  # repo modal/ shadows SDK when invoked from root
        modal = None
except ImportError:
    modal = None

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT / "tools"), "/repo/tools", "/repo"):
    if p not in sys.path:
        sys.path.insert(0, p)

SCHEMA = "tilawa.v2.eval-manifest/1"
INDEX_SCHEMA = "tilawa.v2.phase5-inputs-index/1"
INPUTS_DIR = "phase5-inputs"
SR = 16_000
SAFE_ID = re.compile(r"^[A-Za-z0-9_.-]+$")

# Pinned clean-room source revisions matching tools/bench_v2_blocklist.json & docs/benchmarks/bench-v2.md
TLOG_REPO = "tarteel-ai/tlog"
TLOG_REV = "9fe4f7e6d1b372c2c11157d6d2f0f91ca344eb51"
ZAIB_REPO = "zaibihassan/Quranic-Recitation-Data"
ZAIB_REV = "38cd909ac07661b122d8ebee99c93b6a3f9b208a"
ZAIB_EXCLUDED_IDS = frozenset({"zaib-idris-abkar-036"})
QDAT_BENCH_REPO = "obadx/qdat_bench"
QDAT_BENCH_REV = "8003b22ece41b26ea65e0dd71843e5943686a4fa"
QUD_REPO = "QUD-Technologies/quran-alignment-benchmark"
QUD_REV = "76c3d804d082c3cc189601faf13a41996e17b6dc"

# Exact 11 non-hadr, non-witr scored recordings in docs/benchmarks/v1-release/session-qud-int8-441dddc3.json
QUD_SCORED_IDS = (
    "abdulbasit-raad",
    "ayyub-juz-amma",
    "husary-fath",
    "jaber-inshiqaq",
    "luhaidan-fatir",
    "luhaidan-haqqah",
    "luhaidan-qiyamah",
    "mandour-taha",
    "minshawi-luqman",
    "prayer-baqarah-yasin",
    "taraweeh-maryam",
)

# MIT quran-transcript / Muaalem phonetic symbols -> frozen ref-v3 compact chars.
LEGACY_MAP = {
    "\u064e": "a",  # fatha
    "\u0650": "i",  # kasra
    "\u064f": "u",  # damma
    "ا": "A",
    "ۦ": "I",
    "ۥ": "U",
    "ٲ": "ء",
    "۾": "م",
    "\u06ea": "A",
    "ـ": "A",
}
LEGACY_DROP = frozenset({"ڇ", "\u06dc", "\u0619"})

ALL_SUITES = (
    "gold-per-v1",
    "zaibihassan",
    "qdat-bench",
    "qud-alignment",
    "leadin-audio",
    "gold-dev",
    "lab-practice",
)


# ---------------------------------------------------------------------------------------------------------------------
# Pure utilities (unit-testable locally without Modal or network)
# ---------------------------------------------------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def sanitize_id(raw_id: str) -> str:
    safe = raw_id.replace(":", "_").replace("/", "_")
    if not SAFE_ID.match(safe):
        raise ValueError(f"unsafe item id {raw_id!r} -> {safe!r}")
    return safe


def enforce_license_firewall(source: str, blocklist: dict) -> None:
    """Fail closed if a source matches any NPL/NC/free-app-only forbidden pattern."""
    low = source.lower()
    for entry in blocklist.get("licenseFirewall", {}).get("forbiddenSources", []):
        pat = entry["pattern"].lower()
        if pat in low:
            raise ValueError(
                f"clean-room license firewall blocked source {source!r} "
                f"(matched {entry['pattern']!r}: {entry.get('license')})"
            )


def slugify_reciter(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


class RefV3Helper:
    """Clean-room ref-v3 canonical + legal waqf target builder."""

    def __init__(self, ref_doc: dict):
        if ref_doc.get("version") != "ref-v3" or ref_doc.get("license") != "MIT":
            raise ValueError("expected clean-room MIT ref-v3.json")
        inv = ref_doc["inventory"]
        if inv.get("id") != "tilawa-atomic-v3" or inv.get("size") != 38:
            raise ValueError(f"unexpected inventory: {inv.get('id')} ({inv.get('size')})")
        self.doc = ref_doc
        self.char_to_id: dict[str, int] = {v["char"]: v["id"] for v in inv["vocab"] if v["char"]}
        self.id_to_char: dict[int, str] = {v["id"]: v["char"] for v in inv["vocab"] if v["char"]}
        self.atomic_chars: frozenset[str] = frozenset(
            v["char"] for v in inv["vocab"] if 2 <= v["id"] <= 36 and v["char"]
        )
        self.by_sa: dict[tuple[int, int], dict] = {(int(a["s"]), int(a["a"])): a for a in ref_doc["ayahs"]}
        self.surah_max_ayah: dict[int, int] = {}
        for s, a in self.by_sa:
            if a > self.surah_max_ayah.get(s, 0):
                self.surah_max_ayah[s] = a

    def encode(self, compact: str) -> list[int]:
        ids: list[int] = []
        for idx, ch in enumerate(compact):
            tid = self.char_to_id.get(ch)
            if tid is None or not (1 <= tid <= 36):
                raise ValueError(f"invalid ref-v3 char {ch!r} at {idx} in {compact!r}")
            if idx > 0 and compact[idx - 1] == ch:
                raise ValueError(f"adjacent duplicate ref-v3 char {ch!r} at {idx} in {compact!r}")
            ids.append(tid)
        return ids

    def atomic_count(self, compact: str) -> int:
        return sum(1 for c in compact if c in self.atomic_chars)

    def word_slice(self, surah: int, ayah: int, word_1based: int) -> tuple[str, list[str]]:
        rec = self.by_sa[(surah, ayah)]
        n_w = len(rec["w"])
        wi = word_1based - 1
        if not (0 <= wi < n_w):
            raise ValueError(f"word index {word_1based} out of range 1..{n_w} for {surah}:{ayah}")
        p = rec["p"]
        o = rec["o"]
        lo = o[wi]
        hi = (o[wi + 1] - 1) if wi + 1 < n_w else len(p)
        return p[lo:hi], list(rec["waqf"][wi])

    def slice_word_span(self, start: dict, end: dict, include_ids: bool = True) -> dict[str, Any]:
        s1, a1, w1 = int(start["surah"]), int(start["ayah"]), int(start["word"])
        s2, a2, w2 = int(end["surah"]), int(end["ayah"]), int(end["word"])
        if s1 != s2:
            raise ValueError(f"multi-surah span unsupported in slice_word_span: {start}..{end}")
        parts: list[str] = []
        word_count = 0
        waqf_forms: list[str] = []
        for a_num in range(a1, a2 + 1):
            rec = self.by_sa[(s1, a_num)]
            n_w = len(rec["w"])
            lo_w = (w1 - 1) if a_num == a1 else 0
            hi_w = (w2 - 1) if a_num == a2 else (n_w - 1)
            if not (0 <= lo_w <= hi_w < n_w):
                raise ValueError(f"invalid word span {s1}:{a_num} [{lo_w + 1}..{hi_w + 1}] of {n_w}")
            word_count += hi_w - lo_w + 1
            p = rec["p"]
            o = rec["o"]
            start_c = o[lo_w]
            end_c = (o[hi_w + 1] - 1) if hi_w + 1 < n_w else len(p)
            parts.append(p[start_c:end_c])
            if a_num == a2:
                prev_ayahs = "|".join(parts[:-1])
                cur_before_last = p[start_c : o[hi_w]].rstrip("|")
                prefix = "|".join(x for x in (prev_ayahs, cur_before_last) if x)
                for wf in rec["waqf"][hi_w]:
                    seq = f"{prefix}|{wf}" if prefix else wf
                    if seq not in waqf_forms:
                        waqf_forms.append(seq)
        canonical = "|".join(parts)
        canon_ids = self.encode(canonical)
        waqf_ids = [self.encode(wf) for wf in waqf_forms]
        end_waqf_words = list(self.by_sa[(s1, a2)]["waqf"][w2 - 1])
        end_waqf_word_ids = [self.encode(wf) for wf in end_waqf_words]
        out: dict[str, Any] = {
            "version": "ref-v3",
            "inventory": "tilawa-atomic-v3",
            "canonical": canonical,
            "waqfEndWords": end_waqf_words,
            "waqfEndWordIds": end_waqf_word_ids,
            "wordCount": word_count,
            "tokenCount": self.atomic_count(canonical),
        }
        if include_ids:
            out["canonicalIds"] = canon_ids
            out["waqf"] = waqf_forms
            out["waqfIds"] = waqf_ids
        else:
            # For very long surah/juz recordings, store full canonicalIds plus end-word legal waqfIds
            # without duplicating multi-thousand-token prefixes per waqf variant.
            out["canonicalIds"] = canon_ids
            out["waqfIds"] = end_waqf_word_ids
        return out

    def ayah_span(self, surah: int, from_ayah: int, to_ayah: int, include_ids: bool = True) -> dict[str, Any]:
        last_n = len(self.by_sa[(surah, to_ayah)]["w"])
        return self.slice_word_span(
            {"surah": surah, "ayah": from_ayah, "word": 1},
            {"surah": surah, "ayah": to_ayah, "word": last_n},
            include_ids=include_ids,
        )

    def surah_span(self, surah: int, include_ids: bool = False) -> dict[str, Any]:
        return self.ayah_span(surah, 1, self.surah_max_ayah[surah], include_ids=include_ids)

    def words_sequence(self, word_keys: list[tuple[int, int, int]]) -> dict[str, Any]:
        if not word_keys:
            raise ValueError("empty word sequence")
        chunks: list[str] = []
        last_waqf: list[str] = []
        for idx, (s, a, w) in enumerate(word_keys):
            w_p, w_waqf = self.word_slice(s, a, w)
            chunks.append(w_p)
            if idx == len(word_keys) - 1:
                last_waqf = w_waqf
        canonical = "|".join(chunks)
        canon_ids = self.encode(canonical)
        end_waqf_ids = [self.encode(wf) for wf in last_waqf]
        return {
            "version": "ref-v3",
            "inventory": "tilawa-atomic-v3",
            "canonical": canonical,
            "canonicalIds": canon_ids,
            "waqfEndWords": last_waqf,
            "waqfEndWordIds": end_waqf_ids,
            "waqfIds": end_waqf_ids,
            "wordCount": len(word_keys),
            "tokenCount": self.atomic_count(canonical),
        }

    def convert_legacy_as_said(self, raw_phonetic: str) -> dict[str, Any]:
        """Convert space-separated MIT Muaalem/quran-transcript phonemes into ref-v3 atomic tokens."""
        words_out: list[str] = []
        for token in raw_phonetic.strip().split():
            chars: list[str] = []
            for ch in token:
                if ch in LEGACY_DROP:
                    continue
                mapped = LEGACY_MAP.get(ch, ch)
                if mapped not in self.char_to_id or mapped == "|":
                    raise ValueError(f"unmapped phonetic char {ch!r} (U+{ord(ch):04X}) in {raw_phonetic!r}")
                if mapped in ("A", "I", "U") and chars and chars[-1] == {"A": "a", "I": "i", "U": "u"}[mapped]:
                    chars.pop()
                if not chars or chars[-1] != mapped:
                    chars.append(mapped)
            if chars:
                words_out.append("".join(chars))
        compact = "|".join(words_out)
        ids = self.encode(compact)
        return {
            "asSaid": compact,
            "asSaidIds": ids,
            "wordCount": len(words_out),
            "tokenCount": self.atomic_count(compact),
        }


def inspect_wav(path: Path) -> dict[str, Any]:
    """Verify mono 16 kHz PCM16 WAV, return duration, sha256, pcmSha256, bytes, and peak."""
    with wave.open(str(path), "rb") as w:
        sr, ch, sw, nframes = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        if (sr, ch, sw) != (SR, 1, 2):
            raise ValueError(f"{path}: expected 16 kHz mono PCM16, got {sr}Hz/{ch}ch/{sw * 8}bit")
        if nframes <= 0:
            raise ValueError(f"{path}: empty WAV (0 frames)")
        pcm = w.readframes(nframes)
    if len(pcm) != nframes * 2:
        raise ValueError(f"{path}: truncated PCM payload ({len(pcm)} != {nframes * 2})")
    return {
        "audioDurationS": round(nframes / SR, 6),
        "samples": nframes,
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "pcmSha256": sha256_bytes(pcm),
        "sampleRate": SR,
        "channels": 1,
        "sampleWidth": 2,
    }


def _is_valid_16k_mono_pcm16_wav_bytes(data: bytes) -> bool:
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return False
    try:
        with wave.open(io.BytesIO(data), "rb") as w:
            if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (SR, 1, 2):
                return False
            n = w.getnframes()
            return n > 0 and len(w.readframes(n)) == n * 2
    except wave.Error:
        return False


def normalize_wav_bytes(raw_bytes: bytes, dst: Path) -> dict[str, Any]:
    """Write normalized 16 kHz mono PCM16 WAV atomically to `dst` and return verified metadata."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        try:
            return inspect_wav(dst)
        except (ValueError, wave.Error, OSError):
            dst.unlink(missing_ok=True)
    tmp = dst.with_suffix(".partial.wav")
    if _is_valid_16k_mono_pcm16_wav_bytes(raw_bytes):
        tmp.write_bytes(raw_bytes)
    else:
        proc = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", "pipe:0",
             "-ar", str(SR), "-ac", "1", "-c:a", "pcm_s16le", "-f", "wav", "-y", str(tmp)],
            input=raw_bytes, capture_output=True,
        )
        if proc.returncode != 0:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"ffmpeg decode failed for {dst.name}: {proc.stderr.decode(errors='replace')[-400:]}")
    meta = inspect_wav(tmp)
    tmp.replace(dst)
    return meta


def normalize_wav_file(src: Path, dst: Path) -> dict[str, Any]:
    """Copy or transcode `src` to normalized 16 kHz mono PCM16 WAV at `dst` and verify."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        try:
            return inspect_wav(dst)
        except (ValueError, wave.Error, OSError):
            dst.unlink(missing_ok=True)
    tmp = dst.with_suffix(".partial.wav")
    copied = False
    if src.suffix.lower() == ".wav":
        try:
            inspect_wav(src)
            shutil.copyfile(src, tmp)
            copied = True
        except (ValueError, wave.Error, OSError):
            copied = False
    if not copied:
        proc = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(src),
             "-ar", str(SR), "-ac", "1", "-c:a", "pcm_s16le", "-f", "wav", "-y", str(tmp)],
            capture_output=True,
        )
        if proc.returncode != 0:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"ffmpeg failed on {src}: {proc.stderr.decode(errors='replace')[-400:]}")
    meta = inspect_wav(tmp)
    tmp.replace(dst)
    return meta


def compute_zaib_clean_seconds(zaib_json: dict, audio_duration_s: float) -> float:
    """Exact clean spoken-word duration matching `to_qud.py` + `sessions.ts` (336.9 min across 99 files)."""
    words: list[list[float]] = []
    for v in zaib_json.get("verses", []):
        for w in v.get("words", []):
            s = max(0.0, float(w["startTime"]) / 1000.0)
            e = min(audio_duration_s, float(w["endTime"]) / 1000.0)
            if e > s:
                words.append([s, e])
    for a, b in zip(words, words[1:]):
        if b[0] < a[1]:
            a[1] = b[0]
    return round(sum(max(0.0, e - s) for s, e in words), 6)


def compute_qud_clean_seconds(truth: Any, segments: Any, audio_duration_s: float) -> float:
    """Compute clean recited seconds matching `sessions.ts::scoreSessionEvents` for a QUD row."""
    if isinstance(truth, str):
        truth = json.loads(truth)
    if isinstance(segments, str):
        segments = json.loads(segments)
    words_raw = truth.get("words", []) if isinstance(truth, dict) else (truth or [])
    nq_raw = truth.get("non_quran", []) if isinstance(truth, dict) else []
    non_quran = [
        (float(x.get("start_s", x.get("start", 0.0))), float(x.get("end_s", x.get("end", 0.0))))
        for x in nq_raw
        if isinstance(x, dict)
    ]
    if isinstance(segments, list):
        for seg in segments:
            if isinstance(seg, dict) and seg.get("type") in ("non_quran", "silence", "noise", "speech", "takbir", "dua"):
                s = float(seg.get("start_s", seg.get("start", 0.0)))
                e = float(seg.get("end_s", seg.get("end", 0.0)))
                if e > s:
                    non_quran.append((s, e))
    intervals: list[list[float]] = []
    for w in words_raw:
        if not isinstance(w, dict):
            continue
        s = max(0.0, float(w.get("start_s", w.get("start", 0.0))))
        e = min(audio_duration_s, float(w.get("end_s", w.get("end", 0.0))))
        if e <= s:
            continue
        ref_str = w.get("word") or w.get("ref") or w.get("location")
        is_quran_word = (
            (isinstance(ref_str, str) and bool(re.fullmatch(r"\d+:\d+:\d+", ref_str)))
            or all(k in w for k in ("surah", "ayah", "word"))
        )
        if is_quran_word:
            intervals.append([s, e])
        else:
            # Special non-Quran tokens in QUD truth.words (e.g. basmala, istiadha, takbir)
            # are treated as non_quran spans in packages/core/src/bench/sessions.ts::qudSession.
            non_quran.append((s, e))
    intervals.sort()
    # Clip overlapping intervals
    merged: list[list[float]] = []
    for s, e in intervals:
        if merged and s < merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    # Subtract any non-Quran overlaps
    clean_total = 0.0
    for s, e in merged:
        pieces = [(s, e)]
        for ns, ne in non_quran:
            nxt: list[tuple[float, float]] = []
            for ps, pe in pieces:
                if ne <= ps or ns >= pe:
                    nxt.append((ps, pe))
                else:
                    if ns > ps:
                        nxt.append((ps, ns))
                    if ne < pe:
                        nxt.append((ne, pe))
            pieces = nxt
        clean_total += sum(pe - ps for ps, pe in pieces)
    return round(clean_total, 6)


def parse_qud_truth_words(truth: Any) -> list[tuple[int, int, int]]:
    """Extract ordered (surah, ayah, word_1based) tuples from a QUD parquet truth structure."""
    if isinstance(truth, str):
        truth = json.loads(truth)
    words_raw = truth.get("words", []) if isinstance(truth, dict) else (truth or [])
    out: list[tuple[int, int, int]] = []
    for w in words_raw:
        if not isinstance(w, dict):
            continue
        ref_str = w.get("word") or w.get("ref") or w.get("location")
        if isinstance(ref_str, str) and ref_str.count(":") == 2:
            s, a, wi = (int(p) for p in ref_str.split(":"))
            out.append((s, a, wi))
        elif all(k in w for k in ("surah", "ayah", "word")):
            out.append((int(w["surah"]), int(w["ayah"]), int(w["word"])))
    return out


def gold_item_ref_v3(row: dict, helper: RefV3Helper) -> tuple[dict[str, Any], dict | None, dict | None]:
    """Return (refV3, refSpan_or_None, refWordSpan_or_None) for one gold-per-v1.json entry."""
    if "ayahs" in row:
        pairs = [(int(x.split(":")[0]), int(x.split(":")[1])) for x in row["ayahs"]]
        surah = pairs[0][0]
        from_a, to_a = pairs[0][1], pairs[-1][1]
        if any(s != surah for s, _ in pairs) or [a for _, a in pairs] != list(range(from_a, to_a + 1)):
            raise ValueError(f"non-contiguous help gold ayahs: {row['id']} {row['ayahs']}")
        ref_span = {"surah": surah, "fromAyah": from_a, "toAyah": to_a}
        ref_v3 = helper.ayah_span(surah, from_a, to_a, include_ids=True)
        return ref_v3, ref_span, None

    lab = row["label"]
    if lab["kind"] == "span":
        sp = lab["span"]
        start, end = sp["start"], sp["end"]
    elif lab["kind"] == "text":
        occ = lab["occurrences"][0]
        start, end = occ["start"], occ["end"]
    else:
        raise ValueError(f"unsupported gold label kind: {row['id']} {lab}")

    s1, a1, w1 = int(start["surah"]), int(start["ayah"]), int(start["word"])
    s2, a2, w2 = int(end["surah"]), int(end["ayah"]), int(end["word"])
    ref_v3 = helper.slice_word_span(start, end, include_ids=True)
    end_words = len(helper.by_sa[(s2, a2)]["w"])
    is_full_ayahs = (s1 == s2 and w1 == 1 and w2 == end_words)
    ref_span = {"surah": s1, "fromAyah": a1, "toAyah": a2} if is_full_ayahs else None
    ref_word_span = {"start": {"surah": s1, "ayah": a1, "word": w1}, "end": {"surah": s2, "ayah": a2, "word": w2}}
    return ref_v3, ref_span, ref_word_span


def extract_tlog_rows_from_parquet(
    parquet_path: Path,
    wanted_rows: set[int],
) -> dict[int, bytes]:
    """Read only the needed row groups from a pinned local TLOG parquet shard and return {row_idx: audio_bytes}."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(parquet_path)
    starts = [0]
    for g in range(pf.metadata.num_row_groups):
        starts.append(starts[-1] + pf.metadata.row_group(g).num_rows)
    out: dict[int, bytes] = {}
    groups_needed: dict[int, list[int]] = defaultdict(list)
    for r in sorted(wanted_rows):
        g = next((i for i in range(len(starts) - 1) if starts[i] <= r < starts[i + 1]), None)
        if g is None:
            raise ValueError(f"{parquet_path.name}: row {r} out of range 0..{starts[-1] - 1}")
        groups_needed[g].append(r)
    for g, rs in sorted(groups_needed.items()):
        audio_col = pf.read_row_group(g, columns=["audio"]).column("audio").to_pylist()
        for r in rs:
            cell = audio_col[r - starts[g]]
            raw = cell["bytes"] if isinstance(cell, dict) else cell
            if not raw:
                raise ValueError(f"{parquet_path.name}:{r}: empty audio bytes")
            out[r] = raw
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Modal workers (pure CPU, no GPU, no model evaluation)
# ---------------------------------------------------------------------------------------------------------------------

if modal is not None:
    app = modal.App("tilawa-v2-eval-inputs-prep")
    private_vol = modal.Volume.from_name("tilawa-private-eval")
    lab_vol = modal.Volume.from_name("tilawa-lab")
    help_vol = modal.Volume.from_name("tilawa-help")
    bench_vol = modal.Volume.from_name("tilawa-bench")
    cache_vol = modal.Volume.from_name("tilawa-hf-cache")
    hf_secret = modal.Secret.from_name("huggingface")

    image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("ffmpeg")
        .pip_install("pyarrow==21.0.0", "huggingface_hub==0.34.4", "numpy==2.2.6")
        .env({"HF_HOME": "/cache/hf", "HF_XET_HIGH_PERFORMANCE": "1"})
        .add_local_file(ROOT / "packages/core/assets/ref-v3.json", "/repo/packages/core/assets/ref-v3.json")
        .add_local_file(ROOT / "tools/bench_v2_blocklist.json", "/repo/tools/bench_v2_blocklist.json")
        .add_local_file(ROOT / "tools/v2_phase0_pareto.py", "/repo/tools/v2_phase0_pareto.py")
        .add_local_file(ROOT / "docs/benchmarks/gold-per-v1.json", "/repo/docs/benchmarks/gold-per-v1.json")
        .add_local_file(ROOT / "docs/benchmarks/leadin-v2-manifest.json", "/repo/docs/benchmarks/leadin-v2-manifest.json")
        .add_local_file(ROOT / "docs/benchmarks/lab-reciters-v1.json", "/repo/docs/benchmarks/lab-reciters-v1.json")
        .add_local_file(ROOT / "modal/v2_phase5_eval.py", "/repo/modal/v2_phase5_eval.py")
    )

    volumes = {
        "/private": private_vol,
        "/lab": lab_vol.read_only(),
        "/help": help_vol.read_only(),
        "/bench": bench_vol.read_only(),
        "/cache": cache_vol,
    }
    fn = app.function
else:
    app = None
    image = None
    volumes = None
    hf_secret = None
    fn = lambda **_kw: lambda f: f  # noqa: E731


def _load_repo_assets() -> tuple[RefV3Helper, dict, str, str]:
    ref_path = Path("/repo/packages/core/assets/ref-v3.json")
    bl_path = Path("/repo/tools/bench_v2_blocklist.json")
    ref_doc = json.loads(ref_path.read_text(encoding="utf-8"))
    bl = json.loads(bl_path.read_text(encoding="utf-8"))
    return RefV3Helper(ref_doc), bl, sha256_file(ref_path), sha256_file(bl_path)


def _tlog_shard_path(shard: str) -> Path:
    p = Path(f"/cache/hf/hub/datasets--tarteel-ai--tlog/snapshots/{TLOG_REV}/data/{shard}.parquet")
    if p.exists():
        return p
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(TLOG_REPO, f"data/{shard}.parquet", repo_type="dataset", revision=TLOG_REV))


# ---------------------------------------------------------------------------------------------------------------------
# Suite builders (run on Modal CPU)
# ---------------------------------------------------------------------------------------------------------------------

@fn(image=image, volumes=volumes, secrets=[hf_secret] if hf_secret else None, cpu=8, memory=16384, timeout=3600)
def prep_gold_per_v1() -> dict[str, Any]:
    """Prepare gold-per-v1 (233 audited clips = 191 tlog + 42 help) under /private/phase5-inputs/gold-per-v1/."""
    private_vol.reload()
    helper, bl, ref_sha, bl_sha = _load_repo_assets()
    enforce_license_firewall(TLOG_REPO, bl)

    gold_doc = json.loads(Path("/repo/docs/benchmarks/gold-per-v1.json").read_text(encoding="utf-8"))
    rows = gold_doc["slices"]["gold"]
    if len(rows) != 233:
        raise ValueError(f"expected 233 gold-per-v1 rows, got {len(rows)}")

    suite_dir = Path("/private") / INPUTS_DIR / "gold-per-v1"
    audio_dir = suite_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    # Group tlog clips by shard so each parquet is read once
    tlog_by_shard: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    help_rows: list[dict] = []
    for r in rows:
        if r["source"] == "tlog-bucket-review":
            shard, row_s = r["id"].split(":")
            tlog_by_shard[shard].append((int(row_s), r))
        else:
            help_rows.append(r)

    if sum(len(v) for v in tlog_by_shard.values()) != 191 or len(help_rows) != 42:
        raise ValueError(f"unexpected gold composition: tlog={sum(len(v) for v in tlog_by_shard.values())}, help={len(help_rows)}")

    audio_meta: dict[str, dict[str, Any]] = {}

    def _do_shard(item: tuple[str, list[tuple[int, dict]]]) -> dict[str, dict[str, Any]]:
        shard, pairs = item
        wanted = {row_i for row_i, _ in pairs}
        raw_map = extract_tlog_rows_from_parquet(_tlog_shard_path(shard), wanted)
        local_out: dict[str, dict[str, Any]] = {}
        for row_i, r in pairs:
            cid = sanitize_id(r["id"])
            dst = audio_dir / f"{cid}.wav"
            local_out[r["id"]] = normalize_wav_bytes(raw_map[row_i], dst)
        return local_out

    with ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_do_shard, sorted(tlog_by_shard.items())):
            audio_meta.update(res)

    def _do_help(r: dict) -> tuple[str, dict[str, Any]]:
        cid = sanitize_id(r["id"])
        src = Path("/help") / r["audio"]
        if not src.exists():
            raise FileNotFoundError(f"missing help wav for gold-per-v1: {src}")
        dst = audio_dir / f"{cid}.wav"
        return r["id"], normalize_wav_file(src, dst)

    with ThreadPoolExecutor(max_workers=8) as ex:
        for orig_id, meta in ex.map(_do_help, help_rows):
            audio_meta[orig_id] = meta

    items: list[dict[str, Any]] = []
    by_device: Counter[str] = Counter()
    for r in rows:
        cid = sanitize_id(r["id"])
        am = audio_meta[r["id"]]
        ref_v3, ref_span, ref_word_span = gold_item_ref_v3(r, helper)
        by_device[r["device"]] += 1
        item: dict[str, Any] = {
            "id": cid,
            "sourceId": r["id"],
            "source": r["source"],
            "device": r["device"],
            "speaker": r["speaker"],
            "audio": f"audio/{cid}.wav",
            "durationS": am["audioDurationS"],
            "audioDurationS": am["audioDurationS"],
            "sha256": am["sha256"],
            "pcmSha256": am["pcmSha256"],
            "bytes": am["bytes"],
            "sampleRate": SR,
            "channels": 1,
            "mode": "free",
            "clean": True,
            "refV3": ref_v3,
        }
        if ref_span is not None:
            item["refSpan"] = ref_span
        else:
            # Partial-ayah / multi-occurrence text span: score exact word-sliced ref-v3 canonical
            item["asSaid"] = ref_v3["canonical"]
        if ref_word_span is not None:
            item["refWordSpan"] = ref_word_span
        if "tlogSplit" in r:
            item["tlogSplit"] = r["tlogSplit"]
        if "helpSplit" in r:
            item["helpSplit"] = r["helpSplit"]
        items.append(item)

    total_s = round(sum(x["durationS"] for x in items), 3)
    manifest = {
        "schema": SCHEMA,
        "suite": "gold-per-v1",
        "role": "frozen-holdout",
        "preparedAt": datetime.now(timezone.utc).isoformat(),
        "refV3Sha256": ref_sha,
        "blocklistSha256": bl_sha,
        "sources": [
            {"id": TLOG_REPO, "revision": TLOG_REV, "license": "CC-BY-4.0", "clips": 191},
            {"id": "help/v1", "volume": "tilawa-help", "license": "consented", "clips": 42},
        ],
        "summary": {
            "items": len(items),
            "totalDurationS": total_s,
            "totalMinutes": round(total_s / 60.0, 2),
            "totalHours": round(total_s / 3600.0, 4),
            "byDevice": dict(sorted(by_device.items())),
        },
        "items": items,
    }
    write_json_atomic(suite_dir / "manifest.json", manifest)
    private_vol.commit()
    return {
        "suite": "gold-per-v1",
        "items": len(items),
        "minutes": manifest["summary"]["totalMinutes"],
        "hours": manifest["summary"]["totalHours"],
        "byDevice": manifest["summary"]["byDevice"],
        "manifestSha256": sha256_file(suite_dir / "manifest.json"),
    }


@fn(image=image, volumes=volumes, secrets=[hf_secret] if hf_secret else None, cpu=8, memory=16384, timeout=3600)
def prep_zaibihassan() -> dict[str, Any]:
    """Prepare zaibihassan (99 clean full-surah studio recordings across exact 15 holdout reciters)."""
    private_vol.reload()
    helper, bl, ref_sha, bl_sha = _load_repo_assets()
    enforce_license_firewall(ZAIB_REPO, bl)

    zaib_cfg = bl["namedReciters"]["zaibihassanV1"]
    reciters = zaib_cfg["reciters"]
    if len(reciters) != 15:
        raise ValueError(f"expected 15 zaibihassan reciters in blocklist, got {len(reciters)}")

    suite_dir = Path("/private") / INPUTS_DIR / "zaibihassan"
    audio_dir = suite_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    # Build exact expected 99 items from blocklist (100 reciter-surah pairs minus corrupted zaib-idris-abkar-036)
    expected: list[dict[str, Any]] = []
    for rec in reciters:
        slug = slugify_reciter(rec["nameEn"])
        for surah in rec["surahs"]:
            fid = f"zaib-{slug}-{int(surah):03d}"
            if fid in ZAIB_EXCLUDED_IDS:
                continue
            expected.append({
                "id": fid,
                "reciter": rec["nameEn"],
                "folder": rec["folder"],
                "surah": int(surah),
            })
    if len(expected) != 99:
        raise ValueError(f"expected 99 clean zaibihassan files, got {len(expected)}")

    lab_wav_dir = Path("/lab/data/ext-eval/zaib/wav")
    lab_json_dir = Path("/lab/data/ext-eval/zaib/json")
    downloaded_from_hf: list[str] = []

    def _process_one(spec: dict[str, Any]) -> dict[str, Any]:
        fid = spec["id"]
        src_wav = lab_wav_dir / f"{fid}.wav"
        src_json = lab_json_dir / f"{fid}.json"
        dst_wav = audio_dir / f"{fid}.wav"

        if src_wav.exists():
            am = normalize_wav_file(src_wav, dst_wav)
        else:
            from huggingface_hub import hf_hub_download
            opus_rel = f"{spec['folder']}/Full Surah/{spec['surah']:03d}/{spec['surah']:03d}.opus"
            cached = Path(hf_hub_download(ZAIB_REPO, opus_rel, repo_type="dataset", revision=ZAIB_REV))
            am = normalize_wav_file(cached, dst_wav)
            downloaded_from_hf.append(fid)

        if src_json.exists():
            zmeta = json.loads(src_json.read_text(encoding="utf-8"))
            clean_s = compute_zaib_clean_seconds(zmeta, am["audioDurationS"])
        else:
            raise FileNotFoundError(f"missing zaib alignment json for clean duration: {src_json}")

        surah = spec["surah"]
        max_ayah = helper.surah_max_ayah[surah]
        ref_v3 = helper.surah_span(surah, include_ids=False)
        return {
            "id": fid,
            "reciter": spec["reciter"],
            "folder": spec["folder"],
            "surah": surah,
            "device": "studio",
            "audio": f"audio/{fid}.wav",
            # Clean recited word duration matches sessions.ts & v2_phase5_eval.py (336.9 min).
            "durationS": clean_s,
            "audioDurationS": am["audioDurationS"],
            "sha256": am["sha256"],
            "pcmSha256": am["pcmSha256"],
            "bytes": am["bytes"],
            "sampleRate": SR,
            "channels": 1,
            "mode": "free",
            "clean": True,
            "refSpan": {"surah": surah, "fromAyah": 1, "toAyah": max_ayah},
            "refV3": ref_v3,
        }

    with ThreadPoolExecutor(max_workers=8) as ex:
        items = list(ex.map(_process_one, expected))
    items.sort(key=lambda x: x["id"])

    clean_s = round(sum(x["durationS"] for x in items), 3)
    audio_s = round(sum(x["audioDurationS"] for x in items), 3)
    manifest = {
        "schema": SCHEMA,
        "suite": "zaibihassan",
        "role": "frozen-holdout",
        "preparedAt": datetime.now(timezone.utc).isoformat(),
        "refV3Sha256": ref_sha,
        "blocklistSha256": bl_sha,
        "source": {
            "dataset": ZAIB_REPO,
            "revision": ZAIB_REV,
            "license": "Apache-2.0",
            "reciters": sorted(r["nameEn"] for r in reciters),
            "surahs": zaib_cfg["evalSurahs"],
            "downloadedFromHf": sorted(downloaded_from_hf),
        },
        "excluded": [
            {"id": "zaib-idris-abkar-036", "reason": "corrupted/garbled audio (-18 dB, 0.62 teacher PER; documented in bench-v2.md)"}
        ],
        "summary": {
            "items": len(items),
            "reciters": len({x["reciter"] for x in items}),
            "totalCleanDurationS": clean_s,
            "totalCleanMinutes": round(clean_s / 60.0, 2),
            "totalAudioDurationS": audio_s,
            "totalAudioMinutes": round(audio_s / 60.0, 2),
            "totalAudioHours": round(audio_s / 3600.0, 4),
        },
        "items": items,
    }
    write_json_atomic(suite_dir / "manifest.json", manifest)
    private_vol.commit()
    return {
        "suite": "zaibihassan",
        "items": len(items),
        "cleanMinutes": manifest["summary"]["totalCleanMinutes"],
        "audioMinutes": manifest["summary"]["totalAudioMinutes"],
        "audioHours": manifest["summary"]["totalAudioHours"],
        "downloadedFromHf": len(downloaded_from_hf),
        "manifestSha256": sha256_file(suite_dir / "manifest.json"),
    }


@fn(image=image, volumes=volumes, secrets=[hf_secret] if hf_secret else None, cpu=8, memory=16384, timeout=3600)
def prep_qdat_bench() -> dict[str, Any]:
    """Prepare qdat-bench (159 learner as-said clips of 5:109 from obadx/qdat_bench rev 8003b22e)."""
    import pyarrow.parquet as pq

    private_vol.reload()
    helper, bl, ref_sha, bl_sha = _load_repo_assets()
    enforce_license_firewall(QDAT_BENCH_REPO, bl)

    expected_ids = set(bl["qdatBench"]["clipIds"])
    expected_pcm = set(bl["qdatBench"]["pcmSha256"])
    if len(expected_ids) != 159:
        raise ValueError(f"expected 159 qdat_bench clipIds in blocklist, got {len(expected_ids)}")

    suite_dir = Path("/private") / INPUTS_DIR / "qdat-bench"
    audio_dir = suite_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    # Canonical ref-v3 target for 5:109 words 8..15: قَالُوا۟ لَا عِلْمَ لَنَآ إِنَّكَ أَنتَ عَلَّـٰمُ ٱلْغُيُوبِ
    frag_ref_v3 = helper.slice_word_span(
        {"surah": 5, "ayah": 109, "word": 8},
        {"surah": 5, "ayah": 109, "word": 15},
        include_ids=True,
    )

    lab_items_path = Path("/lab/data/ext-eval/qdat_bench/items.jsonl")
    lab_wav_dir = Path("/lab/data/ext-eval/qdat_bench/wav")
    hf_parquet = Path(
        f"/cache/hf/hub/datasets--obadx--qdat_bench/snapshots/{QDAT_BENCH_REV}/data/train-00000-of-00001.parquet"
    )
    if not hf_parquet.exists():
        from huggingface_hub import hf_hub_download
        hf_parquet = Path(
            hf_hub_download(QDAT_BENCH_REPO, "data/train-00000-of-00001.parquet", repo_type="dataset", revision=QDAT_BENCH_REV)
        )

    pq_rows = pq.read_table(hf_parquet).to_pylist()
    if len(pq_rows) != 159:
        raise ValueError(f"expected 159 rows in qdat_bench parquet, got {len(pq_rows)}")

    tajweed_cols = (
        "qalo_alif_len", "qalo_waw_len", "laa_alif_len", "separate_madd",
        "noon_moshaddadah_len", "noon_mokhfah_len", "allam_alif_len", "madd_aared_len", "qalqalah",
    )

    def _process_one(r: dict) -> dict[str, Any]:
        cid = sanitize_id(str(r["id"]))
        if cid not in expected_ids:
            raise ValueError(f"unexpected qdat_bench id {cid!r} not in blocklist")
        src_wav = lab_wav_dir / f"{cid}.wav"
        dst_wav = audio_dir / f"{cid}.wav"
        if src_wav.exists():
            am = normalize_wav_file(src_wav, dst_wav)
        else:
            raw = r["audio"]["bytes"] if isinstance(r["audio"], dict) else r["audio"]
            am = normalize_wav_bytes(raw, dst_wav)
        # bench_v2_blocklist.json recorded sha256(wav[44:]) from ext_modal.py::fetch_qdat (which includes
        # ffmpeg's LIST/INFO header chunk if present); accept either that or pure PCM16 sha256.
        payload_sha = sha256_bytes(dst_wav.read_bytes()[44:])
        if am["pcmSha256"] not in expected_pcm and payload_sha not in expected_pcm:
            raise ValueError(
                f"qdat_bench/{cid}: neither pcmSha256 ({am['pcmSha256']}) nor wav[44:] ({payload_sha}) in blocklist"
            )

        converted = helper.convert_legacy_as_said(r["phonetic_transcript"])
        orig_id = str(r["original_id"])
        speaker = orig_id.split("_", 1)[0]
        return {
            "id": cid,
            "originalId": orig_id,
            "speaker": speaker,
            "device": "learner",
            "gender": r.get("gender"),
            "age": r.get("age"),
            "audio": f"audio/{cid}.wav",
            "durationS": am["audioDurationS"],
            "audioDurationS": am["audioDurationS"],
            "sha256": am["sha256"],
            "pcmSha256": am["pcmSha256"],
            "bytes": am["bytes"],
            "sampleRate": SR,
            "channels": 1,
            "mode": "free",
            "clean": False,
            "ayah": "5:109",
            "refWordSpan": {"start": {"surah": 5, "ayah": 109, "word": 8}, "end": {"surah": 5, "ayah": 109, "word": 15}},
            "asSaid": converted["asSaid"],
            "refV3": {
                **frag_ref_v3,
                "asSaid": converted["asSaid"],
                "asSaidIds": converted["asSaidIds"],
                "asSaidTokenCount": converted["tokenCount"],
            },
            "tajweedLabels": {k: r.get(k) for k in tajweed_cols if k in r},
        }

    with ThreadPoolExecutor(max_workers=8) as ex:
        items = list(ex.map(_process_one, pq_rows))
    items.sort(key=lambda x: x["id"])

    if {x["id"] for x in items} != expected_ids:
        raise ValueError("qdat-bench items do not match blocklist clipIds 1:1")

    total_s = round(sum(x["durationS"] for x in items), 3)
    manifest = {
        "schema": SCHEMA,
        "suite": "qdat-bench",
        "role": "frozen-holdout",
        "preparedAt": datetime.now(timezone.utc).isoformat(),
        "refV3Sha256": ref_sha,
        "blocklistSha256": bl_sha,
        "source": {
            "dataset": QDAT_BENCH_REPO,
            "revision": QDAT_BENCH_REV,
            "license": "MIT / CC-BY-4.0",
            "labWavSourcePresent": lab_items_path.exists(),
        },
        "summary": {
            "items": len(items),
            "speakers": len({x["speaker"] for x in items}),
            "uniquePcmSha256": len({x["pcmSha256"] for x in items}),
            "totalDurationS": total_s,
            "totalMinutes": round(total_s / 60.0, 2),
            "totalHours": round(total_s / 3600.0, 4),
        },
        "items": items,
    }
    write_json_atomic(suite_dir / "manifest.json", manifest)
    private_vol.commit()
    return {
        "suite": "qdat-bench",
        "items": len(items),
        "minutes": manifest["summary"]["totalMinutes"],
        "hours": manifest["summary"]["totalHours"],
        "uniquePcmSha256": manifest["summary"]["uniquePcmSha256"],
        "manifestSha256": sha256_file(suite_dir / "manifest.json"),
    }


@fn(image=image, volumes=volumes, secrets=[hf_secret] if hf_secret else None, cpu=8, memory=16384, timeout=3600)
def prep_qud_alignment() -> dict[str, Any]:
    """Prepare qud-alignment (11 non-hadr, non-witr scored QUD recordings, CC-BY-4.0 eval-only)."""
    import pyarrow.parquet as pq

    private_vol.reload()
    helper, bl, ref_sha, bl_sha = _load_repo_assets()
    enforce_license_firewall(QUD_REPO, bl)

    suite_dir = Path("/private") / INPUTS_DIR / "qud-alignment"
    audio_dir = suite_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    pq_path = Path(
        f"/cache/hf/hub/datasets--QUD-Technologies--quran-alignment-benchmark/snapshots/{QUD_REV}/v1/test-00000-of-00001.parquet"
    )
    if not pq_path.exists():
        from huggingface_hub import hf_hub_download
        pq_path = Path(
            hf_hub_download(QUD_REPO, "v1/test-00000-of-00001.parquet", repo_type="dataset", revision=QUD_REV)
        )

    pf = pq.ParquetFile(pq_path)
    meta_cols = [c for c in pf.schema_arrow.names if c != "audio"]
    meta_rows = pf.read(columns=meta_cols).to_pylist()
    wanted_set = set(QUD_SCORED_IDS)
    row_indices = [i for i, r in enumerate(meta_rows) if r["id"] in wanted_set]
    if len(row_indices) != len(QUD_SCORED_IDS):
        found = {meta_rows[i]["id"] for i in row_indices}
        raise ValueError(f"QUD parquet missing scored recordings: {sorted(wanted_set - found)}")

    # Read audio row-by-row for the 11 scored recordings only
    full_table = pf.read()

    def _process_one(idx: int) -> dict[str, Any]:
        r = full_table.slice(idx, 1).to_pylist()[0]
        rid = sanitize_id(r["id"])
        raw_audio = r["audio"]["bytes"] if isinstance(r["audio"], dict) else r["audio"]
        dst_wav = audio_dir / f"{rid}.wav"
        am = normalize_wav_bytes(raw_audio, dst_wav)

        clean_s = compute_qud_clean_seconds(r.get("truth"), r.get("segments"), am["audioDurationS"])
        word_keys = parse_qud_truth_words(r.get("truth"))
        if not word_keys:
            raise ValueError(f"QUD/{rid}: no truth words extracted")
        ref_v3 = helper.words_sequence(word_keys)

        content = str(r.get("content") or "")
        noisy = bool(r.get("noisy"))
        if noisy:
            device = "noisy"
        elif "prayer" in rid or "taraweeh" in rid or content != "quran_only":
            device = "prayer"
        else:
            device = "studio"

        surahs = sorted({s for s, _, _ in word_keys})
        is_clean_single_surah = (
            device == "studio"
            and not bool(r.get("multi_surah"))
            and len(surahs) == 1
            and int(r.get("repeat_events") or 0) == 0
        )

        item: dict[str, Any] = {
            "id": rid,
            "reciter": r.get("reciter"),
            "style": r.get("style"),
            "content": content,
            "noisy": noisy,
            "multiSurah": bool(r.get("multi_surah")),
            "passages": r.get("passages"),
            "repeatEvents": int(r.get("repeat_events") or 0),
            "recitedWords": int(r.get("recited_words") or len(word_keys)),
            "device": device,
            "audio": f"audio/{rid}.wav",
            # Clean recited word duration matches sessions.ts & v2_phase5_eval.py (197.5 min).
            "durationS": clean_s,
            "audioDurationS": am["audioDurationS"],
            "sha256": am["sha256"],
            "pcmSha256": am["pcmSha256"],
            "bytes": am["bytes"],
            "sampleRate": SR,
            "channels": 1,
            "mode": "free",
            "clean": True,
            "refV3": ref_v3,
        }
        if is_clean_single_surah:
            ayahs_in = sorted({a for _, a, _ in word_keys})
            item["refSpan"] = {"surah": surahs[0], "fromAyah": ayahs_in[0], "toAyah": ayahs_in[-1]}
        return item

    with ThreadPoolExecutor(max_workers=6) as ex:
        items = list(ex.map(_process_one, row_indices))
    items.sort(key=lambda x: x["id"])

    clean_s = round(sum(x["durationS"] for x in items), 3)
    audio_s = round(sum(x["audioDurationS"] for x in items), 3)
    manifest = {
        "schema": SCHEMA,
        "suite": "qud-alignment",
        "role": "eval-only-regression",
        "preparedAt": datetime.now(timezone.utc).isoformat(),
        "refV3Sha256": ref_sha,
        "blocklistSha256": bl_sha,
        "source": {
            "dataset": QUD_REPO,
            "config": "v1",
            "revision": QUD_REV,
            "annotationLicense": "CC-BY-4.0 (eval-only; NEVER train on this source)",
            "excluded": ["afasy-baqarah", "badri-juz-tabarak", "diban-sad", "jaber-nisa", "witr-muawwidhat"],
        },
        "summary": {
            "items": len(items),
            "totalCleanDurationS": clean_s,
            "totalCleanMinutes": round(clean_s / 60.0, 2),
            "totalAudioDurationS": audio_s,
            "totalAudioMinutes": round(audio_s / 60.0, 2),
            "totalAudioHours": round(audio_s / 3600.0, 4),
            "byDevice": dict(sorted(Counter(x["device"] for x in items).items())),
        },
        "items": items,
    }
    write_json_atomic(suite_dir / "manifest.json", manifest)
    private_vol.commit()
    return {
        "suite": "qud-alignment",
        "items": len(items),
        "cleanMinutes": manifest["summary"]["totalCleanMinutes"],
        "audioMinutes": manifest["summary"]["totalAudioMinutes"],
        "audioHours": manifest["summary"]["totalAudioHours"],
        "manifestSha256": sha256_file(suite_dir / "manifest.json"),
    }


@fn(image=image, volumes=volumes, secrets=[hf_secret] if hf_secret else None, cpu=8, memory=16384, timeout=3600)
def prep_leadin_audio() -> dict[str, Any]:
    """Prepare leadin-audio (374 tlog lead-in/lead-out WAVs directly under /private/phase5-inputs/leadin-audio/)."""
    private_vol.reload()
    helper, bl, ref_sha, bl_sha = _load_repo_assets()
    enforce_license_firewall(TLOG_REPO, bl)

    lead_manifest = json.loads(Path("/repo/docs/benchmarks/leadin-v2-manifest.json").read_text(encoding="utf-8"))
    # Collect unique tlog entries and their ayahs/kind/speaker
    by_id: dict[str, dict[str, Any]] = {}
    for c in lead_manifest["clips"]:
        for role in ("lead", "follow"):
            src = c.get(role)
            if src and str(src.get("kind", "")).startswith("tlog"):
                by_id.setdefault(src["id"], {
                    "sourceId": src["id"],
                    "kind": src["kind"],
                    "ayahs": list(src["ayahs"]),
                    "speaker": src.get("speaker"),
                })

    if len(by_id) != 374:
        raise ValueError(f"expected 374 unique tlog leadin/leadout clips, got {len(by_id)}")

    suite_dir = Path("/private") / INPUTS_DIR / "leadin-audio"
    suite_dir.mkdir(parents=True, exist_ok=True)

    by_shard: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for src_id in sorted(by_id):
        shard, row_s = src_id.split(":")
        by_shard[shard].append((int(row_s), src_id))

    audio_meta: dict[str, dict[str, Any]] = {}

    def _do_shard(item: tuple[str, list[tuple[int, str]]]) -> dict[str, dict[str, Any]]:
        shard, pairs = item
        raw_map = extract_tlog_rows_from_parquet(_tlog_shard_path(shard), {r for r, _ in pairs})
        local_out: dict[str, dict[str, Any]] = {}
        for row_i, src_id in pairs:
            # decode-cli.ts + scoreboard-cli.ts expect `<shard>_<row>.wav` directly inside leadin-audio/
            wav_name = f"{shard}_{row_i}.wav"
            local_out[src_id] = normalize_wav_bytes(raw_map[row_i], suite_dir / wav_name)
        return local_out

    with ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_do_shard, sorted(by_shard.items())):
            audio_meta.update(res)

    items: list[dict[str, Any]] = []
    for src_id in sorted(by_id):
        info = by_id[src_id]
        shard, row_s = src_id.split(":")
        cid = f"{shard}_{row_s}"
        am = audio_meta[src_id]
        pairs = [(int(x.split(":")[0]), int(x.split(":")[1])) for x in info["ayahs"]]
        surah, from_a, to_a = pairs[0][0], pairs[0][1], pairs[-1][1]
        ref_v3 = helper.ayah_span(surah, from_a, to_a, include_ids=True)
        items.append({
            "id": cid,
            "sourceId": src_id,
            "kind": info["kind"],
            "speaker": info["speaker"],
            "device": "tlog",
            "audio": f"{cid}.wav",
            "durationS": am["audioDurationS"],
            "audioDurationS": am["audioDurationS"],
            "sha256": am["sha256"],
            "pcmSha256": am["pcmSha256"],
            "bytes": am["bytes"],
            "sampleRate": SR,
            "channels": 1,
            "mode": "free",
            "clean": True,
            "ayahs": info["ayahs"],
            "refSpan": {"surah": surah, "fromAyah": from_a, "toAyah": to_a},
            "refV3": ref_v3,
        })

    total_s = round(sum(x["durationS"] for x in items), 3)
    manifest = {
        "schema": SCHEMA,
        "suite": "leadin-audio",
        "role": "frozen-scoreboard-input",
        "preparedAt": datetime.now(timezone.utc).isoformat(),
        "refV3Sha256": ref_sha,
        "blocklistSha256": bl_sha,
        "source": {
            "manifest": "docs/benchmarks/leadin-v2-manifest.json",
            "dataset": TLOG_REPO,
            "revision": TLOG_REV,
            "license": "CC-BY-4.0",
        },
        "summary": {
            "items": len(items),
            "totalDurationS": total_s,
            "totalMinutes": round(total_s / 60.0, 2),
            "totalHours": round(total_s / 3600.0, 4),
        },
        "items": items,
    }
    write_json_atomic(suite_dir / "manifest.json", manifest)
    private_vol.commit()
    return {
        "suite": "leadin-audio",
        "items": len(items),
        "minutes": manifest["summary"]["totalMinutes"],
        "hours": manifest["summary"]["totalHours"],
        "manifestSha256": sha256_file(suite_dir / "manifest.json"),
    }


@fn(image=image, volumes=volumes, cpu=8, memory=16384, timeout=3600)
def prep_gold_dev() -> dict[str, Any]:
    """Prepare gold-dev (Phase 2 dev set): clean /help/v1 train clips strictly speaker-disjoint from gold-per-v1 & help eval."""
    private_vol.reload()
    helper, bl, ref_sha, bl_sha = _load_repo_assets()

    gold_doc = json.loads(Path("/repo/docs/benchmarks/gold-per-v1.json").read_text(encoding="utf-8"))
    gold_help_ids = {r["id"] for r in gold_doc["slices"]["gold"] if r["source"] != "tlog-bucket-review"}
    gold_help_speakers = {r["speaker"] for r in gold_doc["slices"]["gold"] if r["source"] != "tlog-bucket-review"}
    blocked_help_speakers = set(bl["helpV1Eval"]["speakersAll"]) | gold_help_speakers
    blocked_help_clips = set(bl["helpV1Eval"]["clipIdsAll"]) | gold_help_ids

    labels = [json.loads(line) for line in Path("/help/labels.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    selected = [
        l for l in labels
        if l.get("split") == "train"
        and l.get("kind") == "none"
        and l["id"] not in blocked_help_clips
        and l.get("speaker") not in blocked_help_speakers
    ]
    selected.sort(key=lambda x: x["id"])
    if not selected:
        raise ValueError("no eligible clean help-train clips found for gold-dev")

    suite_dir = Path("/private") / INPUTS_DIR / "gold-dev"
    audio_dir = suite_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    def _do_one(l: dict) -> dict[str, Any]:
        cid = sanitize_id(l["id"])
        src = Path("/help") / l["wav"]
        if not src.exists():
            raise FileNotFoundError(f"missing help wav for gold-dev: {src}")
        am = normalize_wav_file(src, audio_dir / f"{cid}.wav")
        pairs = [(int(x.split(":")[0]), int(x.split(":")[1])) for x in l["ayahs"]]
        surah, from_a, to_a = pairs[0][0], pairs[0][1], pairs[-1][1]
        ref_v3 = helper.ayah_span(surah, from_a, to_a, include_ids=True)
        return {
            "id": cid,
            "source": "help-train-clean",
            "device": l.get("device") or "unknown",
            "speaker": l["speaker"],
            "helpSplit": "train",
            "audio": f"audio/{cid}.wav",
            "durationS": am["audioDurationS"],
            "audioDurationS": am["audioDurationS"],
            "sha256": am["sha256"],
            "pcmSha256": am["pcmSha256"],
            "bytes": am["bytes"],
            "sampleRate": SR,
            "channels": 1,
            "mode": "free",
            "clean": True,
            "ayahs": l["ayahs"],
            "refSpan": {"surah": surah, "fromAyah": from_a, "toAyah": to_a},
            "refV3": ref_v3,
        }

    with ThreadPoolExecutor(max_workers=8) as ex:
        items = list(ex.map(_do_one, selected))

    # Double-check zero overlap with any frozen holdout clip or speaker
    assert not ({x["id"] for x in items} & blocked_help_clips)
    assert not ({x["speaker"] for x in items} & blocked_help_speakers)

    total_s = round(sum(x["durationS"] for x in items), 3)
    by_device = dict(sorted(Counter(x["device"] for x in items).items()))
    manifest = {
        "schema": SCHEMA,
        "suite": "gold-dev",
        "role": "phase2-dev",
        "preparedAt": datetime.now(timezone.utc).isoformat(),
        "refV3Sha256": ref_sha,
        "blocklistSha256": bl_sha,
        "partitionRule": "Clean /help/v1 train clips strictly speaker-disjoint from both gold-per-v1 (233 frozen) and /help/v1 eval (30 frozen speakers).",
        "summary": {
            "items": len(items),
            "speakers": len({x["speaker"] for x in items}),
            "totalDurationS": total_s,
            "totalMinutes": round(total_s / 60.0, 2),
            "totalHours": round(total_s / 3600.0, 4),
            "byDevice": by_device,
        },
        "items": items,
    }
    write_json_atomic(suite_dir / "manifest.json", manifest)
    private_vol.commit()
    return {
        "suite": "gold-dev",
        "items": len(items),
        "speakers": manifest["summary"]["speakers"],
        "minutes": manifest["summary"]["totalMinutes"],
        "hours": manifest["summary"]["totalHours"],
        "byDevice": by_device,
        "manifestSha256": sha256_file(suite_dir / "manifest.json"),
    }


@fn(image=image, volumes=volumes, cpu=8, memory=16384, timeout=3600)
def prep_lab_practice() -> dict[str, Any]:
    """Prepare lab-practice (Phase 2 dev set): 100 practice sessions x studio/phone = 200 WAVs, zero exam leak."""
    private_vol.reload()
    helper, bl, ref_sha, bl_sha = _load_repo_assets()

    practice_read_ids = {int(r["readId"]) for r in bl["namedReciters"]["labV1"] if r["split"] == "practice"}
    exam_read_ids = {int(r["readId"]) for r in bl["namedReciters"]["labV1"] if r["split"] == "exam"}
    if len(practice_read_ids) != 16 or len(exam_read_ids) != 16 or (practice_read_ids & exam_read_ids):
        raise ValueError("corrupt labV1 split in blocklist")

    lab_root = Path("/lab/data/lab-v1.5")
    lab_manifest = json.loads((lab_root / "manifest-v1.json").read_text(encoding="utf-8"))
    sessions = [s for s in lab_manifest["sessions"] if s.get("split") == "practice"]
    if not sessions:
        # Fallback: identify practice sessions by id prefix (`-p`) and speaker readId
        sessions = [s for s in lab_manifest["sessions"] if "-p" in s["id"]]
    if len(sessions) != 100:
        raise ValueError(f"expected 100 lab-practice sessions in lab-v1.5, got {len(sessions)}")

    # Verify zero exam reciters
    for s in sessions:
        read_id = s.get("readId") or (s.get("meta") or {}).get("readId")
        if read_id is not None and int(read_id) in exam_read_ids:
            raise ValueError(f"exam reciter leaked into lab-practice: {s['id']} readId={read_id}")
        if "-e" in s["id"] and "-p" not in s["id"]:
            raise ValueError(f"exam session leaked into lab-practice: {s['id']}")

    suite_dir = Path("/private") / INPUTS_DIR / "lab-practice"
    audio_dir = suite_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[dict, str]] = [(s, dev) for s in sessions for dev in ("studio", "phone")]

    def _do_one(pair: tuple[dict, str]) -> dict[str, Any]:
        s, device = pair
        sid = s["id"]
        src_wav = lab_root / "sessions" / f"{sid}.{device}.wav"
        if not src_wav.exists():
            raise FileNotFoundError(f"missing lab-practice wav: {src_wav}")
        item_id = sanitize_id(f"{sid}.{device}")
        am = normalize_wav_file(src_wav, audio_dir / f"{item_id}.wav")

        # Build ref-v3 canonical + waqf target from session truth words (or session JSON)
        sess_json_path = lab_root / "sessions" / f"{sid}.json"
        sess_doc = json.loads(sess_json_path.read_text(encoding="utf-8")) if sess_json_path.exists() else s
        words = sess_doc.get("words") or []
        word_keys: list[tuple[int, int, int]] = []
        for w in words:
            at = w.get("at")
            if isinstance(at, dict):
                word_keys.append((int(at["surah"]), int(at["ayah"]), int(at["word"])))
        if not word_keys:
            raise ValueError(f"lab-practice/{sid}: no truth words found")
        ref_v3 = helper.words_sequence(word_keys)
        events = sess_doc.get("events") or []
        return {
            "id": item_id,
            "sessionId": sid,
            "split": "practice",
            "speaker": sess_doc.get("speaker") or s.get("speaker"),
            "device": device,
            "audio": f"audio/{item_id}.wav",
            "durationS": am["audioDurationS"],
            "audioDurationS": am["audioDurationS"],
            "sha256": am["sha256"],
            "pcmSha256": am["pcmSha256"],
            "bytes": am["bytes"],
            "sampleRate": SR,
            "channels": 1,
            "mode": "free",
            "clean": len(events) == 0,
            "plantedMistakes": len(events),
            "refV3": ref_v3,
        }

    with ThreadPoolExecutor(max_workers=8) as ex:
        items = list(ex.map(_do_one, jobs))
    items.sort(key=lambda x: x["id"])

    total_s = round(sum(x["durationS"] for x in items), 3)
    studio_s = round(sum(x["durationS"] for x in items if x["device"] == "studio"), 3)
    manifest = {
        "schema": SCHEMA,
        "suite": "lab-practice",
        "role": "phase2-dev",
        "preparedAt": datetime.now(timezone.utc).isoformat(),
        "refV3Sha256": ref_sha,
        "blocklistSha256": bl_sha,
        "source": {"volume": "tilawa-lab", "dataset": "lab-v1.5", "split": "practice"},
        "summary": {
            "sessions": len(sessions),
            "items": len(items),
            "studioMinutes": round(studio_s / 60.0, 2),
            "totalDurationS": total_s,
            "totalMinutes": round(total_s / 60.0, 2),
            "totalHours": round(total_s / 3600.0, 4),
            "plantedMistakesPerChannel": sum(x["plantedMistakes"] for x in items if x["device"] == "studio"),
            "byDevice": dict(sorted(Counter(x["device"] for x in items).items())),
        },
        "items": items,
    }
    write_json_atomic(suite_dir / "manifest.json", manifest)
    private_vol.commit()
    return {
        "suite": "lab-practice",
        "sessions": len(sessions),
        "items": len(items),
        "studioMinutes": manifest["summary"]["studioMinutes"],
        "totalHours": manifest["summary"]["totalHours"],
        "manifestSha256": sha256_file(suite_dir / "manifest.json"),
    }


@fn(image=image, volumes=volumes, cpu=4, memory=8192, timeout=1800)
def verify_phase5_inputs(suites: list[str]) -> dict[str, Any]:
    """Verify every prepared suite under /private/phase5-inputs/ + validate directly via modal/v2_phase5_eval.py loader."""
    private_vol.reload()
    sys.path.insert(0, "/repo/modal")
    sys.path.insert(0, "/repo/tools")
    import v2_phase5_eval as p5

    helper, bl, ref_sha, bl_sha = _load_repo_assets()
    root = Path("/private") / INPUTS_DIR
    report: dict[str, Any] = {
        "schema": INDEX_SCHEMA,
        "verifiedAt": datetime.now(timezone.utc).isoformat(),
        "refV3Sha256": ref_sha,
        "blocklistSha256": bl_sha,
        "suites": {},
        "phase5LoaderChecks": {},
    }

    # 1. Verify every suite manifest, every WAV header, every SHA-256, and every ref-v3 token ID sequence
    for suite in suites:
        sdir = root / suite
        mpath = sdir / "manifest.json"
        if not mpath.exists():
            raise FileNotFoundError(f"missing manifest: {mpath}")
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        if manifest.get("schema") != SCHEMA or manifest.get("suite") != suite:
            raise ValueError(f"{suite}: invalid schema/suite")

        items = manifest["items"]
        seen_ids: set[str] = set()
        wav_bytes_total = 0
        audio_s_total = 0.0
        clean_s_total = 0.0

        def _check_item(it: dict) -> tuple[int, float, float]:
            iid = it["id"]
            if not SAFE_ID.match(iid):
                raise ValueError(f"{suite}: unsafe id {iid!r}")
            wav = (sdir / it["audio"]).resolve()
            if not wav.is_relative_to(sdir.resolve()) or not wav.is_file():
                raise FileNotFoundError(f"{suite}/{iid}: missing wav {it['audio']}")
            am = inspect_wav(wav)
            if am["sha256"] != it["sha256"]:
                raise ValueError(f"{suite}/{iid}: sha256 mismatch")
            if it.get("pcmSha256") and am["pcmSha256"] != it["pcmSha256"]:
                raise ValueError(f"{suite}/{iid}: pcmSha256 mismatch")
            if abs(am["audioDurationS"] - it["audioDurationS"]) > 0.05:
                raise ValueError(f"{suite}/{iid}: audioDurationS mismatch")
            rv3 = it["refV3"]
            if rv3.get("version") != "ref-v3" or rv3.get("inventory") != "tilawa-atomic-v3":
                raise ValueError(f"{suite}/{iid}: invalid refV3 header")
            if not rv3.get("canonicalIds") or any(not (1 <= t <= 36) for t in rv3["canonicalIds"]):
                raise ValueError(f"{suite}/{iid}: invalid canonicalIds")
            if any(a == b for a, b in zip(rv3["canonicalIds"], rv3["canonicalIds"][1:])):
                raise ValueError(f"{suite}/{iid}: consecutive duplicate canonicalIds")
            waqf_ids = rv3.get("waqfIds") or []
            if not waqf_ids or any(not w or any(not (1 <= t <= 36) for t in w) for w in waqf_ids):
                raise ValueError(f"{suite}/{iid}: invalid waqfIds")
            if "asSaid" in it:
                helper.encode(it["asSaid"])
            if "refSpan" in it:
                sp = it["refSpan"]
                p5.ref_phonemes(helper.doc, sp)
            return am["bytes"], am["audioDurationS"], float(it["durationS"])

        for it in items:
            if it["id"] in seen_ids:
                raise ValueError(f"{suite}: duplicate id {it['id']!r}")
            seen_ids.add(it["id"])

        with ThreadPoolExecutor(max_workers=8) as ex:
            for b, aud_s, cln_s in ex.map(_check_item, items):
                wav_bytes_total += b
                audio_s_total += aud_s
                clean_s_total += cln_s

        report["suites"][suite] = {
            "role": manifest.get("role"),
            "items": len(items),
            "durationMinutes": round(clean_s_total / 60.0, 2),
            "audioMinutes": round(audio_s_total / 60.0, 2),
            "audioHours": round(audio_s_total / 3600.0, 4),
            "totalWavMB": round(wav_bytes_total / 1e6, 2),
            "manifestSha256": sha256_file(mpath),
            "corruptFiles": 0,
            "missingFiles": 0,
            "verified": True,
        }

    # 2. Directly invoke modal/v2_phase5_eval.py's own loader & check_expected (NO model inference!)
    # Use .resolve() because Modal mounts /private as a symlink to /__modal/volumes/<vol-id>
    # while v2_phase5_eval._suite_jobs calls audio.relative_to(DATA) on p0.within()'s resolved path.
    p5.DATA = Path("/private").resolve()
    for s in ("gold-per-v1", "zaibihassan", "qdat-bench", "qud-alignment"):
        if s not in suites:
            continue
        jobs = p5._suite_jobs(s)
        checked = p5.check_expected(s, jobs)
        report["phase5LoaderChecks"][s] = {"status": "ready", **checked}

    if "leadin-audio" in suites:
        leadin_dir = root / "leadin-audio"
        wavs = sorted(p.name for p in leadin_dir.glob("*.wav"))
        if len(wavs) != 374:
            raise ValueError(f"leadin-audio: expected 374 top-level WAVs for decode-cli, found {len(wavs)}")
        report["phase5LoaderChecks"]["scoreboard:leadin-audio"] = {"status": "ready", "topLevelWavs": len(wavs)}

    write_json_atomic(root / "index.json", report)
    private_vol.commit()
    return report


BUILDERS = {
    "gold-per-v1": prep_gold_per_v1,
    "zaibihassan": prep_zaibihassan,
    "qdat-bench": prep_qdat_bench,
    "qud-alignment": prep_qud_alignment,
    "leadin-audio": prep_leadin_audio,
    "gold-dev": prep_gold_dev,
    "lab-practice": prep_lab_practice,
}


def _modal_main(suites: str = ",".join(ALL_SUITES), verify_only: bool = False) -> None:
    chosen = [s.strip() for s in suites.split(",") if s.strip()]
    unknown = [s for s in chosen if s not in BUILDERS]
    if not chosen or unknown:
        raise SystemExit(f"unknown suites {unknown}; expected subset of {','.join(ALL_SUITES)}")
    if not verify_only:
        handles = {s: BUILDERS[s].spawn() for s in chosen}
        results = {s: h.get() for s, h in handles.items()}
        print("Prepared suites:", json.dumps(results, indent=2, ensure_ascii=False), flush=True)
    report = verify_phase5_inputs.remote(chosen)
    print("Verification report:", json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if app is not None:
    main = app.local_entrypoint()(_modal_main)
