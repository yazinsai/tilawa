"""Clean-room raw-source parsing, normalization, riwaya filtering, and word-boundary slicing for Tilawa v6.

Zero imports from legacy v2/v3 ingestion pipelines, zero legacy manifests, zero legacy aligners.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any

import numpy as np


SR = 16000

NON_HAFS_KEYWORDS = (
    "warsh",
    "qaloon",
    "qalun",
    "douri",
    "duri",
    "sosi",
    "susi",
    "khalaf",
    "bazzi",
    "qunbul",
    "shuba",
    "shubah",
    "shu'bah",
    "kisai",
    "kisa'i",
    "hisham",
    "dhakwan",
    "jamaz",
    "ruways",
    "rawh",
    "idris",
    "ishaq",
    "abu al-harith",
    "ibn amir",
    "ibn kathir",
    "abu amr",
    "hamza",
    "yaqub",
    "ورش",
    "قالون",
    "الدوري",
    "السوسي",
    "شعبة",
    "خلف",
    "البزي",
    "قنبل",
    "الكسائي",
    "هشام",
    "ابن ذكوان",
    "يعقوب",
    "حمزة",
    "أبو جعفر",
    "أبو عمرو",
    "ابن كثير",
    "ابن عامر",
)

_ARABIC_MARKS_RE = re.compile(
    r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640\u08D3-\u08FF\u200C-\u200F\uFEFF]"
)
_NON_ARABIC_LETTERS_RE = re.compile(r"[^\u0621-\u063A\u0641-\u064A\s]+")
_TLOG_PATH_RE = re.compile(r"(?:.*/)?(\d+)_(\d+)_([^/.]+)\.\w+$")
_ZAIBI_VERSE_RE = re.compile(r"(?:^|/)Verses/(\d{3})/(\d{3})(\d{3})\.opus$")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def pcm16_bytes(wav: np.ndarray) -> bytes:
    """Exact PCM16 quantization matching frozen holdout hash producer (`v2_corpus_manifest.py:453`: rint(wav * 32768))."""
    x = np.asarray(wav, dtype=np.float32)
    return np.clip(np.rint(x * 32768.0), -32768, 32767).astype("<i2").tobytes()


def pcm_sha256(wav: np.ndarray) -> str:
    return sha256_bytes(pcm16_bytes(wav))


def pcm_sha256_32767(wav: np.ndarray) -> str:
    """Legacy x32767 variant checked alongside exact x32768 for belt-and-suspenders firewall matching."""
    x = np.clip(np.asarray(wav, dtype=np.float32), -1.0, 1.0)
    return sha256_bytes(np.round(x * 32767.0).astype("<i2").tobytes())


def is_non_hafs_name(name: str) -> bool:
    s = (name or "").strip().lower()
    if not s:
        return False
    return any(kw in s for kw in NON_HAFS_KEYWORDS)


def normalize_arabic(text: str) -> str:
    """Normalize Arabic Quranic text (Uthmani or Imlaey) for strict verbatim word matching."""
    if not text:
        return ""
    s = text.replace("\u0671", "\u0627")  # alef wasla -> alef
    s = _ARABIC_MARKS_RE.sub("", s)
    s = (
        s.replace("\u0622", "\u0627")  # آ -> ا
        .replace("\u0623", "\u0627")  # أ -> ا
        .replace("\u0625", "\u0627")  # إ -> ا
        .replace("\u0624", "\u0648")  # ؤ -> و
        .replace("\u0626", "\u064A")  # ئ -> ي
        .replace("\u0649", "\u064A")  # ى -> ي
        .replace("\u0629", "\u0647")  # ة -> ه
    )
    s = _NON_ARABIC_LETTERS_RE.sub(" ", s)
    return " ".join(s.split())


def parse_tlog_audio_path(path: str) -> tuple[int, int, str] | None:
    """Extract `(surah, ayah, speaker_id)` directly from raw `tarteel-ai/tlog` audio filename."""
    if not path:
        return None
    m = _TLOG_PATH_RE.search(path)
    if not m:
        return None
    surah, ayah, speaker = int(m.group(1)), int(m.group(2)), m.group(3)
    if not (1 <= surah <= 114) or ayah < 1 or not speaker:
        return None
    return surah, ayah, speaker


def parse_zaibihassan_rel(rel: str) -> tuple[int, int] | None:
    """Extract `(surah, ayah)` directly from `zaibihassan` archive relative path."""
    m = _ZAIBI_VERSE_RE.search(rel or "")
    if not m:
        return None
    s_dir, s_file, ayah = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if s_dir != s_file or not (1 <= s_dir <= 114) or ayah < 1:
        return None
    return s_dir, ayah


def ctc_min_frames(ids: list[int]) -> int:
    """Minimum CTC time steps required to emit `ids` (`len(ids) + adjacent_identical_pairs`)."""
    if not ids:
        return 0
    adj = sum(1 for a, b in zip(ids, ids[1:]) if a == b)
    return len(ids) + adj


def group_words_under_limit(
    word_spans_samples: list[tuple[int, int]],
    *,
    max_samples: int = int(29.5 * SR),
) -> list[tuple[int, int]] | None:
    """Partition contiguous word sample spans `(start_samp, end_samp)` into <=29.5s word-aligned groups."""
    if not word_spans_samples:
        return None
    groups: list[tuple[int, int]] = []
    start = 0
    n = len(word_spans_samples)
    while start < n:
        last = start
        while last + 1 < n and word_spans_samples[last + 1][1] - word_spans_samples[start][0] <= max_samples:
            last += 1
        if word_spans_samples[last][1] - word_spans_samples[start][0] > max_samples:
            return None
        groups.append((start, last))
        start = last + 1
    return groups


def pause_split_long_wave(
    wav: np.ndarray,
    *,
    sr: int = SR,
    max_chunk_s: float = 28.0,
    min_chunk_s: float = 6.0,
) -> list[tuple[int, int]]:
    """Split a long waveform (>max_chunk_s) at lowest-energy pause frames for bounded aligner inference."""
    n = len(wav)
    max_samp = int(max_chunk_s * sr)
    if n <= max_samp:
        return [(0, n)]
    win = int(0.05 * sr)
    hop = int(0.02 * sr)
    n_frames = max(1, (n - win) // hop + 1)
    energy = np.empty(n_frames, dtype=np.float32)
    for i in range(n_frames):
        seg = wav[i * hop : i * hop + win]
        energy[i] = float(np.mean(seg * seg))

    parts: list[tuple[int, int]] = []
    cur = 0
    min_samp = int(min_chunk_s * sr)
    while cur < n:
        if n - cur <= max_samp:
            parts.append((cur, n))
            break
        lo_f = min(n_frames - 1, (cur + min_samp) // hop)
        hi_f = min(n_frames - 1, (cur + max_samp) // hop)
        if hi_f <= lo_f:
            cut = min(n, cur + max_samp)
        else:
            best_f = lo_f + int(np.argmin(energy[lo_f : hi_f + 1]))
            cut = min(n, max(cur + min_samp, best_f * hop + win // 2))
        parts.append((cur, cut))
        cur = cut
    return parts


class RefV6CleanIndex:
    """Clean-room `ref-v6-45.json` index with verbatim Tanzil Uthmani + optional Imlaey lookup."""

    def __init__(self, path: Path, *, load_imlaey: bool = True) -> None:
        raw = json.loads(path.read_text("utf-8"))
        self.inventory_id = raw["inventory"]["id"]
        self.vocab_size = int(raw["inventory"]["size"])
        self.code_to_id = {v["code"]: int(v["id"]) for v in raw["inventory"]["vocab"]}
        self.qal_ids = {self.code_to_id[c] for c in ("Q", "T", "B", "J", "D") if c in self.code_to_id}
        self.by_word: dict[tuple[int, int, int], dict[str, Any]] = {}
        self.by_ayah_words: dict[tuple[int, int], list[list[int]]] = {}
        self.by_ayah_norm_words: dict[tuple[int, int], list[str]] = {}
        self._text_matches: dict[str, list[tuple[int, int]]] = {}

        for ay in raw["ayahs"]:
            s, a = int(ay["s"]), int(ay["a"])
            p = ay["p"]
            o = ay["o"]
            holds = ay["holds"]
            waqf = ay["waqf"]
            words = ay["w"]
            n_words = len(words)
            cws = []
            norm_ws = []
            for wi in range(n_words):
                st = o[wi]
                en = o[wi + 1] if wi + 1 < n_words else len(p)
                seg = p[st:en]
                ids = [self.code_to_id[ch] for ch in seg]
                waqf_forms = waqf[wi] if wi < len(waqf) else []
                waqf_ids = [self.code_to_id[ch] for ch in waqf_forms[0]] if waqf_forms else ids
                self.by_word[(s, a, wi)] = {
                    "ids": ids,
                    "waqf_ids": waqf_ids,
                    "gem": [int(c) for c in holds["gem"][st:en]],
                    "nasal": [int(c) for c in holds["nasal"][st:en]],
                    "madd": [int(c) for c in holds["madd"][st:en]],
                    "qalqalah_ctx": [int(c) for c in holds["qalqalah_ctx"][st:en]],
                }
                cws.append([s, a, wi])
                norm_ws.append(normalize_arabic(words[wi]))
            self.by_ayah_words[(s, a)] = cws
            self.by_ayah_norm_words[(s, a)] = norm_ws
            key_u = normalize_arabic(" ".join(words))
            if key_u:
                self._text_matches.setdefault(key_u, []).append((s, a))

        if load_imlaey:
            try:
                from quran_transcript import Aya

                for s, a in list(self.by_ayah_words.keys()):
                    im = normalize_arabic(Aya(s, a).get().imlaey)
                    if im:
                        lst = self._text_matches.setdefault(im, [])
                        if (s, a) not in lst:
                            lst.append((s, a))
            except Exception:
                pass

    def resolve_unique_text(self, text: str) -> tuple[int, int] | None:
        norm = normalize_arabic(text)
        if not norm:
            return None
        hits = self._text_matches.get(norm)
        if hits and len(hits) == 1:
            return hits[0]
        return None

    def resolve_ayah(self, surah: int, ayah: int, ayah_end: int | None = None) -> list[list[int]] | None:
        ae = ayah if ayah_end is None else ayah_end
        if ae < ayah:
            return None
        out: list[list[int]] = []
        for a in range(ayah, ae + 1):
            ws = self.by_ayah_words.get((surah, a))
            if not ws:
                return None
            out.extend(ws)
        return out or None

    def resolve_subspan(self, surah: int, ayah_start: int, ayah_end: int, uthmani_text: str) -> list[list[int]] | None:
        """Verify verbatim Uthmani subspan uniquely against Tanzil words in `(surah, ayah_start..ayah_end)`."""
        if ayah_end < ayah_start:
            return None
        all_keys: list[list[int]] = []
        all_norm: list[str] = []
        for a in range(ayah_start, ayah_end + 1):
            ws = self.by_ayah_words.get((surah, a))
            nws = self.by_ayah_norm_words.get((surah, a))
            if not ws or not nws:
                return None
            all_keys.extend(ws)
            all_norm.extend(nws)
        wanted = [normalize_arabic(tok) for tok in (uthmani_text or "").split()]
        wanted = [w for w in wanted if w]
        if not wanted or len(wanted) > len(all_norm):
            return None
        starts = [i for i in range(len(all_norm) - len(wanted) + 1) if all_norm[i : i + len(wanted)] == wanted]
        if len(starts) != 1:
            return None
        st = starts[0]
        return all_keys[st : st + len(wanted)]

    def encode_words(self, canonical_words: list[list[int]], waqf_final: bool) -> dict[str, Any] | None:
        if not canonical_words:
            return None
        ids: list[int] = []
        gem: list[int] = []
        nasal: list[int] = []
        madd: list[int] = []
        qalqalah_ctx: list[int] = []
        word_token_spans: list[list[int]] = []
        for idx, cw in enumerate(canonical_words):
            key = (int(cw[0]), int(cw[1]), int(cw[2]))
            info = self.by_word.get(key)
            if info is None:
                return None
            st = len(ids)
            is_last = idx == len(canonical_words) - 1
            use_waqf = is_last and waqf_final
            w_ids = info["waqf_ids"] if use_waqf else info["ids"]
            ids.extend(w_ids)
            n = len(w_ids)
            w_gem = info["gem"][:n] + [0] * max(0, n - len(info["gem"]))
            w_nasal = info["nasal"][:n] + [0] * max(0, n - len(info["nasal"]))
            w_madd = info["madd"][:n] + [0] * max(0, n - len(info["madd"]))
            if use_waqf:
                if n > 0:
                    w_nasal[-1] = 0
                w_qal = [1 if tid in self.qal_ids else 0 for tid in w_ids]
            else:
                w_qal = info["qalqalah_ctx"][:n] + [0] * max(0, n - len(info["qalqalah_ctx"]))
            gem.extend(w_gem)
            nasal.extend(w_nasal)
            madd.extend(w_madd)
            qalqalah_ctx.extend(w_qal)
            word_token_spans.append([st, len(ids)])
        if not ids:
            return None
        return {
            "ids": ids,
            "gem": gem,
            "nasal": nasal,
            "madd": madd,
            "qalqalah_ctx": qalqalah_ctx,
            "word_token_spans": word_token_spans,
        }
