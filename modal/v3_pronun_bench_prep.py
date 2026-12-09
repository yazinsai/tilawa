"""Build `pronun-bench-v3-{dev,eval}` under tilawa-private-eval:/phase5-inputs/ (spec: docs/benchmarks/pronun-bench-v3.md).

CPU only, no model inference. Sources, by split (`tools/v3_pronun_bench.py` SOURCES):
  dev:  lab-practice post-pause onset excerpts, /help/v1 train learner mistakes (speakers off every frozen holdout)
  eval: lab-exam post-pause onset excerpts, /help/v1 eval learner mistakes, qdat-bench as-said makharij/harakat
        mistakes, gold-per-v1 tlog clips as extra clean controls
Each split also gets `synthetic-plan.json`: ref-v3 sites for phone-level edits (makharij, harakat, shadda, madd, ghunna,
tafkheem, qalqalah) that the E3+++ renderer turns into audio once it has phone alignments.

    python3 modal/v3_pronun_bench_prep.py --dry-run [--out plan.json]   # local: plan + firewall check, no volumes
    modal run modal/v3_pronun_bench_prep.py                             # build dev + eval, then verify both
    modal run modal/v3_pronun_bench_prep.py --splits dev
    modal run modal/v3_pronun_bench_prep.py --verify-only

The eval split is frozen: a build refuses to overwrite an existing eval manifest.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import heapq
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Iterator
import wave

try:
    import modal
    if not hasattr(modal, "App"):  # repo modal/ shadows SDK when invoked from root
        modal = None
except ImportError:
    modal = None

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT / "tools"), "/repo/tools"):
    if p not in sys.path:
        sys.path.insert(0, p)

from v3_pronun_bench import (  # noqa: E402
    LEARNER, MAKHARIJ_PAIRS, MADD_CLASSES, MANIFEST_SCHEMA, SHORT_VOWELS, SUBTYPES, Case, Category, edit_distance,
    frozen_holdout_ids, parse_case, phones, validate,
)

BENCH = {"dev": "pronun-bench-v3-dev", "eval": "pronun-bench-v3-eval"}
LAB_SPLIT = {"dev": "practice", "eval": "exam"}
INPUTS_DIR = "phase5-inputs"
SR = 16_000
PAUSE_S = 0.25  # PLAN-v3.md §2: a silence of 250 ms or more is a pause
MAX_CONSONANTS = 2  # a short post-pause word: قُلْ, إِذْ, إِذَا, عَن
MIN_ERRORS_PER_CATEGORY = 60  # synthetic sites per category per split, spread evenly over its subtypes
MAX_PAIRS_PER_SUBTYPE = 200  # post-pause pairs per split and subtype
UPSTREAM = {
    "lab": "tilawa-lab/lab-v1.5 (mp3quran Hafs murattal, eval-only)",
    "help": "tilawa-help /help/v1 (consented)",
    "qdat": "obadx/qdat_bench@8003b22ece41b26ea65e0dd71843e5943686a4fa",
    "tlog": "tarteel-ai/tlog@9fe4f7e6d1b372c2c11157d6d2f0f91ca344eb51",
}
# /help/v1 checker classes (tools/help_import.py TAJWEED, LIGHT_EMPHATIC, vowel) -> bench category and subtype.
HELP_CLASSES = {
    "missing_shadda": (Category.SHADDA, "dropped"),
    "madd_natural": (Category.MADD, "shortened:tabii"),
    "consonant_sad_sin": (Category.TAFKHEEM, "lightened"),
    "consonant_ta_ta": (Category.TAFKHEEM, "lightened"),
    "consonant_dad_dal": (Category.TAFKHEEM, "lightened"),
    "consonant_qaf_kaf": (Category.TAFKHEEM, "lightened"),
    "short_vowel": (Category.HARAKAT, LEARNER),
}


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def safe(text: str) -> str:
    return "".join(ch if ch.isascii() and (ch.isalnum() or ch in "_.-") else "_" for ch in text)


class Ref:
    """ref-v3 words with their per-char aux labels."""

    def __init__(self, doc: dict[str, Any]):
        if doc.get("version") != "ref-v3" or doc.get("license") != "MIT":
            raise ValueError("expected clean-room MIT ref-v3.json")
        self.by_sa = {(int(a["s"]), int(a["a"])): a for a in doc["ayahs"]}
        self.consonants = frozenset(v["char"] for v in doc["inventory"]["vocab"] if v["category"] == "consonant")

    def word(self, s: int, a: int, w: int) -> tuple[str, dict[str, str]]:
        rec = self.by_sa[(s, a)]
        o = rec["o"]
        lo, hi = o[w - 1], (o[w] - 1 if w < len(o) else len(rec["p"]))
        return rec["p"][lo:hi], {k: v[lo:hi] for k, v in rec["aux"].items()}

    def words(self, s: int, a: int) -> int:
        return len(self.by_sa[(s, a)]["o"])

    def next_word(self, s: int, a: int, w: int) -> tuple[int, int, int] | None:
        if w < self.words(s, a):
            return (s, a, w + 1)
        return (s, a + 1, 1) if (s, a + 1) in self.by_sa else None

    def ayah_text(self, s: int, a: int) -> str:
        return self.by_sa[(s, a)]["p"]


# ---------------------------------------------------------------------------------------------------------------------
# Synthetic site plan (pure)
# ---------------------------------------------------------------------------------------------------------------------

CONFUSABLE: dict[str, list[str]] = defaultdict(list)
for _pair in sorted(MAKHARIJ_PAIRS):
    CONFUSABLE[_pair[0]].append(_pair[2])


VOWELS = SHORT_VOWELS + "AIU"


def no_runs(s: str) -> bool:
    return all(a != b for a, b in zip(s, s[1:]))


def word_sites(ph: str, aux: dict[str, str], consonants: frozenset[str]) -> Iterator[tuple[int, Category, str, str]]:
    """Every (position, category, subtype, as-said) edit one ref-v3 word supports."""
    for i, ch in enumerate(ph):
        if ch in consonants:
            for y in CONFUSABLE.get(ch, []):
                said = ph[:i] + y + ph[i + 1:]
                if no_runs(said):
                    yield i, Category.MAKHARIJ, f"{ch}>{y}", said
            if aux["gem"][i] == "1":
                yield i, Category.SHADDA, "dropped", ph
            elif i and ph[i - 1] in VOWELS:  # gemination is only plausible after a vowel
                yield i, Category.SHADDA, "added", ph
            if aux["ghunna"][i] == "2":  # held ghunna: said with none, or nasal but not held
                yield i, Category.GHUNNA, "missing", ph
                yield i, Category.GHUNNA, "shortened", ph
            if aux["tafkheem"][i] == "2":
                yield i, Category.TAFKHEEM, "lightened", ph
            elif ch in "رل" and aux["tafkheem"][i] == "0":
                yield i, Category.TAFKHEEM, "heavied", ph
            if (q := aux["qalqalah"][i]) in "12":
                yield i, Category.QALQALAH, ("missing:sughra", "missing:kubra")[int(q) - 1], ph
        if ch in SHORT_VOWELS:
            for y in SHORT_VOWELS:
                said = ph[:i] + y + ph[i + 1:]
                if y != ch and no_runs(said):
                    yield i, Category.HARAKAT, f"swap:{ch}>{y}", said
            said = ph[:i] + ph[i + 1:]
            if said and no_runs(said):
                yield i, Category.HARAKAT, f"drop:{ch}", said
        if (m := aux["madd"][i]) in "12345":
            for d in ("shortened", "overheld"):
                yield i, Category.MADD, f"{d}:{MADD_CLASSES[int(m) - 1]}", ph


def plan_synthetic(ref: Ref, pools: dict[str, set[tuple[int, int]]]) -> list[dict[str, Any]]:
    """Error + same-clip control rows for each sampled site. Sampling is a stable hash order, so reruns agree.
    Dev donors are lab-practice reciters and eval donors lab-exam reciters; the renderer picks the donor clip."""
    quota = {cat: math.ceil(MIN_ERRORS_PER_CATEGORY / len(SUBTYPES[cat])) for cat in Category}
    heaps: dict[tuple[str, Category, str], list] = defaultdict(list)
    for split, ayahs in pools.items():
        for s, a in sorted(ayahs):
            for w in range(1, ref.words(s, a) + 1):
                ph, aux = ref.word(s, a, w)
                for i, cat, sub, said in word_sites(ph, aux, ref.consonants):
                    h = sha(f"{s}:{a}:{w}:{i}:{sub}")[:16]
                    heap = heaps[(split, cat, sub)]
                    item = (-int(h, 16), h, s, a, w, i, ph, said)  # max-heap on hash keeps the smallest `quota`
                    if len(heap) < quota[cat]:
                        heapq.heappush(heap, item)
                    elif item > heap[0]:
                        heapq.heapreplace(heap, item)
    rows = []
    for (split, cat, sub), heap in sorted(heaps.items()):
        for _, h, s, a, w, i, ph, said in sorted(heap, reverse=True):
            pid = f"syn-{split}-{cat}-{h}"
            for kind, as_said in (("error", said), ("control", ph)):
                rows.append({
                    "id": f"{pid}.{kind[0]}", "split": split, "category": str(cat), "subtype": sub, "kind": kind,
                    "pairId": pid, "source": "lab-practice" if split == "dev" else "lab-exam", "origin": "synthetic",
                    "upstream": UPSTREAM["lab"], "canonical": ph, "asSaid": as_said,
                    "site": {"surah": s, "ayah": a, "word": w, "pos": i},
                })
    return rows


# ---------------------------------------------------------------------------------------------------------------------
# Source adapters (pure: rows in, case rows out; audio is written by the Modal job)
# ---------------------------------------------------------------------------------------------------------------------

def post_pause_sites(session: dict[str, Any], ref: Ref) -> Iterator[dict[str, Any]]:
    """Short words right after a pause or a word-final madd in a lab session, with the cut that omits them."""
    said = sorted((t for t in session.get("said") or [] if t.get("role") == "ref" and t.get("at")),
                  key=lambda t: t["startS"])
    key = lambda t: (int(t["at"]["surah"]), int(t["at"]["ayah"]), int(t["at"]["word"]))  # noqa: E731
    for prev, cur, nxt in zip(said, said[1:], said[2:]):
        if ref.next_word(*key(prev)) != key(cur) or ref.next_word(*key(cur)) != key(nxt):
            continue
        ph, _ = ref.word(*key(cur))
        if sum(ch in ref.consonants for ch in ph) > MAX_CONSONANTS:
            continue
        _, prev_aux = ref.word(*key(prev))
        gap = cur["startS"] - prev["endS"]
        sub = "after_pause" if gap >= PAUSE_S else "after_madd" if prev_aux["madd"][-1] != "0" else None
        if sub is None:
            continue
        nxt_ph, _ = ref.word(*key(nxt))
        yield {"subtype": sub, "word": key(cur), "canonical": f"{ph}|{nxt_ph}", "omitted": nxt_ph, "gapS": round(gap, 3),
               "startS": prev["endS"], "cutS": (cur["startS"], cur["endS"]), "endS": nxt["endS"]}


def lab_identity(session: dict[str, Any]) -> str:
    sp = str(session["speaker"])
    if not sp.startswith("mp3quran-"):
        raise ValueError(f"lab session {session.get('id')}: unexpected speaker {sp!r}")
    return f"lab:{sp.removeprefix('mp3quran-')}"


def align_ops(ref: str, hyp: str) -> list[tuple[str, str]]:
    """Levenshtein alignment of two phone strings as (ref, hyp) ops; '' marks a gap."""
    n, m = len(ref), len(hyp)
    d = [[i + j if not i * j else 0 for j in range(m + 1)] for i in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    ops, i, j = [], n, m
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            i, j = i - 1, j - 1
            if ref[i] != hyp[j]:
                ops.append((ref[i], hyp[j]))
        elif i and d[i][j] == d[i - 1][j] + 1:
            i -= 1
            ops.append((ref[i], ""))
        else:
            j -= 1
            ops.append(("", hyp[j]))
    return ops[::-1]


def as_said_mistakes(canonical: str, as_said: str, consonants: frozenset[str]) -> dict[Category, str]:
    """Makharij and harakat mistakes in an as-said transcript, as {category: subtype} (`learner` when mixed)."""
    found: dict[Category, set[str]] = defaultdict(set)
    for x, y in align_ops(phones(canonical), phones(as_said)):
        if x in consonants and y in consonants:
            found[Category.MAKHARIJ].add(f"{x}>{y}" if f"{x}>{y}" in MAKHARIJ_PAIRS else LEARNER)
        elif x in SHORT_VOWELS:
            found[Category.HARAKAT].add(f"drop:{x}" if not y else f"swap:{x}>{y}" if y in SHORT_VOWELS else LEARNER)
    return {cat: subs.pop() if len(subs) == 1 else LEARNER for cat, subs in found.items()}


def nearest_reference(rv3: dict[str, Any], as_said: str) -> str:
    """Canonical or a legal waqf form, whichever the learner's as-said is closest to (a waqf stop is not a mistake)."""
    return min([rv3["canonical"], *(rv3.get("waqf") or [])], key=lambda r: edit_distance(phones(r), phones(as_said)))


def pair_up(errors: list[dict], controls: list[dict], match: str | None) -> list[dict]:
    """Give each error (in id order) one unused control of its category, matched on `match` when set. Unpaired
    errors are dropped; unused controls stay out."""
    out, used = [], set()
    controls = sorted(controls, key=lambda r: r["id"])
    for e in sorted(errors, key=lambda r: r["id"]):
        c = next((c for c in controls if c["id"] not in used
                  and c["category"] == e["category"] and (match is None or c[match] == e[match])), None)
        if c is None:
            continue
        used.add(c["id"])
        pid = f"pair-{e['id']}"
        out += [{**e, "pairId": pid}, {**c, "pairId": pid}]
    return out


def qdat_rows(items: list[dict[str, Any]], consonants: frozenset[str]) -> list[dict[str, Any]]:
    """qdat-bench learner clips (v2 phase5-inputs manifest items) as makharij/harakat errors and same-text controls."""
    errors, controls = [], []
    for it in items:
        ref_text = nearest_reference(it["refV3"], it["asSaid"])
        found = as_said_mistakes(ref_text, it["asSaid"], consonants)
        for cat in (Category.MAKHARIJ, Category.HARAKAT):
            kind = "error" if cat in found else "control"
            row = {"id": f"qdat-{it['id']}-{cat}.{kind[0]}", "split": "eval", "category": str(cat),
                   "subtype": found.get(cat, LEARNER), "kind": kind, "pairId": None, "source": "qdat-bench",
                   "origin": "real", "upstream": UPSTREAM["qdat"], "speaker": f"qdat:{it['speaker']}",
                   "clipId": f"qdat:{it['id']}", "canonical": ref_text, "asSaid": it["asSaid"],
                   "src": f"qdat-bench/{it['audio']}"}
            (errors if kind == "error" else controls).append(row)
    return pair_up(errors, controls, None)


def gold_rows(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """gold-per-v1 tlog clips (verified exact as-said) as unpaired clean makharij/harakat controls."""
    rows = []
    for it in items:
        if it.get("source") != "tlog-bucket-review":
            continue  # gold help clips are already in help-eval or blocked
        text = it.get("asSaid") or it["refV3"]["canonical"]
        for cat in (Category.MAKHARIJ, Category.HARAKAT):
            rows.append({"id": f"gold-{it['id']}-{cat}.c", "split": "eval", "category": str(cat), "subtype": LEARNER,
                         "kind": "control", "pairId": None, "source": "gold-per-v1", "origin": "real",
                         "upstream": UPSTREAM["tlog"], "speaker": f"tlog:{it['sourceId']}",
                         "clipId": f"tlog:{it['sourceId']}", "canonical": text, "asSaid": text,
                         "src": f"gold-per-v1/{it['audio']}"})
    return rows


def help_rows(labels: list[dict[str, Any]], split: str, ref: Ref, frozen: frozenset[str]) -> list[dict[str, Any]]:
    """/help/v1 learner clips: planted tajweed/vowel mistakes paired with a clean clip by the same speaker."""
    errors, controls = [], []
    for row in labels:
        if row.get("excluded") or not row.get("ayahs"):
            continue
        if split == "dev" and (row.get("split") != "train" or {f"help:{row['speaker']}", f"help:{row['id']}"} & frozen):
            continue
        if split == "eval" and row.get("split") != "eval":
            continue
        canonical = "|".join(ref.ayah_text(*map(int, x.split(":"))) for x in row["ayahs"])
        found: dict[Category, set[str]] = defaultdict(set)
        for ev in row.get("events") or []:
            if ev.get("errorClass") in HELP_CLASSES:
                cat, sub = HELP_CLASSES[ev["errorClass"]]
                found[cat].add(sub)
        clean = row.get("kind") == "none" and not row.get("events")
        base = {"split": split, "pairId": None, "source": f"help-{split}", "origin": "real", "upstream": UPSTREAM["help"],
                "speaker": f"help:{row['speaker']}", "clipId": f"help:{row['id']}", "canonical": canonical,
                "asSaid": None, "src": f"help:{row['wav']}"}
        for cat, subs in found.items():
            errors.append({**base, "id": f"help-{safe(row['id'])}-{cat}.e", "category": str(cat), "kind": "error",
                           "subtype": subs.pop() if len(subs) == 1 else LEARNER})
        if clean:
            for cat in {c for c, _ in HELP_CLASSES.values()}:
                controls.append({**base, "id": f"help-{safe(row['id'])}-{cat}.c", "category": str(cat),
                                 "kind": "control", "subtype": LEARNER, "asSaid": canonical})
    return pair_up(errors, controls, "speaker")


# ---------------------------------------------------------------------------------------------------------------------
# Audio (16 kHz mono PCM16)
# ---------------------------------------------------------------------------------------------------------------------

def wav_meta(path: Path) -> tuple[str, float]:
    with wave.open(str(path), "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (SR, 1, 2):
            raise ValueError(f"{path}: expected 16 kHz mono PCM16")
        dur = w.getnframes() / SR
    return hashlib.sha256(path.read_bytes()).hexdigest(), round(dur, 4)


def normalize(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(src), "-ac", "1", "-ar", str(SR),
                    "-sample_fmt", "s16", "-map_metadata", "-1", "-fflags", "+bitexact", str(dst)], check=True)


def cut(src: Path, dst: Path, spans: list[tuple[float, float]]) -> None:
    """Write the concatenation of `spans` (seconds) of a 16 kHz mono PCM16 WAV."""
    with wave.open(str(src), "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (SR, 1, 2):
            raise ValueError(f"{src}: expected 16 kHz mono PCM16")
        pcm = w.readframes(w.getnframes())
    out = b"".join(pcm[2 * round(a * SR): 2 * round(b * SR)] for a, b in spans)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dst), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(out)


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = defaultdict(lambda: defaultdict(int))
    for r in rows:
        out[f"{r['split']}/{r['category']}"][f"{r['origin']}.{r['kind']}"] += 1
    return {k: dict(v) for k, v in sorted(out.items())}


def load_repo_assets(root: Path) -> tuple[Ref, dict[str, Any], str, str]:
    ref_path, bl_path = root / "packages/core/assets/ref-v3.json", root / "tools/bench_v2_blocklist.json"
    return (Ref(json.loads(ref_path.read_text(encoding="utf-8"))), json.loads(bl_path.read_text(encoding="utf-8")),
            hashlib.sha256(ref_path.read_bytes()).hexdigest(), hashlib.sha256(bl_path.read_bytes()).hexdigest())


def dry_run(out: Path | None) -> int:
    """Plan synthetic sites over all of ref-v3 (ayahs split by a stable hash, standing in for the lab donor pools)
    and run the firewall on the plan. Reads only repo files."""
    ref, bl, _, _ = load_repo_assets(ROOT)
    pools: dict[str, set[tuple[int, int]]] = {"dev": set(), "eval": set()}
    for sa in ref.by_sa:
        pools["dev" if int(sha(f"{sa[0]}:{sa[1]}"), 16) % 2 == 0 else "eval"].add(sa)
    rows = plan_synthetic(ref, pools)
    errs = validate([parse_case(r) for r in rows], bl, plan=True)
    report = {
        "targets": [f"tilawa-private-eval:/{INPUTS_DIR}/{b}/" for b in BENCH.values()],
        "volumesTouched": False,
        "syntheticPlan": {"cases": len(rows), "byCategory": summarize(rows)},
        "realSources": {"dev": ["lab-practice (post_pause_onset)", "help-dev"],
                        "eval": ["lab-exam (post_pause_onset)", "help-eval", "qdat-bench", "gold-per-v1"]},
        "violations": errs[:20],
    }
    if out:
        out.write_text(json.dumps({"schema": MANIFEST_SCHEMA, "planned": True, "cases": rows}, ensure_ascii=False) + "\n",
                       encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if errs else 0


# ---------------------------------------------------------------------------------------------------------------------
# Modal job
# ---------------------------------------------------------------------------------------------------------------------

if modal is not None:
    app = modal.App("tilawa-v3-pronun-bench-prep")
    private_vol = modal.Volume.from_name("tilawa-private-eval")
    volumes = {
        "/private": private_vol,
        "/lab": modal.Volume.from_name("tilawa-lab").read_only(),
        "/help": modal.Volume.from_name("tilawa-help").read_only(),
    }
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("ffmpeg")
        .add_local_file(ROOT / "packages/core/assets/ref-v3.json", "/repo/packages/core/assets/ref-v3.json")
        .add_local_file(ROOT / "tools/bench_v2_blocklist.json", "/repo/tools/bench_v2_blocklist.json")
        .add_local_file(ROOT / "tools/v3_pronun_bench.py", "/repo/tools/v3_pronun_bench.py")
    )
    fn = app.function
else:
    app = image = volumes = private_vol = None
    fn = lambda **_kw: lambda f: f  # noqa: E731


def _lab_sessions(split: str) -> list[dict[str, Any]]:
    root = Path("/lab/data/lab-v1.5")
    manifest = json.loads((root / "manifest-v1.json").read_text(encoding="utf-8"))
    sessions = [json.loads((root / "sessions" / f"{s['id']}.json").read_text(encoding="utf-8"))
                for s in manifest["sessions"] if s.get("split") == LAB_SPLIT[split]]
    if len(sessions) != 100:
        raise ValueError(f"expected 100 lab {LAB_SPLIT[split]} sessions, got {len(sessions)}")
    return sessions


def _lab_rows(split: str, sessions: list[dict[str, Any]], ref: Ref, out: Path) -> list[dict[str, Any]]:
    picked: dict[str, list] = defaultdict(list)
    for sess in sessions:
        for site in post_pause_sites(sess, ref):
            for device in ("studio", "phone"):
                h = sha(f"{sess['id']}:{device}:{site['word']}")
                picked[site["subtype"]].append((h, sess, device, site))
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for sub, cands in sorted(picked.items()):
            for h, sess, device, site in sorted(cands, key=lambda x: x[0])[:MAX_PAIRS_PER_SUBTYPE]:
                full = Path(tmp) / f"{sess['id']}.{device}.wav"
                if not full.exists():
                    normalize(Path("/lab/data/lab-v1.5/sessions") / f"{sess['id']}.{device}.wav", full)
                pid = f"pp-{split}-{h[:16]}"
                a, (c0, c1), b = site["startS"], site["cutS"], site["endS"]
                for kind, spans, as_said in (("error", [(a, c0), (c1, b)], site["omitted"]),
                                             ("control", [(a, b)], site["canonical"])):
                    cid = f"{pid}.{kind[0]}"
                    cut(full, out / "audio" / f"{cid}.wav", spans)
                    rows.append({"id": cid, "split": split, "category": str(Category.POST_PAUSE_ONSET), "subtype": sub,
                                 "kind": kind, "pairId": pid, "source": f"lab-{LAB_SPLIT[split]}", "origin": "splice",
                                 "upstream": UPSTREAM["lab"], "speaker": lab_identity(sess),
                                 "clipId": f"lab:{safe(sess['id'])}.{device}", "canonical": site["canonical"],
                                 "asSaid": as_said, "site": {"word": list(site["word"]), "gapS": site["gapS"]}})
    return rows


def _materialize(rows: list[dict[str, Any]], out: Path) -> list[dict[str, Any]]:
    """Copy or normalize each row's `src` audio into the suite, then record audio, sha256 and duration."""
    done = []
    for r in rows:
        dst = out / "audio" / f"{r['id']}.wav"
        src = r.pop("src", None)
        if src and src.startswith("help:"):
            normalize(Path("/help") / src.removeprefix("help:"), dst)
        elif src:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path("/private") / INPUTS_DIR / src, dst)
        r["sha256"], r["durationS"] = wav_meta(dst)
        r["audio"] = f"audio/{dst.name}"
        done.append(r)
    return done


@fn(image=image, volumes=volumes, cpu=8, memory=16384, timeout=3600)
def build_split(split: str) -> dict[str, Any]:
    private_vol.reload()
    out = Path("/private") / INPUTS_DIR / BENCH[split]
    if split == "eval" and (out / "manifest.json").exists():
        raise RuntimeError(f"{out}/manifest.json exists: the eval split is frozen")
    ref, bl, ref_sha, bl_sha = load_repo_assets(Path("/repo"))
    frozen = frozen_holdout_ids(bl)
    sessions = _lab_sessions(split)
    labels = [json.loads(x) for x in Path("/help/labels.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    rows = _lab_rows(split, sessions, ref, out) + help_rows(labels, split, ref, frozen)
    if split == "eval":
        p5 = Path("/private") / INPUTS_DIR
        rows += qdat_rows(json.loads((p5 / "qdat-bench/manifest.json").read_text(encoding="utf-8"))["items"],
                          ref.consonants)
        rows += gold_rows(json.loads((p5 / "gold-per-v1/manifest.json").read_text(encoding="utf-8"))["items"])
    rows = _materialize(rows, out)
    if errs := validate([parse_case(r) for r in rows], bl):
        raise ValueError(f"{BENCH[split]}: {len(errs)} violations, e.g. {errs[:10]}")

    pool = {(int(t["at"]["surah"]), int(t["at"]["ayah"])) for s in sessions for t in s.get("said") or [] if t.get("at")}
    plan = plan_synthetic(ref, {split: pool})
    if errs := validate([parse_case(r) for r in plan], bl, plan=True):
        raise ValueError(f"{BENCH[split]} synthetic plan: {errs[:10]}")
    head = {"schema": MANIFEST_SCHEMA, "bench": BENCH[split], "split": split, "refV3Sha256": ref_sha,
            "blocklistSha256": bl_sha}
    for name, body in (("synthetic-plan.json", {**head, "planned": True, "cases": plan}),
                       ("manifest.json", {**head, "summary": summarize(rows), "cases": rows})):
        (out / name).write_text(json.dumps(body, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    private_vol.commit()
    return {"bench": BENCH[split], "cases": len(rows), "summary": summarize(rows), "planned": len(plan)}


@fn(image=image, volumes=volumes, cpu=4, memory=8192, timeout=1800)
def verify() -> dict[str, Any]:
    """Both splits together: every firewall rule plus every WAV's sha256 and duration."""
    private_vol.reload()
    _, bl, _, _ = load_repo_assets(Path("/repo"))
    cases: list[Case] = []
    for b in BENCH.values():
        sdir = Path("/private") / INPUTS_DIR / b
        doc = json.loads((sdir / "manifest.json").read_text(encoding="utf-8"))
        for r in doc["cases"]:
            if wav_meta(sdir / r["audio"]) != (r["sha256"], r["durationS"]):
                raise ValueError(f"{b}/{r['id']}: audio does not match its manifest")
            cases.append(parse_case(r))
    if errs := validate(cases, bl):
        raise ValueError(f"{len(errs)} violations, e.g. {errs[:10]}")
    return {"cases": len(cases), "violations": 0}


def _modal_main(splits: str = "dev,eval", verify_only: bool = False) -> None:
    chosen = [s.strip() for s in splits.split(",") if s.strip()]
    if not chosen or set(chosen) - set(BENCH):
        raise SystemExit(f"--splits must be a subset of {','.join(BENCH)}")
    if not verify_only:
        for s in chosen:
            print(json.dumps(build_split.remote(s), ensure_ascii=False, indent=2), flush=True)
    print(json.dumps(verify.remote(), indent=2), flush=True)


if app is not None:
    main = app.local_entrypoint()(_modal_main)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="pronun-bench-v3 builder; use `modal run` for the real build")
    ap.add_argument("--dry-run", action="store_true", help="plan + firewall check from repo files only")
    ap.add_argument("--out", type=Path, help="with --dry-run: write the plan manifest here")
    args = ap.parse_args()
    if not args.dry_run:
        raise SystemExit("pass --dry-run, or build with `modal run modal/v3_pronun_bench_prep.py`")
    sys.exit(dry_run(args.out))
