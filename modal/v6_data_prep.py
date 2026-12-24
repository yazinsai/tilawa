"""Clean-room Tilawa v6 corpus manifest builder & relabeler (Stage 1A prep, parallel CPU, ~$0.15).

Reads raw permissive audio pointers from `tilawa-v2-data`, STRIPS all legacy
v2/v3 fields (`ref_v3_ids`, `aux`, `phone_cuts_ms`, `tlog_filter`, etc.), validates
EVERY single record through our fail-closed `tools/v6_firewall.py` (with
`tools/bench_v2_blocklist.json`, `/private/splits/help-v2-split.json`, and
`/data/manifests/holdout-normalized-hashes.json`), and generates fresh clean-room
`tilawa-hafs-v6-45` and `tilawa-hafs-v6-40` labels + overlapping `prosody_holds`
strictly from:
  - `canonical_words` (or complete `(surah, ayah..ayah_end)`) + `ref-v6-{45,40}.json` for Quran audio
  - `text_ar` + `tools/v6_arabic_g2p.py` for verified CC-BY-4.0 diacritized MSA (`MBZUAI/ArVoice`)

Also keeps raw consented learner pointers (`help/v1`, `field-dev-v2`, ZERO legacy labels)
with a deterministic contributor-disjoint 60/20/20 split of `field-dev-v2`, and writes
a stratified ~600h pilot manifest (`v6-pilot-600h.jsonl`) for Pilots 1A/1B/1C.

Usage:
    modal run modal/v6_data_prep.py
"""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

import modal

ROOT = Path(__file__).resolve().parent.parent

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("rapidfuzz==3.14.1")
    .add_local_file(ROOT / "tools/v6_firewall.py", "/repo/tools/v6_firewall.py")
    .add_local_file(ROOT / "tools/v6_inventory.py", "/repo/tools/v6_inventory.py")
    .add_local_file(ROOT / "tools/v6_arabic_g2p.py", "/repo/tools/v6_arabic_g2p.py")
    .add_local_file(ROOT / "tools/bench_v2_blocklist.py", "/repo/tools/bench_v2_blocklist.py")
    .add_local_file(ROOT / "tools/bench_v2_blocklist.json", "/repo/tools/bench_v2_blocklist.json")
    .add_local_file(ROOT / "tools/lab_reciters.py", "/repo/tools/lab_reciters.py")
    .add_local_file(ROOT / "packages/core/assets/ref-v6-45.json", "/repo/assets/ref-v6-45.json")
    .add_local_file(ROOT / "packages/core/assets/ref-v6-40.json", "/repo/assets/ref-v6-40.json")
)

app = modal.App("tilawa-v6-data-prep", image=image)
data_vol = modal.Volume.from_name("tilawa-v2-data")
private_vol = modal.Volume.from_name("tilawa-private-eval")

SOURCE_REVISIONS = {
    "tarteel-ai/tlog": "9fe4f7e6d1b372c2c11157d6d2f0f91ca344eb51",
    "help/v1": "private-frozen",
    "field-dev-v2": "private-frozen",
    "sobolev210/quran-recitation-errors": "d196cd3132c6",
    "obadx/muaalem-annotated-v3": "8e3fe50ec5ef",
    "zaibihassan/Quranic-Recitation-Data": "38cd909ac076",
    "rabah2026/Quran-Ayah-Corpus": "80cad1ab411c",
    "fawazahmed0/quran-audio": "9d5921942a83",
    "Salama1429/tarteel-ai-everyayah-Quran": "f52cc1f0daad",
    "MBZUAI/ArVoice": "98ade23b2485",
}


class RefV6Index:
    """Fast lookup of (surah, ayah, word_idx_0based) and full ayah words."""

    def __init__(self, path: Path) -> None:
        raw = json.loads(path.read_text("utf-8"))
        self.code_to_id = {v["code"]: int(v["id"]) for v in raw["inventory"]["vocab"]}
        self.qal_ids = {self.code_to_id[c] for c in ("Q", "T", "B", "J", "D") if c in self.code_to_id}
        self.by_word: dict[tuple[int, int, int], dict[str, Any]] = {}
        self.ayah_words: dict[tuple[int, int], list[list[int]]] = {}
        for ay in raw["ayahs"]:
            s, a = int(ay["s"]), int(ay["a"])
            p = ay["p"]
            o = ay["o"]
            holds = ay["holds"]
            waqf = ay["waqf"]
            n_words = len(ay["w"])
            cws = []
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
            self.ayah_words[(s, a)] = cws

    def words_for_range(self, surah: int, ayah_start: int, ayah_end: int) -> list[list[int]] | None:
        out: list[list[int]] = []
        for a in range(ayah_start, ayah_end + 1):
            ws = self.ayah_words.get((surah, a))
            if not ws:
                return None
            out.extend(ws)
        return out or None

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
            if use_waqf:
                # Recompute qalqalah_ctx directly from the chosen pausal tokens (e.g. final qalqalah kubra)
                # and drop word-final cross-word nasal/gem that only apply in connected wasl.
                w_gem = info["gem"][:n] + [0] * max(0, n - len(info["gem"]))
                w_nasal = info["nasal"][:n] + [0] * max(0, n - len(info["nasal"]))
                if n > 0:
                    w_nasal[-1] = 0
                w_madd = info["madd"][:n] + [0] * max(0, n - len(info["madd"]))
                w_qal = [1 if tid in self.qal_ids else 0 for tid in w_ids]
            else:
                w_gem = info["gem"][:n] + [0] * max(0, n - len(info["gem"]))
                w_nasal = info["nasal"][:n] + [0] * max(0, n - len(info["nasal"]))
                w_madd = info["madd"][:n] + [0] * max(0, n - len(info["madd"]))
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


def _abs_tar(tar_rel: str) -> str:
    if tar_rel.startswith("/"):
        return tar_rel
    return f"/data/{tar_rel}"


@app.function(
    cpu=4,
    memory=8192,
    volumes={"/data": data_vol, "/private": private_vol},
    timeout=30 * 60,
    max_containers=24,
)
def process_tar_batch(tar_rel_list: list[str], rows_by_tar: dict[str, list[dict[str, Any]]], shard_idx: int) -> dict[str, Any]:
    """Process a batch of tar shards: O(1) sidecar seek for word_cuts_ms/canonical_words/text_ar, clean-room relabel."""
    sys.path.insert(0, "/repo/tools")
    from v6_firewall import FirewallError, V6Firewall
    from v6_arabic_g2p import g2p_v6

    fw = V6Firewall(
        blocklist_path=Path("/repo/tools/bench_v2_blocklist.json"),
        private_split_path=Path("/private/splits/help-v2-split.json"),
    )
    norm_path = Path("/data/manifests/holdout-normalized-hashes.json")
    if not norm_path.is_file():
        raise FirewallError("Missing /data/manifests/holdout-normalized-hashes.json")
    norm_hashes = json.loads(norm_path.read_text("utf-8")).get("pcm_sha256", [])
    if not norm_hashes:
        raise FirewallError("Empty holdout-normalized-hashes.json")
    fw.private.blocked_audio_sha256 = fw.private.blocked_audio_sha256 | frozenset(norm_hashes)

    ref45 = RefV6Index(Path("/repo/assets/ref-v6-45.json"))
    ref40 = RefV6Index(Path("/repo/assets/ref-v6-40.json"))

    out_dir = Path("/data/v6-manifests/parts")
    out_dir.mkdir(parents=True, exist_ok=True)
    part_path = out_dir / f"part-{shard_idx:03d}.jsonl"
    learner_path = out_dir / f"learner-{shard_idx:03d}.jsonl"

    stats: dict[str, dict[str, Any]] = defaultdict(lambda: {"accepted": 0, "hours": 0.0, "rejected": Counter()})
    total_rej: Counter[str] = Counter()
    accepted_n = 0
    learner_n = 0
    learner_hours = 0.0

    with part_path.open("w", encoding="utf-8") as fout, learner_path.open("w", encoding="utf-8") as flearn:
        for tar_rel in tar_rel_list:
            tar_abs = _abs_tar(tar_rel)
            if not Path(tar_abs).is_file():
                for raw in rows_by_tar[tar_rel]:
                    src = str(raw.get("source") or "")
                    stats[src]["rejected"]["missing_tar_file"] += 1
                    total_rej["missing_tar_file"] += 1
                continue
            with open(tar_abs, "rb") as tf:
                for raw in rows_by_tar[tar_rel]:
                    source = str(raw.get("source") or "")
                    # Independent quality gate for tarteel-ai/tlog (never trust legacy tlog_filter).
                    if source == "tarteel-ai/tlog":
                        per = float(raw.get("per_est") if raw.get("per_est") is not None else 1.0)
                        ratio = float(raw.get("len_ratio") if raw.get("len_ratio") is not None else 0.0)
                        conf = float(raw.get("mean_conf") if raw.get("mean_conf") is not None else 0.0)
                        if per > 0.08 or not (0.85 <= ratio <= 1.15) or conf < 0.75:
                            stats[source]["rejected"]["tlog_independent_quality_filter"] += 1
                            total_rej["tlog_independent_quality_filter"] += 1
                            continue

                    dur = float(raw.get("duration_s") or 0.0)
                    if dur < 0.25 or dur > 30.0:
                        stats[source]["rejected"]["duration_out_of_bounds"] += 1
                        total_rej["duration_out_of_bounds"] += 1
                        continue

                    lic = raw.get("license")
                    if isinstance(lic, list):
                        lic = lic[0] if lic else ""
                    tlog_shard = raw.get("tlog_shard") or raw.get("shard") or ""
                    tlog_row = raw.get("tlog_row") if raw.get("tlog_row") is not None else raw.get("row")
                    if source == "tarteel-ai/tlog" and (not tlog_shard or tlog_row is None):
                        uid_s = str(raw.get("uid") or "")
                        if ":" in uid_s:
                            parts = uid_s.split(":")
                            if len(parts) >= 2 and parts[-1].isdigit():
                                tlog_shard = tlog_shard or parts[-2]
                                tlog_row = int(parts[-1])
                    clean_in = {
                        "source": source,
                        "license": str(lic or "").lower(),
                        "revision": raw.get("revision") or SOURCE_REVISIONS.get(source, ""),
                        "audio_sha256": raw.get("audio_sha256"),
                        "original_audio_sha256": raw.get("original_audio_sha256") or raw.get("audio_sha256"),
                        "reciter_id": raw.get("reciter_id"),
                        "reciter_name_en": raw.get("reciter_name_en") or raw.get("reciter_en") or raw.get("reciter") or "",
                        "reciter_name_ar": raw.get("reciter_name_ar") or raw.get("reciter_ar") or "",
                        "speaker_id": raw.get("speaker_id") or raw.get("reciter_id") or raw.get("uid"),
                        "session_id": raw.get("session_id"),
                        "clip_id": raw.get("clip_id") or (raw.get("uid") if source == "help/v1" else None),
                        "contributor_hash": raw.get("contributor_hash"),
                        "tlog_shard": tlog_shard,
                        "tlog_row": tlog_row,
                        "surah": raw.get("surah"),
                        "ayah": raw.get("ayah"),
                        "juz": raw.get("juz"),
                    }
                    try:
                        fw.check_manifest_entry(clean_in, deduplicate_audio=False)
                    except FirewallError as exc:
                        reason = str(exc).split(":")[0][:64]
                        stats[source]["rejected"][reason] += 1
                        total_rej[reason] += 1
                        continue

                    # Read raw sidecar JSON directly via O(1) seek (ONLY extracting raw fields: canonical_words, word_cuts_ms, text_ar).
                    sidecar: dict[str, Any] = {}
                    j_off = raw.get("json_offset")
                    j_sz = raw.get("json_size")
                    if j_off is not None and j_sz is not None:
                        tf.seek(int(j_off))
                        sidecar = json.loads(tf.read(int(j_sz)).decode("utf-8"))

                    # Consented learner sources with no canonical surah/ayah go to unlabeled learner pool (ZERO legacy ref_v3_ids!).
                    if source in ("help/v1", "field-dev-v2") or (raw.get("surah") is None and raw.get("bucket") != "broad_arabic"):
                        if source in ("help/v1", "field-dev-v2"):
                            lrec = {
                                "uid": raw["uid"],
                                "source": source,
                                "license": clean_in["license"],
                                "revision": clean_in["revision"],
                                "bucket": "learner_real",
                                "tar": tar_abs,
                                "flac_offset": int(raw["flac_offset"]),
                                "flac_size": int(raw["flac_size"]),
                                "audio_sha256": clean_in["audio_sha256"],
                                "original_audio_sha256": clean_in["original_audio_sha256"],
                                "speaker_id": raw.get("speaker_id") or raw["uid"],
                                "duration_s": round(dur, 4),
                            }
                            flearn.write(json.dumps(lrec, ensure_ascii=False) + "\n")
                            learner_n += 1
                            learner_hours += dur / 3600.0
                        else:
                            stats[source]["rejected"]["no_canonical_transcript"] += 1
                            total_rej["no_canonical_transcript"] += 1
                        continue

                    if raw.get("bucket") == "broad_arabic":
                        text_ar = str(sidecar.get("text_ar") or raw.get("text_ar") or "").strip()
                        if not text_ar:
                            stats[source]["rejected"]["missing_text_ar"] += 1
                            total_rej["missing_text_ar"] += 1
                            continue
                        g45 = g2p_v6(text_ar, variant=45)
                        g40 = g2p_v6(text_ar, variant=40)
                        if len(g45.ids) < 3 or len(g40.ids) < 3:
                            stats[source]["rejected"]["g2p_v6_too_short"] += 1
                            total_rej["g2p_v6_too_short"] += 1
                            continue
                        rec = {
                            "uid": raw["uid"],
                            "source": source,
                            "license": clean_in["license"],
                            "revision": clean_in["revision"],
                            "bucket": "broad_arabic",
                            "tar": tar_abs,
                            "flac_offset": int(raw["flac_offset"]),
                            "flac_size": int(raw["flac_size"]),
                            "audio_sha256": clean_in["audio_sha256"],
                            "original_audio_sha256": clean_in["original_audio_sha256"],
                            "speaker_id": raw.get("speaker_id") or raw["uid"],
                            "surah": None,
                            "ayah": None,
                            "ayah_end": None,
                            "duration_s": round(dur, 4),
                            "waqf_final": True,
                            "complete_ayah": False,
                            "canonical_words": [],
                            "word_cuts_ms": [],
                            "v6_45_ids": list(g45.ids),
                            "v6_40_ids": list(g40.ids),
                            "word_token_spans": [],
                            "holds": {
                                "gem": "".join(str(x) for x in g45.gem),
                                "nasal": "0" * len(g45.ids),
                                "madd": "0" * len(g45.ids),
                                "qalqalah_ctx": "0" * len(g45.ids),
                            },
                            "supervise_holds": {
                                "gem": g45.supervise_gem,
                                "nasal": g45.supervise_nasal,
                                "madd": g45.supervise_madd,
                                "qalqalah": g45.supervise_qalqalah,
                            },
                        }
                    else:
                        cw = sidecar.get("canonical_words")
                        if not cw and raw.get("complete_ayah") and raw.get("surah") and raw.get("ayah"):
                            cw = ref45.words_for_range(int(raw["surah"]), int(raw["ayah"]), int(raw.get("ayah_end") or raw["ayah"]))
                        if not cw:
                            stats[source]["rejected"]["missing_canonical_words"] += 1
                            total_rej["missing_canonical_words"] += 1
                            continue
                        waqf_final = bool(raw.get("waqf_final", True))
                        enc45 = ref45.encode_words(cw, waqf_final)
                        enc40 = ref40.encode_words(cw, waqf_final)
                        if enc45 is None or enc40 is None:
                            stats[source]["rejected"]["ref_v6_encode_failed"] += 1
                            total_rej["ref_v6_encode_failed"] += 1
                            continue
                        word_cuts = sidecar.get("word_cuts_ms") or []
                        rec = {
                            "uid": raw["uid"],
                            "source": source,
                            "license": clean_in["license"],
                            "revision": clean_in["revision"],
                            "bucket": str(raw.get("bucket") or "clean_mushaf"),
                            "tar": tar_abs,
                            "flac_offset": int(raw["flac_offset"]),
                            "flac_size": int(raw["flac_size"]),
                            "audio_sha256": clean_in["audio_sha256"],
                            "original_audio_sha256": clean_in["original_audio_sha256"],
                            "speaker_id": raw.get("speaker_id") or raw.get("reciter_id") or raw["uid"],
                            "surah": raw.get("surah"),
                            "ayah": raw.get("ayah"),
                            "ayah_end": raw.get("ayah_end"),
                            "duration_s": round(dur, 4),
                            "waqf_final": waqf_final,
                            "complete_ayah": bool(raw.get("complete_ayah", False)),
                            "canonical_words": cw,
                            "word_cuts_ms": word_cuts,
                            "v6_45_ids": enc45["ids"],
                            "v6_40_ids": enc40["ids"],
                            "word_token_spans": enc45["word_token_spans"],
                            "holds": {
                                "gem": "".join(str(x) for x in enc45["gem"]),
                                "nasal": "".join(str(x) for x in enc45["nasal"]),
                                "madd": "".join(str(x) for x in enc45["madd"]),
                                "qalqalah_ctx": "".join(str(x) for x in enc45["qalqalah_ctx"]),
                            },
                            "supervise_holds": {"gem": True, "nasal": True, "madd": True, "qalqalah": True},
                        }

                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    accepted_n += 1
                    stats[source]["accepted"] += 1
                    stats[source]["hours"] += dur / 3600.0

    data_vol.commit()
    return {
        "shard_idx": shard_idx,
        "part_path": str(part_path),
        "learner_path": str(learner_path),
        "accepted": accepted_n,
        "learner_n": learner_n,
        "learner_hours": round(learner_hours, 3),
        "stats": {s: {"accepted": d["accepted"], "hours": round(d["hours"], 3), "rejected": dict(d["rejected"])} for s, d in stats.items()},
        "rejected": dict(total_rej),
    }


@app.function(
    cpu=8,
    memory=24576,
    volumes={"/data": data_vol, "/private": private_vol},
    timeout=45 * 60,
)
def orchestrate_v6_manifests(n_workers: int = 16, pilot_seed: int = 202606) -> dict[str, Any]:
    t0 = time.time()
    # Group raw rows by tar file so each tar is opened ONCE sequentially across parallel workers.
    rows_by_tar: dict[str, list[dict[str, Any]]] = defaultdict(list)

    main_entries = Path("/data/generations/affcf1ab3c9c-limit0/entries.jsonl")
    with main_entries.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if d.get("bucket") == "broad_arabic":
                continue
            tar_rel = d.get("tar")
            if not tar_rel:
                continue
            # Strip legacy label fields right at read time so they never cross the wire.
            for legacy_k in ("ref_v3_ids", "aux", "tlog_filter", "phone_cuts_ms", "legal_waqf", "target_ids"):
                d.pop(legacy_k, None)
            rows_by_tar[str(tar_rel)].append(d)

    broad_entries = Path("/data/manifests/broad-arabic-v4-g2p.entries.jsonl")
    if broad_entries.is_file():
        with broad_entries.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                tar_rel = d.get("tar")
                if not tar_rel:
                    continue
                for legacy_k in ("ref_v3_ids", "aux", "target_ids", "text_compact"):
                    d.pop(legacy_k, None)
                rows_by_tar[str(tar_rel)].append(d)

    all_tars = sorted(rows_by_tar.keys())
    batches = [all_tars[i::n_workers] for i in range(n_workers)]
    calls = [
        process_tar_batch.spawn(b, {t: rows_by_tar[t] for t in b}, idx)
        for idx, b in enumerate(batches)
        if b
    ]
    part_results = [c.get() for c in calls]
    data_vol.reload()

    # Merge parts, globally deduplicate audio_sha256, build stratified 600h pilot + speaker-disjoint dev val!
    out_dir = Path("/data/v6-manifests")
    full_out = out_dir / "v6-corpus-manifest.jsonl"
    pilot_out = out_dir / "v6-pilot-600h.jsonl"
    val_out = out_dir / "v6-val-15h.jsonl"
    learner_out = out_dir / "v6-learner-unlabeled.jsonl"

    seen_sha: set[str] = set()
    dup_count = 0
    by_bucket: dict[str, list[str]] = defaultdict(list)
    by_source_hours: Counter[str] = Counter()
    by_source_utts: Counter[str] = Counter()
    total_hours = 0.0
    total_utts = 0
    val_lines: list[str] = []

    # Deterministic 1% speaker-disjoint internal validation set using stable SHA-256 (ZERO speaker overlap!).
    val_speakers_seen: set[str] = set()
    train_speakers_seen: set[str] = set()
    val_overflow_dropped = 0
    with full_out.open("w", encoding="utf-8") as fout:
        for pr in sorted(part_results, key=lambda x: x["shard_idx"]):
            p = Path(pr["part_path"])
            if not p.is_file():
                continue
            with p.open("r", encoding="utf-8") as fin:
                for line in fin:
                    rec = json.loads(line)
                    sha = rec["audio_sha256"]
                    if sha in seen_sha:
                        dup_count += 1
                        continue
                    seen_sha.add(sha)
                    spk = str(rec["speaker_id"])
                    spk_bucket = int(hashlib.sha256(spk.encode("utf-8")).hexdigest()[:8], 16) % 100
                    if spk_bucket < 2:
                        val_speakers_seen.add(spk)
                        val_lines.append(line)
                        continue
                    train_speakers_seen.add(spk)
                    fout.write(line)
                    dur_h = rec["duration_s"] / 3600.0
                    total_hours += dur_h
                    total_utts += 1
                    by_source_hours[rec["source"]] += dur_h
                    by_source_utts[rec["source"]] += 1
                    by_bucket[rec["bucket"]].append((line, rec["duration_s"]))

    assert len(val_speakers_seen & train_speakers_seen) == 0, "Speaker overlap between train and val!"
    # Deterministically subsample val_lines to <= 5,000 rows for fast epoch eval WITHOUT spilling back to train.
    if len(val_lines) > 5000:
        rng_val = random.Random(pilot_seed)
        rng_val.shuffle(val_lines)
        val_overflow_dropped = len(val_lines) - 5000
        val_lines = val_lines[:5000]

    with val_out.open("w", encoding="utf-8") as fv:
        for line in val_lines:
            fv.write(line)

    # Merge learner unlabeled pointers & create deterministic 60/20/20 contributor-disjoint field-dev-v2 split.
    learner_recs: list[dict[str, Any]] = []
    field_speakers: set[str] = set()
    for pr in sorted(part_results, key=lambda x: x["shard_idx"]):
        lp = Path(pr["learner_path"])
        if not lp.is_file():
            continue
        with lp.open("r", encoding="utf-8") as fin:
            for line in fin:
                rec = json.loads(line)
                if rec["audio_sha256"] in seen_sha:
                    continue
                seen_sha.add(rec["audio_sha256"])
                if rec["source"] == "field-dev-v2":
                    field_speakers.add(rec["speaker_id"])
                learner_recs.append(rec)

    rng = random.Random(pilot_seed)
    fspks = sorted(field_speakers)
    rng.shuffle(fspks)
    n_f = len(fspks)
    n_tr = int(round(0.60 * n_f))
    n_cal = int(round(0.20 * n_f))
    field_split_map = {
        spk: ("train_adapt" if i < n_tr else "calibrate" if i < n_tr + n_cal else "dev_eval")
        for i, spk in enumerate(fspks)
    }
    with learner_out.open("w", encoding="utf-8") as fl:
        for rec in learner_recs:
            rec["field_split"] = field_split_map.get(rec["speaker_id"], "train") if rec["source"] == "field-dev-v2" else "train"
            fl.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Build stratified ~600h pilot manifest: 250h phone_crowd + 310h clean_mushaf + 40h broad_arabic (ArVoice).
    pilot_targets = {"phone_crowd": 250.0, "clean_mushaf": 310.0, "broad_arabic": 44.0}
    pilot_lines: list[str] = []
    pilot_hours: dict[str, float] = {}
    for bucket, cap_h in pilot_targets.items():
        pool = list(by_bucket.get(bucket, []))
        rng.shuffle(pool)
        acc_h = 0.0
        for line, dur_s in pool:
            if acc_h >= cap_h:
                break
            pilot_lines.append(line)
            acc_h += dur_s / 3600.0
        pilot_hours[bucket] = round(acc_h, 2)
    rng.shuffle(pilot_lines)
    with pilot_out.open("w", encoding="utf-8") as fp:
        for line in pilot_lines:
            fp.write(line)

    merged_rej: Counter[str] = Counter()
    for pr in part_results:
        merged_rej.update(pr["rejected"])

    def _file_sha256(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    audit = {
        "schema": "tilawa.v6.corpus-audit/2",
        "elapsed_s": round(time.time() - t0, 1),
        "total_accepted_utts": total_utts,
        "total_accepted_hours": round(total_hours, 2),
        "train_speakers": len(train_speakers_seen),
        "val_speakers": len(val_speakers_seen),
        "speaker_overlap": len(val_speakers_seen & train_speakers_seen),
        "val_utts": len(val_lines),
        "val_overflow_dropped": val_overflow_dropped,
        "learner_unlabeled_utts": len(learner_recs),
        "field_dev_speaker_splits": dict(Counter(field_split_map.values())),
        "pilot_utts": len(pilot_lines),
        "pilot_hours_by_bucket": pilot_hours,
        "pilot_total_hours": round(sum(pilot_hours.values()), 2),
        "global_dedup_dropped": dup_count,
        "manifest_sha256": {
            "full": _file_sha256(full_out),
            "pilot": _file_sha256(pilot_out),
            "val": _file_sha256(val_out),
        },
        "hours_by_source": {k: round(v, 2) for k, v in sorted(by_source_hours.items())},
        "utts_by_source": dict(sorted(by_source_utts.items())),
        "rejected_reasons": dict(merged_rej),
    }
    (out_dir / "v6-corpus-audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    (out_dir / "v6-field-splits.json").write_text(json.dumps(field_split_map, indent=2) + "\n", encoding="utf-8")
    data_vol.commit()
    return audit


@app.local_entrypoint()
def main():
    res = orchestrate_v6_manifests.remote()
    print(json.dumps(res, indent=2))
