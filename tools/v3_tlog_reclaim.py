"""Phase 1C: reclaim discarded `tarteel-ai/tlog` phone clips as an as-said-only distillation bucket.

Invariant: a reclaimed clip is never labelled with canonical Quran text. Its CTC/timing targets are
the two-teacher ensemble's as-said consensus decode (`target_kind = "ensemble_as_said_reclaimed"`),
`aux` is always `None`, and `surah`/`ayah` are always `None`, so nothing downstream can look up the
textbook ayah for it. A clip is kept only when every consensus gate in `ReclaimThresholds` passes.

Outputs plug into the v2 student pipeline unchanged:
  * tar shards in the final corpus layout (`UID.flac` then `UID.json`, `v2_training_data.iter_shard_rows`)
  * teacher-target Parquet in the `modal/v2_teacher_extract.py` schema (+ `uid_index.sqlite3`)
  * a non-destructive manifest overlay next to (never over) `corpus-v2.json`

Pure logic only: importing this needs numpy/torch/pyarrow, never Modal.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile
from typing import Any, Iterable

import numpy as np

from v2_teacher_model import (
    BLANK_ID,
    FRAME_MS_20,
    SPEECH_STATE_LABELS,
    VOCAB_SIZE,
    WORD_BOUNDARY_ID,
    ctc_greedy_decode,
    ctc_viterbi_align,
    edit_distance,
    extract_word_cuts_ms,
    pack_teacher_targets,
)
from v2_training_data import is_blocked_entry, iter_manifest_entries, load_blocklist_sets
from v3_teacher_ensemble import align_ctc_posteriors, fuse_ctc_log_probs

TLOG_REPO = "tarteel-ai/tlog"
# Same pinned CC-BY-4.0 revision `modal/v2_corpus_ingest.py` verified.
TLOG_REVISION = "9fe4f7e6d1b372c2c11157d6d2f0f91ca344eb51"
TLOG_LICENSE = "cc-by-4.0"
SOURCE = "tarteel-ai/tlog:reclaimed-v3"
BUCKET = "phone_crowd"
TARGET_KIND = "ensemble_as_said_reclaimed"
OVERLAY_SCHEMA = "tilawa-corpus-v3-reclaimed/1"
SR = 16_000
SPEECH = SPEECH_STATE_LABELS.index("speech")
BLOCKLIST_PATH = next((p for p in (Path(__file__).resolve().parent / "bench_v2_blocklist.json",
                                   Path("/root/tools/bench_v2_blocklist.json")) if p.exists()),
                      Path("/root/tools/bench_v2_blocklist.json"))


@dataclass(frozen=True)
class ReclaimThresholds:
    min_duration_s: float = 1.0
    max_duration_s: float = 30.0
    min_active_speech: float = 0.45
    max_inter_teacher_per: float = 0.03
    max_inter_teacher_full_per: float = 0.05
    min_mean_conf: float = 0.85
    min_phones: int = 4


# ---------------------------------------------------------------------------
# Ensemble consensus
# ---------------------------------------------------------------------------

def _np(x) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy()
    return np.asarray(x, dtype=np.float32)


def _log_softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))


def _pool_categorical(a, b, w1: float, w2: float, t1: float, t2: float, n: int,
                      idx2: np.ndarray | None = None) -> np.ndarray | None:
    """Weighted probability mixture of temperature-calibrated categorical heads (log-probs out)."""
    if a is None and b is None:
        return None
    if b is None:
        return _log_softmax(_np(a)[:n] / t1)
    b_arr = _np(b)[idx2] if idx2 is not None else _np(b)[:n]
    if a is None:
        return _log_softmax(b_arr / t2)
    p1 = np.exp(_log_softmax(_np(a)[:n] / t1))
    p2 = np.exp(_log_softmax(b_arr / t2))
    return np.log(np.clip(w1 * p1 + w2 * p2, 1e-8, 1.0)).astype(np.float32)


def _pool_binary(a, b, w1: float, w2: float, t1: float, t2: float, n: int,
                 idx2: np.ndarray | None = None) -> np.ndarray:
    """Weighted probability mixture for one-logit Bernoulli heads (log-odds out)."""
    if b is None:
        return (_np(a)[:n].reshape(n) / t1).astype(np.float32)
    b_arr = (_np(b)[idx2] if idx2 is not None else _np(b)[:n]).reshape(n)
    if a is None:
        return (b_arr / t2).astype(np.float32)
    a_arr = _np(a)[:n].reshape(n)
    p1 = 1.0 / (1.0 + np.exp(-np.clip(a_arr / t1, -30.0, 30.0)))
    p2 = 1.0 / (1.0 + np.exp(-np.clip(b_arr / t2, -30.0, 30.0)))
    p = np.clip(w1 * p1 + w2 * p2, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p)).astype(np.float32)


def _as_said_ids(frame_ids) -> list[int]:
    """Greedy CTC decode normalized to a corpus-valid target: no edge `|`, no consecutive repeats."""
    out: list[int] = []
    for t in ctc_greedy_decode(frame_ids):
        if t == WORD_BOUNDARY_ID and not out:
            continue
        if not out or out[-1] != t:
            out.append(t)
    while out and out[-1] == WORD_BOUNDARY_ID:
        out.pop()
    return out


def _per(a: list[int], b: list[int]) -> float:
    # Normalized by the shorter decode: fails closed when one teacher hears much less.
    return edit_distance(a, b) / max(1, min(len(a), len(b)))


def evaluate_consensus_clip(
    t1_out: dict[str, Any],
    t2_out: dict[str, Any],
    *,
    thresholds: ReclaimThresholds = ReclaimThresholds(),
    w1: float = 0.55,
    w2: float = 0.45,
    temp1: float = 1.0,
    temp2: float = 1.0,
    duration_s: float | None = None,
    projectors: dict | None = None,
    timing_topk: int = 4,
) -> tuple[bool, str, dict[str, Any] | None]:
    """Gate one clip on two teachers' unpadded outputs (v2 Super-Teacher output keys, one clip).

    Returns `(accepted, reason, record)`. `record` holds the as-said targets and the packed
    Parquet teacher targets (`record["teacher"]`); identity fields are added by `reclaimed_record`.
    Hidden states come from Teacher 1 only (two backbones' hidden spaces cannot be averaged).
    """
    th = thresholds
    total = w1 + w2
    w1, w2 = w1 / total, w2 / total
    lp1, lp2 = _np(t1_out["log_probs"]), _np(t2_out["log_probs"])
    tl1, tl2 = _np(t1_out["timing_log_probs"]), _np(t2_out["timing_log_probs"])
    # Frontends may disagree by up to two 40 ms frames (four 20 ms frames); anything more is a different clip.
    if abs(len(lp1) - len(lp2)) > 2 or abs(len(tl1) - len(tl2)) > 4:
        return False, "frame_grid_mismatch", None
    t40, t20 = len(lp1), len(tl1)
    if duration_s is None:
        duration_s = t20 * FRAME_MS_20 / 1000.0
    if not duration_s >= th.min_duration_s:
        return False, "too_short", None
    if not duration_s <= th.max_duration_s:
        return False, "too_long", None

    import torch
    lp1_t, lp2_t = torch.from_numpy(lp1), torch.from_numpy(lp2)
    aln_spikes = align_ctc_posteriors(lp1_t, lp2_t, t1_20=t20, t2_20=len(tl2))
    idx40 = aln_spikes.idx40.numpy()
    idx20 = aln_spikes.idx20.numpy()
    lp40 = fuse_ctc_log_probs(lp1_t, lp2_t[aln_spikes.idx40], w1=w1, w2=w2, temp1=temp1, temp2=temp2).numpy()
    ss = _pool_categorical(t1_out.get("speech_state_logits"), t2_out.get("speech_state_logits"),
                           w1, w2, 1.0, 1.0, t20, idx2=idx20)
    if ss is None:
        return False, "missing_speech_state", None
    conf_logit = _pool_binary(t1_out["conf_logits"], t2_out["conf_logits"], w1, w2, 1.0, 1.0, t20, idx2=idx20)

    active = ss.argmax(axis=-1) == SPEECH
    active_ratio = float(active.mean()) if t20 else 0.0
    conf_p = 1.0 / (1.0 + np.exp(-np.clip(conf_logit, -30.0, 30.0)))
    mean_conf = float(conf_p[active].mean()) if active.any() else 0.0

    ids1, ids2 = _as_said_ids(lp1.argmax(-1)), _as_said_ids(lp2.argmax(-1))
    ids = _as_said_ids(lp40.argmax(-1))
    phones = [t for t in ids if t != WORD_BOUNDARY_ID]
    phone_per = _per([t for t in ids1 if t != WORD_BOUNDARY_ID], [t for t in ids2 if t != WORD_BOUNDARY_ID])
    full_per = _per(ids1, ids2)
    metrics = {"active_speech_ratio": round(active_ratio, 5), "mean_conf": round(mean_conf, 5),
               "inter_teacher_per": round(phone_per, 5), "inter_teacher_full_per": round(full_per, 5),
               "median_lag_40ms": round(float(aln_spikes.lag_40ms), 3),
               "n_phones": len(phones)}

    reason = None
    if not active_ratio >= th.min_active_speech:
        reason = "low_active_speech"
    elif len(phones) < th.min_phones:
        reason = "too_few_phones"
    elif not phone_per <= th.max_inter_teacher_per:
        reason = "inter_teacher_phone_per"
    elif not full_per <= th.max_inter_teacher_full_per:
        reason = "inter_teacher_full_per"
    elif not mean_conf >= th.min_mean_conf:
        reason = "low_conf"
    if reason:
        return False, reason, {"metrics": metrics}

    aln = ctc_viterbi_align(lp40, ids, T_20=t20)
    cuts = extract_word_cuts_ms(ids, aln)
    timing_ids = np.full(t20, BLANK_ID, dtype=np.uint8)
    for k, (s20, e20) in enumerate(aln.token_spans_20ms):
        timing_ids[s20:e20] = ids[k]
    end_ms = duration_s * 1000.0
    word_cuts = [[c["word_idx"], float(c["start_ms"]), float(min(c["end_ms"], end_ms))] for c in cuts]
    phone_cuts = [[s20 * FRAME_MS_20, min(e20 * FRAME_MS_20, end_ms)]
                  for tok, (s20, e20) in zip(ids, aln.token_spans_20ms) if tok != WORD_BOUNDARY_ID]

    def pair(key, t1_val=1.0, t2_val=1.0):
        return _pool_categorical(t1_out.get(key), t2_out.get(key), w1, w2, t1_val, t2_val, t20, idx2=idx20)

    packed = pack_teacher_targets(
        log_probs_40ms=lp40,
        hidden_40ms={layer: _np(h)[:t40] for layer, h in (t1_out.get("hidden_40ms") or {}).items()},
        timing_log_probs_20ms=pair("timing_log_probs", temp1, temp2),
        gem_logits_20ms=pair("gem_logits"),
        boundary_logits_20ms=_pool_binary(t1_out["boundary_logits"], t2_out["boundary_logits"],
                                          w1, w2, 1.0, 1.0, t20, idx2=idx20),
        conf_logits_20ms=conf_logit,
        tafkheem_logits_20ms=pair("tafkheem_logits"),
        ghunna_logits_20ms=pair("ghunna_logits"),
        qalqalah_logits_20ms=pair("qalqalah_logits"),
        speech_state_logits_20ms=ss,
        timing_aligned_ids_20ms=timing_ids,
        projectors=projectors,
        timing_topk=timing_topk,
    )
    record = {
        "bucket": BUCKET, "source": SOURCE, "target_kind": TARGET_KIND,
        "ref_v3_ids": ids, "aux": None, "duration_s": round(float(duration_s), 4),
        "word_cuts_ms": word_cuts, "phone_cuts_ms": phone_cuts,
        **metrics,
        "ensemble": {"w1": round(w1, 4), "w2": round(w2, 4), "temp1": temp1, "temp2": temp2,
                     "t1_ids": ids1, "t2_ids": ids2},
        "metrics": metrics,
        # Parquet row body in the exact `modal/v2_teacher_extract.py` schema.
        "teacher": {"teacher_ids": ids, "teacher_per": 0.0,
                    "word_cuts_ms": json.dumps(cuts, separators=(",", ":")), **packed},
    }
    return True, "accepted", record


# ---------------------------------------------------------------------------
# Firewall, deduplication and identity
# ---------------------------------------------------------------------------

def sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def pcm16(wave) -> np.ndarray:
    # Byte-identical to `v2_corpus_manifest.pcm16`, so hashes dedup against corpus-v2.
    return np.clip(np.rint(np.asarray(wave) * 32768), -32768, 32767).astype("<i2")


def pcm_sha256(wave) -> str:
    return sha256(pcm16(wave).tobytes())


def load_firewall(path: str | Path = BLOCKLIST_PATH) -> dict[str, set[str]]:
    """`bench_v2_blocklist.json` as lookup sets: held-out UIDs/keys, speakers, sources, qdat PCM hashes.

    `uids` holds every gold-per-v1 `shard:row` tlog key; `reciters` holds every held-out speaker
    (help eval, qdat prefixes, Juz 1-13, field-eval contributors) and named reciter.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing blocklist {path}")  # never run without the firewall
    sets = load_blocklist_sets(path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    sets["pcm_sha256"] = set(doc["qdatBench"]["pcmSha256"])
    if not doc["goldPerV1"]["tlogKeys"] or not sets["uids"] or not sets["reciters"]:
        raise ValueError("blocklist is empty; refusing to run")
    return sets


def firewall_reason(firewall: dict[str, set[str]], *, key: str = "", speaker: str = "", uid: str = "",
                    audio_sha256: str = "", source: str = TLOG_REPO) -> str | None:
    low = source.lower()
    if any(pattern in low for pattern in firewall["forbidden_patterns"]):
        return "forbidden_source"
    if key and key.strip().lower() in firewall["uids"]:
        return "gold_tlog_row"
    if uid and uid.strip().lower() in firewall["uids"]:
        return "blocked_uid"
    if speaker and str(speaker).strip().lower() in firewall["reciters"]:
        return "blocked_speaker"
    if audio_sha256 and audio_sha256 in firewall["pcm_sha256"]:
        return "qdat_eval_hash"
    return None


def tlog_key(row: dict) -> str:
    return f"{row['shard']}:{int(row['row'])}"


def is_candidate_tlog_row(
    pass1_row: dict,
    *,
    already_ingested_keys: set[str],
    blocklist: dict[str, set[str]],
    thresholds: ReclaimThresholds = ReclaimThresholds(),
) -> tuple[bool, str]:
    """Row-level gate on a `/tlog/pass1/<shard>.parquet` row, before any audio is read.

    `blocklist` is `load_firewall()`; `already_ingested_keys` is `load_ingested_keys()`.
    """
    if why := firewall_reason(blocklist, key=tlog_key(pass1_row), speaker=pass1_row.get("rec_id") or ""):
        return False, why
    if tlog_key(pass1_row) in already_ingested_keys:
        return False, "already_ingested"
    status = pass1_row.get("status")
    if status != "ok":
        return False, status or "unknown_status"
    duration = pass1_row.get("duration_s")
    if duration is None or not duration >= thresholds.min_duration_s:
        return False, "too_short"
    if not duration <= thresholds.max_duration_s:
        return False, "too_long"
    if not pass1_row.get("hyp"):
        return False, "empty"
    return True, "eligible"


def load_ingested_keys(corpus_manifest_path: str | Path, tlog_clean_path: str | Path | None = None) -> set[str]:
    """UIDs and PCM hashes already in `corpus-v2`, plus every clean-match `shard:row` key."""
    keys: set[str] = set()
    # ponytail: one in-memory set (~1 GB at 3M rows); move to sqlite if the corpus grows 5x.
    for entry in iter_manifest_entries(corpus_manifest_path):
        for k in ("uid", "audio_sha256", "original_audio_sha256"):
            if entry.get(k):
                keys.add(str(entry[k]))
    if tlog_clean_path and Path(tlog_clean_path).exists():
        # Every human clean-match row was v2's to ingest; never count it twice.
        with open(tlog_clean_path) as f:
            keys.update(f"{r['shard']}:{int(r['row'])}" for r in map(json.loads, f)
                        if r.get("bucket") == "clean-match")
    return keys


def reclaimed_uid(shard: str, row: int) -> str:
    return sha256(f"{SOURCE}:data/{shard}.parquet:{int(row)}".encode())


def reclaimed_record(pass1_row: dict, audio_sha256: str, consensus: dict) -> dict:
    """The tar JSON row: consensus targets plus identity. Never canonical text or ayah."""
    shard, row = pass1_row["shard"], int(pass1_row["row"])
    out = {k: v for k, v in consensus.items() if k not in ("teacher", "metrics")}
    out.update(
        uid=reclaimed_uid(shard, row), license=TLOG_LICENSE, revision=TLOG_REVISION,
        tlog_key=f"{shard}:{row}", reciter_id=None,
        # Same speaker hash as v2 tlog rows, so speaker-disjoint splits still line up.
        speaker_id=sha256(f"{TLOG_REPO}:{pass1_row.get('rec_id') or f'data/{shard}.parquet:{row}'}".encode()),
        surah=None, ayah=None, ayah_end=None, audio_sha256=audio_sha256, original_audio_sha256=audio_sha256,
        waqf_final=False, per_est=None, len_ratio=None, is_resegmented=False,
    )
    validate_reclaimed_record(out)
    return out


def validate_reclaimed_record(row: dict) -> None:
    """Fail closed on anything that could smuggle canonical targets into the reclaimed bucket."""
    if row.get("target_kind") != TARGET_KIND or row.get("source") != SOURCE or row.get("bucket") != BUCKET:
        raise ValueError("reclaimed row must be ensemble as-said phone_crowd")
    if row.get("aux") is not None or row.get("surah") is not None or row.get("ayah") is not None:
        raise ValueError("reclaimed row must never carry canonical aux or ayah identity")
    ids = row.get("ref_v3_ids") or []
    if any(type(i) is not int or not 1 <= i < VOCAB_SIZE for i in ids):
        raise ValueError("invalid atomic labels")
    if any(x == y for x, y in zip(ids, ids[1:])) or (ids and WORD_BOUNDARY_ID in (ids[0], ids[-1])):
        raise ValueError("as-said labels must be collapsed and boundary-trimmed")
    if sum(i != WORD_BOUNDARY_ID for i in ids) < ReclaimThresholds.min_phones:
        raise ValueError("too few as-said phones")
    if not 0 < float(row.get("duration_s", 0)) <= 30.001:
        raise ValueError("invalid duration")
    if len(str(row.get("audio_sha256", ""))) != 64 or len(str(row.get("uid", ""))) != 64:
        raise ValueError("invalid uid or audio hash")
    prev = -1
    for wi, start, end in row.get("word_cuts_ms") or []:
        if wi <= prev or not 0 <= start < end <= row["duration_s"] * 1000 + 1:
            raise ValueError("invalid word cuts")
        prev = wi


def flac_bytes(wave) -> bytes:
    import soundfile as sf
    buf = io.BytesIO()
    sf.write(buf, pcm16(wave), SR, format="FLAC", subtype="PCM_16")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Shard + Parquet writers and the manifest overlay
# ---------------------------------------------------------------------------

def _parquet_row(rec: dict, teacher: dict) -> dict:
    return {"uid": rec["uid"], "bucket": rec["bucket"], "source": rec["source"], "reciter_id": "",
            "surah": 0, "ayah": 0, "duration_s": rec["duration_s"],
            "inter_teacher_per": rec["inter_teacher_per"], "mean_conf": rec["mean_conf"],
            "active_speech_ratio": rec["active_speech_ratio"], **teacher}


def write_reclaimed_shard(
    tar_path: str | Path,
    parquet_path: str | Path,
    records_with_audio: Iterable[tuple[dict, bytes, dict]],
    *,
    volume_root: str | Path = "/data",
    extraction_config: dict | None = None,
) -> list[dict]:
    """Write one tar (`UID.flac`, `UID.json`) and its teacher-target Parquet; return index entries.

    `records_with_audio` yields `(tar_json_row, flac_bytes, teacher_parquet_body)`.
    Both files appear atomically (`.tmp` then rename). Index entries carry tar byte ranges and a
    `tar` path relative to `volume_root`, the `corpus-v2` `entries.jsonl` shape.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    tar_path, parquet_path = Path(tar_path), Path(parquet_path)
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    tar_tmp, pq_tmp = Path(f"{tar_path}.tmp"), Path(f"{parquet_path}.tmp")
    # Resolved, so `/data/shards` (an alias flipped by each v2 finalize) never strands these entries.
    tar_rel = str(tar_path.parent.resolve().relative_to(Path(volume_root).resolve()) / tar_path.name)
    index, rows, seen = [], [], set()
    try:
        with tarfile.open(tar_tmp, "w") as tar:
            for rec, flac, teacher in records_with_audio:
                validate_reclaimed_record(rec)
                if rec["uid"] in seen:
                    raise ValueError("duplicate reclaimed UID in shard")
                seen.add(rec["uid"])
                loc = {}
                for suffix, payload in (("flac", flac),
                                        ("json", json.dumps(rec, ensure_ascii=False, sort_keys=True).encode())):
                    info = tarfile.TarInfo(f"{rec['uid']}.{suffix}")
                    info.size, info.mtime = len(payload), 0
                    tar.addfile(info, io.BytesIO(payload))
                    loc[f"{suffix}_offset"] = tar.offset - -(-len(payload) // 512) * 512
                    loc[f"{suffix}_size"] = len(payload)
                omit = {"word_cuts_ms", "phone_cuts_ms", "ensemble", "aux"}
                index.append({**{k: v for k, v in rec.items() if k not in omit}, **loc,
                              "tar": tar_rel})
                rows.append(_parquet_row(rec, teacher))
        if not rows:
            raise ValueError("refusing to write an empty reclaimed shard")
        table = pa.Table.from_pylist(rows)
        idx = table.schema.get_field_index("teacher_ids")
        table = table.set_column(idx, "teacher_ids", table.column("teacher_ids").cast(pa.list_(pa.int64())))
        writer = pq.ParquetWriter(pq_tmp, table.schema, compression="zstd", compression_level=3,
                                  write_statistics=False, use_dictionary=False)
        writer.write_table(table, row_group_size=1)
        stats = {"rows": len(rows), "hours": round(sum(r["duration_s"] for r in rows) / 3600, 6)}
        writer.add_key_value_metadata({
            "tilawa_stats": json.dumps(stats),
            "tilawa_config": json.dumps(extraction_config, sort_keys=True),
            "tilawa_uids": json.dumps([r["uid"] for r in rows], separators=(",", ":")),
        })
        writer.close()
        os.replace(tar_tmp, tar_path)
        os.replace(pq_tmp, parquet_path)
    finally:
        tar_tmp.unlink(missing_ok=True)
        pq_tmp.unlink(missing_ok=True)
    return index


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def merge_reclaimed_into_manifest_overlay(
    base_manifest_path: str | Path,
    reclaimed_index_path: str | Path,
    out_manifest_path: str | Path,
    *,
    blocklist_path: str | Path = BLOCKLIST_PATH,
    dedup_audio_hashes: bool = False,
) -> dict:
    """Write `out_manifest_path` (+ `<stem>.entries.jsonl`) = base entries + reclaimed entries.

    Never touches the base manifest. Always raises on any duplicate UID, any blocklist hit,
    or any reclaimed entry that is not an as-said ensemble row. Duplicate audio hashes raise
    by default, or are skipped when `dedup_audio_hashes=True` (real `tlog` shards contain
    cross-shard and base-corpus duplicate PCM clips).
    """
    import hashlib

    base_path, out = Path(base_manifest_path), Path(out_manifest_path)
    if out.resolve() == base_path.resolve():
        raise ValueError("overlay must not overwrite the base manifest")
    firewall = load_firewall(blocklist_path)

    entries_path = out.with_name(out.stem + ".entries.jsonl")
    tmp = entries_path.with_name(entries_path.name + ".tmp")
    entries_path.parent.mkdir(parents=True, exist_ok=True)
    uids, hashes = set(), set()
    counts = {"base": 0, "base_s": 0.0, "reclaimed": 0, "reclaimed_s": 0.0, "skipped_dup_audio": 0}
    digest = hashlib.sha256()
    try:
        with open(tmp, "w") as stream:
            def emit(entry: dict) -> None:
                line = json.dumps(entry, ensure_ascii=False) + "\n"
                stream.write(line)
                digest.update(line.encode())

            for entry in iter_manifest_entries(base_path):
                if entry.get("uid") in uids:
                    raise ValueError("duplicate UID in base manifest")
                uids.add(entry.get("uid"))
                hashes.update(str(entry[k]) for k in ("audio_sha256", "original_audio_sha256") if entry.get(k))
                if "tar" in entry:
                    entry.pop("tar_path", None)  # re-resolved from `tar` on read
                emit(entry)
                counts["base"] += 1
                counts["base_s"] += float(entry.get("duration_s") or 0)
            with open(reclaimed_index_path) as index:
                for line in index:
                    if not line.strip():
                        continue
                    entry = json.loads(line)
                    if (entry.get("target_kind") != TARGET_KIND or entry.get("source") != SOURCE
                            or entry.get("surah") is not None or entry.get("aux") is not None):
                        raise ValueError(f"non as-said reclaimed entry {entry.get('uid')}")
                    if is_blocked_entry(entry, firewall) or firewall_reason(
                            firewall, key=entry["tlog_key"], uid=entry["uid"], source=entry["source"],
                            audio_sha256=entry["audio_sha256"]):
                        raise ValueError(f"blocklist hit for {entry['uid']}")
                    if entry["uid"] in uids:
                        raise ValueError(f"duplicate UID {entry['uid']}")
                    if entry["audio_sha256"] in hashes:
                        if dedup_audio_hashes:
                            counts["skipped_dup_audio"] += 1
                            continue
                        raise ValueError(f"duplicate audio hash for {entry['uid']}")
                    uids.add(entry["uid"])
                    hashes.add(entry["audio_sha256"])
                    emit(entry)
                    counts["reclaimed"] += 1
                    counts["reclaimed_s"] += float(entry["duration_s"])
        os.replace(tmp, entries_path)
    finally:
        tmp.unlink(missing_ok=True)

    base_doc = json.loads(base_path.read_text())
    if not isinstance(base_doc, dict):
        base_doc = {}
    doc = {k: v for k, v in base_doc.items() if k not in ("entries", "clips", "items", "entries_path",
                                                          "entries_sha256", "sources")}
    doc.update(
        schema=OVERLAY_SCHEMA, base_manifest=str(base_path), base_schema=base_doc.get("schema"),
        entries_path=str(entries_path), entries_sha256=digest.hexdigest(),
        utterances=counts["base"] + counts["reclaimed"],
        hours=(counts["base_s"] + counts["reclaimed_s"]) / 3600,
        reclaimed={"source": SOURCE, "target_kind": TARGET_KIND, "bucket": BUCKET,
                   "tlog_revision": TLOG_REVISION, "utterances": counts["reclaimed"],
                   "hours": counts["reclaimed_s"] / 3600,
                   "skipped_duplicate_audio_hashes": counts["skipped_dup_audio"]},
        verification={"uid_duplicates": 0, "audio_hash_duplicates": 0, "blocklist_hits": 0,
                      "canonical_targets": 0},
    )
    _write_atomic(out, json.dumps(doc, indent=2))
    return doc


__all__ = [
    "BUCKET", "SOURCE", "TARGET_KIND", "TLOG_REVISION", "ReclaimThresholds", "evaluate_consensus_clip",
    "firewall_reason", "flac_bytes", "is_candidate_tlog_row", "load_firewall", "load_ingested_keys", "merge_reclaimed_into_manifest_overlay",
    "pcm_sha256", "reclaimed_record", "reclaimed_uid", "validate_reclaimed_record", "write_reclaimed_shard",
]
