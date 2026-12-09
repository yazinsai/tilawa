# /// script
# requires-python = ">=3.12"
# dependencies = ["torch", "transformers", "numpy", "scipy", "pyarrow", "soundfile", "pytest"]
# ///
"""Phase 1C tlog as-said reclamation: consensus gates, firewall, dedup, tar/Parquet/overlay roundtrip.

    uv run --python 3.12 --with torch --with transformers --with numpy --with scipy --with pyarrow \\
        --with soundfile --with pytest pytest tools/test_v3_tlog_reclaim.py -v
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

from v2_teacher_model import WORD_BOUNDARY_ID, unpack_teacher_targets  # noqa: E402
from v2_training_data import (TeacherTargetIndex, full_record, iter_manifest_entries,  # noqa: E402
                              iter_shard_rows, read_wave, write_teacher_index)
from v3_tlog_reclaim import (BUCKET, SOURCE, TARGET_KIND, ReclaimThresholds, evaluate_consensus_clip,  # noqa: E402
                             firewall_reason, flac_bytes, is_candidate_tlog_row, load_firewall,
                             load_ingested_keys, merge_reclaimed_into_manifest_overlay, pcm_sha256,
                             reclaimed_record, reclaimed_uid, validate_reclaimed_record, write_reclaimed_shard)

SR = 16_000
B = WORD_BOUNDARY_ID
# 10 as-said words, 40 phones: one phone substitution is 2.5% phone PER.
WORDS = [[3, 31, 13, 32], [24, 34, 26, 33], [11, 31, 12, 35], [28, 31, 4, 32], [7, 33, 25, 31],
         [9, 34, 22, 32], [14, 31, 23, 33], [26, 36, 6, 31], [19, 32, 21, 31], [27, 34, 29, 33]]
IDS = [t for i, w in enumerate(WORDS) for t in ([B] if i else []) + w]
FIREWALL = load_firewall()


def frames(ids: list[int]) -> list[int]:
    seq = [0, 0]
    for t in ids:
        seq += [t, t, 0]
    return seq + [0, 0]


def teacher_out(ids=IDS, *, speech=1.0, conf=0.95, extra_frames=0, speech_state=True, seed=0,
                drop_boundaries=0) -> dict:
    f40 = frames(ids) + [0] * extra_frames
    for i in [i for i, t in enumerate(f40) if t == B][:2 * drop_boundaries]:
        f40[i] = 0  # the teacher hears the words but no word break; same frame count
    t40, t20 = len(f40), 2 * len(f40)
    lp = np.full((t40, 38), -12.0, dtype=np.float32)
    lp[np.arange(t40), f40] = 0.0
    timing = np.repeat(lp, 2, axis=0)
    n_speech = int(round(speech * t20))
    ss = np.tile(np.array([5.0, -5.0, -5.0], dtype=np.float32), (t20, 1))
    ss[:n_speech] = [-5.0, 5.0, -5.0]
    out = {"log_probs": lp, "timing_log_probs": timing,
           "gem_logits": np.zeros((t20, 2), np.float32), "boundary_logits": np.zeros(t20, np.float32),
           "conf_logits": np.full(t20, np.log(conf / (1 - conf)), np.float32),
           "tafkheem_logits": np.zeros((t20, 3), np.float32),
           "hidden_40ms": {12: np.random.default_rng(seed).standard_normal((t40, 16)).astype(np.float32)}}
    if speech_state:
        out["speech_state_logits"] = ss
    return out


def substitute(ids: list[int], n: int) -> list[int]:
    out, done = list(ids), 0
    for i, t in enumerate(out):
        if done < n and t not in (B, 30) and out[i - 1] != 30 and (i + 1 == len(out) or out[i + 1] != 30):
            out[i] = 30
            done += 1
    return out


# ---------------------------------------------------------------------------
# Consensus gates
# ---------------------------------------------------------------------------

def test_consensus_accepts_and_labels_as_said_only() -> None:
    ok, reason, rec = evaluate_consensus_clip(teacher_out(), teacher_out(seed=1))
    assert ok and reason == "accepted"
    assert rec["ref_v3_ids"] == IDS
    assert rec["target_kind"] == TARGET_KIND == "ensemble_as_said_reclaimed"
    assert rec["aux"] is None and rec["bucket"] == BUCKET and rec["source"] == SOURCE
    assert rec["inter_teacher_per"] == 0 and rec["active_speech_ratio"] == 1.0
    assert rec["mean_conf"] == pytest.approx(0.95, abs=1e-3)
    assert [c[0] for c in rec["word_cuts_ms"]] == list(range(len(WORDS)))
    assert len(rec["phone_cuts_ms"]) == 40
    unpacked = unpack_teacher_targets(rec["teacher"])
    assert unpacked["log_probs_40ms"].shape == (len(frames(IDS)), 38)
    assert 12 in unpacked["hidden_40ms"] and "speech_state_p_20ms" in unpacked
    assert rec["teacher"]["teacher_ids"] == IDS


def test_ensemble_follows_heavier_teacher_within_tolerance() -> None:
    t2_ids = substitute(IDS, 1)  # 1/40 = 2.5% phone PER, under the 3% gate
    ok, _, rec = evaluate_consensus_clip(teacher_out(), teacher_out(t2_ids))
    assert ok and rec["ref_v3_ids"] == IDS and rec["inter_teacher_per"] == pytest.approx(0.025)
    ok, _, rec = evaluate_consensus_clip(teacher_out(), teacher_out(t2_ids), w1=0.4, w2=0.6)
    assert ok and rec["ref_v3_ids"] == t2_ids


@pytest.mark.parametrize("t1, t2, kwargs, reason", [
    (dict(speech=0.3), dict(speech=0.3), {}, "low_active_speech"),
    ({}, dict(ids=substitute(IDS, 2)), {}, "inter_teacher_phone_per"),
    ({}, dict(drop_boundaries=5), {}, "inter_teacher_full_per"),
    (dict(conf=0.6), dict(conf=0.6), {}, "low_conf"),
    ({}, {}, dict(duration_s=0.8), "too_short"),
    ({}, {}, dict(duration_s=30.5), "too_long"),
    (dict(ids=[3, 31, 13]), dict(ids=[3, 31, 13]), dict(duration_s=2.0), "too_few_phones"),
    ({}, dict(extra_frames=3), {}, "frame_grid_mismatch"),
    (dict(speech_state=False), dict(speech_state=False), {}, "missing_speech_state"),
])
def test_consensus_rejects_each_gate(t1, t2, kwargs, reason) -> None:
    ok, got, rec = evaluate_consensus_clip(teacher_out(**t1), teacher_out(**t2), **kwargs)
    assert not ok and got == reason
    assert rec is None or "ref_v3_ids" not in rec


def test_one_frame_grid_offset_is_aligned() -> None:
    ok, reason, rec = evaluate_consensus_clip(teacher_out(), teacher_out(extra_frames=1))
    assert ok, reason
    assert rec["teacher"]["n_frames_40ms"] == len(frames(IDS))


def test_thresholds_are_configurable() -> None:
    th = ReclaimThresholds(min_mean_conf=0.97)
    assert evaluate_consensus_clip(teacher_out(), teacher_out(), thresholds=th)[1] == "low_conf"


# ---------------------------------------------------------------------------
# Canonical-text firewall on records
# ---------------------------------------------------------------------------

def _record(row=7, shard="unclean-99999-of-00332", ids=IDS, **pass1):
    ok, _, rec = evaluate_consensus_clip(teacher_out(ids), teacher_out(ids))
    assert ok
    wave = np.random.default_rng(row).standard_normal(int(rec["duration_s"] * SR)).astype(np.float32) * 0.1
    rec["duration_s"] = round(len(wave) / SR, 4)
    row = {"shard": shard, "row": row, "rec_id": f"spk{row}", **pass1}
    return reclaimed_record(row, pcm_sha256(wave), rec), wave, rec["teacher"]


def test_reclaimed_record_never_carries_canonical_text() -> None:
    canonical = [5, 6, 7, 8, 9]
    rec, _, _ = _record(surah=2, ayah=255, ref="canonical text", ref_v3_ids=canonical)
    assert rec["target_kind"] == "ensemble_as_said_reclaimed" and rec["aux"] is None
    assert rec["surah"] is None and rec["ayah"] is None and rec["ref_v3_ids"] == IDS
    assert "ref" not in rec and rec["uid"] == reclaimed_uid("unclean-99999-of-00332", 7)
    for bad in ({"aux": {"gem": [0] * len(IDS)}}, {"surah": 2}, {"target_kind": "aligned_clean_tlog"},
                {"ref_v3_ids": [B, *IDS]}, {"ref_v3_ids": [3, 3, 31, 13, 32]}):
        with pytest.raises(ValueError):
            validate_reclaimed_record({**rec, **bad})


# ---------------------------------------------------------------------------
# Row gates, firewall and dedup
# ---------------------------------------------------------------------------

def _pass1(**kw) -> dict:
    return {"shard": "unclean-99999-of-00332", "row": 3, "status": "ok", "duration_s": 4.2,
            "hyp": "abc", "rec_id": "spk", **kw}


@pytest.mark.parametrize("kw, reason", [
    ({}, "eligible"),
    (dict(status="decode_failed"), "decode_failed"),
    (dict(status="too_long", duration_s=75.0), "too_long"),
    (dict(duration_s=0.6), "too_short"),
    (dict(duration_s=None), "too_short"),
    (dict(duration_s=31.0), "too_long"),
    (dict(hyp=""), "empty"),
    (dict(hyp=None), "empty"),
])
def test_pass1_row_gates(kw, reason) -> None:
    ok, got = is_candidate_tlog_row(_pass1(**kw), already_ingested_keys=set(), blocklist=FIREWALL)
    assert got == reason and ok == (reason == "eligible")


def test_firewall_blocks_gold_keys_and_held_out_speakers() -> None:
    doc = json.loads((ROOT / "tools/bench_v2_blocklist.json").read_text())
    gold = doc["goldPerV1"]["tlogKeys"]
    assert len(gold) == 191
    for key in gold:
        shard, row = key.rsplit(":", 1)
        assert is_candidate_tlog_row(_pass1(shard=shard, row=int(row)), already_ingested_keys=set(),
                                     blocklist=FIREWALL) == (False, "gold_tlog_row")
    lists = [doc["helpV1Eval"]["speakersAll"], doc["juz1To13Private"]["speakers"],
             doc["fieldEvalV2"]["contributorHashes"], doc["qdatBench"]["speakerPrefixes"]]
    for spk in [ids[0] for ids in lists if ids]:
        assert is_candidate_tlog_row(_pass1(rec_id=spk), already_ingested_keys=set(),
                                     blocklist=FIREWALL) == (False, "blocked_speaker")
    assert firewall_reason(FIREWALL, audio_sha256=doc["qdatBench"]["pcmSha256"][0]) == "qdat_eval_hash"
    assert firewall_reason(FIREWALL, source="Quran-Lab/whatever") == "forbidden_source"
    assert firewall_reason(FIREWALL, key="unclean-99999-of-00332:3", speaker="spk") is None


def test_firewall_fails_closed_without_blocklist(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_firewall(tmp_path / "missing.json")


def _base_manifest(root: Path, *, uid="a" * 64, audio="b" * 64, original="c" * 64) -> Path:
    tar = root / "shards/phone_crowd/tarteel-ai--tlog/shard-0000.tar"
    tar.parent.mkdir(parents=True, exist_ok=True)
    tar.touch()
    entries = root / "generations/run/entries.jsonl"
    entries.parent.mkdir(parents=True, exist_ok=True)
    entries.write_text(json.dumps({"uid": uid, "source": "tarteel-ai/tlog", "bucket": "phone_crowd",
                                   "duration_s": 3.0, "audio_sha256": audio, "original_audio_sha256": original,
                                   "tar": str(tar.relative_to(root))}) + "\n")
    base = root / "manifests/corpus-v2.json"
    base.parent.mkdir(parents=True, exist_ok=True)
    base.write_text(json.dumps({"schema": "tilawa-corpus-v2/1", "entries_path": str(entries.relative_to(root)),
                                "hours": 3.0 / 3600}))
    return base


def test_dedup_against_corpus_v2_uids_hashes_and_clean_matches(tmp_path: Path) -> None:
    base = _base_manifest(tmp_path)
    clean = tmp_path / "manifest-s1.jsonl"
    clean.write_text("\n".join(json.dumps(r) for r in [
        {"bucket": "clean-match", "shard": "unclean-99999-of-00332", "row": 3},
        {"bucket": "deviant", "shard": "unclean-99999-of-00332", "row": 4}]) + "\n")
    keys = load_ingested_keys(base, clean)
    assert {"a" * 64, "b" * 64, "c" * 64, "unclean-99999-of-00332:3"} <= keys
    assert "unclean-99999-of-00332:4" not in keys
    assert is_candidate_tlog_row(_pass1(row=3), already_ingested_keys=keys,
                                 blocklist=FIREWALL) == (False, "already_ingested")
    assert is_candidate_tlog_row(_pass1(row=4), already_ingested_keys=keys, blocklist=FIREWALL)[0]


def test_pcm_hash_matches_corpus_v2() -> None:
    pytest.importorskip("rapidfuzz")
    from v2_corpus_manifest import pcm_sha256 as v2_hash
    wave = np.random.default_rng(3).standard_normal(SR).astype(np.float32) * 0.3
    assert pcm_sha256(wave) == v2_hash(wave)


# ---------------------------------------------------------------------------
# Tar + Parquet + UID index + overlay roundtrip
# ---------------------------------------------------------------------------

def _write_shard(root: Path, records) -> tuple[Path, Path, list[dict]]:
    tar = root / "shards/phone_crowd/tlog_reclaimed_v3/unclean-99999-of-00332.tar"
    parquet = root / "teacher-targets/v3/phone_crowd/tlog_reclaimed_v3/unclean-99999-of-00332.parquet"
    index = write_reclaimed_shard(tar, parquet, [(r, flac_bytes(w), t) for r, w, t in records],
                                  volume_root=root, extraction_config={"version": "test"})
    return tar, parquet, index


def test_full_roundtrip_tar_parquet_index_overlay(tmp_path: Path) -> None:
    records = [_record(row=i) for i in (1, 2)]
    tar, parquet, index = _write_shard(tmp_path, records)

    rows = list(iter_shard_rows(tar))
    assert [r["uid"] for r in rows] == [r["uid"] for r, _, _ in records]
    for row, (rec, wave, _) in zip(rows, records):
        assert row["ref_v3_ids"] == IDS and row["aux"] is None and row["target_kind"] == TARGET_KIND
        assert np.array_equal(np.rint(read_wave(row) * 32768).astype("<i2"), np.rint(wave * 32768).astype("<i2"))

    with pq.ParquetFile(parquet) as pf:
        meta = pf.metadata.metadata
        assert json.loads(meta[b"tilawa_uids"]) == [r["uid"] for r, _, _ in records]
        assert json.loads(meta[b"tilawa_stats"])["rows"] == 2
        assert pf.schema_arrow.field("teacher_ids").type.value_type.bit_width == 64
    prow = pq.read_table(parquet).to_pylist()[1]
    assert prow["uid"] == records[1][0]["uid"] and prow["teacher_ids"] == IDS
    assert unpack_teacher_targets(prow)["timing_ids_20ms"].max() > 0
    assert json.loads(prow["word_cuts_ms"])[0]["word_idx"] == 0

    targets = tmp_path / "teacher-targets/v3"
    write_teacher_index(targets, [parquet])
    lookup = TeacherTargetIndex(targets)
    assert len(lookup) == 2 and lookup[records[0][0]["uid"]] == (str(parquet), 0)

    base = _base_manifest(tmp_path)
    before = base.read_bytes()
    reclaimed = tmp_path / "reclaimed.jsonl"
    reclaimed.write_text("".join(json.dumps(e) + "\n" for e in index))
    overlay_path = tmp_path / "manifests/corpus-v3-reclaimed.json"
    doc = merge_reclaimed_into_manifest_overlay(base, reclaimed, overlay_path)
    assert base.read_bytes() == before
    assert doc["reclaimed"]["utterances"] == 2 and doc["utterances"] == 3
    merged = list(iter_manifest_entries(overlay_path))
    assert [e["uid"] for e in merged[1:]] == [r["uid"] for r, _, _ in records]
    full = full_record(merged[1])
    assert full["ref_v3_ids"] == IDS and full["aux"] is None and full["surah"] is None


def test_overlay_refuses_duplicates_blocklist_and_canonical_rows(tmp_path: Path) -> None:
    (rec, wave, teacher), = [_record(row=1)]
    _, _, index = _write_shard(tmp_path, [(rec, wave, teacher)])
    entry = index[0]
    out = tmp_path / "manifests/corpus-v3-reclaimed.json"
    gold_shard, gold_row = sorted(k for k in FIREWALL["uids"] if k.startswith("unclean-"))[0].rsplit(":", 1)
    cases = [
        (_base_manifest(tmp_path / "dup-uid", uid=entry["uid"]), entry, "duplicate UID"),
        (_base_manifest(tmp_path / "dup-audio", original=entry["audio_sha256"]), entry, "duplicate audio"),
        (_base_manifest(tmp_path / "gold"), {**entry, "tlog_key": f"{gold_shard}:{gold_row}"}, "blocklist"),
        (_base_manifest(tmp_path / "canon"), {**entry, "target_kind": "aligned_clean_tlog"}, "non as-said"),
        (_base_manifest(tmp_path / "ayah"), {**entry, "surah": 1}, "non as-said"),
    ]
    for base, bad, message in cases:
        index_path = base.parent / "reclaimed.jsonl"
        index_path.write_text(json.dumps(bad) + "\n")
        with pytest.raises(ValueError, match=message):
            merge_reclaimed_into_manifest_overlay(base, index_path, out)
        assert not out.exists()
    base = _base_manifest(tmp_path / "self")
    with pytest.raises(ValueError, match="overwrite"):
        merge_reclaimed_into_manifest_overlay(base, index_path, base)

    # With dedup_audio_hashes=True, duplicate PCM hashes are skipped cleanly while blocklist still raises.
    dup_base = _base_manifest(tmp_path / "dup-audio-dedup", original=entry["audio_sha256"])
    dup_idx = dup_base.parent / "reclaimed.jsonl"
    dup_idx.write_text(json.dumps(entry) + "\n")
    doc = merge_reclaimed_into_manifest_overlay(dup_base, dup_idx, out, dedup_audio_hashes=True)
    assert doc["reclaimed"]["utterances"] == 0
    assert doc["reclaimed"]["skipped_duplicate_audio_hashes"] == 1
    assert doc["verification"]["audio_hash_duplicates"] == 0


def test_shard_writer_rejects_duplicates_and_empty(tmp_path: Path) -> None:
    rec = _record(row=1)
    with pytest.raises(ValueError, match="duplicate"):
        _write_shard(tmp_path, [rec, rec])
    with pytest.raises(ValueError, match="empty"):
        _write_shard(tmp_path, [])
    assert not list(tmp_path.rglob("*.tar")) and not list(tmp_path.rglob("*.parquet"))


# ---------------------------------------------------------------------------
# Modal module entrypoints (local only, no cloud)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("flag", ["--dry-run", "--local-smoke"])
def test_modal_module_local_modes_exit_zero(flag: str) -> None:
    proc = subprocess.run([sys.executable, str(ROOT / "modal/v3_tlog_reclaim.py"), flag],
                          capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stderr[-2000:]
    doc = json.loads(proc.stdout[proc.stdout.index("{"):])
    assert doc["mode"] == flag.lstrip("-")
    if flag == "--local-smoke":
        assert doc["agree"]["accepted"] == 3 and doc["disagree"]["accepted"] == 0
        assert doc["overlay"]["verification"]["blocklist_hits"] == 0
