"""CPU-only contract from the finalized Phase 1.1 corpus to exported student."""
import io
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "modal")]

from v2_corpus_manifest import Reference, ShardWriter, index_line, summarize
import v2_teacher_train as teacher
import v2_teacher_extract as extract
import v2_student_train as student
import v2_student_export as export
from v2_training_data import (manifest_entries, full_record, OnlineE3PP, online_entries,
                              load_dev_manifests, prepare_training_data)


@pytest.fixture
def corpus(tmp_path):
    ref = Reference(json.loads((ROOT / "packages/core/assets/ref-v3.json").read_text()))
    gen = tmp_path / "generations/run"
    gen.mkdir(parents=True)
    reports, lines = [], []
    for bi, (bucket, source, license) in enumerate([
        ("clean_mushaf", "fawazahmed0/quran-audio", "cc0-1.0"),
        ("phone_crowd", "help/v1", "consented"), ("broad_arabic", "google/fleurs", "cc-by-4.0")]):
        writer = ShardWriter(gen, bucket, source)
        audio_samples = 0
        for a in range(1, 8):
            ay = ref.by_ayah[(1, a)]
            ids, aux = ref.targets(ay)
            n = len(ay["w"])
            duration = n * .40 + .25
            wave = np.random.default_rng(a+bi*100).normal(0, .08, round(duration * 16000)).astype(np.float32)
            buf = io.BytesIO()
            sf.write(buf, wave, 16000, format="FLAC", subtype="PCM_16")
            samples, _ = sf.read(io.BytesIO(buf.getvalue()), dtype="int16")
            audio_samples += len(samples)
            row = dict(uid=f"{bucket}-{a}", bucket=bucket, source=source, license=license,
                       reciter_id="safe-reciter", speaker_id="safe-speaker", surah=1, ayah=a, ayah_end=a,
                       duration_s=duration, audio_sha256=hashlib.sha256(samples.astype('<i2').tobytes()).hexdigest(), ref_v3_ids=ids, aux=aux,
                       waqf_final=True, word_cuts_ms=[[w, 100+w*400, 450+w*400] for w in range(n)],
                       per_est=.01, len_ratio=1., is_resegmented=False, complete_ayah=True)
            # These synthetic fixture words have exact known phoneme boundaries.
            # Production ingestion preserves the aligner's phone cuts as well.
            from v2_e3pp import word_form
            phone_cuts = []
            for wi in range(n):
                count = len(word_form(1, a, wi, wi == 0, wi == n-1)[0])
                edges = np.linspace(100+wi*400, 450+wi*400, count+1)
                phone_cuts.extend([list(x) for x in zip(edges[:-1], edges[1:])])
            row["phone_cuts_ms"] = phone_cuts
            lines.append(index_line(row, writer.write(row, buf.getvalue()), root=str(tmp_path)))
        writer.close()
        reports.append(dict(source=source, bucket=bucket, license=license, status="ingested",
                            utterances=7, duration_s=audio_samples/16000, audio_samples=audio_samples,
                            shards=[{"path": str(Path(p).relative_to(tmp_path))} for p in writer.paths]))
    (gen / "entries.jsonl").write_text("".join(lines))
    doc = summarize(reports, {"counts": {}}, complete=True, target_hours=0)
    doc["entries_path"] = "generations/run/entries.jsonl"
    manifest = tmp_path / "manifests/corpus-v2.json"
    manifest.parent.mkdir()
    manifest.write_text(json.dumps(doc))
    # Same symlink finalize publishes on the volume.
    (tmp_path / "shards").symlink_to(gen / "shards", target_is_directory=True)
    return tmp_path, manifest


def config(base, corpus):
    root, manifest = corpus
    return {**base, "manifest_path": str(manifest), "shards_root": str(root / "shards"),
            "blocklist_path": str(ROOT / "tools/bench_v2_blocklist.json"),
            "ref_v3_path": str(ROOT / "packages/core/assets/ref-v3.json"), "num_workers": 0,
            "dev_manifests": "", "out_root": str(root / "runs")}


def test_finalized_corpus_contract(corpus):
    cfg = config(student.DEFAULTS, corpus)
    train, _, stats = student.load_corpus_entries(cfg)
    assert stats["raw_total"] == 21 and len(train) == 21
    item = student.StudentV2Dataset(train, cfg, train=False)[0]
    assert item["feats"].shape[1] == 80
    assert item["aux"]["gem"] is not None
    assert len(extract.discover_shards(cfg["shards_root"])) == 3
    assert extract.discover_shards(cfg["manifest_path"]) == extract.discover_shards(cfg["shards_root"])


def test_online_e3pp_pairs_masks_and_sampling(corpus):
    cfg = config(student.DEFAULTS, corpus)
    train, _, _ = student.load_corpus_entries(cfg)
    entries = online_entries(train, cfg)
    generator = OnlineE3PP(entries, cfg)
    proxies = [e for e in entries if e.get("_e3pp")]
    examples = [generator.generate(e) for e in proxies[:8]]
    assert {e["e3pp_kind"] for e in examples} >= {
        "random_stream", "minimal_pair_error", "minimal_pair_control", "multi_ayah", "repeat_word", "repeat_restart"}
    for error, control in [(examples[1], examples[2]), (examples[3], examples[4])]:
        assert error["canonical_ref_v3_ids"] == control["ref_v3_ids"]
        assert error["ref_v3_ids"] != control["ref_v3_ids"]
        assert 0 in error["kd_mask_40ms"] and 0 in control["kd_mask_40ms"]
        assert all(len(v) == len(error["ref_v3_ids"]) for v in error["aux"].values())
        assert len(error["word_cuts_ms"]) == error["ref_v3_ids"].count(1)+1
        assert error["word_cuts_ms"][-1][2] <= len(error["wave"])/16
    sampler = student.BucketBalancedBatchSampler(entries, bucket_weights=student.DEFAULT_FINETUNE_BUCKET_WEIGHTS, epoch_size=1000)
    sampled = [entries[i] for batch in sampler for i in batch]
    assert abs(sum(e["bucket_canonical"] == "e3pp" for e in sampled) / len(sampled) - .175) < .01
    for mode in ("consonant", "vowel"):
        roles = [e["_e3pp"][2] for e in sampled if e.get("_e3pp") and e["_e3pp"][1] == mode]
        assert roles.count(0) == roles.count(1) > 0
    ds = student.StudentV2Dataset(entries, {**cfg, "phone_aug": "off", "spec_aug": False}, train=True)
    sample = ds[len(train)+1]
    assert sample["bucket"] == "e3pp" and (sample["kd_mask_40ms"] == 0).any()
    baseline, dev = prepare_training_data(train, {}, {**cfg, "e1b_dev_pairs": 1}, e3pp=False)
    assert not any(e.get("_e3pp") for e in baseline) and len(dev["e1b-dev"]) == 2


def test_sparse_reciter_uses_valid_same_reciter_pair_and_worker_stable_seeds(corpus):
    from v2_training_data import read_wave
    cfg = config(student.DEFAULTS, corpus)
    train, _, _ = student.load_corpus_entries(cfg)
    clean = [full_record(e) for e in train if e["bucket"] == "clean_mushaf"]
    # Existing corpus indexes may not contain phone cuts. A sparse reciter's
    # single ayah has no lexical donor, while another reciter supplies real pairs.
    sparse = {**clean[0], "uid": "sparse", "reciter_id": "sparse", "wave": read_wave(clean[0])}
    for key in ("phone_cuts_ms", "tar_path", "json_offset", "json_size"):
        sparse.pop(key, None)
    entries = online_entries([sparse, *clean[1:]], cfg)
    proxy = next(e for e in entries if e.get("_e3pp") == ("sparse", "consonant", 0))
    hot = OnlineE3PP(entries, cfg)
    error = hot.generate(proxy)
    hot_control = hot.generate({**proxy, "_e3pp": ("sparse", "consonant", 1)})
    cold_control = OnlineE3PP(entries, cfg).generate({**proxy, "_e3pp": ("sparse", "consonant", 1)})
    assert error["reciter_id"] == "safe-reciter"
    assert error["canonical_ref_v3_ids"] == hot_control["ref_v3_ids"]
    np.testing.assert_array_equal(hot_control["wave"], cold_control["wave"])


def test_lazy_tar_labels_and_time_warped_seam_mask(corpus):
    import torch
    cfg = {**config(student.DEFAULTS, corpus), "phone_aug": "off", "spec_aug": False, "lead_trail_sil_p": 0.}
    root, manifest = corpus
    index = root / "generations/run/entries.jsonl"
    lines = [json.loads(line) for line in index.read_text().splitlines()]
    lines[0].pop("ref_v3_ids")
    index.write_text("".join(json.dumps(row)+"\n" for row in lines))
    entries, _, _ = student.load_corpus_entries(cfg)
    assert entries[0]["target_ids"] and entries[0]["word_cuts_ms"]
    row = full_record(entries[0])
    row["wave"] = np.zeros(16000, dtype=np.float32)
    row["kd_mask_40ms"] = np.r_[np.ones(5), np.zeros(5), np.ones(15)]
    ds = student.StudentV2Dataset([row], cfg, train=True)
    def double_tempo(wave, rng, *, times_ms, **kwargs):
        return np.repeat(wave, 2), [t*2 for t in times_ms], .9, {}
    ds.augmenter = double_tempo
    actual = ds[0]["kd_mask_40ms"]
    assert torch.all(actual[10:20] == 0) and torch.all(actual[:10] == 1) and torch.all(actual[20:] == 1)


def test_lead_trail_silence_is_whole_40ms_frames_within_max_clip():
    cfg = {"lead_trail_sil_p": 1., "lead_trail_sil_max_s": 1.5, "max_clip_s": 3.}
    wave = np.random.default_rng(0).normal(0, .1, 16123).astype(np.float32)
    seen = set()
    for seed in range(200):
        out, lead, trail = student.pad_lead_trail_silence(wave, np.random.default_rng(seed), cfg)
        assert len(out) - len(wave) == (lead + trail) * 640 and len(out) <= 3 * 16000
        assert lead == 0 or 4 <= lead <= 37
        np.testing.assert_array_equal(out[lead*640:lead*640+len(wave)], wave)
        seen.add((lead > 0, trail > 0))
    assert {(True, True), (True, False), (False, True)} <= seen
    full = np.zeros(3 * 16000 - 640 * 3, np.float32)  # < 4 frames of headroom
    assert student.pad_lead_trail_silence(full, np.random.default_rng(0), cfg)[1:] == (0, 0)
    assert student.pad_lead_trail_silence(wave, np.random.default_rng(0), {**cfg, "lead_trail_sil_p": 0.})[1:] == (0, 0)


def _padded_item(ds, monkeypatch):
    """Draw until both edges were padded; return (item, lead_40, trail_40)."""
    real, seen = student.pad_lead_trail_silence, []
    monkeypatch.setattr(student, "pad_lead_trail_silence", lambda *a: seen.append(real(*a)) or seen[-1])
    for _ in range(100):
        item = ds[0]
        if seen[-1][1] and seen[-1][2]:
            return item, seen[-1][1], seen[-1][2]
    raise AssertionError("padding never hit both edges")


def _frames(n_samples):
    t10 = student.compute_kaldi_fbank(np.zeros(n_samples, np.float32)).shape[0]
    t20 = (t10 - 7) // 2
    return (t20 + 1) // 2, t20


def _seam_row(corpus):
    cfg = {**config(student.DEFAULTS, corpus), "phone_aug": "off", "spec_aug": False, "lead_trail_sil_p": 1.}
    entries, _, _ = student.load_corpus_entries(cfg)
    row = full_record(entries[0])
    row["wave"] = np.zeros(16000, dtype=np.float32)
    row["kd_mask_40ms"] = np.r_[np.ones(5), np.zeros(5), np.ones(13)]
    return cfg, row


def test_silence_padding_shifts_seams_and_masks_padded_edges(corpus, monkeypatch):
    import torch
    cfg, row = _seam_row(corpus)
    item, lead, trail = _padded_item(student.StudentV2Dataset([row], cfg, train=True), monkeypatch)
    t40 = _frames(16000)[0] + lead + trail
    mask = item["kd_mask_40ms"]
    assert mask.shape[0] == t40
    assert torch.all(mask[:lead] == 0) and torch.all(mask[t40-trail:] == 0)
    assert torch.all(mask[lead+5:lead+10] == 0)  # E3++ seam moved with the lead
    assert torch.all(mask[lead:lead+5] == 1) and torch.all(mask[lead+10:t40-trail] == 1)


def test_silence_padding_keeps_teacher_targets_frame_exact(corpus, monkeypatch):
    import torch
    cfg, row = _seam_row(corpus)
    row.pop("kd_mask_40ms")
    T40, T20 = _frames(16000)
    rng = np.random.default_rng(1)
    rec = {"n_frames_40ms": T40, "n_frames_20ms": T20,
           "log_probs_40ms": np.log(rng.dirichlet(np.ones(38), T40)).astype(np.float16),
           "hidden_40ms": {12: rng.normal(size=(T40, 8)).astype(np.float16)},
           "timing_ids_20ms": rng.integers(1, 38, T20).astype(np.uint8),
           "timing_topk_ids_20ms": rng.integers(1, 38, (T20, 4)).astype(np.uint8),
           "timing_topk_p_20ms": np.full((T20, 4), .25, np.float16),
           "gem_p1_20ms": np.full(T20, .5, np.float16), "boundary_p_20ms": np.full(T20, .5, np.float16),
           "conf_p_20ms": np.full(T20, .7, np.float16), "tafkheem_p_20ms": np.full((T20, 3), 1/3, np.float32)}
    snapshot = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in rec.items()}

    class Store:
        def get(self, uid):
            return rec  # shared cached record

    ds = student.StudentV2Dataset([row], cfg, train=True, teacher_store=Store())
    item, lead, trail = _padded_item(ds, monkeypatch)
    t, n = item["teacher"], lead + trail
    t40 = (item["feats"].shape[0] - 7) // 2
    assert (t["n_frames_40ms"], t["n_frames_20ms"]) == (T40 + n, T20 + 2*n) == ((t40 + 1) // 2, t40)
    assert item["kd_mask_40ms"].shape[0] == T40 + n
    assert t["log_probs_40ms"].shape == (T40 + n, 38) and t["hidden_40ms"][12].shape == (T40 + n, 8)
    for k in ("timing_ids_20ms", "timing_topk_ids_20ms", "timing_topk_p_20ms", "gem_p1_20ms",
              "boundary_p_20ms", "conf_p_20ms", "tafkheem_p_20ms"):
        assert t[k].shape[0] == T20 + 2*n and t[k].dtype == rec[k].dtype, k
    assert (t["log_probs_40ms"][:lead].argmax(-1) == 0).all() and (t["log_probs_40ms"][-trail:].argmax(-1) == 0).all()
    np.testing.assert_array_equal(t["log_probs_40ms"][lead:lead+T40], rec["log_probs_40ms"])
    np.testing.assert_array_equal(t["timing_ids_20ms"][2*lead:2*lead+T20], rec["timing_ids_20ms"])
    assert (t["timing_ids_20ms"][:2*lead] == 0).all() and (t["conf_p_20ms"][:2*lead] == np.float16(.7)).all()
    mask = item["kd_mask_40ms"]
    assert torch.all(mask[:lead] == 0) and torch.all(mask[-trail:] == 0) and torch.all(mask[lead:-trail] == 1)
    for k, v in snapshot.items():  # cached record untouched
        if isinstance(v, np.ndarray):
            np.testing.assert_array_equal(rec[k], v)
        else:
            assert rec[k] == v
    tb = student.collate_student_batch([item])["teacher_batch"]
    assert tb["lengths_40ms"].tolist() == [T40 + n] and tb["hidden_40ms"][12].shape[1] == T40 + n


@pytest.mark.parametrize("factor", [1.25, 0.85])
def test_kd_rows_get_tempo_with_teacher_targets_warped_frame_exact(corpus, monkeypatch, factor):
    import torch
    cfg, row = _seam_row(corpus)
    cfg = {**cfg, "phone_aug": "on", "kd_warp_tempo": True, "aug_bank_dir": str(corpus[0] / "no-bank")}
    T40, T20 = _frames(16000)
    rng = np.random.default_rng(2)
    rec = {"n_frames_40ms": T40, "n_frames_20ms": T20,
           "log_probs_40ms": np.log(rng.dirichlet(np.ones(38), T40)).astype(np.float16),
           "hidden_40ms": {12: rng.normal(size=(T40, 8)).astype(np.float16)},
           "timing_ids_20ms": rng.integers(1, 38, T20).astype(np.uint8),
           "timing_log_probs_20ms": np.log(rng.dirichlet(np.ones(38), T20)).astype(np.float16),
           "gem_p1_20ms": np.full(T20, .5, np.float16), "boundary_p_20ms": np.full(T20, .5, np.float16),
           "conf_p_20ms": np.full(T20, .7, np.float16)}
    snapshot = {k: v.copy() for k, v in rec.items() if isinstance(v, np.ndarray)}

    class Store:
        def get(self, uid):
            return rec

    ds = student.StudentV2Dataset([row], cfg, train=True, teacher_store=Store())
    assert ds.kd_augmenter is None
    aug = ds.augmenter.v2_phone_aug
    aug.p_tempo, aug.p_speed, aug.tempo_range = 1., 1., (factor, factor)  # exact-warp speed change
    item, lead, trail = _padded_item(ds, monkeypatch)
    t10 = item["feats"].shape[0]
    t20 = (t10 - 7) // 2
    t40 = (t20 + 1) // 2
    padded = T40 + lead + trail
    assert abs(t40 - padded / factor) <= 2  # the clip really was re-timed
    t = item["teacher"]
    assert (t["n_frames_40ms"], t["n_frames_20ms"]) == (t40, t20)
    assert item["kd_mask_40ms"].shape == (t40,)
    assert t["log_probs_40ms"].shape == (t40, 38) and t["hidden_40ms"][12].shape == (t40, 8)
    for k in ("timing_ids_20ms", "timing_log_probs_20ms", "gem_p1_20ms", "boundary_p_20ms", "conf_p_20ms"):
        assert t[k].shape[0] == t20, k
    mask = item["kd_mask_40ms"]
    lead_w, trail_w = int(lead / factor), int(trail / factor)
    assert torch.all(mask[:lead_w - 1] == 0) and torch.all(mask[t40 - trail_w + 1:] == 0)
    assert mask[int((lead + T40 / 2) / factor)] == 1  # warped speech keeps KD
    for k, v in snapshot.items():
        np.testing.assert_array_equal(rec[k], v)
    tb = student.collate_student_batch([item])["teacher_batch"]
    assert tb["lengths_40ms"].tolist() == [t40] and tb["log_probs_40ms"].shape[1] == t40


def test_kd_warp_tempo_off_keeps_tempo_free_kd_augmenter(corpus):
    cfg, row = _seam_row(corpus)
    cfg = {**cfg, "phone_aug": "on", "kd_warp_tempo": False}
    ds = student.StudentV2Dataset([row], cfg, train=True, teacher_store=object())
    assert ds.kd_augmenter.v2_phone_aug.tempo_range == (1., 1.)
    assert ds.augmenter.v2_phone_aug.tempo_range == (.85, 1.25)


def test_pretrain_arabic_with_all_broad_arabic_pseudo_labels_falls_back_to_clean(corpus):
    root, _ = corpus
    index = root / "generations/run/entries.jsonl"
    lines = [json.loads(line) for line in index.read_text().splitlines()]
    for row in lines:
        if row["bucket"] == "broad_arabic":
            row["target_kind"] = "acoustic_pseudo_label"
    index.write_text("".join(json.dumps(row)+"\n" for row in lines))
    cfg = {**config(student.DEFAULTS, corpus), "stage": "pretrain_arabic"}
    assert cfg["exclude_pseudo_labels"] is True
    train, _, stats = student.load_corpus_entries(cfg)
    assert stats["skipped_pseudo_label"] == 7
    assert {e["bucket_canonical"] for e in train} == {"clean_mushaf"}
    sampler = student.BucketBalancedBatchSampler(
        train, bucket_weights=student.resolve_stage_bucket_weights(cfg), epoch_size=100, max_batch_s=30.)
    sampled = [train[i] for batch in sampler for i in batch]
    assert len(sampled) == 100 and all(e["bucket_canonical"] == "clean_mushaf" for e in sampled)


def write_gold_dev(corpus):
    root, manifest = corpus
    row = full_record(manifest_entries(manifest)[0])
    from v2_training_data import read_wave
    path = root / "private/phase5-inputs/gold-dev/manifest.json"
    path.parent.mkdir(parents=True)
    sf.write(path.parent / "clip.wav", read_wave(row), 16000)
    path.write_text(json.dumps({"suite": "gold-dev", "role": "phase2-dev", "items": [
        {"id": "gold-dev-fixture", "speaker": "dev-speaker", "audio": "clip.wav",
         "durationS": row["duration_s"], "pcmSha256": row["audio_sha256"],
         "refV3": {"canonicalIds": row["ref_v3_ids"]}}]}))
    return path


def test_dev_suites_fail_closed_and_never_read_field_holdout(corpus):
    import torch
    root, _ = corpus
    cfg = config(student.DEFAULTS, corpus)
    gold = write_gold_dev(corpus)
    private = root / "private"
    cfg.update(private_eval_root=str(private))
    help_manifest = private / "help-v2/manifest.json"
    help_manifest.parent.mkdir()
    field = {"id": "dev-id", "sessionId": "dev-session", "split": "field-dev-v2",
             "audio": "dev.wav", "durationS": 1., "asSaid": "بa"}
    held = {"id": "held-id", "sessionId": "held-session", "split": "field-eval-v2",
            "audio": "DO-NOT-OPEN.wav", "durationS": 1.}
    doc = {"suite": "help-v2", "sourceFingerprint": "frozen", "sessions": [field, held]}
    help_manifest.write_text(json.dumps(doc))
    split = {"frozen": True, "sourceFingerprint": "frozen", "field-dev-v2": ["dev-id"], "field-eval-v2": ["held-id"],
             "sessionIds": {"field-dev-v2": ["dev-session"], "field-eval-v2": ["held-session"]}}
    split_path = private / "splits/help-v2-split.json"
    split_path.parent.mkdir()
    split_path.write_text(json.dumps(split))
    practice = private / "phase5-inputs/lab-practice/manifest.json"
    practice.parent.mkdir()
    practice.write_text(json.dumps({"suite": "lab-practice", "role": "phase2-dev", "items": [
        {"id": "lab-p-1", "sessionId": "lab-p-1", "split": "practice", "audio": "dev.wav", "durationS": 1.,
         "plantedMistakes": 1, "refV3": {"canonicalIds": [3, 31]}}]}))
    suites = load_dev_manifests("auto", cfg)
    assert set(suites) == {"gold-dev", "lab-practice", "field-dev-v2"}
    assert [e["uid"] for e in suites["field-dev-v2"]] == ["dev-id"]
    assert suites["field-dev-v2"][0]["target_ids"] == [3, 31]
    assert suites["lab-practice"][0]["target_ids"] == []
    entries, _, _ = student.load_corpus_entries(cfg)
    filtered, _ = prepare_training_data(entries, {}, {**cfg, "dev_manifests": str(gold), "e1b_dev_pairs": 0}, e3pp=False)
    assert "clean_mushaf-1" not in {e["uid"] for e in filtered}
    # No audio file exists for the holdout; loading dev never opens it.
    unscored = student.evaluate_student_split(None, suites["lab-practice"], cfg, torch.device("cpu"))
    assert unscored["unscored_no_as_said"] == 1 and unscored["per_full"] is None
    for forbidden in student.FORBIDDEN_HOLDOUT_SPLITS | teacher.FORBIDDEN_HOLDOUT_SPLITS:
        with pytest.raises(ValueError, match="holdout"):
            load_dev_manifests(str(root / forbidden / "manifest.json"), cfg)
    split["field-eval-v2"].append("dev-id")
    split_path.write_text(json.dumps(split))
    with pytest.raises(ValueError, match="disjoint"):
        load_dev_manifests(str(help_manifest), cfg)
    bad = json.loads(gold.read_text())
    bad["items"][0]["audio"] = "../gold-per-v1/held.wav"
    gold.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="holdout"):
        load_dev_manifests(str(gold), cfg)


def test_tar_readers_work_in_spawned_workers(corpus):
    import torch
    cfg = config(student.DEFAULTS, corpus)
    entries, _, _ = student.load_corpus_entries(cfg)
    ds = student.StudentV2Dataset(entries[:2], cfg, train=False)
    loader = torch.utils.data.DataLoader(ds, batch_size=2, num_workers=2, multiprocessing_context="spawn",
                                         collate_fn=student.collate_student_batch)
    batch = next(iter(loader))
    assert batch["uids"] == [e["uid"] for e in entries[:2]]
    assert all(aux["gem"] is not None for aux in batch["aux_list"])


@pytest.mark.parametrize("kind", ["student", "teacher"])
def test_cpu_ddp_with_optional_heads(corpus, kind):
    """KD gaps, auxiliary warmup and backbone unfreezing change used parameters."""
    import os
    import subprocess
    import socket
    import signal
    root, _ = corpus
    cfg = {**config(student.DEFAULTS, corpus), "name": "ddp-contract", "size": "tiny", "smoke": True,
           "manifest_path": str(root / "missing.json"), "teacher_targets_dir": "", "epochs": 2,
           "max_steps": 2, "grad_accum": 1, "phone_aug": "off", "spec_aug": False,
           "teacher_hidden_layers": "2", "teacher_hidden_dim": "8", "max_batch_s_per_gpu": 8.,
           "dynamic_chunks": "16", "dynamic_left": "64", "eval_chunks": "16", "eval_left": 64,
           "eval_each_epoch": False, "eval_every": 0, "log_every": 1}
    worker_args = [str(ROOT / "modal/v2_student_train.py"), "--worker-config"]
    if kind == "teacher":
        cfg = {**config(teacher.DEFAULTS, corpus), "name": "ddp-contract", "smoke": True, "tiny_backbone": True,
               "manifest_path": str(root / "missing.json"), "epochs": 2, "max_steps": 2, "grad_accum": 1,
               "aux_warmup_steps": 1, "aux_ramp_steps": 1, "freeze_backbone_steps": 1,
               "spec_aug": False, "max_batch_s_per_gpu": 8., "eval_each_epoch": False, "eval_every": 0, "log_every": 1}
        worker_args = [str(ROOT / "modal/v2_teacher_train.py"), "--ddp-worker", "--cfg-json"]
    path = root / "ddp-config.json"
    path.write_text(json.dumps(cfg))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    proc = subprocess.Popen([sys.executable, "-m", "torch.distributed.run", "--master_addr=127.0.0.1",
                             f"--master_port={port}", "--nproc_per_node=2",
                             *worker_args, str(path)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True,
        env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "USE_LIBUV": "0"})
    try:
        stdout, stderr = proc.communicate(timeout=45)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGTERM)
        stdout, stderr = proc.communicate(timeout=5)
        pytest.fail("DDP timeout: " + stdout[-2000:] + stderr[-6000:])
    assert proc.returncode == 0, stdout[-4000:] + stderr[-8000:]
    assert (root / "runs/ddp-contract/ckpt.pt").exists()
    events = [json.loads(line) for line in (root / "runs/ddp-contract/log.jsonl").read_text().splitlines()]
    assert events[-1]["step"] == 2


def test_cpu_pipeline_to_onnx(corpus):
    import torch
    from transformers import SeamlessM4TFeatureExtractor
    from v2_student_model import load_student_checkpoint
    from v2_phase5_eval import license_audit, validate_model

    torch.set_num_threads(1)
    root, _ = corpus
    gold = write_gold_dev(corpus)
    tcfg = {**config(teacher.DEFAULTS, corpus), "name": "teacher-contract", "tiny_backbone": True,
            "distill_layers": [2, 4], "spec_aug": False, "phone_aug_p": 0., "noise_p": 0.,
            "clip_p": 0., "rir_p": 0., "freeze_backbone_steps": 0, "warmup_steps": 1,
            "epochs": 1, "max_steps": 2, "grad_accum": 1, "max_batch_s_per_gpu": 32.,
            "aux_warmup_steps": 0, "aux_ramp_steps": 0, "eval_every": 0, "log_every": 1,
            "dev_manifests": str(gold), "e1b_dev_pairs": 1, "eval_max_per_split": 2}
    result = teacher.run_ddp_worker(tcfg)
    assert result["step"] == 2 and Path(result["avg_checkpoint"]).exists()
    assert result["dev_eval"]["gold-dev"]["clips"] == 1
    assert result["dev_eval"]["e1b-dev"]["minimal_pair_total"] == 1
    model, _ = extract.load_teacher_from_checkpoint(result["avg_checkpoint"], torch.device("cpu"))
    fe = SeamlessM4TFeatureExtractor(feature_size=80, sampling_rate=16000, num_mel_bins=80, stride=2)
    projectors, pca_info = extract.fit_pca_on_shards(model, fe, tcfg["manifest_path"], device=torch.device("cpu"),
        layers=(2, 4), hidden_dim=8, pca_frames=256)
    assert pca_info["frames_sampled"] == 256
    targets = root / "teacher-targets/contract"
    stats = []
    for rel in extract.discover_shards(tcfg["manifest_path"]):
        src = extract.corpus_shards_root(tcfg["manifest_path"]) / rel
        stats.append(extract.extract_shard_targets(model, fe, src, targets / Path(rel).with_suffix(".parquet"),
            device=torch.device("cpu"), projectors=projectors))
    target_manifest = extract.write_targets_manifest(targets, stats, tag="contract")
    assert target_manifest["total_rows"] == 21 and target_manifest["uid_key"] == "uid"
    store = student.TeacherTargetStore(targets)
    assert len(store) == 21
    record = store.get("clean_mushaf-1")
    assert record["log_probs_40ms"].dtype == np.float16 and record["log_probs_40ms"].shape[1] == 38
    assert record["hidden_40ms"][2].shape[1] == 8
    assert record["gem_p1_20ms"].size > 0
    scfg = {**config(student.DEFAULTS, corpus), "name": "student-contract", "size": "tiny",
            "teacher_targets_dir": str(targets), "teacher_hidden_layers": "2,4", "teacher_hidden_dim": "8,8",
            "kd_mode": "posterior_hidden", "phone_aug": "off", "spec_aug": False,
            "epochs": 3, "max_steps": 6, "grad_accum": 1, "max_batch_s_per_gpu": 32.,
            "eval_every": 0, "log_every": 1, "eval_chunks": "16", "eval_left": 64,
            "dev_manifests": str(gold), "e1b_dev_pairs": 1, "eval_max_per_split": 2}
    trained = student.run_ddp_worker(scfg)
    assert trained["step"] == 6 and Path(trained["ckpt_latest"]).exists()
    assert trained["final_eval"]["splits"]["gold-dev"]["c16_l64"]["clips"] == 1
    assert trained["final_eval"]["splits"]["e1b-dev"]["c16_l64"]["e1b_total"] == 1
    events = [json.loads(line) for line in (root / "runs/student-contract/log.jsonl").read_text().splitlines()]
    assert any(e.get("kd_post", 0) > 0 for e in events)
    assert any(e.get("kd_hidden", 0) > 0 for e in events)
    trained_model, ck = load_student_checkpoint(trained["ckpt_latest"], map_location="cpu")
    sources = export.extract_training_sources(ck)
    assert export.extract_training_sources({"cfg": scfg}) == sources
    assert {s["id"] for s in sources} == {"fawazahmed0/quran-audio", "help/v1", "google/fleurs"}
    assert all(s["license"] != "unknown" and s["manifestSha256"] for s in sources)
    onnx = root / "student.onnx"
    meta = export.export_v2_onnx(trained_model, onnx, chunk=16, left=64)
    entries, _, _ = student.load_corpus_entries(scfg)
    feats = student.StudentV2Dataset(entries, scfg, train=False)[0]["feats"]
    parity = export.verify_streaming_parity(trained_model, onnx, [("fixture", feats)],
        meta["states"], meta["head_names"], chunk=16, left=64)
    assert parity["per_onnx_vs_torch"] == 0.
    assert parity["max_abs_diff_overall"] < .005
    exported = export.build_v2_manifest("contract", onnx, meta, profile="tiny", training_sources=sources)
    (root / "manifest.json").write_text(json.dumps(exported))
    assert validate_model(root, "full-c16", require_int8=False)["id"] == "contract"
    assert exported["trainingSources"] == sources
    audit = license_audit(json.loads((ROOT / "packages/core/assets/ref-v3.json").read_text()), "MIT License\n",
        [{"key": "contract", **exported}], json.loads((ROOT / "tools/bench_v2_blocklist.json").read_text()))
    assert audit["cleanRoom"] is True


def test_online_e3pp_lazy_decode_and_real_epoch_size(corpus, monkeypatch):
    import v2_training_data as td
    cfg = config(student.DEFAULTS, corpus)
    train, _, _ = student.load_corpus_entries(cfg)
    entries = online_entries(train, cfg)
    assert len(entries) > len(train) * 3
    # Default epoch_size counts real utterances, not the 8x E3++ proxy expansion.
    assert teacher.BucketBalancedBatchSampler(entries, bucket_weights=teacher.DEFAULT_BUCKET_WEIGHTS).epoch_size == len(train)
    assert student.BucketBalancedBatchSampler(entries, bucket_weights=student.DEFAULT_FINETUNE_BUCKET_WEIGHTS).epoch_size == len(train)
    # OnlineE3PP decodes waveforms lazily only for clips actually spliced.
    decoded = []
    orig_read_wave = td.read_wave
    def counted_read_wave(entry):
        decoded.append(entry["uid"])
        return orig_read_wave(entry)
    monkeypatch.setattr(td, "read_wave", counted_read_wave)
    gen = OnlineE3PP(entries, cfg)
    word_proxy = next(e for e in entries if e.get("_e3pp") and e["_e3pp"][1] == "word")
    gen.generate(word_proxy)
    assert len(decoded) == 1
    decoded.clear()
    pair_proxy = next(e for e in entries if e.get("_e3pp") and e["_e3pp"][1] == "consonant" and e["_e3pp"][2] == 0)
    gen.generate(pair_proxy)
    assert 1 <= len(decoded) <= 3


def test_learner_adapt_trains_learners_on_teacher_as_said_labels_only(corpus):
    import pyarrow as pa
    import pyarrow.parquet as pq

    root, _ = corpus
    index = root / "generations/run/entries.jsonl"
    lines = [json.loads(line) for line in index.read_text().splitlines()]
    for row in lines:
        if row["source"] in ("help/v1", "google/fleurs"):
            row["target_kind"] = "acoustic_pseudo_label"
        if row["uid"] == "phone_crowd-2":
            row["split"] = "help-eval"
    index.write_text("".join(json.dumps(row) + "\n" for row in lines))
    doc = json.loads((ROOT / "tools/bench_v2_blocklist.json").read_text())
    doc.setdefault("goldPerV1", {}).setdefault("helpClipIds", []).append("phone_crowd-3")
    blocklist = root / "blocklist.json"
    blocklist.write_text(json.dumps(doc))
    # Teacher as-said IDs keep word boundaries (1); the learner store is separate from the primary one.
    said = {f"phone_crowd-{a}": [3, 1, 24, a + 2] for a in range(1, 6)}
    said["broad_arabic-1"] = [3, 1, 24]
    learners = root / "teacher-targets/v2-r1-learners"
    (learners / "phone_crowd").mkdir(parents=True)
    pq.write_table(pa.table({"uid": list(said), "teacher_ids": list(said.values())}),
                   learners / "phone_crowd/a.parquet")
    cfg = {**config(student.DEFAULTS, corpus), "stage": "learner_adapt", "learner_targets_dir": str(learners),
           "blocklist_path": str(blocklist)}

    train, _, stats = student.load_corpus_entries(cfg)
    relabelled = {e["uid"]: e for e in train if e["source"] == "help/v1"}
    assert set(relabelled) == {"phone_crowd-1", "phone_crowd-4", "phone_crowd-5"}
    for uid, e in relabelled.items():
        assert e["target_ids"] == e["ref_v3_ids"] == said[uid]
        assert e["target_kind"] == "super_teacher_as_said" and e["bucket_canonical"] == "learner_real"
    assert not any(e["source"] == "google/fleurs" for e in train)
    assert stats["learner_teacher_labels"] == 3
    assert stats["skipped_pseudo_label"] == 2 + 7
    assert stats["skipped_holdout_split"] == 1 and stats["blocked"] == 1

    for overrides in ({"stage": "finetune"}, {"learner_targets_dir": ""},
                      {"learner_targets_dir": str(root / "missing")}):
        other, _, other_stats = student.load_corpus_entries({**cfg, **overrides})
        assert not any(e["source"] in ("help/v1", "google/fleurs") for e in other)
        assert other_stats["learner_teacher_labels"] == 0 and other_stats["skipped_pseudo_label"] == 5 + 7

    # gold-dev recordings come from /help/v1; their clips never reach training.
    gold_row = next(e for e in manifest_entries(cfg["manifest_path"]) if e["uid"] == "phone_crowd-1")
    from v2_training_data import read_wave
    gold = root / "private/phase5-inputs/gold-dev/manifest.json"
    gold.parent.mkdir(parents=True)
    sf.write(gold.parent / "clip.wav", read_wave(full_record(gold_row)), 16000)
    gold.write_text(json.dumps({"suite": "gold-dev", "role": "phase2-dev", "items": [
        {"id": "gold-dev-help", "speaker": "dev-speaker", "audio": "clip.wav",
         "durationS": gold_row["duration_s"], "pcmSha256": gold_row["audio_sha256"],
         "refV3": {"canonicalIds": said["phone_crowd-1"]}}]}))
    kept, _ = prepare_training_data(train, {}, {**cfg, "dev_manifests": str(gold), "e1b_dev_pairs": 0}, e3pp=False)
    assert {e["uid"] for e in kept if e["source"] == "help/v1"} == {"phone_crowd-4", "phone_crowd-5"}

    weights = student.resolve_stage_bucket_weights(cfg)
    present = {e["bucket_canonical"] for e in kept}
    assert present == {"clean_mushaf", "learner_real"}
    share = weights["learner_real"] / sum(weights.get(b, .05) for b in present)
    sampler = student.BucketBalancedBatchSampler(kept, bucket_weights=weights, epoch_size=200, max_batch_s=30.)
    sampled = [kept[i]["bucket_canonical"] for batch in sampler for i in batch]
    assert abs(sampled.count("learner_real") - round(200 * share)) <= 1
