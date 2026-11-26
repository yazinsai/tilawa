"""Storage regressions for Phase 1.2 extraction and random KD reads."""
import io
import json
import os
from pathlib import Path
import sys
import tarfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / 'modal')]
import v2_teacher_extract as extract
from v2_training_data import ParquetRowReader, manifest_entries, shard_rows


def write_tar(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, 'w') as tar:
        for row in rows:
            audio = io.BytesIO()
            sf.write(audio, np.zeros(16000, dtype=np.float32), 16000, format='FLAC')
            for ext, raw in [('flac', audio.getvalue()), ('json', json.dumps(row).encode())]:
                info = tarfile.TarInfo(f"{row['uid']}.{ext}")
                info.size = len(raw)
                tar.addfile(info, io.BytesIO(raw))


def test_manifest_discovery_is_authoritative_and_cached(tmp_path, monkeypatch):
    root = tmp_path / 'generations' / 'current' / 'shards'
    chosen = root / 'clean' / 'a.tar'
    write_tar(chosen, [{'uid': 'a', 'ref_v3_ids': [3]}])
    write_tar(root / 'obsolete.tar', [{'uid': 'old'}])
    index = root.parent / 'entries.jsonl'
    rel = str(chosen.relative_to(tmp_path))
    index.write_text('\n'.join(json.dumps({'uid': str(i), 'tar': rel}) for i in range(100)))
    manifest = tmp_path / 'manifests' / 'corpus-v2.json'
    manifest.parent.mkdir()
    manifest.write_text(json.dumps({'entries_path': str(index.relative_to(tmp_path))}))
    import v2_training_data as data
    resolve = data.volume_path
    calls = []
    monkeypatch.setattr(data, 'volume_path', lambda m, p: (calls.append(p), resolve(m, p))[1])
    assert len(manifest_entries(manifest)) == 100
    assert calls.count(rel) == 1
    paths = [extract.corpus_shards_root(manifest) / p for p in extract.discover_shards(manifest)]
    assert paths == [chosen]
    assert shard_rows(chosen)[0]['uid'] == 'a'


def test_random_parquet_reads_reuse_handles_and_row_groups(tmp_path, monkeypatch):
    path = tmp_path / 'rows.parquet'
    pq.write_table(pa.table({'uid': ['a', 'b', 'c', 'd'], 'blob': [b'x' * 100] * 4}), path, row_group_size=2)
    real = pq.ParquetFile
    calls = {'open': 0, 'read': 0, 'close': 0}
    class Spy:
        def __init__(self, *a, **kw):
            calls['open'] += 1
            self.pf = real(*a, **kw)
        def __getattr__(self, key):
            return getattr(self.pf, key)
        def read_row_group(self, *a, **kw):
            calls['read'] += 1
            return self.pf.read_row_group(*a, **kw)
        def close(self):
            calls['close'] += 1
            self.pf.close()
    monkeypatch.setattr(pq, 'ParquetFile', Spy)
    reader = ParquetRowReader(max_files=1, cache_bytes=1000)
    assert [reader.get(path, i)['uid'] for i in [1, 0, 2, 3]] == ['b', 'a', 'c', 'd']
    assert calls == {'open': 1, 'read': 2, 'close': 0}
    with pytest.raises(IndexError):
        reader.get(path, -1)
    with pytest.raises(IndexError):
        reader.get(path, 4)
    other = tmp_path / 'other.parquet'
    pq.write_table(pa.table({'uid': ['z']}), other)
    reader.get(other, 0)
    assert calls['close'] == 1
    assert reader.bytes <= reader.cache_bytes
    # A forked worker must never use inherited Arrow handles.
    reader.pid = -1
    assert reader.get(path, 0)['uid'] == 'a'
    assert calls['close'] == 2
    import pickle
    fresh = pickle.loads(pickle.dumps(reader))
    assert not fresh.files and not fresh.groups
    reader.close()


def test_extraction_streams_skips_pseudo_and_writes_small_groups(tmp_path, monkeypatch):
    rows = [{'uid': str(i), 'ref_v3_ids': [3], 'duration_s': 1.} for i in range(260)]
    rows.insert(0, {'uid': 'pseudo', 'target_kind': 'acoustic_pseudo_label', 'ref_v3_ids': [900]})
    source = tmp_path / 'source.tar'
    write_tar(source, rows)
    sizes = []
    def run(model, fe, batch, waves, **kw):
        sizes.append(len(waves))
        assert all(r['uid'] != 'pseudo' for r in batch)
        return ([{'uid': r['uid'], 'duration_s': 1., 'teacher_ids': [3], 'blob': b'x'} for r in batch],
                {'rows': len(batch), 'hours': len(batch) / 3600})
    monkeypatch.setattr(extract, 'run_extraction_on_rows', run)
    target = tmp_path / 'targets' / 'a.parquet'
    stats = extract.extract_shard_targets(None, None, source, target, device=None)
    assert stats['rows'] == 260 and stats['skipped_pseudo_labels'] == 1
    assert max(sizes) <= 120 and len(sizes) >= 3
    with pq.ParquetFile(target) as pf:
        assert pf.num_row_groups == 260  # one lookup never expands to 64 other clips
    extract.write_targets_manifest(target.parent, [stats])
    from v2_student_train import TeacherTargetStore
    # A completed index must eliminate per-shard UID scans on every DDP rank.
    monkeypatch.setattr(pq, 'read_table', lambda *a, **kw: pytest.fail('unexpected shard UID scan'))
    store = TeacherTargetStore(target.parent)
    assert len(store) == 260 and '10' in store.index and 'pseudo' not in store.index
    assert store.index.get('10') == (str(target), 10)


def test_extraction_empty_pseudo_shard_is_successful(tmp_path):
    source, target = tmp_path / 'source.tar', tmp_path / 'out.parquet'
    write_tar(source, [{'uid': 'pseudo', 'target_kind': 'acoustic_pseudo_label', 'ref_v3_ids': []}])
    stats = extract.extract_shard_targets(None, None, source, target, device=None)
    assert stats['rows'] == 0 and stats['skipped_pseudo_labels'] == 1
    assert pq.ParquetFile(target).metadata.num_rows == 0


def test_resume_checks_footer_configuration(tmp_path):
    source, target = tmp_path / 'pseudo.tar', tmp_path / 'out.parquet'
    write_tar(source, [{'uid': 'pseudo', 'target_kind': 'acoustic_pseudo_label'}])
    config = {'ckpt': 'one', 'pca_sha256': {'12': 'abc'}}
    stats = extract.extract_shard_targets(None, None, source, target, device=None, extraction_config=config)
    assert extract.resume_shard_stats(target, config)['rows'] == stats['rows'] == 0
    with pytest.raises(ValueError, match='Incompatible'):
        extract.resume_shard_stats(target, {**config, 'ckpt': 'other'})
    with pytest.raises(ValueError, match='Incompatible'):
        extract.resume_shard_stats(target, {**config, 'pca_sha256': {'12': 'changed'}})


def test_staging_legacy_targets_repackages_once_and_builds_index(tmp_path):
    from v2_training_data import stage_teacher_targets, TeacherTargetIndex
    root, local = tmp_path / 'volume', tmp_path / 'local'
    path = root / 'bucket' / 'shard.parquet'
    path.parent.mkdir(parents=True)
    pq.write_table(pa.table({'uid': ['a', 'b', 'c'], 'blob': [b'x'] * 3}), path)
    result = stage_teacher_targets(root, local)
    assert result['shards'] == 1
    staged = local / 'bucket' / 'shard.parquet'
    assert pq.ParquetFile(staged).num_row_groups == 3
    index = TeacherTargetIndex(local)
    assert len(index) == 3 and index['b'] == (str(staged), 1)
    # Current indexed extractions stage without regenerating the UID index.
    result2 = stage_teacher_targets(local, tmp_path / 'second')
    assert result2['shards'] == 1
    assert TeacherTargetIndex(tmp_path / 'second')['a'][1] == 0


def test_index_rejects_duplicate_uid_and_failed_manifest(tmp_path):
    from v2_training_data import write_teacher_index, stage_teacher_targets
    from v2_student_train import TeacherTargetStore
    paths = [tmp_path / 'a.parquet', tmp_path / 'b.parquet']
    for path in paths:
        pq.write_table(pa.table({'uid': ['duplicate']}), path)
    with pytest.raises(ValueError, match='Duplicate teacher-target UID'):
        write_teacher_index(tmp_path, paths)
    (tmp_path / 'manifest.json').write_text(json.dumps({'shards_failed': 1}))
    with pytest.raises(ValueError, match='failed shards'):
        TeacherTargetStore(tmp_path)
    with pytest.raises(ValueError, match='failed shards'):
        stage_teacher_targets(tmp_path, tmp_path / 'local')


def test_duration_batches_bound_long_attention_and_fail_on_outliers():
    batches = extract.build_duration_batches([.5] * 1000 + [40., 40., 80.])
    durations = [.5] * 1000 + [40., 40., 80.]
    assert sorted(i for batch in batches for i in batch) == list(range(1003))
    for batch in batches:
        longest = max(durations[i] for i in batch)
        assert len(batch) == 1 or longest**2 * len(batch) <= extract.MAX_BATCH_SECONDS * 30
    with pytest.raises(ValueError, match='resegment'):
        extract.build_duration_batches([121.])


def test_empty_or_legacy_reference_ids():
    assert extract._normalize_ref_ids(None) == []
    assert extract._normalize_ref_ids([]) == []
    with pytest.raises(ValueError, match='legacy'):
        extract._normalize_ref_ids([3, 42])


def test_staging_bounds_footer_size_and_remaps_uid_index(tmp_path):
    from v2_training_data import stage_teacher_targets, write_teacher_index, TeacherTargetIndex
    root, local = tmp_path / 'volume', tmp_path / 'local'
    root.mkdir()
    path = root / 'a.parquet'
    pq.write_table(pa.table({'uid': [str(i) for i in range(260)], 'blob': [b'abc'] * 260}), path, row_group_size=1)
    write_teacher_index(root, [path])
    stage_teacher_targets(root, local)
    parts = list(local.rglob('*.parquet'))
    parts = [p for p in parts if p.is_file()]
    assert len(parts) == 3
    assert max(pq.ParquetFile(p).metadata.num_rows for p in parts) <= 128
    index = TeacherTargetIndex(local)
    assert len(index) == 260
    target, row = index['259']
    assert ParquetRowReader().get(target, row)['uid'] == '259'


def test_pca_resume_reuses_basis_and_rejects_changes(tmp_path):
    import hashlib
    config = {'layers': [12], 'hidden_dim': 8, 'ckpt': 'one'}
    assert extract.reusable_pca(tmp_path, config) is None
    basis = tmp_path / 'pca_l12.npz'
    basis.write_bytes(b'saved-basis')
    prior = {'config': config, 'basis_sha256': {'12': hashlib.sha256(basis.read_bytes()).hexdigest()}}
    (tmp_path / 'pca.json').write_text(json.dumps(prior))
    assert extract.reusable_pca(tmp_path, config) == prior
    with pytest.raises(ValueError, match='configuration differs'):
        extract.reusable_pca(tmp_path, {**config, 'ckpt': 'other'})
    basis.write_bytes(b'changed-basis')
    with pytest.raises(ValueError, match='basis changed'):
        extract.reusable_pca(tmp_path, config)
    assert extract.reusable_pca(tmp_path, config, overwrite=True) is None


def test_inference_splits_oom_batches_without_dropping_rows():
    import torch
    device = torch.device('cpu')
    calls = []
    def fe(waves, **kw):
        return {'input_features': torch.zeros(len(waves), 10, 4), 'attention_mask': torch.ones(len(waves), 10)}
    def model(feats, mask, **kw):
        b = len(feats)
        calls.append(b)
        if b > 1:
            raise torch.cuda.OutOfMemoryError('injected allocation failure')
        return {'log_probs': torch.zeros(b, 10, 38).log_softmax(-1), 'lengths_40ms': torch.tensor([10]),
                'timing_log_probs': torch.zeros(b, 20, 38).log_softmax(-1), 'lengths_20ms': torch.tensor([20]),
                'gem_logits': torch.zeros(b, 20, 2), 'boundary_logits': torch.zeros(b, 20),
                'conf_logits': torch.zeros(b, 20), 'hidden_40ms': {}}
    rows = [{'uid': str(i), 'ref_v3_ids': []} for i in range(3)]
    packed, stats = extract.run_extraction_on_rows(model, fe, rows, [np.zeros(16000)] * 3, device=device)
    assert [row['uid'] for row in packed] == ['0', '1', '2']
    assert stats['rows'] == 3 and calls == [3, 1, 2, 1, 1]
    def fail(*a, **kw):
        raise torch.cuda.OutOfMemoryError('injected singleton failure')
    with pytest.raises(RuntimeError, match='UID 0, 1.0s'):
        extract.run_extraction_on_rows(fail, fe, rows[:1], [np.zeros(16000)], device=device)


def test_failed_streaming_extraction_keeps_completed_output(tmp_path, monkeypatch):
    target = tmp_path / 'out.parquet'
    pq.write_table(pa.table({'uid': ['previous']}), target)
    monkeypatch.setattr(extract, 'iter_shard_rows', lambda src: iter({'uid': str(i)} for i in range(121)))
    monkeypatch.setattr(extract, 'decode_audio_row', lambda row: np.zeros(16000, dtype=np.float32))
    calls = []
    def run(model, fe, rows, waves, **kw):
        calls.append(len(rows))
        if len(calls) > 1:
            raise RuntimeError('injected second batch failure')
        return [{'uid': row['uid'], 'duration_s': 1.} for row in rows], {'rows': len(rows)}
    monkeypatch.setattr(extract, 'run_extraction_on_rows', run)
    with pytest.raises(RuntimeError, match='second batch failure'):
        extract.extract_shard_targets(None, None, 'unused', target, device=None)
    assert pq.read_table(target).column('uid').to_pylist() == ['previous']
    assert not target.with_suffix('.parquet.tmp').exists()


def test_uid_index_uses_footer_without_per_row_fuse_reads(tmp_path, monkeypatch):
    from v2_training_data import write_teacher_index, TeacherTargetIndex
    path = tmp_path / 'targets.parquet'
    uids = ['a', 'b', 'c']
    table = pa.table({'uid': uids}).replace_schema_metadata({b'tilawa_uids': json.dumps(uids).encode()})
    pq.write_table(table, path, row_group_size=1)
    monkeypatch.setattr(pq.ParquetFile, 'iter_batches', lambda *a, **kw: pytest.fail('per-row UID pages read over FUSE'))
    write_teacher_index(tmp_path, [path])
    assert TeacherTargetIndex(tmp_path)['b'] == (str(path), 1)
