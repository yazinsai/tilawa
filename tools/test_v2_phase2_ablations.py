"""Local Phase 2 contracts: no network, Modal launches, or GPU compute."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'modal')]
import v2_student_train as train
from student import phoneme_ids


def test_legacy_never_reuses_atomic_ids():
    assert train.normalize_target_ids({'ref_v3_ids': [2, 3, 37]}, 'legacy_43') == []


def test_native_legacy_reference_and_word_slice():
    ref = json.loads((ROOT / 'packages/core/assets/ref-v2.json').read_text())['ayahs'][0]
    row = dict(surah=1, ayah=1, complete_ayah=True, ref_v3_ids=[2, 3])
    assert train.normalize_target_ids(row, 'legacy_43') == phoneme_ids(ref['p'])
    row.update(complete_ayah=False, word_cuts_ms=[[1, 0, 300], [2, 300, 600]])
    assert train.normalize_target_ids(row, 'legacy_43') == phoneme_ids(ref['p'][ref['o'][1]:ref['o'][3]])


@pytest.mark.parametrize('mode', ['posterior', 'posterior_hidden'])
def test_legacy_kd_mismatch_fails_before_model_build(mode):
    with pytest.raises(ValueError, match='43.*38|38.*43'):
        train.build_student_and_criterion({**train.DEFAULTS, 'size': 'tiny', 'vocab': 'legacy_43', 'kd_mode': mode})


@pytest.mark.parametrize('key', ['legacy_43_ids', 'ref_v2_ids', 'ref_v2'])
def test_explicit_legacy_targets_take_precedence(key):
    assert train.normalize_target_ids({key: [0, 42, 29, 29], 'ref_v3_ids': [2]}, 'legacy_43') == [42, 29, 29]
    assert train.normalize_target_ids({key: [] , 'surah': 1, 'ayah': 1}, 'legacy_43') == []


def test_native_labels_invalid_ids_and_ambiguous_crops():
    with pytest.raises(ValueError, match='native integer'):
        train.normalize_target_ids({'legacy_43_ids': [43]}, 'legacy_43')
    row = dict(surah=1, ayah=1, is_resegmented=True, word_cuts_ms=[[0, 0, 100]])
    assert train.normalize_target_ids(row, 'legacy_43') == []
    row['canonical_words'] = [[1, 1, 2]]
    ref = json.loads((ROOT / 'packages/core/assets/ref-v2.json').read_text())['ayahs'][0]
    assert train.normalize_target_ids(row, 'legacy_43') == phoneme_ids(ref['p'][ref['o'][2]:ref['o'][3]])
    row['canonical_ref_v3_ids'] = [2, 3]
    assert train.normalize_target_ids(row, 'legacy_43') == []


def test_matching_teacher_config_and_actual_tensor_guard():
    import torch
    from v2_student_model import StudentDistillationCriterion, StudentLossWeights
    cfg = train.resolve_config({'vocab': 'legacy_43', 'teacher_vocab_size': 43,
                                'use_aux_20ms': False, 'kd_mode': 'posterior',
                                'e3pp_word_ratio': 0., 'e1b_dev_pairs': 0})
    assert cfg['teacher_vocab_size'] == 43
    outputs = dict(log_probs=torch.randn(1, 8, 43).log_softmax(-1),
                   lengths_40ms=torch.tensor([8]), lengths_20ms=torch.tensor([16]))
    teacher = dict(log_probs_40ms=torch.randn(1, 8, 38).log_softmax(-1), lengths_40ms=torch.tensor([8]))
    criterion = StudentDistillationCriterion(StudentLossWeights(kd_mode='posterior'))
    with pytest.raises(ValueError, match='43.*38'):
        criterion(outputs, torch.tensor([2]), torch.tensor([1]), teacher_batch=teacher)
    criterion = StudentDistillationCriterion(StudentLossWeights(kd_mode='none'))
    assert torch.isfinite(criterion(outputs, torch.tensor([2]), torch.tensor([1]), teacher_batch=teacher)['loss'])


def test_dev_alignment_counts():
    counts = train.dev_alignment_counts([2, 1, 3, 1], [2, 1, 4, 3], 1)
    assert counts['correct_boundaries'] == 1 and counts['predicted_boundaries'] == 2
    assert train.dev_alignment_counts([2], [2, 3, 4])['deletions'] == 2


from v2_phase2_ablations import (build_ablation_matrix, validate_arm, launch_ablations,
                                 summarize_ablation_results, DEV_SPLITS, GROUPS)


def test_exact_deterministic_matrix():
    matrix = build_ablation_matrix()
    assert matrix == build_ablation_matrix()
    arms = {a['id']: a for a in matrix['arms']}
    assert set(arms) == {'stage0-arabic-full', 'stage0-arabic-lite'} | {a for ids in GROUPS.values() for a in ids}
    for arm in arms.values():
        cfg = arm['config']
        assert cfg == train.resolve_config(cfg)
        assert set(cfg) == set(train.DEFAULTS)
        assert cfg['max_hours'] == 1500 and cfg['epochs'] == 8
        assert arm['dev_splits'] == list(DEV_SPLITS)
        assert arm['estimate']['modal_usd'] > 0
    for size in ('full', 'lite'):
        cfg = arms[f'stage0-arabic-{size}']['config']
        assert cfg['stage'] == 'pretrain_arabic' and cfg['init'] == 'scratch' and cfg['kd_mode'] == 'none'
        assert set(train.resolve_stage_bucket_weights(cfg)) == {'clean_mushaf', 'broad_arabic'}
    legacy, atomic = (arms[a]['config'] for a in GROUPS['abl2'])
    assert legacy['kd_mode'] == atomic['kd_mode'] == 'none'
    assert legacy['require_legacy_targets'] == atomic['require_legacy_targets'] == True
    assert not legacy['use_aux_20ms'] and not legacy['use_inter1']
    assert atomic['use_aux_20ms'] and atomic['use_inter1']
    allowed_diff = {'name', 'vocab', 'use_aux_20ms', 'use_inter1', 'enable_articulatory'}
    assert {k for k in legacy if legacy[k] != atomic[k]} == allowed_diff
    assert arms['abl5-fixed-c16']['config']['dynamic_chunks'] == '16'
    assert arms['abl5-dynamic-multichunk']['config']['dynamic_chunks'] == '8,16,24,32,-1'
    assert all(arms[a]['config']['eval_chunks'] == '16,24' for a in GROUPS['abl5'])


@pytest.mark.parametrize('overrides', [{'epochs': 9}, {'kd_mode': 'none'}, {'typo': 1}])
def test_experimental_knobs_cannot_be_globally_overridden(overrides):
    with pytest.raises(ValueError, match='override'):
        build_ablation_matrix(overrides)


@pytest.mark.parametrize('split', ['field-eval-v2', 'lab-exam', 'qdat-bench', 'test', 'gold-per-v1'])
def test_no_holdout_paths_or_results(tmp_path, split):
    with pytest.raises(ValueError, match='holdout'):
        build_ablation_matrix({'dev_manifests': f'/private/{split}/manifest.json'})
    doc = completed_result()
    doc['splits'][split] = doc['splits'].pop('gold-dev')
    path = tmp_path / 'metrics.json'
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match='holdout|allowed'):
        summarize_ablation_results({'abl3-ctc-only': path})


def test_no_generic_dev_suite(tmp_path):
    path = tmp_path / 'manifest.json'
    path.write_text(json.dumps({'suite': 'dev', 'items': []}))
    with pytest.raises(ValueError, match='allowed development'):
        build_ablation_matrix({'dev_manifests': str(path)})
    arm = build_ablation_matrix()['arms'][0]
    arm['dev_splits'] = ['dev']
    with pytest.raises(ValueError, match='ONLY'):
        validate_arm(arm)


def test_launch_preflight_dependencies_and_explicit_selection():
    matrix = build_ablation_matrix()
    calls = []
    def submit(cfg):
        calls.append(cfg)
        return cfg['name']
    with pytest.raises(ValueError, match='completed checkpoint'):
        launch_ablations(matrix, ['stage0-arabic-full', 'abl3-ctc-only'], submit)
    assert not calls
    with pytest.raises(ValueError, match='explicitly'):
        launch_ablations(matrix, [], submit)
    launch_ablations(matrix, ['abl3-ctc-only'], submit,
                     completed_checkpoints={'stage0-arabic-full': '/student/pretrain/ckpt.pt'})
    assert calls[0]['init_ckpt'] == '/student/pretrain/ckpt.pt' and len(calls) == 1


def completed_result(phone=.02, studio=.01, faithful=.8):
    metric = dict(per_phone=phone, per_studio=studio, per_phone_audio=phone,
                  deletion_count=3, word_boundary_precision=.9,
                  e1b_faithful_rate=faithful, inter1_e1b_faithful_rate=.85)
    return {'epoch': 8, 'splits': {s: {c: dict(metric) for c in ('c16_l128', 'c24_l128')} for s in DEV_SPLITS},
            'onnx_cpu': {c: dict(multihead={'rtf': .05}, aux_overhead_ms=.2) for c in ('c16_l128', 'c24_l128')}}


def test_scorecard_parses_real_trainer_format_and_selects_factors(tmp_path):
    results = {a: completed_result() for ids in GROUPS.values() for a in ids}
    results['abl3-posterior-hidden-kd'] = completed_result(phone=.01)
    results['abl4-e3pp20-aug-on'] = completed_result(phone=.001, studio=.02)  # clean regression rejected
    results['abl2-legacy43-ctc'] = completed_result(phone=.03)
    results['abl5-dynamic-multichunk'] = completed_result(phone=.01)
    path = tmp_path / 'eval-final.json'
    path.write_text(json.dumps(results['abl3-posterior-hidden-kd']))
    results['abl3-posterior-hidden-kd'] = path
    summary = summarize_ablation_results(results)
    assert len(summary['rows']) == 28
    assert summary['winners']['abl3'] == 'abl3-posterior-hidden-kd'
    assert summary['winners']['abl4'] != 'abl4-e3pp20-aug-on'
    assert summary['winners']['abl5'] == 'abl5-dynamic-multichunk'
    assert set(summary['phase3_recipe']) == {'full', 'lite'}
    assert summary['phase3_recipe']['full']['factors']['kd_mode'] == 'posterior_hidden'
    assert 'word_boundary_precision' in summary['markdown']
    assert 'onnx_cpu_rtf' in summary['markdown']
    json.dumps(summary, allow_nan=False)


def test_missing_or_incomplete_results_never_win():
    assert summarize_ablation_results({})['phase3_recipe'] == {}
    result = completed_result()
    result['epoch'] = 7
    with pytest.raises(ValueError, match='completed'):
        summarize_ablation_results({'abl3-ctc-only': result})
    result = completed_result()
    result['splits']['gold-dev']['c16_l128']['per_phone_audio'] = float('nan')
    with pytest.raises(ValueError, match='Invalid dev metric'):
        summarize_ablation_results({'abl3-ctc-only': result})
    results = {a: completed_result() for a in GROUPS['abl2']}
    results['abl2-refv3-multihead-ctc'].pop('onnx_cpu')
    summary = summarize_ablation_results(results)
    assert 'abl2' not in summary['winners']
    assert any(r['onnx_cpu_rtf'] is None for r in summary['rows'])


# Reuse the finalized Phase 1.1 tar/index fixture, not a synthetic data bypass.
from test_v2_pipeline_contract import corpus, config, write_gold_dev


def test_ablation2_native_ctc_tiny_training_on_finalized_tar(corpus):
    import torch
    from v2_student_model import load_student_checkpoint
    torch.set_num_threads(1)
    root, _ = corpus
    gold = write_gold_dev(corpus)
    doc = json.loads(gold.read_text())
    native = train.normalize_target_ids(dict(surah=1, ayah=1), 'legacy_43')
    doc['items'][0]['legacy_43_ids'] = native
    gold.write_text(json.dumps(doc))
    atomic_ids = doc['items'][0]['refV3']['canonicalIds']
    error = {**doc['items'][0], 'id': 'e1b-native-fixture',
             'legacy_43_ids': [*native[:-1], 42], 'canonical_legacy_43_ids': native,
             'refV3': {'asSaidIds': [*atomic_ids[:-1], 3]}, 'canonical_ref_v3_ids': atomic_ids}
    e1b = gold.parent / 'e1b-dev.json'
    e1b.write_text(json.dumps({'suite': 'e1b-dev', 'items': [error]}))
    matrix = build_ablation_matrix()
    arms = {a['id']: a['config'] for a in matrix['arms']}
    loaded_ids = []
    for arm in GROUPS['abl2']:
        cfg = {**config(arms[arm], corpus), 'init': 'scratch', 'init_ckpt': '', 'size': 'tiny',
               'dev_manifests': f'{gold},{e1b}', 'epochs': 1, 'max_steps': 1,
               'phone_aug': 'off', 'spec_aug': False, 'teacher_targets_dir': '',
               'max_batch_s_per_gpu': 8., 'eval_chunks': '16', 'eval_left': 128,
               'log_every': 1, 'eval_every': 0, 'eval_each_epoch': False}
        entries, _, _ = train.load_corpus_entries(cfg)
        loaded_ids.append({e['uid'] for e in entries})
        if cfg['vocab'] == 'legacy_43':
            first = next(e for e in entries if e['uid'] == 'clean_mushaf-1')
            assert first['target_ids'] == native and first['target_ids'] != first['ref_v3_ids']
        result = train.run_ddp_worker(cfg)
        assert result['step'] == 1
        model, ckpt = load_student_checkpoint(result['ckpt_latest'])
        assert model.config.vocab == cfg['vocab']
        metrics = result['final_eval']['splits']['gold-dev']['c16_l128']
        assert metrics['clips'] == 1 and metrics['deletion_count'] >= 0
        assert metrics['per_phone_audio'] is not None
        e1b_metrics = result['final_eval']['splits']['e1b-dev']['c16_l128']
        assert e1b_metrics['e1b_total'] == 1
        if cfg['vocab'] == 'ref_v3':
            assert 'inter1_e1b_faithful_rate' in e1b_metrics
        events = [json.loads(line) for line in (root / 'runs' / arm / 'log.jsonl').read_text().splitlines()]
        steps = [e for e in events if 'ctc' in e]
        assert steps and steps[0]['ctc'] > 0 and 'kd_post' not in steps[0]
    assert loaded_ids[0] == loaded_ids[1]


@pytest.mark.parametrize('suffix', ['field-eval-v2.json', 'my-lab-exam-results.json'])
def test_holdout_filenames_rejected(suffix):
    with pytest.raises(ValueError, match='holdout'):
        build_ablation_matrix({'dev_manifests': '/private/' + suffix})


def test_holdout_symlink_and_nested_manifest_metadata(tmp_path):
    held = tmp_path / 'field-eval-v2'
    held.mkdir()
    manifest = held / 'manifest.json'
    manifest.write_text(json.dumps({'suite': 'gold-dev', 'items': []}))
    link = tmp_path / 'dev.json'
    link.symlink_to(manifest)
    with pytest.raises(ValueError, match='holdout'):
        build_ablation_matrix({'dev_manifests': str(link)})
    link.unlink()
    link.write_text(json.dumps({'suite': 'gold-dev', 'items': [{'audio': '../lab-exam/clip.wav'}]}))
    with pytest.raises(ValueError, match='holdout'):
        build_ablation_matrix({'dev_manifests': str(link)})


def test_cropped_tar_coverage_is_shared_and_stage0_has_only_arabic_clean(corpus):
    from v2_training_data import full_record, manifest_entries
    root, manifest = corpus
    row = full_record(manifest_entries(manifest)[0])
    # The lightweight index lacks coordinates retained by tar JSON. Both arms
    # must expand it before deciding whether native target coverage exists.
    row.update(is_resegmented=True, complete_ayah=False,
               canonical_words=[[1, 1, 2]], word_cuts_ms=[[0, 0, 300]])
    payload = json.dumps(row).encode()
    source = root / 'crop-json.bin'
    source.write_bytes(payload)
    row = {k: v for k, v in row.items() if k not in ('canonical_words', 'word_cuts_ms')}
    row.update(tar_path=str(source), json_offset=0, json_size=len(payload))
    path = root / 'crop-index.json'
    path.write_text(json.dumps([row]))
    cfg = {**config(train.DEFAULTS, corpus), 'manifest_path': str(path), 'require_legacy_targets': True}
    atomic, _, _ = train.load_corpus_entries(cfg)
    legacy, _, _ = train.load_corpus_entries({**cfg, 'vocab': 'legacy_43'})
    assert len(atomic) == len(legacy) == 1
    ref = json.loads((ROOT / 'packages/core/assets/ref-v2.json').read_text())['ayahs'][0]
    assert legacy[0]['target_ids'] == phoneme_ids(ref['p'][ref['o'][2]:ref['o'][3]])
    stage0, _, _ = train.load_corpus_entries({**config(train.DEFAULTS, corpus), 'stage': 'pretrain_arabic'})
    assert len(stage0) == 14
    assert {e['bucket_canonical'] for e in stage0} == {'broad_arabic', 'clean_mushaf'}


def test_signed_cpu_overhead_and_incompatible_winning_factors():
    results = {a: completed_result() for ids in GROUPS.values() for a in ids}
    results['abl2-legacy43-ctc'] = completed_result(phone=.001)
    results['abl3-posterior-hidden-kd'] = completed_result(phone=.001)
    results['abl2-refv3-multihead-ctc']['onnx_cpu']['c16_l128']['aux_overhead_ms'] = -.1
    summary = summarize_ablation_results(results)
    assert summary['winners']['abl2'] == 'abl2-legacy43-ctc'
    assert 'incompatible' in summary['phase3_recipe']['full']['status']


def test_phase3_defaults_do_not_leak_into_frozen_phase2_matrix():
    assert train.DEFAULTS['e1b_dev_pairs'] == 64 and train.DEFAULTS['kd_warp_tempo'] is True
    for arm in build_ablation_matrix()['arms']:
        cfg = validate_arm(arm)
        assert cfg['eval_left'] == 128 and cfg['eval_lefts'] == '' and cfg['kd_warp_tempo'] is False
        assert cfg['e1b_dev_pairs'] == (0 if arm['group'] == 'abl2' else 4)
