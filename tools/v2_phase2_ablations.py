"""Controlled Phase 2 recipes, explicit launch helper, and dev-only scorecard.

Dry-run (default, no Modal calls):
    python tools/v2_phase2_ablations.py --dry-run --output /tmp/phase2.json
Summarize completed eval-final.json files under a downloaded run directory:
    python tools/v2_phase2_ablations.py --results /tmp/runs --output /tmp/scorecard.json

Costs are planning estimates, not a quote: 1,500 audio hours * 8 epochs divided
by assumed aggregate throughput, times GPU count and an explicit hourly rate.
Stage 0 uses the same cap; change throughput/rate estimates without changing recipes.
Launch only explicit ready arms with --launch --arms NAME [...]. Arabic init
arms require completed Stage 0 checkpoint paths via --checkpoints JSON.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
import sys
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'modal')]
import v2_student_train as trainer
from v2_training_data import DEV_SUITES, FORBIDDEN_DEV, reject_holdout

DEV_SPLITS = tuple(sorted(DEV_SUITES))
HOURS = 1500.0
EPOCHS = 8
GROUPS = {
    'abl1-full': ('abl1-librispeech-full', 'abl1-arabic-pretrain-full'),
    'abl1-lite': ('abl1-scratch-lite', 'abl1-arabic-pretrain-lite'),
    'abl2': ('abl2-legacy43-ctc', 'abl2-refv3-multihead-ctc'),
    'abl3': ('abl3-ctc-only', 'abl3-posterior-kd', 'abl3-posterior-hidden-kd'),
    'abl4': ('abl4-e3pp10-aug-on', 'abl4-e3pp20-aug-on', 'abl4-e3pp0-aug-off'),
    'abl5': ('abl5-fixed-c16', 'abl5-dynamic-multichunk'),
}
# Only these knobs are composed into the Phase 3 candidate, never Phase 2 budgets.
RECIPE_KEYS = {
    'abl1-full': ('init', 'init_ckpt'), 'abl1-lite': ('init', 'init_ckpt'),
    'abl2': ('vocab', 'use_aux_20ms', 'use_inter1', 'enable_articulatory'),
    'abl3': ('kd_mode',), 'abl4': ('e3pp_word_ratio', 'phone_aug'),
    'abl5': ('dynamic_chunks', 'dynamic_left', 'eval_chunks'),
}


def validate_dev_only(value: Any) -> None:
    """Reject holdout references before opening result/dev files or submitting."""
    if isinstance(value, dict):
        for key, item in value.items():
            validate_dev_only(key)
            validate_dev_only(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            validate_dev_only(item)
    elif isinstance(value, (str, Path)):
        reject_holdout(value)
        normalized = str(value).lower().replace('_', '-')
        for split in FORBIDDEN_DEV - {'eval', 'test', 'exam'}:
            if re.search(r'(?<![a-z0-9])' + re.escape(split) + r'(?![a-z0-9])', normalized):
                raise ValueError(f'Forbidden holdout in Phase 2 input: {value}')


def validate_arm(arm: dict) -> dict:
    cfg = trainer.resolve_config(arm['config'])
    if cfg['max_hours'] != HOURS or cfg['epochs'] != EPOCHS or cfg['max_steps'] != 0 or cfg['smoke']:
        raise ValueError('Phase 2 requires 1,500h / 8 epochs, no step cap or smoke mode')
    if cfg['phase2_dev_only'] is not True or cfg['eval_left'] != 128 or cfg['eval_chunks'] != '16,24':
        raise ValueError('Phase 2 requires dev-only evaluation at c16/c24 with left=128')
    if tuple(arm['dev_splits']) != DEV_SPLITS:
        raise ValueError(f'Phase 2 evaluates ONLY {DEV_SPLITS}')
    validate_dev_only(arm)
    # Explicit manifests are inspected as metadata only, never audio. Existing
    # prepared help-v2 input is partitioned by load_dev_manifests' frozen firewall.
    spec = cfg['dev_manifests']
    if spec != 'auto':
        paths = spec.split(',') if isinstance(spec, str) else spec
        if not paths:
            raise ValueError('Phase 2 requires development manifests')
        for raw in paths:
            path = Path(raw)
            validate_dev_only(path.resolve())
            if path.is_file():
                doc = json.loads(path.read_text())
                if doc.get('suite') != 'help-v2':
                    validate_dev_only(doc)
                if doc.get('suite') not in {*DEV_SPLITS, 'help-v2'}:
                    raise ValueError(f'Not an allowed development suite: {doc.get("suite")}')
    return cfg


def build_ablation_matrix(
    overrides: dict[str, Any] | None = None, *,
    gpu_count: int = 8, gpu_hourly_usd: float = 3.95,
    throughput_full: float = 2200.0, throughput_lite: float = 3600.0,
) -> dict[str, Any]:
    """Return exact resolved configs and a deterministic, auditable cost table.

    Throughput means audio hours per wall hour over the entire GPU allocation.
    Global overrides are limited to data/output paths and the common random seed;
    changing an experimental knob here would silently invalidate the comparison.
    """
    overrides = overrides or {}
    allowed = {'manifest_path', 'shards_root', 'out_root', 'teacher_targets_dir',
               'blocklist_path', 'ref_v3_path', 'ref_v2_path', 'aug_bank_dir',
               'private_eval_root', 'field_split_path', 'dev_manifests', 'seed'}
    if set(overrides) - allowed:
        raise ValueError(f'Not a shared Phase 2 path/seed override: {sorted(set(overrides)-allowed)}')
    if gpu_count < 1 or any(not math.isfinite(v) or v <= 0 for v in
                            (gpu_hourly_usd, throughput_full, throughput_lite)):
        raise ValueError('GPU count, hourly rate and throughput must be positive and finite')
    common = {**trainer.DEFAULTS, **overrides, 'max_hours': HOURS, 'epochs': EPOCHS,
              'max_steps': 0, 'smoke': False, 'phase2_dev_only': True, 'eval_chunks': '16,24',
              'eval_max_per_split': 0, 'e3pp_word_ratio': .10,
              # Frozen Phase 2 values; Phase 3 defaults (64 e1b pairs, KD tempo warp, extra lefts) must not leak in.
              'e1b_dev_pairs': 4, 'kd_warp_tempo': False, 'eval_lefts': ''}
    out_root = Path(common['out_root'])
    full_ckpt = str(out_root / 'stage0-arabic-full/ckpt_avg3.pt')
    lite_ckpt = str(out_root / 'stage0-arabic-lite/ckpt_avg3.pt')
    baseline = {**common, 'init': 'arabic_pretrain', 'init_ckpt': full_ckpt}
    arms = []

    def add(name, group, changes, dependency=None):
        cfg = {**baseline, **changes, 'name': name}
        dependency = dependency if dependency is not None else (
            f"stage0-arabic-{cfg['size']}" if cfg['init'] == 'arabic_pretrain' else '')
        arm = {'id': name, 'group': group, 'depends_on': [dependency] if dependency else [],
               'dev_splits': list(DEV_SPLITS), 'config': cfg}
        arm['config'] = validate_arm(arm)
        throughput = throughput_lite if cfg['size'] == 'lite' else throughput_full
        wall = HOURS * EPOCHS / throughput
        arm['estimate'] = {'wall_hours': round(wall, 3), 'gpu_hours': round(wall*gpu_count, 3),
                           'modal_usd': round(wall*gpu_count*gpu_hourly_usd, 2)}
        arms.append(arm)

    for size in ('full', 'lite'):
        add(f'stage0-arabic-{size}', 'stage0', dict(size=size, stage='pretrain_arabic',
            init='scratch', init_ckpt='', kd_mode='none', use_aux_20ms=False,
            use_inter1=False, enable_articulatory=False, e3pp_word_ratio=0., phone_aug='off'))
    add('abl1-librispeech-full', 'abl1-full', dict(init='librispeech', init_ckpt=''))
    add('abl1-arabic-pretrain-full', 'abl1-full', {})
    add('abl1-scratch-lite', 'abl1-lite', dict(size='lite', init='scratch', init_ckpt=''))
    add('abl1-arabic-pretrain-lite', 'abl1-lite', dict(size='lite', init_ckpt=lite_ckpt))
    # The current synthetic generator has atomic as-said targets only. Use the
    # same clean CTC data/mix and explicit dev labels for BOTH representation arms.
    repr_common = dict(kd_mode='none', e3pp_word_ratio=0., e1b_dev_pairs=0, require_legacy_targets=True)
    add('abl2-legacy43-ctc', 'abl2', {**repr_common, 'vocab': 'legacy_43',
        'use_aux_20ms': False, 'use_inter1': False, 'enable_articulatory': False})
    add('abl2-refv3-multihead-ctc', 'abl2', repr_common)
    for name, mode in [('ctc-only', 'none'), ('posterior-kd', 'posterior'),
                       ('posterior-hidden-kd', 'posterior_hidden')]:
        add(f'abl3-{name}', 'abl3', dict(kd_mode=mode))
    for name, ratio, aug in [('e3pp10-aug-on', .10, 'on'), ('e3pp20-aug-on', .20, 'on'),
                              ('e3pp0-aug-off', 0., 'off')]:
        add(f'abl4-{name}', 'abl4', dict(e3pp_word_ratio=ratio, phone_aug=aug))
    add('abl5-fixed-c16', 'abl5', dict(dynamic_chunks='16', dynamic_left='128'))
    add('abl5-dynamic-multichunk', 'abl5', {})
    return {'schema': 'tilawa-phase2-ablations-v1', 'budget': {'audio_hours': HOURS, 'epochs': EPOCHS},
            'dev_splits': list(DEV_SPLITS), 'arms': arms,
            'cost_assumptions': {'gpu': 'H100', 'gpu_count': gpu_count, 'gpu_hourly_usd': gpu_hourly_usd,
                'audio_hours_per_wall_hour_full': throughput_full,
                'audio_hours_per_wall_hour_lite': throughput_lite, 'planning_estimate_only': True},
            'total_estimate': {k: round(sum(a['estimate'][k] for a in arms), 3 if k != 'modal_usd' else 2)
                               for k in ('wall_hours', 'gpu_hours', 'modal_usd')}}


def cost_table(matrix: dict) -> str:
    lines = ['| Arm | GPU hours | Modal USD (estimate) |', '|---|---:|---:|']
    for arm in matrix['arms']:
        lines.append(f"| {arm['id']} | {arm['estimate']['gpu_hours']:.3f} | ${arm['estimate']['modal_usd']:.2f} |")
    lines.append(f"| Total | {matrix['total_estimate']['gpu_hours']:.3f} | ${matrix['total_estimate']['modal_usd']:.2f} |")
    return '\n'.join(lines)


def launch_ablations(matrix: dict, arm_ids: list[str], submit: Callable[[dict], Any], *,
                     completed_checkpoints: dict[str, str] | None = None) -> dict[str, Any]:
    """Submit only explicitly selected arms; preflight ALL before any side effect.

    The caller supplies submit (e.g. train_ddp.spawn). Stage 0 completion must be
    recorded by the caller; a spawned task ID is never treated as a checkpoint.
    """
    if not arm_ids or len(set(arm_ids)) != len(arm_ids):
        raise ValueError('Select distinct arm IDs explicitly')
    by_id = {a['id']: a for a in matrix['arms']}
    completed = completed_checkpoints or {}
    configs = []
    for arm_id in arm_ids:
        if arm_id not in by_id:
            raise ValueError(f'Unknown ablation arm: {arm_id}')
        arm = by_id[arm_id]
        cfg = validate_arm(arm)
        for dep in arm['depends_on']:
            if not completed.get(dep):
                raise ValueError(f'{arm_id} requires completed checkpoint for {dep}')
            cfg['init_ckpt'] = completed[dep]
        validate_dev_only(cfg)
        configs.append(trainer.resolve_config(cfg))
    return {cfg['name']: submit(cfg) for cfg in configs}


def _number(value, *, signed=False):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or (value < 0 and not signed):
        raise ValueError(f'Invalid dev metric: {value!r}')
    return float(value)


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values)/len(values) if values else None


def summarize_ablation_results(results: dict[str, Any], matrix: dict | None = None) -> dict:
    """Read completed trainer eval-final JSONs, retaining missing metrics as null.

    Each result is a path or object with trainer `splits` (or `final_eval`). Export
    measurements can be attached as `onnx_cpu` from benchmark_cpu_rtf (keyed
    by c16_l128/c24_l128), or stored beside eval-final.json in onnx-cpu.json. PER/rates
    are fractions, deletion counts are integers, overhead is milliseconds.
    Winners minimize phone PER, then studio PER, then maximize E1b retention,
    then minimize CPU RTF, with a stable arm-ID tie break. Ablation 4 additionally
    requires no studio regression and no E1b regression against its 10% arm.
    """
    matrix = matrix or build_ablation_matrix()
    by_id = {a['id']: a for a in matrix['arms']}
    rows, missing = [], []
    for arm_id, value in sorted(results.items()):
        if arm_id not in by_id:
            raise ValueError(f'Unknown ablation arm: {arm_id}')
        if by_id[arm_id]['group'] == 'stage0':
            continue
        validate_dev_only(value)
        if isinstance(value, (str, Path)):
            path = Path(value)
            validate_dev_only(path.resolve())
            doc = json.loads(path.read_text())
        else:
            doc = value
        validate_dev_only(doc)
        evaluation = doc.get('final_eval', doc)
        if int(evaluation.get('epoch', doc.get('epoch', 0))) != EPOCHS:
            raise ValueError(f'{arm_id}: only completed 8-epoch runs may be compared')
        splits = evaluation.get('splits', {})
        if not splits or set(splits) - DEV_SUITES:
            raise ValueError(f'{arm_id}: metrics must contain only allowed dev splits')
        configs = set.intersection(*(set(metrics) for metrics in splits.values()))
        rtf = doc.get('onnx_cpu', {})
        for chunk in ('c16_l128', 'c24_l128'):
            if chunk not in configs:
                missing.append(f'{arm_id}/{chunk}')
                continue
            data = {suite: metrics[chunk] for suite, metrics in splits.items()}
            for metrics in data.values():
                for metric, val in metrics.items():
                    if isinstance(val, (float, int)):
                        _number(val)
            studio = _mean([_number(d.get('per_studio')) for d in data.values()])
            phone = _mean([_number(d.get('per_phone_audio')) for d in data.values()])
            e1b = data.get('e1b-dev', {})
            cpu = rtf.get(chunk, {})
            row = {'arm': arm_id, 'group': by_id[arm_id]['group'], 'chunk': chunk,
                'studio_per': studio, 'phone_per': phone,
                'deletion_count': sum(d['deletion_count'] for d in data.values() if d.get('deletion_count') is not None)
                                  if any(d.get('deletion_count') is not None for d in data.values()) else None,
                'word_boundary_precision': _mean([_number(d.get('word_boundary_precision')) for d in data.values()]),
                'e1b_retention': _number(e1b.get('e1b_faithful_rate')),
                'inter1_e1b_retention': _number(e1b.get('inter1_e1b_faithful_rate')),
                'onnx_cpu_rtf': _number(cpu.get('multihead', {}).get('rtf', cpu.get('rtf'))),
                'aux_overhead_ms': _number(cpu.get('aux_overhead_ms'), signed=True),
                'dev_metrics': data,
                'complete_dev_splits': set(data) == DEV_SUITES}
            rows.append(row)
    winners = {}
    for group, arm_ids in GROUPS.items():
        # Select every factor at the same c16 service setting. c24 remains in
        # the comparison table for the single-checkpoint latency tradeoff.
        candidates = [r for r in rows if r['group'] == group and r['chunk'] == 'c16_l128'
                      and r['complete_dev_splits'] and all(r[k] is not None for k in
                                                         ('studio_per', 'phone_per', 'e1b_retention'))]
        if {r['arm'] for r in candidates} != set(arm_ids):
            continue
        if group == 'abl2' and any(r['onnx_cpu_rtf'] is None or r['deletion_count'] is None or
                (r['arm'] == 'abl2-refv3-multihead-ctc' and any(r[k] is None for k in
                 ('word_boundary_precision', 'inter1_e1b_retention', 'aux_overhead_ms'))) for r in candidates):
            continue
        if group == 'abl5' and any(not any(r['arm'] == arm and r['chunk'] == 'c24_l128' for r in rows) for arm in arm_ids):
            continue
        if group == 'abl4':
            base = next(r for r in candidates if r['arm'] == 'abl4-e3pp10-aug-on')
            candidates = [r for r in candidates if r['studio_per'] <= base['studio_per']
                          and r['e1b_retention'] >= base['e1b_retention']]
        winner = min(candidates, key=lambda r: (r['phone_per'], r['studio_per'], -r['e1b_retention'],
                      r['onnx_cpu_rtf'] if r['onnx_cpu_rtf'] is not None else math.inf, r['arm']))
        winners[group] = winner['arm']
    recipe = {}
    for size in ('full', 'lite'):
        cfg = {}
        groups = (f'abl1-{size}', 'abl2', 'abl3', 'abl4', 'abl5')
        if all(g in winners for g in groups):
            for group in groups:
                source = by_id[winners[group]]['config']
                cfg.update({k: source[k] for k in RECIPE_KEYS[group]})
            try:
                if cfg['vocab'] == 'legacy_43' and cfg['e3pp_word_ratio'] > 0:
                    raise ValueError('Online E3++ currently has atomic as-said targets only')
                trainer.resolve_config({**cfg, 'size': size})
            except ValueError:
                # Independently winning legacy and KD recipes cannot be composed.
                recipe[size] = {'status': 'incompatible factors; confirm a compatible recipe', 'factors': cfg}
            else:
                recipe[size] = {'status': 'candidate; combined recipe requires confirmation run', 'factors': cfg}
    columns = ('arm', 'chunk', 'studio_per', 'phone_per', 'deletion_count', 'word_boundary_precision',
               'e1b_retention', 'inter1_e1b_retention', 'onnx_cpu_rtf', 'aux_overhead_ms')
    lines = ['| ' + ' | '.join(columns) + ' |', '|' + '|'.join('---' for _ in columns) + '|']
    for row in rows:
        lines.append('| ' + ' | '.join('—' if row[k] is None else str(row[k]) for k in columns) + ' |')
    lines += ['', 'Winners: ' + (', '.join(f'{g}: {a}' for g, a in sorted(winners.items())) or 'pending completed dev metrics'),
              '', 'Phase 3 candidate: ' + json.dumps(recipe, sort_keys=True),
              '', 'Selection uses dev metrics only. Missing metrics never count as zero.']
    return {'schema': 'tilawa-phase2-scorecard-v1', 'rows': rows, 'winners': winners,
            'phase3_recipe': recipe, 'missing_evaluations': missing, 'markdown': '\n'.join(lines)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--launch', action='store_true')
    parser.add_argument('--arms', nargs='+')
    parser.add_argument('--overrides', type=Path, help='JSON shared path/seed overrides')
    parser.add_argument('--checkpoints', type=Path, help='JSON Stage 0 ID -> completed checkpoint path')
    parser.add_argument('--results', type=Path, help='Directory with ARM/eval-final.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.launch and (args.dry_run or args.results):
        parser.error('--launch cannot be combined with --dry-run or --results')
    matrix = build_ablation_matrix(json.loads(args.overrides.read_text()) if args.overrides else {})
    if args.results:
        validate_dev_only(args.results.resolve())
        paths = {a['id']: args.results / a['id'] / 'eval-final.json' for a in matrix['arms']
                 if a['group'] != 'stage0' and (args.results / a['id'] / 'eval-final.json').is_file()}
        completed = {}
        for arm, path in paths.items():
            validate_dev_only(path.resolve())
            doc = json.loads(path.read_text())
            cpu_path = path.parent / 'onnx-cpu.json'
            if cpu_path.is_file():
                validate_dev_only(cpu_path.resolve())
                doc['onnx_cpu'] = json.loads(cpu_path.read_text())
            completed[arm] = doc
        result = summarize_ablation_results(completed, matrix)
        print(result['markdown'])
        if args.output:
            args.output.with_suffix('.md').write_text(result['markdown'] + '\n')
    elif args.launch:
        import modal
        completed = json.loads(args.checkpoints.read_text()) if args.checkpoints else {}
        fn = modal.Function.from_name('tilawa-v2-student-train', 'train_ddp')
        calls = launch_ablations(matrix, args.arms or [], fn.spawn, completed_checkpoints=completed)
        result = {arm: call.object_id for arm, call in calls.items()}
        print(json.dumps(result, indent=2))
    else:
        result = matrix
        print(cost_table(matrix), file=sys.stderr)
        print(json.dumps(result, indent=2))
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
