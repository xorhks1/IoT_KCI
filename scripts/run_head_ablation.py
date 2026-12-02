"""Train the lightweight head using the original loss, batch and schedule.

Only the classification convolution architecture is changed. The upstream
training loop is augmented with epoch reporting and resumable checkpoints.
No test-based selection, early stopping, or automatic batch reduction.
"""
import argparse
import datetime
import functools
import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import subprocess
import time

from head_variants import (ROOT, REPO, COMMIT, VARIANT, ALL_VARIANTS, KD_VARIANT,
                           build_model, parameter_counts, variant_description)
from run_one import write_json

os.environ.setdefault('TORCH_HOME', str(ROOT / 'cache/torch'))
os.environ.setdefault('MPLBACKEND', 'Agg')


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def atomic_checkpoint(torch, path, payload):
    temp = path.with_suffix('.tmp')
    torch.save(payload, temp)
    temp.replace(path)


def cpu_tree(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(v) for v in value)
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['mvtec', 'visa'], required=True)
    parser.add_argument('--category', required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--variant', choices=ALL_VARIANTS, default=VARIANT)
    args = parser.parse_args()
    variant = args.variant
    actual = subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = subprocess.check_output(['git', '-C', str(REPO), 'diff', '--name-only'], text=True).strip()
    if actual != COMMIT or dirty:
        raise RuntimeError('Pinned original implementation has changed')
    baseline_dir = ROOT / 'runs' / f'icpr2024_seed{args.seed}' / args.dataset / args.category
    baseline = json.loads((baseline_dir / 'complete.json').read_text())
    if baseline.get('smoke_only') or not baseline.get('comparison_eligible'):
        raise RuntimeError('A complete original-batch baseline is required')
    record = json.loads((baseline_dir / 'config.json').read_text())
    config = dict(record['config'])
    if config['batch'] != 32 or config['epochs'] != 300:
        raise RuntimeError('Expected original batch 32 / 300 epochs')
    job_dir = ROOT / 'runs' / f'{variant}_seed{args.seed}' / args.dataset / args.category
    job_dir.mkdir(parents=True, exist_ok=True)
    if (job_dir / 'complete.json').exists():
        print('ALREADY_COMPLETE', job_dir, flush=True)
        return
    config.update(setup_name=f'{variant}_seed{args.seed}',
                  name=f'{args.category}_{variant}_seed{args.seed}')
    if variant == KD_VARIANT:
        from head_distillation import TEMPERATURE, LOSS_WEIGHT
        config['classification_distillation'] = {'temperature': TEMPERATURE, 'weight': LOSS_WEIGHT}
    policy = json.loads((ROOT / 'reports/resource_policy.json').read_text())
    if policy.get('blocked_datasets', {}).get(args.dataset):
        raise RuntimeError('Dataset blocked by user')
    if policy.get('train_batch_overrides', {}).get(args.dataset, 32) != 32:
        raise RuntimeError('Batch overrides are not allowed in this experiment')

    import numpy as np
    import torch
    import train as upstream
    from resource_sharing import apply_memory_limit, install_training_duty_cycle
    torch.set_num_threads(4)
    apply_memory_limit(torch, policy['allocator_limit_gib'])
    upstream.seed_everything(args.seed, workers=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model = build_model(config, variant)
    install_training_duty_cycle(model, torch, policy['training_duty_cycle'])
    cls = upstream.MVTec if args.dataset == 'mvtec' else upstream.Visa
    dm = cls(root=ROOT / 'datasets' / args.dataset, category=args.category,
             image_size=tuple(config['image_size']), train_batch_size=config['batch'],
             eval_batch_size=policy['eval_batch'], num_workers=config['num_workers'],
             seed=args.seed)
    dm.setup()
    counts = {'train': len(dm.train_data), 'test': len(dm.test_data)}
    if counts != record['original_counts']:
        raise RuntimeError(f'Dataset size differs from baseline: {counts}')
    teacher = None
    if variant == KD_VARIANT:
        from head_distillation import OriginalTeacher
        teacher = OriginalTeacher(model, baseline_dir/'checkpoint/weights.pt').to('cuda').attach()
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    checkpoint_path = job_dir / 'resume.pt'
    resume = torch.load(checkpoint_path, map_location='cpu', weights_only=False) if checkpoint_path.exists() else None
    start_epoch = 0
    previous_elapsed = 0
    if resume:
        if resume['config_sha256'] != signature or resume['variant'] != variant:
            raise RuntimeError('Resume checkpoint configuration mismatch')
        from head_variants import load_trainable_state
        # Load all trained components, while retaining cached ImageNet backbone.
        load_trainable_state(model, resume['model'])
        start_epoch = resume['epoch']
        previous_elapsed = resume['elapsed_seconds']
    write_json(job_dir / 'config.json', {
        'config': config, 'variant': variant, 'upstream_commit': actual,
        'baseline_directory': str(baseline_dir), 'original_counts': counts,
        'training_recipe_matched_except_head_and_documented_kd': True, 'original_train_batch': 32,
        'eval_batch': policy['eval_batch'], 'resource_policy': policy,
        'evaluation': 'Fixed final epoch 300; complete official test split; no test-set selection',
        'initialization': 'Original model initialized first; replacement RNG forked; all other initial weights retained',
        'changes': [variant_description(variant),
                    'Original task losses, optimizer, learning rates, noise, training batch and epoch count retained',
                    'Original joint training retained; segmentation outputs may change through shared adaptor gradients'],
        'distillation': teacher.metadata() if teacher else {'enabled': False},
        'resume_note': 'Model/optimizer/scheduler/RNG restored at epoch boundary; worker restart is not claimed bitwise identical',
        'resumed_from_epoch': start_epoch, 'parameters': parameter_counts(model),
        'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'head_definition_sha256': hashlib.sha256((ROOT/'scripts/head_variants.py').read_bytes()).hexdigest(),
    })
    upstream.tqdm = functools.partial(upstream.tqdm, disable=True)
    original_test = upstream.test
    metric_errors = []
    start_time = time.monotonic()
    progress = {'epoch': start_epoch, 'evaluation_count': start_epoch // config['eval_step_size']}
    def elapsed():
        return previous_elapsed + time.monotonic() - start_time
    def logged_test(*a, **kw):
        metric_errors.clear()
        value = original_test(*a, **kw)
        progress['evaluation_count'] += 1
        write_json(job_dir / 'last_evaluation.json', {
            'epoch': min(config['epochs'], progress['evaluation_count'] * config['eval_step_size']),
            'metrics': value, 'metric_errors': list(metric_errors),
            'updated_utc': utc_now(), 'elapsed_seconds': elapsed(),
            'selection_use': 'Monitoring only; fixed final epoch used for comparison'})
        print('EVALUATION', progress['evaluation_count'], json.dumps(value), flush=True)
        torch.cuda.empty_cache()
        return value
    upstream.test = logged_test
    image_metrics = {'I-AUROC': upstream.AUROC(), 'AP-det': upstream.AveragePrecision(num_classes=1)}
    pixel_metrics = {'P-AUROC': upstream.AUROC(), 'AUPRO': upstream.AUPRO(),
                     'AP-loc': upstream.AveragePrecision(num_classes=1)}
    for name, metric in pixel_metrics.items():
        for operation in ['update', 'compute']:
            fn = getattr(metric, operation)
            def observed(*a, _fn=fn, _name=name, _op=operation, **kw):
                try:
                    return _fn(*a, **kw)
                except RuntimeError as error:
                    metric_errors.append({'metric': _name, 'operation': _op, 'error': str(error)})
                    raise
            setattr(metric, operation, observed)

    original_get = model.get_optimizers
    def get_optimizers():
        optim, sched = original_get()
        if resume:
            optim.load_state_dict(resume['optimizer'])
            sched.load_state_dict(resume['scheduler'])
            random.setstate(resume['rng']['python'])
            np.random.set_state(resume['rng']['numpy'])
            torch.set_rng_state(resume['rng']['torch'])
            torch.cuda.set_rng_state_all(resume['rng']['cuda'])
        return optim, sched
    model.get_optimizers = get_optimizers

    def epoch_finished(epoch, optimizer, scheduler, loader, loss):
        progress['epoch'] = epoch
        value = {'epoch': epoch, 'epochs': config['epochs'], 'train_batch_size': loader.batch_size,
                 'average_loss': loss, 'elapsed_seconds': elapsed(), 'updated_utc': utc_now(),
                 'gpu_allocated_gib': torch.cuda.memory_allocated() / 1024**3,
                 'gpu_reserved_gib': torch.cuda.memory_reserved() / 1024**3}
        if teacher:
            value.update(teacher.epoch_report())
        if loader.batch_size != 32:
            raise RuntimeError('Training batch changed')
        write_json(job_dir / 'progress.json', value)
        print('EPOCH', json.dumps(value), flush=True)
        if epoch % 10 == 0 or epoch == config['epochs']:
            payload = {
                'variant': variant, 'config_sha256': signature, 'epoch': epoch,
                'elapsed_seconds': elapsed(),
                'model': cpu_tree({k: v for k, v in model.state_dict().items()
                                   if not k.startswith('feature_extractor')}),
                'optimizer': cpu_tree(optimizer.state_dict()), 'scheduler': scheduler.state_dict(),
                'rng': {'python': random.getstate(), 'numpy': np.random.get_state(),
                        'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all()},
            }
            atomic_checkpoint(torch, checkpoint_path, payload)
            del payload

    # Retain the upstream training operations; only range start and checkpoint
    # callback are inserted, with exact source checks to prevent silent drift.
    source = inspect.getsource(upstream.train)
    old_range = 'for epoch in range(epochs):'
    old_step = '        scheduler.step()'
    if source.count(old_range) != 1 or source.count(old_step) != 1:
        raise RuntimeError('Unexpected upstream training loop')
    source = source.replace(old_range, 'for epoch in range(resume_epoch, epochs):')
    source = source.replace(old_step, old_step + '\n        epoch_finished(epoch + 1, optimizer, scheduler, train_loader, total_loss / len(train_loader))')
    if teacher:
        marker = '                loss.backward()'
        if source.count(marker) != 1:
            raise RuntimeError('Unexpected upstream loss update')
        source = source.replace(marker, '                loss = loss + teacher.loss(score)\n' + marker)
    namespace = dict(upstream.train.__globals__)
    namespace.update(resume_epoch=start_epoch, epoch_finished=epoch_finished, teacher=teacher)
    exec(compile(source, '<upstream_train_epoch_checkpoints>', 'exec'), namespace)
    if start_epoch < config['epochs']:
        namespace['train'](model=model, epochs=config['epochs'], datamodule=dm, device='cuda',
            image_metrics=image_metrics, pixel_metrics=pixel_metrics,
            clip_grad=config['clip_grad'], eval_step_size=config['eval_step_size'])
    if teacher:
        teacher.close()
        teacher.parts.to('cpu')
        torch.cuda.empty_cache()
    model.save_model(job_dir / 'checkpoint')
    checkpoint = job_dir / 'checkpoint/weights.pt'
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    expected = {k: v for k, v in model.state_dict().items() if not k.startswith('feature_extractor')}
    if saved.keys() != expected.keys() or any(not torch.equal(saved[k], v.cpu()) for k,v in expected.items()):
        raise RuntimeError('Final checkpoint round-trip mismatch')
    del saved, expected
    metrics = logged_test(model=model, datamodule=dm, device='cuda', image_metrics=image_metrics,
        pixel_metrics=pixel_metrics, normalize=True, image_save_path=None, score_save_path=job_dir/'scores')
    if metric_errors:
        write_json(job_dir/'metric_errors.json', metric_errors)
        raise RuntimeError('Final metric calculation failed')
    differences = {key: 100 * (val - baseline['metrics'][key]) for key, val in metrics.items()}
    write_json(job_dir/'metrics.json', metrics)
    write_json(job_dir/'comparison.json', {'baseline': baseline['metrics'], 'lightweight': metrics,
        'delta_percentage_points': differences, 'note': 'Single seed 42, final epoch 300; architecture ablation'})
    write_json(job_dir/'complete.json', {'metrics': metrics, 'variant': variant,
        'elapsed_seconds': elapsed(), 'updated_utc': utc_now(), 'train_batch': 32,
        'epochs': 300, 'seed': args.seed, 'parameters': parameter_counts(model),
        'comparison_eligible': True, 'smoke_only': False, 'resumed_from_epoch': start_epoch})
    print('COMPLETE', job_dir, json.dumps(differences), flush=True)


if __name__ == '__main__':
    main()
