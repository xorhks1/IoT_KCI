"""Run one ICPR 2024 category using the unmodified upstream training routine."""
import argparse
import functools
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path((__import__('os').environ['IOT_KCI_ROOT'] + ''))
REPO = ROOT / 'upstream/SuperSimpleNet'
COMMIT = '61e41b96fb7b80166fd58bb394bbf4d80eedff01'
os.environ.setdefault('TORCH_HOME', str(ROOT / 'cache/torch'))
os.environ.setdefault('MPLBACKEND', 'Agg')
sys.path.insert(0, str(REPO))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, default=str))
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['mvtec', 'visa', 'ksdd2'], required=True)
    parser.add_argument('--category', required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    head = subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip()
    if head != COMMIT:
        raise RuntimeError(f'Unexpected upstream commit: {head}')
    if subprocess.check_output(['git', '-C', str(REPO), 'diff', '--name-only'], text=True).strip():
        raise RuntimeError('Upstream source has unrecorded modifications')

    import torch
    from resource_sharing import apply_memory_limit, install_training_duty_cycle, test_with_cpu_metrics
    policy_path = ROOT / 'reports/resource_policy.json'
    policy = json.loads(policy_path.read_text()) if policy_path.exists() else {}
    if args.device.startswith('cuda') and policy:
        apply_memory_limit(torch, policy['allocator_limit_gib'])
    import train as upstream
    from torch.utils.data import Subset

    torch.set_num_threads(4)
    captured = {}
    def capture(device, config):
        captured.update(config)
    upstream.main_mvtec = capture
    upstream.main_visa = capture
    upstream.main_ksdd2 = capture
    (upstream.run_sup if args.dataset == 'ksdd2' else upstream.run_unsup)(args.dataset)
    config = dict(captured)
    original_batch = config['batch']
    if not args.smoke:
        config['batch'] = policy.get('train_batch_overrides', {}).get(args.dataset, original_batch)
    training_recipe_matched = config['batch'] == original_batch
    if not args.smoke and not training_recipe_matched:
        raise RuntimeError(
            f'Training batch mismatch blocked by user: {args.dataset} '
            f'uses {config["batch"]}, upstream requires {original_batch}'
        )
    config.update(dataset=args.dataset, category=args.category, seed=args.seed,
                  datasets_folder=ROOT / 'datasets', results_save_path=ROOT / 'runs',
                  setup_name=f'icpr2024_seed{args.seed}')
    if args.smoke:
        config.update(epochs=1, batch=2, num_workers=0, eval_step_size=1,
                      setup_name=f'smoke_seed{args.seed}')
    config['name'] = f"{args.category}_{config['setup_name']}"
    job_dir = ROOT / 'runs' / config['setup_name'] / args.dataset / args.category
    job_dir.mkdir(parents=True, exist_ok=True)
    if (job_dir / 'complete.json').exists():
        print('Already complete', job_dir, flush=True)
        return
    upstream.seed_everything(args.seed, workers=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    size = upstream.ksdd2.get_default_resolution() if args.dataset == 'ksdd2' else config['image_size']
    # Match upstream: initialise the model before constructing the datasets.
    model = upstream.SuperSimpleNet(image_size=size, config=config)
    if args.device.startswith('cuda') and policy:
        install_training_duty_cycle(model, torch, policy['training_duty_cycle'])
    kwargs = dict(image_size=size, train_batch_size=config['batch'],
                  eval_batch_size=min(config['batch'], policy.get('eval_batch', config['batch'])),
                  num_workers=config['num_workers'], seed=args.seed)
    if args.dataset == 'ksdd2':
        dm = upstream.KSDD2(root=ROOT / 'datasets/KolektorSDD2',
            num_segmented=upstream.NumSegmented.N246, flips=config['flips'], **kwargs)
    else:
        cls = upstream.MVTec if args.dataset == 'mvtec' else upstream.Visa
        dm = cls(root=ROOT / 'datasets' / args.dataset, category=args.category, **kwargs)
    dm.setup()
    original_counts = dict(train=len(dm.train_data), test=len(dm.test_data))
    if args.smoke:
        dm.train_data = Subset(dm.train_data, range(2))
        labels = [dm.test_data.get_sample_data(i)[2] for i in range(len(dm.test_data))]
        chosen = [i for i, label in enumerate(labels) if label == 0][:2]
        chosen += [i for i, label in enumerate(labels) if label == 1][:2]
        if len(chosen) != 4:
            raise RuntimeError('Smoke check needs both normal and anomalous test images')
        dm.test_data = Subset(dm.test_data, chosen)
    write_json(job_dir / 'config.json', dict(config=config, upstream_commit=head,
        original_counts=original_counts, active_counts=dict(train=len(dm.train_data),test=len(dm.test_data)),
        smoke_only=args.smoke, comparison_eligible=not args.smoke and training_recipe_matched,
        training_recipe_matched=training_recipe_matched, original_train_batch=original_batch,
        resource_policy=policy,
        evaluation='Fixed final epoch; no test-set checkpoint selection',
        changes=['Filesystem paths, per-category orchestration, quiet progress bars; no model/loss changes',
                 'GPU allocator cap, cooperative waits, smaller evaluation batches' if policy else 'Default resources',
                 'KSDD2 batch override: resource variant, not exact paper recipe' if not training_recipe_matched else 'Original training batch retained']))
    upstream.tqdm = functools.partial(upstream.tqdm, disable=True)
    original_test = upstream.test
    if args.dataset in policy.get('cpu_metric_datasets', []):
        original_test = test_with_cpu_metrics(original_test)
    metric_errors = []
    start = time.monotonic()
    eval_count = 0
    def logged_test(*a, **kw):
        nonlocal eval_count
        metric_errors.clear()
        result = original_test(*a, **kw)
        eval_count += 1
        write_json(job_dir / 'progress.json', dict(evaluation_number=eval_count,
            elapsed_seconds=time.monotonic()-start, metrics=result, metric_errors=list(metric_errors),
            gpu_allocated_gib=torch.cuda.memory_allocated()/1024**3 if args.device.startswith('cuda') else None,
            gpu_reserved_gib=torch.cuda.memory_reserved()/1024**3 if args.device.startswith('cuda') else None,
            resource_policy=policy))
        print('EVALUATION', eval_count, result, flush=True)
        if args.device.startswith('cuda') and policy:
            torch.cuda.empty_cache()
        return result
    upstream.test = logged_test
    image_metrics = {'I-AUROC':upstream.AUROC(), 'AP-det':upstream.AveragePrecision(num_classes=1)}
    pixel_metrics = {'P-AUROC':upstream.AUROC(), 'AUPRO':upstream.AUPRO(),
                     'AP-loc':upstream.AveragePrecision(num_classes=1)}
    # Upstream converts some pixel-metric RuntimeErrors to zero. Keep its
    # training behaviour, but never report a failed final metric as a score.
    for metric_name,metric in pixel_metrics.items():
        for operation in ['update','compute']:
            original=getattr(metric,operation)
            def observed(*a, _fn=original, _name=metric_name, _op=operation, **kw):
                try:
                    return _fn(*a,**kw)
                except RuntimeError as error:
                    metric_errors.append(dict(metric=_name,operation=_op,error=str(error)))
                    raise
            setattr(metric,operation,observed)
    upstream.train(model=model, epochs=config['epochs'], datamodule=dm, device=args.device,
        image_metrics=image_metrics, pixel_metrics=pixel_metrics,
        clip_grad=config['clip_grad'], eval_step_size=config['eval_step_size'])
    model.save_model(job_dir / 'checkpoint')
    checkpoint = job_dir / 'checkpoint/weights.pt'
    if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        raise RuntimeError('Checkpoint missing')
    saved = torch.load(checkpoint, map_location='cpu')
    expected = {k:v for k,v in model.state_dict().items() if not k.startswith('feature_extractor')}
    if saved.keys() != expected.keys() or any(not torch.equal(saved[k],v.cpu()) for k,v in expected.items()):
        raise RuntimeError('Checkpoint round-trip validation failed')
    del saved, expected
    metrics = logged_test(model=model, datamodule=dm, device=args.device,
        image_metrics=image_metrics, pixel_metrics=pixel_metrics, normalize=True,
        image_save_path=None, score_save_path=job_dir / 'scores')
    write_json(job_dir / 'metrics.json', metrics)
    write_json(job_dir / 'metric_errors.json', list(metric_errors))
    if metric_errors and not args.smoke:
        raise RuntimeError(f'Final evaluation failed: {metric_errors}')
    profile = dict(parameters=sum(p.numel() for p in model.parameters()),
        optimized_parameters=sum(p.numel() for name,mod in model.named_children()
                                 if name in ['feature_adaptor','discriminator'] for p in mod.parameters()),
        module_parameters={name:sum(p.numel() for p in mod.parameters())
                           for name,mod in model.named_children()},
        checkpoint_bytes=checkpoint.stat().st_size,
        note='Upstream checkpoint excludes pretrained feature extractor; checkpoint bytes are not total deployment size')
    if args.device.startswith('cuda') and not args.smoke:
        model.eval()
        x = torch.zeros(1, 3, *size, device=args.device)
        with torch.no_grad():
            for _ in range(20): model(x)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            timings=[]
            for _ in range(100):
                a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                a.record(); model(x); b.record(); torch.cuda.synchronize()
                timings.append(a.elapsed_time(b))
        profile.update(gpu=torch.cuda.get_device_name(), batch_size=1,
            input_size=size, latency_ms_mean=sum(timings)/len(timings),
            latency_ms_median=sorted(timings)[50], latency_ms_p95=sorted(timings)[94],
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            timing_scope='Model forward only; no image decode or host-to-device transfer')
    write_json(job_dir / 'profile.json', profile)
    write_json(job_dir / 'complete.json', dict(metrics=metrics, elapsed_seconds=time.monotonic()-start,
        smoke_only=args.smoke, comparison_eligible=not args.smoke and training_recipe_matched,
        training_recipe_matched=training_recipe_matched, resource_policy=policy))
    print('COMPLETE', job_dir, flush=True)


if __name__ == '__main__':
    main()
